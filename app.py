#!/usr/bin/env python3
import json
import tempfile
import hmac
import ipaddress
import socketserver
import logging
import os
import queue
import re
import shlex
import subprocess
import threading
import time
from typing import Literal

from flask import Flask, Response, jsonify, request
import needle
import sounddevice as sd
import vosk
from vosk import KaldiRecognizer, Model

# Standard-Logs drosseln
vosk.SetLogLevel(-1)
logging.getLogger("werkzeug").setLevel(logging.ERROR)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(BASE_DIR, "tool_scripte")
os.makedirs(SCRIPTS_DIR, exist_ok=True)

DEVICES_FILE = os.path.join(BASE_DIR, "devices.json")
STATE_FILE = os.path.join(BASE_DIR, "device_states.json")
LAYOUT_FILE = os.path.join(BASE_DIR, "layout.json")
BLACKLIST_FILE = os.path.join(BASE_DIR, "blacklist.txt")
REPLACEMENTS_FILE = os.path.join(BASE_DIR, "replacements.txt")
NEEDLE_CONFIG_FILE = os.path.join(BASE_DIR, "needle_config.json")
LOG_CONFIG_FILE = os.path.join(BASE_DIR, "log_settings.json")
VOSK_MODEL_PATH = os.path.join(BASE_DIR, "model")
VENV_PATH = "/home/pi/stt/venv"

WAKEWORDS = ["computer", "hey computer", "jarvis"]
WAKE_TIMEOUT_SECONDS = 6.0

_hardware_lock = threading.Lock()
_needle_lock = threading.Lock()
_log_lock = threading.Lock()
audio_queue = queue.Queue(maxsize=24)
command_queue = queue.Queue(maxsize=24)
_state_lock = threading.RLock()
_status_refresh_lock = threading.Lock()
_stt_health_lock = threading.Lock()
stt_health = {"status": "initializing", "last_audio": None, "last_command": None, "restarts": 0, "audio_dropped": 0, "commands_dropped": 0, "error": None}
# Kontinuierlicher LAN-Audioeingang; der Schlüssel bleibt in der Umgebung.
REMOTE_STT_TOKEN = os.getenv("REMOTE_STT_TOKEN", "")
REMOTE_AUDIO_HOST = os.getenv("REMOTE_AUDIO_HOST", "0.0.0.0")
REMOTE_AUDIO_PORT = int(os.getenv("REMOTE_AUDIO_PORT", "5001"))
REMOTE_AUDIO_MAX_STREAMS = max(1, min(32, int(os.getenv("REMOTE_AUDIO_MAX_STREAMS", "8"))))
_remote_stt_lock = threading.RLock()
_remote_audio_server = None
_remote_audio_streams = {}
_remote_stt_stats = {"received": 0, "processed": 0, "failed": 0, "dropped": 0,
                     "rejected": 0, "unmapped": 0, "stream_errors": 0,
                     "last_command": None, "last_received": None, "last_error": None}

STT_RATE = int(os.getenv("STT_RATE", "16000"))
STT_DEVICE = os.getenv("STT_DEVICE", "")
STATUS_REFRESH_SECONDS = max(0, int(os.getenv("STATUS_REFRESH_SECONDS", "180")))  # 0 = nur manuelle/Needle-Liveabfragen

system_logs = []
_log_counter = 0

# --- Standard Log-Einstellungen ---
DEFAULT_LOG_CONFIG = {
    "log_level": "INFO",          # DEBUG, INFO, WARN, ERROR, OFF
    "terminal_logging": True,     # Logs im Terminal ausgeben
    "vosk_verbose": False,        # Vosk C++ Logs aktivieren
    "log_stt_raw": False,         # Standard: AUS
    "log_wakeword_checks": False
}

LEVEL_WEIGHTS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40, "OFF": 999}


def load_json(filepath, default_val):
    if not os.path.exists(filepath):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(default_val, f, indent=2, ensure_ascii=False)
        return default_val
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if data is not None else default_val
    except Exception:
        return default_val


def save_json(filepath, data):
    # Atomic replacement prevents half-written JSON when requests overlap.
    directory = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(directory, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=directory, delete=False) as f:
            tmp = f.name
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, filepath)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def get_log_config():
    cfg = load_json(LOG_CONFIG_FILE, DEFAULT_LOG_CONFIG)
    for k, v in DEFAULT_LOG_CONFIG.items():
        if k not in cfg:
            cfg[k] = v
    return cfg


def apply_vosk_log_level():
    cfg = get_log_config()
    if cfg.get("vosk_verbose", False) and cfg.get("log_level", "INFO") != "OFF":
        vosk.SetLogLevel(0)
    else:
        vosk.SetLogLevel(-1)


apply_vosk_log_level()


def push_log(author, text, extra="", level="INFO"):
    global _log_counter
    cfg = get_log_config()
    current_min_level = cfg.get("log_level", "INFO").upper()

    if current_min_level == "OFF":
        return

    msg_weight = LEVEL_WEIGHTS.get(level.upper(), 20)
    min_weight = LEVEL_WEIGHTS.get(current_min_level, 20)

    if msg_weight < min_weight:
        return

    if cfg.get("terminal_logging", True):
        color_prefix = {
            "DEBUG": "\033[90m",
            "INFO": "\033[36m",
            "WARN": "\033[33m",
            "ERROR": "\033[31m"
        }.get(level.upper(), "\033[0m")
        reset_c = "\033[0m"
        timestamp_str = time.strftime("%H:%M:%S")
        print(f"{color_prefix}[{timestamp_str}][{level.upper()}][{author}] {text}{reset_c}")
        if extra:
            print(f"       -> Details: {extra}")

    with _log_lock:
        _log_counter += 1
        entry = {
            "id": _log_counter,
            "author": author,
            "text": text,
            "extra": extra,
            "level": level.upper(),
            "time": time.strftime("%H:%M:%S")
        }
        system_logs.append(entry)
        if len(system_logs) > 300:
            system_logs.pop(0)


vosk_model = None
if os.path.exists(VOSK_MODEL_PATH):
    try:
        vosk_model = Model(VOSK_MODEL_PATH)
        push_log("System", f"Vosk-Modell '{VOSK_MODEL_PATH}' geladen.", level="INFO")
    except Exception as e:
        push_log("Fehler", f"Vosk-Modell Fehler: {e}", level="ERROR")
else:
    push_log("System", f"Vosk-Pfad '{VOSK_MODEL_PATH}' nicht gefunden. STT inaktiv.", level="WARN")


def get_devices():
    devices = load_json(DEVICES_FILE, [])
    if not isinstance(devices, list):
        devices = []
    for d in devices:
        if not isinstance(d, dict):
            continue
        if "actions" not in d or not d["actions"]:
            d["actions"] = ["on", "off", "status"]
        if "command" not in d or not d["command"]:
            d["command"] = f"python3 tool_scripte/steckdose.py --device {d.get('id', 'dev')} --action {{action}}"
        if "description" not in d:
            d["description"] = ""
    return devices


def get_states():
    return load_json(STATE_FILE, {})


def get_layout():
    data = load_json(LAYOUT_FILE, {"rooms": [], "placements": []})
    if not isinstance(data, dict):
        data = {"rooms": [], "placements": []}
    if "rooms" not in data or not isinstance(data["rooms"], list):
        data["rooms"] = []
    if "placements" not in data or not isinstance(data["placements"], list):
        data["placements"] = []
    if "microphones" not in data or not isinstance(data["microphones"], list):
        data["microphones"] = []
    return data


# --- Mikrofon-Positionen im bestehenden Grundriss ---

def get_microphones(layout=None):
    """Microphones are metadata, not actuators. Stored in layout.json."""
    layout = get_layout() if layout is None else layout
    return layout.get("microphones", []) if isinstance(layout.get("microphones", []), list) else []


def validate_microphones(microphones):
    if not isinstance(microphones, list) or len(microphones) > 32:
        raise ValueError("Maximal 32 Mikrofone als Liste möglich")
    ids, ips = set(), set()
    normalized = []
    for m in microphones:
        if not isinstance(m, dict):
            raise ValueError("Ungültiger Mikrofoneintrag")
        mid, name, ip = m.get("id"), m.get("name"), m.get("ip")
        if not isinstance(mid, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{1,63}", mid):
            raise ValueError("Mikrofon-ID: 2–64 Zeichen, Buchstaben/Ziffern/_/-")
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("Ungültiger Mikrofonname")
        if not isinstance(ip, str):
            raise ValueError("Mikrofon benötigt seine tatsächliche LAN-IP")
        if ip.strip().lower() == "local":
            ip = "local"
        else:
            try:
                ip = str(ipaddress.ip_address(ip.strip()))
            except ValueError as exc:
                raise ValueError("Ungültige Mikrofon-IP (oder 'local' für Pi5)") from exc
        if mid in ids or ip in ips:
            raise ValueError("Mikrofon-ID und IP müssen jeweils eindeutig sein")
        ids.add(mid)
        ips.add(ip)
        x, y = m.get("x"), m.get("y")
        if x is not None and (isinstance(x, bool) or not isinstance(x, (int, float)) or not -10000 <= x <= 10000):
            raise ValueError("Ungültige Mikrofon-X-Koordinate")
        if y is not None and (isinstance(y, bool) or not isinstance(y, (int, float)) or not -10000 <= y <= 10000):
            raise ValueError("Ungültige Mikrofon-Y-Koordinate")
        normalized.append({"id": mid, "name": name.strip(), "ip": ip,
                           "x": x, "y": y})
    return normalized


def point_room(layout, x, y):
    """Return a room only for an unambiguous geometric placement."""
    if x is None or y is None:
        return None
    hits = []
    for r in layout.get("rooms", []):
        try:
            rx, ry, rw, rh = (float(r[k]) for k in ("x", "y", "w", "h"))
            if rx <= float(x) <= rx + rw and ry <= float(y) <= ry + rh:
                hits.append(r)
        except (TypeError, ValueError, KeyError):
            continue
    return hits[0] if len(hits) == 1 else None


def room_for_microphone(layout, mic):
    # Same 64x64 tile centre as existing placed smart-home devices.
    if not mic or mic.get("x") is None or mic.get("y") is None:
        return None
    return point_room(layout, mic["x"] + 32, mic["y"] + 32)


def local_microphone(layout=None):
    return next((m for m in get_microphones(layout) if m.get("ip") == "local"), None)


def local_command_room(text):
    """Choose the explicit room, otherwise the placed local Pi5 mic."""
    layout = get_layout()
    mic = local_microphone(layout)
    room, source = select_command_room(text, layout, mic)
    if source == "mehrere_raeume":
        return "ambiguous"
    if source == "ganzes_haus":
        return None
    if room is not None:
        return room.get("id")
    return "unassigned" if mic is not None else None

def microphone_from_request(layout, source_ip, declared_id=None):
    microphones = get_microphones(layout)
    try:
        source_ip = str(ipaddress.ip_address(source_ip))
    except ValueError:
        return None
    if declared_id is not None:
        return next((m for m in microphones if m["id"] == declared_id and m["ip"] == source_ip), None)
    return next((m for m in microphones if m["ip"] == source_ip), None)


def get_needle_config():
    default_cfg = {
        "tool_description": "Switch, query or control smart-home devices, rooms, or categories."
    }
    return load_json(NEEDLE_CONFIG_FILE, default_cfg)


def update_state(device_id, action):
    if action not in ["on", "off"]:
        return
    with _state_lock:
        states = get_states()
        if states.get(device_id) == action:
            return  # Kein unnötiger Schreibzugriff auf die SD-Karte
        states[device_id] = action
        save_json(STATE_FILE, states)


def load_replacements(filepath=REPLACEMENTS_FILE):
    replacements = []
    if not os.path.exists(filepath):
        return replacements
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "->" in line:
                s, t = line.split("->", 1)
                replacements.append((s.strip().lower(), t.strip()))
    replacements.sort(key=lambda x: len(x[0]), reverse=True)
    return replacements


def load_blacklist(filepath=BLACKLIST_FILE):
    if not os.path.exists(filepath):
        return set()
    with open(filepath, "r", encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


def clean_and_correct(text):
    text = text.strip().lower()
    if not text:
        return ""

    bl = load_blacklist()
    rep = load_replacements()

    if text in bl:
        return ""

    for src, target in rep:
        pattern = r"\b" + re.escape(src) + r"\b"
        text = re.sub(pattern, target, text)

    words = text.split()
    while words and words[0].lower() in bl:
        words.pop(0)
    words = [w for w in words if w.lower() not in bl]
    return " ".join(words).strip()


def get_venv_env():
    env = os.environ.copy()
    if os.path.exists(VENV_PATH):
        env["VIRTUAL_ENV"] = VENV_PATH
        env["PATH"] = f"{os.path.join(VENV_PATH, 'bin')}:{env.get('PATH', '')}"
    return env


def state_from_output(output):
    """Parse explicit actual state, never infer it from a status request."""
    if isinstance(output, dict):
        for k in ("state", "status", "power", "power_state"):
            v = output.get(k)
            if isinstance(v, bool):
                return "on" if v else "off"
            if isinstance(v, (int, float)) and v in (0, 1):
                return "on" if v else "off"
            if isinstance(v, str):
                v = v.lower().strip()
                if v in ("on", "off"):
                    return v
        for k in ("data", "result", "output"):
            if isinstance(output.get(k), dict):
                x = state_from_output(output[k])
                if x: return x
    return None


def execute_device_command(device_id, action, custom_params=None):
    dev = next((d for d in get_devices() if d.get("id") == device_id), None)
    if dev is None:
        return {"success": False, "device": device_id, "action": action, "error": "Unbekanntes Gerät"}
    permitted = set(dev.get("actions") or ["on", "off", "status"]) | {"status", "toggle"}
    if action not in permitted:
        return {"success": False, "device": device_id, "action": action, "error": "Aktion nicht freigegeben"}
    cmd_tpl = (dev.get("status_command") if action == "status" else None) or dev.get("command") or ""
    params = {"action": action, "device": device_id}
    if isinstance(custom_params, dict):
        # Only fill explicitly configured placeholders; never reinterpret as shell.
        params.update({str(k): str(v)[:256] for k, v in custom_params.items() if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", str(k))})
    try:
        argv = shlex.split(cmd_tpl)
        if not argv:
            raise ValueError("Leerer Gerätebefehl")
        argv = [re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: str(params.get(m.group(1), m.group(0))), item) for item in argv]
        # shell=False: no command injection through parameters.
        push_log("Hardware", f"Ausführung: {argv[0]} ({device_id}: {action})", level="DEBUG")
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=8,
                              check=False, env=get_venv_env(), cwd=BASE_DIR)
        output = proc.stdout.strip()[:16384]
        try:
            data = json.loads(output)
        except (ValueError, TypeError):
            data = output or proc.stderr.strip()[:2048]
        success = proc.returncode == 0
        actual = state_from_output(data) if success else None
        if success:
            if actual:
                update_state(device_id, actual)
            elif action in ("on", "off"):
                update_state(device_id, action)
            elif action == "status":
                push_log("Status", f"{device_id}: keine gültige state-Angabe im Tool-Output", level="WARN")
        else:
            push_log("Hardware", f"Fehlercode {proc.returncode}: {device_id}", proc.stderr.strip()[:1000], "WARN")
        return {"success": success, "device": device_id, "action": action,
                "output": data, "state": actual or get_states().get(device_id, "unknown"),
                "state_verified": bool(actual), "returncode": proc.returncode}
    except Exception as ex:
        push_log("Hardware", f"Fehler bei {device_id}: {ex}", level="ERROR")
        return {"success": False, "device": device_id, "action": action, "error": str(ex)}


def refresh_device_states(device_ids=None):
    """Ask hardware for real state; do not call on/off and do not guess."""
    if not _status_refresh_lock.acquire(blocking=False):
        return {"busy": True, "states": get_states(), "results": []}
    try:
        devices = [d for d in get_devices() if d.get("status_command") or d.get("command")]
        if device_ids is not None:
            wanted = set(device_ids)
            devices = [d for d in devices if d.get("id") in wanted]
        results = []
        # Lock per operation to avoid racing hardware controls; never block audio thread.
        for d in devices:
            if not d.get("status_command") and "status" not in d.get("actions", []):
                continue
            with _hardware_lock:
                results.append(execute_device_command(d["id"], "status"))
        return {"busy": False, "states": get_states(), "results": results}
    finally:
        _status_refresh_lock.release()


def status_refresh_loop():
    if STATUS_REFRESH_SECONDS <= 0:
        return
    while True:
        time.sleep(STATUS_REFRESH_SECONDS)
        try:
            refresh_device_states()
        except Exception as ex:
            push_log("Status", f"Statusabfrage: {ex}", level="WARN")


# --- Gemeinsame Sprach- und Geräteauflösung (STT + Web-Chat) ---

ACTION_TERMS = {
    "on": ("on", "an", "ein", "einschalten", "anschalten", "anmachen", "aktivieren", "aktiviere", "starte", "starten", "turn on", "switch on", "schalte ein", "mache an"),
    "off": ("off", "aus", "ausschalten", "abschalten", "ausmachen", "deaktivieren", "deaktiviere", "stoppe", "stoppen", "turn off", "switch off"),
    "status": ("status", "zustand", "statusabfrage", "check status", "abfragen", "ueberpruefen", "pruefen", "pruefe", "live status"),
    "toggle": ("toggle", "umschalten", "wechseln"),
}
TYPE_TERMS = {
    "light": ("licht", "lichter", "lampe", "lampen", "leuchte", "leuchten", "light", "lights", "beleuchtung"),
    "fan": ("ventilator", "ventilatoren", "luefter", "fan", "fans", "blower"),
    "socket": ("steckdose", "steckdosen", "plug", "plugs", "socket", "sockets", "outlet", "outlets"),
    "tv": ("tv", "fernseher", "television"),
    "heater": ("heizung", "heizungen", "heizkoerper", "thermostat", "heater"),
    "rollo": ("rollo", "rollos", "jalousie", "jalousien", "blind", "blinds"),
    "switch": ("schalter", "switch", "switches"),
}
GROUP_TERMS = ("alle", "alles", "all", "everything", "saemtliche", "jedes", "jede", "jeden", "alle geraete", "all devices")
PLURAL_TERMS = {"lichter", "lampen", "leuchten", "lights", "ventilatoren", "fans", "steckdosen", "plugs", "sockets", "outlets", "heizungen", "rollos", "jalousien", "blinds", "switches", "geraete", "devices"}
HOME_TERMS = ("ueberall", "im ganzen haus", "im gesamten haus", "im ganzen zuhause", "ganzes haus", "whole house", "whole home", "everywhere", "in allen raeumen", "in all rooms")
ROOM_GROUPS = (
    ("wohnzimmer", "wohn zimmer", "livingroom", "living room", "lounge"),
    ("buero", "office", "arbeitszimmer", "study"),
    ("schlafzimmer", "schlaf zimmer", "bedroom", "bed room", "bett zimmer"),
    ("kueche", "kitchen"), ("bad", "badezimmer", "bathroom", "bath room"),
    ("flur", "gang", "hallway", "hall"),
    ("esszimmer", "dining room", "diningroom"), ("kinderzimmer", "kids room", "kidsroom"),
)


def routing_text(value):
    text = str(value or "").casefold().translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))
    return " ".join(re.findall(r"[^\W_]+", text, re.UNICODE))


def phrase_pattern(phrase):
    return r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"


def has_phrase(text, phrase):
    return bool(phrase and re.search(phrase_pattern(phrase), text))


def has_any(text, phrases):
    return any(has_phrase(text, p) for p in phrases)


def remove_phrases(text, phrases):
    for phrase in sorted(set(phrases), key=lambda x: (-len(x), x)):
        if phrase:
            text = re.sub(phrase_pattern(phrase), " ", text)
    return " ".join(text.split())


def room_aliases(room):
    raw = room.get("aliases") or []
    if isinstance(raw, str):
        raw = raw.split(",")
    aliases = {routing_text(x) for x in [room.get("name"), room.get("id"), *raw] if x}
    for group in ROOM_GROUPS:
        if aliases.intersection(group):
            aliases.update(group)
    aliases.discard("")
    return aliases


def expand_room_compounds(text, layout):
    # Wohnzimmerlicht, livingroomlight, Bürolicht etc. retain the device part.
    aliases = {a for r in layout.get("rooms", []) for a in room_aliases(r)}
    suffixes = {w for terms in TYPE_TERMS.values() for w in terms if " " not in w}
    for alias in sorted(aliases, key=lambda x: (-len(x), x)):
        compact = alias.replace(" ", "")
        if not compact:
            continue
        for suffix in sorted(suffixes, key=lambda x: (-len(x), x)):
            text = re.sub(phrase_pattern(compact + suffix), alias + " " + suffix, text)
    return text


def mentioned_rooms(text, layout):
    normalized = expand_room_compounds(routing_text(text), layout)
    return [r for r in layout.get("rooms", []) if has_any(normalized, room_aliases(r))]


def explicit_whole_home(text):
    return has_any(routing_text(text), HOME_TERMS)


def select_command_room(text, layout, microphone=None):
    named = mentioned_rooms(text, layout)
    if len(named) > 1 or (named and explicit_whole_home(text)):
        return None, "mehrere_raeume"
    if named:
        return named[0], "ausdruecklich"
    if explicit_whole_home(text):
        return None, "ganzes_haus"
    room = room_for_microphone(layout, microphone)
    return (room, "mikrofon") if room is not None else (None, "kein_mikrofonraum")


def device_room_map(layout):
    locations = {}
    for p in layout.get("placements", []):
        x, y = p.get("x"), p.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            room = point_room(layout, x + 32, y + 32)
            if room is not None:
                locations.setdefault(p.get("device_id"), set()).add(room.get("id"))
    return {did: next(iter(rooms)) for did, rooms in locations.items() if len(rooms) == 1}


def get_devices_in_room(room_obj):
    locations = device_room_map(get_layout())
    return [d for d in get_devices() if isinstance(d, dict) and locations.get(d.get("id")) == room_obj.get("id")]


def device_aliases(device, layout):
    raw = device.get("aliases") or []
    if isinstance(raw, str):
        raw = raw.split(",")
    aliases = set()
    room_words = {a for r in layout.get("rooms", []) for a in room_aliases(r)}
    generic = {w for terms in TYPE_TERMS.values() for w in terms} | set(GROUP_TERMS) | room_words
    action_words = {w for terms in ACTION_TERMS.values() for w in terms}
    for value in [device.get("id"), device.get("name"), *raw]:
        name = routing_text(value)
        # Old aliases such as 'tv on' / 'tv off' describe the same device.
        for action_word in sorted(action_words, key=lambda x: (-len(x), x)):
            if name.endswith(" " + action_word):
                name = name[:-(len(action_word) + 1)].strip()
                break
        if not name or name in action_words:
            continue
        # TV/Fernseher may be backed by a physical switch, not type=tv.
        if name in generic and name not in TYPE_TERMS["tv"]:
            continue
        aliases.add(name)
        if " " in name:
            aliases.add(name.replace(" ", ""))
    return aliases


def match_named_devices(text, devices, layout):
    matches = []
    for device in devices:
        for alias in device_aliases(device, layout):
            for m in re.finditer(phrase_pattern(alias), text):
                matches.append((m.start(), m.end(), device))
    # Longer aliases win over nested aliases, e.g. 'TV-Licht' over 'TV'.
    matches = [m for m in matches if not any(n[0] <= m[0] and n[1] >= m[1] and (n[0], n[1]) != (m[0], m[1]) for n in matches)]
    return [d for d in devices if any(m[2].get("id") == d.get("id") for m in matches)]


def action_for_text(text, devices):
    if has_any(text, ("nicht", "kein", "keine", "keinen", "niemals", "not", "never", "dont", "don t", "do not", "wenn", "falls", "sobald", "if", "unless", "later", "spaeter", "morgen", "tomorrow")):
        return None, "Negierter, zeitversetzter oder bedingter Befehl wird nicht ausgeführt."
    # Questions about the current state must not switch hardware.
    if has_any(text, ("ist", "sind", "is", "are", "ob", "whether", "wie ist", "wie sind")):
        return "status", None
    # German 'ein' can also be an article, e.g. 'schalte ein Licht aus'.
    if has_any(text, ACTION_TERMS["off"]):
        nouns = {w for terms in TYPE_TERMS.values() for w in terms}
        nouns.update(routing_text(d.get("name")).split()[0] for d in devices if routing_text(d.get("name")))
        pattern = r"\bein (?=(?:" + "|".join(re.escape(w) for w in sorted(nouns, key=len, reverse=True)) + r")\b)"
        text = re.sub(pattern, "", text)
    found = {a for a, terms in ACTION_TERMS.items() if has_any(text, terms)}
    configured = {str(a) for d in devices for a in (d.get("actions") or [])}
    found.update(a for a in configured if a not in ACTION_TERMS and has_phrase(text, routing_text(a)))
    if len(found) > 1:
        return None, "Mehrere unterschiedliche Aktionen erkannt."
    return (next(iter(found)), None) if found else (None, None)


def select_targets(text, devices, layout, context_room_id=None, action=None):
    normalized = routing_text(text)
    expanded = expand_room_compounds(normalized, layout)
    named_rooms = mentioned_rooms(text, layout)
    whole_home = explicit_whole_home(text)
    if len(named_rooms) > 1 or (named_rooms and whole_home):
        return [], None, "Mehrere Zielräume erkannt; bitte einen Raum pro Befehl nennen."
    explicit = named_rooms[0].get("id") if named_rooms else None
    room_id = explicit if explicit is not None else (None if whole_home else context_room_id)
    locations = device_room_map(layout)
    if room_id is not None and not any(r.get("id") == room_id for r in layout.get("rooms", [])):
        return [], room_id, "Kein gültiger Zielraum."
    scoped = [d for d in devices if room_id is None or locations.get(d.get("id")) == room_id]
    group = has_any(expanded, GROUP_TERMS)
    # Room words and action words are not candidates for device identity.
    room_terms = {a for r in named_rooms for a in room_aliases(r)}
    action_terms = {w for terms in ACTION_TERMS.values() for w in terms}
    action_terms.update(routing_text(a) for d in devices for a in (d.get("actions") or []))
    target_text = remove_phrases(expanded, room_terms | action_terms | set(HOME_TERMS))
    # 'switch' at the start of an English imperative is a verb, not a device type.
    if action in ("on", "off") and re.match(r"^(?:please )?switch .+ (?:on|off)$", normalized):
        target_text = re.sub(r"^(?:please )?switch (?=.+)", "", target_text)
    name_text = remove_phrases(normalized, action_terms | set(HOME_TERMS))
    named = match_named_devices(name_text, devices, layout)
    # A specific device outside the microphone room is allowed only if its
    # identity is unique in the house. Explicitly spoken rooms are strict.
    if named:
        local_named = [d for d in named if d in scoped]
        if explicit is not None:
            if not local_named:
                return [], room_id, "Genanntes Gerät befindet sich nicht im ausdrücklich gewählten Raum."
            named = local_named
        elif room_id is not None and not whole_home:
            if group:
                if not local_named:
                    return [], room_id, "Keine passenden Geräte im Mikrofonraum."
                named = local_named
            elif len(named) == 1:
                room_id = locations.get(named[0].get("id"))
            elif local_named:
                named = local_named
        if len(named) != 1 and not group:
            return [], room_id, "Gerätename ist mehrdeutig; bitte Gerät oder Raum genauer benennen."
        # Reject compound requests rather than silently dropping a second target.
        if has_any(target_text, ("und", "and", "oder", "or", "sowie")):
            return [], room_id, "Mehrteiliger Gerätebefehl; bitte einzeln ausführen."
        return named, room_id, None

    types = [typ for typ, terms in TYPE_TERMS.items() if has_any(target_text, terms)]
    if len(types) > 1:
        return [], room_id, "Mehrere Gerätearten erkannt."
    if types:
        typ = types[0]
        # A category is based on configured types; switch and socket are not interchangeable.
        candidates = [d for d in scoped if routing_text(d.get("type")) == typ]
        plural = has_any(target_text, PLURAL_TERMS)
        if not candidates:
            return [], room_id, f"Kein Gerät der Kategorie {typ} im Zielbereich gefunden."
        if len(candidates) > 1 and not (group or plural):
            # In a known room 'Licht aus' means the room lighting as a group.
            if typ != "light" or room_id is None:
                return [], room_id, "Mehrere passende Geräte; bitte einen Namen oder 'alle' angeben."
        return candidates, room_id, None
    if group or (action == "status" and (not target_text or has_any(target_text, ("geraete", "devices")))):
        # Only accept a real group command, not e.g. 'alle unbekannten Radios'.
        residual = remove_phrases(target_text, set(GROUP_TERMS) | {"bitte", "please", "die", "das", "der", "den", "the", "im", "in", "raum", "zimmer", "geraete", "devices", "von", "vom", "zeig", "zeige", "show", "mir", "me", "wie", "ist", "sind", "aktuell", "jetzt", "mal", "mach", "mache", "schalte", "turn", "switch", "set"})
        if not residual and scoped:
            return scoped, room_id, None
    return [], room_id, "Kein eindeutiges Gerät erkannt. Bitte einen Gerätenamen, Rufnamen oder eine Geräteart nennen."


def get_all_configured_actions(devices):
    return sorted({"on", "off", "status", "toggle"} | {str(a) for d in devices for a in (d.get("actions") or []) if str(a).strip()})


def command_summary(actions):
    if not actions:
        return "Keine Geräteaktion ausgeführt", True
    parts = []
    failed = False
    for a in actions:
        if a.get("success") is not True:
            failed = True
            parts.append((str(a.get("device")) + ": " if a.get("device") else "") + str(a.get("error") or "Geräteaktion fehlgeschlagen"))
        else:
            parts.append(f"{a.get('device')} -> {a.get('action')}" + (" (" + str(a.get("state")) + ")" if a.get("action") == "status" and a.get("state_verified") else ""))
    return "; ".join(parts), failed


def run_needle_command(raw_text, context_room_id=None):
    with _needle_lock:
        return _run_needle_command(raw_text, context_room_id)


def _run_needle_command(raw_text, context_room_id=None):
    devices = [d for d in get_devices() if isinstance(d, dict) and d.get("id")]
    layout = get_layout()
    normalized = routing_text(raw_text)
    agent_output = None
    room_id = context_room_id
    route = "deterministic"

    def outcome(results):
        return {"input_command": raw_text, "normalized": normalized, "needle_output": agent_output,
                "actions_executed": results, "states": get_states(), "route": route, "room_id": room_id}

    def fail(message):
        push_log("Needle 3 Routing", message, level="WARN")
        return outcome([{"success": False, "error": message}])

    # Read-only configured tool names remain available, but only on exact mention.
    cfg = get_needle_config()
    action, error = action_for_text(normalized, devices)
    if error:
        return fail(error)
    configured = cfg.get("hardcoded_tools", [])
    special = [e for e in configured if isinstance(e, dict) and e.get("enabled", True) and e.get("action", "status") == "status" and has_phrase(normalized, routing_text(e.get("name")))] if isinstance(configured, list) else []
    if special:
        if len(special) != 1 or action not in (None, "status"):
            return fail("Status-Tool ist mehrdeutig oder mit einer Schaltaktion kombiniert.")
        selected = [d for d in devices if d["id"] == special[0].get("device_id")]
        named_rooms = mentioned_rooms(raw_text, layout)
        if len(named_rooms) > 1 or (named_rooms and explicit_whole_home(raw_text)):
            return fail("Mehrere Zielräume erkannt.")
        if named_rooms and (not selected or device_room_map(layout).get(selected[0]["id"]) != named_rooms[0].get("id")):
            return fail("Status-Tool gehört nicht zum gewählten Raum.")
        if not selected:
            return fail("Das Gerät des Status-Tools existiert nicht mehr.")
        action = "status"
        room_id = device_room_map(layout).get(selected[0]["id"])
        route = "configured_status"
    else:
        selected, room_id, error = select_targets(raw_text, devices, layout, context_room_id, action)
        if error:
            return fail(error)

    if not selected:
        return fail("Keine Geräte ausgewählt.")
    # Needle handles unusual wording only after the actual target IDs are fixed.
    # Its tool records a proposal; it never touches the hardware directly.
    if action is None:
        route = "needle_planner"
        allowed = set(get_all_configured_actions(selected))
        for d in selected:
            allowed.intersection_update(set(d.get("actions") or ["on", "off", "status"]) | {"status", "toggle"})
        if not allowed:
            return fail("Keine gemeinsame Aktion für die gewählten Geräte.")
        ActionType = Literal[tuple(sorted(allowed))]
        proposals = []

        @needle.tool(triggers=[r"\b\w+\b"])
        def plan_action(action: ActionType):
            """Select exactly one requested action for the already resolved devices. Do not invent actions."""
            if action not in allowed:
                return {"accepted": False, "error": "Action not permitted"}
            proposals.append(action)
            return {"accepted": True, "action": action, "devices": [d["id"] for d in selected]}

        plan_action.__doc__ = (str(cfg.get("tool_description") or "Control smart-home devices.") +
            "\nThe device and room selection is fixed. Select only the requested action, never guess. "
            "If no action was requested, do not call the tool. A tool call only proposes an action.\n" +
            "Selected devices: " + json.dumps([{"id": d["id"], "name": d.get("name"), "description": d.get("description", ""), "actions": sorted(allowed)} for d in selected], ensure_ascii=False))
        try:
            agent = needle.Needle(tools=[plan_action])
            agent_output = agent.run(raw_text)
        except Exception as exc:
            return fail(f"Needle konnte die Aktion nicht bestimmen: {exc}")
        unique = set(proposals)
        if len(unique) != 1:
            return fail("Needle hat keine eindeutige Aktion vorgeschlagen.")
        action = next(iter(unique))
        # Do not let an unconstrained interpretation switch devices on/off.
        # Add aliases to ACTION_TERMS for additional switching formulations.
        if action != "status":
            return fail("Aktion nicht eindeutig im Originalbefehl erkannt; bitte an, aus, umschalten oder eine konfigurierte Aktion sagen.")

    for d in selected:
        permitted = set(d.get("actions") or ["on", "off", "status"]) | {"status", "toggle"}
        if action not in permitted or (action == "toggle" and not {"on", "off"}.issubset(permitted)):
            return fail(f"Aktion '{action}' ist für {d['id']} nicht freigegeben.")
    push_log("Needle 3 Routing", f"{raw_text} -> Raum: {room_id or 'global'}, Geräte: {', '.join(str(d['id']) for d in selected)}, Aktion: {action}", level="INFO")
    results = []
    for target in selected:
        did = target["id"]
        with _hardware_lock:
            effective = action
            if action == "toggle":
                live = execute_device_command(did, "status")
                if not live.get("success") or not live.get("state_verified") or live.get("state") not in ("on", "off"):
                    results.append({"success": False, "device": did, "action": "toggle", "error": "Aktueller Schaltzustand nicht verifiziert."})
                    continue
                effective = "off" if live["state"] == "on" else "on"
            result = execute_device_command(did, effective)
            if effective == "status" and result.get("success") and not result.get("state_verified"):
                result = dict(result, success=False, error="Hardware lieferte keinen verifizierbaren Schaltzustand.")
            results.append(result)
    return outcome(results)


def update_stt_health(**items):
    with _stt_health_lock:
        stt_health.update(items)


class SpeechSession:
    """Ein eigener Recognizer und Wakeword-Zustand pro Audioquelle."""
    def __init__(self, rate, label, on_command):
        self.recognizer = KaldiRecognizer(vosk_model, rate)
        self.label = label
        self.on_command = on_command
        self.wake_until = 0.0

    def feed(self, data):
        now = time.monotonic()
        if now >= self.wake_until:
            self.wake_until = 0.0
        if not self.recognizer.AcceptWaveform(data):
            return
        raw = json.loads(self.recognizer.Result()).get("text", "").strip()
        if not raw:
            return
        if get_log_config().get("log_stt_raw", False):
            push_log("STT (Roh)", f"{self.label}: {raw}", level="DEBUG")
        cleaned = clean_and_correct(raw)
        if not cleaned:
            return
        command = None
        match = None
        for word in sorted(WAKEWORDS, key=len, reverse=True):
            match = re.search(r"\b" + re.escape(word) + r"\b", cleaned)
            if match:
                break
        if match:
            command = cleaned[match.end():].strip()
            self.wake_until = 0.0 if command else now + WAKE_TIMEOUT_SECONDS
            if not command:
                push_log("Pi Mikrofon", f"Wakeword erkannt ({self.label}). Höre zu...")
        elif self.wake_until:
            command = cleaned
            self.wake_until = 0.0
        if command:
            push_log("Pi Mikrofon", f'Befehl: "{command}" ({self.label})')
            self.on_command(command)


def enqueue_command(text, microphone_id=None, source_ip=None):
    """Audio-Threads führen niemals selbst Geräteaktionen aus."""
    remote = source_ip is not None
    try:
        command_queue.put_nowait((text, microphone_id, source_ip))
    except queue.Full:
        if remote:
            with _remote_stt_lock:
                _remote_stt_stats["dropped"] += 1
                _remote_stt_stats["last_error"] = "Befehlswarteschlange voll"
        else:
            with _stt_health_lock:
                stt_health["commands_dropped"] += 1
        push_log("STT", "Befehlswarteschlange voll. Befehl verworfen.", level="WARN")
        return False
    return True


def stt_worker():
    """Alle Sprachbefehle werden seriell abgearbeitet, STT läuft parallel weiter."""
    while True:
        text, microphone_id, source_ip = command_queue.get()
        remote = source_ip is not None
        label = microphone_id or "Pi5 lokal"
        try:
            if remote:
                layout = get_layout()
                mic = microphone_from_request(layout, source_ip, microphone_id)
                if mic is None:
                    raise ValueError("Mikrofon nicht mehr registriert")
                label = mic["name"]
                room, origin = select_command_room(text, layout, mic)
                if origin in ("mehrere_raeume", "kein_mikrofonraum"):
                    with _remote_stt_lock:
                        _remote_stt_stats["unmapped"] += 1
                    push_log("Audio-Stream", f"{label}: Kein eindeutiger Zielraum; Befehl verworfen", level="WARN")
                    continue
                room_id = room.get("id") if room else None
                with _remote_stt_lock:
                    _remote_stt_stats.update(last_microphone=label, last_room=room.get("name") if room else None)
            else:
                update_stt_health(last_command=time.time())
                room_id = local_command_room(text)
                if room_id in ("unassigned", "ambiguous"):
                    push_log("Pi Mikrofon", "Kein eindeutiger Mikrofonraum; Befehl ignoriert", level="WARN")
                    continue
            result = run_needle_command(text, context_room_id=room_id)
            actions = result.get("actions_executed") or []
            summary, failed = command_summary(actions)
            if remote:
                with _remote_stt_lock:
                    _remote_stt_stats["failed" if failed else "processed"] += 1
                    if failed:
                        _remote_stt_stats["last_error"] = "Mindestens eine Geräteaktion fehlgeschlagen"
            push_log("Needle 3", f"{label}: " + summary,
                     level="WARN" if failed else "INFO")
        except Exception as exc:
            if remote:
                with _remote_stt_lock:
                    _remote_stt_stats["failed"] += 1
                    _remote_stt_stats["last_error"] = str(exc)[:300]
            push_log("Needle 3", f"{label}: Befehlsfehler: {exc}", level="ERROR")
        finally:
            command_queue.task_done()


def start_continuous_stt():
    threading.Thread(target=stt_worker, daemon=True, name="needle-command-worker").start()
    if STATUS_REFRESH_SECONDS > 0:
        threading.Thread(target=status_refresh_loop, daemon=True, name="status-poller").start()
    if not vosk_model:
        update_stt_health(status="model_missing", error="Vosk-Modell nicht verfügbar")
        return

    def supervisor():
        backoff = 1
        while True:
            try:
                device = int(STT_DEVICE) if STT_DEVICE.isdigit() else STT_DEVICE or None
                info = sd.query_devices(device, "input")
                native_rate = int(info["default_samplerate"])
                try:
                    sd.check_input_settings(device=device, samplerate=STT_RATE, channels=1, dtype="int16")
                    rate = STT_RATE
                except Exception:
                    rate = native_rate
                session = SpeechSession(rate, "Pi5 lokal", enqueue_command)
                blocksize = max(256, int(rate * 0.10))
                while not audio_queue.empty():
                    try: audio_queue.get_nowait()
                    except queue.Empty: break
                discontinuity = threading.Event()
                last_audio = time.monotonic()

                def callback(indata, frames, time_info, status):
                    if status:
                        update_stt_health(error=str(status))
                        discontinuity.set()
                    try:
                        audio_queue.put_nowait(bytes(indata))
                    except queue.Full:
                        with _stt_health_lock:
                            stt_health["audio_dropped"] += 1
                        discontinuity.set()

                with sd.RawInputStream(device=device, samplerate=rate, blocksize=blocksize,
                                       dtype="int16", channels=1, callback=callback):
                    update_stt_health(status="listening", error=None, sample_rate=rate)
                    push_log("STT", f"Lokales Mikrofon bereit ({rate} Hz)")
                    backoff = 1
                    while True:
                        if discontinuity.is_set():
                            raise RuntimeError("Audio-Unterbrechung oder Warteschlange voll")
                        try:
                            data = audio_queue.get(timeout=1)
                        except queue.Empty:
                            if time.monotonic() - last_audio > 8:
                                raise RuntimeError("Mikrofon liefert seit 8 Sekunden keine Daten")
                            continue
                        last_audio = time.monotonic()
                        update_stt_health(last_audio=time.time())
                        session.feed(data)
            except Exception as ex:
                update_stt_health(status="restarting", error=str(ex), restarts=stt_health["restarts"] + 1)
                push_log("STT", f"Mikrofon-Neustart nach Fehler: {ex}", level="WARN")
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)
    threading.Thread(target=supervisor, daemon=True, name="stt-supervisor").start()


# --- Kontinuierliche PCM-Audiostreams: Pi 3 / weitere Pis -> Pi 5 ---
# Pro Verbindung: JSON-Handshake mit Zeilenumbruch, JSON-Antwort, danach
# unkomprimiertes PCM signed 16-bit little endian, mono, ohne WAV-Header.


def _remote_stt_snapshot():
    with _remote_stt_lock:
        result = dict(_remote_stt_stats)
        streams = {mid: dict(stream) for mid, stream in _remote_audio_streams.items()}
        result.update(enabled=_remote_audio_server is not None, port=REMOTE_AUDIO_PORT,
                      queue_size=command_queue.qsize(), queue_capacity=command_queue.maxsize,
                      connected=len(streams), max_streams=REMOTE_AUDIO_MAX_STREAMS)
    layout = get_layout()
    result["microphones"] = []
    for mic in get_microphones(layout):
        stream = streams.get(mic["id"], {})
        local = mic["ip"] == "local"
        if local:
            with _stt_health_lock:
                health = dict(stt_health)
            stream = {"status": health["status"], "sample_rate": health.get("sample_rate"),
                      "last_audio": health.get("last_audio")}
        result["microphones"].append({"id": mic["id"], "name": mic["name"], "ip": mic["ip"],
            "room": (room_for_microphone(layout, mic) or {}).get("name"),
            "status": stream.get("status", "offline"), "sample_rate": stream.get("sample_rate"),
            "last_audio": stream.get("last_audio"), "bytes_received": stream.get("bytes_received", 0)})
    return result


class RemoteAudioHandler(socketserver.StreamRequestHandler):
    def setup(self):
        self.request.settimeout(8.0)
        super().setup()

    def reply(self, **data):
        self.wfile.write((json.dumps(data) + "\n").encode("utf-8"))

    def reject(self, reason):
        with _remote_stt_lock:
            _remote_stt_stats["rejected"] += 1
        self.reply(ok=False, error=reason)

    def handle(self):
        source_ip = self.client_address[0]
        mic_id = None
        registered = False
        try:
            line = self.rfile.readline(4097)
            if not line or len(line) > 4096 or not line.endswith(b"\n"):
                self.reject("invalid handshake")
                return
            try:
                header = json.loads(line)
            except (ValueError, UnicodeError):
                self.reject("invalid JSON")
                return
            if not isinstance(header, dict):
                self.reject("invalid handshake")
                return
            token = header.get("token")
            if not isinstance(token, str) or not hmac.compare_digest(token.encode("utf-8"), REMOTE_STT_TOKEN.encode("utf-8")):
                self.reject("unauthorized")
                return
            mic_id = header.get("microphone_id")
            if mic_id is not None and (not isinstance(mic_id, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{1,63}", mic_id)):
                self.reject("invalid microphone_id")
                return
            rate = header.get("sample_rate")
            if (header.get("version") != 1 or header.get("format") != "s16le" or
                    header.get("channels") != 1 or type(rate) is not int or not 16000 <= rate <= 96000):
                self.reject("unsupported audio format")
                return
            mic = microphone_from_request(get_layout(), source_ip, mic_id)
            if mic is None:
                self.reject("microphone IP or ID not registered in layout")
                return
            mic_id = mic["id"]
            with _remote_stt_lock:
                if mic_id in _remote_audio_streams:
                    self.reject("microphone already connected")
                    return
                if len(_remote_audio_streams) >= REMOTE_AUDIO_MAX_STREAMS:
                    self.reject("stream limit reached")
                    return
                _remote_audio_streams[mic_id] = {"status": "connecting", "sample_rate": rate,
                    "last_audio": None, "bytes_received": 0, "connected_since": time.time()}
                registered = True
            def on_command(text):
                with _remote_stt_lock:
                    _remote_stt_stats["received"] += 1
                    _remote_stt_stats.update(last_command=text, last_received=time.time())
                enqueue_command(text, mic_id, source_ip)
            session = SpeechSession(rate, mic["name"], on_command)
            self.reply(ok=True, microphone_id=mic_id)
            with _remote_stt_lock:
                _remote_audio_streams[mic_id]["status"] = "listening"
            push_log("Audio-Stream", f"{mic['name']} ({source_ip}) verbunden, {rate} Hz")
            block_bytes = (rate // 10) * 2
            next_check = time.monotonic() + 2
            while True:
                data = self.rfile.read(block_bytes)
                if len(data) != block_bytes:
                    break  # Kein unvollständiger Befehl nach Verbindungsabbruch.
                if time.monotonic() >= next_check:
                    if microphone_from_request(get_layout(), source_ip, mic_id) is None:
                        raise RuntimeError("Mikrofon-Zuordnung entfernt oder geändert")
                    next_check = time.monotonic() + 2
                with _remote_stt_lock:
                    stream = _remote_audio_streams[mic_id]
                    stream["last_audio"] = time.time()
                    stream["bytes_received"] += len(data)
                session.feed(data)
        except Exception as exc:
            with _remote_stt_lock:
                _remote_stt_stats["last_error"] = str(exc)[:300]
                if registered:
                    _remote_stt_stats["stream_errors"] += 1
            push_log("Audio-Stream", f"{source_ip}: {exc}", level="WARN")
        finally:
            if registered:
                with _remote_stt_lock:
                    _remote_audio_streams.pop(mic_id, None)
                push_log("Audio-Stream", f"{mic_id}: Verbindung beendet")


class RemoteAudioServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, address, handler):
        self.slots = threading.BoundedSemaphore(REMOTE_AUDIO_MAX_STREAMS + 4)
        super().__init__(address, handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def start_remote_audio():
    global _remote_audio_server
    if not REMOTE_STT_TOKEN or vosk_model is None:
        reason = "REMOTE_STT_TOKEN fehlt" if not REMOTE_STT_TOKEN else "Vosk-Modell fehlt"
        with _remote_stt_lock:
            _remote_stt_stats["last_error"] = reason
        push_log("Audio-Stream", reason, level="WARN")
        return
    try:
        _remote_audio_server = RemoteAudioServer((REMOTE_AUDIO_HOST, REMOTE_AUDIO_PORT), RemoteAudioHandler)
    except OSError as exc:
        with _remote_stt_lock:
            _remote_stt_stats["last_error"] = str(exc)
        push_log("Audio-Stream", f"Server konnte nicht starten: {exc}", level="ERROR")
        return
    threading.Thread(target=_remote_audio_server.serve_forever, daemon=True, name="audio-stream-server").start()
    push_log("Audio-Stream", f"TCP-Empfänger bereit: {REMOTE_AUDIO_HOST}:{REMOTE_AUDIO_PORT}")


@app.route("/api/remote-stt/status", methods=["GET"])
def api_remote_stt_status():
    return jsonify(_remote_stt_snapshot())


@app.route("/api/remote-stt/command", methods=["POST"])
def api_remote_stt_command():
    return jsonify({"error": "Text-STT deaktiviert; TCP-Audiostream verwenden"}), 410


# --- API Routes ---

@app.route("/")
def index():
    return Response(HTML_TEMPLATE, mimetype="text/html")


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify({
        "devices": get_devices(),
        "states": get_states(),
        "layout": get_layout(),
        "needle_config": get_needle_config(),
        "log_config": get_log_config()
    })


@app.route("/api/status/refresh", methods=["POST"])
def api_status_refresh():
    data = request.get_json(silent=True) or {}
    device_id = data.get("device_id")
    if device_id is not None and not isinstance(device_id, str):
        return jsonify({"error": "Ungültige Geräte-ID"}), 400
    return jsonify(refresh_device_states([device_id] if device_id else None))


@app.route("/api/stt/health", methods=["GET"])
def api_stt_health():
    with _stt_health_lock:
        result = dict(stt_health, audio_queue_size=audio_queue.qsize(), command_queue_size=command_queue.qsize())
    mic = local_microphone()
    result["local_microphone"] = mic.get("name") if mic else None
    result["local_room"] = (room_for_microphone(get_layout(), mic) or {}).get("name") if mic else None
    return jsonify(result)


@app.route("/api/logs", methods=["GET"])
def api_logs():
    since_id = request.args.get("since", 0, type=int)
    level_filter = request.args.get("level", "").upper()
    with _log_lock:
        if since_id:
            filtered = [l for l in system_logs if l["id"] > since_id]
        else:
            filtered = list(system_logs)

    if level_filter and level_filter in LEVEL_WEIGHTS:
        min_w = LEVEL_WEIGHTS[level_filter]
        filtered = [l for l in filtered if LEVEL_WEIGHTS.get(l.get("level", "INFO"), 20) >= min_w]

    # STATES WERDEN IMMER MITGELIEFERT!
    return jsonify({
        "logs": filtered,
        "latest_id": filtered[-1]["id"] if filtered else 0,
        "states": get_states()
    })


@app.route("/api/logs/clear", methods=["POST"])
def api_logs_clear():
    with _log_lock:
        system_logs.clear()
    return jsonify({"success": True})


@app.route("/api/log_settings", methods=["GET", "POST"])
def api_log_settings():
    if request.method == "POST":
        data = request.json or {}
        cfg = get_log_config()
        cfg.update(data)
        save_json(LOG_CONFIG_FILE, cfg)
        apply_vosk_log_level()
        push_log("System", f"Log-Einstellungen: Level={cfg.get('log_level')}, RawSTT={cfg.get('log_stt_raw')}", level="INFO")
        return jsonify({"success": True, "config": cfg})
    return jsonify(get_log_config())


@app.route("/api/device/execute", methods=["POST"])
def api_execute():
    data = request.json or {}
    dev_id = data.get("device_id")
    action = data.get("action")
    params = data.get("params", {})

    if not dev_id or not isinstance(dev_id, str):
        return jsonify({"error": "Geräte-ID fehlt"}), 400
    if not action or action == "toggle":
        curr = get_states().get(dev_id, "off")
        action = "off" if curr == "on" else "on"

    with _hardware_lock:
        res = execute_device_command(dev_id, action, params)

    push_log("Web-UI", f"{dev_id} -> {action}", level="INFO")
    return jsonify({"result": res, "states": get_states()})


@app.route("/api/needle/chat", methods=["POST"])
def api_chat():
    data = request.json or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Leerer Text"}), 400

    cleaned = clean_and_correct(text)
    push_log("Chat-Input", text, level="INFO")

    outcome = run_needle_command(cleaned)

    summary, failed = command_summary(outcome.get("actions_executed") or [])
    push_log("Needle 3", summary, level="WARN" if failed else "INFO")

    return jsonify(outcome)


@app.route("/api/stt/config", methods=["GET"])
def api_get_stt_config():
    bl_text = ""
    if os.path.exists(BLACKLIST_FILE):
        with open(BLACKLIST_FILE, "r", encoding="utf-8") as f:
            bl_text = f.read()

    rep_text = ""
    if os.path.exists(REPLACEMENTS_FILE):
        with open(REPLACEMENTS_FILE, "r", encoding="utf-8") as f:
            rep_text = f.read()

    return jsonify({"blacklist": bl_text, "replacements": rep_text})


@app.route("/api/stt/config", methods=["POST"])
def api_save_stt_config():
    data = request.json or {}
    bl_content = data.get("blacklist", "")
    rep_content = data.get("replacements", "")

    with open(BLACKLIST_FILE, "w", encoding="utf-8") as f:
        f.write(bl_content.strip() + "\n" if bl_content.strip() else "")

    with open(REPLACEMENTS_FILE, "w", encoding="utf-8") as f:
        f.write(rep_content.strip() + "\n" if rep_content.strip() else "")

    push_log("System", "STT-Filter gespeichert.", level="INFO")
    return jsonify({"success": True})


@app.route("/api/scripts", methods=["GET"])
def api_list_scripts():
    files = []
    if os.path.exists(SCRIPTS_DIR):
        for fname in sorted(os.listdir(SCRIPTS_DIR)):
            if fname.endswith(".py"):
                fpath = os.path.join(SCRIPTS_DIR, fname)
                files.append({
                    "name": fname,
                    "size": os.path.getsize(fpath),
                    "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(fpath)))
                })
    return jsonify({"scripts": files})


@app.route("/api/scripts/get", methods=["GET"])
def api_get_script():
    name = request.args.get("name", "")
    safe_name = os.path.basename(name)
    fpath = os.path.join(SCRIPTS_DIR, safe_name)
    if not os.path.exists(fpath):
        return jsonify({"error": "Datei nicht gefunden"}), 404

    with open(fpath, "r", encoding="utf-8") as f:
        content = f.read()
    return jsonify({"name": safe_name, "content": content})


@app.route("/api/scripts/save", methods=["POST"])
def api_save_script():
    data = request.json or {}
    name = data.get("name", "").strip()
    content = data.get("content", "")

    if not name.endswith(".py"):
        name += ".py"
    safe_name = os.path.basename(name)
    fpath = os.path.join(SCRIPTS_DIR, safe_name)

    with open(fpath, "w", encoding="utf-8") as f:
        f.write(content)

    try:
        os.chmod(fpath, 0o755)
    except Exception:
        pass

    push_log("System", f"Tool-Skript '{safe_name}' gespeichert.", level="INFO")
    return jsonify({"success": True, "name": safe_name})


@app.route("/api/scripts/delete", methods=["POST"])
def api_delete_script():
    data = request.json or {}
    name = data.get("name", "").strip()
    safe_name = os.path.basename(name)
    fpath = os.path.join(SCRIPTS_DIR, safe_name)

    if os.path.exists(fpath):
        os.remove(fpath)
        push_log("System", f"Tool-Skript '{safe_name}' geloescht.", level="INFO")
        return jsonify({"success": True})
    return jsonify({"error": "Datei existiert nicht"}), 404


@app.route("/api/terminal/run", methods=["POST"])
def api_terminal_run():
    data = request.json or {}
    cmd = data.get("command", "").strip()
    if not cmd:
        return jsonify({"error": "Kein Befehl angegeben"}), 400

    push_log("Terminal", f"$ {cmd}", level="INFO")
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=45,
            cwd=BASE_DIR,
            env=get_venv_env()
        )
        return jsonify({
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode
        })
    except subprocess.TimeoutExpired:
        return jsonify({"stderr": "Fehler: Befehl hat das Timeout (45s) ueberschritten.", "returncode": -1})
    except Exception as ex:
        return jsonify({"stderr": str(ex), "returncode": -1})


@app.route("/api/layout/save", methods=["POST"])
def api_save_layout():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Grundriss muss ein JSON-Objekt sein"}), 400
    if "microphones" in data:
        try:
            data["microphones"] = validate_microphones(data["microphones"])
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    save_json(LAYOUT_FILE, data)
    push_log("System", "Grundriss-Layout gespeichert.", level="INFO")
    return jsonify({"success": True})


@app.route("/api/devices/save", methods=["POST"])
def api_save_devices():
    req_data = request.json or {}
    devices_data = req_data.get("devices", [])
    needle_cfg = req_data.get("needle_config", {})

    save_json(DEVICES_FILE, devices_data)
    save_json(NEEDLE_CONFIG_FILE, needle_cfg)

    current_states = get_states()
    valid_ids = {d["id"] for d in devices_data}
    cleaned_states = {k: v for k, v in current_states.items() if k in valid_ids}

    for d in devices_data:
        if d["id"] not in cleaned_states:
            cleaned_states[d["id"]] = "unknown"

    save_json(STATE_FILE, cleaned_states)

    layout = get_layout()
    layout["placements"] = [p for p in layout.get("placements", []) if p.get("device_id") in valid_ids]
    save_json(LAYOUT_FILE, layout)

    push_log("System", "Geraete-Konfiguration gespeichert.", level="INFO")
    return jsonify({"success": True, "states": cleaned_states, "layout": layout, "needle_config": needle_cfg})


# --- Frontend HTML / JS ---

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="de" class="h-full bg-slate-950 text-slate-100">
<head>
  <meta charset="UTF-8">
  <title>Smart Home OS - Canvas & Needle</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
  <style>
    :root {
      --ui-scale: 1;
      --dev-tile-size: 64px;
      --dev-font-size: 9px;
    }
    html {
      font-size: calc(14px * var(--ui-scale));
    }
    .glow-on {
      box-shadow: 0 0 25px rgba(250, 204, 21, 0.65);
      border-color: #facc15;
    }
    .grid-bg {
      background-size: 20px 20px;
      background-image: 
        linear-gradient(to right, rgba(255, 255, 255, 0.05) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(255, 255, 255, 0.05) 1px, transparent 1px);
    }
    .touch-none {
      touch-action: none !important;
    }
    .resize-handle {
      width: 28px;
      height: 28px;
      position: absolute;
      right: 0px;
      bottom: 0px;
      cursor: se-resize;
      touch-action: none;
    }
    .device-tile {
      width: var(--dev-tile-size);
      height: var(--dev-tile-size);
      font-size: var(--dev-font-size);
    }
  </style>
</head>
<body class="h-full flex flex-col font-sans select-none overflow-hidden touch-none">

  <!-- Audio-Stream-Empfängerfenster -->
  <div id="remoteSttModal" class="hidden fixed inset-0 bg-slate-950/85 backdrop-blur-sm z-50 flex items-center justify-center p-4">
    <div class="bg-slate-900 border border-slate-700 rounded-2xl max-w-xl w-full p-5 text-sm shadow-2xl">
      <div class="flex justify-between items-center mb-4"><h2 class="font-bold text-lg text-white"><i class="fa-solid fa-network-wired text-emerald-400 mr-2"></i>Mikrofon-Audiostreams</h2>
        <button onclick="closeRemoteSttModal()" class="text-slate-400 hover:text-white" aria-label="Schließen"><i class="fa-solid fa-xmark"></i></button></div>
      <p class="text-slate-400 mb-3">Empfängt kontinuierliche PCM-Audiostreams. Der Pi 5 erkennt Sprache und Wakewords für jedes Mikrofon separat.</p>
      <div id="remoteSttStatus" class="bg-slate-950 rounded-xl p-3 whitespace-pre-wrap font-mono text-xs text-slate-200">Lade Status…</div>
      <div class="mt-4 flex justify-between items-center gap-2">
        <div><h3 class="font-bold text-amber-300">Mikrofone und Räume</h3>
          <p class="text-xs text-slate-400">Mikrofone im Grundriss platzieren. Der Pi 5 erkennt den Sender automatisch anhand seiner LAN-IP.</p></div>
        <div class="flex gap-2"><button onclick="openLocalPi5MicrophoneEditor()" class="px-3 py-2 shrink-0 rounded-lg bg-cyan-600 text-white font-bold text-xs">+ Pi5 lokal</button><button onclick="openMicrophoneEditor()" class="px-3 py-2 shrink-0 rounded-lg bg-amber-500 text-slate-950 font-bold text-xs">+ Mikrofon</button></div>
      </div>
      <div id="remoteMicrophoneList" class="space-y-2 mt-2 max-h-40 overflow-y-auto"></div>
      <p class="text-slate-400 mt-4 mb-1">TCP-Ziel für stream.py (Pi 3 und weitere Pis):</p>
      <div class="bg-slate-950 p-3 rounded-xl font-mono text-emerald-300 text-xs select-text break-all" id="remoteSttUrl"></div>
      <p class="text-slate-400 mt-3 text-xs">Auf dem Pi 5 muss REMOTE_STT_TOKEN gesetzt sein. Auf dem Pi 3B denselben Schlüssel als TARGET_TOKEN hinterlegen. Audio und Token sind bei TCP unverschlüsselt. Nur im vertrauenswürdigen LAN oder über einen verschlüsselten Tunnel betreiben.</p>
      <div class="flex justify-end gap-2 mt-4"><button onclick="closeRemoteSttModal();setMode('edit')" class="px-3 py-2 bg-blue-700 hover:bg-blue-600 rounded-lg">Zum Grundriss</button><button onclick="refreshRemoteSttStatus()" class="px-3 py-2 bg-slate-700 hover:bg-slate-600 rounded-lg">Aktualisieren</button><button onclick="closeRemoteSttModal()" class="px-3 py-2 bg-amber-500 text-slate-950 font-bold rounded-lg">Schließen</button></div>
    </div>
  </div>

  <!-- Mikrofon erstellen/bearbeiten (nur Zuordnung, keine Änderung am Pi3) -->
  <div id="microphoneModal" class="hidden fixed inset-0 bg-slate-950/85 z-[70] flex items-center justify-center p-4">
    <div class="bg-slate-900 border border-slate-700 rounded-2xl w-full max-w-md p-5 shadow-2xl text-sm">
      <h2 class="text-white text-lg font-bold mb-3"><i class="fa-solid fa-microphone text-amber-400 mr-2"></i>Mikrofon</h2>
      <label class="block text-xs text-slate-400 mb-1">Name</label>
      <input id="micFormName" class="w-full bg-slate-950 border border-slate-700 rounded-xl p-2.5 mb-3 text-white" placeholder="Mikrofon Wohnzimmer" maxlength="80">
      <label class="block text-xs text-slate-400 mb-1">Eindeutige ID</label>
      <input id="micFormId" class="w-full bg-slate-950 border border-slate-700 rounded-xl p-2.5 mb-3 font-mono text-white" placeholder="pi3_wohnzimmer" maxlength="64">
      <label class="block text-xs text-slate-400 mb-1">IP des sendenden Raspberry Pi oder local für das Pi5-Mikrofon</label>
      <input id="micFormIp" class="w-full bg-slate-950 border border-slate-700 rounded-xl p-2.5 text-white font-mono" placeholder="192.168.0.159 oder local" maxlength="45">
      <p class="text-xs text-slate-400 mt-2">Für das lokale Mikrofon des Pi 5 <code>local</code> eingeben, für externe Mikrofone ihre IP. Danach im Grundriss platzieren. Die Kachelmitte bestimmt den Raum.</p>
      <p id="micFormError" class="text-xs text-rose-400 mt-2"></p>
      <div class="flex justify-end gap-2 mt-4">
        <button onclick="closeMicrophoneEditor()" class="px-3 py-2 bg-slate-700 rounded-lg">Abbrechen</button>
        <button onclick="saveMicrophoneEditor()" class="px-4 py-2 bg-emerald-600 rounded-lg font-bold">Speichern</button>
      </div>
    </div>
  </div>

  <!-- Header -->
  <header class="h-14 border-b border-slate-800 bg-slate-900/90 px-3 flex items-center justify-between z-30 shrink-0 gap-2 overflow-x-auto">
    <div class="flex items-center gap-2 shrink-0">
      <div class="w-8 h-8 rounded-lg bg-amber-500/20 text-amber-400 flex items-center justify-center font-bold">
        <i class="fa-solid fa-house-signal"></i>
      </div>
      <h1 class="font-bold tracking-wide text-sm md:text-base text-white hidden sm:inline">Home Canvas</h1>
    </div>

    <div class="flex items-center gap-1.5 shrink-0">
      <div class="flex bg-slate-800 p-1 rounded-xl border border-slate-700 text-xs font-semibold">
        <button id="btnModeLive" onclick="setMode('live')" class="px-3 py-1.5 rounded-lg bg-amber-500 text-slate-950 font-bold transition">Steuerung</button>
        <button id="btnModeEdit" onclick="setMode('edit')" class="px-3 py-1.5 rounded-lg text-slate-400 hover:text-white transition">Grundriss</button>
      </div>

      <button onclick="openConsoleModal()" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold flex items-center gap-1.5 transition">
        <i class="fa-solid fa-terminal text-emerald-400"></i>
        <span class="hidden md:inline">Konsole & Logs</span>
      </button>

      <button onclick="openTabletSettingsModal()" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold flex items-center gap-1.5 transition">
        <i class="fa-solid fa-tablet-screen-button text-amber-400"></i>
        <span class="hidden md:inline">Tablet & Ansicht</span>
      </button>

      <button onclick="refreshStatusNow()" title="Aktuelle Hardware-Zustände abfragen" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-emerald-300 border border-slate-700 text-xs font-semibold"><i class="fa-solid fa-arrows-rotate"></i> <span class="hidden md:inline">Status prüfen</span></button>

       <button onclick="openDeviceEditor()" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold flex items-center gap-1.5 transition">
        <i class="fa-solid fa-sliders text-blue-400"></i>
        <span class="hidden lg:inline">Geraete</span>
      </button>

      <button onclick="openScriptsEditor()" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold flex items-center gap-1.5 transition">
        <i class="fa-brands fa-python text-blue-400"></i>
        <span class="hidden xl:inline">Tool-Skripte</span>
      </button>

       <button onclick="openRemoteSttModal()" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold flex items-center gap-1.5 transition">
         <i class="fa-solid fa-network-wired text-emerald-400"></i>
         <span class="hidden lg:inline">Audio-Streams</span>
       </button>

      <button onclick="openSttEditor()" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-semibold flex items-center gap-1.5 transition">
        <i class="fa-solid fa-spell-check text-rose-400"></i>
        <span class="hidden xl:inline">STT-Filter</span>
      </button>

      <button id="btnSaveLayout" onclick="saveLayout()" class="hidden px-3.5 py-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold items-center gap-1.5 shadow transition">
        <i class="fa-solid fa-floppy-disk"></i> Plan sichern
      </button>

      <button onclick="toggleSidebar()" class="px-2.5 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 text-xs font-semibold flex items-center gap-1">
        <i class="fa-solid fa-comments"></i>
      </button>
    </div>
  </header>

  <!-- Main View Area -->
  <div class="flex-1 flex overflow-hidden relative">
    
    <!-- Linke Geräte-Palette -->
    <aside id="devicePalette" class="hidden w-72 border-r border-slate-800 bg-slate-900/95 flex flex-col z-20 shrink-0">
      <div class="p-3 border-b border-slate-800 flex items-center justify-between">
        <span class="text-xs font-bold uppercase tracking-wider text-slate-300">Geraete</span>
        <button onclick="addRoom()" class="px-2 py-1 bg-amber-500/10 text-amber-400 hover:bg-amber-500 hover:text-slate-950 rounded-lg text-xs font-bold transition">
          <i class="fa-solid fa-plus mr-1"></i> Raum
        </button>
      </div>
      <div id="paletteDeviceList" class="flex-1 overflow-y-auto p-3 space-y-2"></div>
    </aside>

    <!-- Canvas Viewport -->
    <main class="flex-1 relative overflow-hidden grid-bg touch-none" id="viewport">
      <div id="zoomContainer" class="absolute origin-top-left transition-transform duration-75">
        <div id="canvas" class="relative min-w-[1200px] min-h-[900px] border border-dashed border-slate-800/80 rounded-3xl bg-slate-900/30"></div>
      </div>

      <!-- Zoom-Buttons -->
      <div class="absolute bottom-4 left-4 flex items-center gap-1.5 bg-slate-900/90 border border-slate-700 rounded-2xl p-1.5 shadow-2xl z-20 backdrop-blur">
        <button onclick="zoomStep(-0.15)" class="w-9 h-9 rounded-xl bg-slate-800 hover:bg-slate-700 active:scale-95 text-white flex items-center justify-center font-bold text-base transition">
          <i class="fa-solid fa-minus"></i>
        </button>
        <button onclick="resetZoomPan()" id="zoomLevelDisplay" class="px-2.5 h-9 rounded-xl bg-slate-800/60 text-slate-300 font-mono text-xs font-bold flex items-center justify-center">
          100%
        </button>
        <button onclick="zoomStep(0.15)" class="w-9 h-9 rounded-xl bg-slate-800 hover:bg-slate-700 active:scale-95 text-white flex items-center justify-center font-bold text-base transition">
          <i class="fa-solid fa-plus"></i>
        </button>
        <button onclick="fitCanvasToScreen()" title="Ansicht einpassen" class="w-9 h-9 rounded-xl bg-slate-800 hover:bg-slate-700 active:scale-95 text-amber-400 flex items-center justify-center font-bold text-xs transition">
          <i class="fa-solid fa-expand"></i>
        </button>
      </div>
    </main>

    <!-- Rechte Leiste -->
    <aside id="rightSidebar" class="w-80 md:w-96 border-l border-slate-800 bg-slate-900/90 flex flex-col z-20 shrink-0 transition-all duration-300">
      <div class="p-3 border-b border-slate-800 flex items-center justify-between">
        <div class="flex items-center gap-2">
          <span class="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse"></span>
          <span class="text-xs font-bold tracking-wider text-slate-300 uppercase">Sprach- & Textbefehle</span>
        </div>
        <div class="flex items-center gap-1.5">
          <button onclick="openConsoleModal()" title="Vollbild-Konsole öffnen" class="text-[11px] text-emerald-400 hover:text-emerald-300 px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/20 font-bold">
            <i class="fa-solid fa-terminal mr-1"></i> Konsole
          </button>
          <button onclick="toggleSidebar()" class="text-slate-400 hover:text-white md:hidden ml-1">
            <i class="fa-solid fa-xmark"></i>
          </button>
        </div>
      </div>

      <div id="chatLog" class="flex-1 overflow-y-auto p-3 space-y-2.5 text-xs">
        <div class="p-3 bg-slate-800/80 rounded-xl border border-slate-700/60 text-slate-300">
          <i class="fa-solid fa-circle-info text-amber-400 mr-1"></i> Sag z. B. <i>"Computer alle Lampen an"</i> oder tippe unten einen Befehl ein.
        </div>
      </div>

      <div class="p-3 border-t border-slate-800 bg-slate-900">
        <div class="flex gap-2">
          <input id="chatInput" type="text" placeholder="Befehl an Needle schreiben..." 
                 class="flex-1 bg-slate-950 border border-slate-700 rounded-xl px-3 py-2.5 text-xs text-white focus:outline-none focus:border-amber-400"
                 onkeydown="if(event.key==='Enter') sendTextCommand()">
          <button onclick="sendTextCommand()" class="px-3.5 bg-amber-500 hover:bg-amber-400 active:scale-95 text-slate-950 font-bold rounded-xl text-xs transition">
            <i class="fa-solid fa-paper-plane"></i>
          </button>
        </div>
      </div>
    </aside>
  </div>

  <!-- Device Context Action Menu -->
  <div id="deviceActionMenu" class="hidden fixed bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl p-2.5 z-50 text-xs flex flex-col gap-1.5 min-w-[170px]">
    <div id="actionMenuTitle" class="font-bold text-slate-300 px-2 py-1 border-b border-slate-800 flex justify-between items-center">
      <span>Aktionen</span>
      <button onclick="closeActionMenu()" class="text-slate-500 hover:text-white"><i class="fa-solid fa-xmark"></i></button>
    </div>
    <div id="actionMenuButtons" class="flex flex-col gap-1 mt-1"></div>
  </div>

  <!-- SYSTEM-KONSOLE & LIVE-LOG MODAL -->
  <div id="consoleModal" class="hidden fixed inset-0 bg-slate-950/85 backdrop-blur-sm z-50 flex items-center justify-center p-3 sm:p-5">
    <div class="bg-slate-900 border border-slate-800 w-full max-w-5xl rounded-3xl p-5 shadow-2xl flex flex-col h-[90vh]">
      <div class="flex items-center justify-between pb-3 border-b border-slate-800">
        <div class="flex items-center gap-2">
          <div class="w-8 h-8 rounded-xl bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold">
            <i class="fa-solid fa-terminal"></i>
          </div>
          <div>
            <h2 class="font-bold text-base text-white">Live-Systemkonsole & Log-Steuerung</h2>
            <span class="text-[11px] text-slate-400">Konfiguriere genau, wie viel protokolliert werden soll.</span>
          </div>
        </div>
        <button onclick="closeConsoleModal()" class="text-slate-400 hover:text-white p-2"><i class="fa-solid fa-xmark text-xl"></i></button>
      </div>

      <div class="py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div class="flex items-center gap-1.5 flex-wrap">
          <span class="text-slate-500 font-bold mr-1">Log-Level:</span>
          <button onclick="setLogLevelBackend('OFF')" id="filterBtnOFF" class="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300">AUS (OFF)</button>
          <button onclick="setLogLevelBackend('ERROR')" id="filterBtnERROR" class="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300">ERROR</button>
          <button onclick="setLogLevelBackend('WARN')" id="filterBtnWARN" class="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300">WARN</button>
          <button onclick="setLogLevelBackend('INFO')" id="filterBtnINFO" class="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300">INFO</button>
          <button onclick="setLogLevelBackend('DEBUG')" id="filterBtnDEBUG" class="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300">DEBUG</button>
        </div>

        <div class="flex items-center gap-3">
          <input id="consoleSearchInput" oninput="renderConsoleLogs()" type="text" placeholder="Suche..." 
                 class="bg-slate-950 border border-slate-700 px-3 py-1 rounded-xl text-xs text-white focus:outline-none focus:border-emerald-400 w-36">
          <label class="flex items-center gap-1.5 text-slate-400 cursor-pointer text-xs">
            <input type="checkbox" id="autoScrollCheck" checked class="rounded border-slate-700"> Auto-Scroll
          </label>
          <button onclick="clearSystemLogs()" class="px-2.5 py-1 bg-rose-500/10 hover:bg-rose-500 text-rose-400 hover:text-white rounded-lg transition font-semibold">
            <i class="fa-solid fa-trash-can mr-1"></i> Leeren
          </button>
        </div>
      </div>

      <div id="fullConsoleOutput" class="flex-1 bg-black/90 border border-slate-800 rounded-2xl p-3 my-3 font-mono text-xs overflow-y-auto text-slate-200 select-text space-y-1 leading-relaxed"></div>

      <div class="pt-3 border-t border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div class="flex items-center gap-4 flex-wrap">
          <label class="flex items-center gap-2 cursor-pointer text-slate-300">
            <input type="checkbox" id="chkTerminalLogging" onchange="updateLogSettings()" class="rounded border-slate-700">
            <span>Terminal-Ausgabe aktiv</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer text-slate-300">
            <input type="checkbox" id="chkSttRaw" onchange="updateLogSettings()" class="rounded border-slate-700">
            <span class="text-rose-400">Jedes Geräusch mitschreiben (Raw STT)</span>
          </label>
          <label class="flex items-center gap-2 cursor-pointer text-slate-300">
            <input type="checkbox" id="chkVoskVerbose" onchange="updateLogSettings()" class="rounded border-slate-700">
            <span>Vosk C++ Logs</span>
          </label>
        </div>
      </div>
    </div>
  </div>

  <!-- TABLET- & ANSICHTS-EINSTELLUNGEN MODAL -->
  <div id="tabletSettingsModal" class="hidden fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
    <div class="bg-slate-900 border border-slate-800 w-full max-w-lg rounded-3xl p-6 shadow-2xl flex flex-col space-y-5">
      <div class="flex items-center justify-between pb-3 border-b border-slate-800">
        <div class="flex items-center gap-2">
          <div class="w-8 h-8 rounded-xl bg-amber-500/20 text-amber-400 flex items-center justify-center font-bold">
            <i class="fa-solid fa-tablet-screen-button"></i>
          </div>
          <h2 class="font-bold text-base text-white">Tablet & Ansichts-Optionen</h2>
        </div>
        <button onclick="closeTabletSettingsModal()" class="text-slate-400 hover:text-white"><i class="fa-solid fa-xmark text-lg"></i></button>
      </div>

      <div class="space-y-4 text-xs">
        <div>
          <div class="flex justify-between items-center mb-1.5">
            <label class="font-bold text-slate-200">Gesamte Oberfläche skalieren</label>
            <span id="labelUiScale" class="text-amber-400 font-mono font-bold">100%</span>
          </div>
          <input type="range" id="inputUiScale" min="0.75" max="1.35" step="0.05" value="1.0"
                 oninput="onUiScaleChange(this.value)" class="w-full accent-amber-500">
        </div>

        <div>
          <div class="flex justify-between items-center mb-1.5">
            <label class="font-bold text-slate-200">Kachel-Größe (Touch-Fläche)</label>
            <span id="labelDevSize" class="text-amber-400 font-mono font-bold">64px</span>
          </div>
          <input type="range" id="inputDevSize" min="54" max="96" step="2" value="64"
                 oninput="onDevSizeChange(this.value)" class="w-full accent-amber-500">
        </div>

        <div class="p-3 bg-slate-950 rounded-2xl border border-slate-800 flex items-center justify-between">
          <div>
            <div class="font-bold text-slate-200">Vibrations-Feedback</div>
            <div class="text-[10px] text-slate-500">Kurze Vibration beim Antippen von Kacheln.</div>
          </div>
          <input type="checkbox" id="chkHaptic" onchange="saveTabletConfig()" class="w-5 h-5 accent-amber-500 rounded">
        </div>
      </div>

      <div class="pt-3 border-t border-slate-800 flex justify-end">
        <button onclick="closeTabletSettingsModal()" class="px-5 py-2.5 bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold rounded-xl text-xs transition">
          Fertig & Schließen
        </button>
      </div>
    </div>
  </div>

  <!-- Device Modal -->
  <div id="deviceModal" class="hidden fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-3 sm:p-5">
    <div class="bg-slate-900 border border-slate-800 w-full max-w-4xl rounded-3xl p-5 shadow-2xl flex flex-col max-h-[92vh]">
      <div class="flex items-center justify-between pb-3 border-b border-slate-800">
        <div>
          <h2 class="font-bold text-base text-white flex items-center gap-2">
            <i class="fa-solid fa-sliders text-amber-400"></i> Geraete- & Tool-Konfigurator
          </h2>
          <span class="text-[11px] text-slate-400">Passe Geraete, Rufnamen und Aktionen an.</span>
        </div>
        <button onclick="closeDeviceEditor()" class="text-slate-400 hover:text-white"><i class="fa-solid fa-xmark text-lg"></i></button>
      </div>
      <div class="flex-1 overflow-y-auto py-3 space-y-4 text-xs pr-1">
        <div class="p-3.5 bg-slate-950 border border-slate-800 rounded-2xl space-y-2">
          <label class="text-xs font-bold text-amber-400">Globale Needle-Tool-Beschreibung</label>
          <textarea id="globalToolDescInput" rows="2" class="w-full bg-slate-900 border border-slate-700 px-3 py-2 rounded-xl text-xs text-amber-200 font-mono"></textarea>
        </div>
        <div class="p-3.5 bg-slate-950 border border-slate-800 rounded-2xl space-y-2">
          <label class="text-xs font-bold text-emerald-400 block">Feste Needle-Status-Tools</label>
          <p class="text-[11px] text-slate-400">Optional: Name und Geräte-ID angeben. Diese Tools lesen ausschließlich den Live-Status, ohne Geräte umzuschalten.</p>
          <div id="hardcodedToolsList" class="space-y-2"></div>
          <button onclick="addHardcodedTool()" class="px-3 py-1.5 rounded-lg bg-slate-800 text-white text-xs">+ Status-Tool hinzufügen</button>
        </div>
        <div id="deviceList" class="space-y-4"></div>
      </div>
      <div class="pt-3 border-t border-slate-800 flex justify-between items-center">
        <button onclick="addNewDevice()" class="px-3.5 py-2 bg-slate-800 hover:bg-slate-700 text-white rounded-xl text-xs font-semibold">+ Neues Geraet</button>
        <button onclick="saveDevices()" class="px-5 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl text-xs font-bold shadow">Speichern</button>
      </div>
    </div>
  </div>

  <!-- Scripts Modal -->
  <div id="scriptsModal" class="hidden fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-3 sm:p-5">
    <div class="bg-slate-900 border border-slate-800 w-full max-w-5xl rounded-3xl p-5 shadow-2xl flex flex-col h-[90vh]">
      <div class="flex items-center justify-between pb-3 border-b border-slate-800">
        <h2 class="font-bold text-base text-white"><i class="fa-brands fa-python text-blue-400 mr-2"></i>Tool-Skripte Editor (/tool_scripte/)</h2>
        <button onclick="closeScriptsEditor()" class="text-slate-400 hover:text-white"><i class="fa-solid fa-xmark text-lg"></i></button>
      </div>
      <div class="flex-1 flex flex-col md:flex-row overflow-hidden gap-3 py-3">
        <div class="w-full md:w-64 border border-slate-800 rounded-2xl bg-slate-950/60 p-2.5 flex flex-col h-40 md:h-auto">
          <div class="flex items-center justify-between mb-2">
            <span class="text-xs font-bold uppercase text-slate-400">Dateien</span>
            <button onclick="newScriptTemplate()" class="px-2 py-1 bg-blue-600 hover:bg-blue-500 text-white rounded text-[11px] font-bold">+ Neu</button>
          </div>
          <div id="scriptFilesList" class="flex-1 overflow-y-auto space-y-1"></div>
        </div>
        <div class="flex-1 flex flex-col border border-slate-800 rounded-2xl bg-slate-950/80 p-3">
          <div class="flex items-center justify-between gap-3 mb-2">
            <input id="scriptFileName" type="text" class="bg-slate-900 border border-slate-700 px-2.5 py-1 rounded-lg text-xs font-mono text-amber-300 w-48">
            <div class="flex items-center gap-2">
              <button onclick="deleteCurrentScript()" class="px-3 py-1 bg-rose-500/10 hover:bg-rose-500 text-rose-400 hover:text-white rounded-lg text-xs font-semibold">Loeschen</button>
              <button onclick="saveCurrentScript()" class="px-4 py-1 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-bold">Speichern</button>
            </div>
          </div>
          <textarea id="scriptCodeEditor" spellcheck="false" class="flex-1 bg-slate-900/90 border border-slate-800 rounded-xl p-3 font-mono text-xs text-slate-100 resize-none leading-relaxed"></textarea>
        </div>
      </div>
    </div>
  </div>

  <!-- STT Filter Modal -->
  <div id="sttModal" class="hidden fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
    <div class="bg-slate-900 border border-slate-800 w-full max-w-3xl rounded-3xl p-5 shadow-2xl flex flex-col max-h-[90vh]">
      <div class="flex items-center justify-between pb-3 border-b border-slate-800">
        <h2 class="font-bold text-base text-white"><i class="fa-solid fa-spell-check text-rose-400 mr-2"></i>STT-Filter</h2>
        <button onclick="closeSttEditor()" class="text-slate-400 hover:text-white"><i class="fa-solid fa-xmark text-lg"></i></button>
      </div>
      <div class="flex-1 overflow-y-auto py-4 space-y-4 text-xs pr-1">
        <div>
          <label class="font-bold text-amber-400 text-xs block mb-1">Wort-Ersetzungen (replacements.txt)</label>
          <textarea id="sttReplacementsInput" rows="7" class="w-full bg-slate-950 border border-slate-800 rounded-xl p-3 font-mono text-xs text-amber-200"></textarea>
        </div>
        <div>
          <label class="font-bold text-rose-400 text-xs block mb-1">Ignorierte Woerter (blacklist.txt)</label>
          <textarea id="sttBlacklistInput" rows="4" class="w-full bg-slate-950 border border-slate-800 rounded-xl p-3 font-mono text-xs text-rose-200"></textarea>
        </div>
      </div>
      <div class="pt-3 border-t border-slate-800 flex justify-end gap-2">
        <button onclick="closeSttEditor()" class="px-4 py-2 bg-slate-800 text-white rounded-xl text-xs">Abbrechen</button>
        <button onclick="saveSttConfig()" class="px-5 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl text-xs font-bold">Speichern</button>
      </div>
    </div>
  </div>

  <script>
    let appData = { devices: [], states: {}, layout: { rooms: [], placements: [], microphones: [] }, needle_config: {}, log_config: {} };
    let currentEditingMicrophoneId = null;
    let currentMode = 'live';
    let renderedLogIds = new Set();
    let currentOpenScript = null;
    let allLogs = [];

    // Pan & Zoom
    let panZoom = { zoom: 1.0, panX: 40, panY: 40, isPanning: false, startPanX: 0, startPanY: 0, initialDistance: 0, initialZoom: 1.0 };

    // Tablet Einstellungen
    let tabletConfig = { uiScale: 1.0, devSize: 64, haptic: true };

    const PRESET_ICONS = [
      { id: "fa-lightbulb", label: "Licht" },
      { id: "fa-fan", label: "Luefter" },
      { id: "fa-plug", label: "Steckdose" },
      { id: "fa-fire", label: "Heizung" },
      { id: "fa-tv", label: "Fernseher" },
      { id: "fa-blinds", label: "Rollo" },
      { id: "fa-music", label: "Audio" },
      { id: "fa-power-off", label: "Schalter" },
      { id: "fa-robot", label: "Roboter" }
    ];

    function triggerHaptic() {
      if (tabletConfig.haptic && navigator.vibrate) {
        try { navigator.vibrate(30); } catch(e) {}
      }
    }

    function loadTabletConfig() {
      try {
        const saved = localStorage.getItem('sh_tablet_config');
        if (saved) tabletConfig = Object.assign(tabletConfig, JSON.parse(saved));
      } catch(e) {}
      applyTabletConfig();
    }

    function saveTabletConfig() {
      tabletConfig.haptic = document.getElementById('chkHaptic').checked;
      try { localStorage.setItem('sh_tablet_config', JSON.stringify(tabletConfig)); } catch(e) {}
      applyTabletConfig();
    }

    function applyTabletConfig() {
      document.documentElement.style.setProperty('--ui-scale', tabletConfig.uiScale);
      document.documentElement.style.setProperty('--dev-tile-size', tabletConfig.devSize + 'px');
      document.documentElement.style.setProperty('--dev-font-size', Math.round(tabletConfig.devSize * 0.14) + 'px');

      const scaleInput = document.getElementById('inputUiScale');
      if (scaleInput) scaleInput.value = tabletConfig.uiScale;
      const scaleLabel = document.getElementById('labelUiScale');
      if (scaleLabel) scaleLabel.innerText = Math.round(tabletConfig.uiScale * 100) + '%';

      const devInput = document.getElementById('inputDevSize');
      if (devInput) devInput.value = tabletConfig.devSize;
      const devLabel = document.getElementById('labelDevSize');
      if (devLabel) devLabel.innerText = tabletConfig.devSize + 'px';

      const chkHaptic = document.getElementById('chkHaptic');
      if (chkHaptic) chkHaptic.checked = tabletConfig.haptic;
    }

    function onUiScaleChange(val) {
      tabletConfig.uiScale = parseFloat(val);
      document.getElementById('labelUiScale').innerText = Math.round(tabletConfig.uiScale * 100) + '%';
      saveTabletConfig();
    }

    function onDevSizeChange(val) {
      tabletConfig.devSize = parseInt(val);
      document.getElementById('labelDevSize').innerText = tabletConfig.devSize + 'px';
      saveTabletConfig();
      renderCanvas();
    }

    function openTabletSettingsModal() { document.getElementById('tabletSettingsModal').classList.remove('hidden'); }
    function closeTabletSettingsModal() { document.getElementById('tabletSettingsModal').classList.add('hidden'); }
    function toggleSidebar() { document.getElementById('rightSidebar').classList.toggle('hidden'); }

    // --- Pan & Zoom ---
    function applyTransform() {
      const container = document.getElementById('zoomContainer');
      if (!container) return;
      container.style.transform = `translate(${panZoom.panX}px, ${panZoom.panY}px) scale(${panZoom.zoom})`;
      const disp = document.getElementById('zoomLevelDisplay');
      if (disp) disp.innerText = Math.round(panZoom.zoom * 100) + '%';
    }

    function zoomStep(delta) {
      panZoom.zoom = Math.round(Math.min(2.5, Math.max(0.4, panZoom.zoom + delta)) * 100) / 100;
      applyTransform();
    }

    function resetZoomPan() {
      panZoom.zoom = 1.0; panZoom.panX = 40; panZoom.panY = 40; applyTransform();
    }

    function fitCanvasToScreen() {
      const viewport = document.getElementById('viewport');
      const rect = viewport.getBoundingClientRect();
      const scaleX = (rect.width - 40) / 1200;
      const scaleY = (rect.height - 40) / 900;
      panZoom.zoom = Math.min(1.2, Math.max(0.4, Math.min(scaleX, scaleY)));
      panZoom.panX = 20; panZoom.panY = 20;
      applyTransform();
    }

    function setupViewportGestures() {
      const vp = document.getElementById('viewport');
      vp.addEventListener('touchstart', (e) => {
        if (e.touches.length === 2) {
          e.preventDefault();
          const p1 = e.touches[0], p2 = e.touches[1];
          panZoom.initialDistance = Math.hypot(p1.clientX - p2.clientX, p1.clientY - p2.clientY);
          panZoom.initialZoom = panZoom.zoom;
          panZoom.startPanX = (p1.clientX + p2.clientX) / 2 - panZoom.panX;
          panZoom.startPanY = (p1.clientY + p2.clientY) / 2 - panZoom.panY;
        } else if (e.touches.length === 1 && !e.target.closest('.device-tile') && !e.target.closest('.room-card')) {
          panZoom.isPanning = true;
          panZoom.startPanX = e.touches[0].clientX - panZoom.panX;
          panZoom.startPanY = e.touches[0].clientY - panZoom.panY;
        }
      }, { passive: false });

      vp.addEventListener('touchmove', (e) => {
        if (e.touches.length === 2) {
          e.preventDefault();
          const p1 = e.touches[0], p2 = e.touches[1];
          const dist = Math.hypot(p1.clientX - p2.clientX, p1.clientY - p2.clientY);
          if (panZoom.initialDistance > 0) {
            panZoom.zoom = Math.min(2.5, Math.max(0.4, panZoom.initialZoom * (dist / panZoom.initialDistance)));
          }
          panZoom.panX = (p1.clientX + p2.clientX) / 2 - panZoom.startPanX;
          panZoom.panY = (p1.clientY + p2.clientY) / 2 - panZoom.startPanY;
          applyTransform();
        } else if (e.touches.length === 1 && panZoom.isPanning) {
          e.preventDefault();
          panZoom.panX = e.touches[0].clientX - panZoom.startPanX;
          panZoom.panY = e.touches[0].clientY - panZoom.startPanY;
          applyTransform();
        }
      }, { passive: false });

      vp.addEventListener('touchend', (e) => {
        if (e.touches.length < 2) panZoom.initialDistance = 0;
        if (e.touches.length === 0) panZoom.isPanning = false;
      });

      vp.addEventListener('wheel', (e) => {
        e.preventDefault();
        zoomStep(e.deltaY < 0 ? 0.08 : -0.08);
      }, { passive: false });
    }

    // --- State & Logs Laden ---

    async function loadState() {
      try {
        const res = await fetch('/api/state');
        appData = await res.json();
        if (!appData.layout) appData.layout = { rooms: [], placements: [] };
        if (!Array.isArray(appData.layout.microphones)) appData.layout.microphones = [];
        if (!appData.devices) appData.devices = [];
        if (!appData.states) appData.states = {};
        if (appData.log_config) applyLogConfigToInputs(appData.log_config);
        renderCanvas();
        renderPalette();
        fitCanvasToScreen();
      } catch (err) {}
    }

    // Haupt-Polling: Läuft zuverlässig jede Sekunde
    let polling = false;
    async function pollLogsAndState() {
      if (polling) return;
      polling = true;
      try {
        const res = await fetch('/api/logs');
        const data = await res.json();

        // 1. LIVE-UPDATE DER GERÄTE-STATUS (KOMPLETT UNABHÄNGIG VON LOGS)
        if (data.states) {
          const newStatesStr = JSON.stringify(data.states);
          const oldStatesStr = JSON.stringify(appData.states);
          if (newStatesStr !== oldStatesStr) {
            appData.states = data.states;
            renderCanvas();
          }
        }

        // 2. Chat / Sprachbefehle in Sidebar
        allLogs = data.logs || [];
        const box = document.getElementById('chatLog');
        if (box) {
          let hasNewChat = false;
          allLogs.forEach(l => {
            if (!renderedLogIds.has(l.id)) {
              renderedLogIds.add(l.id);

              const isChatRelevant = (
                l.author === 'Chat-Input' ||
                l.author === 'Audio-Stream' || 
                l.author === 'Needle 3' || 
                (l.author === 'Pi Mikrofon' && (l.text.startsWith('Befehl:') || l.text.startsWith('Wakeword')))
              );

              if (isChatRelevant) {
                hasNewChat = true;
                const item = document.createElement('div');
                item.className = "p-2.5 rounded-xl border bg-slate-800/90 border-slate-700 text-slate-200";
                const authorColor = (l.author === 'Pi Mikrofon' || l.author === 'Audio-Stream') ? 'text-emerald-400' : (l.author === 'Needle 3' ? 'text-amber-400' : 'text-blue-400');
                item.innerHTML = `
                  <div class="flex items-center justify-between font-bold mb-1">
                    <span class="${authorColor}">${l.author}</span>
                    <span class="text-[10px] text-slate-500">${l.time}</span>
                  </div>
                  <div>${escapeHtml(l.text)}</div>
                `;
                box.appendChild(item);
              }
            }
          });
          // Browser- und Tablet-RAM bei Dauerbetrieb begrenzen.
          while (box.children.length > 120) box.removeChild(box.firstElementChild);
          if (renderedLogIds.size > 1000) {
            const currentIds = new Set(allLogs.map(l => l.id));
            renderedLogIds = new Set([...renderedLogIds].filter(id => currentIds.has(id)));
          }
          if (hasNewChat) {
            box.scrollTop = box.scrollHeight;
          }
        }

        const modal = document.getElementById('consoleModal');
        if (modal && !modal.classList.contains('hidden')) {
          renderConsoleLogs();
        }
      } catch (err) {} finally { polling = false; }
    }

    // UI-Updates sind weiterhin zeitnah, verursachen aber weniger Dauerlast.
    setInterval(pollLogsAndState, 2500);

    // --- Konsole & Log-Viewer ---

    function openConsoleModal() {
      document.getElementById('consoleModal').classList.remove('hidden');
      loadLogSettings();
      renderConsoleLogs();
    }

    function closeConsoleModal() {
      document.getElementById('consoleModal').classList.add('hidden');
    }

    async function setLogLevelBackend(level) {
      await fetch('/api/log_settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ log_level: level })
      });
      loadLogSettings();
    }

    function updateLogLevelButtons(activeLevel) {
      ['OFF', 'ERROR', 'WARN', 'INFO', 'DEBUG'].forEach(lvl => {
        const btn = document.getElementById('filterBtn' + lvl);
        if (btn) {
          if (lvl === activeLevel) {
            btn.className = "px-2.5 py-1 rounded-lg bg-amber-500 text-slate-950 font-bold shadow";
          } else {
            btn.className = "px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300 hover:text-white";
          }
        }
      });
    }

    function renderConsoleLogs() {
      const container = document.getElementById('fullConsoleOutput');
      if (!container) return;
      const search = (document.getElementById('consoleSearchInput').value || '').toLowerCase();

      const filtered = allLogs.filter(l => {
        if (search && !l.text.toLowerCase().includes(search) && !l.author.toLowerCase().includes(search)) return false;
        return true;
      });

      container.innerHTML = filtered.map(l => {
        let lvlColor = "text-slate-400";
        if (l.level === "DEBUG") lvlColor = "text-slate-500";
        if (l.level === "INFO") lvlColor = "text-cyan-400";
        if (l.level === "WARN") lvlColor = "text-amber-400";
        if (l.level === "ERROR") lvlColor = "text-rose-400 font-bold";

        return `
          <div class="hover:bg-slate-900/60 p-0.5 rounded transition">
            <span class="text-slate-600">[${l.time}]</span>
            <span class="${lvlColor} font-bold mr-1">[${l.level}]</span>
            <span class="text-amber-300 font-semibold">&lt;${l.author}&gt;</span>
            <span class="text-slate-100">${escapeHtml(l.text)}</span>
            ${l.extra ? `<div class="ml-6 text-[11px] text-slate-500 italic">↳ ${escapeHtml(l.extra)}</div>` : ''}
          </div>
        `;
      }).join('');

      if (document.getElementById('autoScrollCheck').checked) {
        container.scrollTop = container.scrollHeight;
      }
    }

    async function clearSystemLogs() {
      await fetch('/api/logs/clear', { method: 'POST' });
      allLogs = [];
      renderedLogIds.clear();
      renderConsoleLogs();
      const box = document.getElementById('chatLog');
      if (box) box.innerHTML = '';
    }

    async function loadLogSettings() {
      try {
        const res = await fetch('/api/log_settings');
        const cfg = await res.json();
        applyLogConfigToInputs(cfg);
      } catch(e) {}
    }

    function applyLogConfigToInputs(cfg) {
      updateLogLevelButtons(cfg.log_level || "INFO");
      const term = document.getElementById('chkTerminalLogging');
      if (term) term.checked = !!cfg.terminal_logging;
      const stt = document.getElementById('chkSttRaw');
      if (stt) stt.checked = !!cfg.log_stt_raw;
      const vosk = document.getElementById('chkVoskVerbose');
      if (vosk) vosk.checked = !!cfg.vosk_verbose;
    }

    async function updateLogSettings() {
      const body = {
        terminal_logging: document.getElementById('chkTerminalLogging').checked,
        log_stt_raw: document.getElementById('chkSttRaw').checked,
        vosk_verbose: document.getElementById('chkVoskVerbose').checked
      };
      await fetch('/api/log_settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
    }

    function escapeHtml(str) {
      if (!str) return '';
      return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    // --- Modus & Palette ---

    function setMode(mode) {
      currentMode = mode;
      document.getElementById('btnModeLive').className = mode === 'live' 
        ? "px-3 py-1.5 rounded-lg bg-amber-500 text-slate-950 font-bold transition"
        : "px-3 py-1.5 rounded-lg text-slate-400 hover:text-white transition";

      document.getElementById('btnModeEdit').className = mode === 'edit'
        ? "px-3 py-1.5 rounded-lg bg-amber-500 text-slate-950 font-bold transition"
        : "px-3 py-1.5 rounded-lg text-slate-400 hover:text-white transition";

      document.getElementById('devicePalette').classList.toggle('hidden', mode !== 'edit');
      document.getElementById('btnSaveLayout').classList.toggle('hidden', mode !== 'edit');
      closeActionMenu();
      renderCanvas();
      renderPalette();
    }

    function renderPalette() {
      const container = document.getElementById('paletteDeviceList');
      if (!container) return;
      container.innerHTML = '';
      const placedIds = new Set((appData.layout.placements || []).map(p => p.device_id));
      const micTitle = document.createElement('div');
      micTitle.className = 'border-t border-slate-700 pt-2 mt-1 mb-2 flex items-center justify-between';
      micTitle.innerHTML = `<span class="text-xs text-amber-300 font-bold"><i class="fa-solid fa-microphone mr-1"></i>Mikrofone</span>
        <button class="text-xs bg-amber-500 text-slate-950 px-2 py-1 rounded-lg font-bold" onclick="openMicrophoneEditor()">+ Neu</button>`;
      container.appendChild(micTitle);
      (appData.layout.microphones || []).forEach(m => {
        const placed = m.x !== null && m.x !== undefined && m.y !== null && m.y !== undefined;
        const line = document.createElement('div');
        line.className = 'p-2.5 bg-slate-800 rounded-xl border border-slate-700 mb-2 flex gap-2 items-center justify-between';
        line.innerHTML = `<div class="min-w-0"><div class="truncate text-xs font-bold text-white"><i class="fa-solid fa-microphone text-amber-400 mr-1"></i>${escapeHtml(m.name)}</div>
          <div class="text-[10px] text-slate-400 font-mono">${escapeHtml(m.ip)} · ${escapeHtml(roomNameForMic(m))}</div></div>
          <div class="flex gap-1 shrink-0"><button class="px-2 py-1 bg-slate-700 rounded text-xs" title="Bearbeiten">✎</button>
          <button class="px-2 py-1 rounded text-xs ${placed ? 'bg-slate-700' : 'bg-amber-500 text-slate-950'}" title="Setzen oder entfernen">${placed ? '−' : '+ Setzen'}</button></div>`;
        const buttons = line.querySelectorAll('button');
        buttons[0].onclick = () => openMicrophoneEditor(m.id);
        buttons[1].onclick = () => {
          if (placed) { m.x = null; m.y = null; }
          else { m.x = 130; m.y = 130; }
          renderCanvas(); renderPalette();
        };
        container.appendChild(line);
      });
      const deviceTitle = document.createElement('div');
      deviceTitle.className = 'border-t border-slate-700 mt-3 pt-3 mb-2 font-bold text-xs text-slate-300';
      deviceTitle.textContent = 'Geräte';
      container.appendChild(deviceTitle);

      (appData.devices || []).forEach(dev => {
        const isPlaced = placedIds.has(dev.id);
        const card = document.createElement('div');
        card.className = `p-2.5 rounded-xl border flex items-center justify-between transition ${
          isPlaced ? 'bg-slate-950/40 border-slate-800 text-slate-400' : 'bg-slate-800 border-slate-700 text-slate-100 hover:border-amber-400'
        }`;

        const iconClass = dev.icon || 'fa-plug';
        card.innerHTML = `
          <div class="flex items-center gap-2.5 overflow-hidden">
            <div class="w-8 h-8 rounded-lg bg-slate-900 flex items-center justify-center text-amber-400">
              <i class="fa-solid ${iconClass} text-xs"></i>
            </div>
            <div class="truncate">
              <div class="text-xs font-bold truncate">${dev.name || dev.id}</div>
              <div class="text-[10px] text-slate-500 font-mono">${dev.id}</div>
            </div>
          </div>
          <div>
            ${isPlaced 
              ? `<span class="text-[10px] text-emerald-400 font-semibold px-2 py-0.5 rounded bg-emerald-500/10"><i class="fa-solid fa-check"></i> Gesetz</span>` 
              : `<button onclick="placeDeviceOnCanvas('${dev.id}', 120, 120)" class="px-2.5 py-1 bg-amber-500 hover:bg-amber-400 active:scale-95 text-slate-950 rounded-lg text-[10px] font-bold transition">+ Setzen</button>`}
          </div>
        `;
        container.appendChild(card);
      });
    }

    function placeDeviceOnCanvas(devId, x, y) {
      appData.layout.placements = appData.layout.placements || [];
      const existing = appData.layout.placements.find(p => p.device_id === devId);
      if (existing) { existing.x = x; existing.y = y; } 
      else { appData.layout.placements.push({ device_id: devId, x: x, y: y }); }
      renderCanvas();
      renderPalette();
    }

    function unplaceDevice(devId) {
      appData.layout.placements = (appData.layout.placements || []).filter(p => p.device_id !== devId);
      renderCanvas();
      renderPalette();
    }

    // --- Drag & Touch ---

    function makeElementDraggable(el, onMove) {
      let startClientX = 0, startClientY = 0, initialLeft = 0, initialTop = 0, isDragging = false;

      function onStart(e) {
        if (e.target.closest('button') || e.target.closest('.resize-handle')) return;
        isDragging = true;
        const pt = e.touches ? e.touches[0] : e;
        startClientX = pt.clientX; startClientY = pt.clientY;
        initialLeft = parseFloat(el.style.left) || 0;
        initialTop = parseFloat(el.style.top) || 0;

        window.addEventListener('mousemove', onDrag, { passive: false });
        window.addEventListener('mouseup', onEnd);
        window.addEventListener('touchmove', onDrag, { passive: false });
        window.addEventListener('touchend', onEnd);
      }

      function onDrag(e) {
        if (!isDragging) return;
        e.preventDefault();
        const pt = e.touches ? e.touches[0] : e;
        const deltaX = (pt.clientX - startClientX) / panZoom.zoom;
        const deltaY = (pt.clientY - startClientY) / panZoom.zoom;
        let newX = Math.max(10, Math.round((initialLeft + deltaX) / 10) * 10);
        let newY = Math.max(10, Math.round((initialTop + deltaY) / 10) * 10);
        el.style.left = newX + 'px';
        el.style.top = newY + 'px';
        onMove(newX, newY);
      }

      function onEnd() {
        isDragging = false;
        window.removeEventListener('mousemove', onDrag);
        window.removeEventListener('mouseup', onEnd);
        window.removeEventListener('touchmove', onDrag);
        window.removeEventListener('touchend', onEnd);
      }

      el.addEventListener('mousedown', onStart);
      el.addEventListener('touchstart', onStart, { passive: false });
    }

    // --- Canvas Rendering ---

    function renderCanvas() {
      const canvas = document.getElementById('canvas');
      if (!canvas) return;
      canvas.innerHTML = '';

      // Räume
      (appData.layout.rooms || []).forEach((room, idx) => {
        const rEl = document.createElement('div');
        rEl.className = `room-card absolute rounded-2xl border border-slate-700/80 bg-slate-800/40 p-3 transition-colors ${
          currentMode === 'edit' ? 'cursor-move ring-1 ring-amber-500/40' : ''
        }`;
        rEl.style.left = room.x + 'px';
        rEl.style.top = room.y + 'px';
        rEl.style.width = room.w + 'px';
        rEl.style.height = room.h + 'px';

        rEl.innerHTML = `
          <div class="flex items-center justify-between text-xs font-bold text-slate-400 select-none">
            <span><i class="fa-solid fa-vector-square mr-1 text-slate-500"></i> ${room.name}</span>
            <span class="text-[10px] text-slate-600 font-mono">${room.w}x${room.h}</span>
            ${currentMode === 'edit' ? `<button onclick="deleteRoom(${idx})" class="text-rose-400 hover:text-rose-300 ml-2 p-1"><i class="fa-solid fa-trash"></i></button>` : ''}
          </div>
        `;

        if (currentMode === 'edit') {
          makeElementDraggable(rEl, (x, y) => { room.x = x; room.y = y; });

          const resizeHandle = document.createElement('div');
          resizeHandle.className = 'resize-handle text-slate-500 hover:text-amber-400 flex items-center justify-center';
          resizeHandle.innerHTML = '<i class="fa-solid fa-grip-lines-vertical rotate-45 text-xs"></i>';

          let rStartX = 0, rStartY = 0, rStartW = 0, rStartH = 0;
          function startResize(e) {
            e.stopPropagation();
            const pt = e.touches ? e.touches[0] : e;
            rStartX = pt.clientX; rStartY = pt.clientY;
            rStartW = room.w; rStartH = room.h;

            function doResize(ev) {
              ev.preventDefault();
              const p = ev.touches ? ev.touches[0] : ev;
              const dX = (p.clientX - rStartX) / panZoom.zoom;
              const dY = (p.clientY - rStartY) / panZoom.zoom;
              const newW = Math.max(120, Math.round((rStartW + dX) / 10) * 10);
              const newH = Math.max(100, Math.round((rStartH + dY) / 10) * 10);
              room.w = newW; room.h = newH;
              rEl.style.width = newW + 'px'; rEl.style.height = newH + 'px';
              const label = rEl.querySelector('.font-mono');
              if (label) label.innerText = `${newW}x${newH}`;
            }

            function stopResize() {
              window.removeEventListener('mousemove', doResize);
              window.removeEventListener('mouseup', stopResize);
              window.removeEventListener('touchmove', doResize);
              window.removeEventListener('touchend', stopResize);
            }

            window.addEventListener('mousemove', doResize);
            window.addEventListener('mouseup', stopResize);
            window.addEventListener('touchmove', doResize, { passive: false });
            window.addEventListener('touchend', stopResize);
          }

          resizeHandle.addEventListener('mousedown', startResize);
          resizeHandle.addEventListener('touchstart', startResize, { passive: false });
          rEl.appendChild(resizeHandle);
        }

        canvas.appendChild(rEl);
      });

      // Geräte
      (appData.layout.placements || []).forEach((p) => {
        const dev = (appData.devices || []).find(d => d.id === p.device_id) || { id: p.device_id, name: p.device_id, icon: 'fa-plug', type: 'custom', actions: ['on', 'off'] };
        const state = (appData.states && appData.states[p.device_id]) || 'unknown';
        const isOn = state === 'on';

        const dEl = document.createElement('div');
        dEl.className = `device-tile absolute z-10 rounded-2xl flex flex-col items-center justify-center p-1 transition-all duration-300 border select-none ${
          isOn ? 'bg-amber-500/20 border-amber-400 glow-on text-amber-300' : 'bg-slate-800/95 border-slate-700 text-slate-400'
        } ${currentMode === 'edit' ? 'cursor-grab ring-2 ring-blue-500/60' : 'cursor-pointer hover:scale-105 active:scale-95'}`;

        dEl.style.left = p.x + 'px';
        dEl.style.top = p.y + 'px';

        const iconClass = dev.icon || 'fa-plug';
        dEl.innerHTML = `
          ${currentMode === 'edit' ? `<button onclick="unplaceDevice('${dev.id}')" title="Entfernen" class="absolute -top-2 -right-2 w-6 h-6 rounded-full bg-rose-500 text-white flex items-center justify-center text-xs shadow"><i class="fa-solid fa-xmark"></i></button>` : ''}
          <i class="fa-solid ${iconClass} ${dev.type === 'fan' && isOn ? 'fa-spin' : ''} text-lg mb-0.5 pointer-events-none"></i>
          <span class="font-bold text-center leading-tight truncate w-full px-1 pointer-events-none">${dev.name || dev.id}</span>
          <span class="text-[8px] uppercase tracking-wider font-extrabold pointer-events-none ${isOn ? 'text-amber-400' : 'text-slate-500'}">${state}</span>
        `;

        if (currentMode === 'live') {
          let touchTimer = null;
          let hasMoved = false;

          dEl.addEventListener('touchstart', (e) => {
            hasMoved = false;
            touchTimer = setTimeout(() => {
              triggerHaptic();
              openActionMenu(e.touches[0].clientX, e.touches[0].clientY, dev);
              touchTimer = null;
            }, 550);
          }, { passive: true });

          dEl.addEventListener('touchmove', () => { hasMoved = true; clearTimeout(touchTimer); }, { passive: true });
          dEl.addEventListener('touchend', () => {
            clearTimeout(touchTimer);
            if (!hasMoved && touchTimer !== null) {
              triggerHaptic();
              const nextAction = (state === 'on') ? 'off' : 'on';
              triggerDeviceAction(p.device_id, nextAction);
            }
          });

          dEl.onclick = () => {
            triggerHaptic();
            const nextAction = (state === 'on') ? 'off' : 'on';
            triggerDeviceAction(p.device_id, nextAction);
          };

          dEl.oncontextmenu = (e) => {
            e.preventDefault();
            triggerHaptic();
            openActionMenu(e.clientX, e.clientY, dev);
          };
        } else {
          makeElementDraggable(dEl, (x, y) => { p.x = x; p.y = y; });
        }

        canvas.appendChild(dEl);
      });

      // Mikrofone werden wie Geräte gerendert, sind aber niemals Schalt-Aktoren.
      (appData.layout.microphones || []).forEach(m => {
        if (m.x === null || m.x === undefined || m.y === null || m.y === undefined) return;
        const el = document.createElement('div');
        el.className = `device-tile absolute z-20 rounded-2xl flex flex-col items-center justify-center p-1 border select-none bg-cyan-900/90 border-cyan-400 text-cyan-100 ${currentMode === 'edit' ? 'cursor-grab ring-2 ring-cyan-500/50' : 'cursor-pointer'}`;
        el.style.left = m.x + 'px'; el.style.top = m.y + 'px';
        const name = document.createElement('span');
        name.className = 'font-bold text-[9px] text-center truncate w-full px-1 pointer-events-none';
        name.textContent = m.name;
        const icon = document.createElement('i');
        icon.className = 'fa-solid fa-microphone text-xl text-cyan-300 pointer-events-none';
        const roomLabel = document.createElement('span');
        roomLabel.className = 'text-[8px] text-cyan-200 text-center truncate w-full pointer-events-none';
        roomLabel.textContent = roomNameForMic(m);
        el.appendChild(icon); el.appendChild(name); el.appendChild(roomLabel);
        if (currentMode === 'edit') {
          const remove = document.createElement('button');
          remove.className = 'absolute -top-2 -right-2 bg-rose-500 rounded-full w-6 h-6 text-white text-xs';
          remove.title = 'Vom Plan entfernen'; remove.textContent = '×';
          remove.onclick = (e) => { e.stopPropagation(); m.x = null; m.y = null; renderCanvas(); renderPalette(); };
          el.appendChild(remove);
          makeElementDraggable(el, (x,y) => {
            m.x = x; m.y = y;
            roomLabel.textContent = roomNameForMic(m);
          });
        } else {
          el.onclick = () => openMicrophoneEditor(m.id);
          el.title = m.ip + ' · ' + roomNameForMic(m);
        }
        canvas.appendChild(el);
      });
    }

    // --- Kontextmenü ---

    function openActionMenu(x, y, dev) {
      const menu = document.getElementById('deviceActionMenu');
      const title = document.getElementById('actionMenuTitle');
      const container = document.getElementById('actionMenuButtons');

      title.innerHTML = `<span>${dev.name || dev.id}</span><button onclick="closeActionMenu()" class="text-slate-500 hover:text-white"><i class="fa-solid fa-xmark"></i></button>`;
      container.innerHTML = '';

      const actions = (dev.actions && dev.actions.length > 0) ? dev.actions : ['on', 'off', 'status'];
      actions.forEach(act => {
        const btn = document.createElement('button');
        btn.className = "px-3 py-2 rounded-xl bg-slate-800 hover:bg-amber-500 hover:text-slate-950 text-left font-semibold capitalize transition flex items-center justify-between text-xs";
        btn.innerHTML = `<span>${act}</span> <i class="fa-solid fa-play text-[9px] opacity-60"></i>`;
        btn.onclick = () => {
          triggerHaptic();
          triggerDeviceAction(dev.id, act);
          closeActionMenu();
        };
        container.appendChild(btn);
      });

      menu.style.left = Math.min(x, window.innerWidth - 180) + 'px';
      menu.style.top = Math.min(y, window.innerHeight - 200) + 'px';
      menu.classList.remove('hidden');
    }

    function closeActionMenu() { document.getElementById('deviceActionMenu').classList.add('hidden'); }

    window.addEventListener('click', (e) => {
      if (!e.target.closest('#deviceActionMenu')) closeActionMenu();
    });

    function addRoom() {
      const name = prompt("Name des neuen Raumes (z.B. Wohnzimmer, Flur):", "Neuer Raum");
      if (!name) return;
      appData.layout.rooms = appData.layout.rooms || [];
      appData.layout.rooms.push({ id: "room_" + Date.now(), name: name, x: 80, y: 80, w: 280, h: 240 });
      renderCanvas();
    }

    function deleteRoom(idx) {
      if (confirm("Diesen Raum wirklich entfernen?")) {
        appData.layout.rooms.splice(idx, 1);
        renderCanvas();
      }
    }

    async function persistLayout() {
      const res = await fetch('/api/layout/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(appData.layout)
      });
      const data = await res.json();
      if (!res.ok || !data.success) throw new Error(data.error || 'Layout konnte nicht gespeichert werden');
    }

    async function saveLayout() {
      try { await persistLayout(); setMode('live'); }
      catch (err) { alert(err.message); }
    }

    function roomNameForMic(m) {
      if (m.x === null || m.x === undefined || m.y === null || m.y === undefined) return 'Nicht platziert';
      const x = Number(m.x) + 32, y = Number(m.y) + 32;
      const found = (appData.layout.rooms || []).filter(r => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h);
      return found.length === 1 ? found[0].name : (found.length > 1 ? 'Räume überlappen' : 'Kein Raum');
    }

    function openMicrophoneEditor(id = null) {
      currentEditingMicrophoneId = id;
      const m = (appData.layout.microphones || []).find(x => x.id === id);
      document.getElementById('micFormName').value = m?.name || '';
      document.getElementById('micFormId').value = m?.id || '';
      document.getElementById('micFormId').disabled = !!m;
      document.getElementById('micFormIp').value = m?.ip || '';
      document.getElementById('micFormError').textContent = '';
      document.getElementById('microphoneModal').classList.remove('hidden');
    }
    function openLocalPi5MicrophoneEditor() {
      const existing = (appData.layout.microphones || []).find(m => m.ip === 'local');
      openMicrophoneEditor(existing?.id || null);
      if (!existing) {
        document.getElementById('micFormName').value = 'Mikrofon Pi5';
        document.getElementById('micFormId').value = 'pi5_local';
        document.getElementById('micFormIp').value = 'local';
      }
    }
    function closeMicrophoneEditor() { document.getElementById('microphoneModal').classList.add('hidden'); }

    async function saveMicrophoneEditor() {
      const name = document.getElementById('micFormName').value.trim();
      const id = document.getElementById('micFormId').value.trim();
      const ip = document.getElementById('micFormIp').value.trim();
      const err = document.getElementById('micFormError');
      if (!name || !/^[a-zA-Z][a-zA-Z0-9_-]{1,63}$/.test(id) || !ip) {
        err.textContent = 'Name, ID (2–64 Zeichen) und gültige IP erforderlich.'; return;
      }
      const arr = appData.layout.microphones || (appData.layout.microphones = []);
      const old = arr.find(m => m.id === currentEditingMicrophoneId);
      const backup = JSON.stringify(arr);
      if (old) { old.name = name; old.ip = ip; }
      else { arr.push({id, name, ip, x:null, y:null}); }
      try {
        await persistLayout(); closeMicrophoneEditor(); renderPalette(); renderCanvas(); refreshRemoteSttStatus();
      } catch (e) {
        appData.layout.microphones = JSON.parse(backup);
        err.textContent = e.message;
      }
    }
    async function deleteMicrophone(id) {
      if (!confirm('Mikrofon wirklich aus der Raumzuordnung löschen?')) return;
      const backup = appData.layout.microphones;
      appData.layout.microphones = backup.filter(m => m.id !== id);
      try { await persistLayout(); renderCanvas(); renderPalette(); refreshRemoteSttStatus(); }
      catch (e) { appData.layout.microphones = backup; alert(e.message); }
    }

    // Display only confirmed server state; don't optimistically forge hardware states.
    async function triggerDeviceAction(deviceId, action) {
      try {
        const res = await fetch('/api/device/execute', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ device_id: deviceId, action })
        });
        const data = await res.json();
        if (data.states) { appData.states = data.states; renderCanvas(); }
        if (!res.ok || data.result?.success === false) {
          alert('Geräteaktion fehlgeschlagen: ' + (data.result?.error || 'Bitte Logs prüfen'));
        }
      } catch(err) { alert('Verbindungsfehler: ' + err.message); }
    }

    async function sendTextCommand() {
      const input = document.getElementById('chatInput');
      const val = input.value.trim();
      if (!val) return;
      input.value = '';

      const res = await fetch('/api/needle/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: val })
      });
      const data = await res.json();
      if (data.states) {
        appData.states = data.states;
        renderCanvas();
      }
    }

    // --- STT-Filter ---

    async function openSttEditor() {
      const res = await fetch('/api/stt/config');
      const data = await res.json();
      document.getElementById('sttBlacklistInput').value = data.blacklist || '';
      document.getElementById('sttReplacementsInput').value = data.replacements || '';
      document.getElementById('sttModal').classList.remove('hidden');
    }

    function closeSttEditor() { document.getElementById('sttModal').classList.add('hidden'); }

    async function saveSttConfig() {
      const bl = document.getElementById('sttBlacklistInput').value;
      const rep = document.getElementById('sttReplacementsInput').value;
      await fetch('/api/stt/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ blacklist: bl, replacements: rep })
      });
      closeSttEditor();
    }

    // --- Tool-Skripte ---

    async function openScriptsEditor() {
      await loadScriptsList();
      document.getElementById('scriptsModal').classList.remove('hidden');
    }

    function closeScriptsEditor() { document.getElementById('scriptsModal').classList.add('hidden'); }

    async function loadScriptsList() {
      const res = await fetch('/api/scripts');
      const data = await res.json();
      const container = document.getElementById('scriptFilesList');
      container.innerHTML = '';
      const scripts = data.scripts || [];
      if (scripts.length === 0) {
        container.innerHTML = '<div class="text-[11px] text-slate-500 italic p-2">Keine Skripte.</div>';
        newScriptTemplate();
        return;
      }
      scripts.forEach(s => {
        const item = document.createElement('div');
        const isActive = currentOpenScript === s.name;
        item.className = `p-2 rounded-xl cursor-pointer flex items-center justify-between text-xs font-mono transition ${
          isActive ? 'bg-blue-600 text-white font-bold' : 'text-slate-300 hover:bg-slate-900 border border-transparent hover:border-slate-800'
        }`;
        item.innerHTML = `<span><i class="fa-brands fa-python mr-1.5 opacity-70"></i>${s.name}</span>`;
        item.onclick = () => openScriptFile(s.name);
        container.appendChild(item);
      });
      if (!currentOpenScript && scripts.length > 0) openScriptFile(scripts[0].name);
    }

    async function openScriptFile(filename) {
      currentOpenScript = filename;
      const res = await fetch(`/api/scripts/get?name=${encodeURIComponent(filename)}`);
      const data = await res.json();
      document.getElementById('scriptFileName').value = data.name || filename;
      document.getElementById('scriptCodeEditor').value = data.content || '';
      loadScriptsList();
    }

    function newScriptTemplate() {
      currentOpenScript = "neues_tool.py";
      document.getElementById('scriptFileName').value = "neues_tool.py";
      document.getElementById('scriptCodeEditor').value = '#!/usr/bin/env python3\\nimport argparse, json\\n\\ndef main():\\n    pass\\n\\nif __name__ == "__main__":\\n    main()';
    }

    async function saveCurrentScript() {
      const name = document.getElementById('scriptFileName').value.trim();
      const content = document.getElementById('scriptCodeEditor').value;
      if (!name) return;
      const res = await fetch('/api/scripts/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name, content: content })
      });
      const data = await res.json();
      currentOpenScript = data.name;
      await loadScriptsList();
    }

    async function deleteCurrentScript() {
      const name = document.getElementById('scriptFileName').value.trim();
      if (!name) return;
      if (confirm(`Skript '${name}' wirklich loeschen?`)) {
        await fetch('/api/scripts/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: name })
        });
        currentOpenScript = null;
        await loadScriptsList();
      }
    }

    // --- Geräte-Konfigurator ---

    function openDeviceEditor() {
      const list = document.getElementById('deviceList');
      list.innerHTML = '';
      const globalInput = document.getElementById('globalToolDescInput');
      if (globalInput) {
        globalInput.value = (appData.needle_config && appData.needle_config.tool_description) ? appData.needle_config.tool_description : "";
      }

      renderHardcodedTools();
      appData.devices.forEach((dev, idx) => {
        dev.actions = dev.actions || ['on', 'off', 'status'];
        const item = document.createElement('div');
        item.className = "p-4 bg-slate-950 rounded-2xl border border-slate-800 space-y-3 relative";
        item.innerHTML = `
          <div class="flex gap-2 items-center flex-wrap">
            <div class="flex-1 min-w-[160px]">
              <label class="text-[10px] text-slate-400 font-bold block mb-0.5">Anzeigename</label>
              <input type="text" value="${dev.name || dev.id}" onchange="appData.devices[${idx}].name = this.value" class="w-full bg-slate-900 border border-slate-700 px-3 py-1.5 rounded-xl text-white font-bold text-xs">
            </div>
            <div class="w-28">
              <label class="text-[10px] text-slate-400 font-bold block mb-0.5">Typ</label>
              <input type="text" value="${dev.type || 'custom'}" onchange="appData.devices[${idx}].type = this.value" class="w-full bg-slate-900 border border-slate-700 px-2.5 py-1.5 rounded-xl text-white text-xs font-semibold">
            </div>
            <div class="w-28">
              <label class="text-[10px] text-slate-400 font-bold block mb-0.5">Icon</label>
              <select onchange="appData.devices[${idx}].icon = this.value; renderCanvas(); openDeviceEditor();" class="w-full bg-slate-900 border border-slate-700 px-2 py-1.5 rounded-xl text-white text-xs">
                ${PRESET_ICONS.map(i => `<option value="${i.id}" ${dev.icon === i.id ? 'selected':''}>${i.label}</option>`).join('')}
              </select>
            </div>
            <div class="pt-3">
              <button onclick="deleteDeviceConfirm(${idx})" class="w-8 h-8 rounded-xl bg-rose-500/10 hover:bg-rose-500 text-rose-400 hover:text-white flex items-center justify-center transition"><i class="fa-solid fa-trash text-xs"></i></button>
            </div>
          </div>
          <div>
            <label class="text-[10px] text-amber-400 font-bold block mb-0.5">Needle-Beschreibung</label>
            <input type="text" value="${dev.description || ''}" onchange="appData.devices[${idx}].description = this.value" class="w-full bg-slate-900 border border-slate-700 px-2.5 py-1.5 rounded-xl text-xs text-slate-200">
          </div>
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label class="text-[10px] text-amber-400 font-bold block mb-0.5">System-ID</label>
              <input type="text" value="${dev.id}" onchange="appData.devices[${idx}].id = this.value" class="w-full bg-slate-900 border border-slate-700 px-2.5 py-1.5 rounded-xl font-mono text-xs text-slate-300">
            </div>
            <div>
              <label class="text-[10px] text-amber-400 font-bold block mb-0.5">Rufnamen / Aliases</label>
              <input type="text" value="${(dev.aliases || []).join(', ')}" onchange="appData.devices[${idx}].aliases = this.value.split(',').map(s=>s.trim()).filter(Boolean)" class="w-full bg-slate-900 border border-slate-700 px-2.5 py-1.5 rounded-xl text-xs text-slate-300">
            </div>
          </div>
          <div>
            <label class="text-[10px] text-emerald-400 font-bold block mb-0.5">Aktionen</label>
            <input type="text" value="${(dev.actions || []).join(', ')}" onchange="appData.devices[${idx}].actions = this.value.split(',').map(s=>s.trim()).filter(Boolean)" class="w-full bg-slate-950 border border-slate-700 px-2.5 py-1.5 rounded-xl font-mono text-xs text-emerald-300">
          </div>
          <div>
            <label class="text-[10px] text-emerald-400 font-bold block mb-0.5">Eigener Status-Befehl (optional, JSON-Ausgabe z. B. {"state":"on"})</label>
            <input type="text" value="${escapeHtml(dev.status_command || '')}" onchange="appData.devices[${idx}].status_command = this.value" placeholder="python3 tool_scripte/status.py --device {device}" class="w-full bg-slate-900 border border-slate-700 px-2.5 py-1.5 rounded-xl font-mono text-xs text-emerald-300">
          </div>
          <div>
            <label class="text-[10px] text-slate-400 font-bold block mb-0.5">Befehl ({action} wird ersetzt)</label>
            <input type="text" value="${dev.command || ''}" onchange="appData.devices[${idx}].command = this.value" class="w-full bg-slate-900 border border-slate-700 px-2.5 py-1.5 rounded-xl font-mono text-xs text-amber-300">
          </div>
        `;
        list.appendChild(item);
      });
      document.getElementById('deviceModal').classList.remove('hidden');
    }

    function renderHardcodedTools() {
      const box = document.getElementById('hardcodedToolsList');
      if (!box) return;
      const cfg = appData.needle_config = appData.needle_config || {};
      const list = cfg.hardcoded_tools = Array.isArray(cfg.hardcoded_tools) ? cfg.hardcoded_tools : [];
      box.innerHTML = '';
      list.forEach((tool, idx) => {
        const row = document.createElement('div');
        row.className = 'flex gap-2 flex-wrap items-center';
        const name = document.createElement('input');
        name.placeholder = 'Tool-Name (z. B. wohnzimmer_status)';
        name.value = tool.name || '';
        name.className = 'flex-1 min-w-[150px] bg-slate-900 rounded-lg border border-slate-700 p-2 text-xs';
        name.addEventListener('input', e => tool.name = e.target.value);
        const select = document.createElement('select');
        select.className = 'flex-1 min-w-[120px] bg-slate-900 rounded-lg border border-slate-700 p-2 text-xs';
        appData.devices.forEach(dev => {const o=document.createElement('option');o.value=dev.id;o.textContent=dev.name||dev.id;select.appendChild(o);});
        select.value = tool.device_id || '';
        select.addEventListener('change', e => tool.device_id = e.target.value);
        const del = document.createElement('button');
        del.className = 'p-2 text-rose-400';del.textContent='Entfernen';
        del.onclick = () => {list.splice(idx,1);renderHardcodedTools();};
        row.append(name, select, del); box.appendChild(row);
      });
    }
    function addHardcodedTool() {
      appData.needle_config = appData.needle_config || {};
      appData.needle_config.hardcoded_tools = appData.needle_config.hardcoded_tools || [];
      appData.needle_config.hardcoded_tools.push({name:'mein_status',device_id:appData.devices[0]?.id || '',action:'status',enabled:true});
      renderHardcodedTools();
    }
    async function refreshStatusNow(deviceId) {
      try {
        const res = await fetch('/api/status/refresh', {method:'POST', headers:{'Content-Type':'application/json'},body:JSON.stringify({device_id:deviceId || null})});
        const result=await res.json();
        if(result.states){appData.states=result.states;renderCanvas();}
        if(result.busy) console.info('Statusabfrage läuft bereits');
      } catch(err){console.error('Statusabfrage fehlgeschlagen',err);}
    }

    function deleteDeviceConfirm(idx) {
      const dev = appData.devices[idx];
      if (confirm(`"${dev.name || dev.id}" wirklich loeschen?`)) {
        appData.devices.splice(idx, 1);
        appData.layout.placements = (appData.layout.placements || []).filter(p => p.device_id !== dev.id);
        delete appData.states[dev.id];
        openDeviceEditor();
        renderCanvas();
        renderPalette();
      }
    }

    function addNewDevice() {
      const id = "dev_" + Date.now();
      appData.devices.push({
        id: id,
        name: "Neues Geraet",
        type: "light",
        icon: "fa-lightbulb",
        description: `Schaltet ${id}.`,
        aliases: [id],
        actions: ["on", "off", "status"],
        command: `python3 tool_scripte/steckdose.py --device ${id} --action {action}`
      });
      openDeviceEditor();
      renderPalette();
    }

    async function saveDevices() {
      const globalInput = document.getElementById('globalToolDescInput');
      appData.needle_config = appData.needle_config || {};
      appData.needle_config.tool_description = globalInput ? globalInput.value.trim() : "";

      const res = await fetch('/api/devices/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          devices: appData.devices,
          needle_config: appData.needle_config
        })
      });
      const data = await res.json();
      if (data.states) appData.states = data.states;
      if (data.layout) appData.layout = data.layout;
      closeDeviceEditor();
      renderCanvas();
      renderPalette();
    }

    function closeDeviceEditor() { document.getElementById('deviceModal').classList.add('hidden'); }

    async function refreshRemoteSttStatus() {
      const box = document.getElementById('remoteSttStatus');
      try {
        const res = await fetch('/api/remote-stt/status');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const s = await res.json();
        document.getElementById('remoteSttUrl').textContent = location.hostname + ':' + s.port;
        box.textContent = [
          'Empfänger: ' + (s.enabled ? 'AKTIV' : 'INAKTIV'),
          'TCP-Port: ' + s.port + ' | Streams: ' + s.connected + ' / ' + s.max_streams,
          'Erkannte Befehle: ' + s.received + ' | Verarbeitet: ' + s.processed,
          'Befehlsfehler: ' + s.failed + ' | Verworfen (Queue): ' + s.dropped,
          'Streamfehler: ' + s.stream_errors,
          'Abgewiesen: ' + s.rejected,
          'Gemeinsame Befehlswarteschlange: ' + s.queue_size + ' / ' + s.queue_capacity,
          'Letzter Befehl: ' + (s.last_command || '–'),
          'Letztes Mikrofon: ' + (s.last_microphone || '–'),
          'Letzter Zielraum: ' + (s.last_room || '–'),
          'Ohne Raumzuordnung verworfen: ' + (s.unmapped || 0),
          'Letzter Fehler: ' + (s.last_error || '–')
        ].join('\\n');
        const list = document.getElementById('remoteMicrophoneList');
        list.replaceChildren();
        if (!s.microphones?.length) {
          const msg = document.createElement('div');
          msg.className = 'text-xs text-amber-300';
          msg.textContent = 'Noch keine Mikrofone zugeordnet. Im Grundriss + Mikrofon hinzufügen und platzieren.';
          list.appendChild(msg);
        }
        for (const m of (s.microphones || [])) {
          const row = document.createElement('div');
          row.className = 'flex items-center justify-between gap-2 rounded-lg border border-slate-700 p-2 bg-slate-800 text-xs';
          const label = document.createElement('span');
          label.className = 'truncate';
          label.textContent = `${m.name} (${m.ip}) → ${m.room || 'nicht zugeordnet'} | ${m.status === 'listening' ? 'ONLINE' : m.status} ${m.sample_rate ? m.sample_rate + ' Hz' : ''}`;
          const edit = document.createElement('button');
          edit.className = 'px-2 py-1 bg-slate-700 rounded font-bold'; edit.textContent = '✎';
          edit.onclick = () => openMicrophoneEditor(m.id);
          const del = document.createElement('button');
          del.className = 'px-2 py-1 text-rose-300 bg-rose-950 rounded font-bold'; del.textContent = '×';
          del.onclick = () => deleteMicrophone(m.id);
          row.appendChild(label); row.appendChild(edit); row.appendChild(del);
          list.appendChild(row);
        }
      } catch (e) { box.textContent = 'Status nicht verfügbar: ' + e.message; }
    }
    function openRemoteSttModal() {
      document.getElementById('remoteSttUrl').textContent = 'Lade TCP-Ziel…';
      document.getElementById('remoteSttModal').classList.remove('hidden');
      refreshRemoteSttStatus();
    }
    setInterval(() => {
      if (!document.getElementById('remoteSttModal').classList.contains('hidden')) refreshRemoteSttStatus();
    }, 3000);
    function closeRemoteSttModal() { document.getElementById('remoteSttModal').classList.add('hidden'); }

    window.onload = () => {
      loadTabletConfig();
      setupViewportGestures();
      loadState();
    };
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    start_continuous_stt()
    start_remote_audio()
    cfg = get_log_config()
    print("==================================================")
    print("  Smart Home Server aktiv: http://0.0.0.0:5000")
    print("  Log-Level:              ", cfg.get("log_level", "INFO"))
    print("  STT Raw Logging:        ", "AKTIV" if cfg.get("log_stt_raw") else "DEAKTIVIERT")
    print("  Pi-Mikrofon lauscht auf:", WAKEWORDS)
    print("  TCP-Audio-Port:          ", REMOTE_AUDIO_PORT)
    print("==================================================")
    app.run(host="0.0.0.0", port=5000, debug=False)



