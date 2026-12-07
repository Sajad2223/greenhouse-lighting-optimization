#!/usr/bin/env python3
"""
Greenhouse supplemental LED control with Markov sunlight forecasting + CVXPY receding-horizon optimization.

What this version does (per your requests)
1) Uses ONLY the CVXPY optimizer (no heuristic controller, no perfect-knowledge baseline).
2) Runs two optimization tracks in parallel:
      - alpha=0.0   (cost-only)
      - alpha=alpha_other (e.g., 0.2)
   and logs/plots both.
3) Fixes repeated "Matplotlib is building the font cache..." by using a STABLE MPLCONFIGDIR
   (previous code used a per-run temp dir, which forced cache rebuild every run).
4) Cleans CSV outputs to avoid redundant columns while keeping everything needed to re-plot later.
5) Removes unused heuristic/baseline functions.
6) Keeps AUTO_USE_DEFAULTS logic (interactive vs hard-coded defaults).

Inputs expected (defaults)
  - ppfd_markov_model.pkl
  - (optional) NSRDB 5-min CSV (only if you enable CSV-based sunrise-credit)
"""

from __future__ import annotations

import os
import sys
import time
import pickle
import logging
import tempfile
import datetime
import json
import atexit
import threading
from zoneinfo import ZoneInfo
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import pandas as pd

# ----------------------------
# MQTT (PPFD on-demand via ESP32 modules)
# ----------------------------
try:
    import paho.mqtt.client as mqtt  # type: ignore
except Exception as _e:
    mqtt = None  # type: ignore
    _MQTT_IMPORT_ERROR: Optional[Exception] = _e
else:
    _MQTT_IMPORT_ERROR = None

# ----------------------------
# Matplotlib cache fix (must happen BEFORE importing matplotlib)
# ----------------------------
# Previous version used a per-run temp MPLCONFIGDIR (pid-based) -> forced font cache rebuild every run.
# Here we pick a STABLE, writable cache directory so the font cache is reused.
try:
    _HERE = Path(__file__).resolve().parent
except Exception:
    _HERE = Path.cwd()

def _pick_mplconfigdir() -> str:
    # If user already set MPLCONFIGDIR, keep it.
    env = os.environ.get('MPLCONFIGDIR', '').strip()
    if env:
        return env
    candidates: List[Path] = []
    # Prefer user cache if available
    try:
        candidates.append(Path.home() / '.cache' / 'matplotlib')
    except Exception:
        pass
    # Next to this script (useful in sandbox / project folders)
    candidates.append(_HERE / '.mplconfig')
    # Stable temp fallback (NOT pid-specific)
    candidates.append(Path(tempfile.gettempdir()) / 'mplconfig_matplotlib')

    for p in candidates:
        try:
            p.mkdir(parents=True, exist_ok=True)
            test = p / '__write_test__'
            test.write_text('ok')
            test.unlink(missing_ok=True)  # py3.8+: if missing_ok unsupported, it won't be missing
            return str(p)
        except Exception:
            continue
    # last resort: current working directory
    return str(Path.cwd())

os.environ['MPLCONFIGDIR'] = _pick_mplconfigdir()

# Quiet down matplotlib font-manager logs.
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------
# CVXPY (required in this version)
# ----------------------------
try:
    import cvxpy as cp  # type: ignore
except Exception as e:
    raise ImportError(
        "This script requires cvxpy. Install it (e.g., `pip install cvxpy`) and rerun."
    ) from e


# ----------------------------
# Tunable constants (edit here)
# ----------------------------
AUTO_USE_DEFAULTS = True

MODEL_PATH = "ppfd_markov_model.pkl"
NSRDB_CSV_PATH = None  # Optional: set to an NSRDB 5-min CSV if you enable sunrise_credit.
LOCAL_TIMEZONE = "America/New_York"
SAVE_PLOTS_DEFAULT = True

CONTROL_STEP_MIN = 5
DT_SECONDS = CONTROL_STEP_MIN * 60

# If True, sleep DT_SECONDS each control step (useful when swapping CSV with real sensors)
ENABLE_REALTIME_SLEEP_DEFAULT = True

# Electricity model defaults:
ELECTRICITY_PRICE_PER_KWH_DEFAULT = 0.12  # $/kWh (flat default)
LED_EFFICACY_UMOL_PER_J_DEFAULT = 2.7     # µmol/J (approx; adjust to your fixtures)

# Optional: Time-of-use (TOU) pricing list (24 values for hour 0..23). If None, uses flat price.
TOU_PRICE_PER_KWH: Optional[List[float]] = None

# ----------------------------
# PPFD sensor selection (MQTT request/reply)
# ----------------------------
# You have 6 PPFD modules. Choose which ones this controller reads (1..6) and averages them.
# Example: [1,2,3] will request PPFD from modules 1, 2, and 3 each step and use their average.
PPFD_SENSOR_MODULES_DEFAULT = [1, 2, 3, 4]

# Averaging behavior:
#  - We request ALL modules in PPFD_SENSOR_MODULES_DEFAULT each step.
#  - We average the readings we actually receive within the timeout window.
#  - If nothing arrives, we retry once, then fall back to the last good averaged PPFD (or NaN).
PPFD_MIN_VALID_SENSORS_DEFAULT = 1         # require at least this many replies to compute an average
PPFD_MULTI_QUIET_WINDOW_S_DEFAULT = 0.25   # stop waiting early if no new replies arrive for this long


# Local broker defaults (typically Mosquitto on your Raspberry Pi)
PPFD_MQTT_HOST_DEFAULT = "127.0.0.1"
PPFD_MQTT_PORT_DEFAULT = 1883
PPFD_MQTT_QOS_DEFAULT = 2

# Request/reply timing
PPFD_REPLY_TIMEOUT_S_DEFAULT = 5.0    # seconds to wait for a reply each attempt
PPFD_RETRY_WAIT_S = 7.0              # if no PPFD, wait this long and retry once


# ----------------------------
# LED command output (MQTT publish to ESP32 LED modules)
# ----------------------------
# Your ESP32 LED modules should subscribe to one of these module-topic names:
#   "1-2", "3-4", "5-6", "7-8", "9-10", "11-12"
# This script publishes a clean JSON payload like: {"pwm_percent":52.5}
ALLOWED_LED_MODULES = ("1-2", "3-4", "5-6", "7-8", "9-10", "11-12")

# Enable/disable sending LED commands from this script.
ENABLE_LED_COMMANDS_DEFAULT = True

# Local broker defaults (typically Mosquitto on your Raspberry Pi)
LED_MQTT_HOST_DEFAULT = "127.0.0.1"
LED_MQTT_PORT_DEFAULT = 1883
LED_MQTT_QOS_DEFAULT = 2

# Optional topic prefix. Example: "greenhouse/led/" -> topic becomes "greenhouse/led/1-2"
LED_MQTT_PREFIX_DEFAULT = ""

# Retain last PWM command on the broker (optional).
LED_MQTT_RETAIN_DEFAULT = True

# Mapping from optimized LED PPFD command (µmol m^-2 s^-1) to PWM percent.
# Mapping: pwm_percent = a*led_ppfd + b (tune a/b from calibration).
# NOTE: If you want "LED OFF" when led_ppfd=0, set LED_PWM_B_DEFAULT = 0.0.
LED_PWM_A_DEFAULT = 100/261.29
LED_PWM_B_DEFAULT = 0.0

# Choose which LED module topic receives each alpha track.
# Example: alpha=0.0 -> "1-2", alpha=alpha_other -> "3-4"
LED_MODULE_ALPHA0_DEFAULT = ""
LED_MODULE_ALPHA_OTHER_DEFAULT = "7-8"

# Safety: force 0% PWM before photoperiod start (regardless of a/b mapping).
LED_FORCE_OFF_BEFORE_PHOTOPERIOD_DEFAULT = True

# Print each publish (can be noisy in real-time).
LED_VERBOSE_PUBLISH_DEFAULT = True


# ----------------------------
# Utility helpers
# ----------------------------
def resolve_input_path(p: Optional[str]) -> Optional[str]:
    """Resolve input file paths robustly."""
    if not p:
        return None
    cand = [Path(p), _HERE / p, Path("/mnt/data") / p]
    for c in cand:
        if c.exists():
            return str(c)
    return p



def get_today_local_date() -> datetime.date:
    """Return today's date in LOCAL_TIMEZONE."""
    try:
        return datetime.datetime.now(ZoneInfo(LOCAL_TIMEZONE)).date()
    except Exception:
        return datetime.date.today()


def make_versioned_day_dir(parent: Path, base_name: str) -> Path:
    """Create parent/base_name; if it exists, create parent/base_name_v2, _v3, ..."""
    parent = Path(parent)
    ensure_dir(parent)
    cand = parent / base_name
    if not cand.exists():
        cand.mkdir(parents=True, exist_ok=False)
        return cand
    v = 2
    while True:
        cand_v = parent / f"{base_name}_v{v}"
        if not cand_v.exists():
            cand_v.mkdir(parents=True, exist_ok=False)
            return cand_v
        v += 1


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


# ----------------------------
# Console output logging (per run)
# ----------------------------
class _TeeIO:
    """Write everything to multiple stream-like objects."""
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            try:
                s.write(data)
            except Exception:
                pass
        self.flush()

    def flush(self):
        for s in self._streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return False


def start_run_output_logging(log_path: Path) -> Dict[str, Any]:
    """Redirect stdout/stderr to both console and a log file."""
    ensure_dir(Path(log_path).parent)
    f = open(log_path, "w", encoding="utf-8")
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _TeeIO(orig_out, f)  # type: ignore
    sys.stderr = _TeeIO(orig_err, f)  # type: ignore
    return {"orig_out": orig_out, "orig_err": orig_err, "file": f, "path": str(log_path)}


def stop_run_output_logging(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    try:
        sys.stdout = state["orig_out"]
        sys.stderr = state["orig_err"]
    finally:
        try:
            state["file"].flush()
        except Exception:
            pass
        try:
            state["file"].close()
        except Exception:
            pass



# ----------------------------
# PPFD input (MQTT on-demand)
# ----------------------------
def _try_parse_ppfd(payload: str) -> Optional[float]:
    payload = payload.strip()
    if not payload:
        return None
    # Ignore request echoes like "get"
    if payload.lower().startswith("get"):
        return None
    # Plain float
    try:
        return float(payload)
    except ValueError:
        pass
    # JSON: {"ppfd": 123.4}
    if payload.startswith("{") and payload.endswith("}"):
        try:
            data = json.loads(payload)
            if "ppfd" in data:
                return float(data["ppfd"])
        except Exception:
            return None
    return None


class PPFDOnDemandMQTT:
    """Persistent MQTT client that requests PPFD from one module on demand."""

    def __init__(self, host: str, port: int, module: int, qos: int = 0) -> None:
        if module < 1 or module > 6:
            raise ValueError("PPFD module must be in 1..6")
        self.host = host
        self.port = int(port)
        self.module = int(module)
        self.qos = int(qos)

        self.reply_topic = f"PPFD {self.module}"
        self.req_topic = f"PPFD {self.module}/get"

        self._lock = threading.Lock()
        self._evt = threading.Event()
        self._last_val: Optional[float] = None

        self._connected_evt = threading.Event()
        self._client = None

    def _ensure_client(self) -> None:
        if mqtt is None:
            raise ImportError(
                "paho-mqtt is required for MQTT PPFD reads, but it is not installed."
            ) from _MQTT_IMPORT_ERROR

        if self._client is not None:
            return

        # Unique-ish client id to avoid collisions
        cid = f"ppfd_req_{self.module}_{os.getpid()}_{int(time.time())}"
        c = mqtt.Client(client_id=cid, clean_session=True)
        self._client = c

        def on_connect(client, userdata, flags, rc):
            if rc != 0:
                # leave connected_evt unset
                return
            try:
                client.subscribe(self.reply_topic, qos=self.qos)
            finally:
                self._connected_evt.set()

        def on_message(client, userdata, msg):
            if msg.topic != self.reply_topic:
                return
            payload = msg.payload.decode(errors="ignore").strip()
            val = _try_parse_ppfd(payload)
            if val is None:
                return
            with self._lock:
                self._last_val = float(val)
                self._evt.set()

        def on_disconnect(client, userdata, rc):
            # Force reconnect on next request
            self._connected_evt.clear()

        c.on_connect = on_connect
        c.on_message = on_message
        c.on_disconnect = on_disconnect

    def connect(self, timeout_s: float = 5.0) -> bool:
        self._ensure_client()
        assert self._client is not None

        # If already connected (connected_evt set), keep it.
        if self._connected_evt.is_set():
            return True

        self._connected_evt.clear()
        try:
            self._client.connect(self.host, self.port, keepalive=30)
            self._client.loop_start()
        except Exception:
            return False

        # Wait for connect callback
        ok = self._connected_evt.wait(timeout=timeout_s)
        return bool(ok)

    def request_ppfd(self, timeout_s: float = 2.0) -> Optional[float]:
        if not self.connect():
            return None
        assert self._client is not None

        with self._lock:
            self._evt.clear()
            self._last_val = None

        try:
            # Publish the request
            self._client.publish(self.req_topic, payload="get", qos=self.qos, retain=False)
        except Exception:
            return None

        if not self._evt.wait(timeout=timeout_s):
            return None

        with self._lock:
            return self._last_val

    def close(self) -> None:
        try:
            if self._client is not None:
                try:
                    self._client.loop_stop()
                except Exception:
                    pass
                try:
                    self._client.disconnect()
                except Exception:
                    pass
        finally:
            self._client = None
            self._connected_evt.clear()

class PPFDOnDemandMQTTMulti:
    """Persistent MQTT client that requests PPFD from multiple modules on demand.

    - Publishes a request to each "PPFD <m>/get" topic.
    - Listens on each "PPFD <m>" reply topic.
    - Returns the average of the replies received within the timeout window.
    """

    def __init__(
        self,
        host: str,
        port: int,
        modules: List[int],
        qos: int = 0,
        *,
        min_valid_sensors: int = 1,
        quiet_window_s: float = 0.25,
    ) -> None:
        mods = [int(m) for m in (modules or [])]
        mods = sorted(set(mods))
        if not mods:
            raise ValueError("PPFD modules list is empty.")
        for m in mods:
            if m < 1 or m > 6:
                raise ValueError("PPFD module numbers must be in 1..6")
        self.host = str(host)
        self.port = int(port)
        self.modules = mods
        self.qos = int(qos)

        self.min_valid_sensors = int(max(1, min(int(min_valid_sensors), len(self.modules))))
        self.quiet_window_s = float(max(0.0, quiet_window_s))

        self.reply_topics = {m: f"PPFD {m}" for m in self.modules}
        self.req_topics = {m: f"PPFD {m}/get" for m in self.modules}

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._client = None
        self._connected_evt = threading.Event()

        # per-request state
        self._cycle_seen: set[int] = set()
        self._cycle_vals: Dict[int, float] = {}
        self._last_msg_time: float = 0.0

    def _ensure_client(self) -> None:
        if mqtt is None:
            raise ImportError(
                "paho-mqtt is required for MQTT PPFD reads, but it is not installed."
            ) from _MQTT_IMPORT_ERROR

        if self._client is not None:
            return

        cid = f"ppfd_req_multi_{os.getpid()}_{int(time.time())}"
        c = mqtt.Client(client_id=cid, clean_session=True)
        self._client = c

        def on_connect(client, userdata, flags, rc):
            if rc != 0:
                return
            try:
                for m in self.modules:
                    client.subscribe(self.reply_topics[m], qos=self.qos)
            finally:
                self._connected_evt.set()

        def on_message(client, userdata, msg):
            # topic format: "PPFD <m>"
            topic = (msg.topic or "").strip()
            if not topic.startswith("PPFD "):
                return
            try:
                m = int(topic.split()[1])
            except Exception:
                return
            if m not in self.reply_topics:
                return

            payload = msg.payload.decode(errors="ignore").strip()
            val = _try_parse_ppfd(payload)
            if val is None or (not np.isfinite(val)):
                return

            with self._cv:
                self._cycle_seen.add(m)
                self._cycle_vals[m] = float(val)
                self._last_msg_time = time.time()
                self._cv.notify_all()

        def on_disconnect(client, userdata, rc):
            self._connected_evt.clear()

        c.on_connect = on_connect
        c.on_message = on_message
        c.on_disconnect = on_disconnect

    def connect(self, timeout_s: float = 5.0) -> bool:
        self._ensure_client()
        assert self._client is not None

        if self._connected_evt.is_set():
            return True

        self._connected_evt.clear()
        try:
            self._client.connect(self.host, self.port, keepalive=30)
            self._client.loop_start()
        except Exception:
            return False

        ok = self._connected_evt.wait(timeout=timeout_s)
        return bool(ok)

    def request_ppfd_values(self, timeout_s: float = 2.0) -> Dict[int, float]:
        """Request PPFD from all modules once; return {module: ppfd} for replies received."""
        if not self.connect():
            return {}

        assert self._client is not None

        with self._cv:
            self._cycle_seen = set()
            self._cycle_vals = {}
            self._last_msg_time = 0.0

        # Publish requests to all modules (back-to-back)
        try:
            for m in self.modules:
                self._client.publish(self.req_topics[m], payload="get", qos=self.qos, retain=False)
        except Exception:
            return {}

        deadline = time.time() + float(timeout_s)
        got_any = False

        with self._cv:
            while True:
                now = time.time()
                if now >= deadline:
                    break

                n = len(self._cycle_seen)
                if n >= self.min_valid_sensors:
                    got_any = True

                # stop early if:
                #   - all modules replied, OR
                #   - we already got >=min_valid and then no new message arrives for quiet_window_s
                if n >= len(self.modules):
                    break
                if got_any and self.quiet_window_s > 0.0 and self._last_msg_time > 0.0:
                    if (now - self._last_msg_time) >= self.quiet_window_s:
                        break

                # Wait for more replies (or until deadline)
                remaining = max(0.0, deadline - now)
                self._cv.wait(timeout=min(remaining, max(0.05, self.quiet_window_s or 0.25)))

            return dict(self._cycle_vals)

    def request_ppfd_avg(self, timeout_s: float = 2.0) -> Optional[float]:
        vals = self.request_ppfd_values(timeout_s=timeout_s)
        if not vals:
            return None
        arr = np.array(list(vals.values()), dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < max(1, self.min_valid_sensors):
            return None
        return float(np.mean(arr))

    def close(self) -> None:
        try:
            if self._client is not None:
                try:
                    self._client.loop_stop()
                except Exception:
                    pass
                try:
                    self._client.disconnect()
                except Exception:
                    pass
        finally:
            self._client = None
            self._connected_evt.clear()


# Globals (configured in main() runtime inputs)
PPFD_SENSOR_MODULES = list(PPFD_SENSOR_MODULES_DEFAULT)
PPFD_MIN_VALID_SENSORS = PPFD_MIN_VALID_SENSORS_DEFAULT
PPFD_MULTI_QUIET_WINDOW_S = PPFD_MULTI_QUIET_WINDOW_S_DEFAULT
PPFD_MQTT_HOST = PPFD_MQTT_HOST_DEFAULT
PPFD_MQTT_PORT = PPFD_MQTT_PORT_DEFAULT
PPFD_MQTT_QOS = PPFD_MQTT_QOS_DEFAULT
PPFD_REPLY_TIMEOUT_S = PPFD_REPLY_TIMEOUT_S_DEFAULT

_PPFD_CLIENT: Optional[PPFDOnDemandMQTTMulti] = None
_LAST_GOOD_PPFD: Optional[float] = None


def _get_ppfd_client() -> PPFDOnDemandMQTTMulti:
    global _PPFD_CLIENT
    mods = [int(m) for m in (PPFD_SENSOR_MODULES or [])]
    mods = sorted(set(mods)) if mods else list(PPFD_SENSOR_MODULES_DEFAULT)

    # Recreate client if configuration changed (host/port/qos/modules)
    if (
        _PPFD_CLIENT is None
        or getattr(_PPFD_CLIENT, "host", None) != str(PPFD_MQTT_HOST)
        or getattr(_PPFD_CLIENT, "port", None) != int(PPFD_MQTT_PORT)
        or getattr(_PPFD_CLIENT, "qos", None) != int(PPFD_MQTT_QOS)
        or getattr(_PPFD_CLIENT, "modules", None) != mods
        or getattr(_PPFD_CLIENT, "min_valid_sensors", None) != int(PPFD_MIN_VALID_SENSORS)
        or getattr(_PPFD_CLIENT, "quiet_window_s", None) != float(PPFD_MULTI_QUIET_WINDOW_S)
    ):
        if _PPFD_CLIENT is not None:
            try:
                _PPFD_CLIENT.close()
            except Exception:
                pass
        _PPFD_CLIENT = PPFDOnDemandMQTTMulti(
            host=str(PPFD_MQTT_HOST),
            port=int(PPFD_MQTT_PORT),
            modules=list(mods),
            qos=int(PPFD_MQTT_QOS),
            min_valid_sensors=int(PPFD_MIN_VALID_SENSORS),
            quiet_window_s=float(PPFD_MULTI_QUIET_WINDOW_S),
        )
    return _PPFD_CLIENT


def shutdown_ppfd_client() -> None:
    global _PPFD_CLIENT
    if _PPFD_CLIENT is not None:
        try:
            _PPFD_CLIENT.close()
        finally:
            _PPFD_CLIENT = None


def read_ppfd_value(ts: Optional[pd.Timestamp] = None) -> float:
    """Read current PPFD (sunlight) as the average of multiple ESP32 PPFD modules via MQTT.

    Robustness:
      - Requests PPFD from ALL modules in PPFD_SENSOR_MODULES.
      - Averages whatever valid replies arrive within PPFD_REPLY_TIMEOUT_S (requires >= PPFD_MIN_VALID_SENSORS).
      - If no valid average is produced, waits PPFD_RETRY_WAIT_S and retries once.
      - If still no PPFD, falls back to the last good averaged PPFD (if available), else NaN.
    """
    global _LAST_GOOD_PPFD

    client = _get_ppfd_client()

    def _avg_from_vals(vals: Dict[int, float]) -> Optional[float]:
        if not vals:
            return None
        arr = np.array(list(vals.values()), dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < max(1, int(PPFD_MIN_VALID_SENSORS)):
            return None
        return float(np.mean(arr))

    def _fmt(vals: Dict[int, float]) -> str:
        if not vals:
            return "{}"
        parts = ",".join([f"{m}:{vals[m]:.1f}" for m in sorted(vals.keys())])
        return "{" + parts + "}"

    vals = client.request_ppfd_values(timeout_s=float(PPFD_REPLY_TIMEOUT_S))
    avg = _avg_from_vals(vals)

    if avg is None or (not np.isfinite(avg)):
        time.sleep(float(PPFD_RETRY_WAIT_S))
        vals = client.request_ppfd_values(timeout_s=float(PPFD_REPLY_TIMEOUT_S))
        avg = _avg_from_vals(vals)

    if avg is None or (not np.isfinite(avg)):
        fallback = _LAST_GOOD_PPFD
        if fallback is not None and np.isfinite(fallback):
            if ts is not None:
                print(f"[PPFD] {ts} -> (no reply; using last_avg={fallback:.3f})")
            else:
                print(f"[PPFD] (no reply; using last_avg={fallback:.3f})")
            return float(fallback)
        if ts is not None:
            print(f"[PPFD] {ts} -> (no reply; returning NaN)")
        else:
            print("[PPFD] (no reply; returning NaN)")
        return float("nan")

    avg = float(avg)
    _LAST_GOOD_PPFD = avg

    mods = getattr(client, "modules", None) or list(PPFD_SENSOR_MODULES_DEFAULT)
    n = len(vals) if isinstance(vals, dict) else 0
    if ts is not None:
        print(f"[PPFD] {ts} -> avg={avg:.3f}  n={n}/{len(mods)}  vals={_fmt(vals)}")
    else:
        print(f"[PPFD] avg={avg:.3f}  n={n}/{len(mods)}  vals={_fmt(vals)}")
    return avg



# ----------------------------
# LED output (MQTT publish)
# ----------------------------

def _sanitize_led_module(module: str, default: str) -> str:
    m = (module or "").strip()
    if m in ALLOWED_LED_MODULES:
        return m
    print(f"[WARN] Invalid LED module '{module}'. Using default '{default}'. Allowed: {ALLOWED_LED_MODULES}")
    return default


def ppfd_to_pwm_percent(led_ppfd: float, a: float, b: float) -> float:
    """Convert optimized LED command (PPFD) to PWM percent using the linear user mapping.

    PWM% = a * PPFD + b, clipped to [0, 100]. Any non-finite input returns 0.
    """
    try:
        pwm = float(a) * float(led_ppfd) + float(b)
    except Exception:
        return 0.0
    if not np.isfinite(pwm):
        return 0.0
    return float(np.clip(pwm, 0.0, 100.0))


class LEDPWMCommandMQTT:
    """Persistent MQTT publisher to send PWM commands to LED modules."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        prefix: str = "",
        qos: int = 0,
        retain: bool = False,
        verbose: bool = False,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.prefix = str(prefix)
        self.qos = int(qos)
        self.retain = bool(retain)
        self.verbose = bool(verbose)

        self._client = None
        self._connected_evt = threading.Event()

    def _ensure_client(self) -> None:
        if mqtt is None:
            raise ImportError(
                "paho-mqtt is required for MQTT LED publishing, but it is not installed."
            ) from _MQTT_IMPORT_ERROR

        if self._client is not None:
            return

        cid = f"led_cmd_{os.getpid()}_{int(time.time())}"
        # Try to use new callback API without warnings when available
        try:
            c = mqtt.Client(
                client_id=cid,
                clean_session=True,
                protocol=mqtt.MQTTv311,
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,  # type: ignore[attr-defined]
            )
        except Exception:
            c = mqtt.Client(client_id=cid, clean_session=True, protocol=mqtt.MQTTv311)

        def on_connect(client, userdata, flags, reason_code, properties=None):
            # paho v2 uses reason_code; older uses rc (int). Accept both.
            try:
                rc = int(reason_code)
            except Exception:
                rc = 0
            if rc == 0:
                self._connected_evt.set()
            if self.verbose:
                print(f"[LED MQTT] Connected to {self.host}:{self.port} (rc={rc})")

        def on_disconnect(client, userdata, reason_code, properties=None):
            self._connected_evt.clear()
            if self.verbose:
                try:
                    rc = int(reason_code)
                except Exception:
                    rc = -1
                print(f"[LED MQTT] Disconnected (rc={rc}).")

        c.on_connect = on_connect
        c.on_disconnect = on_disconnect

        # Auto-reconnect backoff if supported
        try:
            c.reconnect_delay_set(min_delay=1, max_delay=30)
        except Exception:
            pass

        self._client = c

    def connect(self, timeout_s: float = 5.0) -> bool:
        self._ensure_client()
        assert self._client is not None

        if self._connected_evt.is_set():
            return True

        self._connected_evt.clear()
        try:
            self._client.connect(self.host, self.port, keepalive=30)
            self._client.loop_start()
        except Exception as e:
            if self.verbose:
                print(f"[LED MQTT] Connect failed: {e}")
            return False

        ok = self._connected_evt.wait(timeout=timeout_s)
        return bool(ok)

    def publish_pwm(self, module: str, pwm_percent: float) -> bool:
        if module not in ALLOWED_LED_MODULES:
            raise ValueError(f"LED module must be one of {ALLOWED_LED_MODULES}, got {module!r}")

        if not self.connect():
            return False
        assert self._client is not None

        topic = f"{self.prefix}{module}"
        payload = json.dumps({"pwm_percent": float(pwm_percent)}, separators=(",", ":"))

        try:
            info = self._client.publish(topic, payload=payload, qos=self.qos, retain=self.retain)
            # wait_for_publish exists in paho; if it fails, we'll still consider it attempted
            try:
                info.wait_for_publish(timeout=2.0)
            except Exception:
                pass
            if self.verbose:
                r = "retain" if self.retain else "no-retain"
                print(f"[LED PUB] topic={topic} qos={self.qos} {r} payload={payload}")
            return True
        except Exception as e:
            if self.verbose:
                print(f"[LED MQTT] Publish failed: {e}")
            return False

    def close(self) -> None:
        try:
            if self._client is not None:
                try:
                    self._client.loop_stop()
                except Exception:
                    pass
                try:
                    self._client.disconnect()
                except Exception:
                    pass
        finally:
            self._client = None
            self._connected_evt.clear()


# Globals (configured in main() runtime inputs)
ENABLE_LED_COMMANDS = ENABLE_LED_COMMANDS_DEFAULT
LED_MQTT_HOST = LED_MQTT_HOST_DEFAULT
LED_MQTT_PORT = LED_MQTT_PORT_DEFAULT
LED_MQTT_QOS = LED_MQTT_QOS_DEFAULT
LED_MQTT_PREFIX = LED_MQTT_PREFIX_DEFAULT
LED_MQTT_RETAIN = LED_MQTT_RETAIN_DEFAULT

LED_PWM_A = LED_PWM_A_DEFAULT
LED_PWM_B = LED_PWM_B_DEFAULT

LED_MODULE_ALPHA0 = LED_MODULE_ALPHA0_DEFAULT
LED_MODULE_ALPHA_OTHER = LED_MODULE_ALPHA_OTHER_DEFAULT
LED_FORCE_OFF_BEFORE_PHOTOPERIOD = LED_FORCE_OFF_BEFORE_PHOTOPERIOD_DEFAULT
LED_VERBOSE_PUBLISH = LED_VERBOSE_PUBLISH_DEFAULT

_LED_PUBLISHER: Optional[LEDPWMCommandMQTT] = None


def _get_led_publisher() -> LEDPWMCommandMQTT:
    global _LED_PUBLISHER
    if _LED_PUBLISHER is None:
        _LED_PUBLISHER = LEDPWMCommandMQTT(
            host=str(LED_MQTT_HOST),
            port=int(LED_MQTT_PORT),
            prefix=str(LED_MQTT_PREFIX),
            qos=int(LED_MQTT_QOS),
            retain=bool(LED_MQTT_RETAIN),
            verbose=bool(LED_VERBOSE_PUBLISH),
        )
    return _LED_PUBLISHER


def shutdown_led_publisher() -> None:
    global _LED_PUBLISHER
    if _LED_PUBLISHER is not None:
        try:
            _LED_PUBLISHER.close()
        finally:
            _LED_PUBLISHER = None

# Ensure MQTT clients are closed on any exit path (including exceptions)
atexit.register(shutdown_ppfd_client)
atexit.register(shutdown_led_publisher)



def try_publish_led_step(module: str, pwm_percent: float) -> bool:
    """Best-effort publish. Returns True on success, False otherwise."""
    if not ENABLE_LED_COMMANDS:
        return False
    try:
        pub = _get_led_publisher()
        return bool(pub.publish_pwm(module=module, pwm_percent=float(pwm_percent)))
    except Exception as e:
        # Don't crash the control loop due to LED publish failures.
        print(f"[WARN] LED publish failed for module={module}: {e}")
        return False

def parse_hhmm(hhmm: str) -> Tuple[int, int]:
    hhmm = hhmm.strip()
    if ":" not in hhmm:
        raise ValueError("Time must be HH:MM")
    h, m = hhmm.split(":")
    return int(h), int(m)


def prompt_with_default(prompt: str, default: str) -> str:
    s = input(f"{prompt} [{default}]: ").strip()
    return s if s else default


def safe_float(s: str, default: float) -> float:
    try:
        return float(s)
    except Exception:
        return float(default)


def prompt_yes_no(prompt: str, default_yes: bool = True) -> bool:
    d = "Y/n" if default_yes else "y/N"
    s = input(f"{prompt} ({d}): ").strip().lower()
    if not s:
        return default_yes
    return s.startswith("y")


def parse_int_list(s: str, *, lo: int = 1, hi: int = 6) -> List[int]:
    """Parse a comma/space-separated list of integers and return a sorted unique list.

    Example inputs: "4", "1,2,3", "1 2 3", "1, 2, 3"
    """
    raw = (s or "").replace(",", " ").strip()
    parts = [p for p in raw.split() if p]
    if not parts:
        raise ValueError("Empty list.")
    out: List[int] = []
    for p in parts:
        try:
            v = int(float(p))  # accept "3.0" from some prompts
        except Exception as e:
            raise ValueError(f"Invalid integer: {p!r}") from e
        if v < lo or v > hi:
            raise ValueError(f"Value {v} out of range [{lo}..{hi}]")
        out.append(v)
    return sorted(set(out))


def parse_24_hourly_prices(s: str) -> List[float]:
    parts = [p.strip() for p in s.replace(",", " ").split() if p.strip()]
    if len(parts) != 24:
        raise ValueError(f"Need exactly 24 values, got {len(parts)}")
    vals = [float(x) for x in parts]
    if any((not np.isfinite(v) or v < 0.0) for v in vals):
        raise ValueError("All TOU prices must be finite and >= 0")
    return vals


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


# ----------------------------
# Markov model wrapper
# ----------------------------
MarkovKey = Tuple[int, int, int]  # (month, day_flag, zone_idx)


def _patch_numpy_private_modules_for_pickle() -> None:
    """
    Some pickles reference old numpy private modules. Patch best-effort to keep loading robust.
    """
    import types
    if "numpy._core" not in sys.modules:
        sys.modules["numpy._core"] = types.ModuleType("numpy._core")
    if "numpy._core._multiarray_umath" not in sys.modules:
        try:
            import numpy.core._multiarray_umath as mau  # type: ignore
            sys.modules["numpy._core._multiarray_umath"] = mau  # type: ignore
        except Exception:
            pass


@dataclass

class MarkovModel:
    ppfd_per_wm2: float
    n_bins: int
    n_daylight_zones: int  # expected 4
    edges: np.ndarray      # shape (n_bins+1,)
    rep: np.ndarray        # shape (n_bins,)
    probs: Dict[MarkovKey, np.ndarray]  # each matrix shape (n_bins, n_bins)
    sunrise_by_doy_min: Optional[np.ndarray] = None  # index 0 unused; 1..366
    sunset_by_doy_min: Optional[np.ndarray] = None   # index 0 unused; 1..366

    def ppfd_to_bin(self, ppfd: float) -> int:
        idx = int(np.searchsorted(self.edges, float(ppfd), side="right") - 1)
        if idx < 0:
            return 0
        if idx >= self.n_bins:
            return self.n_bins - 1
        return idx

    def zone_key_for_timestamp(self, ts: pd.Timestamp) -> MarkovKey:
        month = int(ts.month)
        t_min = ts.hour * 60 + ts.minute
        doy = int(ts.dayofyear)

        if self.sunrise_by_doy_min is None or self.sunset_by_doy_min is None:
            sunrise_min, sunset_min = 6 * 60, 18 * 60
        else:
            sunrise_min = float(self.sunrise_by_doy_min[doy])
            sunset_min = float(self.sunset_by_doy_min[doy])

        if not np.isfinite(sunrise_min) or not np.isfinite(sunset_min) or not (sunrise_min < sunset_min):
            return (month, 0, -1)

        if t_min < sunrise_min or t_min >= sunset_min:
            return (month, 0, -1)

        frac = (t_min - sunrise_min) / (sunset_min - sunrise_min)
        zone_idx = int(np.floor(frac * self.n_daylight_zones))
        zone_idx = int(np.clip(zone_idx, 0, self.n_daylight_zones - 1))
        return (month, 1, zone_idx)

    def forecast_expected_ppfd_with_Pseq(self, P_seq: List[np.ndarray], start_bin: int) -> np.ndarray:
        Hm1 = len(P_seq)
        H = Hm1 + 1
        dist = np.zeros(self.n_bins, dtype=float)
        dist[int(np.clip(start_bin, 0, self.n_bins - 1))] = 1.0
        out = np.full(H, np.nan, dtype=float)
        for k in range(Hm1):
            dist = dist @ P_seq[k]
            out[k + 1] = float(dist @ self.rep)
        return out

def _preview_obj(obj: Any, depth: int = 1, max_items: int = 6) -> str:
    """Small, safe structural preview for debugging odd pickle layouts."""
    t = type(obj).__name__
    if depth <= 0:
        return t
    if isinstance(obj, dict):
        keys = list(obj.keys())[:max_items]
        return f"{t}(keys={keys}{'...' if len(obj)>max_items else ''})"
    if isinstance(obj, (list, tuple)):
        parts = []
        for i, it in enumerate(list(obj)[:max_items]):
            parts.append(f"{i}:{_preview_obj(it, depth-1, max_items)}")
        return f"{t}(len={len(obj)} [{', '.join(parts)}]{', ...' if len(obj)>max_items else ''})"
    # dataclass / custom object
    attrs = []
    for k in ("model", "edges", "rep", "probs", "ppfd_per_wm2", "n_bins", "n_zones", "n_daylight_zones", "sun_table"):
        if hasattr(obj, k):
            attrs.append(k)
    if attrs:
        return f"{t}(attrs={attrs})"
    return t


def _find_first_dict_with_keys(obj: Any, required: Tuple[str, ...], max_depth: int = 4) -> Optional[dict]:
    """Recursively search (dict/tuple/list) for a dict containing required keys."""
    if max_depth < 0:
        return None
    if isinstance(obj, dict):
        if all(k in obj for k in required):
            return obj
        for v in obj.values():
            hit = _find_first_dict_with_keys(v, required, max_depth - 1)
            if hit is not None:
                return hit
        return None
    if isinstance(obj, (list, tuple)):
        for it in obj:
            hit = _find_first_dict_with_keys(it, required, max_depth - 1)
            if hit is not None:
                return hit
    return None


def _find_first_number(obj: Any, names: Tuple[str, ...], max_depth: int = 4) -> Optional[float]:
    """Recursively find a numeric field in nested dict/tuple/list structures."""
    if max_depth < 0:
        return None
    if isinstance(obj, dict):
        for n in names:
            if n in obj:
                try:
                    return float(obj[n])
                except Exception:
                    pass
        for v in obj.values():
            hit = _find_first_number(v, names, max_depth - 1)
            if hit is not None:
                return hit
        return None
    if isinstance(obj, (list, tuple)):
        for it in obj:
            hit = _find_first_number(it, names, max_depth - 1)
            if hit is not None:
                return hit
    return None


def _find_first_int(obj: Any, names: Tuple[str, ...], max_depth: int = 4) -> Optional[int]:
    x = _find_first_number(obj, names, max_depth=max_depth)
    if x is None:
        return None
    try:
        return int(x)
    except Exception:
        return None


def load_markov_model(path: str) -> Tuple[dict, MarkovModel]:
    _patch_numpy_private_modules_for_pickle()
    with open(path, "rb") as f:
        obj = pickle.load(f)

    if not isinstance(obj, dict):
        raise TypeError(f"Expected top-level pickle to be dict, got {type(obj)}")

    mm = obj.get("model", None)
    if not isinstance(mm, dict):
        raise TypeError(f"Expected obj['model'] to be dict, got {type(mm)}")

    edges = np.array(mm["edges"], dtype=float)
    rep = np.array(mm["rep"], dtype=float)
    probs = mm["probs"]
    if not isinstance(probs, dict):
        raise TypeError(f"Expected model['probs'] to be dict, got {type(probs)}")

    sunrise_by_doy = None
    sunset_by_doy = None
    st = obj.get("sun_table", None)
    if isinstance(st, pd.DataFrame) and set(["doy", "sunrise_min", "sunset_min"]).issubset(st.columns):
        sunrise_by_doy = np.full(367, np.nan, dtype=float)
        sunset_by_doy = np.full(367, np.nan, dtype=float)
        for _, r in st[["doy", "sunrise_min", "sunset_min"]].iterrows():
            doy = int(r["doy"])
            if 1 <= doy <= 366:
                sunrise_by_doy[doy] = float(r["sunrise_min"])
                sunset_by_doy[doy] = float(r["sunset_min"])

    mk = MarkovModel(
        ppfd_per_wm2=float(obj["ppfd_per_wm2"]),
        n_bins=int(obj["n_bins"]),
        n_daylight_zones=int(obj["n_zones"]),
        edges=edges,
        rep=rep,
        probs=probs,
        sunrise_by_doy_min=sunrise_by_doy,
        sunset_by_doy_min=sunset_by_doy,
    )
    return obj, mk

def print_model_structure(obj: Any) -> None:
    print("\n=== ppfd_markov_model.pkl structure ===")
    print(f"Top-level type: {type(obj)}")
    print("Preview:", _preview_obj(obj, depth=2))
    if isinstance(obj, dict):
        print(f"Top-level keys: {list(obj.keys())[:40]}")
        mm = obj.get("model", None)
        if isinstance(mm, dict):
            print("model keys:", list(mm.keys())[:40])
            probs = mm.get("probs", None)
            if isinstance(probs, dict) and probs:
                keys = list(probs.keys())
                print("probs key example:", keys[:5])
    elif isinstance(obj, (tuple, list)):
        print(f"Top-level length: {len(obj)}")
        for i, it in enumerate(list(obj)[:10]):
            print(f"  [{i}] type={type(it)} preview={_preview_obj(it, depth=1)}")
    print("=== end structure ===\n")

# ----------------------------
# NSRDB parsing & sunrise/sunset fallback
# ----------------------------
def load_nsrdb_5min(path: str) -> pd.DataFrame:
    """
    NSRDB CSV format:
      Row 0: metadata headers
      Row 1: metadata values
      Row 2: data column headers
      Row 3+: data rows
    We read from row 2 onward.
    """
    df = pd.read_csv(path, skiprows=2)
    required = {"Year", "Month", "Day", "Hour", "Minute", "GHI"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"NSRDB CSV missing columns: {missing}. Found: {list(df.columns)}")

    ts = pd.to_datetime(dict(
        year=df["Year"], month=df["Month"], day=df["Day"], hour=df["Hour"], minute=df["Minute"]
    ), errors="coerce")
    df = df.assign(timestamp=ts).dropna(subset=["timestamp"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")

    df["GHI"] = pd.to_numeric(df["GHI"], errors="coerce").fillna(0.0)

    full_index = pd.date_range(df.index.min(), df.index.max(), freq=f"{CONTROL_STEP_MIN}min")
    if not df.index.equals(full_index):
        df = df.reindex(full_index)
        df["GHI"] = df["GHI"].interpolate(limit_direction="both").fillna(0.0)

    return df[["GHI"]]
# ----------------------------
# Sunrise-credit DLI helper
# ----------------------------
def compute_dli_from_sunrise_to_start(
    df_ppfd: pd.DataFrame,
    mk: MarkovModel,
    day: pd.Timestamp,
    start_dt: pd.Timestamp,
    ppfd_max_absorb: float,
) -> Tuple[float, pd.Timestamp]:
    """
    Compute sunlight-only DLI from sunrise to photoperiod start_dt.

    v2-like behavior:
      - Prefer realized PPFD column ('ppfd_sun_real' / 'PPFD_sun_real') if available.
      - If that column is missing but 'GHI' exists, fall back to converting GHI->PPFD using mk.ppfd_per_wm2.

    Returns: (dli_mol, sunrise_timestamp_aligned)
    """
    doy = int(day.dayofyear)
    sunrise_min = np.nan
    if mk.sunrise_by_doy_min is not None and 1 <= doy < len(mk.sunrise_by_doy_min):
        sunrise_min = float(mk.sunrise_by_doy_min[doy])
    if not np.isfinite(sunrise_min):
        sunrise_min = 6.0 * 60.0

    midnight = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=0, minute=0)
    sunrise_dt = midnight + pd.Timedelta(minutes=float(sunrise_min))
    sunrise_dt_aligned = sunrise_dt.ceil(f"{CONTROL_STEP_MIN}min")

    if start_dt <= sunrise_dt_aligned:
        return 0.0, sunrise_dt_aligned

    pre_end = start_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN)
    if pre_end < sunrise_dt_aligned:
        return 0.0, sunrise_dt_aligned

    idx_pre = pd.date_range(sunrise_dt_aligned, pre_end, freq=f"{CONTROL_STEP_MIN}min")
    if len(idx_pre) == 0:
        return 0.0, sunrise_dt_aligned

    if df_ppfd is None or len(df_ppfd) == 0:
        return 0.0, sunrise_dt_aligned

    w_pre = df_ppfd.reindex(idx_pre)

    # Prefer realized PPFD
    col = None
    if "ppfd_sun_real" in w_pre.columns:
        col = "ppfd_sun_real"
    elif "PPFD_sun_real" in w_pre.columns:
        col = "PPFD_sun_real"

    if col is not None:
        if w_pre[col].isna().any():
            w_pre[col] = w_pre[col].interpolate(limit_direction="both").fillna(0.0)
        ppfd = w_pre[col].to_numpy(dtype=float)
    else:
        # v3 compatibility fallback: use GHI if available
        if "GHI" not in w_pre.columns:
            raise KeyError("df must contain 'ppfd_sun_real' (preferred) or 'GHI' (fallback) for sunrise-credit.")
        ghi = w_pre["GHI"].to_numpy(dtype=float)
        ghi = np.nan_to_num(ghi, nan=0.0, posinf=0.0, neginf=0.0)
        ppfd = ghi * float(getattr(mk, "ppfd_per_wm2", 0.0))

    ppfd_clip = np.minimum(np.maximum(ppfd, 0.0), float(ppfd_max_absorb))
    dli_pre = float(np.sum(ppfd_clip) * DT_SECONDS / 1e6)
    return dli_pre, sunrise_dt_aligned

def sunrise_timestamp_for_day(day: pd.Timestamp, mk: MarkovModel) -> pd.Timestamp:
    """Best-effort sunrise timestamp for a given day (local date).

    Uses mk.sunrise_by_doy_min if available; otherwise falls back to 06:00.
    """
    try:
        ts_day = pd.Timestamp(day)
    except Exception:
        ts_day = pd.Timestamp.now()

    doy = int(ts_day.dayofyear)
    sunrise_min = np.nan
    try:
        if mk.sunrise_by_doy_min is not None and 1 <= doy < len(mk.sunrise_by_doy_min):
            sunrise_min = float(mk.sunrise_by_doy_min[doy])
    except Exception:
        sunrise_min = np.nan

    if not np.isfinite(sunrise_min):
        sunrise_min = 6 * 60.0  # fallback 06:00

    return pd.Timestamp(year=ts_day.year, month=ts_day.month, day=ts_day.day) + pd.Timedelta(minutes=sunrise_min)

# ----------------------------
# Energy & pricing
# ----------------------------
def price_per_kwh(ts: pd.Timestamp, flat_price: float) -> float:
    if TOU_PRICE_PER_KWH is None:
        return float(flat_price)
    return float(TOU_PRICE_PER_KWH[int(ts.hour)])


def led_energy_kwh_from_ppfd(led_ppfd: float, dt_seconds: float, efficacy_umol_per_j: float) -> float:
    """
    Convert PPFD (µmol m^-2 s^-1) to electrical energy per m^2 for a time step.
      photons (µmol) = PPFD * dt
      joules = photons / efficacy (µmol/J)
      kWh = joules / 3.6e6
    """
    photons_umol = float(led_ppfd) * float(dt_seconds)
    joules = photons_umol / max(1e-12, float(efficacy_umol_per_j))
    return joules / 3.6e6


# ----------------------------
# CVXPY optimization (LP + peak penalty)
# ----------------------------
@dataclass
class OptResult:
    status: str
    objective: float
    led_plan: np.ndarray           # length H
    required_led_mol: float
    achievable_led_mol: float
    dli_slack_mol: float
    notes: str = ""


def solve_min_cost_led_plan_cvxpy(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,   # length H, includes current step as real
    dli_so_far_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
    alpha_peak: float = 0.0,
    *,
    solver: Optional[str] = None,
) -> OptResult:
    """
    minimize    sum_t c_t * x_t  +  alpha_peak * peak_scale * p
    s.t.        0 <= x_t <= u_max_t
                (DT_SECONDS/1e6) * sum_t x_t >= required_led_mol
                x_t <= p, p >= 0

    where u_max_t = min(led_ppfd_max, ppfd_max_absorb - min(sun_pred_t, ppfd_max_absorb)).
    """
    H = len(ts_list)
    sun_clip = np.minimum(np.asarray(sun_ppfd_pred, dtype=float), float(ppfd_max_absorb))
    u_max = np.minimum(float(led_ppfd_max), np.maximum(0.0, float(ppfd_max_absorb) - sun_clip))

    dli_sun_remaining = float(np.sum(sun_clip) * DT_SECONDS / 1e6)
    required_led_mol = max(0.0, float(dli_target_mol) - (float(dli_so_far_mol) + dli_sun_remaining))
    achievable_led_mol = float(np.sum(u_max) * DT_SECONDS / 1e6)

    # cost coefficient: $ for 1 PPFD applied for ONE control step
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
    c = np.array([price_per_kwh(ts, float(flat_price_per_kwh)) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)

    led_plan = np.zeros(H, dtype=float)

    if required_led_mol <= 0.0:
        slack = float((float(dli_so_far_mol) + dli_sun_remaining) - float(dli_target_mol))
        return OptResult("optimal", 0.0, led_plan, required_led_mol, achievable_led_mol, slack, "Sun alone meets target (expected).")

    if achievable_led_mol <= 0.0:
        slack = float((float(dli_so_far_mol) + dli_sun_remaining) - float(dli_target_mol))
        return OptResult("infeasible", 0.0, led_plan, required_led_mol, achievable_led_mol, slack, "No LED headroom (all steps capped).")

    # If even max LED cannot meet target, saturate.
    required_sum_ppfd = float(required_led_mol) * 1e6 / float(DT_SECONDS)
    max_sum_ppfd = float(np.sum(u_max))
    if max_sum_ppfd + 1e-12 < required_sum_ppfd:
        led_plan = u_max.copy()
        delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
        expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
        slack = float(expected_end_dli - float(dli_target_mol))
        peak_val = float(np.max(led_plan)) if led_plan.size else 0.0
        peak_scale = float(np.mean(c)) * float(H) if np.isfinite(c).any() else 1.0
        obj_val = float(np.sum(c * led_plan)) + float(alpha_peak) * peak_scale * peak_val
        return OptResult("infeasible", obj_val, led_plan, required_led_mol, achievable_led_mol, slack, "LED saturated; expected shortfall remains.")

    alpha_peak = float(alpha_peak)
    peak_scale = float(np.mean(c)) * float(H) if np.isfinite(c).any() else 1.0

    x = cp.Variable(H)
    p = cp.Variable()

    constraints = [
        x >= 0,
        x <= u_max,
        (DT_SECONDS / 1e6) * cp.sum(x) >= required_led_mol,
        p >= 0,
        x <= p,
    ]

    objective = cp.Minimize(cp.sum(cp.multiply(c, x)) + alpha_peak * peak_scale * p)
    prob = cp.Problem(objective, constraints)

    solver_chain: List[str] = [solver] if solver else ["ECOS", "CLARABEL", "SCS", "OSQP"]
    last_err: Optional[Exception] = None
    for s in solver_chain:
        try:
            prob.solve(solver=s, warm_start=True, verbose=False)
            last_err = None
            break
        except Exception as e:
            last_err = e
            continue

    if prob.status not in ("optimal", "optimal_inaccurate") or x.value is None:
        notes = f"CVXPY failed (status={prob.status})."
        if last_err is not None:
            notes += f" Last error: {type(last_err).__name__}: {last_err}"
        raise RuntimeError(notes)

    led_plan = np.asarray(x.value, dtype=float).reshape(-1)
    led_plan = np.clip(led_plan, 0.0, u_max)

    delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
    expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
    slack = float(expected_end_dli - float(dli_target_mol))
    obj_val = float(prob.value) if prob.value is not None else float(np.sum(c * led_plan))

    return OptResult(str(prob.status), obj_val, led_plan, required_led_mol, achievable_led_mol, slack, "")


# ----------------------------
# Plotting
# ----------------------------
def save_daily_plots(
    log_df: pd.DataFrame,
    plots_dir: Path,
    base_stem: str,
    dli_target: float,
    alpha_other: float,
    ppfd_max_absorb: float,
) -> List[str]:
    """
    Two-subplot figure:
      (1) PPFD: measured sun, predicted sun, LED(alpha=0), LED(alpha=alpha_other), cap
      (2) DLI : cumulative DLI for both alpha tracks + target line
    """
    ensure_dir(plots_dir)
    out_files: List[str] = []

    ts = pd.to_datetime(log_df["timestamp"])
    cap = float(ppfd_max_absorb)

    sun_real = log_df["ppfd_sun_real"].to_numpy(dtype=float)
    sun_pred = log_df["ppfd_sun_predicted"].to_numpy(dtype=float)

    led_a0 = log_df["led_ppfd_alpha0"].to_numpy(dtype=float)
    dli_a0 = log_df["dli_cum_alpha0"].to_numpy(dtype=float)

    led_ax = log_df["led_ppfd_alpha_other"].to_numpy(dtype=float) if "led_ppfd_alpha_other" in log_df.columns else None
    dli_ax = log_df["dli_cum_alpha_other"].to_numpy(dtype=float) if "dli_cum_alpha_other" in log_df.columns else None

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(11, 7))

    # Subplot 1: PPFD signals
    ax1.plot(ts, sun_real, label="PPFD_measured")
    ax1.plot(ts, sun_pred, label="PPFD_predicted")

    # Force consistent method styling across subplots
    method_style: Dict[str, Dict[str, Any]] = {}

    def _step(ax, key: str, x, y, label: str, ls: str) -> None:
        lines_ = ax.step(x, y, where="post", linestyle=ls, label=label)
        ln = lines_[0]
        method_style[key] = {"color": ln.get_color(), "linestyle": ln.get_linestyle()}

    def _plot(ax, key: str, x, y, label: str, default_ls: str) -> None:
        st = method_style.get(key, {})
        ax.plot(x, y, label=label, color=st.get("color", None), linestyle=st.get("linestyle", default_ls))

    _step(ax1, "a0", ts, led_a0, "Prediction alpha=0.0", "-.")
    if led_ax is not None and np.isfinite(led_ax).any():
        _step(ax1, "ax", ts, led_ax, f"Prediction alpha={alpha_other:g}", "-")

    ax1.axhline(cap, linestyle="--", label="PPFD_MAX_ABSORB")
    ax1.set_title("Measured PPFD, predicted PPFD, and optimal LED commands")
    ax1.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    ax1.legend(loc="best")

    # Subplot 2: DLI
    _plot(ax2, "a0", ts, dli_a0, "DLI alpha=0.0", "-.")
    if dli_ax is not None and np.isfinite(dli_ax).any():
        _plot(ax2, "ax", ts, dli_ax, f"DLI alpha={alpha_other:g}", "-")

    ax2.axhline(float(dli_target), linestyle="--", label="DLI_target")
    ax2.set_title("Cumulative DLI during photoperiod")
    ax2.set_xlabel("time")
    ax2.set_ylabel("DLI (mol m⁻²)")
    ax2.legend(loc="best")

    fig.autofmt_xdate()
    fig.tight_layout()

    f = plots_dir / f"{base_stem}_ppfd_and_dli_two_subplots.png"
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)
    out_files.append(str(f))

    return out_files


# ----------------------------
# Main simulation
# ----------------------------
def main() -> None:
    model_path = resolve_input_path(MODEL_PATH)

    raw_obj, mk = load_markov_model(model_path)
    print_model_structure(raw_obj)

    # NOTE: This script now reads REAL PPFD via MQTT.
    # The NSRDB CSV is optional and is only loaded if you enable CSV-based sunrise-credit.
    df: Optional[pd.DataFrame] = None

    # Default simulation date is TODAY (local timezone)
    today = get_today_local_date()
    today_str = today.isoformat()
    # Sunrise/sunset table is optional in the pickle.
    # If missing, MarkovModel.zone_key_for_timestamp() already falls back to 06:00/18:00.
    if mk.sunrise_by_doy_min is None or mk.sunset_by_doy_min is None:
        print("[INFO] sun_table missing in pickle; using fallback sunrise=06:00, sunset=18:00 for zone selection.")

    # ----------------------------
    # Runtime inputs
    # ----------------------------
    global TOU_PRICE_PER_KWH, PPFD_MQTT_HOST, PPFD_MQTT_PORT, PPFD_MQTT_QOS, PPFD_SENSOR_MODULES, PPFD_MIN_VALID_SENSORS, PPFD_MULTI_QUIET_WINDOW_S, PPFD_REPLY_TIMEOUT_S, ENABLE_LED_COMMANDS, LED_MQTT_HOST, LED_MQTT_PORT, LED_MQTT_QOS, LED_MQTT_PREFIX, LED_MQTT_RETAIN, LED_PWM_A, LED_PWM_B, LED_MODULE_ALPHA0, LED_MODULE_ALPHA_OTHER, LED_FORCE_OFF_BEFORE_PHOTOPERIOD, LED_VERBOSE_PUBLISH

    if not AUTO_USE_DEFAULTS:
        print("=== Runtime inputs (press Enter for defaults) ===")
        run_start_hhmm = prompt_with_default(
            "Script start time (HH:MM) (begin reading PPFD; LED stays OFF until photoperiod start)",
            "06:00"
        )
        start_hhmm = prompt_with_default("Photoperiod start time (HH:MM, local time)", "11:00")
        credit_prestart = prompt_yes_no(
            "Count PPFD/DLI accumulated between script start and photoperiod start toward today's DLI target?",
            default_yes=True,
        )
        enable_realtime_sleep = prompt_yes_no(
            "Real-time mode: sleep 5 minutes between steps? (Disable for fast test runs)",
            default_yes=ENABLE_REALTIME_SLEEP_DEFAULT,
        )
        photoperiod_hours = safe_float(prompt_with_default("Photoperiod duration (hours)", "16"), 16.0)
        dli_target = safe_float(prompt_with_default("DLI target (mol m^-2 day^-1)", "12.0"), 12.0)
        led_ppfd_max = safe_float(prompt_with_default("LED_PPFD_MAX (µmol m^-2 s^-1)", "300"), 300.0)
        ppfd_max_absorb = safe_float(prompt_with_default("PPFD_MAX_ABSORB (µmol m^-2 s^-1)", "500"), 500.0)

        # --- PPFD sensor via MQTT ---
        PPFD_MQTT_HOST = prompt_with_default("MQTT broker host for PPFD sensors", PPFD_MQTT_HOST_DEFAULT)
        PPFD_MQTT_PORT = int(safe_float(prompt_with_default("MQTT broker port", str(PPFD_MQTT_PORT_DEFAULT)), float(PPFD_MQTT_PORT_DEFAULT)))
        PPFD_MQTT_QOS = int(safe_float(prompt_with_default("MQTT QoS (0/1/2)", str(PPFD_MQTT_QOS_DEFAULT)), float(PPFD_MQTT_QOS_DEFAULT)))

        default_mods = ",".join(str(x) for x in PPFD_SENSOR_MODULES_DEFAULT)
        PPFD_SENSOR_MODULES = parse_int_list(
            prompt_with_default("PPFD module numbers to average (1..6, comma/space separated)", default_mods),
            lo=1,
            hi=6,
        )
        PPFD_MIN_VALID_SENSORS = int(
            safe_float(
                prompt_with_default(
                    "Min number of PPFD replies required to compute an average",
                    str(PPFD_MIN_VALID_SENSORS_DEFAULT),
                ),
                float(PPFD_MIN_VALID_SENSORS_DEFAULT),
            )
        )
        PPFD_MULTI_QUIET_WINDOW_S = float(
            safe_float(
                prompt_with_default(
                    "PPFD multi-sensor quiet-window (seconds) (early-stop once replies stop arriving)",
                    str(PPFD_MULTI_QUIET_WINDOW_S_DEFAULT),
                ),
                PPFD_MULTI_QUIET_WINDOW_S_DEFAULT,
            )
        )
        PPFD_REPLY_TIMEOUT_S = float(safe_float(prompt_with_default("PPFD reply timeout (seconds)", str(PPFD_REPLY_TIMEOUT_S_DEFAULT)), PPFD_REPLY_TIMEOUT_S_DEFAULT))
        # --- LED modules via MQTT (publish PWM commands) ---
        ENABLE_LED_COMMANDS = prompt_yes_no("Enable MQTT LED PWM publishing?", default_yes=ENABLE_LED_COMMANDS_DEFAULT)
        if ENABLE_LED_COMMANDS:
            LED_MQTT_HOST = prompt_with_default("MQTT broker host for LED modules", LED_MQTT_HOST_DEFAULT)
            LED_MQTT_PORT = int(safe_float(prompt_with_default("MQTT broker port (LED)", str(LED_MQTT_PORT_DEFAULT)), float(LED_MQTT_PORT_DEFAULT)))
            LED_MQTT_QOS = int(safe_float(prompt_with_default("MQTT QoS (LED) (0/1/2)", str(LED_MQTT_QOS_DEFAULT)), float(LED_MQTT_QOS_DEFAULT)))
            LED_MQTT_PREFIX = prompt_with_default("LED topic prefix (empty for raw module topics like 1-2)", LED_MQTT_PREFIX_DEFAULT)
            LED_MQTT_RETAIN = prompt_yes_no("Retain last PWM command on broker?", default_yes=LED_MQTT_RETAIN_DEFAULT)

            LED_PWM_A = safe_float(prompt_with_default("LED PWM mapping a (pwm = a*led_ppfd + b)", str(LED_PWM_A_DEFAULT)), LED_PWM_A_DEFAULT)
            LED_PWM_B = safe_float(prompt_with_default("LED PWM mapping b (pwm = a*led_ppfd + b)", str(LED_PWM_B_DEFAULT)), LED_PWM_B_DEFAULT)

            LED_FORCE_OFF_BEFORE_PHOTOPERIOD = prompt_yes_no(
                "Force 0% PWM before photoperiod start?",
                default_yes=LED_FORCE_OFF_BEFORE_PHOTOPERIOD_DEFAULT,
            )
            LED_VERBOSE_PUBLISH = prompt_yes_no("Print each LED publish? (noisy)", default_yes=LED_VERBOSE_PUBLISH_DEFAULT)

            LED_MODULE_ALPHA0 = _sanitize_led_module(
                prompt_with_default("LED module topic for alpha=0.0", LED_MODULE_ALPHA0_DEFAULT),
                LED_MODULE_ALPHA0_DEFAULT,
            )
            LED_MODULE_ALPHA_OTHER = _sanitize_led_module(
                prompt_with_default("LED module topic for alpha=alpha_other", LED_MODULE_ALPHA_OTHER_DEFAULT),
                LED_MODULE_ALPHA_OTHER_DEFAULT,
            )

        alpha_other = safe_float(prompt_with_default("Peak penalty alpha_other (>=0; compare vs 0.0)", "0.2"), 0.2)
        sunrise_credit = prompt_yes_no("Credit sunlight DLI from sunrise -> photoperiod start?", default_yes=False)

        save_plots = prompt_yes_no("Save daily plots (PNG) to output folder?", default_yes=SAVE_PLOTS_DEFAULT)
        flat_price = safe_float(prompt_with_default("Electricity price ($/kWh)", str(ELECTRICITY_PRICE_PER_KWH_DEFAULT)),
                                ELECTRICITY_PRICE_PER_KWH_DEFAULT)

        use_tou = prompt_yes_no("Use hourly time-of-use pricing list (24 values for hour 0..23)?", default_yes=False)
        TOU_PRICE_PER_KWH = None
        if use_tou:
            default_list = ",".join([f"{flat_price:.6g}"] * 24)
            s_list = prompt_with_default("Enter 24 hourly prices ($/kWh) for hours 0..23 (comma/space separated)", default_list)
            try:
                TOU_PRICE_PER_KWH = parse_24_hourly_prices(s_list)
            except Exception as e:
                print(f"[WARN] Invalid TOU list: {e}. Falling back to flat price.")
                TOU_PRICE_PER_KWH = None

        efficacy = safe_float(prompt_with_default("LED efficacy (µmol/J)", str(LED_EFFICACY_UMOL_PER_J_DEFAULT)),
                              LED_EFFICACY_UMOL_PER_J_DEFAULT)
        sim_start = prompt_with_default("Simulation start date (YYYY-MM-DD)", today_str)
        sim_end = prompt_with_default("Simulation end date (YYYY-MM-DD)", today_str)
    else:
        # ===== Runtime inputs (hard-coded defaults; no prompts) =====
        # Script can start earlier than photoperiod start to accumulate "sunlight credit"
        run_start_hhmm = "04:30"
        start_hhmm = "04:30"  # photoperiod start
        credit_prestart = True
        enable_realtime_sleep = ENABLE_REALTIME_SLEEP_DEFAULT
        photoperiod_hours = 16.0
        dli_target = 17.0
        led_ppfd_max = 261.29 ##291.29
        ppfd_max_absorb = 500.0

        # Compare alpha=0.0 vs alpha_other
        alpha_other = 0.2
        sunrise_credit = False

        save_plots = SAVE_PLOTS_DEFAULT

        flat_price = ELECTRICITY_PRICE_PER_KWH_DEFAULT
        use_tou = True
        s_list = (
            "0.10,0.10,0.10,0.10,0.10,0.10,0.10,"          # Off-peak (00–06)
            "0.14,0.14,0.14,0.14,0.14,0.14,0.14,0.14,0.14,"  # Shoulder (07–15)
            "0.20,0.20,0.20,0.20,0.20,"                    # Peak (16–20)
            "0.14,0.14,0.14"                               # Shoulder (21–23)
        )
        TOU_PRICE_PER_KWH = None
        try:
            TOU_PRICE_PER_KWH = parse_24_hourly_prices(s_list) if use_tou else None
        except Exception as e:
            print(f"[WARN] Invalid TOU list: {e}. Falling back to flat price.")
            TOU_PRICE_PER_KWH = None
            
        efficacy = LED_EFFICACY_UMOL_PER_J_DEFAULT
        # --- LED publish defaults ---
        # Set ENABLE_LED_COMMANDS = True if you want this script to actually publish PWM commands.
        ENABLE_LED_COMMANDS = ENABLE_LED_COMMANDS_DEFAULT
        LED_MQTT_HOST = LED_MQTT_HOST_DEFAULT
        LED_MQTT_PORT = LED_MQTT_PORT_DEFAULT
        LED_MQTT_QOS = LED_MQTT_QOS_DEFAULT
        LED_MQTT_PREFIX = LED_MQTT_PREFIX_DEFAULT
        LED_MQTT_RETAIN = LED_MQTT_RETAIN_DEFAULT

        LED_PWM_A = LED_PWM_A_DEFAULT
        LED_PWM_B = LED_PWM_B_DEFAULT
        LED_MODULE_ALPHA0 = LED_MODULE_ALPHA0_DEFAULT
        LED_MODULE_ALPHA_OTHER = LED_MODULE_ALPHA_OTHER_DEFAULT
        LED_FORCE_OFF_BEFORE_PHOTOPERIOD = LED_FORCE_OFF_BEFORE_PHOTOPERIOD_DEFAULT
        LED_VERBOSE_PUBLISH = LED_VERBOSE_PUBLISH_DEFAULT

        sim_start = today_str
        sim_end = today_str    # ----------------------------
    # Optional CSV load for sunrise-credit (v2-like behavior)
    # ----------------------------
    # v2 behavior: sunrise_credit can remain enabled even if no CSV is provided.
    # - In live mode (no historical df), sunrise-credit will be treated as 0 with a warning inside simulate_one_day().
    # - If you provide a historical df with 'ppfd_sun_real', sunrise-credit will be computed from that.
    # - If you only have NSRDB GHI, you may optionally set NSRDB_CSV_PATH to load it and use the GHI fallback.
    if sunrise_credit and (NSRDB_CSV_PATH is not None):
        csv_path = resolve_input_path(NSRDB_CSV_PATH)
        try:
            df = load_nsrdb_5min(csv_path)
        except Exception as e:
            print(f"[WARN] Failed to load NSRDB CSV ({csv_path}): {e}. Continuing with df=None (sunrise-credit may be 0).")
            df = None

    sh, sm = parse_hhmm(start_hhmm)
    rsh, rsm = parse_hhmm(run_start_hhmm)
    sim_start_dt = pd.to_datetime(sim_start).date()
    sim_end_dt = pd.to_datetime(sim_end).date()
    # Per-day output directories are created inside the day loop (date_peak / date_peak_v2 / ...)
    # Determine simulation days (based on photoperiod start date)
    all_days = pd.date_range(sim_start_dt, sim_end_dt, freq="D")
    print(f"\nSimulating {len(all_days)} day(s): {all_days[0].date()} -> {all_days[-1].date()}")
    print(f"[INFO] Comparing alpha=0.0 vs alpha_other={alpha_other:g}")
    if TOU_PRICE_PER_KWH is not None:
        print("[INFO] TOU pricing ACTIVE.")
    else:
        print(f"[INFO] Flat electricity price ACTIVE: {flat_price:.4g} $/kWh")

    daily_rows: List[Dict[str, Any]] = []

    run_id = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    run_log_state: Optional[Dict[str, Any]] = None

    run_alpha_other = bool(abs(float(alpha_other)) > 1e-12)
    # ----------------------------
    # LED publish setup
    # ----------------------------
    if ENABLE_LED_COMMANDS:
        if mqtt is None:
            print("[WARN] ENABLE_LED_COMMANDS=True but paho-mqtt is not installed. Disabling LED publishing.")
            ENABLE_LED_COMMANDS = False
        else:
            LED_MODULE_ALPHA0 = _sanitize_led_module(LED_MODULE_ALPHA0, LED_MODULE_ALPHA0_DEFAULT)
            LED_MODULE_ALPHA_OTHER = _sanitize_led_module(LED_MODULE_ALPHA_OTHER, LED_MODULE_ALPHA_OTHER_DEFAULT)
            try:
                ok_led = _get_led_publisher().connect(timeout_s=5.0)
                if ok_led:
                    print(
                        f"[LED] Publishing ENABLED. alpha=0.0 -> module {LED_MODULE_ALPHA0}, "
                        f"alpha={alpha_other:g} -> module {LED_MODULE_ALPHA_OTHER}. "
                        f"prefix='{LED_MQTT_PREFIX}', qos={LED_MQTT_QOS}, retain={LED_MQTT_RETAIN}"
                    )
                else:
                    print("[WARN] Could not connect to LED MQTT broker. LED publishing will be best-effort.")
            except Exception as e:
                print(f"[WARN] LED MQTT setup failed: {e}. LED publishing will be disabled.")
                ENABLE_LED_COMMANDS = False

    for day_idx, day in enumerate(all_days):
        # ----------------------------
        # Per-day output folder (date_peak, date_peak_v2, ...)
        # ----------------------------
        day_str = pd.Timestamp(day).date().isoformat()
        base_folder = f"{day_str}_peak"
        day_out_dir = make_versioned_day_dir(Path.cwd(), base_folder)

        # Write all artifacts directly inside the day folder (no extra subfolders)
        logs_dir = day_out_dir
        plots_dir = day_out_dir

        # Start capturing console output into the same folder as other logs
        if day_idx == 0 and run_log_state is None:
            run_log_path = logs_dir / f"run_output_{run_id}.log"
            run_log_state = start_run_output_logging(run_log_path)
            print(f"[INFO] Console output is being logged to: {run_log_path}")

        # Photoperiod starts at start_hhmm, but we can start the script earlier (run_start_hhmm)
        start_dt = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=sh, minute=sm)  # photoperiod start
        run_start_dt = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=rsh, minute=rsm)
        # Photoperiod duration is defined FROM SUNRISE.
        # If photoperiod starts after sunrise (e.g., start_hhmm="11:30"), we shorten the remaining window so that:
        #   sunrise -> end_dt  == photoperiod_hours
        # This makes the remaining photoperiod: photoperiod_hours - (start_dt - sunrise_dt).
        sunrise_dt = sunrise_timestamp_for_day(pd.Timestamp(day), mk)
        remaining_hours = float(photoperiod_hours)
        if pd.notna(sunrise_dt) and sunrise_dt < start_dt:
            elapsed_h = (start_dt - sunrise_dt).total_seconds() / 3600.0
            remaining_hours = max(0.0, float(photoperiod_hours) - float(elapsed_h))
        end_dt = start_dt + pd.Timedelta(hours=float(remaining_hours))

        # If user configured a script start AFTER photoperiod start, clamp to photoperiod start
        if run_start_dt > start_dt:
            run_start_dt = start_dt

        # Simulate/read from run_start_dt through the end of photoperiod
        idx = pd.date_range(run_start_dt, end_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN), freq=f"{CONTROL_STEP_MIN}min")
        if len(idx) == 0:
            continue

        ts_full = list(idx)
        H = len(ts_full)

        dli_initial_from_sunrise = 0.0
        sunrise_ts = pd.NaT
        if sunrise_credit:
            if df is None:
                print("[WARN] sunrise_credit enabled but CSV data is not loaded; skipping sunrise-credit for this day.")
                dli_initial_from_sunrise = 0.0
                sunrise_ts = pd.NaT
            else:
                try:
                    dli_initial_from_sunrise, sunrise_ts = compute_dli_from_sunrise_to_start(
                        df_ppfd=df,
                        mk=mk,
                        day=pd.Timestamp(day),
                        start_dt=run_start_dt,
                        ppfd_max_absorb=float(ppfd_max_absorb),
                    )
                except Exception as e:
                    print(f"[WARN] Failed to compute sunrise-credit DLI for {day.date()}: {e}")
                    dli_initial_from_sunrise = 0.0
                    sunrise_ts = pd.NaT

        # ----------------------------
        # Save per-day run config (constants live here, not repeated in step_log.csv)
        # ----------------------------
        try:
            run_cfg = {
                "date": day_str,
                "run_id": run_id,
                "run_start_hhmm": run_start_hhmm,
                "photoperiod_start_hhmm": start_hhmm,
                "photoperiod_hours_from_sunrise": float(photoperiod_hours),
                "remaining_hours_after_start": float(remaining_hours),

                "run_start_dt": str(run_start_dt),
                "photoperiod_start_dt": str(start_dt),
                "photoperiod_end_dt": str(end_dt),
                "sunrise_dt": str(sunrise_dt) if pd.notna(sunrise_dt) else "",

                "credit_prestart": bool(credit_prestart),
                "sunrise_credit": bool(sunrise_credit),
                "dli_initial_from_sunrise": float(dli_initial_from_sunrise),
                "sunrise_timestamp": str(sunrise_ts) if pd.notna(sunrise_ts) else "",

                "dli_target_mol_m2": float(dli_target),
                "ppfd_max_absorb": float(ppfd_max_absorb),
                "led_ppfd_max": float(led_ppfd_max),
                "efficacy_umol_per_j": float(efficacy),

                "alpha_other": float(alpha_other),
                "tou_price_per_kwh": TOU_PRICE_PER_KWH,
                "flat_price_per_kwh": float(flat_price),

                "dt_seconds": float(DT_SECONDS),
                "control_step_min": float(CONTROL_STEP_MIN),
                "enable_realtime_sleep": bool(enable_realtime_sleep),

                "ppfd_sensor": {
                    "mqtt_host": str(PPFD_MQTT_HOST),
                    "mqtt_port": int(PPFD_MQTT_PORT),
                    "qos": int(PPFD_MQTT_QOS),
                    "modules": list(PPFD_SENSOR_MODULES),
                    "reply_timeout_s": float(PPFD_REPLY_TIMEOUT_S),
                    "retry_wait_s": float(PPFD_RETRY_WAIT_S),
                    "min_valid_sensors": int(PPFD_MIN_VALID_SENSORS),
                    "quiet_window_s": float(PPFD_MULTI_QUIET_WINDOW_S),
                },
                "led_publish": {
                    "enable": bool(ENABLE_LED_COMMANDS),
                    "mqtt_host": str(LED_MQTT_HOST),
                    "mqtt_port": int(LED_MQTT_PORT),
                    "qos": int(LED_MQTT_QOS),
                    "prefix": str(LED_MQTT_PREFIX),
                    "retain": bool(LED_MQTT_RETAIN),
                    "module_alpha0": str(LED_MODULE_ALPHA0),
                    "module_alpha_other": str(LED_MODULE_ALPHA_OTHER),
                    "force_off_before_photoperiod": bool(LED_FORCE_OFF_BEFORE_PHOTOPERIOD),
                },
                "led_pwm_map": {"a": float(LED_PWM_A), "b": float(LED_PWM_B)},
                "paths": {
                    "markov_model": str(MARKOV_MODEL_PATH),
                    "nsrdb_csv": str(NSRDB_CSV_PATH) if NSRDB_CSV_PATH else "",
                },
            }
            (day_out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"[WARN] Failed to write run_config.json for {day_str}: {e}")

        # Precompute Markov zone keys and transition matrices for this window
        zone_keys = [mk.zone_key_for_timestamp(t) for t in ts_full]
        zone_codes = [zk[2] if zk[1] == 1 else -1 for zk in zone_keys]

        P_seq_full: List[np.ndarray] = []
        for k in range(H - 1):
            P = mk.probs.get(zone_keys[k])
            if P is None:
                fallback_key = (int(ts_full[k].month), 0, -1)
                P = mk.probs.get(fallback_key, next(iter(mk.probs.values())))
            P_seq_full.append(P)

        # Store "most recent forecast made before each timestamp" (one-step-ahead style)
        forecast_store: Dict[pd.Timestamp, float] = {}
        # Track alpha=0.0 and alpha_other states separately
        dli_cum_a0 = float(dli_initial_from_sunrise)
        dli_cum_ax = float(dli_initial_from_sunrise)

        led_energy_kwh_a0 = 0.0
        led_cost_a0 = 0.0
        sum_led_ppfd_dt_a0 = 0.0
        infeasible_any_a0 = False
        clipped_any_a0 = False

        led_energy_kwh_ax = 0.0
        led_cost_ax = 0.0
        sum_led_ppfd_dt_ax = 0.0
        infeasible_any_ax = False
        clipped_any_ax = False

        rows: List[Dict[str, Any]] = []
        dli_at_photoperiod_start_a0: float = float("nan")
        dli_at_photoperiod_start_ax: float = float("nan")

        for i, t in enumerate(ts_full):
            # ---- Read sun PPFD (robust) ----
            # If PPFD read fails at the start of the run, NaN can push Markov binning to the LAST bin
            # (np.searchsorted(NaN) -> len(edges)), producing a huge "jump" in the forecast. We guard that here.
            ppfd_sun_raw = float(read_ppfd_value(t))
            if not np.isfinite(ppfd_sun_raw):
                ppfd_sun_raw = float(_LAST_GOOD_PPFD) if (_LAST_GOOD_PPFD is not None and np.isfinite(_LAST_GOOD_PPFD)) else 0.0
            ppfd_sun_real = max(0.0, float(ppfd_sun_raw))

            # v2-like Markov state: bin directly from the current realized sun PPFD
            sun_for_markov = float(ppfd_sun_real)

            zone_code = int(zone_codes[i])

            photoperiod_active = (t >= start_dt)
            prestart_phase = not photoperiod_active
            if photoperiod_active and (not np.isfinite(dli_at_photoperiod_start_a0)):
                # DLI credited up to (but not including) the current step's interval
                dli_at_photoperiod_start_a0 = float(dli_cum_a0)
                dli_at_photoperiod_start_ax = float(dli_cum_ax)

            # Remaining horizon
            ts_rem = ts_full[i:]
            P_seq_rem = P_seq_full[i:]  # length = len(ts_rem)-1

            # one-step-ahead predicted sun for THIS step (from the most recent prior forecast, if available)
            # If missing (e.g., very first step), use the model-consistent representative of the current bin
            start_bin = mk.ppfd_to_bin(sun_for_markov)
            ppfd_sun_pred_for_step = float(forecast_store.get(t, np.nan))
            if not np.isfinite(ppfd_sun_pred_for_step):
                ppfd_sun_pred_for_step = float(ppfd_sun_real)

            # Markov expected forecast; out[0] is NaN; use current (smoothed) sun state now
            forecast = mk.forecast_expected_ppfd_with_Pseq(P_seq=P_seq_rem, start_bin=start_bin)
            sun_pred_horizon = np.array([ppfd_sun_real] + [float(x) for x in forecast[1:]], dtype=float)

# Update store with the latest forecast for future steps
            for j in range(1, len(ts_rem)):
                forecast_store[ts_rem[j]] = float(sun_pred_horizon[j])

            # Absorbable headroom with REAL sun
            cap_remaining = max(0.0, float(ppfd_max_absorb) - min(ppfd_sun_real, float(ppfd_max_absorb)))

            # Per-step electricity price
            p_kwh = price_per_kwh(t, float(flat_price))

            # ----------------------------
            # LED control (disabled before photoperiod start)
            # ----------------------------
            if prestart_phase:
                # LED stays OFF until photoperiod start (still read PPFD and optionally credit sunlight toward DLI)
                opt0 = OptResult(
                    status="prestart",
                    objective=0.0,
                    led_plan=np.zeros(len(ts_rem), dtype=float),
                    required_led_mol=float("nan"),
                    achievable_led_mol=float("nan"),
                    dli_slack_mol=float("nan"),
                    notes="LED disabled until photoperiod start",
                )
                led_req_uncapped0 = 0.0

                led_cmd_a0 = 0.0
                ppfd_total_a0 = min(ppfd_sun_real, float(ppfd_max_absorb))
                dli_inc_a0 = ppfd_total_a0 * DT_SECONDS / 1e6
                if credit_prestart:
                    dli_cum_a0 += dli_inc_a0
                else:
                    # do not count prestart sunlight toward today's target
                    dli_inc_a0 = 0.0

                e_kwh_a0 = 0.0
                c_cost_a0 = 0.0

                # Alpha=alpha_other track
                led_cmd_ax = float("nan")
                ppfd_total_ax = float("nan")
                dli_inc_ax = float("nan")
                e_kwh_ax = float("nan")
                c_cost_ax = float("nan")
                opt_status_ax = ""
                opt_obj_ax = float("nan")
                opt_notes_ax = ""
                opt_req_ax = float("nan")
                opt_ach_ax = float("nan")
                opt_slack_ax = float("nan")

                if run_alpha_other:
                    opt_status_ax = "prestart"
                    opt_obj_ax = 0.0
                    opt_notes_ax = "LED disabled until photoperiod start"
                    opt_req_ax = float("nan")
                    opt_ach_ax = float("nan")
                    opt_slack_ax = float("nan")

                    led_cmd_ax = 0.0
                    ppfd_total_ax = min(ppfd_sun_real, float(ppfd_max_absorb))
                    dli_inc_ax = ppfd_total_ax * DT_SECONDS / 1e6
                    if credit_prestart:
                        dli_cum_ax += dli_inc_ax
                    else:
                        dli_inc_ax = 0.0

                    e_kwh_ax = 0.0
                    c_cost_ax = 0.0
            else:
    # ----------------------------
                # Alpha = 0.0 track
                # ----------------------------
                opt0 = solve_min_cost_led_plan_cvxpy(
                    ts_list=ts_rem,
                    sun_ppfd_pred=sun_pred_horizon,
                    dli_so_far_mol=dli_cum_a0,
                    dli_target_mol=float(dli_target),
                    led_ppfd_max=float(led_ppfd_max),
                    ppfd_max_absorb=float(ppfd_max_absorb),
                    flat_price_per_kwh=float(flat_price),
                    efficacy_umol_per_j=float(efficacy),
                    alpha_peak=0.0,
                )

                led_req_uncapped0 = float(opt0.led_plan[0]) if len(opt0.led_plan) else 0.0
                if opt0.status not in ("optimal", "optimal_inaccurate"):
                    infeasible_any_a0 = True

                led_cmd_a0 = max(0.0, min(led_req_uncapped0, float(led_ppfd_max), cap_remaining))
                if led_cmd_a0 + 1e-9 < led_req_uncapped0:
                    clipped_any_a0 = True

                ppfd_total_a0 = min(ppfd_sun_real + led_cmd_a0, float(ppfd_max_absorb))
                dli_inc_a0 = ppfd_total_a0 * DT_SECONDS / 1e6
                dli_cum_a0 += dli_inc_a0

                e_kwh_a0 = led_energy_kwh_from_ppfd(led_cmd_a0, DT_SECONDS, float(efficacy))
                c_cost_a0 = e_kwh_a0 * p_kwh
                led_energy_kwh_a0 += e_kwh_a0
                led_cost_a0 += c_cost_a0
                sum_led_ppfd_dt_a0 += led_cmd_a0 * DT_SECONDS

                # ----------------------------
                # Alpha = alpha_other track (optional if alpha_other == 0)
                # ----------------------------
                led_cmd_ax = float("nan")
                ppfd_total_ax = float("nan")
                dli_inc_ax = float("nan")
                e_kwh_ax = float("nan")
                c_cost_ax = float("nan")
                opt_status_ax = ""
                opt_obj_ax = float("nan")
                opt_notes_ax = ""
                opt_req_ax = float("nan")
                opt_ach_ax = float("nan")
                opt_slack_ax = float("nan")

                if run_alpha_other:
                    optx = solve_min_cost_led_plan_cvxpy(
                        ts_list=ts_rem,
                        sun_ppfd_pred=sun_pred_horizon,
                        dli_so_far_mol=dli_cum_ax,
                        dli_target_mol=float(dli_target),
                        led_ppfd_max=float(led_ppfd_max),
                        ppfd_max_absorb=float(ppfd_max_absorb),
                        flat_price_per_kwh=float(flat_price),
                        efficacy_umol_per_j=float(efficacy),
                        alpha_peak=float(alpha_other),
                    )
                    led_req_uncappedx = float(optx.led_plan[0]) if len(optx.led_plan) else 0.0

                    opt_status_ax = optx.status
                    opt_obj_ax = float(optx.objective)
                    opt_notes_ax = str(optx.notes)
                    opt_req_ax = float(optx.required_led_mol)
                    opt_ach_ax = float(optx.achievable_led_mol)
                    opt_slack_ax = float(optx.dli_slack_mol)

                    if optx.status not in ("optimal", "optimal_inaccurate"):
                        infeasible_any_ax = True

                    led_cmd_ax = max(0.0, min(led_req_uncappedx, float(led_ppfd_max), cap_remaining))
                    if led_cmd_ax + 1e-9 < led_req_uncappedx:
                        clipped_any_ax = True

                    ppfd_total_ax = min(ppfd_sun_real + led_cmd_ax, float(ppfd_max_absorb))
                    dli_inc_ax = ppfd_total_ax * DT_SECONDS / 1e6
                    dli_cum_ax += dli_inc_ax

                    e_kwh_ax = led_energy_kwh_from_ppfd(led_cmd_ax, DT_SECONDS, float(efficacy))
                    c_cost_ax = e_kwh_ax * p_kwh
                    led_energy_kwh_ax += e_kwh_ax
                    led_cost_ax += c_cost_ax
                    sum_led_ppfd_dt_ax += led_cmd_ax * DT_SECONDS

            # ----------------------------
            # Send LED PWM commands (optional)
            # ----------------------------
            led_pwm_a0 = 0.0
            led_pwm_ax = float("nan")

            if (not photoperiod_active) and LED_FORCE_OFF_BEFORE_PHOTOPERIOD:
                # Hard safety-off before photoperiod
                led_pwm_a0 = 0.0
                led_pwm_ax = 0.0 if run_alpha_other else float("nan")
            else:
                led_pwm_a0 = ppfd_to_pwm_percent(float(led_cmd_a0), float(LED_PWM_A), float(LED_PWM_B))
                if run_alpha_other and np.isfinite(led_cmd_ax):
                    led_pwm_ax = ppfd_to_pwm_percent(float(led_cmd_ax), float(LED_PWM_A), float(LED_PWM_B))

            if ENABLE_LED_COMMANDS:
                _ = try_publish_led_step(LED_MODULE_ALPHA0, float(led_pwm_a0))
                if run_alpha_other and np.isfinite(led_pwm_ax):
                    _ = try_publish_led_step(LED_MODULE_ALPHA_OTHER, float(led_pwm_ax))
            row = {
                "timestamp": t,
                "zone": int(zone_code),  # -1 night, 0..3 daylight segments
                "photoperiod_active": bool(photoperiod_active),

                "ppfd_sun_real": float(ppfd_sun_real),
                "ppfd_sun_predicted": float(ppfd_sun_pred_for_step),

                "cap_remaining": float(cap_remaining),
                "electricity_price_per_kwh": float(p_kwh),

                # Alpha = 0.0 track
                "led_ppfd_alpha0": float(led_cmd_a0),
                "led_pwm_percent_alpha0": float(led_pwm_a0),
                "ppfd_total_alpha0": float(ppfd_total_a0),
                "dli_inc_alpha0": float(dli_inc_a0),
                "dli_cum_alpha0": float(dli_cum_a0),
                "led_energy_kwh_step_alpha0": float(e_kwh_a0),
                "led_cost_step_alpha0": float(c_cost_a0),
                "opt_status_alpha0": str(opt0.status),
                "opt_objective_alpha0": float(opt0.objective),
            }

            # Alpha = alpha_other track (only if enabled)
            if run_alpha_other:
                row.update({
                    "led_ppfd_alpha_other": float(led_cmd_ax) if np.isfinite(led_cmd_ax) else np.nan,
                    "led_pwm_percent_alpha_other": float(led_pwm_ax) if np.isfinite(led_pwm_ax) else np.nan,
                    "ppfd_total_alpha_other": float(ppfd_total_ax) if np.isfinite(ppfd_total_ax) else np.nan,
                    "dli_inc_alpha_other": float(dli_inc_ax) if np.isfinite(dli_inc_ax) else np.nan,
                    "dli_cum_alpha_other": float(dli_cum_ax) if np.isfinite(dli_cum_ax) else np.nan,
                    "led_energy_kwh_step_alpha_other": float(e_kwh_ax) if np.isfinite(e_kwh_ax) else np.nan,
                    "led_cost_step_alpha_other": float(c_cost_ax) if np.isfinite(c_cost_ax) else np.nan,
                    "opt_status_alpha_other": str(opt_status_ax),
                    "opt_objective_alpha_other": float(opt_obj_ax) if np.isfinite(opt_obj_ax) else np.nan,
                })

            rows.append(row)

            # In real deployments you can enable a true 5-minute step by sleeping here.
            if enable_realtime_sleep:
                time.sleep(DT_SECONDS)
        # --- NEW: force LEDs OFF once photoperiod is finished (publish 0% once) ---
        if ENABLE_LED_COMMANDS:
            if LED_MODULE_ALPHA0 in ALLOWED_LED_MODULES:
                _ = try_publish_led_step(LED_MODULE_ALPHA0, 0.0)
            if run_alpha_other and (LED_MODULE_ALPHA_OTHER in ALLOWED_LED_MODULES):
                _ = try_publish_led_step(LED_MODULE_ALPHA_OTHER, 0.0)

        log_df = pd.DataFrame(rows)
        # Keep the step log compact: time series only (constants are in run_config.json)
        base_cols = [
            "timestamp", "zone", "photoperiod_active",
            "ppfd_sun_real", "ppfd_sun_predicted",
            "cap_remaining", "electricity_price_per_kwh",
            "led_ppfd_alpha0", "led_pwm_percent_alpha0", "ppfd_total_alpha0",
            "dli_inc_alpha0", "dli_cum_alpha0",
            "led_energy_kwh_step_alpha0", "led_cost_step_alpha0",
            "opt_status_alpha0", "opt_objective_alpha0",
        ]
        other_cols = [
            "led_ppfd_alpha_other", "led_pwm_percent_alpha_other", "ppfd_total_alpha_other",
            "dli_inc_alpha_other", "dli_cum_alpha_other",
            "led_energy_kwh_step_alpha_other", "led_cost_step_alpha_other",
            "opt_status_alpha_other", "opt_objective_alpha_other",
        ]
        cols = base_cols + (other_cols if run_alpha_other else [])
        log_df = log_df.reindex(columns=cols)

        # Forecast accuracy (one-step-ahead predicted vs measured)
        pred = log_df["ppfd_sun_predicted"].to_numpy(dtype=float)
        real = log_df["ppfd_sun_real"].to_numpy(dtype=float)
        mask = np.isfinite(pred) & np.isfinite(real)
        mae_v = mae(pred[mask], real[mask]) if mask.any() else float("nan")
        rmse_v = rmse(pred[mask], real[mask]) if mask.any() else float("nan")

        dli_achieved_a0 = float(log_df["dli_cum_alpha0"].iloc[-1])
        dli_shortfall_a0 = max(0.0, float(dli_target) - dli_achieved_a0)

        if run_alpha_other:
            dli_achieved_ax = float(log_df["dli_cum_alpha_other"].iloc[-1])
            dli_shortfall_ax = max(0.0, float(dli_target) - dli_achieved_ax)
        else:
            dli_achieved_ax = float("nan")
            dli_shortfall_ax = float("nan")

        fname = (
            f"log_{start_dt.strftime('%Y%m%d')}"
            f"_run{run_start_dt.strftime('%H%M')}_photo{start_dt.strftime('%H%M')}"
            f"_dur{photoperiod_hours:g}h_pred_alpha0_vs_{alpha_other:g}.csv"
        )
        log_path = logs_dir / fname
        log_df.to_csv(log_path, index=False)

        plot_files: List[str] = []
        if save_plots:
            try:
                plot_stem = Path(fname).stem
                plot_files = save_daily_plots(log_df, plots_dir, plot_stem, float(dli_target), float(alpha_other), float(ppfd_max_absorb))
            except Exception as e:
                plot_files = []
                print(f"[WARN] Failed to save plots for {start_dt.date()}: {e}")

        daily_rows.append({
            "date": start_dt.date().isoformat(),
            "run_start": str(run_start_dt),
            "photoperiod_start": str(start_dt),
            "photoperiod_end": str(end_dt),
            "credit_prestart": bool(credit_prestart),
            "dli_at_photoperiod_start_alpha0": float(dli_at_photoperiod_start_a0) if np.isfinite(dli_at_photoperiod_start_a0) else float("nan"),
            "dli_at_photoperiod_start_alpha_other": float(dli_at_photoperiod_start_ax) if np.isfinite(dli_at_photoperiod_start_ax) else float("nan"),
            "sunrise_timestamp": str(sunrise_ts) if pd.notna(sunrise_ts) else "",
            "sunrise_credit": bool(sunrise_credit),
            "dli_initial_from_sunrise": float(dli_initial_from_sunrise),
            "photoperiod_duration_hours": float(photoperiod_hours),

            "dli_target": float(dli_target),
            "ppfd_max_absorb": float(ppfd_max_absorb),
            "led_ppfd_max": float(led_ppfd_max),
            "efficacy_umol_per_j": float(efficacy),

            "alpha_other": float(alpha_other),

            "mae_ppfd_pred": float(mae_v),
            "rmse_ppfd_pred": float(rmse_v),

            "dli_achieved_alpha0": float(dli_achieved_a0),
            "dli_shortfall_alpha0": float(dli_shortfall_a0),
            "led_energy_kwh_alpha0": float(led_energy_kwh_a0),
            "led_cost_alpha0": float(led_cost_a0),
            "sum_led_ppfd_dt_umol_m2_alpha0": float(sum_led_ppfd_dt_a0),
            "any_infeasible_steps_alpha0": bool(infeasible_any_a0),
            "any_absorb_cap_clipping_alpha0": bool(clipped_any_a0),

            "dli_achieved_alpha_other": float(dli_achieved_ax),
            "dli_shortfall_alpha_other": float(dli_shortfall_ax),
            "led_energy_kwh_alpha_other": float(led_energy_kwh_ax) if run_alpha_other else float("nan"),
            "led_cost_alpha_other": float(led_cost_ax) if run_alpha_other else float("nan"),
            "sum_led_ppfd_dt_umol_m2_alpha_other": float(sum_led_ppfd_dt_ax) if run_alpha_other else float("nan"),
            "any_infeasible_steps_alpha_other": bool(infeasible_any_ax) if run_alpha_other else False,
            "any_absorb_cap_clipping_alpha_other": bool(clipped_any_ax) if run_alpha_other else False,

            "run_config_json": str(day_out_dir / "run_config.json"),

            "log_csv": str(log_path),
            "plot_files": ";".join(plot_files),
        })

        # Write per-day daily summary (single-row CSV)
        try:
            pd.DataFrame([daily_rows[-1]]).to_csv(day_out_dir / "daily_summary.csv", index=False)
        except Exception as e:
            print(f"[WARN] Failed to write daily_summary.csv for {start_dt.date()}: {e}")

        print(f"[OK] {start_dt.date()} -> log saved: {log_path.name}")
    # Daily summaries are written into each day's output folder (daily_summary.csv).

    # ----------------------------
    # Cleanup
    # ----------------------------
    try:
        stop_run_output_logging(run_log_state)
    finally:
        shutdown_ppfd_client()
        shutdown_led_publisher()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")