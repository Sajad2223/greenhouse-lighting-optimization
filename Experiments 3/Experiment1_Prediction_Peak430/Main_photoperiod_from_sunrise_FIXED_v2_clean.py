#!/usr/bin/env python3
"""
Greenhouse supplemental LED control with Markov sunlight forecasting + CVXPY optimization.

What this script provides (as requested)
1) CVXPY optimizer only (no greedy solver, no alpha/peak-penalty mode).
2) Controller modes kept:
     - rhc_sunrise           (online receding-horizon, Markov expected sunlight)  [labeled "Prediction" in plots/CSVs]
     - heuristic_sunrise     (remaining-DLI uniform-average heuristic)
     - baseline_sunrise      (offline perfect-knowledge optimization using realized sunlight)
     - compare_sunrise       (runs Prediction + Heuristic in parallel; also logs Baseline)
   Each can also be used WITHOUT "_sunrise" suffix (no sunrise credit).
3) Matplotlib font-cache message reduced:
   - The previous file set MPLCONFIGDIR to a per-process temp folder, forcing a rebuild every run.
   - Here we set MPLCONFIGDIR to a stable cache directory (defaulting to ~/.cache/matplotlib),
     so the cache is built once and reused.
4) CSV logging cleaned:
   - Per-day log CSV focuses on time-series signals needed to recreate plots.
   - Daily summary CSV stores metadata and totals.
   - Uses "prediction" naming instead of "rhc" in outputs.
5) Code reorganized into clear sections and functions.
6) AUTO_USE_DEFAULTS is kept (toggle between interactive prompts and hard-coded defaults).

Expected input files:
  - ppfd_markov_model.pkl

PPFD input:
  - This version does NOT read PPFD from a CSV file.
  - It requests PPFD on-demand from an ESP32 PPFD module over MQTT (see ppfd_request.py).
  - If a PPFD request fails, it waits 7 seconds and retries once.
  - Every successful PPFD reading is printed (and can be captured to a run log file).
"""

from __future__ import annotations

import os
import sys
import pickle
import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import pandas as pd

# ----------------------------
# MQTT dependency (PPFD on-demand)
# ----------------------------
try:
    import paho.mqtt.client as mqtt  # type: ignore
    _MQTT_IMPORT_ERROR = None
except Exception as _e:
    mqtt = None  # type: ignore
    _MQTT_IMPORT_ERROR = _e  # type: ignore

import threading
import time
import atexit

# ----------------------------
# Matplotlib setup (stable cache)
# ----------------------------
# NOTE: Do this BEFORE importing matplotlib.pyplot.
# A stable MPLCONFIGDIR prevents rebuilding font cache on every run.
_mpl_cache_default = Path.home() / ".cache" / "matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_default))
try:
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
except Exception:
    # If HOME is unusual, fall back to a local folder next to the script.
    fallback = Path(__file__).resolve().parent / ".mplconfig"
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(fallback)

import matplotlib
matplotlib.use("Agg")  # plots saved to disk only
import matplotlib.pyplot as plt

# ----------------------------
# CVXPY (required)
# ----------------------------
try:
    import cvxpy as cp  # type: ignore
except Exception as e:
    raise ImportError(
        "cvxpy is required for this script (you asked for CVXPY optimizer only). "
        "Install with: pip install cvxpy"
    ) from e

# ----------------------------
# Tunable constants (edit here)
# ----------------------------
AUTO_USE_DEFAULTS = True

MODEL_PATH = "ppfd_markov_model.pkl"

# Outputs are written to a per-day folder: "<YYYY-MM-DD>[_vN]/"
# Set True if you want a verbose printout of ppfd_markov_model.pkl structure.
PRINT_MODEL_STRUCTURE = False
SAVE_PLOTS_DEFAULT = True

CONTROL_STEP_MIN = 5
DT_SECONDS = CONTROL_STEP_MIN * 60


# Electricity model defaults:
ELECTRICITY_PRICE_PER_KWH_DEFAULT = 0.12  # $/kWh (flat fallback)
LED_EFFICACY_UMOL_PER_J_DEFAULT = 2.7     # µmol/J (adjust to your fixtures)

# Optional: Time-of-use hourly pricing list (length 24). If set, used by price_per_kwh().
TOU_PRICE_PER_KWH: Optional[List[float]] = None

# ----------------------------
# PPFD over MQTT (edit here)
# ----------------------------
# PPFD modules available: 1..6
PPFD_SENSOR_NUM_DEFAULT = 2


# If you want to use MULTIPLE PPFD sensors, list them here (1..6) and the script will
# use their average as the measured PPFD.
# Example: PPFD_SENSOR_NUMS_DEFAULT = [1, 2, 3]
PPFD_SENSOR_NUMS_DEFAULT: List[int] = [1, 2, 3, 4]#[PPFD_SENSOR_NUM_DEFAULT]
# MQTT broker hosting your local Mosquitto (often the Raspberry Pi)
MQTT_BROKER_HOST = "127.0.0.1"
MQTT_BROKER_PORT = 1883
MQTT_QOS = 2
MQTT_PPFD_REPLY_TIMEOUT_SEC = 5.0

# If a PPFD request fails, wait this long and retry once.
PPFD_RETRY_WAIT_SEC = 7.0

# If True, PPFD is read live (one MQTT request per control step inside simulate_one_day).
# If False, the script uses whatever is already in the dataframe (offline/simulated mode).
USE_LIVE_PPFD_SENSOR = True

# Real-time stepping: if enabled, the script sleeps between control steps.
# Set TEST_MODE=True (or SKIP_SLEEP_FOR_TEST=True) to run fast while still exercising MQTT.
REALTIME_SLEEP_ENABLED = True
# Test mode: if True, the script runs WITHOUT any sleep() calls (fast bench testing).
TEST_MODE = False

# Legacy/compat alias: set True to skip sleeps. TEST_MODE also forces skipping sleeps.
SKIP_SLEEP_FOR_TEST = False

def is_test_mode() -> bool:
    """Return True if any test-mode flag is enabled."""
    return bool(TEST_MODE) or bool(SKIP_SLEEP_FOR_TEST)


# ----------------------------
# LED PWM over MQTT (edit here)
# ----------------------------
# LED modules (topics) available:
#   "1-2", "3-4", "5-6", "7-8", "9-10", "11-12"
# These must match the ESP32 LED subscribers and led_pwm_sender.py

LED_COMMANDS_ENABLED = True  # IMPORTANT: set True to actually publish PWM to LED modules
LED_ALLOWED_MODULES = ("1-2", "3-4", "5-6", "7-8", "9-10", "11-12")

# MQTT broker for LED commands (usually same as PPFD broker)
LED_MQTT_BROKER_HOST = MQTT_BROKER_HOST
LED_MQTT_BROKER_PORT = MQTT_BROKER_PORT
LED_MQTT_QOS = 2

# Optional topic prefix (must match ESP32 LED firmware). Examples:
#   ""                 -> topics "1-2", "3-4", ...
#   "greenhouse/led/"  -> topics "greenhouse/led/1-2", ...
LED_TOPIC_PREFIX = ""

# Choose which LED module topic each MODE writes to:
LED_MODULE_PREDICTION = "9-10"   # for rhc / prediction
LED_MODULE_HEURISTIC  = "5-6"   # for heuristic
LED_MODULE_BASELINE   = "0"   # for baseline (offline perfect knowledge)

# Mapping from LED-PPFD command -> PWM percent:
#   pwm_percent = a * led_ppfd + b
# Set a,b to match your hardware calibration.
# (For example, if led_ppfd is in µmol/m2/s and led_ppfd_max=300 corresponds to 100%,
#  you could set a=100/300 and b=0.)
LED_PWM_A = 100/261.29
LED_PWM_B = 0.0

# Publishing behavior
LED_PUBLISH_RETAIN = True
LED_PUBLISH_DEADBAND_PERCENT = 0.0   # re-publish only if PWM changes by >= this
LED_PUBLISH_VERBOSE = True


# ----------------------------
# Small utilities
# ----------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def force_all_leds_off(*, cfg: "RunConfig", now_ts: "pd.Timestamp") -> None:
    """Force PWM=0 to ALL LED modules (all topics in LED_ALLOWED_MODULES)."""
    try:
        if not bool(getattr(cfg, "led_commands_enabled", False)):
            return

        pub = _ensure_led_publisher(cfg)
        if pub is None:
            return

        prefix = str(getattr(cfg, "led_topic_prefix", LED_TOPIC_PREFIX))
        payload = _led_build_payload(0.0)

        for module in LED_ALLOWED_MODULES:
            topic = _led_build_topic(prefix, module)
            pub.publish(
                topic,
                payload,
                qos=int(getattr(cfg, "led_qos", LED_MQTT_QOS)),
                retain=bool(getattr(cfg, "led_publish_retain", LED_PUBLISH_RETAIN)),
                timeout_s=2.0,
            )
            _LED_LAST_PWM_BY_TOPIC[topic] = 0.0  # keep cache consistent

        print(f"[LED] {now_ts} FORCE-OFF all modules -> PWM=0", flush=True)

    except Exception as e:
        print(f"[LED][WARN] force_all_leds_off failed: {type(e).__name__}: {e}")

def local_today_date(tz_name: str = "America/New_York") -> datetime.date:
    """Return today's date in the requested timezone (fallback: system local date)."""
    try:
        from zoneinfo import ZoneInfo  # Python 3.9+
        return datetime.datetime.now(ZoneInfo(tz_name)).date()
    except Exception:
        return datetime.date.today()


def make_versioned_dir(base_dir: Path) -> Path:
    """
    Create base_dir if it doesn't exist; otherwise create base_dir_v2, _v3, ...
    Returns the created directory path.
    """
    if not base_dir.exists():
        base_dir.mkdir(parents=True, exist_ok=False)
        return base_dir
    v = 2
    while True:
        cand = Path(f"{base_dir}_v{v}")
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        v += 1

def resolve_input_path(p: str) -> str:
    """Resolve input file paths robustly.

    Priority:
      1) Next to this script (stable, avoids accidentally picking up an old model from CWD)
      2) Current working directory
      3) /mnt/data (notebook uploads)
    """
    cand = [Path(__file__).resolve().parent / p, Path(p), Path("/mnt/data") / p]
    for c in cand:
        if c.exists():
            return str(c)
    return p


class _TeeIO:
    """Write to both an original stream and a log file (line-buffered)."""

    def __init__(self, original, log_fh):
        self._original = original
        self._log_fh = log_fh

    def write(self, s: str) -> int:
        n1 = self._original.write(s)
        try:
            self._log_fh.write(s)
        except Exception:
            pass
        return n1

    def flush(self) -> None:
        try:
            self._original.flush()
        except Exception:
            pass
        try:
            self._log_fh.flush()
        except Exception:
            pass


def redirect_stdout_and_stderr_to_log(log_path: Path):
    """Context manager: tee stdout+stderr to a log file in addition to console."""
    import contextlib

    @contextlib.contextmanager
    def _cm():
        ensure_dir(log_path.parent)
        fh = open(log_path, "a", buffering=1, encoding="utf-8", errors="ignore")
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeIO(old_out, fh)  # type: ignore
        sys.stderr = _TeeIO(old_err, fh)  # type: ignore
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            try:
                fh.flush()
            except Exception:
                pass
            try:
                fh.close()
            except Exception:
                pass

    return _cm()


def _patch_numpy_private_modules_for_pickle() -> None:
    """
    Some pickles created under newer NumPy versions may reference 'numpy._core'.
    If you're running an older NumPy, unpickling may fail. This patch helps.
    """
    try:
        import numpy.core as _npcore
        sys.modules.setdefault("numpy._core", _npcore)
        try:
            import numpy.core._multiarray_umath as _mau
            sys.modules.setdefault("numpy._core._multiarray_umath", _mau)
        except Exception:
            pass
    except Exception:
        pass


def parse_hhmm(s: str) -> Tuple[int, int]:
    s = s.strip()
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError(f"Time must be HH:MM, got: {s}")
    hh = int(parts[0])
    mm = int(parts[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"Invalid time: {s}")
    return hh, mm


def prompt_with_default(prompt: str, default: str) -> str:
    s = input(f"{prompt} [{default}]: ").strip()
    return s if s else default


def safe_float(x: str, default: float) -> float:
    try:
        return float(x)
    except Exception:
        return default


def prompt_yes_no(prompt: str, default_yes: bool = True) -> bool:
    default_str = "Y" if default_yes else "N"
    s = input(f"{prompt} [{default_str}]: ").strip().lower()
    if not s:
        return default_yes
    if s in ("y", "yes", "1", "true", "t"):
        return True
    if s in ("n", "no", "0", "false", "f"):
        return False
    return default_yes


def parse_24_hourly_prices(s: str) -> List[float]:
    toks = [t for t in s.replace(",", " ").split() if t.strip()]
    vals = [float(t) for t in toks]
    if len(vals) != 24:
        raise ValueError(f"Expected 24 hourly prices (hours 0..23). Got {len(vals)} values.")
    return vals


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


# ----------------------------
# PPFD input (MQTT request/reply; no file I/O)
# ----------------------------
_LAST_VALID_PPFD_BY_SENSOR: Dict[int, float] = {}


def _try_parse_ppfd(payload: str) -> Optional[float]:
    """Parse PPFD payloads (plain float or JSON like {"ppfd": 123.4})."""
    import json

    payload = (payload or "").strip()
    if not payload:
        return None

    # Ignore request echoes like "get"
    if payload.lower().startswith("get"):
        return None

    try:
        return float(payload)
    except ValueError:
        pass

    if payload.startswith("{") and payload.endswith("}"):
        try:
            data = json.loads(payload)
            if "ppfd" in data:
                return float(data["ppfd"])
        except Exception:
            return None

    return None



# ----------------------------
# PPFD persistent MQTT client (fast)
# ----------------------------
class PPFDOnDemandMQTT:
    """Persistent MQTT client that requests PPFD from one module on demand.

    Key difference vs one-shot requests: we keep the TCP+MQTT connection open,
    so each PPFD read is just publish + wait-for-reply (much faster).
    """

    def __init__(self, host: str, port: int, module: int, qos: int = 0) -> None:
        if module < 1 or module > 6:
            raise ValueError("PPFD module must be in 1..6")
        self.host = str(host)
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
        if self._client is not None:
            return
        if mqtt is None:
            raise ImportError(
                "paho-mqtt is required for PPFD MQTT requests. Install with: pip install paho-mqtt"
            ) from _MQTT_IMPORT_ERROR

        # Unique client id (avoid collisions if you run multiple requesters)
        cid = f"ppfd_req_{self.module}_{os.getpid()}_{time.time_ns()}"
        c = mqtt.Client(client_id=cid, clean_session=True)
        self._client = c

        def on_connect(client, userdata, flags, rc):
            if rc != 0:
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
            self._connected_evt.clear()

        c.on_connect = on_connect
        c.on_message = on_message
        c.on_disconnect = on_disconnect

    def connect(self, timeout_s: float = 2.0) -> bool:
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

        return bool(self._connected_evt.wait(timeout=float(timeout_s)))

    def request_ppfd(self, timeout_s: float = 2.0) -> Optional[float]:
        if not self.connect():
            return None
        assert self._client is not None

        with self._lock:
            self._evt.clear()
            self._last_val = None

        try:
            self._client.publish(self.req_topic, payload="get", qos=self.qos, retain=False)
        except Exception:
            return None

        if not self._evt.wait(timeout=float(timeout_s)):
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


# One persistent client per sensor module (1..6)
_PPFD_CLIENTS: Dict[int, PPFDOnDemandMQTT] = {}


def _get_ppfd_client(sensor_num: int, *, host: str, port: int, qos: int) -> PPFDOnDemandMQTT:
    sn = int(sensor_num)
    if sn not in _PPFD_CLIENTS:
        _PPFD_CLIENTS[sn] = PPFDOnDemandMQTT(host=str(host), port=int(port), module=sn, qos=int(qos))
    return _PPFD_CLIENTS[sn]


def shutdown_ppfd_clients() -> None:
    for sn, c in list(_PPFD_CLIENTS.items()):
        try:
            c.close()
        except Exception:
            pass
    _PPFD_CLIENTS.clear()


atexit.register(shutdown_ppfd_clients)


# ----------------------------
# LED MQTT publisher (persistent)
# ----------------------------
import json as _json  # for LED payloads


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class LEDMqttPublisher:
    """Persistent MQTT publisher for LED PWM commands."""

    def __init__(self, host: str, port: int, client_id: str, keepalive: int = 30, verbose: bool = True) -> None:
        if mqtt is None:
            raise ImportError(
                "paho-mqtt is required for LED MQTT publishing. Install with: pip install paho-mqtt"
            ) from _MQTT_IMPORT_ERROR

        self.host = str(host)
        self.port = int(port)
        self.keepalive = int(keepalive)
        self.verbose = bool(verbose)
        self._connected = False

        # Support both old and new paho-mqtt callback API (avoid warnings when possible)
        try:
            self.client = mqtt.Client(
                client_id=str(client_id),
                clean_session=True,
                protocol=mqtt.MQTTv311,
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,  # type: ignore[attr-defined]
            )
        except Exception:
            self.client = mqtt.Client(client_id=str(client_id), clean_session=True, protocol=mqtt.MQTTv311)

        def on_connect(client, userdata, flags, reason_code, properties=None):
            self._connected = True
            if self.verbose:
                print(f"[LED][MQTT] Connected to {self.host}:{self.port} (reason_code={reason_code})")

        def on_disconnect(client, userdata, reason_code, properties=None):
            self._connected = False
            if self.verbose:
                print(f"[LED][MQTT] Disconnected (reason_code={reason_code}). Will auto-reconnect...")

        self.client.on_connect = on_connect
        self.client.on_disconnect = on_disconnect

        try:
            self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        except Exception:
            pass

    def connect(self, timeout_s: float = 5.0) -> bool:
        if self._connected:
            return True
        if self.verbose:
            print(f"[LED][MQTT] Connecting to {self.host}:{self.port} ...")
        try:
            self.client.connect(self.host, self.port, keepalive=self.keepalive)
            self.client.loop_start()
        except Exception as e:
            if self.verbose:
                print(f"[LED][MQTT] Connect failed: {e}")
            return False

        t0 = time.time()
        while (not self._connected) and (time.time() - t0) < float(timeout_s):
            time.sleep(0.05)
        return bool(self._connected)

    def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False, timeout_s: float = 2.0) -> bool:
        if not self._connected:
            if not self.connect(timeout_s=float(timeout_s)):
                return False
        try:
            info = self.client.publish(topic, payload, qos=int(qos), retain=bool(retain))
            try:
                info.wait_for_publish(timeout=float(timeout_s))
            except Exception:
                pass
            if self.verbose:
                r = "retain" if retain else "no-retain"
                print(f"[LED][PUB] topic={topic} qos={qos} {r} payload={payload}")
            return True
        except Exception as e:
            if self.verbose:
                print(f"[LED][PUB] failed: {e}")
            return False

    def close(self) -> None:
        try:
            try:
                self.client.loop_stop()
            except Exception:
                pass
            try:
                self.client.disconnect()
            except Exception:
                pass
        except Exception:
            pass
        self._connected = False


_LED_PUBLISHER: Optional[LEDMqttPublisher] = None
_LED_LAST_PWM_BY_TOPIC: Dict[str, float] = {}


def _led_build_topic(prefix: str, module: str) -> str:
    return f"{prefix}{module}"


def _led_build_payload(pwm_percent: float) -> str:
    msg = {"pwm_percent": float(pwm_percent)}
    return _json.dumps(msg, separators=(",", ":"))


def _led_ppfd_to_pwm_percent(led_ppfd: float, a: float, b: float) -> float:
    # Relationship requested by user: pwm = a*led_ppfd + b
    try:
        pwm = float(a) * float(led_ppfd) + float(b)
    except Exception:
        pwm = 0.0
    return float(_clamp(pwm, 0.0, 100.0))


def _ensure_led_publisher(cfg: "RunConfig") -> Optional[LEDMqttPublisher]:
    global _LED_PUBLISHER
    if not bool(getattr(cfg, "led_commands_enabled", False)):
        return None
    if _LED_PUBLISHER is not None:
        return _LED_PUBLISHER

    try:
        cid = f"main-led-pub-{os.getpid()}-{time.time_ns()}"
        _LED_PUBLISHER = LEDMqttPublisher(
            host=str(getattr(cfg, "led_broker_host", LED_MQTT_BROKER_HOST)),
            port=int(getattr(cfg, "led_broker_port", LED_MQTT_BROKER_PORT)),
            client_id=cid,
            verbose=bool(getattr(cfg, "led_publish_verbose", LED_PUBLISH_VERBOSE)),
        )
        _LED_PUBLISHER.connect(timeout_s=5.0)
    except Exception as e:
        print(f"[LED] Publisher init failed: {e}")
        _LED_PUBLISHER = None
    return _LED_PUBLISHER


def shutdown_led_publisher() -> None:
    global _LED_PUBLISHER
    try:
        if _LED_PUBLISHER is not None:
            _LED_PUBLISHER.close()
    finally:
        _LED_PUBLISHER = None
        _LED_LAST_PWM_BY_TOPIC.clear()


atexit.register(shutdown_led_publisher)


def send_led_pwm_for_mode(
    *,
    cfg: "RunConfig",
    mode: str,
    led_ppfd: float,
    now_ts: "pd.Timestamp",
) -> None:
    """Publish PWM percent to the LED module configured for a given mode.

    mode is one of: prediction, heuristic, baseline.
    """
    try:
        # --- KEEP YOUR EXISTING FUNCTION BODY EXACTLY AS-IS BELOW THIS LINE ---
        if not bool(getattr(cfg, "led_commands_enabled", False)):
            return

        mode_key = (mode or "").strip().lower()
        # Baseline is offline/perfect-knowledge; it should NEVER drive LEDs.
        if mode_key == "baseline":
            return
        if mode_key in ("prediction", "rhc"):
            module = str(getattr(cfg, "led_module_prediction", LED_MODULE_PREDICTION))
        elif mode_key in ("heuristic",):
            module = str(getattr(cfg, "led_module_heuristic", LED_MODULE_HEURISTIC))
        elif mode_key in ("baseline",):
            module = str(getattr(cfg, "led_module_baseline", LED_MODULE_BASELINE))
        else:
            return

        if module not in LED_ALLOWED_MODULES:
            print(f"[LED] Invalid module '{module}' for mode '{mode_key}'. Allowed: {LED_ALLOWED_MODULES}")
            return

        if led_ppfd is None or (not np.isfinite(float(led_ppfd))):
            pwm = 0.0
        else:
            pwm = _led_ppfd_to_pwm_percent(
                float(led_ppfd),
                float(getattr(cfg, "led_pwm_a", LED_PWM_A)),
                float(getattr(cfg, "led_pwm_b", LED_PWM_B)),
            )

        prefix = str(getattr(cfg, "led_topic_prefix", LED_TOPIC_PREFIX))
        topic = _led_build_topic(prefix, module)

        deadband = float(getattr(cfg, "led_publish_deadband_percent", LED_PUBLISH_DEADBAND_PERCENT))
        last = _LED_LAST_PWM_BY_TOPIC.get(topic, None)
        if last is not None and abs(float(pwm) - float(last)) < deadband:
            return

        pub = _ensure_led_publisher(cfg)
        if pub is None:
            return

        payload = _led_build_payload(pwm)
        ok = pub.publish(
            topic,
            payload,
            qos=int(getattr(cfg, "led_qos", LED_MQTT_QOS)),
            retain=bool(getattr(cfg, "led_publish_retain", LED_PUBLISH_RETAIN)),
            timeout_s=2.0,
        )
        if ok:
            _LED_LAST_PWM_BY_TOPIC[topic] = float(pwm)
            print(
                f"[LED] {now_ts} mode={mode_key} module={module} led_ppfd={float(led_ppfd) if np.isfinite(float(led_ppfd)) else float('nan'):.3f} pwm%={float(pwm):.2f}",
                flush=True,
            )

    except Exception as e:
        # IMPORTANT: do not let LED failures prevent logging/saving
        print(f"[LED][WARN] send_led_pwm_for_mode failed (mode={mode}): {type(e).__name__}: {e}")
        return

def mqtt_request_ppfd_once(
    *,
    sensor_num: int,
    host: str = MQTT_BROKER_HOST,
    port: int = MQTT_BROKER_PORT,
    qos: int = MQTT_QOS,
    timeout_s: float = MQTT_PPFD_REPLY_TIMEOUT_SEC,
) -> Optional[float]:
    """Request one PPFD reading from ESP32 module `sensor_num` via MQTT.

    Uses a persistent MQTT connection (fast)."""
    if sensor_num < 1 or sensor_num > 6:
        raise ValueError("PPFD sensor_num must be in 1..6")
    client = _get_ppfd_client(int(sensor_num), host=str(host), port=int(port), qos=int(qos))
    return client.request_ppfd(timeout_s=float(timeout_s))


# ----------------------------
# Multi-sensor PPFD support
# ----------------------------
_LAST_VALID_PPFD_AVG_BY_SENSORS: Dict[Tuple[int, ...], float] = {}


def _normalize_ppfd_sensor_list(sensor_nums: Any) -> List[int]:
    """Normalize sensor list input.

    Accepts:
      - int (single sensor)
      - list/tuple/set of ints
      - string like "1,2, 3" or "1 2 3"

    Returns a de-duplicated list in the original order, clipped to valid range 1..6.
    """
    if sensor_nums is None:
        return []

    if isinstance(sensor_nums, (int, np.integer)):
        sensor_nums = [int(sensor_nums)]

    if isinstance(sensor_nums, str):
        toks = [t.strip() for t in sensor_nums.replace(",", " ").split() if t.strip()]
        out: List[int] = []
        for tok in toks:
            try:
                out.append(int(float(tok)))
            except Exception:
                pass
        sensor_nums = out

    if isinstance(sensor_nums, (list, tuple, set)):
        out2: List[int] = []
        seen = set()
        for x in sensor_nums:
            try:
                sn = int(x)
            except Exception:
                continue
            if sn < 1 or sn > 6:
                continue
            if sn in seen:
                continue
            seen.add(sn)
            out2.append(sn)
        return out2

    return []


def read_ppfd_value_from_sensors(*, sensor_nums: Any, skip_sleep: bool = False, min_valid: int = 1) -> float:
    """Read PPFD from one or more sensors and return the average."""
    import time

    sns = _normalize_ppfd_sensor_list(sensor_nums)
    if len(sns) == 0:
        print("[PPFD] No valid sensors provided -> using 0.0", flush=True)
        return 0.0

    # Single sensor: keep old behavior/verbosity.
    if len(sns) == 1:
        return read_ppfd_value(sensor_num=int(sns[0]), skip_sleep=bool(skip_sleep))

    timeout_s = (0.6 if bool(skip_sleep) else float(MQTT_PPFD_REPLY_TIMEOUT_SEC))

    vals: Dict[int, Optional[float]] = {}
    for sn in sns:
        try:
            vals[int(sn)] = mqtt_request_ppfd_once(sensor_num=int(sn), timeout_s=float(timeout_s))
        except Exception:
            vals[int(sn)] = None

    missing = [sn for sn in sns if vals.get(int(sn)) is None or (not np.isfinite(float(vals[int(sn)])))]  # type: ignore[arg-type]

    if len(missing) > 0:
        if bool(skip_sleep):
            print(f"[PPFD] sensors {missing}: (no reply) -> retrying now (test mode; no sleep)", flush=True)
        else:
            print(f"[PPFD] sensors {missing}: (no reply) -> retrying in {PPFD_RETRY_WAIT_SEC:g}s", flush=True)
        if not bool(skip_sleep):
            time.sleep(float(PPFD_RETRY_WAIT_SEC))

        for sn in missing:
            try:
                vals[int(sn)] = mqtt_request_ppfd_once(sensor_num=int(sn), timeout_s=float(timeout_s))
            except Exception:
                vals[int(sn)] = None

    good: List[float] = []
    for sn in sns:
        v = vals.get(int(sn), None)
        if v is not None and np.isfinite(v):
            _LAST_VALID_PPFD_BY_SENSOR[int(sn)] = float(v)
            good.append(float(v))

    if len(good) >= max(1, int(min_valid)):
        avg = float(np.mean(np.array(good, dtype=float)))
        _LAST_VALID_PPFD_AVG_BY_SENSORS[tuple(sns)] = float(avg)

        v_str_parts: List[str] = []
        for sn in sns:
            v = vals.get(int(sn), None)
            if v is None or (not np.isfinite(float(v))):
                v_str_parts.append(f"{sn}:nan")
            else:
                v_str_parts.append(f"{sn}:{float(v):.3f}")
        v_str = ", ".join(v_str_parts)

        print(f"[PPFD] sensors {sns}: {v_str} -> avg={avg:.3f} (n_valid={len(good)}/{len(sns)})", flush=True)
        return float(avg)

    # Fallback: average last-valid values for these sensors (if available)
    last_vals: List[float] = []
    for sn in sns:
        if int(sn) in _LAST_VALID_PPFD_BY_SENSOR:
            last_vals.append(float(_LAST_VALID_PPFD_BY_SENSOR[int(sn)]))

    if len(last_vals) > 0:
        avg = float(np.mean(np.array(last_vals, dtype=float)))
        _LAST_VALID_PPFD_AVG_BY_SENSORS[tuple(sns)] = float(avg)
        print(f"[PPFD] sensors {sns}: (no reply) -> using last-valid avg={avg:.3f} (n_last={len(last_vals)}/{len(sns)})", flush=True)
        return float(avg)

    key = tuple(sns)
    if key in _LAST_VALID_PPFD_AVG_BY_SENSORS:
        avg = float(_LAST_VALID_PPFD_AVG_BY_SENSORS[key])
        print(f"[PPFD] sensors {sns}: (no reply) -> using last avg={avg:.3f}", flush=True)
        return float(avg)

    print(f"[PPFD] sensors {sns}: (no reply) -> using 0.0", flush=True)
    return 0.0


def read_ppfd_value(*, sensor_num: int = PPFD_SENSOR_NUM_DEFAULT, skip_sleep: bool = False) -> float:
    """Read PPFD via MQTT on-demand request (single sensor)."""
    import time

    timeout_s = (0.6 if bool(skip_sleep) else float(MQTT_PPFD_REPLY_TIMEOUT_SEC))
    val = mqtt_request_ppfd_once(sensor_num=sensor_num, timeout_s=timeout_s)

    if val is None:
        if bool(skip_sleep):
            print(f"[PPFD] sensor {sensor_num}: (no reply) -> retrying now (test mode; no sleep)", flush=True)
        else:
            print(f"[PPFD] sensor {sensor_num}: (no reply) -> retrying in {PPFD_RETRY_WAIT_SEC:g}s", flush=True)
        if not bool(skip_sleep):
            time.sleep(float(PPFD_RETRY_WAIT_SEC))
        val = mqtt_request_ppfd_once(sensor_num=sensor_num, timeout_s=timeout_s)

    if val is not None and np.isfinite(val):
        _LAST_VALID_PPFD_BY_SENSOR[int(sensor_num)] = float(val)
        print(f"[PPFD] sensor {sensor_num}: {float(val):.3f}", flush=True)
        return float(val)

    if int(sensor_num) in _LAST_VALID_PPFD_BY_SENSOR:
        fallback = float(_LAST_VALID_PPFD_BY_SENSOR[int(sensor_num)])
        print(f"[PPFD] sensor {sensor_num}: (no reply) -> using last valid {fallback:.3f}")
        return fallback

    print(f"[PPFD] sensor {sensor_num}: (no reply) -> using 0.0")
    return 0.0


def build_ppfd_dataframe_from_sensors(sim_start: str, sim_end: str, *, sensor_nums: Any) -> pd.DataFrame:
    """
    Build a 5-minute dataframe with a single column 'ppfd_sun_real' by calling
    read_ppfd_value_from_sensors() at each step (average over the provided sensors).
    """
    start_date = pd.to_datetime(sim_start).normalize()
    end_date = pd.to_datetime(sim_end).normalize()

    start_ts = start_date
    end_ts = end_date + pd.Timedelta(days=1) - pd.Timedelta(minutes=CONTROL_STEP_MIN)

    idx = pd.date_range(start_ts, end_ts, freq=f"{CONTROL_STEP_MIN}min")
    vals = np.array(
        [read_ppfd_value_from_sensors(sensor_nums=sensor_nums, skip_sleep=is_test_mode()) for _ in range(len(idx))],
        dtype=float,
    )
    return pd.DataFrame({"ppfd_sun_real": vals}, index=idx)


def build_ppfd_dataframe_from_sensor(sim_start: str, sim_end: str, *, sensor_num: int = 1) -> pd.DataFrame:
    """Backward-compatible wrapper (single sensor)."""
    return build_ppfd_dataframe_from_sensors(sim_start, sim_end, sensor_nums=[int(sensor_num)])


# ----------------------------
# Electricity model
# ----------------------------
def price_per_kwh(ts: pd.Timestamp, flat_price: float, tou_prices: Optional[List[float]] = None) -> float:
    """Electricity price in $/kWh (TOU if provided / available, else flat)."""
    prices = tou_prices if tou_prices is not None else TOU_PRICE_PER_KWH
    if prices is not None:
        return float(prices[int(ts.hour) % 24])
    return float(flat_price)


def led_energy_kwh_from_ppfd(led_ppfd: float, dt_seconds: int, efficacy_umol_per_j: float) -> float:
    """
    Convert LED PPFD (µmol m^-2 s^-1) to energy (kWh per m^2) over dt_seconds using efficacy (µmol/J).
      power (W/m^2) = PPFD / efficacy
      energy (kWh/m^2) = power * dt_seconds / 3.6e6
    """
    if efficacy_umol_per_j <= 0:
        raise ValueError("LED efficacy must be positive.")
    return float(led_ppfd) * float(dt_seconds) / (float(efficacy_umol_per_j) * 3.6e6)


# ----------------------------
# Markov model wrapper
# ----------------------------
MarkovKey = Tuple[int, int, int]  # (month, day_flag, zone_idx)


@dataclass
class MarkovModel:
    ppfd_per_wm2: float
    n_bins: int
    n_daylight_zones: int  # expected 4
    edges: np.ndarray      # shape (n_bins+1,)
    rep: np.ndarray        # shape (n_bins,)
    probs: Dict[MarkovKey, np.ndarray]  # each matrix shape (n_bins, n_bins)
    sunrise_by_doy_min: Optional[np.ndarray] = None  # index 0 unused
    sunset_by_doy_min: Optional[np.ndarray] = None   # index 0 unused

    def ppfd_to_bin(self, ppfd: float) -> int:
        idx = int(np.searchsorted(self.edges, float(ppfd), side="right") - 1)
        if idx < 0:
            return 0
        if idx >= self.n_bins:
            return self.n_bins - 1
        return idx

    def zone_key_for_timestamp(self, ts: pd.Timestamp) -> MarkovKey:
        """
        Key convention from pickle:
          (month, day_flag, zone_idx)
        with night => (month, 0, -1)
             day   => (month, 1, 0..3)
        """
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
        """
        Fast expected forecast for a single horizon using precomputed P_seq.
        Returns array length H with:
          out[0] = NaN (use current observed PPFD)
          out[k] = E[PPFD at step k] for k>=1
        """
        Hm1 = len(P_seq)
        H = Hm1 + 1
        dist = np.zeros(self.n_bins, dtype=float)
        dist[int(np.clip(start_bin, 0, self.n_bins - 1))] = 1.0
        out = np.full(H, np.nan, dtype=float)
        for k in range(Hm1):
            dist = dist @ P_seq[k]
            out[k + 1] = float(dist @ self.rep)
        return out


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


def print_model_structure(obj: dict) -> None:
    print("\n=== ppfd_markov_model.pkl structure ===")
    print(f"Top-level type: {type(obj)}")
    print(f"Top-level keys: {list(obj.keys())}")
    for k, v in obj.items():
        desc = f"type={type(v)}"
        if isinstance(v, np.ndarray):
            desc += f", shape={v.shape}"
        if isinstance(v, pd.DataFrame):
            desc += f", shape={v.shape}, cols={list(v.columns)}"
        print(f"  - {k}: {desc}")

    mm = obj.get("model", None)
    if isinstance(mm, dict):
        print("\nmodel keys:")
        for k, v in mm.items():
            desc = f"type={type(v)}"
            if isinstance(v, np.ndarray):
                desc += f", shape={v.shape}"
            if isinstance(v, dict):
                desc += f", len={len(v)}"
            print(f"  - {k}: {desc}")

        probs = mm.get("probs", None)
        if isinstance(probs, dict) and len(probs) > 0:
            keys = list(probs.keys())
            print("\nprobs key examples (expected format: (month, day_flag, zone_idx)):")
            print("  ", keys[:10])
            sample_key = keys[0]
            mat = probs[sample_key]
            if isinstance(mat, np.ndarray):
                print(f"Transition matrix sample: key={sample_key}, shape={mat.shape}")
    print("=== end structure ===\n")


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
    Compute sunlight-only DLI from sunrise to photoperiod start_dt, using realized PPFD_sun_real,
    with absorbable cap applied.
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

    w_pre = df_ppfd.reindex(idx_pre)
    # Accept either legacy or current column naming
    if "ppfd_sun_real" in w_pre.columns:
        col = "ppfd_sun_real"
    elif "PPFD_sun_real" in w_pre.columns:
        col = "PPFD_sun_real"
    else:
        raise KeyError("df_ppfd must contain a 'ppfd_sun_real' column.")

    if w_pre[col].isna().any():
        w_pre[col] = w_pre[col].interpolate(limit_direction="both").fillna(0.0)

    ppfd = w_pre[col].to_numpy(dtype=float)
    ppfd_clip = np.minimum(ppfd, float(ppfd_max_absorb))
    dli_pre = float(np.sum(ppfd_clip) * DT_SECONDS / 1e6)
    return dli_pre, sunrise_dt_aligned


# ----------------------------
# Heuristic controller (remaining-DLI uniform-average)
# ----------------------------
def heuristic_remaining_led_command(
    ppfd_sun_real: float,
    dli_cum_mol: float,
    dli_target_mol: float,
    steps_left: int,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
) -> Tuple[float, float, float]:
    """
    Remaining-DLI heuristic:
      ppfd_total_target = (DLI_remaining_now * 1e6) / (steps_left * DT_SECONDS)
      led_req = max(0, ppfd_total_target - sun)
    Returns:
      (led_req_uncapped, ppfd_total_target, dli_remaining_now)
    """
    steps_left = max(1, int(steps_left))
    dli_remaining_now = max(0.0, float(dli_target_mol) - float(dli_cum_mol))
    ppfd_total_target = dli_remaining_now * 1e6 / (steps_left * DT_SECONDS)
    ppfd_total_target = float(np.clip(ppfd_total_target, 0.0, float(ppfd_max_absorb)))
    led_req_uncapped = max(0.0, float(ppfd_total_target) - float(ppfd_sun_real))
    return float(led_req_uncapped), float(ppfd_total_target), float(dli_remaining_now)


# ----------------------------
# Optimization (CVXPY only): min-cost LED plan to meet expected DLI
# ----------------------------
@dataclass
class OptResult:
    status: str
    objective: float
    led_plan: np.ndarray
    required_led_mol: float
    achievable_led_mol: float
    dli_slack_mol: float


def solve_min_cost_led_plan_cvxpy(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,  # length H, includes current step as real
    dli_so_far_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
    tou_prices: Optional[List[float]] = None,
    *,
    solver: Optional[str] = None,
) -> OptResult:
    """
    Solve:
        minimize    sum_t (cost_t * x_t)
        subject to  0 <= x_t <= u_max_t
                    (DT_SECONDS/1e6) * sum_t x_t >= required_led_mol

    u_max_t accounts for LED max and absorbable headroom (expected sunlight).
    """
    H = len(ts_list)
    sun_clip = np.minimum(np.asarray(sun_ppfd_pred, dtype=float), float(ppfd_max_absorb))
    u_max = np.minimum(float(led_ppfd_max), np.maximum(0.0, float(ppfd_max_absorb) - sun_clip))

    dli_sun_remaining = float(np.sum(sun_clip) * DT_SECONDS / 1e6)
    required_led_mol = max(0.0, float(dli_target_mol) - (float(dli_so_far_mol) + dli_sun_remaining))
    achievable_led_mol = float(np.sum(u_max) * DT_SECONDS / 1e6)

    led_plan = np.zeros(H, dtype=float)

    if required_led_mol <= 0.0:
        slack = float((float(dli_so_far_mol) + dli_sun_remaining) - float(dli_target_mol))
        return OptResult('optimal', 0.0, led_plan, required_led_mol, achievable_led_mol, slack)

    if achievable_led_mol <= 0.0:
        slack = float((float(dli_so_far_mol) + dli_sun_remaining) - float(dli_target_mol))
        return OptResult('infeasible', 0.0, led_plan, required_led_mol, achievable_led_mol, slack)

    # If even max LED cannot meet target, saturate.
    required_sum_ppfd = float(required_led_mol) * 1e6 / float(DT_SECONDS)
    max_sum_ppfd = float(np.sum(u_max))
    if max_sum_ppfd + 1e-12 < required_sum_ppfd:
        led_plan = u_max.copy()
        delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
        expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
        slack = float(expected_end_dli - float(dli_target_mol))
        # objective value (for reporting)
        energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
        c = np.array([price_per_kwh(ts, float(flat_price_per_kwh), tou_prices=tou_prices) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)
        obj_val = float(np.sum(c * led_plan))
        return OptResult('infeasible', obj_val, led_plan, required_led_mol, achievable_led_mol, slack)

    # Cost coefficient: $ for 1 PPFD applied for ONE control step
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
    c = np.array([price_per_kwh(ts, float(flat_price_per_kwh), tou_prices=tou_prices) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)

    # CVXPY LP
    x = cp.Variable(H)
    constraints = [
        x >= 0,
        x <= u_max,
        (DT_SECONDS / 1e6) * cp.sum(x) >= required_led_mol,
    ]
    objective = cp.Minimize(cp.sum(cp.multiply(c, x)))
    prob = cp.Problem(objective, constraints)

    solver_chain: List[str] = []
    if solver:
        solver_chain.append(solver)
    # CLARABEL/ECOS are usually fastest for LP; SCS as a fallback.
    solver_chain += ["CLARABEL", "ECOS", "SCS", "OSQP"]

    last_err: Optional[Exception] = None
    solved = False
    for s in solver_chain:
        try:
            prob.solve(solver=s, warm_start=True, verbose=False)
            solved = True
            last_err = None
            break
        except Exception as e:
            last_err = e

    if (not solved) or (prob.status not in ("optimal", "optimal_inaccurate")) or (x.value is None):
        # Safety fallback: allocate maximum (still feasible w.r.t caps) and report failure.
        led_plan = u_max.copy()
        delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
        expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
        slack = float(expected_end_dli - float(dli_target_mol))
        obj_val = float(np.sum(c * led_plan))
        return OptResult('solver_failed', obj_val, led_plan, required_led_mol, achievable_led_mol, slack)

    led_plan = np.asarray(x.value, dtype=float).reshape(-1)
    led_plan = np.clip(led_plan, 0.0, u_max)

    delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
    expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
    slack = float(expected_end_dli - float(dli_target_mol))
    obj_val = float(np.sum(c * led_plan))

    return OptResult('optimal', obj_val, led_plan, required_led_mol, achievable_led_mol, slack)


# ----------------------------
# Perfect-knowledge (offline) baseline
# ----------------------------
@dataclass
class BaselineResult:
    led_ppfd: np.ndarray
    ppfd_total: np.ndarray
    dli_inc: np.ndarray
    dli_cum: np.ndarray
    energy_kwh_step: np.ndarray
    cost_step: np.ndarray
    opt_status: str


def compute_perfect_knowledge_baseline(
    ts_full: List[pd.Timestamp],
    sun_ppfd_real: np.ndarray,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
    tou_prices: Optional[List[float]] = None,
    dli_initial_mol: float = 0.0,
) -> BaselineResult:
    """Offline baseline: solve once using realized sunlight for entire photoperiod."""
    sun_ppfd_real = np.asarray(sun_ppfd_real, dtype=float)
    if len(ts_full) != len(sun_ppfd_real):
        raise ValueError("ts_full and sun_ppfd_real must have the same length.")

    opt = solve_min_cost_led_plan_cvxpy(
        ts_list=ts_full,
        sun_ppfd_pred=sun_ppfd_real,
        dli_so_far_mol=float(dli_initial_mol),
        dli_target_mol=float(dli_target_mol),
        led_ppfd_max=float(led_ppfd_max),
        ppfd_max_absorb=float(ppfd_max_absorb),
        flat_price_per_kwh=float(flat_price_per_kwh),
        efficacy_umol_per_j=float(efficacy_umol_per_j),
        tou_prices=tou_prices,
        solver=None,
    )

    led = np.asarray(opt.led_plan, dtype=float).copy()

    # Enforce hard constraints with REAL sun (safety clip)
    sun_clip = np.minimum(sun_ppfd_real, float(ppfd_max_absorb))
    cap_remaining = np.maximum(0.0, float(ppfd_max_absorb) - sun_clip)
    led = np.maximum(0.0, np.minimum(led, float(led_ppfd_max), cap_remaining))

    ppfd_total = np.minimum(sun_ppfd_real + led, float(ppfd_max_absorb))
    dli_inc = ppfd_total * DT_SECONDS / 1e6
    dli_cum = float(dli_initial_mol) + np.cumsum(dli_inc)

    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
    energy_kwh_step = led * energy_kwh_per_ppfd
    prices = np.array([price_per_kwh(ts, float(flat_price_per_kwh), tou_prices=tou_prices) for ts in ts_full], dtype=float)
    cost_step = energy_kwh_step * prices

    return BaselineResult(
        led_ppfd=led,
        ppfd_total=ppfd_total,
        dli_inc=dli_inc,
        dli_cum=dli_cum,
        energy_kwh_step=energy_kwh_step,
        cost_step=cost_step,
        opt_status=str(opt.status),
    )


# ----------------------------
# Plotting
# ----------------------------
def save_daily_plots(log_df: pd.DataFrame, plots_dir: Path, base_stem: str) -> List[str]:
    """
    Saves ONE PNG with TWO subplots:
      (1) PPFD + LED commands
      (2) cumulative DLI
    Uses consistent styles for Prediction / Heuristic / Baseline across both subplots.
    """
    ensure_dir(plots_dir)
    out_files: List[str] = []

    ts = pd.to_datetime(log_df["timestamp"])

    sun_real = log_df["ppfd_sun_real"].to_numpy(dtype=float)
    sun_pred = log_df["ppfd_sun_predicted"].to_numpy(dtype=float)

    cap = float(log_df["ppfd_max_absorb"].iloc[0])
    dli_target = float(log_df["dli_target"].iloc[0])

    # Method series (may be NaN depending on mode)
    led_pred = log_df.get("led_ppfd_prediction", pd.Series(np.nan, index=log_df.index)).to_numpy(dtype=float)
    led_heur = log_df.get("led_ppfd_heuristic", pd.Series(np.nan, index=log_df.index)).to_numpy(dtype=float)
    led_base = log_df.get("led_ppfd_baseline", pd.Series(np.nan, index=log_df.index)).to_numpy(dtype=float)

    dli_pred = log_df.get("dli_cum_prediction", pd.Series(np.nan, index=log_df.index)).to_numpy(dtype=float)
    dli_heur = log_df.get("dli_cum_heuristic", pd.Series(np.nan, index=log_df.index)).to_numpy(dtype=float)
    dli_base = log_df.get("dli_cum_baseline", pd.Series(np.nan, index=log_df.index)).to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(11, 7))

    # Mark photoperiod start (if available)
    try:
        in_ph = log_df.get("in_photoperiod", pd.Series(1, index=log_df.index)).to_numpy(dtype=int)
        if np.any(in_ph == 1):
            t_photo = ts.iloc[int(np.argmax(in_ph == 1))]
            ax1.axvline(t_photo, linestyle=":")
            ax2.axvline(t_photo, linestyle=":")
    except Exception:
        pass

    # Base signals
    ax1.plot(ts, sun_real, label="PPFD_measured")
    ax1.plot(ts, sun_pred, label="PPFD_predicted")

    # Style coordination
    styles: Dict[str, Dict[str, Any]] = {}

    def step_method(key: str, y: np.ndarray, label: str, ls: str) -> None:
        if not np.isfinite(y).any():
            return
        lines = ax1.step(ts, y, where="post", linestyle=ls, label=label)
        ln = lines[0]
        styles[key] = {"color": ln.get_color(), "linestyle": ln.get_linestyle()}

    def plot_method(key: str, y: np.ndarray, label: str, fallback_ls: str) -> None:
        if not np.isfinite(y).any():
            return
        st = styles.get(key, {})
        ax2.plot(
            ts, y, label=label,
            color=st.get("color", None),
            linestyle=st.get("linestyle", fallback_ls),
        )

    # Unique linestyles
    step_method("pred", led_pred, "Prediction", "-")
    step_method("heur", led_heur, "Heuristic", ":")
    step_method("base", led_base, "Baseline (perfect knowledge)", "--")

    ax1.axhline(cap, linestyle="--", label="PPFD_MAX_ABSORB")
    ax1.set_title("Measured PPFD, predicted PPFD, LED commands, and absorbable PPFD cap")
    ax1.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    ax1.legend(loc="best")

    plot_method("pred", dli_pred, "DLI_Prediction", "-")
    plot_method("heur", dli_heur, "DLI_Heuristic", ":")
    plot_method("base", dli_base, "DLI_Baseline", "--")

    ax2.axhline(dli_target, linestyle="--", label="DLI_target")
    ax2.set_title("Cumulative DLI from run start (sun-only before photoperiod)")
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
# Simulation core
# ----------------------------
@dataclass
class RunConfig:
    # When the script starts reading PPFD (simulation start time within the day)
    run_start_hhmm: str
    # When the photoperiod/LED control begins (can be later than run_start_hhmm)
    photoperiod_start_hhmm: str

    photoperiod_hours: float
    dli_target: float
    led_ppfd_max: float
    ppfd_max_absorb: float
    control_mode_in: str  # e.g., "compare_sunrise"
    save_plots: bool
    flat_price: float
    efficacy: float
    sim_start: str
    sim_end: str
    tou_prices: Optional[List[float]]

    # PPFD sensor selection (1..6). If ppfd_sensor_nums is provided (non-empty),
    # the script uses the AVERAGE of those sensors as the measured PPFD.
    ppfd_sensor_num: int = PPFD_SENSOR_NUM_DEFAULT
    ppfd_sensor_nums: Optional[List[int]] = None

    # If True, read PPFD live via MQTT inside the main control loop.
    use_live_ppfd_sensor: bool = USE_LIVE_PPFD_SENSOR

    # If True, skips time.sleep() calls (useful for fast bench testing of MQTT).
    skip_sleep_for_test: bool = field(default_factory=is_test_mode)

    # Optional real-time stepping (lets you add a true sleep between reads later)
    realtime_sleep: bool = REALTIME_SLEEP_ENABLED
    realtime_step_seconds: float = float(CONTROL_STEP_MIN) * 60.0

    # ----------------------------
    # LED command outputs (MQTT publish)
    # ----------------------------
    led_commands_enabled: bool = LED_COMMANDS_ENABLED
    led_broker_host: str = LED_MQTT_BROKER_HOST
    led_broker_port: int = LED_MQTT_BROKER_PORT
    led_qos: int = LED_MQTT_QOS
    led_topic_prefix: str = LED_TOPIC_PREFIX

    # Per-mode LED module topic selection
    led_module_prediction: str = LED_MODULE_PREDICTION
    led_module_heuristic: str = LED_MODULE_HEURISTIC
    led_module_baseline: str = LED_MODULE_BASELINE

    # Mapping led_ppfd -> pwm_percent
    led_pwm_a: float = LED_PWM_A
    led_pwm_b: float = LED_PWM_B

    # Publish parameters
    led_publish_retain: bool = LED_PUBLISH_RETAIN
    led_publish_deadband_percent: float = LED_PUBLISH_DEADBAND_PERCENT
    led_publish_verbose: bool = LED_PUBLISH_VERBOSE



def _parse_control_mode(control_mode_in: str) -> Tuple[str, bool, str]:
    """
    Returns: (base_mode, sunrise_credit, control_mode_full)
    base_mode in {"rhc","heuristic","baseline","compare"}
    """
    control_mode_in = (control_mode_in or "").strip().lower()
    sunrise_credit = control_mode_in.endswith("_sunrise")
    base_mode = control_mode_in[:-8] if sunrise_credit else control_mode_in

    if base_mode not in ("rhc", "heuristic", "baseline", "compare"):
        print(f"[WARN] Unknown controller mode '{control_mode_in}'. Falling back to 'rhc'.")
        base_mode = "rhc"
        sunrise_credit = False

    control_mode_full = base_mode + ("_sunrise" if sunrise_credit else "")
    return base_mode, sunrise_credit, control_mode_full


def simulate_one_day(
    df: pd.DataFrame,
    mk: MarkovModel,
    day: pd.Timestamp,
    cfg: RunConfig,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Returns:
      - log_df (one row per 5-min step)
      - summary dict (one row for daily_summary.csv)
    """
    run_sh, run_sm = parse_hhmm(cfg.run_start_hhmm)
    ph_sh, ph_sm = parse_hhmm(cfg.photoperiod_start_hhmm)
    base_mode, sunrise_credit, control_mode = _parse_control_mode(cfg.control_mode_in)

    run_start_dt = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=run_sh, minute=run_sm)
    photoperiod_start_dt = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=ph_sh, minute=ph_sm)

    # Align to the controller step grid (5-min by default)
    freq = f"{CONTROL_STEP_MIN}min"
    run_start_dt = run_start_dt.ceil(freq)
    photoperiod_start_dt = photoperiod_start_dt.ceil(freq)

    if photoperiod_start_dt < run_start_dt:
        raise ValueError("photoperiod_start_hhmm must be >= run_start_hhmm (after alignment).")

    # --- Photoperiod length counted from sunrise (when you start late) ---
    # If you start the script/photoperiod AFTER sunrise (e.g., 11:30),
    # we keep the *end time* fixed at (sunrise + photoperiod_hours) so the
    # remaining photoperiod is shortened by (photoperiod_start - sunrise).
    doy = int(day.dayofyear)
    sunrise_min = np.nan
    if mk.sunrise_by_doy_min is not None and 1 <= doy < len(mk.sunrise_by_doy_min):
        sunrise_min = float(mk.sunrise_by_doy_min[doy])
    if not np.isfinite(sunrise_min):
        sunrise_min = 6.0 * 60.0  # fallback sunrise = 06:00 if table missing

    midnight = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=0, minute=0)
    sunrise_dt_aligned = (midnight + pd.Timedelta(minutes=float(sunrise_min))).ceil(freq)

    if photoperiod_start_dt > sunrise_dt_aligned:
        photoperiod_end_dt = sunrise_dt_aligned + pd.Timedelta(hours=float(cfg.photoperiod_hours))
        if photoperiod_end_dt <= photoperiod_start_dt:
            raise ValueError(
                "Photoperiod already ended for this day: "
                f"sunrise={sunrise_dt_aligned.strftime('%H:%M')}, "
                f"photoperiod_hours={float(cfg.photoperiod_hours):g}, "
                f"photoperiod_start_hhmm={cfg.photoperiod_start_hhmm}."
            )
    else:
        photoperiod_end_dt = photoperiod_start_dt + pd.Timedelta(hours=float(cfg.photoperiod_hours))

    # Full run index includes pre-photoperiod 'read-only' window plus the photoperiod window
    idx = pd.date_range(
        run_start_dt,
        photoperiod_end_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN),
        freq=freq,
    )
    if len(idx) == 0:
        raise ValueError("Empty simulation index. Check run_start_hhmm and photoperiod_hours.")

    w = df.reindex(idx)
    if "ppfd_sun_real" not in w.columns:
        w["ppfd_sun_real"] = np.nan

    ts_full = list(w.index)
    H = len(ts_full)

    # Offline/simulated mode: interpolate any missing values.
    # Live mode: PPFD is read on-demand inside the main loop (no interpolation).
    if not bool(getattr(cfg, "use_live_ppfd_sensor", False)):
        if w["ppfd_sun_real"].isna().any():
            w["ppfd_sun_real"] = w["ppfd_sun_real"].interpolate(limit_direction="both").fillna(0.0)
        sun_real = w["ppfd_sun_real"].to_numpy(dtype=float)
    else:
        sun_real = np.full(H, np.nan, dtype=float)


    # --- Live sensor warm-up ---
    # The very first MQTT request can occasionally return 0.0 (timeout) while the broker/client
    # handshake is settling. That creates a big jump at the start of the run and also seeds the
    # Markov predictor with a bad initial bin.
    if bool(getattr(cfg, "use_live_ppfd_sensor", False)):
        try:
            sns = getattr(cfg, "ppfd_sensor_nums", None)
            if not sns:
                sns = [int(getattr(cfg, "ppfd_sensor_num", PPFD_SENSOR_NUM_DEFAULT))]
            _ = read_ppfd_value_from_sensors(sensor_nums=sns, skip_sleep=True)
            _ = read_ppfd_value_from_sensors(sensor_nums=sns, skip_sleep=True)
        except Exception:
            pass

    # Photoperiod start index within the full run horizon
    try:
        photoperiod_start_i = ts_full.index(photoperiod_start_dt)
    except ValueError:
        # Shouldn't happen if alignment worked, but keep it robust
        photoperiod_start_i = int(np.searchsorted(np.array(ts_full, dtype="datetime64[ns]"), photoperiod_start_dt.to_datetime64()))
    ts_photo = ts_full[photoperiod_start_i:]
    sun_real_photo = sun_real[photoperiod_start_i:]

    # Sunrise-credit initial DLI (sunrise -> run_start_dt)
    dli_initial_from_sunrise = 0.0
    sunrise_ts = pd.NaT
    if sunrise_credit:
        if bool(getattr(cfg, "use_live_ppfd_sensor", False)) and (df is None or len(df) == 0):
            print("[WARN] Sunrise-credit requested, but no historical PPFD data is available in live mode. Using 0.")
            dli_initial_from_sunrise = 0.0
            sunrise_ts = pd.NaT
        else:
            try:
                dli_initial_from_sunrise, sunrise_ts = compute_dli_from_sunrise_to_start(
                    df_ppfd=df,
                    mk=mk,
                    day=day,
                    start_dt=run_start_dt,
                    ppfd_max_absorb=float(cfg.ppfd_max_absorb),
                )
            except Exception as e:
                print(f"[WARN] Sunrise-credit DLI failed for {day.date()}: {e}")
                dli_initial_from_sunrise = 0.0
                sunrise_ts = pd.NaT

    # Precompute zone keys and transition matrices
    zone_keys = [mk.zone_key_for_timestamp(t) for t in ts_full]
    zone_codes = np.array([zk[2] if zk[1] == 1 else -1 for zk in zone_keys], dtype=int)

    P_seq_full: List[np.ndarray] = []
    for k in range(H - 1):
        P = mk.probs.get(zone_keys[k])
        if P is None:
            fallback_key = (int(ts_full[k].month), 0, -1)
            P = mk.probs.get(fallback_key, next(iter(mk.probs.values())))
        P_seq_full.append(P)

    # Build "predicted sun for step" (one-step-ahead style: prediction made earlier)
    forecast_store: Dict[pd.Timestamp, float] = {}
    sun_pred_for_step = np.full(H, np.nan, dtype=float)

    # Controllers state
    dli_cum_pred = float(dli_initial_from_sunrise)
    dli_cum_heur = float(dli_initial_from_sunrise)

    # Baseline DLI accumulator for pre-photoperiod steps (LED forced OFF)
    dli_cum_base_pre = float(dli_initial_from_sunrise)


    led_energy_kwh_pred = 0.0
    led_cost_pred = 0.0
    sum_led_ppfd_dt_pred = 0.0
    infeasible_any_pred = False
    clipped_any_pred = False

    led_energy_kwh_heur = 0.0
    led_cost_heur = 0.0
    sum_led_ppfd_dt_heur = 0.0
    infeasible_any_heur = False
    clipped_any_heur = False

    # Baseline is computed ONCE at the END of the photoperiod (after all sunlight is known).
    # We still track measured sunlight before photoperiod for correct initial DLI.
    dli_measured_before_photoperiod = 0.0
    dli_initial_at_photoperiod_start = float(dli_initial_from_sunrise)

    if not bool(getattr(cfg, "use_live_ppfd_sensor", False)):
        # Offline mode: sunlight is already known; compute the pre-photoperiod sunlight DLI now.
        ppfd_pre = np.minimum(sun_real[:photoperiod_start_i], float(cfg.ppfd_max_absorb))
        dli_measured_before_photoperiod = float(np.sum(ppfd_pre) * DT_SECONDS / 1e6)
        dli_initial_at_photoperiod_start = float(dli_initial_from_sunrise + dli_measured_before_photoperiod)

    baseline: Optional[BaselineResult] = None

    # Per-step logs
    rows: List[Dict[str, Any]] = []

    for i, t in enumerate(ts_full):
        if bool(getattr(cfg, "use_live_ppfd_sensor", False)):
            sns = getattr(cfg, "ppfd_sensor_nums", None)
            if not sns:
                sns = [int(getattr(cfg, "ppfd_sensor_num", PPFD_SENSOR_NUM_DEFAULT))]
            ppfd_sun_real = float(read_ppfd_value_from_sensors(sensor_nums=sns, skip_sleep=bool(getattr(cfg, "skip_sleep_for_test", False))))
            sun_real[i] = ppfd_sun_real
        else:
            ppfd_sun_real = float(sun_real[i])

        in_photoperiod = (i >= photoperiod_start_i)
        # Sun-only totals for this step (used during pre-photoperiod, and as a common reference)
        ppfd_total_sunonly = min(ppfd_sun_real, float(cfg.ppfd_max_absorb))
        dli_inc_sunonly = ppfd_total_sunonly * DT_SECONDS / 1e6

        # In live mode, track measured sunlight before photoperiod starts (used in summary).
        if  bool(getattr(cfg, "use_live_ppfd_sensor", False)) and not in_photoperiod:
            dli_measured_before_photoperiod += float(dli_inc_sunonly)
            dli_initial_at_photoperiod_start = float(dli_initial_from_sunrise + dli_measured_before_photoperiod)
        # one-step-ahead stored prediction for this step (if any)
        # NOTE: At i==0 there is no prior step to have produced a 1-step-ahead prediction.
        # We seed with the measured PPFD to avoid a NaN (which shows up as a big 'jump'/gap at the run start).
        _pred_val = float(forecast_store.get(t, np.nan))
        if not np.isfinite(_pred_val):
            _pred_val = float(ppfd_sun_real)
        sun_pred_for_step[i] = float(_pred_val)

        # Remaining horizon
        ts_rem = ts_full[i:]
        P_seq_rem = P_seq_full[i:]  # length = len(ts_rem)-1

        # Markov forecast (expected). forecast[0]=NaN; use real sun now
        start_bin = mk.ppfd_to_bin(ppfd_sun_real)
        forecast = mk.forecast_expected_ppfd_with_Pseq(P_seq=P_seq_rem, start_bin=start_bin)
        sun_pred = np.array([ppfd_sun_real] + [float(x) for x in forecast[1:]], dtype=float)

        # Update store with latest forecast for future steps
        for j in range(1, len(ts_rem)):
            forecast_store[ts_rem[j]] = float(sun_pred[j])

        # Common caps with REAL sun
        cap_remaining = max(0.0, float(cfg.ppfd_max_absorb) - min(ppfd_sun_real, float(cfg.ppfd_max_absorb)))
        p_kwh = price_per_kwh(t, float(cfg.flat_price), tou_prices=cfg.tou_prices)

        # Defaults (NaN unless computed)
        led_pred = np.nan
        ppfd_total_pred = np.nan
        dli_inc_pred = np.nan
        energy_kwh_pred_step = np.nan
        cost_pred_step = np.nan
        pred_opt_status = "n/a"
        pred_opt_objective = np.nan

        led_heur = np.nan
        ppfd_total_heur = np.nan
        dli_inc_heur = np.nan
        dli_target_ppfd_heur = np.nan
        energy_kwh_heur_step = np.nan
        cost_heur_step = np.nan

        # --- Prediction controller (rhc) ---
        if base_mode in ("rhc", "compare"):
            if not in_photoperiod:
                # Pre-photoperiod: LEDs forced OFF, but keep accumulating sunlight DLI.
                led_pred = 0.0
                ppfd_total_pred = ppfd_total_sunonly
                dli_inc_pred = dli_inc_sunonly
                dli_cum_pred += dli_inc_pred

                energy_kwh_pred_step = 0.0
                cost_pred_step = 0.0
                pred_opt_status = "pre_photoperiod"
                pred_opt_objective = np.nan
                # Publish OFF command during pre-photoperiod
                send_led_pwm_for_mode(cfg=cfg, mode="prediction", led_ppfd=float(led_pred), now_ts=t)
            else:
                opt = solve_min_cost_led_plan_cvxpy(
                    ts_list=ts_rem,
                    sun_ppfd_pred=sun_pred,
                    dli_so_far_mol=float(dli_cum_pred),
                    dli_target_mol=float(cfg.dli_target),
                    led_ppfd_max=float(cfg.led_ppfd_max),
                    ppfd_max_absorb=float(cfg.ppfd_max_absorb),
                    flat_price_per_kwh=float(cfg.flat_price),
                    efficacy_umol_per_j=float(cfg.efficacy),
                    tou_prices=cfg.tou_prices,
                    solver=None,
                )
                led_req_uncapped = float(opt.led_plan[0]) if len(opt.led_plan) else 0.0

                pred_opt_status = str(opt.status)
                pred_opt_objective = float(opt.objective)
                if opt.status != "optimal":
                    infeasible_any_pred = True

                led_pred = max(0.0, min(led_req_uncapped, float(cfg.led_ppfd_max), cap_remaining))
                if led_pred + 1e-9 < led_req_uncapped:
                    clipped_any_pred = True

                ppfd_total_pred = min(ppfd_sun_real + led_pred, float(cfg.ppfd_max_absorb))
                dli_inc_pred = ppfd_total_pred * DT_SECONDS / 1e6
                dli_cum_pred += dli_inc_pred

                energy_kwh_pred_step = led_energy_kwh_from_ppfd(led_pred, DT_SECONDS, float(cfg.efficacy))
                cost_pred_step = energy_kwh_pred_step * p_kwh
                led_energy_kwh_pred += energy_kwh_pred_step
                led_cost_pred += cost_pred_step
                sum_led_ppfd_dt_pred += led_pred * DT_SECONDS
                # Publish LED PWM for prediction mode (to its configured LED module)
                send_led_pwm_for_mode(cfg=cfg, mode="prediction", led_ppfd=float(led_pred), now_ts=t)

        # --- Heuristic controller ---
        if base_mode in ("heuristic", "compare"):
            if not in_photoperiod:
                # Pre-photoperiod: LEDs forced OFF, but keep accumulating sunlight DLI.
                led_heur = 0.0
                ppfd_total_heur = ppfd_total_sunonly
                dli_inc_heur = dli_inc_sunonly
                dli_cum_heur += dli_inc_heur

                # Heuristic "target line" is not meaningful before photoperiod starts
                dli_target_ppfd_heur = np.nan
                energy_kwh_heur_step = 0.0
                cost_heur_step = 0.0
                # Publish OFF command during pre-photoperiod
                send_led_pwm_for_mode(cfg=cfg, mode="heuristic", led_ppfd=float(led_heur), now_ts=t)
            else:
                steps_left = H - i
                led_req_uncapped, ppfd_total_target, _dli_remaining = heuristic_remaining_led_command(
                    ppfd_sun_real=ppfd_sun_real,
                    dli_cum_mol=float(dli_cum_heur),
                    dli_target_mol=float(cfg.dli_target),
                    steps_left=int(steps_left),
                    led_ppfd_max=float(cfg.led_ppfd_max),
                    ppfd_max_absorb=float(cfg.ppfd_max_absorb),
                )
                dli_target_ppfd_heur = ppfd_total_target

                led_heur = max(0.0, min(float(led_req_uncapped), float(cfg.led_ppfd_max), cap_remaining))
                if led_heur + 1e-9 < float(led_req_uncapped) and (float(cfg.dli_target) - float(dli_cum_heur)) > 1e-9:
                    infeasible_any_heur = True
                if led_heur + 1e-9 < float(led_req_uncapped):
                    clipped_any_heur = True

                ppfd_total_heur = min(ppfd_sun_real + led_heur, float(cfg.ppfd_max_absorb))
                dli_inc_heur = ppfd_total_heur * DT_SECONDS / 1e6
                dli_cum_heur += dli_inc_heur

                energy_kwh_heur_step = led_energy_kwh_from_ppfd(led_heur, DT_SECONDS, float(cfg.efficacy))
                cost_heur_step = energy_kwh_heur_step * p_kwh
                led_energy_kwh_heur += energy_kwh_heur_step
                led_cost_heur += cost_heur_step
                sum_led_ppfd_dt_heur += led_heur * DT_SECONDS
                # Publish LED PWM for heuristic mode (to its configured LED module)
                send_led_pwm_for_mode(cfg=cfg, mode="heuristic", led_ppfd=float(led_heur), now_ts=t)

        # --- Baseline values ---
        # Baseline is computed ONCE at the END of the photoperiod. During the run:
        #   - pre-photoperiod: baseline LED is OFF; baseline DLI accumulates sunlight
        #   - photoperiod: placeholders (filled after photoperiod completes)
        if not in_photoperiod:
            led_base = 0.0
            ppfd_total_base = ppfd_total_sunonly
            dli_inc_base = dli_inc_sunonly
            dli_cum_base_pre += float(dli_inc_base)
            dli_cum_base = float(dli_cum_base_pre)
            energy_kwh_base = 0.0
            cost_base = 0.0
        else:
            led_base = np.nan
            ppfd_total_base = np.nan
            dli_inc_base = np.nan
            dli_cum_base = np.nan
            energy_kwh_base = np.nan
            cost_base = np.nan

        rows.append(
            {
                "timestamp": t,
                "in_photoperiod": int(in_photoperiod),
                "zone": int(zone_codes[i]),
                "electricity_price_per_kwh": float(p_kwh),
                "ppfd_sun_real": float(ppfd_sun_real),
                "ppfd_sun_predicted": float(sun_pred_for_step[i]),
                # --- Prediction (online) ---
                "led_ppfd_prediction": float(led_pred) if np.isfinite(led_pred) else np.nan,
                "ppfd_total_prediction": float(ppfd_total_pred) if np.isfinite(ppfd_total_pred) else np.nan,
                "dli_inc_prediction": float(dli_inc_pred) if np.isfinite(dli_inc_pred) else np.nan,
                "dli_cum_prediction": float(dli_cum_pred) if base_mode in ("rhc", "compare") else np.nan,
                "led_energy_kwh_prediction": float(energy_kwh_pred_step) if np.isfinite(energy_kwh_pred_step) else np.nan,
                "led_cost_prediction": float(cost_pred_step) if np.isfinite(cost_pred_step) else np.nan,
                "opt_status_prediction": pred_opt_status,
                "opt_objective_prediction": float(pred_opt_objective) if np.isfinite(pred_opt_objective) else np.nan,
                # --- Heuristic (online) ---
                "heuristic_ppfd_total_target": float(dli_target_ppfd_heur) if np.isfinite(dli_target_ppfd_heur) else np.nan,
                "led_ppfd_heuristic": float(led_heur) if np.isfinite(led_heur) else np.nan,
                "ppfd_total_heuristic": float(ppfd_total_heur) if np.isfinite(ppfd_total_heur) else np.nan,
                "dli_inc_heuristic": float(dli_inc_heur) if np.isfinite(dli_inc_heur) else np.nan,
                "dli_cum_heuristic": float(dli_cum_heur) if base_mode in ("heuristic", "compare") else np.nan,
                "led_energy_kwh_heuristic": float(energy_kwh_heur_step) if np.isfinite(energy_kwh_heur_step) else np.nan,
                "led_cost_heuristic": float(cost_heur_step) if np.isfinite(cost_heur_step) else np.nan,
                # --- Baseline (offline) ---
                "led_ppfd_baseline": led_base,
                "ppfd_total_baseline": ppfd_total_base,
                "dli_inc_baseline": dli_inc_base,
                "dli_cum_baseline": dli_cum_base,
                "led_energy_kwh_baseline": energy_kwh_base,
                "led_cost_baseline": cost_base,
                # Minimal constants to enable plotting from this file alone
                "ppfd_max_absorb": float(cfg.ppfd_max_absorb),
                "dli_target": float(cfg.dli_target),
            }
        )

        # Optional real-time stepping hook
        if bool(getattr(cfg, "realtime_sleep", False)) and not bool(getattr(cfg, "skip_sleep_for_test", False)):
            time.sleep(float(cfg.realtime_step_seconds))

    # >>> ADD THIS BLOCK (force OFF after photoperiod ends)
    off_ts = photoperiod_end_dt

    # Ensure OFF publishes even if you set a deadband
    _old_db = float(getattr(cfg, "led_publish_deadband_percent", 0.0))
    try:
        cfg.led_publish_deadband_percent = 0.0
        if base_mode in ("rhc", "compare"):
            send_led_pwm_for_mode(cfg=cfg, mode="prediction", led_ppfd=0.0, now_ts=off_ts)
        if base_mode in ("heuristic", "compare"):
            send_led_pwm_for_mode(cfg=cfg, mode="heuristic", led_ppfd=0.0, now_ts=off_ts)
    finally:
        cfg.led_publish_deadband_percent = _old_db
    # <<< END ADD

    log_df = pd.DataFrame(rows)

    # ----------------------------
    # Compute baseline ONCE (end of photoperiod) and back-fill baseline columns
    # ----------------------------
    try:
        # Use realized sunlight over the photoperiod window
        sun_real_photo_final = np.asarray(sun_real[photoperiod_start_i:], dtype=float)
        ts_photo_final = ts_full[photoperiod_start_i:]

        baseline = compute_perfect_knowledge_baseline(
            ts_full=list(ts_photo_final),
            sun_ppfd_real=sun_real_photo_final,
            dli_target_mol=float(cfg.dli_target),
            led_ppfd_max=float(cfg.led_ppfd_max),
            ppfd_max_absorb=float(cfg.ppfd_max_absorb),
            flat_price_per_kwh=float(cfg.flat_price),
            efficacy_umol_per_j=float(cfg.efficacy),
            tou_prices=cfg.tou_prices,
            dli_initial_mol=float(dli_initial_at_photoperiod_start),
        )

        n_photo = len(ts_photo_final)
        sl = slice(int(photoperiod_start_i), int(photoperiod_start_i) + int(n_photo))

        # Back-fill the photoperiod portion of baseline columns
        log_df.iloc[sl, log_df.columns.get_loc("led_ppfd_baseline")] = baseline.led_ppfd
        log_df.iloc[sl, log_df.columns.get_loc("ppfd_total_baseline")] = baseline.ppfd_total
        log_df.iloc[sl, log_df.columns.get_loc("dli_inc_baseline")] = baseline.dli_inc
        log_df.iloc[sl, log_df.columns.get_loc("dli_cum_baseline")] = baseline.dli_cum
        log_df.iloc[sl, log_df.columns.get_loc("led_energy_kwh_baseline")] = baseline.energy_kwh_step
        log_df.iloc[sl, log_df.columns.get_loc("led_cost_baseline")] = baseline.cost_step

    except Exception as e:
        # Keep outputs/logging alive even if baseline solve fails
        baseline = BaselineResult(
            led_ppfd=np.full(len(ts_full) - photoperiod_start_i, np.nan),
            ppfd_total=np.full(len(ts_full) - photoperiod_start_i, np.nan),
            dli_inc=np.full(len(ts_full) - photoperiod_start_i, np.nan),
            dli_cum=np.full(len(ts_full) - photoperiod_start_i, np.nan),
            energy_kwh_step=np.full(len(ts_full) - photoperiod_start_i, np.nan),
            cost_step=np.full(len(ts_full) - photoperiod_start_i, np.nan),
            opt_status=f"FAILED: {type(e).__name__}: {e}",
        )

    # Forecast metrics (one-step-ahead style)
    pred = log_df["ppfd_sun_predicted"].to_numpy(dtype=float)
    real = log_df["ppfd_sun_real"].to_numpy(dtype=float)
    mask = np.isfinite(pred)
    mae_v = mae(pred[mask], real[mask]) if mask.any() else float("nan")
    rmse_v = rmse(pred[mask], real[mask]) if mask.any() else float("nan")

    # Totals
    def _sum_finite(col: str) -> float:
        if col not in log_df.columns:
            return float("nan")
        v = pd.to_numeric(log_df[col], errors="coerce").to_numpy(dtype=float)
        return float(np.nansum(v))

    summary: Dict[str, Any] = {
        "date": day.date().isoformat(),
        "run_start": str(run_start_dt),
        "photoperiod_start": str(photoperiod_start_dt),
        "photoperiod_end": str(photoperiod_end_dt),
        "dli_measured_before_photoperiod": float(dli_measured_before_photoperiod),
        "dli_initial_at_photoperiod_start": float(dli_initial_at_photoperiod_start),
        "controller_mode": control_mode,
        "sunrise_timestamp": str(sunrise_ts) if pd.notna(sunrise_ts) else "",
        "dli_initial_from_sunrise_to_run_start": float(dli_initial_from_sunrise),
        "dli_initial_from_sunrise": float(dli_initial_from_sunrise),
        "photoperiod_duration_hours": float(cfg.photoperiod_hours),
        "dli_target": float(cfg.dli_target),
        "led_ppfd_max": float(cfg.led_ppfd_max),
        "ppfd_max_absorb": float(cfg.ppfd_max_absorb),
        "led_efficacy_umol_per_j": float(cfg.efficacy),
        "flat_price_$per_kwh": float(cfg.flat_price),
        "tou_prices_0to23_$per_kwh": ",".join([f"{x:g}" for x in (cfg.tou_prices or [])]),
        "forecast_MAE_ppfd": float(mae_v),
        "forecast_RMSE_ppfd": float(rmse_v),
        # Prediction totals (if run)
        "prediction_DLI_achieved": float(log_df["dli_cum_prediction"].iloc[-1]) if base_mode in ("rhc", "compare") else float("nan"),
        "prediction_total_LED_energy_kWh": float(led_energy_kwh_pred) if base_mode in ("rhc", "compare") else float("nan"),
        "prediction_total_electricity_cost_$": float(led_cost_pred) if base_mode in ("rhc", "compare") else float("nan"),
        "prediction_total_supplemental_PPFD_dt_umol_m2": float(sum_led_ppfd_dt_pred) if base_mode in ("rhc", "compare") else float("nan"),
        "prediction_any_infeasible_steps": bool(infeasible_any_pred) if base_mode in ("rhc", "compare") else False,
        "prediction_any_absorb_cap_clipping": bool(clipped_any_pred) if base_mode in ("rhc", "compare") else False,
        # Heuristic totals (if run)
        "heuristic_DLI_achieved": float(log_df["dli_cum_heuristic"].iloc[-1]) if base_mode in ("heuristic", "compare") else float("nan"),
        "heuristic_total_LED_energy_kWh": float(led_energy_kwh_heur) if base_mode in ("heuristic", "compare") else float("nan"),
        "heuristic_total_electricity_cost_$": float(led_cost_heur) if base_mode in ("heuristic", "compare") else float("nan"),
        "heuristic_total_supplemental_PPFD_dt_umol_m2": float(sum_led_ppfd_dt_heur) if base_mode in ("heuristic", "compare") else float("nan"),
        "heuristic_any_infeasible_steps": bool(infeasible_any_heur) if base_mode in ("heuristic", "compare") else False,
        "heuristic_any_absorb_cap_clipping": bool(clipped_any_heur) if base_mode in ("heuristic", "compare") else False,
        # Baseline totals (always)
        "baseline_opt_status": str(baseline.opt_status),
        "baseline_DLI_achieved": float(log_df["dli_cum_baseline"].iloc[-1]),
        "baseline_total_LED_energy_kWh": float(_sum_finite("led_energy_kwh_baseline")),
        "baseline_total_electricity_cost_$": float(_sum_finite("led_cost_baseline")),
        "baseline_total_supplemental_PPFD_dt_umol_m2": float(np.nansum(log_df["led_ppfd_baseline"].to_numpy(dtype=float)) * DT_SECONDS),
    }
    # Compact optimization diagnostics (avoid bloating per-step CSV)
    if "opt_status_prediction" in log_df.columns:
        try:
            _counts = log_df["opt_status_prediction"].astype(str).value_counts(dropna=False).to_dict()
            summary["prediction_opt_status_counts"] = _json.dumps(_counts)
        except Exception:
            summary["prediction_opt_status_counts"] = ""


    # Cost deltas (where applicable)
    if np.isfinite(summary["prediction_total_electricity_cost_$"]):
        summary["prediction_minus_baseline_cost_$"] = float(summary["prediction_total_electricity_cost_$"] - summary["baseline_total_electricity_cost_$"])
    else:
        summary["prediction_minus_baseline_cost_$"] = float("nan")

    if np.isfinite(summary["heuristic_total_electricity_cost_$"]):
        summary["heuristic_minus_baseline_cost_$"] = float(summary["heuristic_total_electricity_cost_$"] - summary["baseline_total_electricity_cost_$"])
    else:
        summary["heuristic_minus_baseline_cost_$"] = float("nan")

    return log_df, summary



# ----------------------------
# CSV column selection (keep logs compact + consistent)
# ----------------------------
LOG_COLS_COMMON = [
    "timestamp",
    "in_photoperiod",
    "zone",
    "electricity_price_per_kwh",
    "ppfd_sun_real",
    "ppfd_sun_predicted",
]

LOG_COLS_PREDICTION = [
    "led_ppfd_prediction",
    "ppfd_total_prediction",
    "dli_inc_prediction",
    "dli_cum_prediction",
    "led_energy_kwh_prediction",
    "led_cost_prediction",
    "opt_status_prediction",
    "opt_objective_prediction",
]

LOG_COLS_HEURISTIC = [
    "heuristic_ppfd_total_target",
    "led_ppfd_heuristic",
    "ppfd_total_heuristic",
    "dli_inc_heuristic",
    "dli_cum_heuristic",
    "led_energy_kwh_heuristic",
    "led_cost_heuristic",
]

LOG_COLS_BASELINE = [
    "led_ppfd_baseline",
    "ppfd_total_baseline",
    "dli_inc_baseline",
    "dli_cum_baseline",
    "led_energy_kwh_baseline",
    "led_cost_baseline",
]

def select_log_columns_for_csv(log_df: pd.DataFrame, control_mode_in: str) -> pd.DataFrame:
    """Return a compact, ordered view of log_df for CSV export."""
    base_mode, _sunrise_credit, _control_mode = _parse_control_mode(control_mode_in)
    cols: List[str] = []
    cols.extend(LOG_COLS_COMMON)
    # Always include baseline columns (baseline is always computed and helpful for comparison).
    cols.extend(LOG_COLS_BASELINE)
    if base_mode in ("rhc", "compare"):
        cols.extend(LOG_COLS_PREDICTION)
    if base_mode in ("heuristic", "compare"):
        cols.extend(LOG_COLS_HEURISTIC)

    seen = set()
    keep: List[str] = []
    for c in cols:
        if c in log_df.columns and c not in seen:
            keep.append(c)
            seen.add(c)
    return log_df.loc[:, keep]

# ----------------------------
# Main
# ----------------------------
def main() -> None:
    # Load model
    model_path = resolve_input_path(MODEL_PATH)
    print(f"[INFO] Markov model path resolved to: {model_path}")
    raw_obj, mk = load_markov_model(model_path)
    if PRINT_MODEL_STRUCTURE:
        print_model_structure(raw_obj)

    # PPFD input source (no file I/O):
    # Previously this script loaded PPFD from an input CSV.
    # That path is removed; we build a PPFD dataframe using read_ppfd_value()
    # after sim_start/sim_end are defined (see below).

    # Runtime inputs
    global TOU_PRICE_PER_KWH
    # Always default to *today* (local time) when running in sensor mode.
    _today = local_today_date()
    _today_str = _today.strftime("%Y-%m-%d")


    if not AUTO_USE_DEFAULTS:
        print("=== Runtime inputs (press Enter for defaults) ===")
        run_start_hhmm = prompt_with_default("Run start time (HH:MM, local time) [PPFD reading begins]", "06:00")
        photoperiod_start_hhmm = prompt_with_default("Photoperiod start time (HH:MM, local time) [LED control begins]", run_start_hhmm)
        photoperiod_hours = safe_float(prompt_with_default("Photoperiod duration (hours)", "16"), 16.0)
        dli_target = safe_float(prompt_with_default("DLI target (mol m^-2 day^-1)", "12.0"), 12.0)
        led_ppfd_max = safe_float(prompt_with_default("LED_PPFD_MAX (µmol m^-2 s^-1)", "300"), 300.0)
        ppfd_max_absorb = safe_float(prompt_with_default("PPFD_MAX_ABSORB (µmol m^-2 s^-1)", "500"), 500.0)

        # PPFD sensor module selection (ESP32 module number(s))
        # Provide one number (e.g., "2") or a comma-separated list (e.g., "1,2,3").
        try:
            _ppfd_default_str = ",".join(str(x) for x in PPFD_SENSOR_NUMS_DEFAULT)
        except Exception:
            _ppfd_default_str = str(PPFD_SENSOR_NUM_DEFAULT)

        try:
            ppfd_sensor_nums_in = prompt_with_default(
                "PPFD sensor module(s) (1..6, comma-separated for averaging)",
                _ppfd_default_str,
            )
            ppfd_sensor_nums = _normalize_ppfd_sensor_list(ppfd_sensor_nums_in)
        except Exception:
            ppfd_sensor_nums = list(PPFD_SENSOR_NUMS_DEFAULT)

        if len(ppfd_sensor_nums) == 0:
            print(f"[WARN] Invalid PPFD sensor list; using {PPFD_SENSOR_NUMS_DEFAULT}")
            ppfd_sensor_nums = list(PPFD_SENSOR_NUMS_DEFAULT)

        # Keep a single-sensor value too (backward compatible prints/logs)
        ppfd_sensor_num = int(ppfd_sensor_nums[0])


        # ----------------------------
        # LED module selection per mode
        # ----------------------------
        led_commands_enabled = prompt_yes_no("Enable publishing LED PWM commands over MQTT?", default_yes=LED_COMMANDS_ENABLED)
        led_topic_prefix = prompt_with_default("LED topic prefix (must match ESP32 LED firmware)", LED_TOPIC_PREFIX)

        def _prompt_led_module(label: str, default_val: str) -> str:
            s = prompt_with_default(f"{label} LED module topic (choose one of {', '.join(LED_ALLOWED_MODULES)})", default_val).strip()
            if s not in LED_ALLOWED_MODULES:
                print(f"[WARN] Invalid LED module '{s}'. Using default '{default_val}'.")
                return default_val
            return s

        led_module_prediction = _prompt_led_module("Prediction", LED_MODULE_PREDICTION)
        led_module_heuristic  = _prompt_led_module("Heuristic",  LED_MODULE_HEURISTIC)
        led_module_baseline   = _prompt_led_module("Baseline",   LED_MODULE_BASELINE)

        led_pwm_a = safe_float(prompt_with_default("LED PWM mapping a (pwm = a*led_ppfd + b)", str(LED_PWM_A)), LED_PWM_A)
        led_pwm_b = safe_float(prompt_with_default("LED PWM mapping b (pwm = a*led_ppfd + b)", str(LED_PWM_B)), LED_PWM_B)

        control_mode_in = prompt_with_default(
            "Controller mode (rhc|heuristic|baseline|compare; append _sunrise to credit sunrise->run_start sunlight DLI (if you start the script after sunrise))",
            "compare_sunrise",
        ).strip().lower()

        save_plots = prompt_yes_no("Save daily plots (PNG) to output folder?", default_yes=SAVE_PLOTS_DEFAULT)
        flat_price = safe_float(prompt_with_default("Electricity price ($/kWh)", str(ELECTRICITY_PRICE_PER_KWH_DEFAULT)), ELECTRICITY_PRICE_PER_KWH_DEFAULT)

        use_tou = prompt_yes_no("Use hourly time-of-use pricing list (24 values for hour 0..23)?", default_yes=False)
        TOU_PRICE_PER_KWH = None
        if use_tou:
            default_list = ",".join([f"{flat_price:.6g}"] * 24)
            s_list = prompt_with_default("Enter 24 hourly prices ($/kWh) for hours 0..23", default_list)
            try:
                TOU_PRICE_PER_KWH = parse_24_hourly_prices(s_list)
            except Exception as e:
                print(f"[WARN] Invalid TOU list: {e}. Falling back to flat price.")
                TOU_PRICE_PER_KWH = None

        efficacy = safe_float(prompt_with_default("LED efficacy (µmol/J)", str(LED_EFFICACY_UMOL_PER_J_DEFAULT)), LED_EFFICACY_UMOL_PER_J_DEFAULT)
        # No PPFD CSV is loaded anymore, so we can't infer date bounds from a file.
        min_date = _today_str
        max_date = _today_str
        sim_start = prompt_with_default("Simulation start date (YYYY-MM-DD)", min_date)
        sim_end = prompt_with_default("Simulation end date (YYYY-MM-DD)", max_date)

    else:
        # ===== Runtime inputs (hard-coded defaults; no prompts) =====
        run_start_hhmm = "04:30"
        photoperiod_start_hhmm = "04:30"  # e.g., set to "11:00" to start LEDs later
        photoperiod_hours = 16.0
        dli_target = 18.0
        led_ppfd_max = 261.29   ## 291.29
        ppfd_max_absorb = 500.0

        # Choose which PPFD module(s) to request from (1..6). If multiple, their average is used.
        ppfd_sensor_nums = list(PPFD_SENSOR_NUMS_DEFAULT)
        ppfd_sensor_num = int(ppfd_sensor_nums[0]) if len(ppfd_sensor_nums) else int(PPFD_SENSOR_NUM_DEFAULT)

        # Allowed: "rhc", "heuristic", "baseline", "compare", each optionally suffixed with "_sunrise"

        # LED per-mode modules (edit constants at top to change)
        led_commands_enabled = LED_COMMANDS_ENABLED
        led_topic_prefix = LED_TOPIC_PREFIX
        led_module_prediction = LED_MODULE_PREDICTION
        led_module_heuristic  = LED_MODULE_HEURISTIC
        led_module_baseline   = LED_MODULE_BASELINE
        led_pwm_a = LED_PWM_A
        led_pwm_b = LED_PWM_B

        control_mode_in = "compare_sunrise"

        save_plots = SAVE_PLOTS_DEFAULT
        flat_price = ELECTRICITY_PRICE_PER_KWH_DEFAULT

        # ---- TOU enabled by default ----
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

        # Default range (small for quick runs; change if you want)
        sim_start = _today_str
        sim_end = _today_str

    # Report pricing mode
    if TOU_PRICE_PER_KWH is not None:
        print("[INFO] TOU pricing ACTIVE. Hourly $/kWh (0..23):")
        print("       " + ", ".join([f"{v:.4g}" for v in TOU_PRICE_PER_KWH]))
        print(f"[INFO] TOU min={min(TOU_PRICE_PER_KWH):.4g}, max={max(TOU_PRICE_PER_KWH):.4g}")
    else:
        print(f"[INFO] Flat electricity price ACTIVE: {flat_price:.4g} $/kWh")

    cfg = RunConfig(
        run_start_hhmm=run_start_hhmm,
        photoperiod_start_hhmm=photoperiod_start_hhmm,
        photoperiod_hours=float(photoperiod_hours),
        dli_target=float(dli_target),
        led_ppfd_max=float(led_ppfd_max),
        ppfd_max_absorb=float(ppfd_max_absorb),
        control_mode_in=str(control_mode_in),
        save_plots=bool(save_plots),
        flat_price=float(flat_price),
        efficacy=float(efficacy),
        sim_start=str(sim_start),
        sim_end=str(sim_end),
        tou_prices=TOU_PRICE_PER_KWH,
        ppfd_sensor_num=int(ppfd_sensor_num),
        ppfd_sensor_nums=list(ppfd_sensor_nums) if 'ppfd_sensor_nums' in locals() else list(PPFD_SENSOR_NUMS_DEFAULT),
        use_live_ppfd_sensor=bool(USE_LIVE_PPFD_SENSOR),
        skip_sleep_for_test=is_test_mode(),
        realtime_sleep=bool(REALTIME_SLEEP_ENABLED),
        realtime_step_seconds=float(CONTROL_STEP_MIN) * 60.0,
        # LED publishing settings
        led_commands_enabled=bool(led_commands_enabled),
        led_broker_host=str(LED_MQTT_BROKER_HOST),
        led_broker_port=int(LED_MQTT_BROKER_PORT),
        led_qos=int(LED_MQTT_QOS),
        led_topic_prefix=str(led_topic_prefix),
        led_module_prediction=str(led_module_prediction),
        led_module_heuristic=str(led_module_heuristic),
        led_module_baseline=str(led_module_baseline),
        led_pwm_a=float(led_pwm_a),
        led_pwm_b=float(led_pwm_b),
        led_publish_retain=bool(LED_PUBLISH_RETAIN),
        led_publish_deadband_percent=float(LED_PUBLISH_DEADBAND_PERCENT),
        led_publish_verbose=bool(LED_PUBLISH_VERBOSE),

    )


    # Output directories are created PER DAY:
    #   <YYYY-MM-DD>/ (or _v2, _v3 if it already exists)


    sim_start_dt = pd.to_datetime(cfg.sim_start).date()
    sim_end_dt = pd.to_datetime(cfg.sim_end).date()
    all_days = pd.date_range(sim_start_dt, sim_end_dt, freq="D")
    print(f"\nSimulating {len(all_days)} day(s): {all_days[0].date()} -> {all_days[-1].date()}")

    written_dirs: List[str] = []

    run_sh, run_sm = parse_hhmm(cfg.run_start_hhmm)
    ph_sh, ph_sm = parse_hhmm(cfg.photoperiod_start_hhmm)

    for day in all_days:
        day_ts = pd.Timestamp(day)

        # Per-day output folder: <YYYY-MM-DD>/ (or _v2, _v3 if it already exists)
        day_folder_base = Path(f"{day_ts.strftime('%Y-%m-%d')}")
        out_dir = make_versioned_dir(day_folder_base)
        logs_dir = out_dir
        plots_dir = out_dir
        ensure_dir(logs_dir)
        ensure_dir(plots_dir)

        # Capture ALL prints for this day to a run log file in the same folder.
        ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stdout_log_path = out_dir / f"run_output_{ts_tag}.log"

        with redirect_stdout_and_stderr_to_log(stdout_log_path):
            sns = getattr(cfg, "ppfd_sensor_nums", None) or [int(getattr(cfg, "ppfd_sensor_num", PPFD_SENSOR_NUM_DEFAULT))]
            if len(sns) > 1:
                print("[INFO] PPFD sensors (averaged): %s" % (sns,))
            else:
                print("[INFO] PPFD sensor module: %d" % int(sns[0]))
            print(f"[INFO] MQTT broker: {MQTT_BROKER_HOST}:{MQTT_BROKER_PORT} (qos={MQTT_QOS}, timeout={MQTT_PPFD_REPLY_TIMEOUT_SEC:g}s)")

            if bool(getattr(cfg, "led_commands_enabled", False)):
                print("[INFO] LED publishing ENABLED.")
                print(f"[INFO] LED broker: {getattr(cfg,'led_broker_host',LED_MQTT_BROKER_HOST)}:{getattr(cfg,'led_broker_port',LED_MQTT_BROKER_PORT)} (qos={getattr(cfg,'led_qos',LED_MQTT_QOS)})")
                print(f"[INFO] LED topic prefix: '{getattr(cfg,'led_topic_prefix',LED_TOPIC_PREFIX)}'")
                print(f"[INFO] LED modules: prediction->{getattr(cfg,'led_module_prediction',LED_MODULE_PREDICTION)}, heuristic->{getattr(cfg,'led_module_heuristic',LED_MODULE_HEURISTIC)}, baseline->{getattr(cfg,'led_module_baseline',LED_MODULE_BASELINE)}")
                print(f"[INFO] LED PWM mapping: pwm = a*led_ppfd + b, a={getattr(cfg,'led_pwm_a',LED_PWM_A):g}, b={getattr(cfg,'led_pwm_b',LED_PWM_B):g}")
            else:
                print("[INFO] LED publishing DISABLED (set LED_COMMANDS_ENABLED=True to enable).")
            print(f"[INFO] stdout/stderr tee -> {stdout_log_path}")

            # Data source:
            # - Live mode: PPFD is read inside simulate_one_day() (one MQTT request per control step).
            # - Offline mode: pre-build a dataframe by requesting PPFD on the 5-min grid.
            day_str = day_ts.strftime("%Y-%m-%d")
            if bool(getattr(cfg, "use_live_ppfd_sensor", False)):
                df_day = pd.DataFrame({"ppfd_sun_real": pd.Series([], dtype=float)})
            else:
                sns = getattr(cfg, "ppfd_sensor_nums", None) or [int(getattr(cfg, "ppfd_sensor_num", PPFD_SENSOR_NUM_DEFAULT))]
                df_day = build_ppfd_dataframe_from_sensors(day_str, day_str, sensor_nums=sns)
            try:
                log_df, summary = simulate_one_day(df=df_day, mk=mk, day=day_ts, cfg=cfg)
            except Exception as e:
                print(f"[WARN] Day {day_ts.date()} failed: {type(e).__name__}: {e}")
                continue

            # Save daily log
            base_mode, sunrise_credit, control_mode = _parse_control_mode(cfg.control_mode_in)
            fname = f"log_{day_ts.strftime('%Y%m%d')}_run{run_sh:02d}{run_sm:02d}_photo{ph_sh:02d}{ph_sm:02d}_dur{cfg.photoperiod_hours:g}h_{control_mode}.csv"
            log_path = logs_dir / fname
            log_df_csv = select_log_columns_for_csv(log_df, cfg.control_mode_in)
            log_df_csv.to_csv(log_path, index=False, float_format="%.6g")
            summary["log_file"] = str(log_path)

            # Save plots
            plot_files: List[str] = []
            if cfg.save_plots:
                try:
                    plot_stem = Path(fname).stem
                    plot_files = save_daily_plots(log_df, plots_dir, plot_stem)
                except Exception as e:
                    print(f"[WARN] Plot failed for {day_ts.date()}: {type(e).__name__}: {e}")
                    plot_files = []
            summary["plot_files"] = ";".join(plot_files) if plot_files else ""

            # Save daily summary (single-row CSV inside the day's folder)
            summary["stdout_log_file"] = str(stdout_log_path)
            sns = getattr(cfg, "ppfd_sensor_nums", None) or [int(getattr(cfg, "ppfd_sensor_num", PPFD_SENSOR_NUM_DEFAULT))]
            summary["ppfd_sensor_num"] = int(sns[0])
            summary["ppfd_sensor_nums"] = ",".join(str(int(x)) for x in sns)
            _day_summary_df = pd.DataFrame([summary])
            _day_summary_path = out_dir / "daily_summary.csv"
            _day_summary_df.to_csv(_day_summary_path, index=False)

            written_dirs.append(str(out_dir))
            print(f"[INFO] Saved {day_ts.date()} outputs -> {out_dir}")


    print("\nDone.")
    if written_dirs:
        print("Outputs written to:")
        for d in written_dirs:
            print(f"- {d}")
    else:
        print("[WARN] No outputs were written (all days failed).")
        




if __name__ == "__main__":
    main()
