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
  - AREC_nsrdb_goesconus_5min_2024.csv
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
NSRDB_CSV_PATH = "AREC_nsrdb_goesconus_5min_2024.csv"

# Local timezone used for "today" runs
LOCAL_TIMEZONE = "America/New_York"

OUTPUT_DIR = "outputs_markov_led_prediction"  # (legacy; no longer used as a single root)
LOGS_SUBDIR = "daily_logs"
PLOTS_SUBDIR = "daily_plots"
SAVE_PLOTS_DEFAULT = True

CONTROL_STEP_MIN = 5
DT_SECONDS = CONTROL_STEP_MIN * 60

# If True, sleep DT_SECONDS each control step (useful when swapping CSV with real sensors)
ENABLE_REALTIME_SLEEP_DEFAULT = False

# If sunrise/sunset are not present in the pickle, infer them from CSV GHI using this threshold (W/m^2)
GHI_DAYLIGHT_THRESHOLD = 10.0

# Electricity model defaults:
ELECTRICITY_PRICE_PER_KWH_DEFAULT = 0.12  # $/kWh (flat default)
LED_EFFICACY_UMOL_PER_J_DEFAULT = 2.5     # µmol/J (approx; adjust to your fixtures)

# Optional: Time-of-use (TOU) pricing list (24 values for hour 0..23). If None, uses flat price.
TOU_PRICE_PER_KWH: Optional[List[float]] = None

# ----------------------------
# PPFD sensor selection (MQTT request/reply)
# ----------------------------
# You have 6 PPFD modules. Choose which one this controller reads (1..6).
PPFD_SENSOR_MODULE_DEFAULT = 1

# Local broker defaults (typically Mosquitto on your Raspberry Pi)
PPFD_MQTT_HOST_DEFAULT = "127.0.0.1"
PPFD_MQTT_PORT_DEFAULT = 1883
PPFD_MQTT_QOS_DEFAULT = 0

# Request/reply timing
PPFD_REPLY_TIMEOUT_S_DEFAULT = 2.0    # seconds to wait for a reply each attempt
PPFD_RETRY_WAIT_S = 7.0              # if no PPFD, wait this long and retry once


# ----------------------------
# Utility helpers
# ----------------------------
def resolve_input_path(p: str) -> str:
    """Resolve input file paths robustly."""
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


# Globals (configured in main() runtime inputs)
PPFD_SENSOR_MODULE = PPFD_SENSOR_MODULE_DEFAULT
PPFD_MQTT_HOST = PPFD_MQTT_HOST_DEFAULT
PPFD_MQTT_PORT = PPFD_MQTT_PORT_DEFAULT
PPFD_MQTT_QOS = PPFD_MQTT_QOS_DEFAULT
PPFD_REPLY_TIMEOUT_S = PPFD_REPLY_TIMEOUT_S_DEFAULT

_PPFD_CLIENT: Optional[PPFDOnDemandMQTT] = None
_LAST_GOOD_PPFD: Optional[float] = None


def _get_ppfd_client() -> PPFDOnDemandMQTT:
    global _PPFD_CLIENT
    if _PPFD_CLIENT is None:
        _PPFD_CLIENT = PPFDOnDemandMQTT(
            host=str(PPFD_MQTT_HOST),
            port=int(PPFD_MQTT_PORT),
            module=int(PPFD_SENSOR_MODULE),
            qos=int(PPFD_MQTT_QOS),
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
    """Read current PPFD from the selected ESP32 module via MQTT.

    Robustness:
      - If no valid PPFD is received, wait PPFD_RETRY_WAIT_S and retry once.
      - If still no PPFD, fall back to the last good PPFD (if available), else NaN.
    """
    global _LAST_GOOD_PPFD

    client = _get_ppfd_client()

    val = client.request_ppfd(timeout_s=float(PPFD_REPLY_TIMEOUT_S))
    if val is None or (not np.isfinite(val)):
        # Retry once after waiting
        time.sleep(float(PPFD_RETRY_WAIT_S))
        val = client.request_ppfd(timeout_s=float(PPFD_REPLY_TIMEOUT_S))

    if val is None or (not np.isfinite(val)):
        # Fallback
        fallback = _LAST_GOOD_PPFD
        if fallback is not None and np.isfinite(fallback):
            if ts is not None:
                print(f"[PPFD] {ts} -> (no reply; using last={fallback:.3f})")
            else:
                print(f"[PPFD] (no reply; using last={fallback:.3f})")
            return float(fallback)
        if ts is not None:
            print(f"[PPFD] {ts} -> (no reply; returning NaN)")
        else:
            print("[PPFD] (no reply; returning NaN)")
        return float("nan")

    val = float(val)
    _LAST_GOOD_PPFD = val
    if ts is not None:
        print(f"[PPFD] {ts} -> {val:.3f}")
    else:
        print(f"[PPFD] {val:.3f}")
    return val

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


def load_markov_model(path: str) -> Tuple[Any, MarkovModel]:
    """
    Load Markov model pickle.

    Supports both:
      - dict-based pickles (older format): {"ppfd_per_wm2", "n_bins", "n_zones", "model": {...}}
      - tuple/list wrappers (newer format): e.g., (something, dict_or_model, ...)
    """
    _patch_numpy_private_modules_for_pickle()
    with open(path, "rb") as f:
        obj_raw = pickle.load(f)

    # --- Try to locate the "model" dict (edges/rep/probs) anywhere in the object ---
    # 1) legacy: obj_raw is dict with 'model' dict
    if isinstance(obj_raw, dict) and isinstance(obj_raw.get("model", None), dict):
        obj_container = obj_raw
        mm = obj_container["model"]
    else:
        # 2) nested container: find dict with 'model' key
        obj_container = _find_first_dict_with_keys(obj_raw, ("model",), max_depth=5)
        if obj_container is not None and isinstance(obj_container.get("model", None), dict):
            mm = obj_container["model"]
        else:
            # 3) sometimes the model dict is itself stored without 'model' wrapper
            mm = _find_first_dict_with_keys(obj_raw, ("edges", "rep", "probs"), max_depth=5)
            if mm is None:
                raise TypeError(
                    "Could not locate a Markov model dict with keys ('edges','rep','probs') in ppfd_markov_model.pkl. "
                    f"Top-level preview: {_preview_obj(obj_raw, depth=2)}"
                )
            obj_container = {"model": mm}

    if not isinstance(mm, dict):
        raise TypeError(
            "Expected Markov model container to be a dict, got "
            f"{type(mm)}. Preview: {_preview_obj(obj_raw, depth=2)}"
        )

    # --- Extract core arrays ---
    try:
        edges = np.array(mm["edges"], dtype=float)
        rep = np.array(mm["rep"], dtype=float)
        probs = mm["probs"]
    except Exception as e:
        raise TypeError(
            "Markov model dict missing required fields. Need 'edges','rep','probs'. "
            f"Preview: {_preview_obj(mm, depth=2)}"
        ) from e

    if not isinstance(probs, dict) or not probs:
        raise TypeError(
            f"Expected model['probs'] to be a non-empty dict, got {type(probs)}. "
            f"Preview: {_preview_obj(mm, depth=2)}"
        )

    # --- Pull metadata (robustly) ---
    # conversion factor is critical for GHI->PPFD, use several possible field names; fallback 2.02
    ppfd_per_wm2 = _find_first_number(
        obj_raw,
        ("ppfd_per_wm2", "ghi_to_ppfd", "GHI_TO_PPFD", "ppfd_per_wm2_factor", "conversion", "conv"),
        max_depth=6,
    )
    if ppfd_per_wm2 is None:
        ppfd_per_wm2 = 2.02

    n_bins = _find_first_int(obj_raw, ("n_bins", "nbins"), max_depth=6)
    if n_bins is None:
        n_bins = int(len(rep))

    # daylight zones (expected 4); try multiple names; fallback 4
    n_zones = _find_first_int(obj_raw, ("n_zones", "n_daylight_zones", "daylight_zones", "zones"), max_depth=6)
    if n_zones is None:
        n_zones = 4

    # --- Sunrise/sunset optional table ---
    sunrise_by_doy = None
    sunset_by_doy = None
    st = None

    # try to find a dict containing 'sun_table' or a DataFrame itself
    if isinstance(obj_container, dict):
        st = obj_container.get("sun_table", None)
    if st is None:
        if isinstance(obj_raw, dict):
            st = obj_raw.get("sun_table", None)

    # if not found, search recursively
    if st is None:
        hit = _find_first_dict_with_keys(obj_raw, ("sun_table",), max_depth=6)
        if hit is not None:
            st = hit.get("sun_table", None)

    if isinstance(st, pd.DataFrame) and set(["doy", "sunrise_min", "sunset_min"]).issubset(st.columns):
        sunrise_by_doy = np.full(367, np.nan, dtype=float)
        sunset_by_doy = np.full(367, np.nan, dtype=float)
        for _, r in st[["doy", "sunrise_min", "sunset_min"]].iterrows():
            doy = int(r["doy"])
            if 1 <= doy <= 366:
                sunrise_by_doy[doy] = float(r["sunrise_min"])
                sunset_by_doy[doy] = float(r["sunset_min"])

    mk = MarkovModel(
        ppfd_per_wm2=float(ppfd_per_wm2),
        n_bins=int(n_bins),
        n_daylight_zones=int(n_zones),
        edges=edges,
        rep=rep,
        probs=probs,
        sunrise_by_doy_min=sunrise_by_doy,
        sunset_by_doy_min=sunset_by_doy,
    )
    return obj_raw, mk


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


def infer_sunrise_sunset_by_doy(df_ghi: pd.DataFrame, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    sunrise = np.full(367, np.nan, dtype=float)
    sunset = np.full(367, np.nan, dtype=float)
    for day, g in df_ghi["GHI"].groupby(df_ghi.index.date):
        doy = pd.Timestamp(day).dayofyear
        mask = g.values > threshold
        if not mask.any():
            continue
        idx = g.index
        sunrise_ts = idx[np.argmax(mask)]
        sunset_ts = idx[len(mask) - 1 - np.argmax(mask[::-1])]
        sunrise[doy] = sunrise_ts.hour * 60 + sunrise_ts.minute
        sunset[doy] = sunset_ts.hour * 60 + sunset_ts.minute
    return sunrise, sunset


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
    Estimate DLI accumulated from sunrise up to start_dt.

    NOTE: After removing file-based PPFD, we don't have historical sunlight samples here.
    This function uses `read_ppfd_value(...)` as a placeholder for each 5-min step.
    In a real deployment, replace this with buffered/logged PPFD history (or disable
    `sunrise_credit`).
    """
    _ = df_ppfd  # kept for backward compatibility

    doy = int(day.dayofyear)
    if mk.sunrise_by_doy_min is None or mk.sunset_by_doy_min is None:
        return 0.0, pd.NaT
    sunrise_min = mk.sunrise_by_doy_min[doy]
    if not np.isfinite(sunrise_min):
        return 0.0, pd.NaT

    sunrise_ts = pd.Timestamp(year=day.year, month=day.month, day=day.day) + pd.Timedelta(minutes=float(sunrise_min))

    if sunrise_ts >= start_dt:
        return 0.0, sunrise_ts

    idx = pd.date_range(sunrise_ts, start_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN), freq=f"{CONTROL_STEP_MIN}min")
    if len(idx) == 0:
        return 0.0, sunrise_ts

    sun_vals: List[float] = []
    for t in idx:
        sun_now = float(read_ppfd_value(t))
        sun_vals.append(min(sun_now, float(ppfd_max_absorb)))

    dli = float(np.sum(sun_vals) * DT_SECONDS / 1e6)
    return dli, sunrise_ts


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
) -> List[str]:
    """
    Two-subplot figure:
      (1) PPFD: measured sun, predicted sun, LED(alpha=0), LED(alpha=alpha_other), cap
      (2) DLI : cumulative DLI for both alpha tracks + target line
    """
    ensure_dir(plots_dir)
    out_files: List[str] = []

    ts = pd.to_datetime(log_df["timestamp"])
    cap = float(log_df["ppfd_max_absorb"].iloc[0])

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
    csv_path = resolve_input_path(NSRDB_CSV_PATH)

    raw_obj, mk = load_markov_model(model_path)
    print_model_structure(raw_obj)

    df = load_nsrdb_5min(csv_path)

    # Default simulation date is TODAY (local timezone)
    today = get_today_local_date()
    today_str = today.isoformat()

    # Sunrise/sunset inference if missing
    if mk.sunrise_by_doy_min is None or mk.sunset_by_doy_min is None:
        print("[WARN] sun_table missing in pickle; inferring sunrise/sunset from CSV GHI threshold.")
        sunrise, sunset = infer_sunrise_sunset_by_doy(df, threshold=GHI_DAYLIGHT_THRESHOLD)
        mk.sunrise_by_doy_min = sunrise
        mk.sunset_by_doy_min = sunset

    # ----------------------------
    # Runtime inputs
    # ----------------------------
    global TOU_PRICE_PER_KWH, PPFD_MQTT_HOST, PPFD_MQTT_PORT, PPFD_MQTT_QOS, PPFD_SENSOR_MODULE, PPFD_REPLY_TIMEOUT_S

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
            "Real-time mode: sleep 5 minutes between steps? (Disable for fast CSV simulation)",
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
        PPFD_SENSOR_MODULE = int(safe_float(prompt_with_default("PPFD module number to read (1..6)", str(PPFD_SENSOR_MODULE_DEFAULT)), float(PPFD_SENSOR_MODULE_DEFAULT)))
        PPFD_REPLY_TIMEOUT_S = float(safe_float(prompt_with_default("PPFD reply timeout (seconds)", str(PPFD_REPLY_TIMEOUT_S_DEFAULT)), PPFD_REPLY_TIMEOUT_S_DEFAULT))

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

        min_date = df.index.min().date().isoformat()
        max_date = df.index.max().date().isoformat()
        sim_start = prompt_with_default("Simulation start date (YYYY-MM-DD)", today_str)
        sim_end = prompt_with_default("Simulation end date (YYYY-MM-DD)", today_str)
    else:
        # ===== Runtime inputs (hard-coded defaults; no prompts) =====
        # Script can start earlier than photoperiod start to accumulate "sunlight credit"
        run_start_hhmm = "04:30"
        start_hhmm = "11:30"  # photoperiod start
        credit_prestart = True
        enable_realtime_sleep = ENABLE_REALTIME_SLEEP_DEFAULT
        photoperiod_hours = 16.0
        dli_target = 17.0
        led_ppfd_max = 300.0
        ppfd_max_absorb = 500.0

        # Compare alpha=0.0 vs alpha_other
        alpha_other = 0.2
        sunrise_credit = False

        save_plots = SAVE_PLOTS_DEFAULT

        flat_price = ELECTRICITY_PRICE_PER_KWH_DEFAULT
        TOU_PRICE_PER_KWH = None  # set to a 24-list to enable TOU

        efficacy = LED_EFFICACY_UMOL_PER_J_DEFAULT

        sim_start = today_str
        sim_end = today_str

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
        end_dt = start_dt + pd.Timedelta(hours=float(photoperiod_hours))

        # If user configured a script start AFTER photoperiod start, clamp to photoperiod start
        if run_start_dt > start_dt:
            run_start_dt = start_dt

        # Simulate/read from run_start_dt through the end of photoperiod
        idx = pd.date_range(run_start_dt, end_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN), freq=f"{CONTROL_STEP_MIN}min")
        if len(idx) == 0:
            continue

        w = df.reindex(idx)
        if w["GHI"].isna().any():
            w["GHI"] = w["GHI"].interpolate(limit_direction="both").fillna(0.0)

        ts_full = list(w.index)
        H = len(ts_full)

        dli_initial_from_sunrise = 0.0
        sunrise_ts = pd.NaT
        if sunrise_credit:
            try:
                dli_initial_from_sunrise, sunrise_ts = compute_dli_from_sunrise_to_start(
                    df_ppfd=df,
                    mk=mk,
                    day=day,
                    start_dt=run_start_dt,
                    ppfd_max_absorb=float(ppfd_max_absorb),
                )
            except Exception as e:
                print(f"[WARN] Failed to compute sunrise-credit DLI for {day.date()}: {e}")
                dli_initial_from_sunrise = 0.0
                sunrise_ts = pd.NaT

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
            ppfd_sun_real = float(read_ppfd_value(t))
            zone_code = int(zone_codes[i])

            photoperiod_active = (t >= start_dt)
            prestart_phase = not photoperiod_active
            if photoperiod_active and (not np.isfinite(dli_at_photoperiod_start_a0)):
                # DLI credited up to (but not including) the current step's interval
                dli_at_photoperiod_start_a0 = float(dli_cum_a0)
                dli_at_photoperiod_start_ax = float(dli_cum_ax)

            # one-step-ahead predicted sun for this step (from prior forecast)
            ppfd_sun_pred_for_step = float(forecast_store.get(t, np.nan))
            if not np.isfinite(ppfd_sun_pred_for_step):
                # for the very first step of the day, no prior forecast exists
                ppfd_sun_pred_for_step = ppfd_sun_real

            # Remaining horizon
            ts_rem = ts_full[i:]
            P_seq_rem = P_seq_full[i:]  # length = len(ts_rem)-1

            # Markov expected forecast; out[0] is NaN; use real sun now
            start_bin = mk.ppfd_to_bin(ppfd_sun_real)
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

            rows.append({
                # Time + context
                "timestamp": t,
                "zone": zone_code,  # -1 night, 0..3 daylight segments
                "photoperiod_active": bool(photoperiod_active),
                "sunrise_credit": bool(sunrise_credit),
                "dli_initial_from_sunrise": float(dli_initial_from_sunrise),

                # Sun signals
                "ghi": float(w.loc[t, "GHI"]),
                "ppfd_sun_real": ppfd_sun_real,
                "ppfd_sun_predicted": ppfd_sun_pred_for_step,

                # Constraints / price
                "ppfd_max_absorb": float(ppfd_max_absorb),
                "led_ppfd_max": float(led_ppfd_max),
                "cap_remaining": float(cap_remaining),
                "electricity_price_per_kwh": float(p_kwh),

                # Alpha=0.0 track
                "alpha0": 0.0,
                "led_ppfd_alpha0": float(led_cmd_a0),
                "ppfd_total_alpha0": float(ppfd_total_a0),
                "dli_inc_alpha0": float(dli_inc_a0),
                "dli_cum_alpha0": float(dli_cum_a0),
                "led_energy_kwh_step_alpha0": float(e_kwh_a0),
                "led_cost_step_alpha0": float(c_cost_a0),
                "opt_status_alpha0": str(opt0.status),
                "opt_objective_alpha0": float(opt0.objective),
                "opt_required_led_mol_alpha0": float(opt0.required_led_mol),
                "opt_achievable_led_mol_alpha0": float(opt0.achievable_led_mol),
                "opt_dli_slack_mol_alpha0": float(opt0.dli_slack_mol),
                "opt_notes_alpha0": str(opt0.notes),

                # Alpha=alpha_other track (NaN if alpha_other==0)
                "alpha_other": float(alpha_other),
                "led_ppfd_alpha_other": float(led_cmd_ax) if np.isfinite(led_cmd_ax) else np.nan,
                "ppfd_total_alpha_other": float(ppfd_total_ax) if np.isfinite(ppfd_total_ax) else np.nan,
                "dli_inc_alpha_other": float(dli_inc_ax) if np.isfinite(dli_inc_ax) else np.nan,
                "dli_cum_alpha_other": float(dli_cum_ax) if np.isfinite(dli_cum_ax) else np.nan,
                "led_energy_kwh_step_alpha_other": float(e_kwh_ax) if np.isfinite(e_kwh_ax) else np.nan,
                "led_cost_step_alpha_other": float(c_cost_ax) if np.isfinite(c_cost_ax) else np.nan,
                "opt_status_alpha_other": str(opt_status_ax),
                "opt_objective_alpha_other": float(opt_obj_ax) if np.isfinite(opt_obj_ax) else np.nan,
                "opt_required_led_mol_alpha_other": float(opt_req_ax) if np.isfinite(opt_req_ax) else np.nan,
                "opt_achievable_led_mol_alpha_other": float(opt_ach_ax) if np.isfinite(opt_ach_ax) else np.nan,
                "opt_dli_slack_mol_alpha_other": float(opt_slack_ax) if np.isfinite(opt_slack_ax) else np.nan,
                "opt_notes_alpha_other": str(opt_notes_ax),
            })

            # In real deployments you can enable a true 5-minute step by sleeping here.
            if enable_realtime_sleep:
                time.sleep(DT_SECONDS)

        log_df = pd.DataFrame(rows)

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
                plot_files = save_daily_plots(log_df, plots_dir, plot_stem, float(dli_target), float(alpha_other))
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


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
