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
  - It uses read_ppfd_value() as a placeholder (currently returns 50.0).
"""

from __future__ import annotations

import os
import sys
import pickle
import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import pandas as pd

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
NSRDB_CSV_PATH = "AREC_nsrdb_goesconus_5min_2024.csv"  # legacy (not used in placeholder sensor mode)

# Outputs are written to a per-day folder: "<YYYY-MM-DD>[_vN]/"
OUTPUT_DIR = None  # kept for backward compatibility; no longer used
LOGS_SUBDIR = "daily_logs"
PLOTS_SUBDIR = "daily_plots"
SAVE_PLOTS_DEFAULT = True

CONTROL_STEP_MIN = 5
DT_SECONDS = CONTROL_STEP_MIN * 60

# If sunrise/sunset missing in the pickle, infer from CSV GHI threshold (W/m^2)
GHI_DAYLIGHT_THRESHOLD = 10.0

# Electricity model defaults:
ELECTRICITY_PRICE_PER_KWH_DEFAULT = 0.12  # $/kWh (flat fallback)
LED_EFFICACY_UMOL_PER_J_DEFAULT = 2.5     # µmol/J (adjust to your fixtures)

# Optional: Time-of-use hourly pricing list (length 24). If set, used by price_per_kwh().
TOU_PRICE_PER_KWH: Optional[List[float]] = None


# ----------------------------
# Small utilities
# ----------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)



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
    """Resolve input file paths robustly."""
    cand = [Path(p), Path(__file__).resolve().parent / p, Path("/mnt/data") / p]
    for c in cand:
        if c.exists():
            return str(c)
    return p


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
# PPFD input (placeholder; no file I/O)
# ----------------------------
def read_ppfd_value(*, sensor_num: int = 1) -> float:
    """
    Placeholder for a real PPFD sensor read.

    Replace the body of this function with your real sensor call (MQTT request,
    serial read, ADC read, etc.). For now it always returns 50.
    """
    _ = sensor_num  # reserved for future multi-sensor support
    return 50.0


def build_ppfd_dataframe_from_sensor(sim_start: str, sim_end: str, *, sensor_num: int = 1) -> pd.DataFrame:
    """
    Build a 5-minute dataframe with a single column 'ppfd_sun_real' by calling
    read_ppfd_value() at each step.

    This replaces the previous workflow that read PPFD from an input CSV file.
    """
    start_date = pd.to_datetime(sim_start).normalize()
    end_date = pd.to_datetime(sim_end).normalize()

    start_ts = start_date
    end_ts = end_date + pd.Timedelta(days=1) - pd.Timedelta(minutes=CONTROL_STEP_MIN)

    idx = pd.date_range(start_ts, end_ts, freq=f"{CONTROL_STEP_MIN}min")
    vals = np.array([read_ppfd_value(sensor_num=sensor_num) for _ in range(len(idx))], dtype=float)
    return pd.DataFrame({"ppfd_sun_real": vals}, index=idx)


# ----------------------------
# Electricity model
# ----------------------------
def price_per_kwh(ts: pd.Timestamp, flat_price: float) -> float:
    """Electricity price in $/kWh (TOU if available, else flat)."""
    global TOU_PRICE_PER_KWH
    if TOU_PRICE_PER_KWH is not None:
        return float(TOU_PRICE_PER_KWH[int(ts.hour) % 24])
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
# NSRDB parsing & sunrise/sunset fallback
# ----------------------------
def load_nsrdb_5min(path: str) -> pd.DataFrame:
    """
    NSRDB GOES-CONUS 5-min CSV format:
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

    ts = pd.to_datetime(
        dict(year=df["Year"], month=df["Month"], day=df["Day"], hour=df["Hour"], minute=df["Minute"]),
        errors="coerce",
    )
    df = df.assign(timestamp=ts).dropna(subset=["timestamp"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")

    df["GHI"] = pd.to_numeric(df["GHI"], errors="coerce").fillna(0.0)

    # Strict 5-min grid
    full_index = pd.date_range(df.index.min(), df.index.max(), freq=f"{CONTROL_STEP_MIN}min")
    if not df.index.equals(full_index):
        df = df.reindex(full_index)
        df["GHI"] = df["GHI"].interpolate(limit_direction="both").fillna(0.0)

    return df[["GHI"]]


def infer_sunrise_sunset_by_doy(df_ghi: pd.DataFrame, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """Infer sunrise/sunset minutes-by-DOY from GHI > threshold."""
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
    notes: str


def solve_min_cost_led_plan_cvxpy(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,  # length H, includes current step as real
    dli_so_far_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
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
        # objective value (for reporting)
        energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
        c = np.array([price_per_kwh(ts, float(flat_price_per_kwh)) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)
        obj_val = float(np.sum(c * led_plan))
        return OptResult("infeasible", obj_val, led_plan, required_led_mol, achievable_led_mol, slack, "LED saturated; expected shortfall remains.")

    # Cost coefficient: $ for 1 PPFD applied for ONE control step
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
    c = np.array([price_per_kwh(ts, float(flat_price_per_kwh)) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)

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
        notes = f"CVXPY failed (status={prob.status})."
        if last_err is not None:
            notes += f" Last error: {type(last_err).__name__}: {last_err}"
        notes += " Using saturated u_max fallback."
        return OptResult("solver_failed", obj_val, led_plan, required_led_mol, achievable_led_mol, slack, notes)

    led_plan = np.asarray(x.value, dtype=float).reshape(-1)
    led_plan = np.clip(led_plan, 0.0, u_max)

    delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
    expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
    slack = float(expected_end_dli - float(dli_target_mol))
    obj_val = float(np.sum(c * led_plan))

    return OptResult("optimal", obj_val, led_plan, required_led_mol, achievable_led_mol, slack, "CVXPY (min-cost).")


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
    prices = np.array([price_per_kwh(ts, float(flat_price_per_kwh)) for ts in ts_full], dtype=float)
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

    # Optional real-time stepping (lets you add a true sleep between reads later)
    realtime_sleep: bool = False
    realtime_step_seconds: float = float(CONTROL_STEP_MIN) * 60.0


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
    if w["ppfd_sun_real"].isna().any():
        w["ppfd_sun_real"] = w["ppfd_sun_real"].interpolate(limit_direction="both").fillna(0.0)

    ts_full = list(w.index)
    H = len(ts_full)
    sun_real = w["ppfd_sun_real"].to_numpy(dtype=float)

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

    # Baseline (offline perfect-knowledge) computed ONLY over the photoperiod window.
    # Pre-photoperiod (run_start -> photoperiod_start) is always LED=0 for all modes.
    ppfd_pre = np.minimum(sun_real[:photoperiod_start_i], float(cfg.ppfd_max_absorb))
    dli_measured_before_photoperiod = float(np.sum(ppfd_pre) * DT_SECONDS / 1e6)
    dli_initial_at_photoperiod_start = float(dli_initial_from_sunrise + dli_measured_before_photoperiod)

    baseline = compute_perfect_knowledge_baseline(
        ts_full=ts_photo,
        sun_ppfd_real=sun_real_photo,
        dli_target_mol=float(cfg.dli_target),
        led_ppfd_max=float(cfg.led_ppfd_max),
        ppfd_max_absorb=float(cfg.ppfd_max_absorb),
        flat_price_per_kwh=float(cfg.flat_price),
        efficacy_umol_per_j=float(cfg.efficacy),
        dli_initial_mol=float(dli_initial_at_photoperiod_start),
    )

    # Per-step logs
    rows: List[Dict[str, Any]] = []

    for i, t in enumerate(ts_full):
        ppfd_sun_real = float(sun_real[i])

        in_photoperiod = (i >= photoperiod_start_i)
        # Sun-only totals for this step (used during pre-photoperiod, and as a common reference)
        ppfd_total_sunonly = min(ppfd_sun_real, float(cfg.ppfd_max_absorb))
        dli_inc_sunonly = ppfd_total_sunonly * DT_SECONDS / 1e6


        # one-step-ahead stored prediction for this step (if any)
        sun_pred_for_step[i] = float(forecast_store.get(t, np.nan))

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
        p_kwh = price_per_kwh(t, float(cfg.flat_price))

        # Defaults (NaN unless computed)
        led_pred = np.nan
        ppfd_total_pred = np.nan
        dli_inc_pred = np.nan
        energy_kwh_pred_step = np.nan
        cost_pred_step = np.nan
        pred_opt_status = "n/a"
        pred_opt_objective = np.nan
        pred_opt_notes = ""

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
                pred_opt_notes = "LED disabled before photoperiod_start_hhmm"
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
                    solver=None,
                )
                led_req_uncapped = float(opt.led_plan[0]) if len(opt.led_plan) else 0.0

                pred_opt_status = str(opt.status)
                pred_opt_objective = float(opt.objective)
                pred_opt_notes = str(opt.notes)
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

        # --- Baseline values for this step (always available) ---
        if not in_photoperiod:
            # Pre-photoperiod: baseline LED is OFF by definition
            led_base = 0.0
            ppfd_total_base = ppfd_total_sunonly
            dli_inc_base = dli_inc_sunonly
            dli_cum_base_pre += float(dli_inc_base)
            dli_cum_base = float(dli_cum_base_pre)
            energy_kwh_base = 0.0
            cost_base = 0.0
        else:
            j = i - photoperiod_start_i
            led_base = float(baseline.led_ppfd[j]) if j < len(baseline.led_ppfd) else np.nan
            ppfd_total_base = float(baseline.ppfd_total[j]) if j < len(baseline.ppfd_total) else np.nan
            dli_inc_base = float(baseline.dli_inc[j]) if j < len(baseline.dli_inc) else np.nan
            dli_cum_base = float(baseline.dli_cum[j]) if j < len(baseline.dli_cum) else np.nan
            energy_kwh_base = float(baseline.energy_kwh_step[j]) if j < len(baseline.energy_kwh_step) else np.nan
            cost_base = float(baseline.cost_step[j]) if j < len(baseline.cost_step) else np.nan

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
                "opt_notes_prediction": pred_opt_notes,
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
        if cfg.realtime_sleep:
            import time
            time.sleep(float(cfg.realtime_step_seconds))

    log_df = pd.DataFrame(rows)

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
# Main
# ----------------------------
def main() -> None:
    # Load model
    model_path = resolve_input_path(MODEL_PATH)
    raw_obj, mk = load_markov_model(model_path)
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
        run_start_hhmm = "06:00"
        photoperiod_start_hhmm = "11:00"  # e.g., set to "11:00" to start LEDs later
        photoperiod_hours = 16.0
        dli_target = 17.0
        led_ppfd_max = 300.0
        ppfd_max_absorb = 500.0

        # Allowed: "rhc", "heuristic", "baseline", "compare", each optionally suffixed with "_sunrise"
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
    )
    
    # Build PPFD dataframe using the placeholder sensor reader.
    # Replace read_ppfd_value() with your real sensor implementation later.
    df = build_ppfd_dataframe_from_sensor(cfg.sim_start, cfg.sim_end, sensor_num=1)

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
        try:
            log_df, summary = simulate_one_day(df=df, mk=mk, day=day_ts, cfg=cfg)
        except Exception as e:
            print(f"[WARN] Day {day_ts.date()} failed: {type(e).__name__}: {e}")
            continue

        # Per-day output folder: <YYYY-MM-DD>/ (or _v2, _v3 if it already exists)
        day_folder_base = Path(f"{day_ts.strftime('%Y-%m-%d')}")
        out_dir = make_versioned_dir(day_folder_base)
        logs_dir = out_dir
        plots_dir = out_dir
        ensure_dir(logs_dir)
        ensure_dir(plots_dir)

        # Save daily log
        base_mode, sunrise_credit, control_mode = _parse_control_mode(cfg.control_mode_in)
        fname = f"log_{day_ts.strftime('%Y%m%d')}_run{run_sh:02d}{run_sm:02d}_photo{ph_sh:02d}{ph_sm:02d}_dur{cfg.photoperiod_hours:g}h_{control_mode}.csv"
        log_path = logs_dir / fname
        log_df.to_csv(log_path, index=False)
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