
#!/usr/bin/env python3
"""
Greenhouse supplemental LED control with Markov sunlight forecasting + receding-horizon optimization.

Inputs expected in working directory (or adjust paths below):
  - ppfd_markov_model.pkl
  - AREC_nsrdb_goesconus_5min_2024.csv

Critical requirement: replicate pickle conventions exactly
- PPFD bins: stored `model['edges']` and representative values `model['rep']`.
- State conditioning for transitions: keys are (month, day_flag, zone_idx) where:
    * night  => day_flag=0, zone_idx=-1
    * day    => day_flag=1, zone_idx in {0,1,2,3} (4 daylight zones)
- Sunrise/sunset minutes-by-DOY: stored `sun_table` with columns (doy, sunrise_min, sunset_min).
  If sun_table is missing, we infer sunrise/sunset from CSV using GHI > threshold.

Simulation
- Uses real 5-minute GHI from NSRDB CSV (year 2024) and converts to sunlight PPFD:
    PPFD_sun_real = GHI * ppfd_per_wm2 (ppfd_per_wm2 is read from the pickle; often 2.02)
- Day-by-day simulation over a user-selected date range.
- Photoperiod can overlap midnight (e.g., 20:00 start with 12h duration).

Control (receding horizon)
- Every 5 minutes:
  1) read current real sunlight PPFD
  2) compute Markov zone key
  3) forecast expected sunlight PPFD for the rest of the photoperiod (deterministic expected value)
  4) solve min-cost LED plan to reach daily DLI target by photoperiod end
  5) apply only the first LED command

Optimization
- Primary objective: minimize electricity cost of LED energy (kWh) over photoperiod
- DLI target enforced in expectation; if infeasible (LED max/cap insufficient), LED saturates and shortfall is reported.
- Solver: fast LP-greedy (globally optimal for linear cost + one DLI coupling constraint), with a hook for TOU pricing.

Outputs (saved under OUTPUT_DIR)
A) per-day detailed log CSV (one row per 5-min step):
   timestamp, zone, PPFD_sun_real, PPFD_sun_predicted, LED_PPFD_command,
   PPFD_total_applied, DLI_increment, DLI_cumulative, etc.
B) daily_summary.csv (one row per day):
   DLI achieved, energy/cost totals, forecast MAE/RMSE, infeasibility/cap clipping flags, log file path.

Run:
  python ppfd_led_markov_rhc.py
"""

from __future__ import annotations

import sys
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd

# Matplotlib is used only to save plots to disk (no GUI required).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------
# Tunable constants (edit here)
# ----------------------------
AUTO_USE_DEFAULTS = False
MODEL_PATH = "ppfd_markov_model.pkl"
NSRDB_CSV_PATH = "AREC_nsrdb_goesconus_5min_2024.csv"

OUTPUT_DIR = "outputs_markov_led_rhc"
LOGS_SUBDIR = "daily_logs"
PLOTS_SUBDIR = "daily_plots"

# Save PNG plots for each simulated day
SAVE_PLOTS_DEFAULT = True

CONTROL_STEP_MIN = 5
DT_SECONDS = CONTROL_STEP_MIN * 60

# If sunrise/sunset are not present in the pickle, infer them from CSV GHI using this threshold (W/m^2)
GHI_DAYLIGHT_THRESHOLD = 10.0

# Electricity model defaults:
ELECTRICITY_PRICE_PER_KWH_DEFAULT = 0.12  # $/kWh (flat default)
LED_EFFICACY_UMOL_PER_J_DEFAULT = 2.5     # µmol/J (approx; adjust to your fixtures)

# Optional: Time-of-use (TOU) pricing. If you provide a 24-length list (hour 0..23),
# the optimizer will shift LED usage away from expensive hours when feasible.
# Example (peak 16:00-20:59):
#   TOU_PRICE_PER_KWH = [0.10]*16 + [0.30]*5 + [0.12]*3
TOU_PRICE_PER_KWH: Optional[List[float]] = None

# Control mode for the online controller:
#   - 'opt'       : Markov forecast + min-cost greedy LP (receding horizon) [default]
#   - 'heuristic' : simple average-PPFD tracking derived from DLI target (fill-the-gap each step)
CONTROL_MODE_DEFAULT = "opt"

# ----------------------------
# Helper utilities
# ----------------------------

def _patch_numpy_private_modules_for_pickle() -> None:
    """
    Some pickles created under newer NumPy versions may reference 'numpy._core'.
    If you're running an older NumPy, unpickling may fail.
    This patch makes those module paths resolve to numpy.core.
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
    if s in ('y','yes','1','true','t'):
        return True
    if s in ('n','no','0','false','f'):
        return False
    return default_yes


def parse_24_hourly_prices(s: str) -> List[float]:
    """Parse 24 hourly prices from a comma/space-separated string."""
    toks = [t for t in s.replace(",", " ").split() if t.strip()]
    vals = [float(t) for t in toks]
    if len(vals) != 24:
        raise ValueError(f"Expected 24 hourly prices (hours 0..23). Got {len(vals)} values.")
    return vals

def avg_ppfd_target_from_dli(dli_target_mol: float, photoperiod_hours: float) -> float:
    """
    Convert a DLI target (mol m^-2 over the photoperiod) into the constant average PPFD (µmol m^-2 s^-1)
    that would achieve it if held constant across the whole photoperiod.

        avg_PPFD = DLI_target * 1e6 / (photoperiod_hours * 3600)
    """
    total_seconds = float(photoperiod_hours) * 3600.0
    if total_seconds <= 0.0:
        raise ValueError("photoperiod_hours must be positive.")
    return float(dli_target_mol) * 1e6 / total_seconds


def heuristic_led_gap_to_avg_target(
    ppfd_sun_now: float,
    avg_target_ppfd: float,
    ppfd_max_absorb: float,
) -> Tuple[float, float]:
    """
    Heuristic fill-the-gap controller (per 5-min step):
      - Compute the constant average PPFD implied by the DLI target (avg_target_ppfd).
      - If current sunlight PPFD is below that level, request LED to fill the gap.

    Returns:
      led_gap_ppfd:  PPFD to add via LED *before* clipping to LED max and absorbable headroom.
      desired_total_ppfd: the per-step PPFD target after clipping to PPFD_MAX_ABSORB.
    """
    desired_total = min(float(ppfd_max_absorb), float(avg_target_ppfd))
    sun_clip = min(float(ppfd_sun_now), float(ppfd_max_absorb))
    led_gap = max(0.0, desired_total - sun_clip)
    return led_gap, desired_total



def save_daily_plots(log_df: pd.DataFrame, plots_dir: Path, base_stem: str, dli_target: float) -> List[str]:
    """Save per-day PNG plots (sun real vs predicted, LED command, DLI cumulative). Returns file paths."""
    ensure_dir(plots_dir)
    out_files: List[str] = []

    ts = pd.to_datetime(log_df["timestamp"])

    # 1) Sunlight PPFD: real vs predicted
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(ts, log_df["PPFD_sun_real"].to_numpy(dtype=float), label="PPFD_real")
    ax.plot(ts, log_df["PPFD_sun_predicted"].to_numpy(dtype=float), label="PPFD_pred")
    cap = float(log_df["PPFD_MAX_ABSORB"].iloc[0])
    ax.axhline(cap, linestyle="--", label="Max_PPFD_Absorb")
    ax.set_title("Sunlight PPFD: real vs predicted")
    ax.set_xlabel("time")
    ax.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    ax.legend()
    fig.autofmt_xdate()
    f1 = plots_dir / f"{base_stem}_sun_real_vs_pred.png"
    fig.savefig(f1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    out_files.append(str(f1))

    # 2) LED command (online vs baseline if available)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.step(ts, log_df["LED_PPFD_command"].to_numpy(dtype=float), where="post", label="LED_pred")
    if "LED_PPFD_baseline" in log_df.columns:
        ax.step(ts, log_df["LED_PPFD_baseline"].to_numpy(dtype=float), where="post", linestyle="--", label="LED_baseline")
    ax.set_title("LED supplemental PPFD command")
    ax.set_xlabel("time")
    ax.set_ylabel("LED PPFD (µmol m⁻² s⁻¹)")
    ax.legend()
    fig.autofmt_xdate()
    f2 = plots_dir / f"{base_stem}_led_command.png"
    fig.savefig(f2, dpi=150, bbox_inches='tight')
    plt.close(fig)
    out_files.append(str(f2))

    # 3) Total applied PPFD vs absorbable cap (online vs baseline if available)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(ts, log_df["PPFD_total_applied"].to_numpy(dtype=float), label="PPFD_total_online")
    if "PPFD_total_baseline" in log_df.columns:
        ax.plot(ts, log_df["PPFD_total_baseline"].to_numpy(dtype=float), linestyle="--", label="PPFD_total_baseline")
    cap = float(log_df["PPFD_MAX_ABSORB"].iloc[0])
    ax.axhline(cap, linestyle="--", label="PPFD_MAX_ABSORB")
    ax.set_title("Total applied PPFD (sun + LED) vs absorbable cap")
    ax.set_xlabel("time")
    ax.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    ax.legend()
    fig.autofmt_xdate()
    f3 = plots_dir / f"{base_stem}_ppfd_total_vs_cap.png"
    fig.savefig(f3, dpi=150, bbox_inches='tight')
    plt.close(fig)
    out_files.append(str(f3))

    # 4) DLI cumulative vs target (online vs baseline if available)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(ts, log_df["DLI_cumulative"].to_numpy(dtype=float), label="DLI_online")
    if "DLI_cumulative_baseline" in log_df.columns:
        ax.plot(ts, log_df["DLI_cumulative_baseline"].to_numpy(dtype=float), linestyle="--", label="DLI_baseline")
    ax.axhline(float(dli_target), linestyle='--', label='DLI_target')
    ax.set_title("Cumulative DLI during photoperiod")
    ax.set_xlabel("time")
    ax.set_ylabel("DLI (mol m⁻²)")
    ax.legend()
    fig.autofmt_xdate()
    f4 = plots_dir / f"{base_stem}_dli_cumulative.png"
    fig.savefig(f4, dpi=150, bbox_inches='tight')
    plt.close(fig)
    out_files.append(str(f4))
    
    # --- Combined 2-subplot figure: PPFD signals + cumulative DLI ---
    ts = pd.to_datetime(log_df["timestamp"])

    cap = float(log_df["PPFD_MAX_ABSORB"].iloc[0])
    dli_target = float(log_df["DLI_target"].iloc[0]) if "DLI_target" in log_df.columns else None

    sun_real = log_df["PPFD_sun_real"].to_numpy(dtype=float)
    sun_pred = log_df["PPFD_sun_predicted"].to_numpy(dtype=float)

    led_online = log_df["LED_PPFD_command"].to_numpy(dtype=float)
    led_base = log_df["LED_PPFD_baseline"].to_numpy(dtype=float) if "LED_PPFD_baseline" in log_df.columns else None

    dli_online = log_df["DLI_cumulative"].to_numpy(dtype=float)
    dli_base = log_df["DLI_cumulative_baseline"].to_numpy(dtype=float) if "DLI_cumulative_baseline" in log_df.columns else None

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))

    # --- Subplot 1: PPFD signals ---
    ax1.plot(ts, sun_real, label="Sun_measured")
    ax1.plot(ts, sun_pred, label="Sun_predicted")

    ax1.step(ts, led_online, where="post", label="LED_online")
    if led_base is not None:
        ax1.step(ts, led_base, where="post", linestyle="--", label="LED_baseline_opt")

    ax1.axhline(cap, linestyle="--", label="PPFD_MAX_ABSORB")

    ax1.set_title("PPFD signals during photoperiod")
    ax1.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    ax1.legend(loc="best")

    # --- Subplot 2: cumulative DLI ---
    ax2.plot(ts, dli_online, label="DLI_online")
    if dli_base is not None:
        ax2.plot(ts, dli_base, linestyle="--", label="DLI_baseline_opt")

    if dli_target is not None:
        ax2.axhline(dli_target, linestyle="--", label="DLI_target")

    ax2.set_title("Cumulative DLI")
    ax2.set_xlabel("time")
    ax2.set_ylabel("DLI (mol m⁻²)")
    ax2.legend(loc="best")

    fig.autofmt_xdate()
    fig.tight_layout()

    f_combined = plots_dir / f"{base_stem}_ppfd_and_dli_two_subplots.png"
    fig.savefig(f_combined, dpi=150, bbox_inches="tight")
    plt.close(fig)
    out_files.append(str(f_combined))


    return out_files

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")

def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")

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
    # Fast sunrise/sunset lookup by DOY (1..366). Index 0 unused.
    sunrise_by_doy_min: Optional[np.ndarray] = None
    sunset_by_doy_min: Optional[np.ndarray] = None

    def ppfd_to_bin(self, ppfd: float) -> int:
        # Convention: idx = searchsorted(edges, x, right) - 1, clipped to [0, n_bins-1]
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
            sunrise_min, sunset_min = 6 * 60, 18 * 60  # fallback heuristic
        else:
            sunrise_min = float(self.sunrise_by_doy_min[doy])
            sunset_min = float(self.sunset_by_doy_min[doy])

        if not np.isfinite(sunrise_min) or not np.isfinite(sunset_min) or not (sunrise_min < sunset_min):
            return (month, 0, -1)

        if t_min < sunrise_min or t_min >= sunset_min:
            return (month, 0, -1)

        # Split daylight into 4 equal segments (0..3)
        frac = (t_min - sunrise_min) / (sunset_min - sunrise_min)
        zone_idx = int(np.floor(frac * self.n_daylight_zones))
        zone_idx = int(np.clip(zone_idx, 0, self.n_daylight_zones - 1))
        return (month, 1, zone_idx)

    def forecast_expected_ppfd_with_Pseq(
        self,
        P_seq: List[np.ndarray],         # transition matrices for ts[k] -> ts[k+1], length H-1
        start_bin: int,
    ) -> np.ndarray:
        """
        Fast expected forecast for a single horizon using precomputed P_seq.
        Returns array length H with:
          out[0] = NaN (use current observed PPFD)
          out[k] = E[PPFD at step k] for k>=1 (after applying k transitions)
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

    # Sunrise/sunset table (optional)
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
        n_daylight_zones=int(obj["n_zones"]),  # 4 daylight zones; night is encoded separately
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
    for k in obj.keys():
        v = obj[k]
        desc = f"type={type(v)}"
        if isinstance(v, np.ndarray):
            desc += f", shape={v.shape}"
        if isinstance(v, pd.DataFrame):
            desc += f", shape={v.shape}, cols={list(v.columns)}"
        print(f"  - {k}: {desc}")

    mm = obj.get("model", None)
    if isinstance(mm, dict):
        print("\nmodel sub-dict:")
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
    This NSRDB CSV has:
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

    # Reindex to strict 5-min grid and interpolate any gaps
    full_index = pd.date_range(df.index.min(), df.index.max(), freq=f"{CONTROL_STEP_MIN}min")
    if not df.index.equals(full_index):
        df = df.reindex(full_index)
        df["GHI"] = df["GHI"].interpolate(limit_direction="both").fillna(0.0)

    return df[["GHI"]]

def infer_sunrise_sunset_by_doy(df_ghi: pd.DataFrame, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Infer sunrise/sunset minutes-by-DOY from GHI:
      sunrise = first time with GHI > threshold
      sunset  = last  time with GHI > threshold
    Returns arrays sunrise_by_doy[0..366], sunset_by_doy[0..366] (index 0 unused).
    """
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
# Electricity model
# ----------------------------

def price_per_kwh(ts: pd.Timestamp, flat_price: float) -> float:
    """
    Electricity price in $/kWh.

    - If TOU_PRICE_PER_KWH is set (24-length list, hour 0..23), returns TOU_PRICE_PER_KWH[ts.hour].
    - Otherwise returns the provided flat_price.
    """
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
# Optimization: LP-greedy (optimal for linear cost + one DLI constraint)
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

def solve_min_cost_led_plan_greedy(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,  # length H, includes current step as real
    dli_so_far_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
) -> OptResult:
    H = len(ts_list)
    sun_clip = np.minimum(sun_ppfd_pred, ppfd_max_absorb)
    u_max = np.minimum(led_ppfd_max, np.maximum(0.0, ppfd_max_absorb - sun_clip))

    dli_sun_remaining = float(np.sum(sun_clip) * DT_SECONDS / 1e6)
    required_led_mol = max(0.0, float(dli_target_mol - (dli_so_far_mol + dli_sun_remaining)))
    achievable_led_mol = float(np.sum(u_max) * DT_SECONDS / 1e6)

    # Cost coefficient per unit PPFD at each step
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, efficacy_umol_per_j)
    c = np.array([price_per_kwh(ts, flat_price_per_kwh) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)

    led_plan = np.zeros(H, dtype=float)

    if required_led_mol <= 0.0:
        slack = float((dli_so_far_mol + dli_sun_remaining) - dli_target_mol)
        return OptResult("optimal", 0.0, led_plan, required_led_mol, achievable_led_mol, slack, "Sun alone meets target (expected).")

    if achievable_led_mol <= 0.0:
        slack = float((dli_so_far_mol + dli_sun_remaining) - dli_target_mol)
        return OptResult("infeasible", 0.0, led_plan, required_led_mol, achievable_led_mol, slack, "No LED headroom (all steps capped).")

    # Greedy allocation by cheapest cost
    order = np.argsort(c)
    remaining_mol = required_led_mol
    delivered_mol = 0.0

    for j in order:
        if remaining_mol <= 1e-12:
            break
        max_mol_j = float(u_max[j] * DT_SECONDS / 1e6)
        if max_mol_j <= 0:
            continue
        use_mol = min(max_mol_j, remaining_mol)
        led_plan[j] = use_mol * 1e6 / DT_SECONDS
        remaining_mol -= use_mol
        delivered_mol += use_mol

    objective = float(np.sum(c * led_plan))
    expected_end_dli = dli_so_far_mol + dli_sun_remaining + delivered_mol
    slack = float(expected_end_dli - dli_target_mol)

    if delivered_mol + 1e-12 < required_led_mol:
        return OptResult("infeasible", objective, led_plan, required_led_mol, achievable_led_mol, slack, "LED saturated; expected shortfall remains.")
    return OptResult("optimal", objective, led_plan, required_led_mol, achievable_led_mol, slack, "Greedy LP solution (optimal).")



# ----------------------------
# Perfect-knowledge (offline) baseline
# ----------------------------

def compute_perfect_knowledge_baseline(
    ts_full: List[pd.Timestamp],
    sun_ppfd_real: np.ndarray,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
) -> Dict[str, np.ndarray]:
    """
    Offline baseline: solve ONCE using the realized sunlight PPFD for the entire photoperiod window.
    This gives the minimum-cost LED schedule under perfect knowledge of sun (given the same constraints).

    Returns dict containing:
      led_ppfd_baseline, ppfd_total_baseline, dli_inc_baseline, dli_cum_baseline,
      energy_kwh_step_baseline, cost_step_baseline
    """
    sun_ppfd_real = np.asarray(sun_ppfd_real, dtype=float)
    if len(ts_full) != len(sun_ppfd_real):
        raise ValueError("ts_full and sun_ppfd_real must have the same length.")

    # Reuse the same optimal LP-greedy solver, but with perfect sun "forecast"
    opt = solve_min_cost_led_plan_greedy(
        ts_list=ts_full,
        sun_ppfd_pred=sun_ppfd_real,
        dli_so_far_mol=0.0,
        dli_target_mol=float(dli_target_mol),
        led_ppfd_max=float(led_ppfd_max),
        ppfd_max_absorb=float(ppfd_max_absorb),
        flat_price_per_kwh=float(flat_price_per_kwh),
        efficacy_umol_per_j=float(efficacy_umol_per_j),
    )

    led = np.asarray(opt.led_plan, dtype=float).copy()

    # Enforce hard constraints with REAL sun (safety clip)
    sun_clip = np.minimum(sun_ppfd_real, float(ppfd_max_absorb))
    cap_remaining = np.maximum(0.0, float(ppfd_max_absorb) - sun_clip)
    led = np.maximum(0.0, np.minimum(led, float(led_ppfd_max), cap_remaining))

    ppfd_total = np.minimum(sun_ppfd_real + led, float(ppfd_max_absorb))
    dli_inc = ppfd_total * DT_SECONDS / 1e6
    dli_cum = np.cumsum(dli_inc)

    # Energy/cost per step
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
    energy_kwh_step = led * energy_kwh_per_ppfd
    prices = np.array([price_per_kwh(ts, float(flat_price_per_kwh)) for ts in ts_full], dtype=float)
    cost_step = energy_kwh_step * prices

    return {
        "led_ppfd_baseline": led,
        "ppfd_total_baseline": ppfd_total,
        "dli_inc_baseline": dli_inc,
        "dli_cum_baseline": dli_cum,
        "energy_kwh_step_baseline": energy_kwh_step,
        "cost_step_baseline": cost_step,
        "opt_status_baseline": np.array([opt.status] * len(led), dtype=object),
    }

# ----------------------------
# Main simulation
# ----------------------------

def main() -> None:
    # Load model and print structure
    raw_obj, mk = load_markov_model(MODEL_PATH)
    print_model_structure(raw_obj)

    # Load NSRDB GHI and compute real sunlight PPFD
    df = load_nsrdb_5min(NSRDB_CSV_PATH)
    df["PPFD_sun_real"] = df["GHI"] * mk.ppfd_per_wm2

    # Ensure sunrise/sunset arrays exist
    if mk.sunrise_by_doy_min is None or mk.sunset_by_doy_min is None:
        print("WARNING: sun_table not found in pickle; inferring sunrise/sunset from CSV using GHI threshold.")
        sunrise, sunset = infer_sunrise_sunset_by_doy(df, threshold=GHI_DAYLIGHT_THRESHOLD)
        mk.sunrise_by_doy_min = sunrise
        mk.sunset_by_doy_min = sunset

    # Runtime inputs (required list + optional date range)
    if not AUTO_USE_DEFAULTS:
        print("=== Runtime inputs (press Enter for defaults) ===")
        start_hhmm = prompt_with_default("Photoperiod start time (HH:MM, local time)", "06:00")
        photoperiod_hours = safe_float(prompt_with_default("Photoperiod duration (hours)", "16"), 16.0)
        dli_target = safe_float(prompt_with_default("DLI target (mol m^-2 day^-1)", "12.0"), 12.0)
        led_ppfd_max = safe_float(prompt_with_default("LED_PPFD_MAX (µmol m^-2 s^-1)", "300"), 300.0)
        ppfd_max_absorb = safe_float(prompt_with_default("PPFD_MAX_ABSORB (µmol m^-2 s^-1)", "500"), 500.0)

        # Choose controller mode
        control_mode = prompt_with_default(
            "Control mode: opt (Markov+min-cost RHC) or heuristic (avg-PPFD tracking)",
            CONTROL_MODE_DEFAULT,
        ).strip().lower()
        if control_mode not in ("opt", "heuristic"):
            print(f"[WARN] Unknown control_mode='{control_mode}', falling back to '{CONTROL_MODE_DEFAULT}'.")
            control_mode = CONTROL_MODE_DEFAULT


        save_plots = prompt_yes_no('Save daily plots (PNG) to output folder?', default_yes=SAVE_PLOTS_DEFAULT)

        flat_price = safe_float(prompt_with_default("Electricity price ($/kWh)", str(ELECTRICITY_PRICE_PER_KWH_DEFAULT)),
                                ELECTRICITY_PRICE_PER_KWH_DEFAULT)

        # Optional TOU (hourly) pricing list
        use_tou = prompt_yes_no("Use hourly time-of-use pricing list (24 values for hour 0..23)?", default_yes=False)
        global TOU_PRICE_PER_KWH
        TOU_PRICE_PER_KWH = None
        if use_tou:
            default_list = ",".join([f"{flat_price:.6g}"] * 24)
            s_list = prompt_with_default(
                "Enter 24 hourly prices ($/kWh) for hours 0..23 (comma/space separated)",
                default_list,
            )
            try:
                TOU_PRICE_PER_KWH = parse_24_hourly_prices(s_list)
            except Exception as e:
                print(f"[WARN] Invalid TOU list: {e}. Falling back to flat price.")
                TOU_PRICE_PER_KWH = None

        efficacy = safe_float(prompt_with_default("LED efficacy (µmol/J)", str(LED_EFFICACY_UMOL_PER_J_DEFAULT)),
                            LED_EFFICACY_UMOL_PER_J_DEFAULT)

        # Optional: date range (keeps runs fast; Enter for full range)
        min_date = df.index.min().date().isoformat()
        max_date = df.index.max().date().isoformat()
        sim_start = prompt_with_default("Simulation start date (YYYY-MM-DD)", min_date)
        sim_end = prompt_with_default("Simulation end date (YYYY-MM-DD)", max_date)

        sh, sm = parse_hhmm(start_hhmm)
        sim_start_dt = pd.to_datetime(sim_start).date()
        sim_end_dt = pd.to_datetime(sim_end).date()
    else:
        start_hhmm = "04:00"
        photoperiod_hours = 16.0
        dli_target = 12.0
        led_ppfd_max = 300.0
        ppfd_max_absorb = 500.0

        control_mode = CONTROL_MODE_DEFAULT

        save_plots = SAVE_PLOTS_DEFAULT

        flat_price = ELECTRICITY_PRICE_PER_KWH_DEFAULT

        # No TOU by default
        
        # global TOU_PRICE_PER_KWH
        TOU_PRICE_PER_KWH = None
        use_tou = True  # keep it explicit
        s_list = (
        "0.10,0.10,0.10,0.10,0.10,0.10,0.10,"      # 0..6  (7 values)
        "0.14,0.14,0.14,0.14,0.14,0.14,0.14,0.14,0.14,"  # 7..15 (9 values)
        "0.32,0.32,0.32,0.32,0.32,"                # 16..20 (5 values)
        "0.22,0.22,0.22"                           # 21..23 (3 values)
                )
        
        TOU_PRICE_PER_KWH = parse_24_hourly_prices(s_list)
        assert len(TOU_PRICE_PER_KWH) == 24
        efficacy = LED_EFFICACY_UMOL_PER_J_DEFAULT

        # Full date range by default
        min_date = "2024-01-01"#df.index.min().date().isoformat()
        max_date = "2024-01-05"#df.index.max().date().isoformat()
        sim_start = min_date
        sim_end = max_date

        sh, sm = parse_hhmm(start_hhmm)
        sim_start_dt = pd.to_datetime(sim_start).date()
        sim_end_dt = pd.to_datetime(sim_end).date()


    # Prepare output dirs
    out_dir = Path(OUTPUT_DIR)
    logs_dir = out_dir / LOGS_SUBDIR
    ensure_dir(logs_dir)
    plots_dir = out_dir / PLOTS_SUBDIR
    ensure_dir(plots_dir)

    # Determine simulation days (based on *photoperiod start date*)
    all_days = pd.date_range(sim_start_dt, sim_end_dt, freq="D")
    print(f"\nSimulating {len(all_days)} day(s): {all_days[0].date()} -> {all_days[-1].date()}")

    daily_rows = []

    for day in all_days:
        start_dt = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=sh, minute=sm)
        end_dt = start_dt + pd.Timedelta(hours=float(photoperiod_hours))

        idx = pd.date_range(start_dt, end_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN), freq=f"{CONTROL_STEP_MIN}min")
        if len(idx) == 0:
            continue

        w = df.reindex(idx)
        if w["PPFD_sun_real"].isna().any():
            w["PPFD_sun_real"] = w["PPFD_sun_real"].interpolate(limit_direction="both").fillna(0.0)

        ts_full = list(w.index)
        H = len(ts_full)

        # Heuristic reference: constant average PPFD implied by (DLI_target, photoperiod_hours)
        avg_target_ppfd = avg_ppfd_target_from_dli(float(dli_target), float(photoperiod_hours))

        # Precompute zone keys and transition matrices for this photoperiod window:
        # P_seq[k] = transition matrix keyed by ts_full[k] for ts[k] -> ts[k+1]
        zone_keys = [mk.zone_key_for_timestamp(t) for t in ts_full]
        zone_codes = [zk[2] if zk[1] == 1 else -1 for zk in zone_keys]
        P_seq_full = []
        for k in range(H - 1):
            P = mk.probs.get(zone_keys[k])
            if P is None:
                # Robust fallback: try night key or any available matrix
                fallback_key = (int(ts_full[k].month), 0, -1)
                P = mk.probs.get(fallback_key, next(iter(mk.probs.values())))
            P_seq_full.append(P)

        # Storage for "most recent forecast made before each timestamp"
        forecast_store: Dict[pd.Timestamp, float] = {}

        dli_cum = 0.0
        led_energy_kwh = 0.0
        led_cost = 0.0
        sum_led_ppfd_dt = 0.0
        infeasible_any = False
        clipped_any = False

        rows = []

        for i, t in enumerate(ts_full):
            ppfd_sun_real = float(w.loc[t, "PPFD_sun_real"])
            zone_key = zone_keys[i]
            zone_code = int(zone_codes[i])

            # Predicted sun for this step from a prior forecast (one-step-ahead style)
            ppfd_sun_pred_for_step = float(forecast_store.get(t, np.nan))

            # Remaining horizon slices
            ts_rem = ts_full[i:]
            P_seq_rem = P_seq_full[i:]  # length = len(ts_rem)-1

            # Markov forecast (expected). forecast[0] is NaN; use real sun now
            start_bin = mk.ppfd_to_bin(ppfd_sun_real)
            forecast = mk.forecast_expected_ppfd_with_Pseq(P_seq=P_seq_rem, start_bin=start_bin)

            sun_pred = np.array([ppfd_sun_real] + [float(x) for x in forecast[1:]], dtype=float)

            # Update store with latest forecast for future steps
            for j in range(1, len(ts_rem)):
                forecast_store[ts_rem[j]] = float(sun_pred[j])

            # Choose LED command
            desired_total_ppfd = float("nan")
            if control_mode == "opt":
                # Markov forecast + min-cost greedy LP over the remaining horizon (expected)
                opt = solve_min_cost_led_plan_greedy(
                    ts_list=ts_rem,
                    sun_ppfd_pred=sun_pred,
                    dli_so_far_mol=dli_cum,
                    dli_target_mol=dli_target,
                    led_ppfd_max=led_ppfd_max,
                    ppfd_max_absorb=ppfd_max_absorb,
                    flat_price_per_kwh=flat_price,
                    efficacy_umol_per_j=efficacy,
                )
                if opt.status != "optimal":
                    infeasible_any = True

                led_cmd_raw = float(opt.led_plan[0]) if len(opt.led_plan) else 0.0

                opt_status = opt.status
                opt_objective = opt.objective
                opt_required_led_mol = opt.required_led_mol
                opt_achievable_led_mol = opt.achievable_led_mol
                opt_dli_slack_mol = opt.dli_slack_mol
                opt_notes = opt.notes
            else:
                # Heuristic mode:
                #   avg_target_ppfd = DLI_target * 1e6 / (photoperiod_hours * 3600)
                #   LED adds only when sunlight PPFD is below this per-step target.
                led_cmd_raw, desired_total_ppfd = heuristic_led_gap_to_avg_target(
                    ppfd_sun_now=ppfd_sun_real,
                    avg_target_ppfd=avg_target_ppfd,
                    ppfd_max_absorb=ppfd_max_absorb,
                )
                opt_status = "heuristic"
                opt_objective = 0.0
                opt_required_led_mol = float("nan")
                opt_achievable_led_mol = float("nan")
                opt_dli_slack_mol = float("nan")
                opt_notes = (
                    f"Heuristic fill-to avg target PPFD={avg_target_ppfd:.2f} "
                    f"(desired total capped at {desired_total_ppfd:.2f})."
                )

            led_cmd = float(led_cmd_raw)

            # Enforce hard constraints with REAL sun
            cap_remaining = max(0.0, ppfd_max_absorb - min(ppfd_sun_real, ppfd_max_absorb))
            if cap_remaining < led_ppfd_max - 1e-9:
                clipped_any = True
            led_cmd = max(0.0, min(led_cmd, led_ppfd_max, cap_remaining))

            ppfd_total = min(ppfd_sun_real + led_cmd, ppfd_max_absorb)
            dli_inc = ppfd_total * DT_SECONDS / 1e6
            dli_cum += dli_inc

            e_kwh = led_energy_kwh_from_ppfd(led_cmd, DT_SECONDS, efficacy)
            p_kwh = price_per_kwh(t, flat_price)
            c_cost = e_kwh * p_kwh
            led_energy_kwh += e_kwh
            led_cost += c_cost
            sum_led_ppfd_dt += led_cmd * DT_SECONDS

            rows.append({
                "timestamp": t,
                "month": int(t.month),
                "doy": int(t.dayofyear),
                "zone_key_month": zone_key[0],
                "zone_key_dayflag": zone_key[1],
                "zone": zone_code,  # -1 night, 0..3 daylight segments
                "PPFD_sun_real": ppfd_sun_real,
                "PPFD_sun_predicted": ppfd_sun_pred_for_step,
                "LED_PPFD_command": led_cmd,
                "PPFD_total_applied": ppfd_total,
                "PPFD_MAX_ABSORB": float(ppfd_max_absorb),
                "DLI_increment": dli_inc,
                "DLI_cumulative": dli_cum,
                "DLI_remaining_to_target": max(0.0, dli_target - dli_cum),
                "control_mode": control_mode,
                "PPFD_target_avg_from_DLI": float(avg_target_ppfd),
                "PPFD_target_total_step": float(desired_total_ppfd),
                "opt_status": opt_status,
                "opt_objective": opt_objective,
                "opt_required_led_mol": opt_required_led_mol,
                "opt_achievable_led_mol": opt_achievable_led_mol,
                "opt_dli_slack_mol": opt_dli_slack_mol,
                "opt_notes": opt_notes,
                "electricity_price_per_kwh": p_kwh,
                "led_energy_kwh_step": e_kwh,
                "led_cost_step": c_cost,
            })

        log_df = pd.DataFrame(rows)
        # Perfect-knowledge offline baseline (uses realized sun over entire photoperiod)
        try:
            baseline = compute_perfect_knowledge_baseline(
                ts_full=ts_full,
                sun_ppfd_real=log_df["PPFD_sun_real"].to_numpy(dtype=float),
                dli_target_mol=float(dli_target),
                led_ppfd_max=float(led_ppfd_max),
                ppfd_max_absorb=float(ppfd_max_absorb),
                flat_price_per_kwh=float(flat_price),
                efficacy_umol_per_j=float(efficacy),
            )
            log_df["LED_PPFD_baseline"] = baseline["led_ppfd_baseline"]
            log_df["PPFD_total_baseline"] = baseline["ppfd_total_baseline"]
            log_df["DLI_increment_baseline"] = baseline["dli_inc_baseline"]
            log_df["DLI_cumulative_baseline"] = baseline["dli_cum_baseline"]
            log_df["led_energy_kwh_step_baseline"] = baseline["energy_kwh_step_baseline"]
            log_df["led_cost_step_baseline"] = baseline["cost_step_baseline"]
            baseline_dli_achieved = float(log_df["DLI_cumulative_baseline"].iloc[-1])
            baseline_led_energy_kwh = float(np.sum(log_df["led_energy_kwh_step_baseline"].to_numpy(dtype=float)))
            baseline_led_cost = float(np.sum(log_df["led_cost_step_baseline"].to_numpy(dtype=float)))
            baseline_sum_led_ppfd_dt = float(np.sum(log_df["LED_PPFD_baseline"].to_numpy(dtype=float)) * DT_SECONDS)
        except Exception as e:
            print(f"[WARN] Baseline optimization failed for {ts_full[0].date()}: {e}")
            baseline_dli_achieved = float("nan")
            baseline_led_energy_kwh = float("nan")
            baseline_led_cost = float("nan")
            baseline_sum_led_ppfd_dt = float("nan")

        pred = log_df["PPFD_sun_predicted"].to_numpy(dtype=float)
        real = log_df["PPFD_sun_real"].to_numpy(dtype=float)
        mask = np.isfinite(pred)
        mae_v = mae(pred[mask], real[mask]) if mask.any() else float("nan")
        rmse_v = rmse(pred[mask], real[mask]) if mask.any() else float("nan")

        dli_achieved = float(log_df["DLI_cumulative"].iloc[-1])
        dli_shortfall = max(0.0, dli_target - dli_achieved)
        dli_overshoot = max(0.0, dli_achieved - dli_target)

        fname = f"log_{start_dt.strftime('%Y%m%d')}_{sh:02d}{sm:02d}_dur{photoperiod_hours:g}h.csv"
        log_path = logs_dir / fname
        log_df.to_csv(log_path, index=False)

        plot_files = []
        if save_plots:
            try:
                plot_stem = Path(fname).stem
                plot_files = save_daily_plots(log_df, plots_dir, plot_stem, dli_target)
            except Exception as e:
                plot_files = []
                print(f"[WARN] Failed to save plots for {start_dt.date()}: {e}")

        daily_rows.append({
            "date": start_dt.date().isoformat(),
            "photoperiod_start": str(start_dt),
            "photoperiod_end": str(end_dt),
            "photoperiod_duration_hours": float(photoperiod_hours),
            "control_mode": control_mode,
            "PPFD_target_avg_from_DLI": float(avg_target_ppfd),
            "DLI_target": float(dli_target),
            "DLI_achieved": dli_achieved,
            "DLI_shortfall": dli_shortfall,
            "DLI_overshoot": dli_overshoot,
            "total_LED_energy_kWh": float(led_energy_kwh),
            "total_electricity_cost_$": float(led_cost),
            "baseline_DLI_achieved": float(baseline_dli_achieved),
            "baseline_total_LED_energy_kWh": float(baseline_led_energy_kwh),
            "baseline_total_electricity_cost_$": float(baseline_led_cost),
            "baseline_total_supplemental_PPFD_dt_umol_m2": float(baseline_sum_led_ppfd_dt),
            "online_minus_baseline_cost_$": float(led_cost - baseline_led_cost) if np.isfinite(baseline_led_cost) else float("nan"),
            "online_minus_baseline_energy_kWh": float(led_energy_kwh - baseline_led_energy_kwh) if np.isfinite(baseline_led_energy_kwh) else float("nan"),
            "forecast_MAE_ppfd": mae_v,
            "forecast_RMSE_ppfd": rmse_v,
            "total_supplemental_PPFD_dt_umol_m2": float(sum_led_ppfd_dt),
            "any_infeasible_steps": bool(infeasible_any),
            "any_absorb_cap_clipping": bool(clipped_any),
            "log_file": str(log_path),
            "plot_files": ";".join(plot_files) if plot_files else "",
        })

    summary_df = pd.DataFrame(daily_rows)
    ensure_dir(Path(OUTPUT_DIR))
    summary_path = Path(OUTPUT_DIR) / "daily_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\n=== DONE ===")
    print(f"Daily summary saved to: {summary_path}")
    print(f"Per-day logs saved under: {logs_dir}")
    print(f"Per-day plots saved under: {plots_dir}")
    if daily_rows:
        print(f"Example log file: {daily_rows[0]['log_file']}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")