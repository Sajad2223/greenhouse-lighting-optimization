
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

# Optional: CVXPY for LP optimization (falls back to greedy if unavailable)
try:
    import cvxpy as cp  # type: ignore
except Exception:
    cp = None  # type: ignore

import os
import tempfile

# Avoid Matplotlib font-cache locking issues on shared systems.
_mpl_dir = os.path.join(tempfile.gettempdir(), f"mplconfig_{os.getpid()}")
os.makedirs(_mpl_dir, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', _mpl_dir)

# Matplotlib is used only to save plots to disk (no GUI required).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------
# Tunable constants (edit here)
# ----------------------------
AUTO_USE_DEFAULTS = True
MODEL_PATH = "ppfd_markov_model.pkl"
NSRDB_CSV_PATH = "AREC_nsrdb_goesconus_5min_2024.csv"

def resolve_input_path(p: str) -> str:
    """Resolve input file paths robustly.

    Tries, in order:
      1) as-given (relative to current working directory)
      2) alongside this script file
      3) /mnt/data (common in notebook / sandbox environments)

    Returns the first existing path, else returns the original string.
    """
    cand = [Path(p), Path(__file__).resolve().parent / p, Path('/mnt/data') / p]
    for c in cand:
        if c.exists():
            return str(c)
    return p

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



def save_daily_plots(log_df: pd.DataFrame, plots_dir: Path, base_stem: str, dli_target: float) -> List[str]:
    """
    Save a single combined PNG with TWO subplots:

      (1) PPFD signals:
          - measured sunlight PPFD (PPFD_sun_real)
          - predicted sunlight PPFD (PPFD_sun_predicted)
          - LED PPFD command (LED_PPFD_command)
          - baseline optimal LED PPFD (LED_PPFD_baseline) if present
          - absorbable PPFD cap line (PPFD_MAX_ABSORB)

      (2) Cumulative DLI:
          - online/active controller cumulative DLI (DLI_cumulative)
          - baseline cumulative DLI (DLI_cumulative_baseline) if present

    Returns list of saved file paths.
    """
    ensure_dir(plots_dir)
    out_files: List[str] = []

    ts = pd.to_datetime(log_df["timestamp"])
    cap = float(log_df["PPFD_MAX_ABSORB"].iloc[0])

    sun_real = log_df["PPFD_sun_real"].to_numpy(dtype=float)
    sun_pred = log_df["PPFD_sun_predicted"].to_numpy(dtype=float)

    led_cmd = log_df["LED_PPFD_command"].to_numpy(dtype=float)
    led_alpha0 = log_df["LED_PPFD_command_alpha0"].to_numpy(dtype=float) if "LED_PPFD_command_alpha0" in log_df.columns else None
    alpha_peak_val = float(log_df["alpha_peak"].iloc[0]) if "alpha_peak" in log_df.columns else float("nan")
    led_baseline = log_df["LED_PPFD_baseline"].to_numpy(dtype=float) if "LED_PPFD_baseline" in log_df.columns else None
    led_heur = log_df["LED_PPFD_heuristic"].to_numpy(dtype=float) if "LED_PPFD_heuristic" in log_df.columns else None

    dli_online = log_df["DLI_cumulative"].to_numpy(dtype=float)
    dli_alpha0 = log_df["DLI_cumulative_alpha0"].to_numpy(dtype=float) if "DLI_cumulative_alpha0" in log_df.columns else None
    dli_baseline = log_df["DLI_cumulative_baseline"].to_numpy(dtype=float) if "DLI_cumulative_baseline" in log_df.columns else None
    dli_heur = log_df["DLI_cumulative_heuristic"].to_numpy(dtype=float) if "DLI_cumulative_heuristic" in log_df.columns else None

    controller_mode = str(log_df["controller_mode"].iloc[0]) if "controller_mode" in log_df.columns else "online"

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(11, 7))

    # Put this near the top of your plotting function (once)
    MODE_COLOR = {
        "sun_measured": "C0",
        "sun_pred":     "C1",

        # "families" you want consistent across LED + DLI
        "pred":         "C2",   # Prediction / RHC family
        "heur":         "C3",   # Heuristic family
        "baseline":     "C4",   # Baseline family

        "cap":          "C5",   # PPFD cap line
        "target":       "C5",   # DLI target line (same as cap if you want)
    }

    def plot_mode(ax, x, y, family, *, label, ls="-", **kw):
        return ax.plot(x, y, color=MODE_COLOR[family], linestyle=ls, label=label, **kw)

    def step_mode(ax, x, y, family, *, label, ls="-", where="post", **kw):
        return ax.step(x, y, where=where, color=MODE_COLOR[family], linestyle=ls, label=label, **kw)


    # --- Subplot 1: PPFD signals ---
    plot_mode(ax1, ts, sun_real, "sun_measured", label="PPFD_measured")
    plot_mode(ax1, ts, sun_pred, "sun_pred",     label="PPFD_predicted")

    # --- LED command(s) ---
    if controller_mode == "heuristic":
        step_mode(ax1, ts, led_cmd, "heur", label="Heuristic", ls="-")
    else:
        if np.isfinite(alpha_peak_val):
            step_mode(ax1, ts, led_cmd, "pred", label=f"Prediction alpha={alpha_peak_val:g}", ls="-")
        else:
            step_mode(ax1, ts, led_cmd, "pred", label="RHC", ls="-")

        if led_alpha0 is not None and np.isfinite(led_alpha0).any():
            # same family color as prediction, different linestyle / alpha
            step_mode(ax1, ts, led_alpha0, "pred", label="Prediction alpha=0.0", ls="-.", alpha=0.75)

    if led_heur is not None and np.isfinite(led_heur).any():
        step_mode(ax1, ts, led_heur, "heur", label="Heuristic", ls=":")

    if led_baseline is not None and np.isfinite(led_baseline).any():
        step_mode(ax1, ts, led_baseline, "baseline",
                label="Baseline (perfect knowledge, alpha=0)", ls="--")

    ax1.axhline(cap, color=MODE_COLOR["cap"], linestyle="--", label="PPFD_MAX_ABSORB")

    ax1.set_title("Measured PPFD, predicted PPFD, LED commands, and absorbable PPFD cap")
    ax1.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    ax1.legend(loc="best")


    # --- Subplot 2: cumulative DLI ---
    if controller_mode == "heuristic":
        plot_mode(ax2, ts, dli_online, "heur", label="DLI_Heuristic", ls="-")
    else:
        if np.isfinite(alpha_peak_val):
            plot_mode(ax2, ts, dli_online, "pred", label=f"DLI_Prediction alpha={alpha_peak_val:g}", ls="-")
        else:
            plot_mode(ax2, ts, dli_online, "pred", label="DLI_RHC", ls="-")

        if dli_alpha0 is not None and np.isfinite(dli_alpha0).any():
            plot_mode(ax2, ts, dli_alpha0, "pred", label="DLI_Prediction alpha=0.0", ls="-.", alpha=0.75)

    if dli_heur is not None and np.isfinite(dli_heur).any():
        plot_mode(ax2, ts, dli_heur, "heur", label="DLI_Heuristic", ls=":")

    if dli_baseline is not None and np.isfinite(dli_baseline).any():
        plot_mode(ax2, ts, dli_baseline, "baseline", label="DLI_Baseline", ls="--")

    ax2.axhline(float(dli_target), color=MODE_COLOR["target"], linestyle="--", label="DLI_target")

    ax2.set_title("Cumulative DLI during photoperiod")
    ax2.set_xlabel("time")
    ax2.set_ylabel("DLI (mol m⁻²)")
    ax2.legend(loc="best")

    # # --- Subplot 1: PPFD signals ---
    # ax1.plot(ts, sun_real, label="PPFD_measured")
    # ax1.plot(ts, sun_pred, label="PPFD_predicted")
    # # --- LED command(s) ---
    # if controller_mode == "heuristic":
    #     ax1.step(ts, led_cmd, where="post", linestyle="-", label="Heuristic")
    # else:
    #     if np.isfinite(alpha_peak_val):
    #         ax1.step(ts, led_cmd, where="post", linestyle="-", label=f"Prediction alpha={alpha_peak_val:g}")
    #     else:
    #         ax1.step(ts, led_cmd, where="post", linestyle="-", label="RHC")
    #     if led_alpha0 is not None and np.isfinite(led_alpha0).any():
    #         ax1.step(ts, led_alpha0, where="post", linestyle="-.", label="Prediction alpha=0.0")
    # if led_heur is not None and np.isfinite(led_heur).any():
    #     ax1.step(ts, led_heur, where="post", linestyle=":", label="Heuristic")
    # if led_baseline is not None and np.isfinite(led_baseline).any():
    #     ax1.step(ts, led_baseline, where="post", linestyle="--", label="Baseline (perfect knowledge, alpha=0)")
    # ax1.axhline(cap, linestyle="--", label="PPFD_MAX_ABSORB")

    # ax1.set_title("Measured PPFD, predicted PPFD, LED commands, and absorbable PPFD cap")
    # ax1.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    # ax1.legend(loc="best")

    # # --- Subplot 2: cumulative DLI ---
    # if controller_mode == "heuristic":
    #     ax2.plot(ts, dli_online, label="DLI_Heuristic")
    # else:
    #     if np.isfinite(alpha_peak_val):
    #         ax2.plot(ts, dli_online, label=f"DLI_Prediction alpha={alpha_peak_val:g}")
    #     else:
    #         ax2.plot(ts, dli_online, label="DLI_RHC")
    #     if dli_alpha0 is not None and np.isfinite(dli_alpha0).any():
    #         ax2.plot(ts, dli_alpha0, linestyle="-.", label="DLI_Prediction alpha=0.0")
    # if dli_heur is not None and np.isfinite(dli_heur).any():
    #     ax2.plot(ts, dli_heur, linestyle=":", label="DLI_Heuristic")
    # if dli_baseline is not None and np.isfinite(dli_baseline).any():
    #     ax2.plot(ts, dli_baseline, linestyle="--", label="DLI_Baseline")
    # ax2.axhline(float(dli_target), linestyle="--", label="DLI_target")

    # ax2.set_title("Cumulative DLI during photoperiod")
    # ax2.set_xlabel("time")
    # ax2.set_ylabel("DLI (mol m⁻²)")
    # ax2.legend(loc="best")

    # fig.autofmt_xdate()
    # fig.tight_layout()

    # f = plots_dir / f"{base_stem}_ppfd_and_dli_two_subplots.png"
    # fig.savefig(f, dpi=150, bbox_inches="tight")
    # plt.close(fig)
    # out_files.append(str(f))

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
    Compute sunlight-only DLI from *sunrise* to the photoperiod start time (start_dt),
    using realized sunlight (PPFD_sun_real) from the CSV, with absorbable cap applied.

    Returns:
      (dli_from_sunrise_mol, sunrise_dt_aligned)

    Notes:
    - Uses mk.sunrise_by_doy_min (in minutes after midnight) if available; otherwise falls back to 06:00.
    - Aligns sunrise to the 5-minute grid (ceil).
    - If start_dt is <= sunrise, returns 0.0.
    """
    # Determine sunrise timestamp for this calendar day
    doy = int(day.dayofyear)
    sunrise_min = np.nan
    if mk.sunrise_by_doy_min is not None and 1 <= doy < len(mk.sunrise_by_doy_min):
        sunrise_min = float(mk.sunrise_by_doy_min[doy])
    if not np.isfinite(sunrise_min):
        sunrise_min = 6.0 * 60.0  # fallback

    midnight = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=0, minute=0)
    sunrise_dt = midnight + pd.Timedelta(minutes=float(sunrise_min))
    sunrise_dt_aligned = sunrise_dt.ceil(f"{CONTROL_STEP_MIN}min")

    # If photoperiod starts before sunrise, no pre-credit
    if start_dt <= sunrise_dt_aligned:
        return 0.0, sunrise_dt_aligned

    pre_end = start_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN)
    if pre_end < sunrise_dt_aligned:
        return 0.0, sunrise_dt_aligned

    idx_pre = pd.date_range(sunrise_dt_aligned, pre_end, freq=f"{CONTROL_STEP_MIN}min")
    if len(idx_pre) == 0:
        return 0.0, sunrise_dt_aligned

    w_pre = df_ppfd.reindex(idx_pre)
    if "PPFD_sun_real" not in w_pre.columns:
        raise KeyError("df_ppfd must contain 'PPFD_sun_real' column.")

    if w_pre["PPFD_sun_real"].isna().any():
        w_pre["PPFD_sun_real"] = w_pre["PPFD_sun_real"].interpolate(limit_direction="both").fillna(0.0)

    ppfd = w_pre["PPFD_sun_real"].to_numpy(dtype=float)
    ppfd_clip = np.minimum(ppfd, float(ppfd_max_absorb))
    dli_pre = float(np.sum(ppfd_clip) * DT_SECONDS / 1e6)
    return dli_pre, sunrise_dt_aligned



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
# Heuristic controller
# ----------------------------

def heuristic_led_command(
    ppfd_sun_real: float,
    dli_cum_mol: float,
    dli_target_mol: float,
    steps_left: int,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    *,
    mode: str = "remaining",
    ppfd_total_target_const: Optional[float] = None,
) -> tuple[float, float, float]:
    """
    Heuristic gap-fill controller (two modes):

    1) mode="constant":
        - Compute ONE constant required average TOTAL PPFD for the whole photoperiod:
              ppfd_total_target_const = (DLI_remaining_total * 1e6) / (N_steps_total * DT_SECONDS)
        - Then at each step do: LED = max(0, ppfd_total_target_const - sun)

        This is the "constant average" strategy.

    2) mode="remaining":
        - Recompute required average TOTAL PPFD using the *remaining DLI* and *remaining steps*:
              ppfd_total_target = (DLI_remaining_now * 1e6) / (steps_left * DT_SECONDS)
        - Then gap-fill LED to meet that average.

        This is the "uniform average with checking remaining DLI" strategy.

    Returns:
      (led_req_uncapped, ppfd_total_target, dli_remaining_now)
    """
    mode = (mode or "remaining").strip().lower()
    steps_left = max(1, int(steps_left))
    dli_remaining_now = max(0.0, float(dli_target_mol) - float(dli_cum_mol))

    if mode == "constant":
        if ppfd_total_target_const is None or not np.isfinite(ppfd_total_target_const):
            # Safe fallback to "remaining" if constant target wasn't provided
            ppfd_total_target = dli_remaining_now * 1e6 / (steps_left * DT_SECONDS)
        else:
            ppfd_total_target = float(ppfd_total_target_const)
    else:
        # default: "remaining"
        ppfd_total_target = dli_remaining_now * 1e6 / (steps_left * DT_SECONDS)

    ppfd_total_target = float(np.clip(ppfd_total_target, 0.0, float(ppfd_max_absorb)))
    led_req_uncapped = max(0.0, float(ppfd_total_target) - float(ppfd_sun_real))
    return float(led_req_uncapped), float(ppfd_total_target), float(dli_remaining_now)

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
    alpha_peak: float = 0.0,
) -> OptResult:
    """
    Greedy closed-form solver for:

        minimize    sum_t (cost_t * x_t)  +  alpha_peak * peak_penalty_scale * max_t x_t
        subject to  0 <= x_t <= u_max_t
                    (DT_SECONDS/1e6) * sum_t x_t >= required_led_mol

    Interpretation in this code:
      - x_t := supplemental LED PPFD at step t (µmol m^-2 s^-1)
      - cost_t := electricity $ cost per 1 PPFD applied for one control step (already includes dt via energy conversion)
      - alpha_peak is dimensionless; we scale it into dollars using:
            peak_penalty_scale = mean(cost_t) * H
        so alpha_peak ≈ 0.2 produces a visible peak-flattening effect without needing units.

    Greedy optimality:
      - For alpha_peak == 0, this reduces to a fractional knapsack: allocate to cheapest steps first.
      - For alpha_peak > 0, we first find the *minimum feasible peak* P (water-filling),
        then allocate within the peak cap P to the cheapest steps (cost tie-break).
        (This matches the paper-style "peak-aware" behavior, and is a good fallback when CVXPY is unavailable.)
    """
    H = len(ts_list)
    sun_clip = np.minimum(np.asarray(sun_ppfd_pred, dtype=float), float(ppfd_max_absorb))
    u_max = np.minimum(float(led_ppfd_max), np.maximum(0.0, float(ppfd_max_absorb) - sun_clip))

    dli_sun_remaining = float(np.sum(sun_clip) * DT_SECONDS / 1e6)
    required_led_mol = max(0.0, float(dli_target_mol) - (float(dli_so_far_mol) + dli_sun_remaining))
    achievable_led_mol = float(np.sum(u_max) * DT_SECONDS / 1e6)

    # Cost coefficient: $ for 1 PPFD applied for ONE control step
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, float(efficacy_umol_per_j))
    c = np.array([price_per_kwh(ts, float(flat_price_per_kwh)) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)

    led_plan = np.zeros(H, dtype=float)

    if required_led_mol <= 0.0:
        slack = float((float(dli_so_far_mol) + dli_sun_remaining) - float(dli_target_mol))
        return OptResult("optimal", 0.0, led_plan, required_led_mol, achievable_led_mol, slack, "Sun alone meets target (expected).")

    if achievable_led_mol <= 0.0:
        slack = float((float(dli_so_far_mol) + dli_sun_remaining) - float(dli_target_mol))
        return OptResult("infeasible", 0.0, led_plan, required_led_mol, achievable_led_mol, slack, "No LED headroom (all steps capped).")

    # Convert required mol to required sum of PPFD over remaining steps:
    #   sum_t x_t >= required_led_mol * 1e6 / DT_SECONDS
    required_sum_ppfd = float(required_led_mol) * 1e6 / float(DT_SECONDS)

    # If even max LED cannot meet target, saturate.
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

    # Helper: allocate required sum to cheapest steps under per-step caps
    def _allocate_cheapest(cap: np.ndarray, req_sum: float) -> np.ndarray:
        plan = np.zeros_like(cap, dtype=float)
        if req_sum <= 0:
            return plan
        order = np.argsort(c)  # cheapest first
        rem = float(req_sum)
        for idx in order:
            if rem <= 0:
                break
            take = min(float(cap[idx]), rem)
            if take > 0:
                plan[idx] = take
                rem -= take
        return plan

    if alpha_peak <= 1e-12:
        # Pure cost minimization (fractional knapsack)
        led_plan = _allocate_cheapest(u_max, required_sum_ppfd)
        peak_val = float(np.max(led_plan)) if led_plan.size else 0.0
        delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
        expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
        slack = float(expected_end_dli - float(dli_target_mol))
        obj_val = float(np.sum(c * led_plan))
        notes = "Greedy cost-min (cheapest-first)."
        return OptResult("optimal", obj_val, led_plan, required_led_mol, achievable_led_mol, slack, notes)

    # Peak-aware fallback: find minimal peak P such that sum(min(u_max, P)) >= required_sum_ppfd
    umax_max = float(np.max(u_max)) if u_max.size else 0.0
    lo, hi = 0.0, umax_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.minimum(u_max, mid))) >= required_sum_ppfd:
            hi = mid
        else:
            lo = mid
    P = hi
    cap = np.minimum(u_max, P)

    led_plan = _allocate_cheapest(cap, required_sum_ppfd)

    delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
    expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
    slack = float(expected_end_dli - float(dli_target_mol))

    peak_val = float(np.max(led_plan)) if led_plan.size else 0.0
    obj_val = float(np.sum(c * led_plan)) + alpha_peak * peak_scale * peak_val
    notes = f"Greedy peak-aware (min-peak P≈{P:.3g}, cost tie-break)."

    return OptResult("optimal", obj_val, led_plan, required_led_mol, achievable_led_mol, slack, notes)





def solve_min_cost_led_plan_cvxpy(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,  # length H, includes current step as real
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
    CVXPY implementation for:

        minimize    sum_t (cost_t * x_t)  +  alpha_peak * peak_penalty_scale * max_t x_t
        subject to  0 <= x_t <= u_max_t
                    (DT_SECONDS/1e6) * sum_t x_t >= required_led_mol

    Where:
      - x_t := supplemental LED PPFD (µmol m^-2 s^-1)
      - cost_t := $ for 1 PPFD applied for one control step (includes dt via energy conversion)
      - alpha_peak is dimensionless; peak_penalty_scale = mean(cost_t) * H (to make alpha values like 0.2 visible)

    This matches your request:
      - alpha=0.0 => pure cost-min (TOU/flat pricing)
      - alpha>0   => cost-min with an explicit peak penalty (flattening LED peaks)
    """
    if cp is None:
        raise ImportError("cvxpy is not installed. Install it (e.g., `pip install cvxpy`) or use the greedy fallback.")

    H = len(ts_list)
    sun_clip = np.minimum(np.asarray(sun_ppfd_pred, dtype=float), float(ppfd_max_absorb))
    u_max = np.minimum(float(led_ppfd_max), np.maximum(0.0, float(ppfd_max_absorb) - sun_clip))

    dli_sun_remaining = float(np.sum(sun_clip) * DT_SECONDS / 1e6)
    required_led_mol = max(0.0, float(dli_target_mol) - (float(dli_so_far_mol) + dli_sun_remaining))
    achievable_led_mol = float(np.sum(u_max) * DT_SECONDS / 1e6)

    # Cost coefficient: $ for 1 PPFD applied for ONE control step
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

    # ---- CVXPY LP with peak penalty ----
    x = cp.Variable(H)
    p = cp.Variable()  # peak

    constraints = [
        x >= 0,
        x <= u_max,
        (DT_SECONDS / 1e6) * cp.sum(x) >= required_led_mol,
        p >= 0,
        x <= p,
    ]

    objective = cp.Minimize(cp.sum(cp.multiply(c, x)) + alpha_peak * peak_scale * p)
    prob = cp.Problem(objective, constraints)

    solver_chain: List[Optional[str]] = [solver] if solver else ["ECOS", "CLARABEL", "SCS", "OSQP"]
    last_err: Optional[Exception] = None
    for s in solver_chain:
        try:
            if s is None:
                continue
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
        fallback = solve_min_cost_led_plan_greedy(
            ts_list=ts_list,
            sun_ppfd_pred=sun_ppfd_pred,
            dli_so_far_mol=dli_so_far_mol,
            dli_target_mol=dli_target_mol,
            led_ppfd_max=led_ppfd_max,
            ppfd_max_absorb=ppfd_max_absorb,
            flat_price_per_kwh=flat_price_per_kwh,
            efficacy_umol_per_j=efficacy_umol_per_j,
            alpha_peak=alpha_peak,
        )
        fallback.notes = notes + " Falling back to greedy. " + fallback.notes
        return fallback

    led_plan = np.asarray(x.value, dtype=float).reshape(-1)
    led_plan = np.clip(led_plan, 0.0, u_max)

    delivered_mol = float(np.sum(led_plan) * DT_SECONDS / 1e6)
    expected_end_dli = float(dli_so_far_mol) + dli_sun_remaining + delivered_mol
    slack = float(expected_end_dli - float(dli_target_mol))

    peak_val = float(np.max(led_plan)) if led_plan.size else 0.0
    obj_val = float(np.sum(c * led_plan)) + alpha_peak * peak_scale * peak_val

    notes = "CVXPY (cost+peak)."
    return OptResult("optimal", obj_val, led_plan, required_led_mol, achievable_led_mol, slack, notes)




def solve_min_cost_led_plan(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,
    dli_so_far_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
    alpha_peak: float = 0.0,
    *,
    prefer_cvxpy: bool = True,
) -> OptResult:
    """
    Unified entry point: uses CVXPY if available (and prefer_cvxpy=True), otherwise uses the greedy solver.
    """
    if prefer_cvxpy and cp is not None:
        return solve_min_cost_led_plan_cvxpy(
            ts_list=ts_list,
            sun_ppfd_pred=sun_ppfd_pred,
            dli_so_far_mol=dli_so_far_mol,
            dli_target_mol=dli_target_mol,
            led_ppfd_max=led_ppfd_max,
            ppfd_max_absorb=ppfd_max_absorb,
            flat_price_per_kwh=flat_price_per_kwh,
            efficacy_umol_per_j=efficacy_umol_per_j,
            alpha_peak=alpha_peak,
        )
    return solve_min_cost_led_plan_greedy(
        ts_list=ts_list,
        sun_ppfd_pred=sun_ppfd_pred,
        dli_so_far_mol=dli_so_far_mol,
        dli_target_mol=dli_target_mol,
        led_ppfd_max=led_ppfd_max,
        ppfd_max_absorb=ppfd_max_absorb,
        flat_price_per_kwh=flat_price_per_kwh,
        efficacy_umol_per_j=efficacy_umol_per_j,
        alpha_peak=alpha_peak,
    )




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
    dli_initial_mol: float = 0.0,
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

    # Reuse the same min-cost LP solver, but with perfect sun "forecast"
    opt = solve_min_cost_led_plan(
        ts_list=ts_full,
        sun_ppfd_pred=sun_ppfd_real,
        dli_so_far_mol=float(dli_initial_mol),
        dli_target_mol=float(dli_target_mol),
        led_ppfd_max=float(led_ppfd_max),
        ppfd_max_absorb=float(ppfd_max_absorb),
        flat_price_per_kwh=float(flat_price_per_kwh),
        efficacy_umol_per_j=float(efficacy_umol_per_j),
        alpha_peak=0.0,
    )

    led = np.asarray(opt.led_plan, dtype=float).copy()

    # Enforce hard constraints with REAL sun (safety clip)
    sun_clip = np.minimum(sun_ppfd_real, float(ppfd_max_absorb))
    cap_remaining = np.maximum(0.0, float(ppfd_max_absorb) - sun_clip)
    led = np.maximum(0.0, np.minimum(led, float(led_ppfd_max), cap_remaining))

    ppfd_total = np.minimum(sun_ppfd_real + led, float(ppfd_max_absorb))
    dli_inc = ppfd_total * DT_SECONDS / 1e6
    dli_cum = float(dli_initial_mol) + np.cumsum(dli_inc)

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
    model_path = resolve_input_path(MODEL_PATH)
    raw_obj, mk = load_markov_model(model_path)
    print_model_structure(raw_obj)

    # Load NSRDB GHI and compute real sunlight PPFD
    csv_path = resolve_input_path(NSRDB_CSV_PATH)
    df = load_nsrdb_5min(csv_path)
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
        alpha_peak = safe_float(prompt_with_default("Peak penalty alpha (>=0; 0 disables peak penalty)", "0.0"), 0.0)
        heuristic_mode = prompt_with_default("Heuristic mode (constant|remaining)", "constant").strip().lower()
        if heuristic_mode not in ("constant", "remaining"):
            print(f"[WARN] Unknown heuristic_mode '{heuristic_mode}', using 'constant'.")
            heuristic_mode = "constant"





        
        # Controller selection
        control_mode_in = prompt_with_default(
            "Controller mode (rhc=Markov+cost, heuristic=instant gap-fill, compare=run rhc+heuristic in parallel; append _sunrise to credit sunrise->start sunlight DLI)",
            "rhc",
        ).strip().lower()

        sunrise_credit = control_mode_in.endswith("_sunrise")
        base_mode = control_mode_in[:-8] if sunrise_credit else control_mode_in  # strip "_sunrise"

        if base_mode not in ("rhc", "heuristic", "compare"):
            print(f"[WARN] Unknown controller mode '{control_mode_in}'. Falling back to 'rhc'.")
            base_mode = "rhc"
            sunrise_credit = False

        # Full mode string saved to logs
        control_mode = base_mode + ("_sunrise" if sunrise_credit else "")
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


        # Show which pricing model is active
        if TOU_PRICE_PER_KWH is not None:
            print("[INFO] TOU pricing ACTIVE. Hourly $/kWh (0..23):")
            print("       " + ", ".join([f"{v:.4g}" for v in TOU_PRICE_PER_KWH]))
            print(f"[INFO] TOU min={min(TOU_PRICE_PER_KWH):.4g}, max={max(TOU_PRICE_PER_KWH):.4g}")
        else:
            print(f"[INFO] Flat electricity price ACTIVE: {flat_price:.4g} $/kWh")

        efficacy = safe_float(
            prompt_with_default("LED efficacy (µmol/J)", str(LED_EFFICACY_UMOL_PER_J_DEFAULT)),
            LED_EFFICACY_UMOL_PER_J_DEFAULT,
        )

        # Optional: date range (keeps runs fast; Enter for full range)
        min_date = df.index.min().date().isoformat()
        max_date = df.index.max().date().isoformat()
        sim_start = prompt_with_default("Simulation start date (YYYY-MM-DD)", min_date)
        sim_end = prompt_with_default("Simulation end date (YYYY-MM-DD)", max_date)
        
    else:
               # ===== Runtime inputs (hard-coded defaults; no prompts) =====
        start_hhmm = "04:30"
        photoperiod_hours = 16.0
        dli_target = 17.0
        led_ppfd_max = 300.0
        ppfd_max_absorb = 500.0
        alpha_peak = 0.2  # Peak penalty alpha (>=0). 0 disables peak penalty.
        heuristic_mode = "remaining"  # "constant" or "remaining"

        # Controller selection (hard-coded default)
        # Allowed: "rhc", "heuristic", "compare", and each can be suffixed with "_sunrise"
        control_mode_in = "compare"   # e.g., "rhc", "heuristic", "compare", "compare_sunrise"
        control_mode_in = control_mode_in.strip().lower()

        sunrise_credit = control_mode_in.endswith("_sunrise")
        base_mode = control_mode_in[:-8] if sunrise_credit else control_mode_in  # strip "_sunrise"

        if base_mode not in ("rhc", "heuristic", "compare"):
            print(f"[WARN] Unknown controller mode '{control_mode_in}'. Falling back to 'rhc'.")
            base_mode = "rhc"
            sunrise_credit = False

        # Full mode string saved to logs
        control_mode = base_mode + ("_sunrise" if sunrise_credit else "")

        # Plot saving
        save_plots = SAVE_PLOTS_DEFAULT

        # Flat price still defined (can be used as fallback if TOU parsing fails)
        flat_price = ELECTRICITY_PRICE_PER_KWH_DEFAULT

        # ---- TOU enabled by default ----
        use_tou = True
        TOU_PRICE_PER_KWH = None

        # Fixed 24-hour TOU list (same as your example)
        s_list = (
            "0.10,0.10,0.10,0.10,0.10,0.10,0.10,"  # Off-peak (00–06)
            "0.14,0.14,0.14,0.14,0.14,0.14,0.14,0.14,0.14,"  # Shoulder (07–15)
            "0.20,0.20,0.20,0.20,0.20,"  # Peak (16–20)
            "0.14,0.14,0.14"  # Shoulder (21–23)
        )
        try:
            TOU_PRICE_PER_KWH = parse_24_hourly_prices(s_list) if use_tou else None
            if TOU_PRICE_PER_KWH is not None:
                assert len(TOU_PRICE_PER_KWH) == 24
        except Exception as e:
            print(f"[WARN] Invalid TOU list: {e}. Falling back to flat price.")
            TOU_PRICE_PER_KWH = None
            use_tou = False

        # Show which pricing model is active (optional; keep if you want logs)
        if TOU_PRICE_PER_KWH is not None:
            print("[INFO] TOU pricing ACTIVE. Hourly $/kWh (0..23):")
            print("       " + ", ".join([f"{v:.4g}" for v in TOU_PRICE_PER_KWH]))
            print(f"[INFO] TOU min={min(TOU_PRICE_PER_KWH):.4g}, max={max(TOU_PRICE_PER_KWH):.4g}")
        else:
            print(f"[INFO] Flat electricity price ACTIVE: {flat_price:.4g} $/kWh")

        # LED efficacy
        efficacy = LED_EFFICACY_UMOL_PER_J_DEFAULT

        # Full date range by default (or hard-code a smaller window for faster runs)
        min_date = "2024-01-01"
        max_date = "2024-01-05"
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
        # Sunrise-credit initial DLI (sunlight-only from sunrise -> photoperiod start)
        dli_initial_from_sunrise = 0.0
        sunrise_ts = pd.NaT
        if sunrise_credit:
            try:
                dli_initial_from_sunrise, sunrise_ts = compute_dli_from_sunrise_to_start(
                    df_ppfd=df,
                    mk=mk,
                    day=day,
                    start_dt=start_dt,
                    ppfd_max_absorb=float(ppfd_max_absorb),
                )
            except Exception as e:
                print(f"[WARN] Failed to compute sunrise-credit DLI for {day.date()}: {e}")
                dli_initial_from_sunrise = 0.0
                sunrise_ts = pd.NaT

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

        dli_cum = float(dli_initial_from_sunrise)
        led_energy_kwh = 0.0
        led_cost = 0.0
        sum_led_ppfd_dt = 0.0
        infeasible_any = False
        clipped_any = False

        # Extra accumulators for heuristic comparison (used when base_mode == 'compare')
        dli_cum_heur = float(dli_initial_from_sunrise)
        led_energy_kwh_heur = 0.0
        led_cost_heur = 0.0
        sum_led_ppfd_dt_heur = 0.0
        infeasible_any_heur = False
        clipped_any_heur = False

                # Heuristic constant target (used when heuristic_mode == "constant")
        ppfd_total_target_const = max(0.0, float(dli_target) - float(dli_initial_from_sunrise)) * 1e6 / (H * DT_SECONDS)
        ppfd_total_target_const = float(np.clip(ppfd_total_target_const, 0.0, float(ppfd_max_absorb)))

        # If alpha_peak > 0, also run a parallel RHC with alpha=0.0 (cost-only) to visualize alpha's effect.
        run_alpha_compare = (base_mode in ("rhc", "compare")) and (float(alpha_peak) > 1e-12)
        dli_cum_alpha0 = float(dli_initial_from_sunrise)
        led_energy_kwh_alpha0 = 0.0
        led_cost_alpha0 = 0.0
        sum_led_ppfd_dt_alpha0 = 0.0
        infeasible_any_alpha0 = False
        clipped_any_alpha0 = False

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


            # Choose controller(s)
            # In 'compare' mode we run BOTH:
            #   - RHC (Markov + TOU cost optimization) as the primary controller (logged in the original columns)
            #   - Heuristic (instant gap-fill) as a parallel baseline-like online controller (logged in *_heuristic columns)

            # Common absorbable headroom with REAL sun (sun itself is capped in PPFD_total)
            cap_remaining = max(0.0, ppfd_max_absorb - min(ppfd_sun_real, ppfd_max_absorb))

            # Electricity price for this step (used by both, and by baseline)
            p_kwh = price_per_kwh(t, flat_price)

            # Defaults for primary (logged) controller outputs
            led_cmd = 0.0
            ppfd_total = min(ppfd_sun_real + led_cmd, ppfd_max_absorb)
            dli_inc = 0.0
            e_kwh = 0.0
            c_cost = 0.0
            ppfd_total_target = float("nan")

            opt_status = "n/a"
            opt_objective = float("nan")
            opt_required_led_mol = float("nan")
            opt_achievable_led_mol = float("nan")
            opt_dli_slack_mol = float("nan")
            opt_notes = ""

            # Defaults for heuristic-comparison columns (filled in 'heuristic' and 'compare' modes)
            led_cmd_heur = float("nan")
            ppfd_total_heur = float("nan")
            dli_inc_heur = float("nan")
            dli_cum_heur_log = float("nan")
            ppfd_total_target_heur = float("nan")
            e_kwh_heur = float("nan")
            c_cost_heur = float("nan")

            # Defaults for alpha=0 (cost-only) parallel RHC (used when alpha_peak > 0)
            led_cmd_alpha0 = float("nan")
            ppfd_total_alpha0 = float("nan")
            dli_inc_alpha0 = float("nan")
            dli_cum_alpha0_log = float("nan")
            e_kwh_alpha0 = float("nan")
            c_cost_alpha0 = float("nan")
            opt_status_alpha0 = "n/a"
            opt_objective_alpha0 = float("nan")
            opt_notes_alpha0 = ""

            # ---- Primary controller: RHC (Markov + min-cost) ----
            if base_mode in ("rhc", "compare"):
                # Optimize LED plan on remaining horizon (expected)
                opt = solve_min_cost_led_plan(
                    ts_list=ts_rem,
                    sun_ppfd_pred=sun_pred,
                    dli_so_far_mol=dli_cum,
                    dli_target_mol=dli_target,
                    led_ppfd_max=led_ppfd_max,
                    ppfd_max_absorb=ppfd_max_absorb,
                    flat_price_per_kwh=flat_price,
                    efficacy_umol_per_j=efficacy,
                    alpha_peak=alpha_peak,
                )

                led_req_uncapped = float(opt.led_plan[0]) if len(opt.led_plan) else 0.0

                # Record diagnostics
                opt_status = opt.status
                opt_objective = opt.objective
                opt_required_led_mol = opt.required_led_mol
                opt_achievable_led_mol = opt.achievable_led_mol
                opt_dli_slack_mol = opt.dli_slack_mol
                opt_notes = opt.notes

                if opt.status != "optimal":
                    infeasible_any = True

                # Enforce hard constraints with REAL sun
                led_cmd = max(0.0, min(led_req_uncapped, led_ppfd_max, cap_remaining))
                if led_cmd + 1e-9 < led_req_uncapped:
                    clipped_any = True

                ppfd_total = min(ppfd_sun_real + led_cmd, ppfd_max_absorb)
                dli_inc = ppfd_total * DT_SECONDS / 1e6
                dli_cum += dli_inc

                e_kwh = led_energy_kwh_from_ppfd(led_cmd, DT_SECONDS, efficacy)
                c_cost = e_kwh * p_kwh
                led_energy_kwh += e_kwh
                led_cost += c_cost
                sum_led_ppfd_dt += led_cmd * DT_SECONDS

                # ---- Optional parallel RHC with alpha=0.0 (cost-only) for alpha comparison ----
                if run_alpha_compare:
                    opt0 = solve_min_cost_led_plan(
                        ts_list=ts_rem,
                        sun_ppfd_pred=sun_pred,
                        dli_so_far_mol=dli_cum_alpha0,
                        dli_target_mol=dli_target,
                        led_ppfd_max=led_ppfd_max,
                        ppfd_max_absorb=ppfd_max_absorb,
                        flat_price_per_kwh=flat_price,
                        efficacy_umol_per_j=efficacy,
                        alpha_peak=0.0,
                    )

                    led_req_uncapped0 = float(opt0.led_plan[0]) if len(opt0.led_plan) else 0.0
                    opt_status_alpha0 = opt0.status
                    opt_objective_alpha0 = opt0.objective
                    opt_notes_alpha0 = opt0.notes
                    if opt0.status != "optimal":
                        infeasible_any_alpha0 = True

                    led_cmd_alpha0 = max(0.0, min(led_req_uncapped0, led_ppfd_max, cap_remaining))
                    if led_cmd_alpha0 + 1e-9 < led_req_uncapped0:
                        clipped_any_alpha0 = True

                    ppfd_total_alpha0 = min(ppfd_sun_real + led_cmd_alpha0, ppfd_max_absorb)
                    dli_inc_alpha0 = ppfd_total_alpha0 * DT_SECONDS / 1e6
                    dli_cum_alpha0 += dli_inc_alpha0
                    dli_cum_alpha0_log = float(dli_cum_alpha0)

                    e_kwh_alpha0 = led_energy_kwh_from_ppfd(led_cmd_alpha0, DT_SECONDS, efficacy)
                    c_cost_alpha0 = e_kwh_alpha0 * p_kwh
                    led_energy_kwh_alpha0 += e_kwh_alpha0
                    led_cost_alpha0 += c_cost_alpha0
                    sum_led_ppfd_dt_alpha0 += led_cmd_alpha0 * DT_SECONDS

            # ---- Primary controller: Heuristic ----
            elif base_mode == "heuristic":
                steps_left = H - i
                led_req_uncapped, ppfd_total_target, dli_remaining = heuristic_led_command(
                    ppfd_sun_real=ppfd_sun_real,
                    dli_cum_mol=dli_cum,
                    dli_target_mol=dli_target,
                    steps_left=steps_left,
                    led_ppfd_max=led_ppfd_max,
                    ppfd_max_absorb=ppfd_max_absorb,
                    mode=heuristic_mode,
                    ppfd_total_target_const=ppfd_total_target_const,
                )

                led_cmd = max(0.0, min(float(led_req_uncapped), led_ppfd_max, cap_remaining))
                if np.isfinite(led_req_uncapped) and led_cmd + 1e-9 < float(led_req_uncapped) and (dli_target - dli_cum) > 1e-9:
                    infeasible_any = True
                if np.isfinite(led_req_uncapped) and led_cmd + 1e-9 < float(led_req_uncapped):
                    clipped_any = True

                ppfd_total = min(ppfd_sun_real + led_cmd, ppfd_max_absorb)
                dli_inc = ppfd_total * DT_SECONDS / 1e6
                dli_cum += dli_inc

                e_kwh = led_energy_kwh_from_ppfd(led_cmd, DT_SECONDS, efficacy)
                c_cost = e_kwh * p_kwh
                led_energy_kwh += e_kwh
                led_cost += c_cost
                sum_led_ppfd_dt += led_cmd * DT_SECONDS

                opt_status = "heuristic"
                opt_objective = 0.0
                opt_required_led_mol = float("nan")
                opt_achievable_led_mol = float("nan")
                opt_dli_slack_mol = float("nan")
                opt_notes = f"Heuristic({heuristic_mode}) gap-fill"

                # For convenience, mirror heuristic into comparison columns too
                led_cmd_heur = float(led_cmd)
                ppfd_total_heur = float(ppfd_total)
                dli_inc_heur = float(dli_inc)
                dli_cum_heur_log = float(dli_cum)
                ppfd_total_target_heur = float(ppfd_total_target)
                e_kwh_heur = float(e_kwh)
                c_cost_heur = float(c_cost)

            # ---- Parallel heuristic in compare mode (primary already computed as RHC above) ----
            if base_mode == "compare":
                steps_left = H - i
                led_req_uncapped_h, ppfd_total_target_h, dli_remaining_h = heuristic_led_command(
                    ppfd_sun_real=ppfd_sun_real,
                    dli_cum_mol=dli_cum_heur,
                    dli_target_mol=dli_target,
                    steps_left=steps_left,
                    led_ppfd_max=led_ppfd_max,
                    ppfd_max_absorb=ppfd_max_absorb,
                    mode=heuristic_mode,
                    ppfd_total_target_const=ppfd_total_target_const,
                )

                led_cmd_heur = max(0.0, min(float(led_req_uncapped_h), led_ppfd_max, cap_remaining))
                if np.isfinite(led_req_uncapped_h) and led_cmd_heur + 1e-9 < float(led_req_uncapped_h) and (dli_target - dli_cum_heur) > 1e-9:
                    infeasible_any_heur = True
                if np.isfinite(led_req_uncapped_h) and led_cmd_heur + 1e-9 < float(led_req_uncapped_h):
                    clipped_any_heur = True

                ppfd_total_heur = min(ppfd_sun_real + led_cmd_heur, ppfd_max_absorb)
                dli_inc_heur = ppfd_total_heur * DT_SECONDS / 1e6
                dli_cum_heur += dli_inc_heur
                dli_cum_heur_log = float(dli_cum_heur)
                ppfd_total_target_heur = float(ppfd_total_target_h)

                e_kwh_heur = led_energy_kwh_from_ppfd(led_cmd_heur, DT_SECONDS, efficacy)
                c_cost_heur = e_kwh_heur * p_kwh
                led_energy_kwh_heur += e_kwh_heur
                led_cost_heur += c_cost_heur
                sum_led_ppfd_dt_heur += led_cmd_heur * DT_SECONDS

            rows.append({
                "timestamp": t,
                "month": int(t.month),
                "doy": int(t.dayofyear),
                "zone_key_month": zone_key[0],
                "zone_key_dayflag": zone_key[1],
                "zone": zone_code,  # -1 night, 0..3 daylight segments
                "controller_mode": control_mode,
                "alpha_peak": float(alpha_peak),
                "heuristic_mode": str(heuristic_mode),
                "sunrise_timestamp": str(sunrise_ts) if pd.notna(sunrise_ts) else "",
                "DLI_initial_from_sunrise": float(dli_initial_from_sunrise),
                
                "heuristic_ppfd_total_target": ppfd_total_target,
                "PPFD_sun_real": ppfd_sun_real,
                "PPFD_sun_predicted": ppfd_sun_pred_for_step,
                "LED_PPFD_command": led_cmd,
                "PPFD_total_applied": ppfd_total,
                "PPFD_MAX_ABSORB": float(ppfd_max_absorb),
                "DLI_increment": dli_inc,
                "DLI_cumulative": dli_cum,
                "DLI_remaining_to_target": max(0.0, dli_target - dli_cum),
                "opt_status": opt_status,
                "opt_objective": opt_objective,
                "opt_required_led_mol": opt_required_led_mol,
                "opt_achievable_led_mol": opt_achievable_led_mol,
                "opt_dli_slack_mol": opt_dli_slack_mol,
                "opt_notes": opt_notes,
                "electricity_price_per_kwh": p_kwh,
                "led_energy_kwh_step": e_kwh,
                "led_cost_step": c_cost,
                # alpha=0.0 parallel RHC (filled when alpha_peak > 0 and base_mode in {rhc, compare})
                "LED_PPFD_command_alpha0": led_cmd_alpha0,
                "PPFD_total_applied_alpha0": ppfd_total_alpha0,
                "DLI_increment_alpha0": dli_inc_alpha0,
                "DLI_cumulative_alpha0": dli_cum_alpha0_log,
                "led_energy_kwh_step_alpha0": e_kwh_alpha0,
                "led_cost_step_alpha0": c_cost_alpha0,
                "opt_status_alpha0": opt_status_alpha0,
                "opt_objective_alpha0": opt_objective_alpha0,
                "opt_notes_alpha0": opt_notes_alpha0,

                # Heuristic (comparison) signals (filled in heuristic/compare modes)
                "heuristic_ppfd_total_target_heuristic": ppfd_total_target_heur,
                "LED_PPFD_heuristic": led_cmd_heur,
                "PPFD_total_heuristic": ppfd_total_heur,
                "DLI_increment_heuristic": dli_inc_heur,
                "DLI_cumulative_heuristic": dli_cum_heur_log,
                "led_energy_kwh_step_heuristic": e_kwh_heur,
                "led_cost_step_heuristic": c_cost_heur,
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
                dli_initial_mol=float(dli_initial_from_sunrise),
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
        dli_achieved_alpha0 = float(log_df["DLI_cumulative_alpha0"].iloc[-1]) if run_alpha_compare and "DLI_cumulative_alpha0" in log_df.columns and np.isfinite(log_df["DLI_cumulative_alpha0"].iloc[-1]) else float("nan")
        total_LED_energy_kWh_alpha0 = float(led_energy_kwh_alpha0) if run_alpha_compare else float("nan")
        total_electricity_cost_alpha0 = float(led_cost_alpha0) if run_alpha_compare else float("nan")
        total_supplemental_PPFD_dt_umol_m2_alpha0 = float(sum_led_ppfd_dt_alpha0) if run_alpha_compare else float("nan")
        any_infeasible_steps_alpha0 = bool(infeasible_any_alpha0) if run_alpha_compare else False
        any_absorb_cap_clipping_alpha0 = bool(clipped_any_alpha0) if run_alpha_compare else False
        dli_achieved_heuristic = float(log_df["DLI_cumulative_heuristic"].iloc[-1]) if "DLI_cumulative_heuristic" in log_df.columns and np.isfinite(log_df["DLI_cumulative_heuristic"].iloc[-1]) else float("nan")
        # Totals for heuristic controller (only meaningful in compare/heuristic modes)
        total_LED_energy_kWh_heuristic = float(led_energy_kwh_heur) if base_mode == "compare" else (float(led_energy_kwh) if base_mode == "heuristic" else float("nan"))
        total_electricity_cost_heuristic = float(led_cost_heur) if base_mode == "compare" else (float(led_cost) if base_mode == "heuristic" else float("nan"))
        total_supplemental_PPFD_dt_umol_m2_heuristic = float(sum_led_ppfd_dt_heur) if base_mode == "compare" else (float(sum_led_ppfd_dt) if base_mode == "heuristic" else float("nan"))
        any_infeasible_steps_heuristic = bool(infeasible_any_heur) if base_mode == "compare" else (bool(infeasible_any) if base_mode == "heuristic" else False)
        any_absorb_cap_clipping_heuristic = bool(clipped_any_heur) if base_mode == "compare" else (bool(clipped_any) if base_mode == "heuristic" else False)
        dli_shortfall = max(0.0, dli_target - dli_achieved)
        dli_overshoot = max(0.0, dli_achieved - dli_target)

        fname = f"log_{start_dt.strftime('%Y%m%d')}_{sh:02d}{sm:02d}_dur{photoperiod_hours:g}h_{control_mode}.csv"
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
            "sunrise_timestamp": str(sunrise_ts) if pd.notna(sunrise_ts) else "",
            "DLI_initial_from_sunrise": float(dli_initial_from_sunrise),
            "photoperiod_duration_hours": float(photoperiod_hours),
            "controller_mode": control_mode,
            "alpha_peak": float(alpha_peak),
            "heuristic_mode": str(heuristic_mode),
            "DLI_target": float(dli_target),
            "DLI_achieved": dli_achieved,
            "DLI_shortfall": dli_shortfall,
            "DLI_overshoot": dli_overshoot,
            "total_LED_energy_kWh": float(led_energy_kwh),
            "total_electricity_cost_$": float(led_cost),
            # rhc controller
            "Prediction_DLI_achieved": dli_achieved,
            "Prediction_total_LED_energy_kWh": float(led_energy_kwh),
            "Prediction_total_electricity_cost_$": float(led_cost),
            "Prediction_total_supplemental_PPFD_dt_umol_m2": float(sum_led_ppfd_dt),

            # Parallel RHC alpha=0.0 totals (only filled when alpha_peak > 0)
            "rhc_alpha0_DLI_achieved": float(dli_achieved_alpha0),
            "rhc_alpha0_total_LED_energy_kWh": float(total_LED_energy_kWh_alpha0),
            "rhc_alpha0_total_electricity_cost_$": float(total_electricity_cost_alpha0),
            "rhc_alpha0_total_supplemental_PPFD_dt_umol_m2": float(total_supplemental_PPFD_dt_umol_m2_alpha0),
            "rhc_alpha0_any_infeasible_steps": bool(any_infeasible_steps_alpha0),
            "rhc_alpha0_any_absorb_cap_clipping": bool(any_absorb_cap_clipping_alpha0),
            "rhc_cost_delta_alpha_minus_alpha0_$": float(led_cost - total_electricity_cost_alpha0) if np.isfinite(total_electricity_cost_alpha0) else float("nan"),

            # Heuristic controller totals (filled when base_mode == "compare" or "heuristic")
            "heuristic_DLI_achieved": float(dli_achieved_heuristic),
            "heuristic_total_LED_energy_kWh": float(total_LED_energy_kWh_heuristic),
            "heuristic_total_electricity_cost_$": float(total_electricity_cost_heuristic),
            "heuristic_total_supplemental_PPFD_dt_umol_m2": float(total_supplemental_PPFD_dt_umol_m2_heuristic),
            "heuristic_any_infeasible_steps": bool(any_infeasible_steps_heuristic),
            "heuristic_any_absorb_cap_clipping": bool(any_absorb_cap_clipping_heuristic),
            "rhc_minus_heuristic_cost_$": float(led_cost - total_electricity_cost_heuristic) if np.isfinite(total_electricity_cost_heuristic) else float("nan"),
            "baseline_DLI_achieved": float(baseline_dli_achieved),
            "baseline_total_LED_energy_kWh": float(baseline_led_energy_kwh),
            "baseline_total_electricity_cost_$": float(baseline_led_cost),
            "baseline_total_supplemental_PPFD_dt_umol_m2": float(baseline_sum_led_ppfd_dt),
            "online_minus_baseline_cost_$": float(led_cost - baseline_led_cost) if np.isfinite(baseline_led_cost) else float("nan"),
            "heuristic_minus_baseline_cost_$": float(total_electricity_cost_heuristic - baseline_led_cost) if np.isfinite(total_electricity_cost_heuristic) and np.isfinite(baseline_led_cost) else float("nan"),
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
    # ---- Add per-method totals + cost-efficiency columns (wide format) ----
    # Unprefixed totals are the RHC (Markov+cost) controller.
    # Supplemental "PPFD_dt_umol_m2" is sum(LED_PPFD * dt_seconds) with units µmol m^-2;
    # divide by 1e6 to get supplemental DLI in mol m^-2 contributed by LED.
    def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
        den2 = den.replace({0: np.nan})
        return num / den2

    method_specs = [
        ("rhc", "total_electricity_cost_$", "total_LED_energy_kWh", "total_supplemental_PPFD_dt_umol_m2"),
        ("rhc_alpha0", "rhc_alpha0_total_electricity_cost_$", "rhc_alpha0_total_LED_energy_kWh", "rhc_alpha0_total_supplemental_PPFD_dt_umol_m2"),
        ("heuristic", "heuristic_total_electricity_cost_$", "heuristic_total_LED_energy_kWh", "heuristic_total_supplemental_PPFD_dt_umol_m2"),
        ("baseline", "baseline_total_electricity_cost_$", "baseline_total_LED_energy_kWh", "baseline_total_supplemental_PPFD_dt_umol_m2"),
    ]

    for prefix, cost_col, energy_col, supp_col in method_specs:
        if cost_col in summary_df.columns and energy_col in summary_df.columns and supp_col in summary_df.columns:
            supp_mol_col = f"{prefix}_supplemental_DLI_mol_m2"
            summary_df[supp_mol_col] = summary_df[supp_col] / 1e6

            summary_df[f"{prefix}_avg_price_$per_kWh"] = _safe_div(summary_df[cost_col], summary_df[energy_col])
            summary_df[f"{prefix}_cost_per_supp_mol_$per_mol"] = _safe_div(summary_df[cost_col], summary_df[supp_mol_col])
            summary_df[f"{prefix}_energy_per_supp_mol_kWh_per_mol"] = _safe_div(summary_df[energy_col], summary_df[supp_mol_col])

    # Savings vs baseline (positive means cheaper than baseline)
    if "baseline_total_electricity_cost_$" in summary_df.columns and "total_electricity_cost_$" in summary_df.columns:
        summary_df["rhc_cost_savings_vs_baseline_$"] = summary_df["baseline_total_electricity_cost_$"] - summary_df["total_electricity_cost_$"]
        summary_df["rhc_cost_savings_vs_baseline_pct"] = 100.0 * _safe_div(
            summary_df["rhc_cost_savings_vs_baseline_$"],
            summary_df["baseline_total_electricity_cost_$"],
        )

    if "baseline_total_electricity_cost_$" in summary_df.columns and "heuristic_total_electricity_cost_$" in summary_df.columns:
        summary_df["heuristic_cost_savings_vs_baseline_$"] = summary_df["baseline_total_electricity_cost_$"] - summary_df["heuristic_total_electricity_cost_$"]
        summary_df["heuristic_cost_savings_vs_baseline_pct"] = 100.0 * _safe_div(
            summary_df["heuristic_cost_savings_vs_baseline_$"],
            summary_df["baseline_total_electricity_cost_$"],
        )

    # ---- Add a TOTAL row (sums of numeric columns), plus ratios recomputed from totals ----
    if not summary_df.empty:
        numeric_cols = summary_df.select_dtypes(include=[np.number]).columns.tolist()
        total_row = {col: "" for col in summary_df.columns}
        total_row["date"] = "TOTAL"
        total_row["controller_mode"] = "ALL"
        for col in numeric_cols:
            total_row[col] = float(summary_df[col].sum(skipna=True))

        def _total_ratio(num_key: str, den_key: str) -> float:
            num = float(total_row.get(num_key, float("nan")))
            den = float(total_row.get(den_key, float("nan")))
            if not np.isfinite(num) or not np.isfinite(den) or den == 0.0:
                return float("nan")
            return num / den

        # Recompute per-method efficiencies from totals
        for prefix, cost_col, energy_col, supp_col in method_specs:
            supp_mol_key = f"{prefix}_supplemental_DLI_mol_m2"
            if supp_col in total_row:
                total_row[supp_mol_key] = float(total_row[supp_col]) / 1e6 if np.isfinite(float(total_row[supp_col])) else float("nan")
                total_row[f"{prefix}_avg_price_$per_kWh"] = _total_ratio(cost_col, energy_col)
                total_row[f"{prefix}_cost_per_supp_mol_$per_mol"] = _total_ratio(cost_col, supp_mol_key)
                total_row[f"{prefix}_energy_per_supp_mol_kWh_per_mol"] = _total_ratio(energy_col, supp_mol_key)

        summary_df = pd.concat([summary_df, pd.DataFrame([total_row])], ignore_index=True)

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