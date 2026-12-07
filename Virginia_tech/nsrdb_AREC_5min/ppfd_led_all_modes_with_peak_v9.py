#!/usr/bin/env python3
"""
Greenhouse lighting controller with Markov sunlight forecasting + constrained LED optimization.

This script supports multiple modes:
- rhc:          Receding-horizon control (Markov forecast) minimizing electricity cost.
- heuristic:    Simple gap-fill (no optimization).
- compare:      Runs rhc + heuristic in parallel (logs both), plus perfect-knowledge baseline.
- rhc_sunrise / heuristic_sunrise / compare_sunrise:
               Same as above, but DLI is credited from sunrise->photoperiod start using REAL sunlight.
- rhc_peak / rhc_peak_sunrise:
               Same as rhc but implements the paper-style peak penalty:
                   min   sum_t (c_t * u_t) + alpha * ||u||_inf
                   s.t.  DLI_end >= target, 0 <= u_t <= u_max(t)
               where u_t is LED PPFD. alpha trades off total cost vs peak PPFD (peak power).

Notes on the "attached formula":
- In the paper objective: min Σ x_t + α ||X||_∞, α>=0.
- Here we implement x_t as (electricity-cost coefficient)*u_t (so Σx_t is total cost/energy),
  and X is the LED PPFD sequence u (penalizing peak power draw). With flat price, Σx_t
  is proportional to energy and matches the "total electricity usage" interpretation.

Files expected in working directory (or edit constants below):
- ppfd_markov_model.pkl
- AREC_nsrdb_goesconus_5min_2024.csv
"""

from __future__ import annotations

import os
import sys
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Tunable constants (top)
# =========================
MARKOV_PKL_PATH = "ppfd_markov_model.pkl"
NSRDB_CSV_PATH  = "AREC_nsrdb_goesconus_5min_2024.csv"

CONTROL_STEP_MIN = 5
DT_SECONDS = CONTROL_STEP_MIN * 60

# DLI conversion:
# DLI_increment (mol m^-2) = PPFD_total(umol m^-2 s^-1) * DT_SECONDS / 1e6
UMOL_TO_MOL = 1e-6

# Default runtime inputs
START_HHMM_DEFAULT = "06:00"
PHOTOPERIOD_HOURS_DEFAULT = 16.0
DLI_TARGET_DEFAULT = 12.0
LED_PPFD_MAX_DEFAULT = 300.0
PPFD_MAX_ABSORB_DEFAULT = 500.0

# Electricity model defaults
FLAT_PRICE_PER_KWH_DEFAULT = 0.14
LED_EFFICACY_UMOL_PER_J_DEFAULT = 2.7  # typical mid-power horticultural LEDs are ~2-3.5 µmol/J

# Peak penalty defaults (for rhc_peak modes)
# Units: $ per (µmol m^-2 s^-1) of peak LED PPFD over the horizon.
ALPHA_PEAK_DOLLARS_PER_PPFD_DEFAULT = 0.0

# Output
OUTPUTS_BASE_DIR = "outputs_markov_led"

# Plot settings
SAVE_PLOTS_DEFAULT = True
PLOT_DPI = 150

# If you want to prefer later timesteps on cost ties (reduces early lighting when cost ties):
PREFER_LATER_ON_TIES = True


# =========================
# Utility / prompting
# =========================
def prompt_with_default(prompt: str, default: str) -> str:
    s = input(f"{prompt} [{default}]: ").strip()
    return s if s else default

def prompt_yes_no(prompt: str, default_yes: bool = True) -> bool:
    d = "Y/n" if default_yes else "y/N"
    s = input(f"{prompt} ({d}): ").strip().lower()
    if not s:
        return default_yes
    return s in ("y", "yes", "1", "true", "t")

def safe_float(s: str, default: float) -> float:
    try:
        return float(s)
    except Exception:
        return float(default)

def parse_hhmm(hhmm: str) -> Tuple[int, int]:
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM: {hhmm}")
    h = int(parts[0]); m = int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid HH:MM: {hhmm}")
    return h, m

def parse_24_list(s: str) -> Optional[List[float]]:
    # Accept comma or space separated
    toks = [t for t in s.replace(",", " ").split() if t.strip()]
    if len(toks) != 24:
        return None
    try:
        vals = [float(t) for t in toks]
    except Exception:
        return None
    return vals

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


# =========================
# Pickle loading (numpy compat)
# =========================
class NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        # Some pickles reference numpy._core which doesn't exist in newer numpy wheels
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)

def load_markov_pickle(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        obj = NumpyCompatUnpickler(f).load()
    if not isinstance(obj, dict):
        raise ValueError("Expected dict in ppfd_markov_model.pkl")
    return obj

def print_markov_structure(obj: Dict[str, Any]) -> None:
    print("\n=== Markov model pickle structure ===")
    for k, v in obj.items():
        if isinstance(v, (int, float, str)):
            print(f"- {k}: {v}")
        else:
            print(f"- {k}: {type(v)}")
    model = obj.get("model", {})
    if isinstance(model, dict):
        print("\n--- model keys ---")
        for k in model.keys():
            v = model[k]
            if isinstance(v, np.ndarray):
                print(f"  {k}: ndarray shape={v.shape} dtype={v.dtype}")
            elif isinstance(v, dict):
                ks = list(v.keys())
                print(f"  {k}: dict n={len(ks)} sample_key={ks[:1]}")
            else:
                print(f"  {k}: {type(v)}")
    sun_table = obj.get("sun_table", None)
    if isinstance(sun_table, pd.DataFrame):
        print(f"\n--- sun_table --- rows={len(sun_table)} cols={list(sun_table.columns)}")
        print(sun_table.head(3).to_string(index=False))
    print("====================================\n")


# =========================
# Load NSRDB CSV robustly
# =========================
def load_nsrdb_5min_csv(path: str) -> pd.DataFrame:
    """
    The NSRDB file often has a metadata row, then a header row.
    We detect the header row by finding a row that starts with 'Year','Month','Day','Hour','Minute'.
    Returns a dataframe indexed by naive local timestamp at 5-min resolution.
    """
    raw = pd.read_csv(path, header=None, low_memory=False)
    header_row = None
    for i in range(min(len(raw), 50)):
        row = raw.iloc[i].astype(str).tolist()
        if len(row) >= 5 and row[0] == "Year" and row[1] == "Month" and row[2] == "Day" and row[3] == "Hour" and row[4] == "Minute":
            header_row = i
            break
    if header_row is None:
        # Try normal header read
        df = pd.read_csv(path, low_memory=False)
        # Must have Year/Month/Day/Hour/Minute
        if not set(["Year", "Month", "Day", "Hour", "Minute"]).issubset(df.columns):
            raise ValueError("Could not detect NSRDB header row; expected Year/Month/Day/Hour/Minute columns.")
        return _nsrdb_to_timeseries(df)

    df = pd.read_csv(path, header=header_row, low_memory=False)
    return _nsrdb_to_timeseries(df)

def _nsrdb_to_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    # Standard NSRDB columns exist
    for c in ["Year", "Month", "Day", "Hour", "Minute"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Year", "Month", "Day", "Hour", "Minute"]).copy()
    df["Year"] = df["Year"].astype(int)
    df["Month"] = df["Month"].astype(int)
    df["Day"] = df["Day"].astype(int)
    df["Hour"] = df["Hour"].astype(int)
    df["Minute"] = df["Minute"].astype(int)

    ts = pd.to_datetime(
        dict(year=df["Year"], month=df["Month"], day=df["Day"], hour=df["Hour"], minute=df["Minute"]),
        errors="coerce",
    )
    df = df.assign(timestamp=ts).dropna(subset=["timestamp"]).copy()
    df = df.set_index("timestamp").sort_index()

    # Ensure GHI exists
    if "GHI" not in df.columns:
        # Some files name it "GHI" exactly; if not, attempt to find
        ghi_candidates = [c for c in df.columns if c.strip().upper() == "GHI"]
        if ghi_candidates:
            df = df.rename(columns={ghi_candidates[0]: "GHI"})
        else:
            raise ValueError("NSRDB dataframe missing GHI column.")

    # Keep needed numeric columns
    df["GHI"] = pd.to_numeric(df["GHI"], errors="coerce").fillna(0.0)

    # Enforce 5-min alignment
    df = df[~df.index.duplicated(keep="first")]
    # Reindex to full 5-min grid
    full_idx = pd.date_range(df.index.min().floor("5min"), df.index.max().ceil("5min"), freq=f"{CONTROL_STEP_MIN}min")
    df = df.reindex(full_idx)
    df["GHI"] = df["GHI"].interpolate(limit_direction="both").fillna(0.0)
    return df


# =========================
# Markov forecast helpers
# =========================
@dataclass
class MarkovModel:
    ppfd_per_wm2: float
    edges: np.ndarray           # length n_bins+1
    rep: np.ndarray             # length n_bins
    probs: Dict[Tuple[int, int, int], np.ndarray]  # (month, day_flag, zone_idx)->(n_bins,n_bins)
    sun_table: pd.DataFrame     # columns: doy, sunrise_min, sunset_min

def build_markov_model(obj: Dict[str, Any]) -> MarkovModel:
    model = obj["model"]
    return MarkovModel(
        ppfd_per_wm2=float(obj.get("ppfd_per_wm2", 2.02)),
        edges=np.array(model["edges"], dtype=float),
        rep=np.array(model["rep"], dtype=float),
        probs=model["probs"],
        sun_table=obj.get("sun_table", None),
    )

def get_sunrise_sunset_minutes(mk: MarkovModel, day: pd.Timestamp) -> Tuple[float, float]:
    # day is midnight timestamp
    doy = int(day.dayofyear)
    if isinstance(mk.sun_table, pd.DataFrame) and "doy" in mk.sun_table.columns:
        row = mk.sun_table.loc[mk.sun_table["doy"] == doy]
        if len(row) == 1:
            sr = float(row["sunrise_min"].iloc[0])
            ss = float(row["sunset_min"].iloc[0])
            return sr, ss
    # Fallback (rough)
    return 6*60.0, 18*60.0

def compute_zone_key(mk: MarkovModel, ts: pd.Timestamp) -> Tuple[int, int, int]:
    """
    Returns key (month, day_flag, zone_idx)
    - night zone uses (month, 0, -1)
    - daylight zones use (month, 1, 0..3) splitting sunrise->sunset into 4 equal segments
    """
    month = int(ts.month)
    day = ts.normalize()
    sr, ss = get_sunrise_sunset_minutes(mk, day)
    if (not np.isfinite(sr)) or (not np.isfinite(ss)) or not (sr < ss):
        return (month, 0, -1)
    minutes = ts.hour * 60 + ts.minute
    if minutes < sr or minutes >= ss:
        return (month, 0, -1)
    # daylight
    day_flag = 1
    L = max(1e-6, (ss - sr))
    frac = (minutes - sr) / L
    zone = int(math.floor(4 * frac))
    zone = int(max(0, min(3, zone)))
    return (month, day_flag, zone)

def ppfd_to_bin(mk: MarkovModel, ppfd: float) -> int:
    # edges length n_bins+1
    idx = int(np.searchsorted(mk.edges, ppfd, side="right") - 1)
    idx = max(0, min(len(mk.rep)-1, idx))
    return idx

def forecast_sun_ppfd_expected(
    mk: MarkovModel,
    ts_list: List[pd.Timestamp],
    ppfd_now: float,
) -> np.ndarray:
    """
    Expected-value Markov forecast for sunlight PPFD along ts_list (same length).
    We treat the first element as "now" and set it to ppfd_now exactly.
    """
    H = len(ts_list)
    if H == 0:
        return np.array([], dtype=float)
    n = len(mk.rep)
    dist = np.zeros(n, dtype=float)
    dist[ppfd_to_bin(mk, ppfd_now)] = 1.0

    out = np.zeros(H, dtype=float)
    out[0] = float(ppfd_now)

    for k in range(1, H):
        key = compute_zone_key(mk, ts_list[k-1])  # transition conditioned on current step zone
        P = mk.probs.get(key, None)
        if P is None:
            # fallback: try night/day ignoring zone
            key2 = (key[0], key[1], -1 if key[1] == 0 else 0)
            P = mk.probs.get(key2, None)
        if P is None:
            # last fallback: identity
            P = np.eye(n, dtype=float)
        dist = dist @ P
        out[k] = float(dist @ mk.rep)

    # Ensure nonnegative
    out[out < 0] = 0.0
    return out


# =========================
# Electricity conversion
# =========================
def led_energy_kwh_from_ppfd(led_ppfd: float, dt_seconds: int, efficacy_umol_per_j: float) -> float:
    """
    Convert LED supplemental PPFD (µmol m^-2 s^-1) to energy (kWh) over dt_seconds.

    Assumption: efficacy (µmol/J) relates photon flux to electrical power:
      power_W_per_m2 = led_ppfd / efficacy_umol_per_j
    Because:
      led_ppfd (µmol/s/m^2) / (µmol/J) = J/s/m^2 = W/m^2

    Then energy (kWh/m^2) = power_W_per_m2 * dt / 3600 / 1000
    """
    if efficacy_umol_per_j <= 0:
        return 0.0
    power_w_per_m2 = float(led_ppfd) / float(efficacy_umol_per_j)
    kwh = power_w_per_m2 * float(dt_seconds) / 3600.0 / 1000.0
    return float(max(0.0, kwh))

def price_per_kwh(ts: pd.Timestamp, flat_price: float, tou_list: Optional[List[float]]) -> float:
    if tou_list is None:
        return float(flat_price)
    h = int(ts.hour)
    return float(tou_list[h])


# =========================
# Optimization results container
# =========================
@dataclass
class OptResult:
    status: str
    objective: float
    led_plan: np.ndarray
    required_led_mol: float
    achievable_led_mol: float
    slack_mol: float
    peak_ppfd: float


# =========================
# Optimization solvers
# =========================
def _cost_order(c: np.ndarray) -> np.ndarray:
    if PREFER_LATER_ON_TIES:
        # sort by cost then prefer later time on ties
        return np.lexsort((-np.arange(len(c)), c))
    return np.argsort(c)

def solve_min_cost_led_plan_greedy(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,
    dli_so_far_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
    tou_list: Optional[List[float]],
) -> OptResult:
    """
    Cost-only solver (alpha=0): min sum_t c_t u_t subject to DLI_end>=target, 0<=u_t<=u_max(t).
    This is a continuous knapsack; greedy by cheapest c_t is globally optimal.
    """
    H = len(ts_list)
    if H == 0:
        return OptResult("optimal", 0.0, np.array([], dtype=float), 0.0, 0.0, 0.0, 0.0)

    sun_clip = np.minimum(sun_ppfd_pred, ppfd_max_absorb)
    u_max = np.minimum(led_ppfd_max, np.maximum(0.0, ppfd_max_absorb - sun_clip))

    dli_sun_remaining = float(np.sum(sun_clip) * DT_SECONDS * UMOL_TO_MOL)
    required_led_mol = max(0.0, float(dli_target_mol - (dli_so_far_mol + dli_sun_remaining)))
    achievable_led_mol = float(np.sum(u_max) * DT_SECONDS * UMOL_TO_MOL)

    # cost coefficient per 1 PPFD for this step in $
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, efficacy_umol_per_j)
    c = np.array([price_per_kwh(ts, flat_price_per_kwh, tou_list) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)

    led_plan = np.zeros(H, dtype=float)

    if required_led_mol <= 1e-12:
        slack = float((dli_so_far_mol + dli_sun_remaining) - dli_target_mol)
        return OptResult("optimal", 0.0, led_plan, required_led_mol, achievable_led_mol, slack, 0.0)

    if achievable_led_mol + 1e-12 < required_led_mol:
        # Best-effort: saturate at u_max (cannot reach target under constraints)
        led_plan = u_max.copy()
        objective = float(np.sum(c * led_plan))
        slack = float((dli_so_far_mol + dli_sun_remaining + achievable_led_mol) - dli_target_mol)
        peak_ppfd = float(led_plan.max() if led_plan.size else 0.0)
        return OptResult("infeasible", objective, led_plan, required_led_mol, achievable_led_mol, slack, peak_ppfd)

    order = _cost_order(c)
    remaining_mol = required_led_mol
    delivered_mol = 0.0

    for j in order:
        if remaining_mol <= 1e-12:
            break
        max_mol_j = float(u_max[j] * DT_SECONDS * UMOL_TO_MOL)
        if max_mol_j <= 0:
            continue
        use_mol = min(max_mol_j, remaining_mol)
        led_plan[j] = use_mol / (DT_SECONDS * UMOL_TO_MOL)
        remaining_mol -= use_mol
        delivered_mol += use_mol

    objective = float(np.sum(c * led_plan))
    expected_end_dli = dli_so_far_mol + dli_sun_remaining + delivered_mol
    slack = float(expected_end_dli - dli_target_mol)
    peak = float(led_plan.max() if H else 0.0)

    if delivered_mol + 1e-12 < required_led_mol:
        return OptResult("infeasible", objective, led_plan, required_led_mol, achievable_led_mol, slack, peak)
    return OptResult("optimal", objective, led_plan, required_led_mol, achievable_led_mol, slack, peak)


def solve_min_cost_led_plan_with_peak_penalty(
    ts_list: List[pd.Timestamp],
    sun_ppfd_pred: np.ndarray,
    dli_so_far_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
    tou_list: Optional[List[float]],
    alpha_peak_dollars_per_ppfd: float,
) -> OptResult:
    """
    Implements the paper-style objective with infinity norm:
        min   sum_t (c_t * u_t) + alpha * max_t u_t
        s.t.  DLI_end >= target, 0<=u_t<=u_max(t)

    This is a linear program. We solve it without cvxpy by scanning candidate peak limits p
    at the breakpoints of u_max (piecewise-linear objective). For each p, the subproblem is
    a cost-only knapsack with tightened caps u_t <= min(u_max(t), p), solved greedily.

    alpha must be >= 0. Units are $/(PPFD unit), so alpha * p is in $.
    """
    alpha = float(max(0.0, alpha_peak_dollars_per_ppfd))

    # If alpha is zero, fall back to cost-only solver
    if alpha <= 0.0:
        return solve_min_cost_led_plan_greedy(
            ts_list, sun_ppfd_pred, dli_so_far_mol, dli_target_mol,
            led_ppfd_max, ppfd_max_absorb, flat_price_per_kwh, efficacy_umol_per_j, tou_list
        )

    H = len(ts_list)
    if H == 0:
        return OptResult("optimal", 0.0, np.array([], dtype=float), 0.0, 0.0, 0.0, 0.0)

    sun_clip = np.minimum(sun_ppfd_pred, ppfd_max_absorb)
    u_max = np.minimum(led_ppfd_max, np.maximum(0.0, ppfd_max_absorb - sun_clip))

    dli_sun_remaining = float(np.sum(sun_clip) * DT_SECONDS * UMOL_TO_MOL)
    required_led_mol = max(0.0, float(dli_target_mol - (dli_so_far_mol + dli_sun_remaining)))
    achievable_led_mol_full = float(np.sum(u_max) * DT_SECONDS * UMOL_TO_MOL)

    # cost coefficient per 1 PPFD for this step in $
    energy_kwh_per_ppfd = led_energy_kwh_from_ppfd(1.0, DT_SECONDS, efficacy_umol_per_j)
    c = np.array([price_per_kwh(ts, flat_price_per_kwh, tou_list) * energy_kwh_per_ppfd for ts in ts_list], dtype=float)
    order = _cost_order(c)

    # quick outs
    if required_led_mol <= 1e-12:
        slack = float((dli_so_far_mol + dli_sun_remaining) - dli_target_mol)
        return OptResult("optimal", 0.0, np.zeros(H, dtype=float), required_led_mol, achievable_led_mol_full, slack, 0.0)

    if achievable_led_mol_full + 1e-12 < required_led_mol:
        # Best-effort: saturate at full u_max (even max LED cannot meet target)
        led_plan = u_max.copy()
        objective = float(np.sum(c * led_plan)) + float(alpha_peak_dollars_per_ppfd) * float(led_plan.max() if led_plan.size else 0.0)
        slack = float((dli_so_far_mol + dli_sun_remaining + achievable_led_mol_full) - dli_target_mol)
        return OptResult("infeasible", objective, led_plan, required_led_mol, achievable_led_mol_full, slack, float(led_plan.max() if led_plan.size else 0.0))

    # Candidate peaks at u_max breakpoints (unique, sorted)
    candidates = np.unique(u_max)
    candidates = candidates[candidates > 0]
    candidates = np.concatenate(([0.0], candidates))
    candidates.sort()

    best_obj = float("inf")
    best_plan = None
    best_peak = 0.0
    best_slack = float("nan")
    best_ach = float("nan")
    status = "optimal"

    # Precompute per-candidate feasibility quickly (O(H^2) is fine for horizons <= 288)
    for p in candidates:
        p = float(p)
        caps = np.minimum(u_max, p)

        ach_mol = float(np.sum(caps) * DT_SECONDS * UMOL_TO_MOL)
        if ach_mol + 1e-12 < required_led_mol:
            continue  # infeasible peak limit

        # Solve min cost with caps (greedy)
        led_plan = np.zeros(H, dtype=float)
        remaining_mol = required_led_mol
        delivered_mol = 0.0

        for j in order:
            if remaining_mol <= 1e-12:
                break
            max_mol_j = float(caps[j] * DT_SECONDS * UMOL_TO_MOL)
            if max_mol_j <= 0:
                continue
            use_mol = min(max_mol_j, remaining_mol)
            led_plan[j] = use_mol / (DT_SECONDS * UMOL_TO_MOL)
            remaining_mol -= use_mol
            delivered_mol += use_mol

        if delivered_mol + 1e-12 < required_led_mol:
            continue

        # Objective: cost + alpha*peak
        obj = float(np.sum(c * led_plan) + alpha * p)
        exp_end = dli_so_far_mol + dli_sun_remaining + delivered_mol
        slack = float(exp_end - dli_target_mol)

        if obj < best_obj:
            best_obj = obj
            best_plan = led_plan
            best_peak = p
            best_slack = slack
            best_ach = ach_mol

    if best_plan is None:
        # Shouldn't happen because full feasible exists, but keep safe
        status = "infeasible"
        best_plan = np.zeros(H, dtype=float)
        best_obj = 0.0
        best_peak = float(u_max.max() if H else 0.0)
        best_slack = float((dli_so_far_mol + dli_sun_remaining + achievable_led_mol_full) - dli_target_mol)
        best_ach = achievable_led_mol_full

    return OptResult(status, best_obj, best_plan, required_led_mol, best_ach, best_slack, best_peak)


# =========================
# Heuristic controller
# =========================
def heuristic_led_command(
    dli_cum_mol: float,
    dli_target_mol: float,
    steps_left: int,
    ppfd_sun_real: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
) -> float:
    """
    Divide remaining DLI over remaining time -> required avg total PPFD; fill gap with LED.
    """
    if steps_left <= 0:
        return 0.0
    remaining_mol = max(0.0, dli_target_mol - dli_cum_mol)
    # required total PPFD over remaining steps
    ppfd_req = (remaining_mol / (steps_left * DT_SECONDS * UMOL_TO_MOL))
    led = max(0.0, ppfd_req - ppfd_sun_real)
    led = min(led, led_ppfd_max)
    led = min(led, max(0.0, ppfd_max_absorb - ppfd_sun_real))
    return float(led)


# =========================
# Sunrise credit
# =========================
def compute_dli_from_sunrise_to_start(
    df_ppfd: pd.DataFrame,
    mk: MarkovModel,
    day: pd.Timestamp,
    start_dt: pd.Timestamp,
    ppfd_max_absorb: float,
) -> Tuple[float, pd.Timestamp]:
    sr_min, _ = get_sunrise_sunset_minutes(mk, day)
    sunrise_dt = day + pd.Timedelta(minutes=float(sr_min))
    sunrise_dt = sunrise_dt.ceil(f"{CONTROL_STEP_MIN}min")

    if start_dt <= sunrise_dt:
        return 0.0, sunrise_dt

    pre_end = start_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN)
    idx_pre = pd.date_range(sunrise_dt, pre_end, freq=f"{CONTROL_STEP_MIN}min")
    w = df_ppfd.reindex(idx_pre)
    ppfd = w["PPFD_sun_real"].to_numpy(dtype=float)
    ppfd = np.nan_to_num(ppfd, nan=0.0, posinf=0.0, neginf=0.0)
    ppfd_clip = np.minimum(ppfd, ppfd_max_absorb)
    dli_pre = float(ppfd_clip.sum() * DT_SECONDS * UMOL_TO_MOL)
    return dli_pre, sunrise_dt


# =========================
# Plots (2 subplots)
# =========================
def save_two_subplot_plot(
    plots_dir: Path,
    base_stem: str,
    log_df: pd.DataFrame,
) -> None:
    ts = pd.to_datetime(log_df["timestamp"])
    cap = float(log_df["PPFD_MAX_ABSORB"].iloc[0]) if "PPFD_MAX_ABSORB" in log_df.columns else np.nan
    dli_target = float(log_df["DLI_target"].iloc[0]) if "DLI_target" in log_df.columns else np.nan

    sun_real = log_df["PPFD_sun_real"].to_numpy(dtype=float)
    sun_pred = log_df["PPFD_sun_predicted"].to_numpy(dtype=float)

    led_online = log_df["LED_PPFD_command"].to_numpy(dtype=float)
    led_base = log_df["LED_PPFD_baseline"].to_numpy(dtype=float) if "LED_PPFD_baseline" in log_df.columns else None
    led_heur = log_df["LED_PPFD_heuristic"].to_numpy(dtype=float) if "LED_PPFD_heuristic" in log_df.columns else None

    dli_online = log_df["DLI_cumulative"].to_numpy(dtype=float)
    dli_base = log_df["DLI_cumulative_baseline"].to_numpy(dtype=float) if "DLI_cumulative_baseline" in log_df.columns else None
    dli_heur = log_df["DLI_cumulative_heuristic"].to_numpy(dtype=float) if "DLI_cumulative_heuristic" in log_df.columns else None

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(11, 7))

    # Subplot 1
    ax1.plot(ts, sun_real, label="Sun_measured")
    ax1.plot(ts, sun_pred, label="Sun_predicted")
    ax1.step(ts, led_online, where="post", label="LED_online")

    if led_heur is not None and np.isfinite(led_heur).any():
        ax1.step(ts, led_heur, where="post", linestyle=":", label="LED_heuristic")
    if led_base is not None and np.isfinite(led_base).any():
        ax1.step(ts, led_base, where="post", linestyle="--", label="LED_baseline_opt")

    if np.isfinite(cap):
        ax1.axhline(cap, linestyle="--", label="PPFD_MAX_ABSORB")

    ax1.set_title("PPFD signals during photoperiod")
    ax1.set_ylabel("PPFD (µmol m⁻² s⁻¹)")
    ax1.legend(loc="best")

    # Subplot 2
    ax2.plot(ts, dli_online, label="DLI_online")
    if dli_heur is not None and np.isfinite(dli_heur).any():
        ax2.plot(ts, dli_heur, linestyle=":", label="DLI_heuristic")
    if dli_base is not None and np.isfinite(dli_base).any():
        ax2.plot(ts, dli_base, linestyle="--", label="DLI_baseline_opt")
    if np.isfinite(dli_target):
        ax2.axhline(dli_target, linestyle="--", label="DLI_target")

    ax2.set_title("Cumulative DLI")
    ax2.set_xlabel("time")
    ax2.set_ylabel("DLI (mol m⁻²)")
    ax2.legend(loc="best")

    fig.autofmt_xdate()
    fig.tight_layout()

    out_path = plots_dir / f"{base_stem}_ppfd_and_dli_two_subplots.png"
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# =========================
# Baseline (perfect-knowledge)
# =========================
def compute_baseline_plan(
    ts_full: List[pd.Timestamp],
    sun_real: np.ndarray,
    dli_initial_mol: float,
    dli_target_mol: float,
    led_ppfd_max: float,
    ppfd_max_absorb: float,
    flat_price_per_kwh: float,
    efficacy_umol_per_j: float,
    tou_list: Optional[List[float]],
    mode: str,
    alpha_peak: float,
) -> OptResult:
    """
    mode: 'cost' or 'peak'
    """
    if mode == "peak":
        return solve_min_cost_led_plan_with_peak_penalty(
            ts_full, sun_real, dli_initial_mol, dli_target_mol,
            led_ppfd_max, ppfd_max_absorb, flat_price_per_kwh, efficacy_umol_per_j, tou_list,
            alpha_peak_dollars_per_ppfd=alpha_peak
        )
    # default cost
    return solve_min_cost_led_plan_greedy(
        ts_full, sun_real, dli_initial_mol, dli_target_mol,
        led_ppfd_max, ppfd_max_absorb, flat_price_per_kwh, efficacy_umol_per_j, tou_list
    )


# =========================
# Main simulation
# =========================
def build_photoperiod_window(day: pd.Timestamp, start_hhmm: str, photoperiod_hours: float) -> pd.DatetimeIndex:
    h, m = parse_hhmm(start_hhmm)
    start_dt = day + pd.Timedelta(hours=h, minutes=m)
    end_dt = start_dt + pd.Timedelta(hours=float(photoperiod_hours))
    # inclusive start, inclusive end-5min
    end_last = end_dt - pd.Timedelta(minutes=CONTROL_STEP_MIN)
    return pd.date_range(start_dt, end_last, freq=f"{CONTROL_STEP_MIN}min")

def main() -> None:
    # Load model
    pkl_path = Path(MARKOV_PKL_PATH)
    csv_path = Path(NSRDB_CSV_PATH)

    if not pkl_path.exists():
        # Also allow absolute /mnt/data paths if user runs elsewhere
        alt = Path("/mnt/data") / pkl_path.name
        if alt.exists():
            pkl_path = alt
    if not csv_path.exists():
        alt = Path("/mnt/data") / csv_path.name
        if alt.exists():
            csv_path = alt

    mk_obj = load_markov_pickle(str(pkl_path))
    mk = build_markov_model(mk_obj)
    print_markov_structure(mk_obj)

    # Load CSV
    df = load_nsrdb_5min_csv(str(csv_path))

    # Compute PPFD_sun_real from GHI
    df["PPFD_sun_real"] = df["GHI"].to_numpy(dtype=float) * mk.ppfd_per_wm2
    df["PPFD_sun_real"] = df["PPFD_sun_real"].clip(lower=0.0)

    # Runtime inputs
    print("=== Runtime inputs (press Enter for defaults) ===")
    start_hhmm = prompt_with_default("Photoperiod start time (HH:MM, local time)", START_HHMM_DEFAULT)
    photoperiod_hours = safe_float(prompt_with_default("Photoperiod duration (hours)", str(PHOTOPERIOD_HOURS_DEFAULT)), PHOTOPERIOD_HOURS_DEFAULT)
    dli_target = safe_float(prompt_with_default("DLI target (mol m^-2 day^-1)", str(DLI_TARGET_DEFAULT)), DLI_TARGET_DEFAULT)
    led_ppfd_max = safe_float(prompt_with_default("LED_PPFD_MAX (µmol m^-2 s^-1)", str(LED_PPFD_MAX_DEFAULT)), LED_PPFD_MAX_DEFAULT)
    ppfd_max_absorb = safe_float(prompt_with_default("PPFD_MAX_ABSORB (µmol m^-2 s^-1)", str(PPFD_MAX_ABSORB_DEFAULT)), PPFD_MAX_ABSORB_DEFAULT)

    # Pricing
    flat_price = safe_float(prompt_with_default("Flat electricity price ($/kWh)", str(FLAT_PRICE_PER_KWH_DEFAULT)), FLAT_PRICE_PER_KWH_DEFAULT)
    use_tou = prompt_yes_no("Use hourly time-of-use pricing list (24 values for hour 0..23)?", default_yes=False)
    tou_list = None
    if use_tou:
        s = input("Paste 24 hourly prices (comma/space separated, hour 0..23):\n> ").strip()
        vals = parse_24_list(s)
        if vals is None:
            print("[WARN] Could not parse 24 values; falling back to flat price.")
            tou_list = None
        else:
            tou_list = vals

    if tou_list is not None:
        print("[INFO] TOU pricing ACTIVE. Hourly $/kWh (0..23):")
        print("       " + ", ".join([f"{v:.4g}" for v in tou_list]))
        print(f"[INFO] TOU min={min(tou_list):.4g}, max={max(tou_list):.4g}")
    else:
        print(f"[INFO] Flat electricity price ACTIVE: {flat_price:.4g} $/kWh")

    efficacy = safe_float(
        prompt_with_default("LED efficacy (µmol/J)", str(LED_EFFICACY_UMOL_PER_J_DEFAULT)),
        LED_EFFICACY_UMOL_PER_J_DEFAULT
    )

    # Controller mode
    print("\nController modes:")
    print("  rhc, heuristic, compare")
    print("  rhc_sunrise, heuristic_sunrise, compare_sunrise")
    print("  rhc_peak, rhc_peak_sunrise   (paper-style peak penalty)")
    control_mode = prompt_with_default("Controller mode", "rhc").strip().lower()

    base_mode = control_mode.replace("_sunrise", "")
    sunrise_credit = control_mode.endswith("_sunrise")

    alpha_peak = 0.0
    if base_mode == "rhc_peak":
        alpha_peak = safe_float(
            prompt_with_default("alpha (peak penalty) in $ per (µmol m^-2 s^-1) of peak over horizon", str(ALPHA_PEAK_DOLLARS_PER_PPFD_DEFAULT)),
            ALPHA_PEAK_DOLLARS_PER_PPFD_DEFAULT
        )
        if alpha_peak < 0:
            alpha_peak = 0.0

    save_plots = prompt_yes_no("Save daily plots (PNG) to output folder?", default_yes=SAVE_PLOTS_DEFAULT)

    # Date range
    start_date_str = prompt_with_default("Simulation start date (YYYY-MM-DD)", "2024-01-01")
    end_date_str   = prompt_with_default("Simulation end date (YYYY-MM-DD)", "2024-12-31")
    sim_start = pd.to_datetime(start_date_str).normalize()
    sim_end   = pd.to_datetime(end_date_str).normalize()
    days = pd.date_range(sim_start, sim_end, freq="D")

    # Output folders
    out_dir = Path(f"{OUTPUTS_BASE_DIR}_{control_mode}")
    ensure_dir(out_dir)
    logs_dir = out_dir / "daily_logs"
    plots_dir = out_dir / "daily_plots"
    ensure_dir(logs_dir)
    ensure_dir(plots_dir)

    daily_rows = []

    # Simulate each day
    for day in days:
        day = pd.Timestamp(day).normalize()

        window = build_photoperiod_window(day, start_hhmm, photoperiod_hours)
        if len(window) == 0:
            continue

        # Extract sunlight window (real)
        w = df.reindex(window)
        if w["PPFD_sun_real"].isna().all():
            continue
        ppfd_real = w["PPFD_sun_real"].interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=float)

        # Sunrise credit (DLI from sunrise->start)
        dli_initial = 0.0
        sunrise_ts = pd.NaT
        if sunrise_credit:
            dli_initial, sunrise_ts = compute_dli_from_sunrise_to_start(df, mk, day, window[0], ppfd_max_absorb)

        # Buffers for "predicted for that step when it was in the future"
        forecast_store: Dict[pd.Timestamp, float] = {}

        # State variables for each method
        dli_cum = float(dli_initial)
        energy_kwh = 0.0
        cost_dollars = 0.0
        sum_led_ppfd_dt = 0.0

        # heuristic state (only if compare or heuristic)
        dli_cum_h = float(dli_initial)
        energy_kwh_h = 0.0
        cost_dollars_h = 0.0
        sum_led_ppfd_dt_h = 0.0

        # logs
        rows = []

        # Step loop
        for idx, ts in enumerate(window):
            ppfd_sun_now = float(ppfd_real[idx])
            # current zone key for logging (encode as 0..4: night=0, day zones 1..4)
            key = compute_zone_key(mk, ts)
            zone_code = 0 if key[1] == 0 else (key[2] + 1)

            # Remaining horizon timestamps
            ts_rem = list(window[idx:])
            # Predicted value for *this* step, as known prior to observing it
            pred_for_ts = forecast_store.get(ts, np.nan)

            # Markov forecast for remaining horizon (expected)
            sun_pred = forecast_sun_ppfd_expected(mk, ts_rem, ppfd_sun_now)

            # Update rolling prediction store (overwrite) for FUTURE steps only
            for j, t2 in enumerate(ts_rem[1:], start=1):
                forecast_store[t2] = float(sun_pred[j])

            # What we will log for this step as "predicted"
            ppfd_pred_for_log = float(pred_for_ts) if np.isfinite(pred_for_ts) else float(sun_pred[0])

            # Decide which optimization to run
            led_cmd = 0.0
            opt_status = ""
            opt_obj = np.nan
            opt_slack = np.nan
            opt_peak = np.nan

            # remaining steps count including current
            steps_left = len(window) - idx

            if base_mode in ("rhc", "compare"):
                opt = solve_min_cost_led_plan_greedy(
                    ts_list=ts_rem,
                    sun_ppfd_pred=sun_pred,
                    dli_so_far_mol=dli_cum,
                    dli_target_mol=dli_target,
                    led_ppfd_max=led_ppfd_max,
                    ppfd_max_absorb=ppfd_max_absorb,
                    flat_price_per_kwh=flat_price,
                    efficacy_umol_per_j=efficacy,
                    tou_list=tou_list,
                )
                led_req = float(opt.led_plan[0]) if len(opt.led_plan) else 0.0
                # Hard clip using REAL sun now
                led_cmd = clamp(led_req, 0.0, min(led_ppfd_max, max(0.0, ppfd_max_absorb - ppfd_sun_now)))

                opt_status = opt.status
                opt_obj = opt.objective
                opt_slack = opt.slack_mol
                opt_peak = opt.peak_ppfd

            elif base_mode == "rhc_peak":
                opt = solve_min_cost_led_plan_with_peak_penalty(
                    ts_list=ts_rem,
                    sun_ppfd_pred=sun_pred,
                    dli_so_far_mol=dli_cum,
                    dli_target_mol=dli_target,
                    led_ppfd_max=led_ppfd_max,
                    ppfd_max_absorb=ppfd_max_absorb,
                    flat_price_per_kwh=flat_price,
                    efficacy_umol_per_j=efficacy,
                    tou_list=tou_list,
                    alpha_peak_dollars_per_ppfd=alpha_peak,
                )
                led_req = float(opt.led_plan[0]) if len(opt.led_plan) else 0.0
                led_cmd = clamp(led_req, 0.0, min(led_ppfd_max, max(0.0, ppfd_max_absorb - ppfd_sun_now)))

                opt_status = opt.status
                opt_obj = opt.objective
                opt_slack = opt.slack_mol
                opt_peak = opt.peak_ppfd

            # Heuristic (either only heuristic mode, or compare)
            led_cmd_h = np.nan
            if base_mode in ("heuristic", "compare"):
                led_h = heuristic_led_command(
                    dli_cum_mol=dli_cum_h,
                    dli_target_mol=dli_target,
                    steps_left=steps_left,
                    ppfd_sun_real=ppfd_sun_now,
                    led_ppfd_max=led_ppfd_max,
                    ppfd_max_absorb=ppfd_max_absorb,
                )
                led_cmd_h = float(led_h)

            # Apply RHC/peak (or heuristic-only)
            if base_mode in ("heuristic",):
                led_cmd = float(led_cmd_h) if np.isfinite(led_cmd_h) else 0.0
                opt_status = "heuristic"
                opt_obj = np.nan
                opt_slack = np.nan
                opt_peak = np.nan

            # Compute applied totals for online controller
            ppfd_total = min(ppfd_sun_now + led_cmd, ppfd_max_absorb)
            dli_inc = ppfd_total * DT_SECONDS * UMOL_TO_MOL
            dli_cum += dli_inc

            p_kwh = price_per_kwh(ts, flat_price, tou_list)
            e_kwh = led_energy_kwh_from_ppfd(led_cmd, DT_SECONDS, efficacy)
            c_cost = e_kwh * p_kwh
            energy_kwh += e_kwh
            cost_dollars += c_cost
            sum_led_ppfd_dt += led_cmd * DT_SECONDS

            # Apply heuristic totals (compare mode)
            if base_mode in ("compare", "heuristic"):
                if np.isfinite(led_cmd_h):
                    ppfd_total_h = min(ppfd_sun_now + led_cmd_h, ppfd_max_absorb)
                    dli_inc_h = ppfd_total_h * DT_SECONDS * UMOL_TO_MOL
                    dli_cum_h += dli_inc_h
                    e_kwh_h_step = led_energy_kwh_from_ppfd(led_cmd_h, DT_SECONDS, efficacy)
                    c_cost_h_step = e_kwh_h_step * p_kwh
                    energy_kwh_h += e_kwh_h_step
                    cost_dollars_h += c_cost_h_step
                    sum_led_ppfd_dt_h += led_cmd_h * DT_SECONDS

            # Store row
            rows.append({
                "timestamp": ts,
                "zone": zone_code,
                "PPFD_sun_real": ppfd_sun_now,
                "PPFD_sun_predicted": float(ppfd_pred_for_log),
                "LED_PPFD_command": led_cmd,
                "PPFD_total_applied": ppfd_total,
                "PPFD_MAX_ABSORB": ppfd_max_absorb,
                "DLI_increment": dli_inc,
                "DLI_cumulative": dli_cum,
                "DLI_remaining_to_target": max(0.0, dli_target - dli_cum),
                "electricity_price_per_kwh": p_kwh,
                "led_energy_kwh_step": e_kwh,
                "led_cost_step": c_cost,
                "opt_status": opt_status,
                "opt_objective": opt_obj,
                "opt_dli_slack_mol": opt_slack,
                "opt_peak_ppfd": opt_peak,
                "DLI_target": dli_target,
                "sunrise_timestamp": sunrise_ts if sunrise_credit else pd.NaT,
                "DLI_initial_from_sunrise": dli_initial if sunrise_credit else 0.0,
            })

            if base_mode in ("compare", "heuristic"):
                rows[-1]["LED_PPFD_heuristic"] = led_cmd_h
                rows[-1]["DLI_cumulative_heuristic"] = dli_cum_h
                rows[-1]["led_energy_kwh_step_heuristic"] = led_energy_kwh_from_ppfd(float(led_cmd_h) if np.isfinite(led_cmd_h) else 0.0, DT_SECONDS, efficacy)
                rows[-1]["led_cost_step_heuristic"] = rows[-1]["led_energy_kwh_step_heuristic"] * p_kwh

        log_df = pd.DataFrame(rows)

        # Baseline (perfect-knowledge) for the same objective family as the online method
        ts_full = list(window)
        baseline_mode = "peak" if base_mode == "rhc_peak" else "cost"
        alpha_for_baseline = float(locals().get('alpha_peak', 0.0)) if baseline_mode == 'peak' else 0.0

        try:
            base_opt = compute_baseline_plan(
                ts_full=ts_full,
                sun_real=ppfd_real,
                dli_initial_mol=dli_initial,
                dli_target_mol=dli_target,
                led_ppfd_max=led_ppfd_max,
                ppfd_max_absorb=ppfd_max_absorb,
                flat_price_per_kwh=flat_price,
                efficacy_umol_per_j=efficacy,
                tou_list=tou_list,
                mode=baseline_mode,
                alpha_peak=float(alpha_for_baseline),
            )
            led_base = base_opt.led_plan
        except Exception as e:
            print(f"[WARN] Baseline optimization failed for {ts_full[0].date()}: {e}")
            base_opt = None
            led_base = np.zeros(len(ts_full), dtype=float)

        # Apply baseline to compute DLI/cost time series
        ppfd_total_base = np.minimum(ppfd_real + led_base, ppfd_max_absorb)
        dli_inc_base = ppfd_total_base * DT_SECONDS * UMOL_TO_MOL
        dli_cum_base = np.cumsum(dli_inc_base) + dli_initial

        # Per-step energy/cost baseline
        prices = np.array([price_per_kwh(t, flat_price, tou_list) for t in window], dtype=float)
        e_kwh_base = np.array([led_energy_kwh_from_ppfd(u, DT_SECONDS, efficacy) for u in led_base], dtype=float)
        c_base = e_kwh_base * prices

        log_df["LED_PPFD_baseline"] = led_base
        log_df["PPFD_total_baseline"] = ppfd_total_base
        log_df["DLI_increment_baseline"] = dli_inc_base
        log_df["DLI_cumulative_baseline"] = dli_cum_base
        log_df["led_energy_kwh_step_baseline"] = e_kwh_base
        log_df["led_cost_step_baseline"] = c_base

        # Forecast error metrics over photoperiod (based on rolling_pred vs real)
        pred_series = log_df["PPFD_sun_predicted"].to_numpy(dtype=float)
        mae = float(np.mean(np.abs(pred_series - ppfd_real)))
        rmse = float(np.sqrt(np.mean((pred_series - ppfd_real) ** 2)))

        # Daily totals
        dli_achieved = float(log_df["DLI_cumulative"].iloc[-1])
        dli_shortfall = max(0.0, dli_target - dli_achieved)
        dli_overshoot = max(0.0, dli_achieved - dli_target)

        total_energy = float(np.sum(log_df["led_energy_kwh_step"]))
        total_cost = float(np.sum(log_df["led_cost_step"]))
        total_supp = float(np.sum(log_df["LED_PPFD_command"]) * DT_SECONDS)

        base_energy = float(np.sum(e_kwh_base))
        base_cost = float(np.sum(c_base))
        base_supp = float(np.sum(led_base) * DT_SECONDS)
        base_dli = float(dli_cum_base[-1]) if len(dli_cum_base) else float(dli_initial)

        summary_row = {
            "date": str(day.date()),
            "controller_mode": control_mode,
            "photoperiod_start": str(window[0]),
            "photoperiod_end": str(window[-1] + pd.Timedelta(minutes=CONTROL_STEP_MIN)),
            "sunrise_timestamp": str(sunrise_ts) if sunrise_credit and pd.notna(sunrise_ts) else "",
            "DLI_initial_from_sunrise": float(dli_initial) if sunrise_credit else 0.0,
            "DLI_target": float(dli_target),
            "DLI_achieved": float(dli_achieved),
            "DLI_shortfall": float(dli_shortfall),
            "DLI_overshoot": float(dli_overshoot),
            "total_LED_energy_kWh": float(total_energy),
            "total_electricity_cost_$": float(total_cost),
            "total_supplemental_PPFD_dt_umol_m2": float(total_supp),
            "forecast_MAE_PPFD": float(mae),
            "forecast_RMSE_PPFD": float(rmse),
            "baseline_DLI_achieved": float(base_dli),
            "baseline_total_LED_energy_kWh": float(base_energy),
            "baseline_total_electricity_cost_$": float(base_cost),
            "baseline_total_supplemental_PPFD_dt_umol_m2": float(base_supp),
            "online_minus_baseline_cost_$": float(total_cost - base_cost),
            "online_minus_baseline_energy_kWh": float(total_energy - base_energy),
        }

        if base_mode in ("compare", "heuristic"):
            # Summaries for heuristic
            # Note: for heuristic-only mode, online columns already reflect heuristic,
            # but we keep these for compare consistency.
            if "led_energy_kwh_step_heuristic" in log_df.columns:
                h_energy = float(np.sum(log_df["led_energy_kwh_step_heuristic"]))
                h_cost = float(np.sum(log_df["led_cost_step_heuristic"]))
                h_supp = float(np.sum(log_df["LED_PPFD_heuristic"]) * DT_SECONDS)
                h_dli = float(log_df["DLI_cumulative_heuristic"].iloc[-1]) if "DLI_cumulative_heuristic" in log_df.columns else float("nan")
                summary_row.update({
                    "heuristic_DLI_achieved": h_dli,
                    "heuristic_total_LED_energy_kWh": h_energy,
                    "heuristic_total_electricity_cost_$": h_cost,
                    "heuristic_total_supplemental_PPFD_dt_umol_m2": h_supp,
                    "heuristic_minus_baseline_cost_$": float(h_cost - base_cost),
                })

        daily_rows.append(summary_row)

        # Save daily log
        stem = f"log_{day.strftime('%Y%m%d')}_{start_hhmm.replace(':','')}_dur{photoperiod_hours:g}h"
        out_log = logs_dir / f"{stem}.csv"
        log_df.to_csv(out_log, index=False)

        # Save plot
        if save_plots:
            save_two_subplot_plot(plots_dir, stem, log_df)

        print(f"[OK] {day.date()} saved: {out_log.name}")

    # Save daily summary CSV
    if daily_rows:
        summary_df = pd.DataFrame(daily_rows)
        summary_path = out_dir / "daily_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\n[DONE] Wrote daily summary: {summary_path}")
    else:
        print("\n[WARN] No days were simulated (check date range and data).")


if __name__ == "__main__":
    main()
