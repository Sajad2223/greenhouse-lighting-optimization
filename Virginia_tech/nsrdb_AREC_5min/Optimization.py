#!/usr/bin/env python3
"""
led_dli_markov_controller.py
=================================

Real-time (5-minute) receding-horizon LED compensation controller that uses a
trained PPFD Markov model (ppfd_markov_model.pkl) to forecast sunlight PPFD and
compute an LED PPFD command to hit a DLI target by the end of a user-defined
photoperiod, while minimizing LED usage and respecting absorption constraints.

The Markov model usage matches the attached evaluation script:
- PPFD is binned using `edges` and representative bin values `rep`
- State is the current PPFD bin (computed from the *previous* PPFD value)
- Context key is (month, is_day, zone), where:
  - is_day and zone are computed using a DOY sunrise/sunset lookup table (sun_table)
  - zone is one of n_zones (e.g., 4) spanning sunrise->sunset

At each control step (default: 5 minutes):
1) Read current sunlight PPFD (stub provided; replace with MQTT/sensor).
2) Forecast sunlight for the remainder of the photoperiod using the Markov model.
3) Compute an LED schedule over the remaining horizon subject to:
     0 <= led <= LED_PPFD_MAX
     sun + led <= PPFD_MAX_ABSORB
   while meeting the DLI target if feasible.
4) Apply only the first LED command and repeat at the next step (receding horizon).

Outputs:
- CSV log of measurements, forecasts, commands, and DLI accumulation
- Plots:
  (1) PPFD time series (sun, commanded LED, total capped PPFD, PPFD cap line)
      with a hindsight-optimal LED schedule overlay computed offline from measured sun.
  (2) Cumulative DLI vs target with hindsight baseline.

Usage:
  python led_dli_markov_controller.py

Optional: you can override some settings via CLI:
  python Optimization.py --model ppfd_markov_model.pkl --out_dir results

Dependencies (common):
  numpy, pandas, matplotlib
Optional:
  scipy (NOT required; this script uses a correct greedy allocator)
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, time as dtime
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from zoneinfo import ZoneInfo  # py3.9+
except Exception:  # pragma: no cover
    ZoneInfo = None


# =============================================================================
# USER CONFIG (edit these constants)
# =============================================================================

# DLI target for this photoperiod (mol / m^2 / photoperiod)
DLI_TARGET_MOL_M2_DAY: float = 12.0

# Photoperiod length in hours (everything else derived from system date/time)
PHOTOPERIOD_HOURS: float = 12.0

# Control update period (minutes)
CONTROL_STEP_MIN: int = 5

# Max total absorbable PPFD (sunlight + LED) (µmol m^-2 s^-1)
PPFD_MAX_ABSORB: float = 500.0

# Max LED output (PPFD units) (µmol m^-2 s^-1)
LED_PPFD_MAX: float = 300.0

# Optional photoperiod start clock time ("HH:MM") in local time.
# If None: default is "start immediately when program starts".
# If set and program starts before this time, photoperiod starts at this time today.
# If program starts during photoperiod window, start is "now".
# PHOTOPERIOD_START_HHMM: Optional[str] = None  # e.g. "06:00"
PHOTOPERIOD_START_HHMM: Optional[str] = "06:00" # e.g. "06:00"
# Timezone (recommended) for timestamps and context computations
TIMEZONE: str = "America/New_York"

# Markov model pickle path
MODEL_PATH: str = "ppfd_markov_model.pkl"

# Output directory for logs/plots
OUTPUT_DIR: str = "led_dli_results"

# If True, run quickly without sleeping (simulated time). If False, run real-time.
SIMULATION_MODE: bool = True

# Random seed for the built-in sunlight simulator (only used in SIMULATION_MODE)
SIM_SEED: int = 7


# =============================================================================
# Logging
# =============================================================================

def setup_logging(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger("led_dli_controller")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(out_dir, "controller.log"))
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# =============================================================================
# Markov model bundle
# =============================================================================

@dataclass(frozen=True)
class MarkovModelBundle:
    """
    Parsed contents of ppfd_markov_model.pkl (as used in the attached script).
    """
    ppfd_per_wm2: float
    n_zones: int
    sun_table: pd.DataFrame  # columns: ["doy", "sunrise_min", "sunset_min"]
    edges: np.ndarray        # bin edges, length K+1
    rep: np.ndarray          # representative PPFD per bin, length K
    probs: Dict[Tuple[int, int, int], np.ndarray]  # key=(month,is_day,zone) -> P (KxK)


def load_markov_model(model_path: str, logger: logging.Logger) -> Optional[MarkovModelBundle]:
    """
    Load ppfd_markov_model.pkl and return a structured bundle.

    Expected pickle structure (based on the attached file):
      obj = {
        "ppfd_per_wm2": float (optional),
        "n_zones": int (optional),
        "sun_table": pd.DataFrame (required),
        "model": {
           "edges": np.ndarray,
           "rep": np.ndarray,
           "probs": dict[(month,is_day,zone)] -> np.ndarray (KxK),
        }
      }
    """
    if not os.path.exists(model_path):
        logger.warning(f"Markov model not found at '{model_path}'. Forecast will fall back to persistence.")
        return None

    try:
        with open(model_path, "rb") as f:
            obj = pickle.load(f)
    except Exception as e:
        logger.warning(f"Failed to load model pickle '{model_path}': {e}. Falling back to persistence forecast.")
        return None

    try:
        ppfd_per_wm2 = float(obj.get("ppfd_per_wm2", 2.02))
        n_zones = int(obj.get("n_zones", 4))
        sun_table = obj["sun_table"]
        model = obj["model"]

        edges = np.asarray(model["edges"], dtype=float)
        rep = np.asarray(model["rep"], dtype=float)
        probs = model["probs"]

        # Basic validation
        if edges.ndim != 1 or rep.ndim != 1:
            raise ValueError("edges/rep must be 1D arrays")
        if len(edges) != len(rep) + 1:
            raise ValueError("len(edges) must equal len(rep)+1")
        # Validate a few matrices
        for _, P in list(probs.items())[:1]:
            P = np.asarray(P, dtype=float)
            if P.shape != (len(rep), len(rep)):
                raise ValueError("Transition matrix has wrong shape")

        # Ensure sun_table has required columns
        for c in ["doy", "sunrise_min", "sunset_min"]:
            if c not in sun_table.columns:
                raise ValueError(f"sun_table missing column '{c}'")

        # Make sure DOY is int-like for comparisons
        sun_table = sun_table.copy()
        sun_table["doy"] = pd.to_numeric(sun_table["doy"], errors="coerce").astype(int)
        sun_table["sunrise_min"] = pd.to_numeric(sun_table["sunrise_min"], errors="coerce")
        sun_table["sunset_min"] = pd.to_numeric(sun_table["sunset_min"], errors="coerce")

        logger.info(
            f"Loaded Markov model: K={len(rep)} bins, n_zones={n_zones}, "
            f"ppfd_per_wm2={ppfd_per_wm2:.3f}, contexts={len(probs)}"
        )
        return MarkovModelBundle(ppfd_per_wm2, n_zones, sun_table, edges, rep, probs)

    except Exception as e:
        logger.warning(f"Model file loaded but structure was unexpected: {e}. Falling back to persistence forecast.")
        return None


# =============================================================================
# Context + binning helpers (mirror attached script)
# =============================================================================

def context_from_timestamp(ts: pd.Timestamp, sun_table: pd.DataFrame, n_zones: int) -> Tuple[int, int, int]:
    """
    Returns (month, is_day, zone) for timestamp using the DOY sunrise/sunset table.

    - month: 1..12
    - is_day: 0/1
    - zone: -1 for night, else 0..n_zones-1 for day

    sun_table columns: ["doy", "sunrise_min", "sunset_min"]
    """
    month = int(ts.month)
    doy = int(ts.dayofyear)

    # Handle leap day or missing DOY entries gracefully
    doy_values = sun_table["doy"].to_numpy()
    if doy not in set(doy_values):
        doy = min(doy, int(np.nanmax(doy_values)))

    row = sun_table.loc[sun_table["doy"] == doy].iloc[0]
    sunrise_min = float(row["sunrise_min"])
    sunset_min = float(row["sunset_min"])

    tmin = ts.hour * 60 + ts.minute
    is_day = int((tmin >= sunrise_min) and (tmin <= sunset_min))

    if not is_day:
        return (month, 0, -1)

    frac = (tmin - sunrise_min) / max(1.0, (sunset_min - sunrise_min))
    zone = int(np.clip(np.floor(frac * n_zones), 0, n_zones - 1))
    return (month, 1, zone)


def digitize_ppfd(ppfd: float, edges: np.ndarray) -> int:
    """
    Map a PPFD scalar to a bin index in [0, K-1] where K = len(edges)-1.
    Mirrors the attached file:
      b = np.digitize([ppfd], edges[1:])[0]
    """
    b = int(np.digitize([float(ppfd)], edges[1:])[0])
    K = len(edges) - 1
    return max(0, min(K - 1, b))


def markov_one_step_expected(
    bundle: MarkovModelBundle,
    ppfd_now: float,
    ts_next: pd.Timestamp,
) -> float:
    """
    One-step expected PPFD prediction for the next tick.
    Mirrors the attached file's predict_next_expected().
    """
    b = digitize_ppfd(ppfd_now, bundle.edges)
    key = context_from_timestamp(ts_next, bundle.sun_table, bundle.n_zones)
    P = bundle.probs.get(key, None)

    if P is None:
        # Fallback: unseen context -> night=0, else persistence
        return 0.0 if key[1] == 0 else float(ppfd_now)

    return float(np.asarray(P)[b].dot(bundle.rep))


def markov_forecast(
    current_ppfd: float,
    now: pd.Timestamp,
    horizon_steps: int,
    bundle: Optional[MarkovModelBundle],
    step_minutes: int,
    logger: Optional[logging.Logger] = None,
) -> np.ndarray:
    """
    Forecast sunlight PPFD for horizon steps starting at `now` (inclusive):
      out[0] = current_ppfd
      out[i] = E[PPFD at now + i*step] for i>=1

    If a Markov model is unavailable or a context is missing, falls back to:
      - night -> 0
      - day -> persistence (hold last expected)

    Internally propagates a *bin distribution*:
      dist_{k+1} = dist_k @ P(context_{k+1})
      expected = dist_{k+1} · rep
    """
    H = int(horizon_steps)
    if H <= 0:
        return np.zeros(0, dtype=float)

    out = np.zeros(H, dtype=float)
    out[0] = float(max(0.0, current_ppfd))

    if bundle is None:
        # Persistence fallback across horizon; but still zero out night by a simple heuristic
        # (If you want stronger night handling without sun_table, keep persistence).
        return out + 0.0  # just returns current for all steps (caller can override if desired)

    K = len(bundle.rep)
    b0 = digitize_ppfd(out[0], bundle.edges)
    dist = np.zeros(K, dtype=float)
    dist[b0] = 1.0

    last_expected = out[0]

    for i in range(1, H):
        ts_i = now + pd.Timedelta(minutes=i * step_minutes)
        key = context_from_timestamp(ts_i, bundle.sun_table, bundle.n_zones)
        is_day = key[1]
        P = bundle.probs.get(key, None)

        if P is None:
            if logger is not None:
                logger.warning(f"Markov context missing for key={key} at {ts_i}. Using fallback.")
            if is_day == 0:
                last_expected = 0.0
                # reset distribution to "0 bin" to prevent drift
                b0 = digitize_ppfd(0.0, bundle.edges)
                dist[:] = 0.0
                dist[b0] = 1.0
            else:
                # persistence
                last_expected = float(last_expected)
                b = digitize_ppfd(last_expected, bundle.edges)
                dist[:] = 0.0
                dist[b] = 1.0
        else:
            P = np.asarray(P, dtype=float)
            # dist_{k+1} = dist_k @ P
            dist = dist @ P
            dist_sum = float(dist.sum())
            if not np.isfinite(dist_sum) or dist_sum <= 0:
                # Defensive: reset to persistence
                if logger is not None:
                    logger.warning(f"Markov distribution became invalid at {ts_i}. Resetting to persistence.")
                b = digitize_ppfd(last_expected, bundle.edges)
                dist = np.zeros(K, dtype=float)
                dist[b] = 1.0
            else:
                dist = dist / dist_sum

            last_expected = float(dist.dot(bundle.rep))
            if is_day == 0:
                # If context says night, enforce near-zero
                last_expected = 0.0

        out[i] = max(0.0, last_expected)

    return out


# =============================================================================
# Optimization (greedy but correct allocator)
# =============================================================================

@dataclass
class LedOptimizationResult:
    led_schedule_ppfd: np.ndarray
    required_led_dli: float
    max_led_dli_possible: float
    predicted_final_dli: float
    shortfall_dli: float


def optimize_led_schedule(
    forecast_sun_ppfd: np.ndarray,
    dli_target_total: float,
    dli_so_far: float,
    step_seconds: float,
    ppfd_max_absorb: float,
    led_ppfd_max: float,
) -> LedOptimizationResult:
    """
    Compute an LED schedule over the remaining horizon (length H) such that:
      0 <= led_i <= LED_PPFD_MAX
      sun_i + led_i <= PPFD_MAX_ABSORB
    and DLI target is met (if feasible) with minimal LED.

    Because cost is proportional to total LED DLI (linear and uniform), any schedule
    that meets the target with equality uses the same total LED DLI. The key is to
    avoid *wasting sunlight* by never adding LED when there is no headroom.

    Greedy allocator:
      - Determine per-step capacity cap_i = min(LED_PPFD_MAX, max(0, PPFD_MAX_ABSORB - sun_i))
      - Determine required LED DLI after accounting for forecast sunlight
      - Allocate required LED PPFD "mass" into steps in descending cap_i order
        (i.e., prefer low-sunlight intervals), which guarantees feasibility when feasible.

    This naturally makes LEDs OFF near midday when sunlight is high (headroom ~ 0),
    shifting compensation to morning/evening.
    """
    sun = np.asarray(forecast_sun_ppfd, dtype=float)
    H = len(sun)
    led = np.zeros(H, dtype=float)

    # Remaining DLI needed overall
    dli_needed_total = max(0.0, float(dli_target_total) - float(dli_so_far))

    # Forecast sunlight contribution if LEDs are 0 in the remaining horizon
    sun_capped = np.minimum(sun, float(ppfd_max_absorb))
    dli_sun_future = float(sun_capped.sum() * step_seconds / 1e6)

    required_led_dli = max(0.0, dli_needed_total - dli_sun_future)

    # Per-step LED capacity without violating absorb cap
    cap = np.minimum(float(led_ppfd_max), np.maximum(0.0, float(ppfd_max_absorb) - sun))
    max_led_dli_possible = float(cap.sum() * step_seconds / 1e6)

    if required_led_dli <= 1e-12 or H == 0:
        predicted_final = float(dli_so_far + dli_sun_future)
        return LedOptimizationResult(led, required_led_dli, max_led_dli_possible, predicted_final, 0.0)

    # Convert required LED DLI to total PPFD-sum budget across steps
    # required_led_dli = sum(led_i * step_seconds / 1e6)  => sum(led_i) = required_led_dli * 1e6 / step_seconds
    required_led_ppfd_sum = float(required_led_dli * 1e6 / step_seconds)

    # Allocate to steps with largest headroom first (typically morning/evening)
    idx = np.argsort(-cap)  # descending
    remaining = required_led_ppfd_sum
    for j in idx:
        if remaining <= 1e-9:
            break
        if cap[j] <= 0:
            continue
        alloc = min(float(cap[j]), remaining)
        led[j] = alloc
        remaining -= alloc

    # If remaining > 0 => infeasible to hit target under constraints
    delivered_led_ppfd_sum = float(led.sum())
    delivered_led_dli = delivered_led_ppfd_sum * step_seconds / 1e6
    shortfall_dli = max(0.0, required_led_dli - delivered_led_dli)

    predicted_final = float(dli_so_far + dli_sun_future + delivered_led_dli)

    return LedOptimizationResult(led, required_led_dli, max_led_dli_possible, predicted_final, shortfall_dli)


def compute_hindsight_optimal(
    known_sun_ppfd_series: np.ndarray,
    dli_target_total: float,
    step_seconds: float,
    ppfd_max_absorb: float,
    led_ppfd_max: float,
) -> np.ndarray:
    """
    Offline "hindsight optimal" LED schedule computed using the fully known
    sunlight PPFD series over the whole photoperiod (same constraints).

    Returns LED PPFD schedule (length H).
    """
    sun = np.asarray(known_sun_ppfd_series, dtype=float)
    H = len(sun)
    if H == 0:
        return np.zeros(0, dtype=float)

    sun_capped = np.minimum(sun, float(ppfd_max_absorb))
    dli_sun = float(sun_capped.sum() * step_seconds / 1e6)

    led_needed_dli = max(0.0, float(dli_target_total) - dli_sun)

    cap = np.minimum(float(led_ppfd_max), np.maximum(0.0, float(ppfd_max_absorb) - sun))
    led = np.zeros(H, dtype=float)

    if led_needed_dli <= 1e-12:
        return led

    required_led_ppfd_sum = float(led_needed_dli * 1e6 / step_seconds)

    idx = np.argsort(-cap)
    remaining = required_led_ppfd_sum
    for j in idx:
        if remaining <= 1e-9:
            break
        if cap[j] <= 0:
            continue
        alloc = min(float(cap[j]), remaining)
        led[j] = alloc
        remaining -= alloc

    return led


# =============================================================================
# Time helpers
# =============================================================================

def parse_hhmm(s: str) -> dtime:
    parts = s.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time string: {s}")
    hh = int(parts[0])
    mm = int(parts[1])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"Invalid HH:MM time string: {s}")
    return dtime(hour=hh, minute=mm)


def floor_to_step(dt: datetime, step_minutes: int) -> datetime:
    """
    Floor a datetime to the nearest lower multiple of step_minutes.
    """
    dt0 = dt.replace(second=0, microsecond=0)
    minute = dt0.minute
    floored_minute = (minute // step_minutes) * step_minutes
    return dt0.replace(minute=floored_minute)


def sleep_until(target: datetime) -> None:
    """
    Sleep until the target datetime (best-effort).
    """
    while True:
        now = datetime.now(target.tzinfo)
        delta = (target - now).total_seconds()
        if delta <= 0:
            return
        time.sleep(min(delta, 1.0))


# =============================================================================
# Measurements (stub)
# =============================================================================

class SunlightSimulator:
    """
    Simple, deterministic sunlight PPFD simulator so the program runs as-is.
    Replace read_current_ppfd() with your sensor/MQTT integration when ready.
    """
    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)

    def read(self, ts: datetime) -> float:
        # A smooth daily curve with a midday peak; add mild noise.
        # Units: µmol m^-2 s^-1
        # NOTE: This is a stub. Replace with real sensor reading.
        hour = ts.hour + ts.minute / 60.0
        # Peak around 13:00 local
        peak_hour = 13.0
        width = 3.0  # hours (std-dev-like)
        base = 0.0
        amp = 700.0

        sun = base + amp * math.exp(-0.5 * ((hour - peak_hour) / width) ** 2)

        # Night-ish cutoff for realism (very low outside 6-20)
        if hour < 6.0 or hour > 20.0:
            sun *= 0.05

        noise = self.rng.normal(0.0, 20.0)
        return float(max(0.0, sun + noise))


_sim = SunlightSimulator(SIM_SEED)


def read_current_ppfd(ts: datetime) -> float:
    """
    Placeholder for reading current sunlight PPFD from a sensor or MQTT.
    Replace this function body with your hardware integration.

    Requirements:
      - Must return a float PPFD in µmol m^-2 s^-1 (sunlight only).
      - Should be robust to failures (return last value or 0 and log a warning).

    NOTE: This is the only place you should need to modify for real deployment.
    """
    # --- Replace below with your sensor read ---
    return _sim.read(ts)
    # --- End sensor read ---


# =============================================================================
# Main controller
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_PATH, help="Path to ppfd_markov_model.pkl")
    ap.add_argument("--out_dir", default=OUTPUT_DIR, help="Output directory")
    ap.add_argument("--simulate", action="store_true", help="Run fast without sleeping (simulation)")
    ap.add_argument("--realtime", action="store_true", help="Force real-time mode (sleep 5 minutes per step)")
    args = ap.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logging(out_dir)

    simulation = SIMULATION_MODE
    if args.simulate:
        simulation = True
    if args.realtime:
        simulation = False

    # Timezone setup
    tzinfo = None
    if TIMEZONE:
        if ZoneInfo is None:
            logger.warning("zoneinfo not available; running with naive local datetimes.")
        else:
            try:
                tzinfo = ZoneInfo(TIMEZONE)
            except Exception as e:
                logger.warning(f"Failed to load timezone '{TIMEZONE}': {e}. Running with naive local datetimes.")
                tzinfo = None

    now = datetime.now(tzinfo)
    now = floor_to_step(now, CONTROL_STEP_MIN)

    # Determine photoperiod start/end
    if PHOTOPERIOD_START_HHMM is None:
        start = now
    else:
        t_start = parse_hhmm(PHOTOPERIOD_START_HHMM)
        start_today = datetime.combine(now.date(), t_start)
        if tzinfo is not None:
            start_today = start_today.replace(tzinfo=tzinfo)

        end_today = start_today + timedelta(hours=float(PHOTOPERIOD_HOURS))

        if now < start_today:
            start = start_today
        elif now <= end_today:
            start = now  # start immediately if already in window
        else:
            start = now  # if window passed, start immediately (new photoperiod starts now)

    end = start + timedelta(hours=float(PHOTOPERIOD_HOURS))

    step_seconds = float(CONTROL_STEP_MIN) * 60.0
    total_steps = int(math.ceil((end - start).total_seconds() / step_seconds))
    if total_steps <= 0:
        logger.error("Photoperiod length results in zero steps; nothing to do.")
        return

    times = [start + timedelta(seconds=i * step_seconds) for i in range(total_steps)]
    start_str = start.isoformat()
    end_str = end.isoformat()

    logger.info("==============================================")
    logger.info("LED DLI Markov Controller")
    logger.info("==============================================")
    logger.info(f"Mode: {'SIMULATION' if simulation else 'REAL-TIME'}")
    logger.info(f"Photoperiod start: {start_str}")
    logger.info(f"Photoperiod end:   {end_str}")
    logger.info(f"Step: {CONTROL_STEP_MIN} min ({step_seconds:.0f} s), steps={total_steps}")
    logger.info(f"DLI target: {DLI_TARGET_MOL_M2_DAY:.3f} mol/m^2")
    logger.info(f"Constraints: PPFD_MAX_ABSORB={PPFD_MAX_ABSORB:.1f}, LED_PPFD_MAX={LED_PPFD_MAX:.1f}")
    logger.info("==============================================")

    # If real-time and start is in the future, wait
    if not simulation and datetime.now(tzinfo) < start:
        logger.info(f"Waiting until photoperiod start ({start.isoformat()}) ...")
        sleep_until(start)

    # Load Markov model
    bundle = load_markov_model(args.model, logger)

    records: List[dict] = []
    cumulative_dli = 0.0

    prev_sun: Optional[float] = None
    prev_t: Optional[pd.Timestamp] = None

    for k, t in enumerate(times):
        if not simulation:
            sleep_until(t)

        # Use scheduled time for logging even in real-time mode
        ts = t
        ts_pd = pd.Timestamp(ts)

        # Read sunlight
        sun_meas = float(read_current_ppfd(ts))
        sun_meas = max(0.0, sun_meas)

        # One-step forecast (for this time) based on previous measurement
        if bundle is not None and prev_sun is not None and prev_t is not None:
            sun_forecast_1 = markov_one_step_expected(bundle, prev_sun, ts_pd)
        else:
            sun_forecast_1 = sun_meas  # best available

        # Remaining horizon includes current step
        H = total_steps - k

        # Forecast sunlight over remaining steps (use measurement for current step)
        if bundle is not None:
            sun_forecast_h = markov_forecast(
                current_ppfd=sun_meas,
                now=ts_pd,
                horizon_steps=H,
                bundle=bundle,
                step_minutes=CONTROL_STEP_MIN,
                logger=None,  # set logger to see missing-context warnings every step
            )
        else:
            sun_forecast_h = np.full(H, sun_meas, dtype=float)

        # Optimize LED schedule for remaining horizon
        opt = optimize_led_schedule(
            forecast_sun_ppfd=sun_forecast_h,
            dli_target_total=float(DLI_TARGET_MOL_M2_DAY),
            dli_so_far=float(cumulative_dli),
            step_seconds=step_seconds,
            ppfd_max_absorb=float(PPFD_MAX_ABSORB),
            led_ppfd_max=float(LED_PPFD_MAX),
        )

        led_cmd = float(opt.led_schedule_ppfd[0]) if len(opt.led_schedule_ppfd) else 0.0
        led_cmd = float(np.clip(led_cmd, 0.0, float(LED_PPFD_MAX)))

        # Apply cap: absorbed total PPFD
        total_ppfd = float(min(float(PPFD_MAX_ABSORB), sun_meas + led_cmd))

        # Absorbed sunlight and absorbed LED (for diagnostics)
        led_absorbed = float(min(led_cmd, max(0.0, float(PPFD_MAX_ABSORB) - sun_meas)))
        sun_absorbed = float(min(sun_meas, max(0.0, float(PPFD_MAX_ABSORB) - led_cmd)))

        inc_dli = total_ppfd * step_seconds / 1e6
        cumulative_dli += inc_dli

        rec = dict(
            timestamp=ts,
            sunlight_ppfd=sun_meas,
            forecast_sun_ppfd=sun_forecast_1,
            led_ppfd_cmd=led_cmd,
            total_ppfd=total_ppfd,
            sun_absorbed_ppfd=sun_absorbed,
            led_absorbed_ppfd=led_absorbed,
            incremental_dli=inc_dli,
            cumulative_dli=cumulative_dli,
            required_led_dli_remaining=opt.required_led_dli,
            max_led_dli_possible_remaining=opt.max_led_dli_possible,
            predicted_final_dli=opt.predicted_final_dli,
            predicted_shortfall_dli=opt.shortfall_dli,
        )
        records.append(rec)

        logger.info(
            f"[{k+1:03d}/{total_steps}] {ts.isoformat()} | "
            f"Sun={sun_meas:7.1f} | LED={led_cmd:6.1f} | Total={total_ppfd:7.1f} | "
            f"CumDLI={cumulative_dli:6.3f} | "
            f"ReqLED(rem)={opt.required_led_dli:6.3f} | Shortfall(pred)={opt.shortfall_dli:6.3f}"
        )

        # Update for next step's one-step forecast
        prev_sun = sun_meas
        prev_t = ts_pd

    df = pd.DataFrame(records)

    # Compute hindsight optimal baseline using fully measured sunlight
    sun_series = df["sunlight_ppfd"].to_numpy(dtype=float)
    led_h = compute_hindsight_optimal(
        known_sun_ppfd_series=sun_series,
        dli_target_total=float(DLI_TARGET_MOL_M2_DAY),
        step_seconds=step_seconds,
        ppfd_max_absorb=float(PPFD_MAX_ABSORB),
        led_ppfd_max=float(LED_PPFD_MAX),
    )

    df["hindsight_led_ppfd"] = led_h
    df["hindsight_total_ppfd"] = np.minimum(df["sunlight_ppfd"].to_numpy() + led_h, float(PPFD_MAX_ABSORB))
    df["hindsight_incremental_dli"] = df["hindsight_total_ppfd"] * step_seconds / 1e6
    df["hindsight_cumulative_dli"] = df["hindsight_incremental_dli"].cumsum()

    # Save CSV
    csv_path = os.path.join(out_dir, "run_log.csv")
    df.to_csv(csv_path, index=False)

    # End-of-run report
    led_dli_emitted = float((df["led_ppfd_cmd"].to_numpy() * step_seconds / 1e6).sum())
    led_dli_absorbed = float((df["led_absorbed_ppfd"].to_numpy() * step_seconds / 1e6).sum())
    sun_dli_absorbed = float((df["sun_absorbed_ppfd"].to_numpy() * step_seconds / 1e6).sum())
    final_dli = float(df["cumulative_dli"].iloc[-1])
    target = float(DLI_TARGET_MOL_M2_DAY)
    err = final_dli - target

    # Feasibility check using realized sun: maximum achievable DLI under constraints
    cap_real = np.minimum(float(LED_PPFD_MAX), np.maximum(0.0, float(PPFD_MAX_ABSORB) - sun_series))
    max_dli_real = float((np.minimum(sun_series, float(PPFD_MAX_ABSORB)).sum() + cap_real.sum()) * step_seconds / 1e6)

    logger.info("\n==================== End of Run Report ====================")
    logger.info(f"Photoperiod: {start_str} -> {end_str} | steps={total_steps} | step={CONTROL_STEP_MIN} min")
    logger.info(f"Target DLI:           {target:.4f} mol/m^2")
    logger.info(f"Final achieved DLI:   {final_dli:.4f} mol/m^2 (error {err:+.4f})")
    logger.info(f"Sunlight DLI (abs):   {sun_dli_absorbed:.4f} mol/m^2 (capped at {PPFD_MAX_ABSORB:.1f} PPFD)")
    logger.info(f"LED DLI (emitted):    {led_dli_emitted:.4f} mol/m^2")
    logger.info(f"LED DLI (absorbed):   {led_dli_absorbed:.4f} mol/m^2")
    logger.info(f"Max achievable DLI (given realized sun + LED caps): {max_dli_real:.4f} mol/m^2")

    if max_dli_real + 1e-9 < target:
        logger.warning(
            "INFEASIBLE: Even with LEDs at maximum in all feasible intervals, "
            f"the target cannot be reached. Best possible is {max_dli_real:.4f}, "
            f"shortfall {target - max_dli_real:.4f} mol/m^2."
        )
    elif final_dli + 1e-6 < target:
        logger.warning(
            "SHORTFALL: Target was feasible under realized sun, but was not met. "
            "This can happen due to forecast error or if LED was delayed too aggressively. "
            "Consider adding a safety margin or allocating some LED earlier."
        )
    else:
        logger.info("Target met (or exceeded).")

    logger.info(f"Saved CSV: {csv_path}")

    # Plots
    plot_path = os.path.join(out_dir, "plots.png")
    make_plots(df, plot_path, target=float(DLI_TARGET_MOL_M2_DAY), ppfd_cap=float(PPFD_MAX_ABSORB))
    logger.info(f"Saved plots: {plot_path}")
    logger.info("===========================================================")


def make_plots(df: pd.DataFrame, out_path: str, target: float, ppfd_cap: float) -> None:
    """
    Create:
      - PPFD time series: sunlight, commanded LED, total (capped), PPFD cap line,
        and hindsight-optimal LED schedule overlay.
      - Cumulative DLI vs target, with hindsight baseline.
    """
    ts = pd.to_datetime(df["timestamp"])
    sun = df["sunlight_ppfd"].to_numpy(dtype=float)
    led = df["led_ppfd_cmd"].to_numpy(dtype=float)
    total = df["total_ppfd"].to_numpy(dtype=float)

    led_h = df["hindsight_led_ppfd"].to_numpy(dtype=float)
    total_h = df["hindsight_total_ppfd"].to_numpy(dtype=float)

    cum = df["cumulative_dli"].to_numpy(dtype=float)
    cum_h = df["hindsight_cumulative_dli"].to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Top: PPFD series
    ax1.plot(ts, sun, label="Measured sunlight PPFD")
    ax1.plot(ts, led, label="Commanded LED PPFD (receding horizon)")
    ax1.plot(ts, total, label="Total absorbed PPFD (sun+LED capped)")
    ax1.plot(ts, led_h, linestyle="--", label="Hindsight-optimal LED PPFD (offline)")
    ax1.axhline(ppfd_cap, linestyle=":", label=f"PPFD_MAX_ABSORB = {ppfd_cap:g}")
    ax1.set_ylabel("PPFD (µmol m$^{-2}$ s$^{-1}$)")
    ax1.set_title("PPFD and LED compensation over photoperiod")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Bottom: cumulative DLI
    ax2.plot(ts, cum, label="Cumulative DLI (receding horizon)")
    ax2.plot(ts, cum_h, linestyle="--", label="Cumulative DLI (hindsight baseline)")
    ax2.axhline(target, linestyle=":", label=f"DLI target = {target:g}")
    ax2.set_ylabel("DLI (mol m$^{-2}$)")
    ax2.set_xlabel("Time")
    ax2.set_title("Cumulative DLI vs target")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
