#!/usr/bin/env python3
"""
PPFD Markov + Photoperiod/Daylight + Online DLI (MPC-style) LED optimization

This script loads a *saved* Markov PPFD model from the exact artifacts you provided:
- Preferred: .npz file that contains keys:
    bin_edges, bin_centers, transition_matrix, transition_counts, state_counts,
    n_transitions, expected_step_seconds, smoothing_alpha
- Fallback: CSV components:
    *_bin_edges.csv, *_bin_centers.csv, *_transition_matrix.csv, *_transition_counts.csv

Then it provides:
- predict_next_ppfd(current_ppfd, method="expected"|"sample")
- robust photoperiod + sunrise/sunset overlap with float-hours and midnight wrapping
- online optimization to meet DLI_TARGET over the current photoperiod using history so far
  (cvxpy if available, otherwise a robust heuristic fallback)
- a runnable simulation demo + CSV export

Run:
  python3 ppfd_markov_mpc_dli.py --model clemson_ppfd_markov_train2018_2023.npz --out_csv results.csv

"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# -----------------------------
# Utilities: time intervals
# -----------------------------

MIN_PER_DAY = 24 * 60


def _mins(h_float: float) -> float:
    return float(h_float) * 60.0


def _wrap_min(x: float) -> float:
    # keep within [0, 1440)
    return float(x % MIN_PER_DAY)


def _segments_for_interval(start_min: float, end_min: float) -> List[Tuple[float, float]]:
    """
    Return list of non-wrapping segments in [0,1440] for an interval that may wrap midnight.
    start_min and end_min are in minutes (can be outside range; will wrap).
    """
    s = _wrap_min(start_min)
    e = _wrap_min(end_min)
    if s == e:
        # Interpret as full-day interval ONLY if caller explicitly wants that; here treat as empty.
        return []
    if s < e:
        return [(s, e)]
    # wraps
    return [(s, MIN_PER_DAY), (0.0, e)]


def _segments_for_step(step_start_min: float, dt_min: float) -> List[Tuple[float, float]]:
    s = _wrap_min(step_start_min)
    e = s + float(dt_min)
    if e <= MIN_PER_DAY:
        return [(s, e)]
    return [(s, MIN_PER_DAY), (0.0, e - MIN_PER_DAY)]


def _intersect_segments(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for (a0, a1) in a:
        for (b0, b1) in b:
            lo = max(a0, b0)
            hi = min(a1, b1)
            if hi > lo:
                out.append((lo, hi))
    return out


def _overlap_minutes(step_segs: Sequence[Tuple[float, float]], interval_segs: Sequence[Tuple[float, float]]) -> float:
    total = 0.0
    for (s0, s1) in step_segs:
        for (i0, i1) in interval_segs:
            lo = max(s0, i0)
            hi = min(s1, i1)
            if hi > lo:
                total += hi - lo
    return total


@dataclass(frozen=True)
class Schedule:
    photoperiod_start_h: float
    photoperiod_end_h: float
    sunrise_h: float
    sunset_h: float
    dt_min: float

    def photoperiod_segments(self) -> List[Tuple[float, float]]:
        return _segments_for_interval(_mins(self.photoperiod_start_h), _mins(self.photoperiod_end_h))

    def daylight_segments(self) -> List[Tuple[float, float]]:
        return _segments_for_interval(_mins(self.sunrise_h), _mins(self.sunset_h))

    def fractions_for_step(self, step_start_min: float) -> Tuple[float, float, float]:
        """
        Returns (f_photo, f_day, f_photo_day) fractions in [0,1] for this step.
        f_photo_day is the fraction of the step that is both in photoperiod AND daylight.
        """
        step_segs = _segments_for_step(step_start_min, self.dt_min)
        p = self.photoperiod_segments()
        d = self.daylight_segments()
        f_photo = _overlap_minutes(step_segs, p) / float(self.dt_min) if p else 0.0
        f_day = _overlap_minutes(step_segs, d) / float(self.dt_min) if d else 0.0
        pd = _intersect_segments(p, d) if (p and d) else []
        f_photo_day = _overlap_minutes(step_segs, pd) / float(self.dt_min) if pd else 0.0
        # numerical guard
        f_photo = min(max(f_photo, 0.0), 1.0)
        f_day = min(max(f_day, 0.0), 1.0)
        f_photo_day = min(max(f_photo_day, 0.0), 1.0)
        return f_photo, f_day, f_photo_day

    def photoperiod_crosses_midnight(self) -> bool:
        s = _wrap_min(_mins(self.photoperiod_start_h))
        e = _wrap_min(_mins(self.photoperiod_end_h))
        return (s != e) and (s > e)


# -----------------------------
# Markov model loading/prediction
# -----------------------------

@dataclass
class MarkovPPFDModel:
    bin_edges: np.ndarray           # (n_bins+1,)
    bin_centers: np.ndarray         # (n_bins,)
    transition_matrix: np.ndarray   # (n_bins,n_bins)
    transition_counts: Optional[np.ndarray] = None
    state_counts: Optional[np.ndarray] = None
    n_transitions: Optional[int] = None
    expected_step_seconds: Optional[float] = None
    smoothing_alpha: Optional[float] = None

    @property
    def n_bins(self) -> int:
        return int(self.bin_centers.shape[0])

    def _bin_index(self, ppfd: float) -> int:
        # map value to bin index using edges
        x = float(ppfd)
        idx = int(np.searchsorted(self.bin_edges, x, side="right") - 1)
        if idx < 0:
            return 0
        if idx >= self.n_bins:
            return self.n_bins - 1
        return idx

    def predict_next_ppfd(self, current_ppfd: float, method: str = "expected", rng: Optional[np.random.Generator] = None) -> float:
        """
        Predict next PPFD given current PPFD using the loaded Markov transition matrix.
        - expected: returns E[PPFD_{t+1} | PPFD_t] using bin centers
        - sample: samples a next bin and returns its center
        """
        if rng is None:
            rng = np.random.default_rng()

        i = self._bin_index(current_ppfd)
        probs = self.transition_matrix[i].astype(float)
        # normalize defensively
        s = probs.sum()
        if not np.isfinite(s) or s <= 0:
            probs = np.ones_like(probs) / probs.size
        else:
            probs = probs / s

        if method == "expected":
            return float(np.dot(probs, self.bin_centers))
        elif method == "sample":
            j = int(rng.choice(self.n_bins, p=probs))
            return float(self.bin_centers[j])
        else:
            raise ValueError("method must be 'expected' or 'sample'")

    @staticmethod
    def from_npz(npz_path: Path) -> "MarkovPPFDModel":
        arr = np.load(str(npz_path), allow_pickle=True)
        required = ["bin_edges", "bin_centers", "transition_matrix"]
        missing = [k for k in required if k not in arr.files]
        if missing:
            raise ValueError(f"{npz_path} missing required keys: {missing}. Found keys: {arr.files}")

        bin_edges = np.asarray(arr["bin_edges"], dtype=float).reshape(-1)
        bin_centers = np.asarray(arr["bin_centers"], dtype=float).reshape(-1)
        P = np.asarray(arr["transition_matrix"], dtype=float)

        # Optional extras (exact keys as saved)
        transition_counts = np.asarray(arr["transition_counts"], dtype=float) if "transition_counts" in arr.files else None
        state_counts = np.asarray(arr["state_counts"], dtype=float).reshape(-1) if "state_counts" in arr.files else None
        n_transitions = int(np.asarray(arr["n_transitions"]).reshape(-1)[0]) if "n_transitions" in arr.files else None
        expected_step_seconds = float(np.asarray(arr["expected_step_seconds"]).reshape(-1)[0]) if "expected_step_seconds" in arr.files else None
        smoothing_alpha = float(np.asarray(arr["smoothing_alpha"]).reshape(-1)[0]) if "smoothing_alpha" in arr.files else None

        # validate shapes
        n = int(bin_centers.shape[0])
        if bin_edges.shape[0] != n + 1:
            raise ValueError(f"bin_edges length {bin_edges.shape[0]} != n_bins+1 {n+1}")
        if P.shape != (n, n):
            raise ValueError(f"transition_matrix shape {P.shape} != ({n},{n})")

        # normalize rows defensively
        row_sums = P.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(row_sums > 0, P / row_sums, 1.0 / n)

        return MarkovPPFDModel(
            bin_edges=bin_edges,
            bin_centers=bin_centers,
            transition_matrix=P,
            transition_counts=transition_counts,
            state_counts=state_counts,
            n_transitions=n_transitions,
            expected_step_seconds=expected_step_seconds,
            smoothing_alpha=smoothing_alpha,
        )

    @staticmethod
    def _read_1col_csv_numeric(path: Path) -> np.ndarray:
        df = pd.read_csv(path, header=None)
        # take first column, coerce numeric, drop non-numeric (e.g., header strings)
        s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
        return s.to_numpy(dtype=float)

    @staticmethod
    def _read_matrix_csv_numeric(path: Path) -> np.ndarray:
        df = pd.read_csv(path, header=None)
        df = df.apply(pd.to_numeric, errors="coerce")
        # If saved with labels, top-left often NaN and first row/col are bin centers.
        if df.shape[0] >= 2 and df.shape[1] >= 2 and pd.isna(df.iat[0, 0]):
            df2 = df.iloc[1:, 1:]
        else:
            df2 = df
        mat = df2.to_numpy(dtype=float)
        return mat

    @staticmethod
    def from_csv_components(bin_edges_csv: Path, bin_centers_csv: Path, transition_matrix_csv: Path,
                            transition_counts_csv: Optional[Path] = None) -> "MarkovPPFDModel":
        bin_edges = MarkovPPFDModel._read_1col_csv_numeric(bin_edges_csv)
        bin_centers = MarkovPPFDModel._read_1col_csv_numeric(bin_centers_csv)

        P = MarkovPPFDModel._read_matrix_csv_numeric(transition_matrix_csv)

        transition_counts = None
        if transition_counts_csv is not None and transition_counts_csv.exists():
            transition_counts = MarkovPPFDModel._read_matrix_csv_numeric(transition_counts_csv)

        n = int(bin_centers.shape[0])
        # Some CSVs store centers/edges with labels; handle common off-by-1 cases
        if bin_edges.shape[0] == n + 2:
            # likely had a header string row removed already? (rare). Drop first element.
            bin_edges = bin_edges[1:]
        if bin_edges.shape[0] != n + 1:
            raise ValueError(f"CSV bin_edges length {bin_edges.shape[0]} != n_bins+1 {n+1}")
        if P.shape != (n, n):
            raise ValueError(f"CSV transition_matrix shape {P.shape} != ({n},{n})")

        row_sums = P.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = np.where(row_sums > 0, P / row_sums, 1.0 / n)

        return MarkovPPFDModel(
            bin_edges=bin_edges,
            bin_centers=bin_centers,
            transition_matrix=P,
            transition_counts=transition_counts,
        )


def load_markov_model(model_path: Path) -> MarkovPPFDModel:
    """
    Load the Markov model from the provided path, using the exact artifacts present.
    Priority:
      1) .npz (single-file, contains required keys)
      2) if .json/.txt metadata provided, look for a same-stem .npz next to it
      3) CSV components next to it with same prefix
      4) if a directory is provided, find a single .npz inside
    """
    model_path = model_path.expanduser().resolve()

    if model_path.is_dir():
        npzs = sorted(model_path.glob("*.npz"))
        if len(npzs) == 1:
            return MarkovPPFDModel.from_npz(npzs[0])
        if len(npzs) > 1:
            # choose the largest (usually the "real" one)
            npzs = sorted(npzs, key=lambda p: p.stat().st_size, reverse=True)
            return MarkovPPFDModel.from_npz(npzs[0])
        raise FileNotFoundError(f"No .npz found in directory: {model_path}")

    suffix = model_path.suffix.lower()

    if suffix == ".npz":
        return MarkovPPFDModel.from_npz(model_path)

    # If user points to metadata file, try same-stem .npz or CSVs
    if suffix in (".json", ".txt"):
        candidate_npz = model_path.with_suffix(".npz")
        if candidate_npz.exists():
            return MarkovPPFDModel.from_npz(candidate_npz)

        # CSV prefix: same stem
        prefix = model_path.with_suffix("")  # remove .json/.txt
        be = Path(str(prefix) + "_bin_edges.csv")
        bc = Path(str(prefix) + "_bin_centers.csv")
        tm = Path(str(prefix) + "_transition_matrix.csv")
        tc = Path(str(prefix) + "_transition_counts.csv")
        if be.exists() and bc.exists() and tm.exists():
            return MarkovPPFDModel.from_csv_components(be, bc, tm, tc if tc.exists() else None)

        raise FileNotFoundError(
            f"Provided metadata file {model_path} but couldn't find {candidate_npz.name} "
            f"or the CSV components next to it."
        )

    # If a CSV is given, try to infer prefix and load all components.
    if suffix == ".csv":
        name = model_path.name
        # strip known endings
        endings = ["_transition_matrix.csv", "_transition_counts.csv", "_bin_edges.csv", "_bin_centers.csv"]
        stem = name
        for e in endings:
            if name.endswith(e):
                stem = name[: -len(e)]
                break
        prefix = model_path.parent / stem
        be = Path(str(prefix) + "_bin_edges.csv")
        bc = Path(str(prefix) + "_bin_centers.csv")
        tm = Path(str(prefix) + "_transition_matrix.csv")
        tc = Path(str(prefix) + "_transition_counts.csv")
        if be.exists() and bc.exists() and tm.exists():
            return MarkovPPFDModel.from_csv_components(be, bc, tm, tc if tc.exists() else None)
        raise FileNotFoundError(f"Couldn't infer all CSV components from {model_path}")

    raise ValueError(f"Unsupported model file type: {model_path}")


# -----------------------------
# DLI + optimization
# -----------------------------

def ppfd_to_dli(ppfd_umol_m2_s: float, dt_seconds: float) -> float:
    return float(ppfd_umol_m2_s) * float(dt_seconds) / 1e6


def solve_led_plan_cvxpy(
    dli_remaining: float,
    sunlight_forecast_ppfd: np.ndarray,
    photo_fracs: np.ndarray,
    dt_seconds: float,
    led_max_ppfd: float,
    w_energy: float = 1.0,
    w_smooth: float = 0.05,
    w_slack: float = 1000.0,
) -> np.ndarray:
    """
    Solve an MPC plan over horizon length N:
      minimize energy + smoothness + slack
      s.t. 0<=led<=LED_MAX, and DLI achieved by end with slack
    """
    import cvxpy as cp

    N = int(len(sunlight_forecast_ppfd))
    led = cp.Variable(N)
    slack = cp.Variable(nonneg=True)

    # Effective DLI contributions during photoperiod fraction
    led_dli = cp.sum(cp.multiply(led, photo_fracs)) * (dt_seconds / 1e6)
    sun_dli = float(np.sum(sunlight_forecast_ppfd * photo_fracs) * (dt_seconds / 1e6))

    constraints = [
        led >= 0,
        led <= led_max_ppfd,
        led_dli + sun_dli + slack >= dli_remaining,  # allow slack if infeasible
    ]

    obj = w_energy * cp.sum(cp.multiply(led, photo_fracs))
    if N >= 2:
        obj += w_smooth * cp.sum_squares(led[1:] - led[:-1])
    obj += w_slack * slack

    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.OSQP, warm_start=True, verbose=False)

    if led.value is None or not np.all(np.isfinite(led.value)):
        # Fall back to a safe heuristic
        return np.zeros(N, dtype=float)
    return np.clip(np.asarray(led.value, dtype=float).reshape(-1), 0.0, float(led_max_ppfd))


def heuristic_led_step(
    dli_remaining: float,
    sunlight_forecast_ppfd: np.ndarray,
    photo_fracs: np.ndarray,
    dt_seconds: float,
    led_max_ppfd: float,
) -> float:
    """
    Simple robust fallback:
    compute required average PPFD over remaining photoperiod time minus forecast sunlight.
    """
    eff_time_sec = float(np.sum(photo_fracs) * dt_seconds)
    if eff_time_sec <= 1e-9:
        return 0.0

    # total sunlight DLI expected over remaining horizon
    sun_dli = float(np.sum(sunlight_forecast_ppfd * photo_fracs) * (dt_seconds / 1e6))
    dli_need_from_led = max(0.0, float(dli_remaining) - sun_dli)

    # required average LED PPFD over remaining effective time
    req_led_ppfd = dli_need_from_led * 1e6 / eff_time_sec
    return float(np.clip(req_led_ppfd, 0.0, float(led_max_ppfd)))


# -----------------------------
# Simulation demo
# -----------------------------

def simulate_one_day(
    model: MarkovPPFDModel,
    schedule: Schedule,
    dli_target: float,
    led_max_ppfd: float,
    sunlight_method: str = "sample",
    horizon_steps_cap: int = 96,
    seed: int = 1,
) -> pd.DataFrame:
    """
    Simulate 24h with dt_min resolution.
    If photoperiod crosses midnight, we *shift the simulation start* to PHOTOPERIOD_START so that
    one full photoperiod fits within the simulated 24h window.
    """
    rng = np.random.default_rng(seed)

    dt_min = float(schedule.dt_min)
    dt_seconds = dt_min * 60.0
    n_steps = int(round(MIN_PER_DAY / dt_min))
    if abs(n_steps * dt_min - MIN_PER_DAY) > 1e-6:
        raise ValueError("DT_MIN must divide 1440 minutes exactly for the simulation demo.")

    # Shift sim start if photoperiod wraps, so we include a full photoperiod window.
    sim_start_min = _mins(schedule.photoperiod_start_h) if schedule.photoperiod_crosses_midnight() else 0.0

    # Track arrays
    sunlight_raw = np.zeros(n_steps, dtype=float)  # raw Markov output (bin center) before daylight masking
    sunlight_eff = np.zeros(n_steps, dtype=float)  # effective for the step average over full dt
    led_cmd = np.zeros(n_steps, dtype=float)       # commanded PPFD (during photoperiod)
    led_eff = np.zeros(n_steps, dtype=float)       # effective average over full dt (accounts for partial photoperiod steps)
    total_eff = np.zeros(n_steps, dtype=float)
    f_photo = np.zeros(n_steps, dtype=float)
    f_day = np.zeros(n_steps, dtype=float)
    f_photo_day = np.zeros(n_steps, dtype=float)
    cum_dli = np.zeros(n_steps, dtype=float)

    # Start at 0 PPFD (night). Markov will evolve from there.
    current_ppfd = 0.0

    # Determine which steps are in the "controlled photoperiod window" for DLI accounting.
    # We define the *target* as DLI accumulated over the photoperiod segments within the simulated 24h window.
    # With the shift above, that corresponds to one complete photoperiod.
    photosegs = schedule.photoperiod_segments()

    def step_start_min(i: int) -> float:
        return sim_start_min + i * dt_min

    # Precompute fractions per step
    for i in range(n_steps):
        smin = step_start_min(i)
        fp, fd, fpd = schedule.fractions_for_step(smin)
        f_photo[i], f_day[i], f_photo_day[i] = fp, fd, fpd

    # We'll treat "in photoperiod" as f_photo>0 for that step.
    # Optimization horizon at time i extends to end of photoperiod within the 24h window.
    # Find photoperiod end boundary in minutes relative to sim_start timeline:
    # We'll compute the first end time > sim_start_min.
    photo_start_abs = sim_start_min + _wrap_min(_mins(schedule.photoperiod_start_h) - _wrap_min(sim_start_min))
    photo_end_min_wrapped = _wrap_min(_mins(schedule.photoperiod_end_h))
    # Determine photo end absolute time after sim_start:
    if schedule.photoperiod_crosses_midnight():
        # start->end is across midnight; with sim_start at phot_start, end is after crossing, so:
        photo_end_abs = sim_start_min + ((_mins(schedule.photoperiod_end_h) - _mins(schedule.photoperiod_start_h)) % MIN_PER_DAY)
    else:
        photo_end_abs = _mins(schedule.photoperiod_end_h)  # absolute in the day (since sim_start=0)
        if photo_end_abs < sim_start_min:
            photo_end_abs += MIN_PER_DAY

    # Main loop
    dli_so_far = 0.0
    for i in range(n_steps):
        # Markov sunlight prediction for the NEXT step based on current state.
        # We'll interpret current_ppfd as the "state" and generate the next value.
        next_sun = model.predict_next_ppfd(current_ppfd, method=sunlight_method, rng=rng)
        sunlight_raw[i] = next_sun

        # Apply daylight masking for the step (effective average over whole dt)
        sunlight_eff[i] = next_sun * f_day[i]

        # Online LED control only if step has photoperiod overlap
        if f_photo[i] > 0.0:
            # Remaining DLI needed for the current photoperiod
            dli_remaining = max(0.0, float(dli_target) - float(dli_so_far))

            # Determine remaining steps in photoperiod within this 24h simulation window
            t_abs = step_start_min(i)
            # remaining horizon limited by end of photoperiod
            remaining_minutes = max(0.0, float(photo_end_abs - t_abs))
            remaining_steps = int(math.ceil(remaining_minutes / dt_min))
            if remaining_steps <= 0:
                led_cmd[i] = 0.0
            else:
                N = min(remaining_steps, int(horizon_steps_cap))

                # Forecast sunlight over horizon using expected Markov rollout (more stable for planning)
                sun_fore = np.zeros(N, dtype=float)
                photo_fracs_fore = np.zeros(N, dtype=float)

                # roll out expected for planning, but include daylight & photoperiod intersection for DLI
                plan_ppfd = current_ppfd
                for k in range(N):
                    # Use expected rollout for planning stability
                    plan_ppfd = model.predict_next_ppfd(plan_ppfd, method="expected", rng=rng)
                    # compute future fractions at step i+k
                    idx = i + k
                    if idx < n_steps:
                        # For DLI from sunlight: we only count where both photoperiod and daylight overlap.
                        sun_fore[k] = plan_ppfd * f_photo_day[idx]  # effective average over full dt
                        photo_fracs_fore[k] = f_photo[idx]
                    else:
                        # beyond simulated day, treat as no contribution
                        sun_fore[k] = 0.0
                        photo_fracs_fore[k] = 0.0

                # sun_fore is already masked by f_photo_day; but solver expects raw sunlight avg over dt and multiplies by photo_fracs.
                # To keep it consistent, pass sunlight_forecast_ppfd as "effective avg during dt" that already accounts for daylight.
                # Then multiply by photo_fracs to count only the photoperiod portion. This slightly undercounts near boundaries but is safe.
                # A more exact approach would model intersection fractions directly.
                sunlight_forecast_avg = np.zeros(N, dtype=float)
                for k in range(N):
                    idx = i + k
                    if idx < n_steps:
                        # daylight effective over dt:
                        sunlight_forecast_avg[k] = plan_ppfd * f_day[idx]
                    else:
                        sunlight_forecast_avg[k] = 0.0

                try:
                    # If cvxpy exists, solve a plan; otherwise heuristic
                    try:
                        import cvxpy as _  # noqa: F401
                        use_cvx = True
                    except Exception:
                        use_cvx = False

                    if use_cvx:
                        plan = solve_led_plan_cvxpy(
                            dli_remaining=dli_remaining,
                            sunlight_forecast_ppfd=sunlight_forecast_avg,
                            photo_fracs=photo_fracs_fore,
                            dt_seconds=dt_seconds,
                            led_max_ppfd=led_max_ppfd,
                        )
                        led_cmd[i] = float(plan[0]) if plan.size > 0 else 0.0
                    else:
                        led_cmd[i] = heuristic_led_step(
                            dli_remaining=dli_remaining,
                            sunlight_forecast_ppfd=sunlight_forecast_avg,
                            photo_fracs=photo_fracs_fore,
                            dt_seconds=dt_seconds,
                            led_max_ppfd=led_max_ppfd,
                        )
                except Exception:
                    led_cmd[i] = 0.0
        else:
            led_cmd[i] = 0.0

        # Apply photoperiod masking to LED for effective average over the full dt
        led_eff[i] = led_cmd[i] * f_photo[i]

        total_eff[i] = sunlight_eff[i] + led_eff[i]

        # DLI accumulation:
        # sunlight counts only when both daylight and photoperiod overlap (f_photo_day)
        sun_dli = ppfd_to_dli(sunlight_raw[i] * f_photo_day[i], dt_seconds)
        led_dli = ppfd_to_dli(led_cmd[i] * f_photo[i], dt_seconds)
        dli_so_far += sun_dli + led_dli
        cum_dli[i] = dli_so_far

        # update Markov state to the realized sunlight (raw)
        current_ppfd = float(sunlight_raw[i])

    # Build output dataframe
    times = []
    for i in range(n_steps):
        abs_min = step_start_min(i)
        # convert to clock hour in [0,24)
        clock_min = _wrap_min(abs_min)
        hh = int(clock_min // 60)
        mm = int(round(clock_min % 60))
        timestr = f"{hh:02d}:{mm:02d}"
        times.append(timestr)

    df = pd.DataFrame({
        "step": np.arange(n_steps, dtype=int),
        "clock_time": times,
        "sunlight_ppfd": sunlight_eff,   # effective avg over dt (accounts daylight fraction)
        "led_ppfd": led_eff,             # effective avg over dt (accounts photoperiod fraction)
        "total_ppfd": total_eff,         # effective avg over dt
        "cumulative_dli": cum_dli,
        "sunlight_ppfd_raw": sunlight_raw,
        "led_ppfd_cmd": led_cmd,
        "f_photoperiod": f_photo,
        "f_daylight": f_day,
        "f_photo_daylight": f_photo_day,
    })

    return df


# -----------------------------
# CLI
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=False,
                    default=str(Path(__file__).with_name("clemson_ppfd_markov_train2018_2023.npz")),
                    help="Path to saved Markov model (.npz preferred). You can also pass the matching .json/.txt metadata file.")
    ap.add_argument("--dt_min", type=float, default=15.0, help="Timestep minutes (must divide 1440 for demo)")
    ap.add_argument("--phot_start", type=float, default=4.0, help="Photoperiod start hour (float)")
    ap.add_argument("--phot_end", type=float, default=20.0, help="Photoperiod end hour (float). Can be < start to cross midnight.")
    ap.add_argument("--sunrise", type=float, default=7.1, help="Sunrise hour (float)")
    ap.add_argument("--sunset", type=float, default=17.83, help="Sunset hour (float)")
    ap.add_argument("--dli_target", type=float, default=17.0, help="Target DLI (mol/m^2) over the photoperiod")
    ap.add_argument("--led_max", type=float, default=300.0, help="Max LED PPFD (umol/m^2/s)")
    ap.add_argument("--sunlight_method", type=str, default="sample", choices=["sample", "expected"],
                    help="How to generate simulated sunlight from Markov model (sample gives variability).")
    ap.add_argument("--out_csv", type=str, default="ppfd_mpc_results.csv", help="Output CSV filename")
    ap.add_argument("--seed", type=int, default=1, help="Random seed (only used if sunlight_method='sample')")
    args = ap.parse_args()

    model_path = Path(args.model)
    model = load_markov_model(model_path)

    # Informative printout
    print(f"[model] Loaded model from: {model_path}")
    print(f"[model] n_bins={model.n_bins}, expected_step_seconds={model.expected_step_seconds}, smoothing_alpha={model.smoothing_alpha}")
    print(f"[sim] dt_min={args.dt_min}, photoperiod={args.phot_start}->{args.phot_end}, daylight={args.sunrise}->{args.sunset}")
    print(f"[ctrl] DLI_TARGET={args.dli_target} mol/m^2, LED_MAX={args.led_max} umol/m^2/s")

    schedule = Schedule(
        photoperiod_start_h=float(args.phot_start),
        photoperiod_end_h=float(args.phot_end),
        sunrise_h=float(args.sunrise),
        sunset_h=float(args.sunset),
        dt_min=float(args.dt_min),
    )

    df = simulate_one_day(
        model=model,
        schedule=schedule,
        dli_target=float(args.dli_target),
        led_max_ppfd=float(args.led_max),
        sunlight_method=str(args.sunlight_method),
        seed=int(args.seed),
    )

    final_dli = float(df["cumulative_dli"].iloc[-1])
    err = final_dli - float(args.dli_target)
    print(f"[result] Final achieved DLI={final_dli:.4f} mol/m^2, error={err:+.4f} mol/m^2")

    out_path = Path(args.out_csv).expanduser().resolve()
    df.to_csv(out_path, index=False)
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
