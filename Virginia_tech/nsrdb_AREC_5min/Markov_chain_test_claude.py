#!/usr/bin/env python3
"""
ppfd_markov_predict_2024.py

Loads a trained PPFD Markov model from `ppfd_markov_model.pkl`, applies it to
NSRDB 5-min data for 2024, and evaluates forecast quality against baselines.

Evaluation:
- One-step-ahead expected PPFD at time t using the *actual* PPFD at time t-1
  (teacher forcing). This is the cleanest way to evaluate the Markov transition.
- Compared against: persistence, smart persistence, and climatology baselines.
- Reports RMSE, MAE, bias, 95/99th percentile errors, and max error.
- Breaks down Markov performance by daylight zone and by month.
- Also evaluates multi-step-ahead forecasts (1, 6, 12, 24, 48 steps) since
  the LP controller uses the full horizon, not just one step.

Usage:
  python ppfd_markov_predict_2024.py \
      --model ppfd_markov_model.pkl \
      --csv /mnt/data/AREC_nsrdb_goesconus_5min_2024.csv \
      --days 3 \
      --seed 7 \
      --out_dir plots_2024
"""

import argparse
import os
import pickle
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------
# NSRDB loader (matches your files)
# --------------------------
def load_nsrdb_5min(csv_path: str) -> pd.DataFrame:
    """
    NSRDB CSV format in your files:
      line 0: metadata header
      line 1: metadata values
      line 2: actual data header
      line 3+: data

    So we read with skiprows=2.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path, skiprows=2)

    required = ["Year", "Month", "Day", "Hour", "Minute", "GHI", "Solar Zenith Angle"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing columns: {missing}")

    ts = pd.to_datetime(
        dict(
            year=pd.to_numeric(df["Year"], errors="coerce"),
            month=pd.to_numeric(df["Month"], errors="coerce"),
            day=pd.to_numeric(df["Day"], errors="coerce"),
            hour=pd.to_numeric(df["Hour"], errors="coerce"),
            minute=pd.to_numeric(df["Minute"], errors="coerce"),
        ),
        errors="coerce",
    )
    df["timestamp"] = ts

    df["GHI"] = pd.to_numeric(df["GHI"], errors="coerce")
    df["Solar Zenith Angle"] = pd.to_numeric(df["Solar Zenith Angle"], errors="coerce")

    df = df.dropna(subset=["timestamp", "GHI", "Solar Zenith Angle"]).reset_index(drop=True)
    return df


# --------------------------
# Context helper (uses sun_table stored in the pickle)
# --------------------------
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
        # If leap day (366) isn't present, clamp to max available
        doy = min(doy, int(doy_values.max()))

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
    """
    b = int(np.digitize([ppfd], edges[1:])[0])
    K = len(edges) - 1
    return max(0, min(K - 1, b))


def predict_next_expected(model_dict: dict, ppfd_now: float, ts_next: pd.Timestamp,
                          sun_table: pd.DataFrame, n_zones: int) -> float:
    """
    One-step expected PPFD prediction for the next 5-min tick.
    """
    edges = model_dict["edges"]
    rep = model_dict["rep"]
    probs = model_dict["probs"]

    b = digitize_ppfd(ppfd_now, edges)
    key = context_from_timestamp(ts_next, sun_table, n_zones)

    P = probs.get(key, None)
    if P is None:
        return 0.0 if key[1] == 0 else float(ppfd_now)

    return float(P[b].dot(rep))


def predict_k_step_expected(model_dict: dict, ppfd_now: float, ts_list,
                            sun_table: pd.DataFrame, n_zones: int) -> np.ndarray:
    """
    Multi-step-ahead expected PPFD forecast starting from ppfd_now at ts_list[0].
    Returns an array of length len(ts_list)-1 with predictions for ts_list[1:].

    Propagates the full state distribution forward through the context-conditioned
    transition matrices, rather than just the mean (which would underestimate
    variance accumulation).
    """
    edges = model_dict["edges"]
    rep = model_dict["rep"]
    probs = model_dict["probs"]
    K = len(edges) - 1

    # Initial state distribution: delta on the current bin
    b0 = digitize_ppfd(ppfd_now, edges)
    dist = np.zeros(K)
    dist[b0] = 1.0

    preds = np.zeros(len(ts_list) - 1)
    for k in range(1, len(ts_list)):
        key = context_from_timestamp(pd.Timestamp(ts_list[k]), sun_table, n_zones)
        P = probs.get(key, None)
        if P is None:
            # Unseen context: keep the distribution, or collapse to night
            if key[1] == 0:
                dist = np.zeros(K); dist[0] = 1.0
            # else: leave dist unchanged
        else:
            dist = dist @ P  # propagate: P_{ij} = P(next=j | cur=i, ctx)
        preds[k - 1] = float(dist.dot(rep))
    return preds


# --------------------------
# Metric helpers
# --------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true[m] - y_pred[m])))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Positive = over-prediction, negative = under-prediction."""
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(y_pred[m] - y_true[m]))


def pct_error(y_true: np.ndarray, y_pred: np.ndarray, pct: float = 99) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return float("nan")
    return float(np.percentile(np.abs(y_true[m] - y_pred[m]), pct))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return {
        "label": label,
        "N": int(m.sum()),
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "Bias": bias(y_true, y_pred),
        "P95": pct_error(y_true, y_pred, 95),
        "P99": pct_error(y_true, y_pred, 99),
        "MaxErr": pct_error(y_true, y_pred, 100),
    }


# --------------------------
# Baseline forecasters
# --------------------------
def persistence_forecast(y: np.ndarray) -> np.ndarray:
    """pred[t+1] = y[t]. First sample is NaN."""
    pred = np.full_like(y, np.nan, dtype=float)
    pred[1:] = y[:-1]
    return pred


def climatology_forecast(df: pd.DataFrame, sun_table: pd.DataFrame, n_zones: int) -> np.ndarray:
    """
    Historical mean PPFD by (month, zone) context, computed from the provided df.

    NOTE: For a strict evaluation, compute this from the training years (2018-2023),
    pickle it, and load here. The in-sample version below is an optimistic proxy
    that is useful for quick sanity checks.
    """
    contexts = [context_from_timestamp(pd.Timestamp(t), sun_table, n_zones)
                for t in df["timestamp"].to_numpy()]
    tmp = df.copy()
    tmp["ctx"] = contexts
    clim_map = tmp.groupby("ctx")["ppfd_actual"].mean().to_dict()
    return np.array([clim_map.get(c, 0.0) for c in contexts])


def smart_persistence_forecast(df: pd.DataFrame, sun_table: pd.DataFrame, n_zones: int) -> np.ndarray:
    """
    Smart persistence: scale y[t] by the ratio of climatological PPFD at t+1 to t.
    This captures deterministic solar-geometry changes (morning ramp-up, evening decay)
    that plain persistence misses.
    """
    clim = climatology_forecast(df, sun_table, n_zones)
    y = df["ppfd_actual"].to_numpy()
    pred = np.full_like(y, np.nan, dtype=float)
    for i in range(len(y) - 1):
        if clim[i] > 1.0:  # avoid divide-by-zero at night
            pred[i + 1] = y[i] * (clim[i + 1] / clim[i])
        else:
            pred[i + 1] = clim[i + 1]  # fall back to climatology at night boundaries
    return pred


# --------------------------
# Main
# --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ppfd_markov_model.pkl", help="Path to ppfd_markov_model.pkl")
    ap.add_argument("--csv", default="AREC_nsrdb_goesconus_5min_2024.csv", help="Path to 2024 NSRDB csv")
    ap.add_argument("--days", type=int, default=3, help="Number of random days to plot")
    ap.add_argument("--seed", type=int, default=7, help="Random seed for selecting days")
    ap.add_argument("--out_dir", default="plots_2024", help="Directory to save plots (PNG)")
    ap.add_argument("--zenith_day_thresh", type=float, default=90.0,
                    help="For computing 'actual' is_day from zenith")
    ap.add_argument("--multi_step_horizons", type=str, default="1,6,12,24,48",
                    help="Comma-separated list of k-step horizons to evaluate (1 step = 5 min)")
    ap.add_argument("--multi_step_stride", type=int, default=12,
                    help="Evaluate multi-step forecasts every N samples (default 12 = every hour)")
    args = ap.parse_args()

    # --------------------------
    # Load model
    # --------------------------
    if not os.path.exists(args.model):
        raise FileNotFoundError(
            f"Model file not found: {args.model}\n"
            "Pass --model /path/to/ppfd_markov_model.pkl"
        )

    with open(args.model, "rb") as f:
        obj = pickle.load(f)

    ppfd_per_wm2 = float(obj.get("ppfd_per_wm2", 2.02))
    n_zones = int(obj.get("n_zones", 4))
    sun_table = obj["sun_table"]
    model = obj["model"]

    # --------------------------
    # Load 2024 data
    # --------------------------
    df = load_nsrdb_5min(args.csv).sort_values("timestamp").reset_index(drop=True)
    df["ppfd_actual"] = df["GHI"] * ppfd_per_wm2
    df["is_day_actual"] = (df["Solar Zenith Angle"] < args.zenith_day_thresh) & (df["GHI"] > 0.0)

    # --------------------------
    # One-step-ahead Markov predictions (teacher-forced)
    # --------------------------
    pred = np.full(len(df), np.nan, dtype=float)
    ts = df["timestamp"].to_numpy()
    y = df["ppfd_actual"].to_numpy()

    for i in range(len(df) - 1):
        pred[i + 1] = predict_next_expected(model, y[i], pd.Timestamp(ts[i + 1]),
                                            sun_table, n_zones)
    df["ppfd_pred"] = pred

    # --------------------------
    # Context / daytime mask
    # --------------------------
    contexts = [context_from_timestamp(pd.Timestamp(t), sun_table, n_zones)
                for t in ts]
    df["zone"] = [c[2] for c in contexts]
    df["ctx_month"] = [c[0] for c in contexts]
    day_mask = df["zone"].to_numpy() >= 0
    eval_mask = day_mask.copy()
    eval_mask[0] = False  # index 0 has no valid one-step prediction

    # --------------------------
    # Baselines
    # --------------------------
    print("Computing baselines...")
    pred_persist = persistence_forecast(y)
    pred_smart = smart_persistence_forecast(df, sun_table, n_zones)
    pred_clim = climatology_forecast(df, sun_table, n_zones)
    pred_markov = df["ppfd_pred"].to_numpy()

    # --------------------------
    # One-step metrics table
    # --------------------------
    results = []
    for name, yp in [("Persistence", pred_persist),
                     ("Smart persistence", pred_smart),
                     ("Climatology", pred_clim),
                     ("Markov (ours)", pred_markov)]:
        results.append(all_metrics(y[eval_mask], yp[eval_mask], name))

    results_df = pd.DataFrame(results)
    print("\n=== Daytime-only one-step-ahead forecast metrics (2024 test year) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:8.2f}"))

    # --------------------------
    # Per-zone breakdown
    # --------------------------
    print("\n=== Markov model error by daylight zone ===")
    zone_rows = []
    for z in sorted(df["zone"].unique()):
        if z < 0:
            continue
        zm = (df["zone"].to_numpy() == z) & eval_mask
        zone_rows.append({
            "zone": z,
            "N": int(zm.sum()),
            "RMSE": rmse(y[zm], pred_markov[zm]),
            "MAE": mae(y[zm], pred_markov[zm]),
            "Bias": bias(y[zm], pred_markov[zm]),
        })
    zone_df = pd.DataFrame(zone_rows)
    print(zone_df.to_string(index=False, float_format=lambda x: f"{x:8.2f}"))

    # --------------------------
    # Per-month breakdown
    # --------------------------
    print("\n=== Markov model error by month ===")
    month_rows = []
    for m in range(1, 13):
        mm = (df["ctx_month"].to_numpy() == m) & eval_mask
        if mm.sum() == 0:
            continue
        month_rows.append({
            "month": m,
            "N": int(mm.sum()),
            "RMSE": rmse(y[mm], pred_markov[mm]),
            "MAE": mae(y[mm], pred_markov[mm]),
            "Bias": bias(y[mm], pred_markov[mm]),
        })
    month_df = pd.DataFrame(month_rows)
    print(month_df.to_string(index=False, float_format=lambda x: f"{x:8.2f}"))

    # --------------------------
    # Multi-step-ahead evaluation
    # --------------------------
    # This is what actually matters for the LP controller, which uses a full horizon.
    # We launch forecasts from evenly-spaced starting points and compare predicted
    # PPFD at k steps ahead to the actual PPFD at that time.
    horizons = [int(h) for h in args.multi_step_horizons.split(",")]
    max_h = max(horizons)
    starts = list(range(0, len(df) - max_h - 1, args.multi_step_stride))

    print(f"\nComputing {max_h}-step forecasts from {len(starts)} starting points "
          f"(stride={args.multi_step_stride})...")

    ms_pred = {h: [] for h in horizons}
    ms_true = {h: [] for h in horizons}
    ms_isday = {h: [] for h in horizons}

    for s in starts:
        ts_window = ts[s:s + max_h + 1]
        y_window = y[s:s + max_h + 1]
        preds_k = predict_k_step_expected(model, y_window[0], ts_window, sun_table, n_zones)
        for h in horizons:
            ms_pred[h].append(preds_k[h - 1])
            ms_true[h].append(y_window[h])
            # is-day for the target timestep
            ctx_h = context_from_timestamp(pd.Timestamp(ts_window[h]), sun_table, n_zones)
            ms_isday[h].append(ctx_h[2] >= 0)

    print("\n=== Multi-step-ahead forecast metrics (daytime target only) ===")
    ms_rows = []
    for h in horizons:
        yp = np.array(ms_pred[h])
        yt = np.array(ms_true[h])
        isd = np.array(ms_isday[h])
        ms_rows.append({
            "horizon_steps": h,
            "horizon_min": h * 5,
            "N": int(isd.sum()),
            "RMSE": rmse(yt[isd], yp[isd]),
            "MAE": mae(yt[isd], yp[isd]),
            "Bias": bias(yt[isd], yp[isd]),
        })

        # Also compute persistence at the same horizon for comparison
        yp_pers = np.array([y[s] for s in starts])  # pred_k(persistence) = y[s] for all k
        ms_rows[-1]["RMSE_persist"] = rmse(yt[isd], yp_pers[isd])

    ms_df = pd.DataFrame(ms_rows)
    print(ms_df.to_string(index=False, float_format=lambda x: f"{x:8.2f}"))

    # --------------------------
    # Save tables
    # --------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    results_df.to_csv(os.path.join(args.out_dir, "forecast_metrics_one_step.csv"), index=False)
    zone_df.to_csv(os.path.join(args.out_dir, "forecast_metrics_by_zone.csv"), index=False)
    month_df.to_csv(os.path.join(args.out_dir, "forecast_metrics_by_month.csv"), index=False)
    ms_df.to_csv(os.path.join(args.out_dir, "forecast_metrics_multi_step.csv"), index=False)
    print(f"\nSaved metric tables to {args.out_dir}/")

    # --------------------------
    # Plot random representative days
    # --------------------------
    df["date"] = df["timestamp"].dt.date
    day_max = df.groupby("date")["ppfd_actual"].max()
    candidate_dates = day_max[day_max > 50].index.to_list()
    if len(candidate_dates) == 0:
        candidate_dates = df["date"].unique().tolist()

    rng = np.random.default_rng(args.seed)
    n_pick = min(args.days, len(candidate_dates))
    picked = rng.choice(candidate_dates, size=n_pick, replace=False)

    print("\nPicked days for plotting:")
    for d in picked:
        sub = df[df["date"] == d].copy()
        r = rmse(sub["ppfd_actual"].to_numpy(), sub["ppfd_pred"].to_numpy())
        print(f"  {d} | one-step RMSE={r:7.2f} µmol m^-2 s^-1")

        plt.figure(figsize=(12, 4))
        plt.plot(sub["timestamp"], sub["ppfd_actual"], label="Actual PPFD", linewidth=1.5)
        plt.plot(sub["timestamp"], sub["ppfd_pred"], label="Markov predicted PPFD",
                 linewidth=1.5, alpha=0.8)
        plt.title(f"PPFD: Actual vs Markov Prediction ({d})")
        plt.xlabel("Time")
        plt.ylabel("PPFD (µmol m$^{-2}$ s$^{-1}$)")
        plt.legend()
        plt.tight_layout()
        out_path = os.path.join(args.out_dir, f"ppfd_actual_vs_pred_{d}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()

    print(f"Saved day plots to {args.out_dir}/")


if __name__ == "__main__":
    main()