#!/usr/bin/env python3
"""
ppfd_markov_predict_2024.py

Loads a trained PPFD Markov model from `ppfd_markov_model.pkl`, applies it to
NSRDB 5-min data for 2024, and plots predicted vs actual PPFD for random days.

Prediction type (default):
- One-step-ahead expected PPFD at time t using the *actual* PPFD at time t-1
  (teacher forcing). This is the cleanest way to evaluate the Markov transition.

Usage:
  python ppfd_markov_predict_2024.py \
      --model ppfd_markov_model.pkl \
      --csv /mnt/data/clemson_nsrdb_goesconus_5min_2024.csv \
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
    # np.digitize with edges[1:] gives 0..K-1
    b = int(np.digitize([ppfd], edges[1:])[0])
    K = len(edges) - 1
    return max(0, min(K - 1, b))


def predict_next_expected(model_dict: dict, ppfd_now: float, ts_next: pd.Timestamp, sun_table: pd.DataFrame, n_zones: int) -> float:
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
        # Fallback: unseen context -> night=0, else persistence
        return 0.0 if key[1] == 0 else float(ppfd_now)

    return float(P[b].dot(rep))


# --------------------------
# Evaluation / plotting
# --------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true[m] - y_pred[m]) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ppfd_markov_model.pkl", help="Path to ppfd_markov_model.pkl")
    ap.add_argument("--csv", default="clemson_nsrdb_goesconus_5min_2024.csv", help="Path to 2024 NSRDB csv")
    ap.add_argument("--days", type=int, default=3, help="Number of random days to plot")
    ap.add_argument("--seed", type=int, default=7, help="Random seed for selecting days")
    ap.add_argument("--out_dir", default="plots_2024", help="Directory to save plots (PNG)")
    ap.add_argument("--zenith_day_thresh", type=float, default=90.0, help="For computing 'actual' is_day from zenith")
    args = ap.parse_args()

    # Load model pickle
    if not os.path.exists(args.model):
        raise FileNotFoundError(
            f"Model file not found: {args.model}\n"
            "Make sure ppfd_markov_model.pkl is in the current folder or pass --model /path/to/ppfd_markov_model.pkl"
        )

    with open(args.model, "rb") as f:
        obj = pickle.load(f)

    ppfd_per_wm2 = float(obj.get("ppfd_per_wm2", 2.02))
    n_zones = int(obj.get("n_zones", 4))
    sun_table = obj["sun_table"]
    model = obj["model"]

    # Load 2024 data
    df = load_nsrdb_5min(args.csv).sort_values("timestamp").reset_index(drop=True)

    # Actual PPFD from GHI
    df["ppfd_actual"] = df["GHI"] * ppfd_per_wm2

    # Optional: actual day/night from zenith (for inspection only)
    df["is_day_actual"] = (df["Solar Zenith Angle"] < args.zenith_day_thresh) & (df["GHI"] > 0.0)

    # One-step-ahead prediction:
    # pred[t] is the expected PPFD at t given actual PPFD at t-1 and context at t.
    pred = np.full(len(df), np.nan, dtype=float)
    pred[0] = df.loc[0, "ppfd_actual"]

    ts = df["timestamp"].to_numpy()
    y = df["ppfd_actual"].to_numpy()

    for i in range(len(df) - 1):
        pred[i + 1] = predict_next_expected(model, y[i], pd.Timestamp(ts[i + 1]), sun_table, n_zones)

    df["ppfd_pred"] = pred

    # Choose random *sunny-ish* days (days that have some daylight)
    df["date"] = df["timestamp"].dt.date
    day_max = df.groupby("date")["ppfd_actual"].max()
    candidate_dates = day_max[day_max > 50].index.to_list()  # threshold to avoid all-night/all-zero days

    if len(candidate_dates) == 0:
        candidate_dates = df["date"].unique().tolist()

    rng = np.random.default_rng(args.seed)
    n_pick = min(args.days, len(candidate_dates))
    picked = rng.choice(candidate_dates, size=n_pick, replace=False)

    os.makedirs(args.out_dir, exist_ok=True)

    print("Picked days:")
    for d in picked:
        sub = df[df["date"] == d].copy()
        r = rmse(sub["ppfd_actual"].to_numpy(), sub["ppfd_pred"].to_numpy())
        print(f"  {d} | RMSE={r:.2f} µmol m^-2 s^-1")

        plt.figure(figsize=(12, 4))
        plt.plot(sub["timestamp"], sub["ppfd_actual"], label="Actual PPFD")
        plt.plot(sub["timestamp"], sub["ppfd_pred"], label="Markov predicted PPFD")
        plt.title(f"PPFD: Actual vs Markov Prediction ({d})")
        plt.xlabel("Time")
        plt.ylabel("PPFD (µmol m$^{-2}$ s$^{-1}$)")
        plt.legend()
        plt.tight_layout()

        out_path = os.path.join(args.out_dir, f"ppfd_actual_vs_pred_{d}.png")
        plt.savefig(out_path, dpi=150)
        plt.close()

    # Also print overall metric
    overall_rmse = rmse(df["ppfd_actual"].to_numpy(), df["ppfd_pred"].to_numpy())
    print(f"\nOverall one-step RMSE (all 2024 samples): {overall_rmse:.2f} µmol m^-2 s^-1")
    print(f"Saved plots to: {args.out_dir}/")


if __name__ == "__main__":
    main()
