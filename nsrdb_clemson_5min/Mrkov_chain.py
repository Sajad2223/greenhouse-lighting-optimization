import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

# ============================================================
# USER SETTINGS
# ============================================================
DATA_FILES = [
    "clemson_nsrdb_goesconus_5min_2018.csv",
    "clemson_nsrdb_goesconus_5min_2019.csv",
    "clemson_nsrdb_goesconus_5min_2020.csv",
    "clemson_nsrdb_goesconus_5min_2021.csv",
    "clemson_nsrdb_goesconus_5min_2022.csv",
    "clemson_nsrdb_goesconus_5min_2023.csv",
]

PPFD_PER_WM2 = 2.02*0.8          # PPFD ≈ 2.02 * GHI  (µmol m^-2 s^-1)
ZENITH_DAY_THRESH = 90.0     # day if solar zenith < 90 deg (plus GHI>0)
N_ZONES = 4                  # 4 zones sunrise->sunset
N_PPFD_BINS = 40             # discretization
SMOOTH_ALPHA = 0.2           # Laplace smoothing
MODEL_OUT = "ppfd_markov_model.pkl"
# ============================================================


def load_nsrdb_5min(csv_path: str) -> pd.DataFrame:
    """
    NSRDB format here has:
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

    # Parse timestamp (local clock in file)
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

    # Numeric columns
    df["GHI"] = pd.to_numeric(df["GHI"], errors="coerce")
    df["Solar Zenith Angle"] = pd.to_numeric(df["Solar Zenith Angle"], errors="coerce")

    df = df.dropna(subset=["timestamp", "GHI", "Solar Zenith Angle"]).reset_index(drop=True)
    return df


def add_ppfd_and_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ppfd"] = df["GHI"] * float(PPFD_PER_WM2)
    df["date"] = df["timestamp"].dt.date
    df["month"] = df["timestamp"].dt.month.astype(int)

    # day/night: zenith < 90 AND GHI > 0
    df["is_day"] = (df["Solar Zenith Angle"] < float(ZENITH_DAY_THRESH)) & (df["GHI"] > 0.0)
    return df


def add_day_zones(df: pd.DataFrame, n_zones: int = 4) -> pd.DataFrame:
    """
    zone = -1 at night
    zone = 0..n_zones-1 during day, equally spaced in time between sunrise and sunset
    (sunrise/sunset estimated from first/last day sample in each date)
    """
    df = df.copy()
    df["zone"] = -1

    for d, g in df.groupby("date", sort=False):
        day_idx = g.index[g["is_day"]].to_numpy()
        if len(day_idx) == 0:
            continue

        sunrise = g.loc[day_idx[0], "timestamp"]
        sunset = g.loc[day_idx[-1], "timestamp"]
        dur = (sunset - sunrise).total_seconds()
        if dur <= 0:
            continue

        mask = g["is_day"]
        frac = (g.loc[mask, "timestamp"] - sunrise).dt.total_seconds() / dur
        z = np.floor(frac * n_zones).astype(int)
        z = np.clip(z, 0, n_zones - 1)

        df.loc[g.loc[mask].index, "zone"] = z

    return df


def build_sun_table_by_doy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a 'typical' sunrise/sunset (minutes from midnight) per day-of-year (DOY),
    averaged over all years in training data. This lets you compute zones for future dates
    without needing solar zenith.
    """
    rows = []
    for d, g in df.groupby("date", sort=False):
        day_idx = g.index[g["is_day"]].to_numpy()
        if len(day_idx) == 0:
            continue
        sunrise = g.loc[day_idx[0], "timestamp"]
        sunset = g.loc[day_idx[-1], "timestamp"]

        sunrise_min = sunrise.hour * 60 + sunrise.minute
        sunset_min = sunset.hour * 60 + sunset.minute
        doy = pd.Timestamp(d).dayofyear
        rows.append((doy, sunrise_min, sunset_min))

    sun = pd.DataFrame(rows, columns=["doy", "sunrise_min", "sunset_min"])
    sun_table = sun.groupby("doy")[["sunrise_min", "sunset_min"]].mean().reset_index()
    return sun_table


def context_from_timestamp(ts: pd.Timestamp, sun_table: pd.DataFrame) -> tuple[int, int, int]:
    """
    Returns (month, is_day, zone) for a timestamp using the DOY sunrise/sunset table.
    zone: -1 at night, 0..3 in day.
    """
    month = int(ts.month)
    doy = int(ts.dayofyear)

    # Handle leap day if table is 365-only
    if doy not in set(sun_table["doy"].values):
        doy = min(doy, int(sun_table["doy"].max()))

    row = sun_table.loc[sun_table["doy"] == doy].iloc[0]
    sunrise_min = float(row["sunrise_min"])
    sunset_min = float(row["sunset_min"])

    tmin = ts.hour * 60 + ts.minute
    is_day = int((tmin >= sunrise_min) and (tmin <= sunset_min))

    if not is_day:
        return (month, 0, -1)

    frac = (tmin - sunrise_min) / max(1.0, (sunset_min - sunrise_min))
    zone = int(np.clip(np.floor(frac * N_ZONES), 0, N_ZONES - 1))
    return (month, 1, zone)


def make_ppfd_bins(ppfd: pd.Series, n_bins: int = 40) -> np.ndarray:
    """
    Quantile bins on positive PPFD, plus 0. Guarantees edges are increasing.
    """
    x = ppfd.to_numpy()
    x_pos = x[x > 0]
    if len(x_pos) == 0:
        raise ValueError("No positive PPFD values found.")

    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(x_pos, qs)
    edges[0] = 0.0
    edges = np.unique(edges)

    if edges[0] != 0.0:
        edges = np.r_[0.0, edges]

    if len(edges) < 10:
        hi = float(np.max(x_pos))
        edges = np.linspace(0.0, hi, n_bins + 1)

    # include max
    edges[-1] = edges[-1] + 1e-6
    return edges


def bin_representatives(edges: np.ndarray) -> np.ndarray:
    rep = (edges[:-1] + edges[1:]) / 2.0
    rep[0] = 0.0  # bin0 represents true night=0 best
    return rep


def build_markov(df: pd.DataFrame, edges: np.ndarray, alpha: float = 0.2) -> dict:
    """
    Builds 60 transition matrices keyed by (month, is_day, zone) of the NEXT step.
    """
    K = len(edges) - 1
    df = df.copy()
    df["ppfd_bin"] = np.digitize(df["ppfd"].to_numpy(), edges[1:])

    df_next = df.shift(-1)
    df2 = df.iloc[:-1].copy()
    next_bins = df_next["ppfd_bin"].iloc[:-1].astype(int).to_numpy()

    # context key uses next step (t+1)
    ctx_month = df_next["month"].iloc[:-1].astype(int).to_numpy()
    ctx_is_day = df_next["is_day"].iloc[:-1].astype(int).to_numpy()
    ctx_zone = df_next["zone"].iloc[:-1].astype(int).to_numpy()

    cur_bins = df2["ppfd_bin"].astype(int).to_numpy()

    counts = defaultdict(lambda: np.zeros((K, K), dtype=np.int64))
    for m, d, z, i, j in zip(ctx_month, ctx_is_day, ctx_zone, cur_bins, next_bins):
        key = (int(m), int(d), int(z))
        counts[key][i, j] += 1

    probs = {}
    for key, mat in counts.items():
        # Night: force transitions to bin 0 (PPFD=0)
        if key[1] == 0:
            P = np.zeros((K, K), dtype=float)
            P[:, 0] = 1.0
            probs[key] = P
            continue

        mat_sm = mat.astype(float) + float(alpha)
        probs[key] = mat_sm / mat_sm.sum(axis=1, keepdims=True)

    return {
        "edges": edges,
        "rep": bin_representatives(edges),
        "probs": probs,
    }


def predict_next_expected(model: dict, ppfd_now: float, ts_next: pd.Timestamp, sun_table: pd.DataFrame) -> float:
    """
    One-step (5-min) expected PPFD prediction.
    """
    edges = model["edges"]
    rep = model["rep"]
    probs = model["probs"]

    b = int(np.digitize([ppfd_now], edges[1:])[0])
    key = context_from_timestamp(ts_next, sun_table)

    P = probs.get(key)
    if P is None:
        # fallback: if unseen context, return 0 at night, else return current
        return 0.0 if key[1] == 0 else float(ppfd_now)

    return float(P[b].dot(rep))


def main():
    # Load all years
    dfs = []
    for f in DATA_FILES:
        df = load_nsrdb_5min(f)
        df = add_ppfd_and_basic_features(df)
        df = add_day_zones(df, n_zones=N_ZONES)
        dfs.append(df[["timestamp", "month", "is_day", "zone", "GHI", "ppfd", "Solar Zenith Angle", "date"]])

    all_df = pd.concat(dfs, ignore_index=True).sort_values("timestamp").reset_index(drop=True)

    # Sunrise/sunset lookup by DOY (for future zone/day-night assignment)
    sun_table = build_sun_table_by_doy(all_df)

    # PPFD discretization bins
    edges = make_ppfd_bins(all_df["ppfd"], n_bins=N_PPFD_BINS)

    # Markov model
    model = build_markov(all_df, edges, alpha=SMOOTH_ALPHA)

    out = {
        "ppfd_per_wm2": PPFD_PER_WM2,
        "n_zones": N_ZONES,
        "n_bins": N_PPFD_BINS,
        "smooth_alpha": SMOOTH_ALPHA,
        "sun_table": sun_table,
        "model": model,
    }

    with open(MODEL_OUT, "wb") as f:
        pickle.dump(out, f)

    print(f"✅ Saved model to: {MODEL_OUT}")
    print("Contexts learned:", len(model["probs"]), "(expected 60 = 12 months × (night + 4 zones))")


if __name__ == "__main__":
    main()
