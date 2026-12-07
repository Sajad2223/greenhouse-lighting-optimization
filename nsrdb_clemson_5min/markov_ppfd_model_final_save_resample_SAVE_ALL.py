
"""
Markov PPFD Model from NREL/NSRDB-style yearly CSVs (Clemson, SC example)

What this does:
- Loads & merges yearly NSRDB CSV files (2018–2024) from a folder or an explicit file list.
- Extracts a PPFD time series (auto-detect column, or derives PPFD from GHI if PPFD not present).
- Trains a first-order Markov transition model over discretized PPFD bins:
    P(next_bin | current_bin)
- Predicts the *next record in the dataset* (e.g., next 5-minute sample for NSRDB 5-min data).
- Handles NaNs/missing data, out-of-range PPFD (clamps), and sparse bins (Laplace smoothing).
- Includes a small train/test example: train on 2018–2023 and test on 2024 (or time split fallback),
  printing example predictions and MAE/RMSE.

Dependencies: numpy, pandas (optional: matplotlib if PLOT=True)
"""

import os
import glob
import math
import re
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Union, List, Tuple, Dict, Any

import numpy as np
import pandas as pd

# =========================
# User Parameters
# =========================

# Option A: point to a folder containing the yearly CSVs
DATA_DIR = os.path.abspath(os.path.dirname(__file__))  # folder containing the yearly CSVs
# (Tip: easiest is to put this script in the same folder as the CSVs.)

# Option B: provide explicit file paths (overrides DATA_DIR if non-empty)
FILES = [
    # Example:
    # "/path/to/clemson_nsrdb_goesconus_5min_2018.csv",
]

YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]

# PPFD column preference (optional).
# If None, the script auto-detects PPFD-ish columns and prints what it found.
PPFD_COLUMN = None

# If PPFD is not present, we can *approximate* PPFD from GHI (W/m^2).
# A common greenhouse/solar rule-of-thumb:
#   PAR(W/m^2) ≈ 0.45 * GHI(W/m^2)
#   PPFD(µmol m^-2 s^-1) ≈ 4.57 * PAR(W/m^2)
# => PPFD ≈ (0.45 * 4.57) * GHI ≈ 2.06 * GHI
GHI_TO_PPFD = 2.06

# Markov / binning
N_BINS = 60
BINNING_METHOD = "quantile"   # "uniform" or "quantile"
ZERO_BIN = True               # try to isolate the night-time zero mass into a dedicated bin
SMOOTHING_ALPHA = 0.5         # Laplace smoothing strength (>=0). 0 means no smoothing.

# Prediction sampling behavior (when method="sample")
SAMPLE_WITHIN_BIN = "center"  # "center" or "uniform"

# Time-step handling
REQUIRE_REGULAR_STEP = True
STEP_TOLERANCE_SECONDS = 1.0  # tolerance for considering dt as "regular"

# Optional: change the *time step* used by the Markov model.
# - If None: use the dataset native step (e.g., 5-min for NSRDB 5-min files).
# - If 15: resample to 15-minute time bins before training/testing.
TARGET_STEP_MIN = 15   # e.g., set to 15 to make the model predict the next 15-minute record
RESAMPLE_AGG = "mean"    # "mean" is typical for PPFD/irradiance; other options: "median", "max"
RESAMPLE_MIN_COUNT = 1   # require at least this many original samples per resampled bin (e.g., 3 for strict 15-min from 5-min)

# Optional plot
PLOT = True

# Random seed (used only for sampling demo)
RNG_SEED = 7

# Save trained model to disk
SAVE_MODEL = True
MODEL_OUT_DIR = "markov_model_out"
MODEL_BASENAME = "clemson_ppfd_markov_train2018_2023"  # saved as .npz + .json


# =========================
# Helpers: reading & time
# =========================

def _find_header_row(csv_path: Union[str, Path], max_lines: int = 80) -> int:
    """
    NSRDB CSVs often have 1–2 metadata lines before the real header.
    We detect the row that starts with 'Year,Month,Day' and skip everything before it.
    """
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        for i in range(max_lines):
            line = f.readline()
            if not line:
                break
            if line.strip().startswith("Year,Month,Day") or line.strip().startswith("year,month,day"):
                return i
    return 0


def read_yearly_csv(csv_path: Union[str, Path]) -> pd.DataFrame:
    """
    Read a single NSRDB-like CSV, handling metadata header lines.
    Returns a DataFrame with standardized column names.
    """
    csv_path = str(csv_path)
    header_idx = _find_header_row(csv_path)
    df = pd.read_csv(csv_path, skiprows=header_idx)

    # Standardize column names: strip whitespace
    df.columns = [str(c).strip() for c in df.columns]
    return df


def build_timestamp(df: pd.DataFrame) -> Optional[pd.Series]:
    """
    Create a timestamp Series if possible.
    Prefers an existing 'timestamp' column; else builds from Year/Month/Day/Hour/Minute.
    """
    # Existing timestamp-like columns
    for c in df.columns:
        if str(c).strip().lower() in {"timestamp", "time", "datetime", "date_time"}:
            ts = pd.to_datetime(df[c], errors="coerce")
            return ts

    required = {"Year", "Month", "Day", "Hour", "Minute"}
    if required.issubset(set(df.columns)):
        ts = pd.to_datetime(
            dict(
                year=df["Year"],
                month=df["Month"],
                day=df["Day"],
                hour=df["Hour"],
                minute=df["Minute"],
            ),
            errors="coerce",
        )
        return ts

    return None


def infer_step_seconds(timestamps: pd.Series) -> Optional[float]:
    """
    Infer the dataset time step (seconds) using the median dt.
    """
    if timestamps is None:
        return None
    dt = timestamps.sort_values().diff().dropna()
    if len(dt) == 0:
        return None
    return float(dt.median().total_seconds())


# =========================
# PPFD extraction / detection
# =========================

def detect_ppfd_column(columns: List[str]) -> Tuple[List[str], Optional[str]]:
    """
    Return (candidate_columns, best_column).
    """
    cols = list(columns)
    lowered = {c: c.strip().lower() for c in cols}

    # Strong candidates
    patterns = [
        r"\bppfd\b",
        r"\bpar\b",
        r"photosynthetic",
        r"photon",
        r"pfd",
    ]

    candidates = []
    for c in cols:
        name = lowered[c]
        if any(re.search(p, name) for p in patterns):
            candidates.append(c)

    # Prefer exact PPFD matches if present
    best = None
    for c in candidates:
        if lowered[c] == "ppfd" or "ppfd" in lowered[c]:
            best = c
            break
    if best is None and candidates:
        best = candidates[0]

    return candidates, best


def extract_ppfd(df: pd.DataFrame, ppfd_column: Optional[str]) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Returns (ppfd_series, info_dict).

    If ppfd_column is None: auto-detect PPFD-ish columns.
    If none found: derive PPFD from GHI using GHI_TO_PPFD.
    """
    info = {
        "detected_columns": list(df.columns),
        "ppfd_candidates": [],
        "ppfd_used": None,
        "ppfd_source": None,
        "conversion": None,
    }

    # Auto-detect PPFD-like columns
    candidates, best = detect_ppfd_column(list(df.columns))
    info["ppfd_candidates"] = candidates

    chosen = ppfd_column or best
    if chosen and chosen in df.columns:
        y = pd.to_numeric(df[chosen], errors="coerce")
        info["ppfd_used"] = chosen
        info["ppfd_source"] = "direct_column"
        # Clean negatives
        y = y.clip(lower=0)
        return y, info

    # Derive from GHI if available
    ghi_col = None
    for c in df.columns:
        if str(c).strip().lower() == "ghi":
            ghi_col = c
            break

    if ghi_col is not None:
        ghi = pd.to_numeric(df[ghi_col], errors="coerce").clip(lower=0)
        y = ghi * float(GHI_TO_PPFD)
        info["ppfd_used"] = f"derived_from_{ghi_col}"
        info["ppfd_source"] = "derived"
        info["conversion"] = f"PPFD ≈ {GHI_TO_PPFD:.3f} * {ghi_col}  (µmol m^-2 s^-1 from W m^-2; rule-of-thumb)"
        return y, info

    # Nothing workable found
    raise ValueError(
        "Could not find a PPFD-like column and could not derive from GHI.\n"
        f"Columns seen: {list(df.columns)}"
    )


# =========================
# Markov model
# =========================

@dataclass
class MarkovPPFDModel:
    bin_edges: np.ndarray          # shape: (n_bins+1,)
    bin_centers: np.ndarray        # shape: (n_bins,)
    transition_matrix: np.ndarray  # shape: (n_bins, n_bins)
    expected_step_seconds: Optional[float]
    smoothing_alpha: float

    # Optional but useful artifacts to "save everything"
    transition_counts: Optional[np.ndarray] = None  # shape: (n_bins, n_bins) raw counts (pre-smoothing)
    state_counts: Optional[np.ndarray] = None       # shape: (n_bins,) total outgoing counts per bin
    n_transitions: Optional[int] = None             # total transitions used

    def _bin_index(self, x: np.ndarray) -> np.ndarray:
        # Clamp then digitize
        x = np.asarray(x, dtype=float)
        x = np.nan_to_num(x, nan=np.nan)  # keep NaNs
        # We'll clamp non-NaNs
        out = np.full_like(x, fill_value=-1, dtype=int)
        mask = ~np.isnan(x)
        if not mask.any():
            return out

        xmin = self.bin_edges[0]
        xmax = self.bin_edges[-1]
        xc = np.clip(x[mask], xmin, xmax)

        idx = np.searchsorted(self.bin_edges, xc, side="right") - 1
        idx = np.clip(idx, 0, len(self.bin_centers) - 1)
        out[mask] = idx
        return out

    def predict_next_ppfd(
        self,
        current_ppfd: Union[float, np.ndarray],
        method: str = "expected",
        sample_within_bin: str = SAMPLE_WITHIN_BIN,
        rng: Optional[np.random.Generator] = None,
    ) -> Union[float, np.ndarray]:
        """
        Predict next-step PPFD given current PPFD.
        - method="expected": returns E[PPFD_next] using bin centers.
        - method="sample": samples next bin and returns a PPFD value (center or uniform within bin).
        """
        if rng is None:
            rng = np.random.default_rng(RNG_SEED)

        x = np.asarray(current_ppfd, dtype=float)
        scalar = (x.ndim == 0)
        if scalar:
            x = x.reshape(1)

        idx = self._bin_index(x)
        y = np.full_like(x, fill_value=np.nan, dtype=float)

        for k in range(len(x)):
            i = idx[k]
            if i < 0:
                continue

            probs = self.transition_matrix[i]

            if method == "expected":
                y[k] = float(np.dot(probs, self.bin_centers))
            elif method == "sample":
                j = int(rng.choice(len(self.bin_centers), p=probs))
                if sample_within_bin == "uniform":
                    lo = self.bin_edges[j]
                    hi = self.bin_edges[j + 1]
                    y[k] = float(rng.uniform(lo, hi))
                else:
                    y[k] = float(self.bin_centers[j])
            else:
                raise ValueError("method must be 'expected' or 'sample'")

        return float(y[0]) if scalar else y


def save_markov_model(
    model: MarkovPPFDModel,
    out_npz: Union[str, Path],
    meta: Dict[str, Any],
    also_save_csv: bool = True,
    also_save_summary: bool = True,
) -> Dict[str, str]:
    """
    Save *all* Markov artifacts to disk.

    Creates (at minimum):
      - <name>.npz  : arrays (bins, transition matrix, counts, etc.)
      - <name>.json : metadata/config (JSON)

    Optionally also creates CSVs (human-readable):
      - <name>_transition_matrix.csv
      - <name>_transition_counts.csv
      - <name>_bin_edges.csv
      - <name>_bin_centers.csv

    Optionally also creates:
      - <name>_summary.txt

    Returns a dict of created file paths.
    """
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_npz.with_suffix(".json")
    stem = out_npz.stem

    transition_counts = model.transition_counts
    if transition_counts is None:
        transition_counts = np.zeros_like(model.transition_matrix, dtype=float)

    state_counts = model.state_counts
    if state_counts is None:
        state_counts = transition_counts.sum(axis=1)

    n_transitions = model.n_transitions
    if n_transitions is None:
        n_transitions = int(np.sum(transition_counts))

    np.savez_compressed(
        out_npz,
        bin_edges=model.bin_edges,
        bin_centers=model.bin_centers,
        transition_matrix=model.transition_matrix,
        transition_counts=transition_counts,
        state_counts=state_counts,
        n_transitions=np.array([int(n_transitions)], dtype=np.int64),
        expected_step_seconds=np.array(
            [np.nan if model.expected_step_seconds is None else float(model.expected_step_seconds)],
            dtype=float,
        ),
        smoothing_alpha=np.array([float(model.smoothing_alpha)], dtype=float),
    )

    # Ensure JSON is serializable; stringify anything unknown (timestamps, paths, etc.)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    paths: Dict[str, str] = {"npz": str(out_npz), "json": str(out_json)}

    if also_save_csv:
        tm_csv = out_npz.parent / f"{stem}_transition_matrix.csv"
        tc_csv = out_npz.parent / f"{stem}_transition_counts.csv"
        be_csv = out_npz.parent / f"{stem}_bin_edges.csv"
        bc_csv = out_npz.parent / f"{stem}_bin_centers.csv"

        # Use bin centers as labels (easier to interpret)
        pd.DataFrame(model.transition_matrix, index=model.bin_centers, columns=model.bin_centers).to_csv(tm_csv)
        pd.DataFrame(transition_counts, index=model.bin_centers, columns=model.bin_centers).to_csv(tc_csv)
        pd.DataFrame({"bin_edges": model.bin_edges}).to_csv(be_csv, index=False)
        pd.DataFrame({"bin_centers": model.bin_centers}).to_csv(bc_csv, index=False)

        paths.update(
            {
                "transition_matrix_csv": str(tm_csv),
                "transition_counts_csv": str(tc_csv),
                "bin_edges_csv": str(be_csv),
                "bin_centers_csv": str(bc_csv),
            }
        )

    if also_save_summary:
        summary_path = out_npz.parent / f"{stem}_summary.txt"
        created = pd.Timestamp.now().isoformat()
        summary_lines = [
            "Markov PPFD model summary",
            f"Created: {created}",
            f"Bins: {len(model.bin_centers)}",
            f"Smoothing alpha: {model.smoothing_alpha}",
            f"Expected step seconds: {model.expected_step_seconds}",
            f"Transitions used (raw): {n_transitions}",
        ]
        with summary_path.open("w", encoding="utf-8") as f:
            f.write("\n".join(summary_lines) + "\n")
        paths["summary_txt"] = str(summary_path)

    return paths


def load_markov_model(npz_path: Union[str, Path]) -> MarkovPPFDModel:
    """
    Load a model saved by save_markov_model(.npz). (Metadata is in the adjacent .json.)
    """
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=False)

    bin_edges = data["bin_edges"]
    bin_centers = data["bin_centers"]
    transition_matrix = data["transition_matrix"]

    expected_step_seconds = float(data["expected_step_seconds"][0])
    if np.isnan(expected_step_seconds):
        expected_step_seconds = None

    smoothing_alpha = float(data["smoothing_alpha"][0])


    # Optional extra artifacts (for "save everything" mode)
    transition_counts = data["transition_counts"] if "transition_counts" in data.files else None
    state_counts = data["state_counts"] if "state_counts" in data.files else None
    n_transitions = None
    if "n_transitions" in data.files:
        try:
            n_transitions = int(data["n_transitions"][0])
        except Exception:
            n_transitions = None
    elif transition_counts is not None:
        n_transitions = int(np.sum(transition_counts))

    return MarkovPPFDModel(
        bin_edges=bin_edges,
        bin_centers=bin_centers,
        transition_matrix=transition_matrix,
        expected_step_seconds=expected_step_seconds,
        smoothing_alpha=smoothing_alpha,
    transition_counts=transition_counts,
        state_counts=state_counts,
        n_transitions=n_transitions,
    )


def make_bins(y_train: np.ndarray, n_bins: int, method: str, zero_bin: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create bin edges and centers.
    - uniform: equally spaced over [min, max]
    - quantile: edges by quantiles, with optional dedicated zero bin to avoid duplicate edges.
    """
    y_train = np.asarray(y_train, dtype=float)
    y_train = y_train[~np.isnan(y_train)]
    if len(y_train) < 10:
        raise ValueError("Not enough training data to build bins.")

    y_min = float(np.min(y_train))
    y_max = float(np.max(y_train))

    if y_max <= y_min:
        # Degenerate
        edges = np.array([y_min, y_min + 1.0], dtype=float)
        centers = np.array([y_min + 0.5], dtype=float)
        return edges, centers

    if method.lower() == "uniform":
        edges = np.linspace(y_min, y_max, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return edges, centers

    # Quantile method
    # Many solar/PPFD series have huge mass at 0 (night). This can cause duplicate quantile edges.
    if zero_bin:
        frac_zero = float(np.mean(y_train <= 0))
    else:
        frac_zero = 0.0

    if zero_bin and frac_zero > 0.05:
        # allocate 1 bin for zeros, remaining bins for positive values
        n_pos_bins = max(2, n_bins - 1)
        y_pos = y_train[y_train > 0]
        if len(y_pos) < 10:
            # not enough positive samples; fall back to uniform
            edges = np.linspace(y_min, y_max, n_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            return edges, centers

        qs = np.linspace(0, 1, n_pos_bins + 1)
        pos_edges = np.quantile(y_pos, qs)
        pos_edges[0] = 0.0  # start positives from 0
        pos_edges[-1] = y_max

        # Zero bin: [0, eps)
        y_pos_min = float(np.min(y_pos))
        # Choose eps so the "zero bin" captures exact zeros without swallowing too much of the smallest positives
        eps = max(1e-6, 0.5 * y_pos_min)
        edges = np.concatenate(([0.0, eps], pos_edges[1:]))  # avoid duplicating 0  # avoid duplicating 0

    else:
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.quantile(y_train, qs)
        edges[0] = y_min
        edges[-1] = y_max

    # Ensure strictly increasing edges; if not, fall back to uniform
    edges = np.asarray(edges, dtype=float)
    edges_unique = np.unique(edges)
    if len(edges_unique) < 3:
        edges = np.linspace(y_min, y_max, n_bins + 1)
    else:
        # If edges have duplicates, rebuild with unique edges and maybe fewer bins
        edges = edges_unique
        # If too many edges (rare), keep them; if too few, fall back
        if len(edges) < n_bins + 1:
            edges = np.linspace(y_min, y_max, n_bins + 1)

    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def fit_markov_model(
    ppfd: np.ndarray,
    timestamps: Optional[np.ndarray],
    n_bins: int,
    binning_method: str,
    smoothing_alpha: float,
    require_regular_step: bool,
    step_tolerance_seconds: float,
) -> MarkovPPFDModel:
    """
    Fit a Markov model P(next_bin | current_bin) from a PPFD time series.
    The "next step" is the next record in time order (optionally only when dt is regular).
    """
    ppfd = np.asarray(ppfd, dtype=float)

    # Build bins from training PPFD only
    edges, centers = make_bins(ppfd, n_bins=n_bins, method=binning_method, zero_bin=ZERO_BIN)
    n_bins_eff = len(centers)

    # Determine expected step
    expected_step = None
    if timestamps is not None and len(timestamps) == len(ppfd):
        ts = pd.to_datetime(pd.Series(timestamps), errors="coerce")
        expected_step = infer_step_seconds(ts)
        dt_sec = ts.diff().dt.total_seconds().to_numpy()
    else:
        dt_sec = None

    # Bin indices
    def bin_index(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.full_like(x, fill_value=-1, dtype=int)
        mask = ~np.isnan(x)
        if not mask.any():
            return out
        xc = np.clip(x[mask], edges[0], edges[-1])
        idx = np.searchsorted(edges, xc, side="right") - 1
        idx = np.clip(idx, 0, n_bins_eff - 1)
        out[mask] = idx
        return out

    idx = bin_index(ppfd)

    counts = np.zeros((n_bins_eff, n_bins_eff), dtype=float)

    # Count transitions
    for t in range(len(ppfd) - 1):
        i = idx[t]
        j = idx[t + 1]
        if i < 0 or j < 0:
            continue

        if require_regular_step and dt_sec is not None and expected_step is not None:
            d = dt_sec[t + 1]  # dt between t and t+1
            if np.isnan(d):
                continue
            if abs(d - expected_step) > step_tolerance_seconds:
                continue

        counts[i, j] += 1.0

    # Convenience stats (raw, pre-smoothing)
    state_counts = counts.sum(axis=1)
    n_transitions = int(counts.sum())

    # Laplace smoothing to handle sparse bins
    alpha = float(max(0.0, smoothing_alpha))
    probs = counts + alpha

    row_sums = probs.sum(axis=1, keepdims=True)
    # Handle any all-zero rows (shouldn't happen with alpha>0, but safe)
    row_sums[row_sums == 0] = 1.0
    probs = probs / row_sums

    return MarkovPPFDModel(
        bin_edges=edges,
        bin_centers=centers,
        transition_matrix=probs,
        expected_step_seconds=expected_step,
        smoothing_alpha=alpha,
    transition_counts=counts,
        state_counts=state_counts,
        n_transitions=n_transitions,
    )


# =========================
# Loading / merging
# =========================

def resolve_files(data_dir: str, files: List[str], years: list[int]) -> List[str]:
    """
    Determine which files to load.
    - If `files` is non-empty, use it directly.
    - Else search `data_dir` for files containing each year in the filename.
    """
    if files:
        return [str(Path(f)) for f in files]

    data_dir = str(Path(data_dir))
    found = []
    for y in years:
        matches = sorted(glob.glob(os.path.join(data_dir, f"*{y}*.csv")))
        if not matches:
            continue

        # If multiple matches, try to pick the one whose first data row has Year==y
        chosen = None
        for m in matches:
            try:
                hdr = _find_header_row(m)
                tmp = pd.read_csv(m, skiprows=hdr, nrows=3)
                if "Year" in tmp.columns and int(tmp["Year"].iloc[0]) == int(y):
                    chosen = m
                    break
            except Exception:
                continue
        if chosen is None:
            chosen = matches[0]

        found.append(chosen)

    return found


def load_and_merge(files: List[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load multiple yearly files and merge into a single time-ordered DataFrame.
    Returns (df, info) where info includes PPFD detection details and step size.
    """
    frames = []
    per_file_info = []

    for fp in files:
        df = read_yearly_csv(fp)
        ts = build_timestamp(df)
        if ts is None:
            raise ValueError(f"Could not build timestamp for file: {fp}")

        df = df.copy()
        df["timestamp"] = ts

        # Extract PPFD (or derive from GHI)
        y, info = extract_ppfd(df, PPFD_COLUMN)
        df["ppfd"] = y

        # Keep only what we need (but preserve ordering)
        keep_cols = ["timestamp", "ppfd"]
        # Keep any helpful originals (optional)
        for c in ["GHI", "DNI", "DHI"]:
            if c in df.columns and c not in keep_cols:
                keep_cols.append(c)

        df = df[keep_cols].copy()
        df["source_file"] = os.path.basename(fp)

        frames.append(df)
        per_file_info.append((fp, info))

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    merged["year"] = merged["timestamp"].dt.year

    # Infer step
    step_sec = infer_step_seconds(merged["timestamp"])

    info_out = {
        "files_loaded": files,
        "per_file_ppfd_info": per_file_info,
        "inferred_step_seconds": step_sec,
        "inferred_step_str": None if step_sec is None else f"{step_sec/60:.3g} minutes",
        "columns_in_merged": list(merged.columns),
    }
    return merged, info_out


def resample_to_minutes(df: pd.DataFrame, target_minutes: Optional[int], agg: str = "mean", min_count: int = 1) -> pd.DataFrame:
    """
    Resample the time series to a coarser fixed time step.

    Example: NSRDB 5-min -> 15-min:
      - target_minutes=15
      - agg="mean" (default)
      - min_count=3 (strict: require all three 5-min samples per 15-min bin)

    Important: This is *time aggregation*, not PPFD value binning.
    """
    if target_minutes is None:
        return df

    df = df.sort_values("timestamp").copy()
    df = df.set_index("timestamp")

    # Keep only numeric columns for aggregation (ppfd, GHI, etc.)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "ppfd" not in num_cols:
        raise ValueError("resample_to_minutes expected a numeric 'ppfd' column.")

    rule = f"{int(target_minutes)}min"
    g = df[num_cols].resample(rule)

    if agg == "mean":
        out = g.mean()
    elif agg == "median":
        out = g.median()
    elif agg == "max":
        out = g.max()
    elif agg == "min":
        out = g.min()
    else:
        # Generic pandas agg
        out = g.agg(agg)

    # Filter bins with too few contributing samples (based on ppfd count)
    counts = g["ppfd"].count()
    out = out[counts >= int(min_count)]

    out = out.reset_index()
    out["year"] = out["timestamp"].dt.year
    return out


# =========================
# Evaluation helpers
# =========================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() == 0:
        return {"mae": np.nan, "rmse": np.nan, "n": 0}
    err = y_pred[mask] - y_true[mask]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return {"mae": mae, "rmse": rmse, "n": int(mask.sum())}


def prepare_pairs(df: pd.DataFrame, require_regular_step: bool, step_tolerance_seconds: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build (current_ppfd, next_ppfd) pairs from a time-ordered df.
    Optionally filters pairs to only those with regular time step.
    """
    y = df["ppfd"].to_numpy(dtype=float)
    ts = df["timestamp"]
    dt = ts.diff().dt.total_seconds().to_numpy()

    # default: consecutive pairs
    cur = y[:-1].copy()
    nxt = y[1:].copy()

    if require_regular_step:
        step = infer_step_seconds(ts)
        if step is not None:
            ok = np.abs(dt[1:] - step) <= step_tolerance_seconds
            cur = cur[ok]
            nxt = nxt[ok]

    return cur, nxt


# =========================
# Main / Test
# =========================

def main():
    np.random.seed(RNG_SEED)

    files = resolve_files(DATA_DIR, FILES, YEARS)
    if not files:
        raise FileNotFoundError(
            "No input files found.\n"
            f"- DATA_DIR={DATA_DIR}\n"
            f"- FILES={FILES}\n"
            f"- YEARS={YEARS}\n"
            "Place your yearly CSVs in DATA_DIR (with the year in the filename) or list them in FILES."
        )

    df, info = load_and_merge(files)

    # Optional: resample the time series to a coarser step (e.g., 15 minutes)
    if TARGET_STEP_MIN is not None:
        native_step = info.get("inferred_step_seconds")
        df = resample_to_minutes(df, TARGET_STEP_MIN, agg=RESAMPLE_AGG, min_count=RESAMPLE_MIN_COUNT)
        info["inferred_step_seconds"] = infer_step_seconds(df["timestamp"])
        info["inferred_step_str"] = None if info["inferred_step_seconds"] is None else f"{info['inferred_step_seconds']/60:.3g} minutes"
        print(f"\n[INFO] Resampled to {TARGET_STEP_MIN} minutes using agg='{RESAMPLE_AGG}' (min_count={RESAMPLE_MIN_COUNT}).")
        if native_step is not None:
            print(f"[INFO] Native step was ~{native_step/60:.3g} minutes.")

    print("\n=== Loaded files ===")
    for f in info["files_loaded"]:
        print(" -", f)

    print("\n=== Timestamp / time step ===")
    if info["inferred_step_seconds"] is not None:
        print(f"Detected step ≈ {info['inferred_step_str']} (this model predicts the *next record*).")
    else:
        print("Could not infer step; transitions will use consecutive rows as 'next-step'.")

    print("\n=== PPFD detection ===")
    # Print what we detected per file, and what we used
    for fp, pinfo in info["per_file_ppfd_info"]:
        print(f"\nFile: {Path(fp).name}")
        print("  PPFD candidates detected:", pinfo["ppfd_candidates"])
        print("  Used:", pinfo["ppfd_used"], "| source:", pinfo["ppfd_source"])
        if pinfo["conversion"]:
            print("  Conversion:", pinfo["conversion"])

    # Basic cleaning: remove NaNs
    df = df.copy()
    df["ppfd"] = pd.to_numeric(df["ppfd"], errors="coerce")
    # clip negatives (just in case)
    df["ppfd"] = df["ppfd"].clip(lower=0)

    # =========================
    # Train/Test split
    # =========================
    years_present = sorted(df["year"].dropna().unique().astype(int).tolist())
    print("\n=== Years present ===", years_present)

    if set([2018, 2019, 2020, 2021, 2022, 2023]).issubset(set(years_present)) and (2024 in years_present):
        train_df = df[df["year"].between(2018, 2023)].reset_index(drop=True)
        test_df = df[df["year"] == 2024].reset_index(drop=True)
        split_desc = "Train: 2018–2023 | Test: 2024"
    else:
        # Fallback: time split (last 15% as test)
        n = len(df)
        split = int(n * 0.85)
        train_df = df.iloc[:split].reset_index(drop=True)
        test_df = df.iloc[split:].reset_index(drop=True)
        split_desc = f"Fallback time split: Train first {split} rows | Test last {n-split} rows"

    print("\n=== Split ===")
    print(split_desc)
    print(f"Train rows: {len(train_df):,} | Test rows: {len(test_df):,}")

    # =========================
    # Fit model
    # =========================
    model = fit_markov_model(
        ppfd=train_df["ppfd"].to_numpy(dtype=float),
        timestamps=train_df["timestamp"].to_numpy(),
        n_bins=N_BINS,
        binning_method=BINNING_METHOD,
        smoothing_alpha=SMOOTHING_ALPHA,
        require_regular_step=REQUIRE_REGULAR_STEP,
        step_tolerance_seconds=STEP_TOLERANCE_SECONDS,
    )

    print("\n=== Model summary ===")
    print(f"Bins requested: {N_BINS} | bins used: {len(model.bin_centers)} | method: {BINNING_METHOD} | zero_bin: {ZERO_BIN}")
    print(f"Smoothing alpha: {model.smoothing_alpha}")
    if model.expected_step_seconds is not None:
        print(f"Expected step seconds (from train): {model.expected_step_seconds:.1f}")

    # =========================
    # Evaluate on test
    # =========================
    cur, nxt = prepare_pairs(test_df, REQUIRE_REGULAR_STEP, STEP_TOLERANCE_SECONDS)

    # Predict expected next-step PPFD
    pred = model.predict_next_ppfd(cur, method="expected")
    metrics = compute_metrics(nxt, pred)

    print("\n=== Test metrics (next-step prediction) ===")
    print(f"N pairs: {metrics['n']:,}")
    print(f"MAE : {metrics['mae']:.3f}")
    print(f"RMSE: {metrics['rmse']:.3f}")


    # =========================
    # Save model artifacts
    # =========================
    if SAVE_MODEL:
        out_dir = Path(MODEL_OUT_DIR)
        if not out_dir.is_absolute():
            out_dir = Path(__file__).resolve().parent / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        out_npz = out_dir / f"{MODEL_BASENAME}.npz"

        meta = {
            "created_at": pd.Timestamp.now().isoformat(),
            "script_name": Path(__file__).name,
            "split_description": split_desc,
            "config": {
                "YEARS": YEARS,
                "PPFD_COLUMN": PPFD_COLUMN,
                "GHI_TO_PPFD": GHI_TO_PPFD,
                "N_BINS": N_BINS,
                "BINNING_METHOD": BINNING_METHOD,
                "ZERO_BIN": ZERO_BIN,
                "SMOOTHING_ALPHA": SMOOTHING_ALPHA,
                "SAMPLE_WITHIN_BIN": SAMPLE_WITHIN_BIN,
                "REQUIRE_REGULAR_STEP": REQUIRE_REGULAR_STEP,
                "STEP_TOLERANCE_SECONDS": STEP_TOLERANCE_SECONDS,
                "TARGET_STEP_MIN": TARGET_STEP_MIN,
                "RESAMPLE_AGG": RESAMPLE_AGG,
                "RESAMPLE_MIN_COUNT": RESAMPLE_MIN_COUNT,
            },
            "data_info": info,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_time_range": [
                str(train_df["timestamp"].min()),
                str(train_df["timestamp"].max()),
            ],
            "test_time_range": [
                str(test_df["timestamp"].min()),
                str(test_df["timestamp"].max()),
            ],
            "test_metrics_next_step": metrics,
        }

        saved = save_markov_model(model, out_npz, meta, also_save_csv=True, also_save_summary=True)

        print("")
        print("=== Saved model artifacts ===")
        for k, v in saved.items():
            print(f"{k}: {v}")


    # =========================
    # Example predictions
    # =========================
    print("\n=== Example predictions (expected) ===")
    rng = np.random.default_rng(RNG_SEED)
    if len(cur) > 0:
        idxs = rng.choice(len(cur), size=min(8, len(cur)), replace=False)
        for k in idxs:
            c = cur[k]
            a = nxt[k]
            p = float(model.predict_next_ppfd(c, method="expected"))
            print(f"current={c:8.2f} -> predicted_next={p:8.2f} | actual_next={a:8.2f}")

    print("\n=== Example predictions (sample) ===")
    if len(cur) > 0:
        for c in [0.0, 50.0, 200.0, 800.0, 1500.0]:
            p_s = float(model.predict_next_ppfd(c, method="sample", sample_within_bin=SAMPLE_WITHIN_BIN, rng=rng))
            print(f"current={c:8.2f} -> sampled_next={p_s:8.2f} (within_bin={SAMPLE_WITHIN_BIN})")

    # =========================
    # Optional quick plot
    # =========================
    if PLOT:
        import matplotlib.pyplot as plt

        # Plot a short segment
        seg = min(2000, len(test_df))
        test_seg = test_df.iloc[:seg].copy()
        cur_seg, nxt_seg = prepare_pairs(test_seg, REQUIRE_REGULAR_STEP, STEP_TOLERANCE_SECONDS)
        pred_seg = model.predict_next_ppfd(cur_seg, method="expected")

        plt.figure()
        plt.plot(nxt_seg, label="Actual next")
        plt.plot(pred_seg, label="Predicted next (expected)")
        plt.title("Next-step PPFD prediction (segment)")
        plt.xlabel("Sample index")
        plt.ylabel("PPFD (µmol m^-2 s^-1)")
        plt.legend()
        plt.show()


if __name__ == "__main__":
        main()
