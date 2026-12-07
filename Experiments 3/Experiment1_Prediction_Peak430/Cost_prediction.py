#!/usr/bin/env python3
"""
Scan date-named folders (YYYY-MM-DD), read daily_summary.csv from each folder,
and compare cumulative electricity costs for prediction, heuristic, and baseline.

Expected directory layout:
.
├── analyze_costs.py
├── 2026-02-19/
│   └── daily_summary.csv
├── 2026-02-20/
│   └── daily_summary.csv
└── ...

You can change the analysis period in the CONFIG section near the top of the file.
If USE_CONFIG_PERIOD = True, the script will use CONFIG_START_DATE and CONFIG_END_DATE.
If USE_CONFIG_PERIOD = False, it will use command-line arguments instead.

Usage examples:
    python analyze_costs.py
    python analyze_costs.py --start-date 2026-02-19 --end-date 2026-03-01
    python analyze_costs.py --base-dir /path/to/results --start-date 2026-02-01

Outputs (all written to <base_dir>/cost_analysis/):
    - cost_summary_filtered.csv          per-day costs + cumulative columns + daily savings
    - period_statistics.csv              one-row aggregate summary (averages, std, min/max, savings %)
    - cumulative_costs.png
    - total_period_costs.png
    - average_daily_costs.png            new: avg daily cost bar chart
    - savings_comparison_over_period.png
    - printed terminal summary with totals, averages, std dev, and savings percentages
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATE_FOLDER_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

PRED_COL = "prediction_total_electricity_cost_$"
HEUR_COL = "heuristic_total_electricity_cost_$"
BASE_COL = "baseline_total_electricity_cost_$"
REQUIRED_COLUMNS = [PRED_COL, HEUR_COL, BASE_COL]

# ==============================
# CONFIG: edit this part easily
# ==============================
USE_CONFIG_PERIOD = True
CONFIG_START_DATE = "2026-03-18"            # Example: "2026-02-19"
CONFIG_END_DATE = "2026-04-15"              # Example: "2026-03-15"
CONFIG_BASE_DIR = None              # Example: "/path/to/results" ; None = script directory
CONFIG_CSV_NAME = "daily_summary.csv"
# ==============================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate and compare daily electricity costs across dated folders."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory that contains the YYYY-MM-DD folders. Default: script directory.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date in YYYY-MM-DD format. Default: earliest available date.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date in YYYY-MM-DD format. Default: latest available date.",
    )
    parser.add_argument(
        "--csv-name",
        type=str,
        default="daily_summary.csv",
        help="CSV filename inside each date folder. Default: daily_summary.csv",
    )
    return parser.parse_args()


def resolve_settings(args: argparse.Namespace) -> tuple[Path, str | None, str | None, str]:
    """Choose settings from CONFIG or command-line arguments."""
    if USE_CONFIG_PERIOD:
        base_dir = Path(CONFIG_BASE_DIR).expanduser().resolve() if CONFIG_BASE_DIR else Path(__file__).resolve().parent
        start_date = CONFIG_START_DATE
        end_date = CONFIG_END_DATE
        csv_name = CONFIG_CSV_NAME
    else:
        base_dir = args.base_dir.resolve()
        start_date = args.start_date
        end_date = args.end_date
        csv_name = args.csv_name

    return base_dir, start_date, end_date, csv_name


def find_date_folders(base_dir: Path, csv_name: str) -> list[Path]:
    """Return date folders to scan.

    Supports two cases:
    1. base_dir is the parent directory that contains many YYYY-MM-DD folders.
    2. base_dir itself is a single YYYY-MM-DD folder containing the CSV file.
    """
    if base_dir.is_dir() and DATE_FOLDER_RE.match(base_dir.name):
        if (base_dir / csv_name).exists():
            return [base_dir]

    folders = [
        p for p in base_dir.iterdir() if p.is_dir() and DATE_FOLDER_RE.match(p.name)
    ]
    return sorted(folders, key=lambda p: p.name)


def safe_read_one_day(csv_path: Path) -> dict | None:
    """Read one daily_summary.csv and return the last row's needed fields.

    If the file is missing or malformed, return None and let the caller skip it.
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"[WARN] Could not read {csv_path}: {exc}")
        return None

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        print(f"[WARN] Missing columns in {csv_path}: {missing}")
        return None

    if df.empty:
        print(f"[WARN] Empty file: {csv_path}")
        return None

    row = df.iloc[-1]
    return {
        "date": pd.to_datetime(row.get("date", csv_path.parent.name), errors="coerce"),
        "folder": csv_path.parent.name,
        "prediction_cost": pd.to_numeric(row[PRED_COL], errors="coerce"),
        "heuristic_cost": pd.to_numeric(row[HEUR_COL], errors="coerce"),
        "baseline_cost": pd.to_numeric(row[BASE_COL], errors="coerce"),
    }


def collect_costs(base_dir: Path, csv_name: str) -> pd.DataFrame:
    records: list[dict] = []

    for folder in find_date_folders(base_dir, csv_name):
        csv_path = folder / csv_name
        if not csv_path.exists():
            print(f"[WARN] Missing file: {csv_path}")
            continue

        record = safe_read_one_day(csv_path)
        if record is None:
            continue
        records.append(record)

    if not records:
        raise FileNotFoundError(
            f"No usable '{csv_name}' files were found. "
            f"Set CONFIG_BASE_DIR to the parent folder that contains the date folders, "
            f"or to a single YYYY-MM-DD folder that directly contains '{csv_name}'. "
            f"Checked under: {base_dir}"
        )

    df = pd.DataFrame(records)
    df = df.dropna(subset=["date", "prediction_cost", "heuristic_cost", "baseline_cost"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def filter_period(df: pd.DataFrame, start_date: str | None, end_date: str | None) -> pd.DataFrame:
    filtered = df.copy()

    if start_date is not None:
        start_ts = pd.to_datetime(start_date)
        filtered = filtered[filtered["date"] >= start_ts]

    if end_date is not None:
        end_ts = pd.to_datetime(end_date)
        filtered = filtered[filtered["date"] <= end_ts]

    filtered = filtered.reset_index(drop=True)
    if filtered.empty:
        raise ValueError("No data remains after applying the selected date range.")
    return filtered


def percent_savings(reference_cost: float, candidate_cost: float) -> float:
    """Positive means candidate is cheaper than reference.

    Example:
        percent_savings(heuristic, baseline) = how much cheaper baseline is than heuristic.
    """
    if pd.isna(reference_cost) or reference_cost == 0:
        return float("nan")
    return (reference_cost - candidate_cost) / reference_cost * 100.0


def add_cumulative_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["prediction_cumulative_cost"] = out["prediction_cost"].cumsum()
    out["heuristic_cumulative_cost"] = out["heuristic_cost"].cumsum()
    out["baseline_cumulative_cost"] = out["baseline_cost"].cumsum()

    out["baseline_vs_heuristic_cumulative_savings_$"] = (
        out["heuristic_cumulative_cost"] - out["baseline_cumulative_cost"]
    )
    out["baseline_vs_prediction_cumulative_savings_$"] = (
        out["prediction_cumulative_cost"] - out["baseline_cumulative_cost"]
    )
    out["prediction_vs_heuristic_cumulative_savings_$"] = (
        out["heuristic_cumulative_cost"] - out["prediction_cumulative_cost"]
    )

    out["baseline_vs_heuristic_cumulative_savings_%"] = [
        percent_savings(h, b)
        for h, b in zip(out["heuristic_cumulative_cost"], out["baseline_cumulative_cost"])
    ]
    out["baseline_vs_prediction_cumulative_savings_%"] = [
        percent_savings(p, b)
        for p, b in zip(out["prediction_cumulative_cost"], out["baseline_cumulative_cost"])
    ]
    out["prediction_vs_heuristic_cumulative_savings_%"] = [
        percent_savings(h, p)
        for h, p in zip(out["heuristic_cumulative_cost"], out["prediction_cumulative_cost"])
    ]

    # ── Daily savings columns (how much cheaper vs each other on that specific day) ──
    out["daily_baseline_vs_heuristic_savings_$"] = out["heuristic_cost"] - out["baseline_cost"]
    out["daily_baseline_vs_prediction_savings_$"] = out["prediction_cost"] - out["baseline_cost"]
    out["daily_prediction_vs_heuristic_savings_$"] = out["heuristic_cost"] - out["prediction_cost"]

    out["daily_baseline_vs_heuristic_savings_%"] = [
        percent_savings(h, b)
        for h, b in zip(out["heuristic_cost"], out["baseline_cost"])
    ]
    out["daily_baseline_vs_prediction_savings_%"] = [
        percent_savings(p, b)
        for p, b in zip(out["prediction_cost"], out["baseline_cost"])
    ]
    out["daily_prediction_vs_heuristic_savings_%"] = [
        percent_savings(h, p)
        for h, p in zip(out["heuristic_cost"], out["prediction_cost"])
    ]

    return out


def _fmt_date(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def compute_period_statistics(df: pd.DataFrame) -> dict:
    """Compute aggregate statistics for the entire filtered period."""
    n_days = len(df)

    pred = df["prediction_cost"]
    heur = df["heuristic_cost"]
    base = df["baseline_cost"]

    pred_total = float(pred.sum())
    heur_total = float(heur.sum())
    base_total = float(base.sum())

    pred_avg  = float(pred.mean())
    heur_avg  = float(heur.mean())
    base_avg  = float(base.mean())

    pred_std  = float(pred.std(ddof=1)) if n_days > 1 else float("nan")
    heur_std  = float(heur.std(ddof=1)) if n_days > 1 else float("nan")
    base_std  = float(base.std(ddof=1)) if n_days > 1 else float("nan")

    pred_med  = float(pred.median())
    heur_med  = float(heur.median())
    base_med  = float(base.median())

    pred_min_idx = int(pred.idxmin())
    pred_max_idx = int(pred.idxmax())
    heur_min_idx = int(heur.idxmin())
    heur_max_idx = int(heur.idxmax())
    base_min_idx = int(base.idxmin())
    base_max_idx = int(base.idxmax())

    # Coefficient of variation (%) — higher = more volatile day-to-day
    pred_cv = (pred_std / pred_avg * 100) if pred_avg else float("nan")
    heur_cv = (heur_std / heur_avg * 100) if heur_avg else float("nan")
    base_cv = (base_std / base_avg * 100) if base_avg else float("nan")

    # Days each approach was cheapest / most expensive
    daily_mins = df[["prediction_cost", "heuristic_cost", "baseline_cost"]].idxmin(axis=1)
    label_map = {"prediction_cost": "Prediction", "heuristic_cost": "Heuristic", "baseline_cost": "Baseline"}
    days_cheapest = daily_mins.map(label_map).value_counts().to_dict()

    return {
        # Period metadata
        "n_days": n_days,
        "period_start": _fmt_date(df["date"].iloc[0]),
        "period_end":   _fmt_date(df["date"].iloc[-1]),

        # ── Totals ──
        "prediction_total_cost_$":  pred_total,
        "heuristic_total_cost_$":   heur_total,
        "baseline_total_cost_$":    base_total,

        # ── Averages ──
        "prediction_avg_daily_cost_$":  pred_avg,
        "heuristic_avg_daily_cost_$":   heur_avg,
        "baseline_avg_daily_cost_$":    base_avg,

        # ── Standard deviations ──
        "prediction_std_daily_cost_$":  pred_std,
        "heuristic_std_daily_cost_$":   heur_std,
        "baseline_std_daily_cost_$":    base_std,

        # ── Coefficient of variation ──
        "prediction_cv_daily_cost_%":   pred_cv,
        "heuristic_cv_daily_cost_%":    heur_cv,
        "baseline_cv_daily_cost_%":     base_cv,

        # ── Medians ──
        "prediction_median_daily_cost_$":   pred_med,
        "heuristic_median_daily_cost_$":    heur_med,
        "baseline_median_daily_cost_$":     base_med,

        # ── Min / max days ──
        "prediction_min_cost_$":    float(pred.min()),
        "prediction_min_cost_date": _fmt_date(df["date"].iloc[pred_min_idx]),
        "prediction_max_cost_$":    float(pred.max()),
        "prediction_max_cost_date": _fmt_date(df["date"].iloc[pred_max_idx]),

        "heuristic_min_cost_$":     float(heur.min()),
        "heuristic_min_cost_date":  _fmt_date(df["date"].iloc[heur_min_idx]),
        "heuristic_max_cost_$":     float(heur.max()),
        "heuristic_max_cost_date":  _fmt_date(df["date"].iloc[heur_max_idx]),

        "baseline_min_cost_$":      float(base.min()),
        "baseline_min_cost_date":   _fmt_date(df["date"].iloc[base_min_idx]),
        "baseline_max_cost_$":      float(base.max()),
        "baseline_max_cost_date":   _fmt_date(df["date"].iloc[base_max_idx]),

        # ── Days cheapest ──
        "days_prediction_was_cheapest": days_cheapest.get("Prediction", 0),
        "days_heuristic_was_cheapest":  days_cheapest.get("Heuristic",  0),
        "days_baseline_was_cheapest":   days_cheapest.get("Baseline",   0),

        # ── Total savings ──
        "baseline_vs_heuristic_total_savings_$":    heur_total - base_total,
        "baseline_vs_prediction_total_savings_$":   pred_total - base_total,
        "prediction_vs_heuristic_total_savings_$":  heur_total - pred_total,

        "baseline_vs_heuristic_total_savings_%":    percent_savings(heur_total, base_total),
        "baseline_vs_prediction_total_savings_%":   percent_savings(pred_total, base_total),
        "prediction_vs_heuristic_total_savings_%":  percent_savings(heur_total, pred_total),

        # ── Average daily savings ──
        "baseline_vs_heuristic_avg_daily_savings_$":   (heur_total - base_total) / n_days,
        "baseline_vs_prediction_avg_daily_savings_$":  (pred_total - base_total) / n_days,
        "prediction_vs_heuristic_avg_daily_savings_$": (heur_total - pred_total) / n_days,
    }


def print_summary(df: pd.DataFrame) -> None:
    stats = compute_period_statistics(df)

    pred_arr = df["prediction_cost"].to_list()
    heur_arr = df["heuristic_cost"].to_list()
    base_arr = df["baseline_cost"].to_list()

    print("\n=== Daily cost arrays over selected period ===")
    print(f"Dates:      {[d.strftime('%Y-%m-%d') for d in df['date']]}")
    print(f"Prediction: {pred_arr}")
    print(f"Heuristic:  {heur_arr}")
    print(f"Baseline:   {base_arr}")

    n = stats["n_days"]
    print(f"\n=== Period: {stats['period_start']} → {stats['period_end']}  ({n} days) ===")

    print("\n── Totals ──")
    print(f"  Prediction: ${stats['prediction_total_cost_$']:.4f}")
    print(f"  Heuristic:  ${stats['heuristic_total_cost_$']:.4f}")
    print(f"  Baseline:   ${stats['baseline_total_cost_$']:.4f}")

    print("\n── Averages / Std dev / Median (per day) ──")
    for label, key in [("Prediction", "prediction"), ("Heuristic", "heuristic"), ("Baseline", "baseline")]:
        avg = stats[f"{key}_avg_daily_cost_$"]
        std = stats[f"{key}_std_daily_cost_$"]
        med = stats[f"{key}_median_daily_cost_$"]
        cv  = stats[f"{key}_cv_daily_cost_%"]
        print(f"  {label:<12}  avg=${avg:.4f}  std=${std:.4f}  median=${med:.4f}  CV={cv:.1f}%")

    print("\n── Min / max days ──")
    for label, key in [("Prediction", "prediction"), ("Heuristic", "heuristic"), ("Baseline", "baseline")]:
        mn  = stats[f"{key}_min_cost_$"]
        mnd = stats[f"{key}_min_cost_date"]
        mx  = stats[f"{key}_max_cost_$"]
        mxd = stats[f"{key}_max_cost_date"]
        print(f"  {label:<12}  min=${mn:.4f} on {mnd}   max=${mx:.4f} on {mxd}")

    print("\n── Days each approach was cheapest ──")
    print(f"  Prediction: {stats['days_prediction_was_cheapest']} / {n} days")
    print(f"  Heuristic:  {stats['days_heuristic_was_cheapest']} / {n} days")
    print(f"  Baseline:   {stats['days_baseline_was_cheapest']} / {n} days")

    print("\n── Savings comparisons (total period) ──")
    print(
        f"  Baseline vs Heuristic:  baseline saves ${stats['baseline_vs_heuristic_total_savings_$']:.4f} "
        f"({stats['baseline_vs_heuristic_total_savings_%']:.2f}%)  "
        f"= ${stats['baseline_vs_heuristic_avg_daily_savings_$']:.4f}/day on average"
    )
    print(
        f"  Baseline vs Prediction: baseline saves ${stats['baseline_vs_prediction_total_savings_$']:.4f} "
        f"({stats['baseline_vs_prediction_total_savings_%']:.2f}%)  "
        f"= ${stats['baseline_vs_prediction_avg_daily_savings_$']:.4f}/day on average"
    )
    print(
        f"  Prediction vs Heuristic: prediction saves ${stats['prediction_vs_heuristic_total_savings_$']:.4f} "
        f"({stats['prediction_vs_heuristic_total_savings_%']:.2f}%)  "
        f"= ${stats['prediction_vs_heuristic_avg_daily_savings_$']:.4f}/day on average"
    )

    totals = {
        "Prediction": stats["prediction_total_cost_$"],
        "Heuristic":  stats["heuristic_total_cost_$"],
        "Baseline":   stats["baseline_total_cost_$"],
    }
    cheapest = min(totals.items(), key=lambda kv: kv[1])
    print(f"\n  Lowest total cost: {cheapest[0]} (${cheapest[1]:.4f})")


def make_plots(df: pd.DataFrame, output_dir: Path) -> None:
    # ── 1. Cumulative cost over time ──
    plt.figure(figsize=(10, 6))
    plt.plot(df["date"], df["prediction_cumulative_cost"], marker="o", label="Prediction")
    plt.plot(df["date"], df["heuristic_cumulative_cost"], marker="o", label="Heuristic")
    plt.plot(df["date"], df["baseline_cumulative_cost"], marker="o", label="Baseline")
    plt.xlabel("Date")
    plt.ylabel("Cumulative electricity cost ($)")
    plt.title("Cumulative electricity cost over selected period")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "cumulative_costs.png", dpi=200)
    plt.close()

    # ── 2. Total cost bar chart ──
    totals = {
        "Prediction": float(df["prediction_cost"].sum()),
        "Heuristic":  float(df["heuristic_cost"].sum()),
        "Baseline":   float(df["baseline_cost"].sum()),
    }
    plt.figure(figsize=(8, 6))
    bars = plt.bar(list(totals.keys()), list(totals.values()))
    plt.ylabel("Total electricity cost over selected period ($)")
    plt.title("Final total cost by approach")
    plt.grid(True, axis="y", alpha=0.3)
    for bar, value in zip(bars, totals.values()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"${value:.3f}",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    plt.savefig(output_dir / "total_period_costs.png", dpi=200)
    plt.close()

    # ── 3. Average daily cost bar chart with std-dev error bars ──
    n = len(df)
    avgs = {
        "Prediction": float(df["prediction_cost"].mean()),
        "Heuristic":  float(df["heuristic_cost"].mean()),
        "Baseline":   float(df["baseline_cost"].mean()),
    }
    stds = {
        "Prediction": float(df["prediction_cost"].std(ddof=1)) if n > 1 else 0.0,
        "Heuristic":  float(df["heuristic_cost"].std(ddof=1))  if n > 1 else 0.0,
        "Baseline":   float(df["baseline_cost"].std(ddof=1))   if n > 1 else 0.0,
    }
    plt.figure(figsize=(8, 6))
    bars = plt.bar(
        list(avgs.keys()),
        list(avgs.values()),
        yerr=list(stds.values()),
        capsize=6,
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
    )
    plt.ylabel("Average daily electricity cost ($)")
    plt.title("Average daily cost by approach (±1 std dev)")
    plt.grid(True, axis="y", alpha=0.3)
    for bar, avg, std in zip(bars, avgs.values(), stds.values()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.0001,
            f"${avg:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(output_dir / "average_daily_costs.png", dpi=200)
    plt.close()

    # ── 4. Cumulative savings % over time ──
    plt.figure(figsize=(10, 6))
    plt.plot(
        df["date"],
        df["baseline_vs_heuristic_cumulative_savings_%"],
        marker="o",
        label="Baseline vs Heuristic",
    )
    plt.plot(
        df["date"],
        df["baseline_vs_prediction_cumulative_savings_%"],
        marker="o",
        label="Baseline vs Prediction",
    )
    plt.plot(
        df["date"],
        df["prediction_vs_heuristic_cumulative_savings_%"],
        marker="o",
        label="Prediction vs Heuristic",
    )
    plt.xlabel("Date")
    plt.ylabel("Cumulative savings (%)")
    plt.title("Efficiency / savings comparisons over selected period")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "savings_comparison_over_period.png", dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    base_dir, start_date, end_date, csv_name = resolve_settings(args)

    all_costs = collect_costs(base_dir=base_dir, csv_name=csv_name)
    filtered = filter_period(all_costs, start_date, end_date)
    filtered = add_cumulative_columns(filtered)

    # Create output folder
    output_dir = base_dir / "cost_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Save per-day CSV ──
    output_csv = output_dir / "cost_summary_filtered.csv"
    filtered.to_csv(output_csv, index=False)

    # ── Save aggregate statistics CSV ──
    stats = compute_period_statistics(filtered)
    stats_df = pd.DataFrame([stats])
    stats_csv = output_dir / "period_statistics.csv"
    stats_df.to_csv(stats_csv, index=False)

    make_plots(filtered, output_dir)
    print_summary(filtered)

    print("\n=== Active settings ===")
    print(f"Base directory: {base_dir}")
    print(f"Start date:     {start_date}")
    print(f"End date:       {end_date}")
    print(f"CSV filename:   {csv_name}")

    print("\n=== Saved files ===")
    print(f"Per-day summary CSV:      {output_csv}")
    print(f"Period statistics CSV:    {stats_csv}")
    print(f"Cumulative cost plot:     {output_dir / 'cumulative_costs.png'}")
    print(f"Total cost plot:          {output_dir / 'total_period_costs.png'}")
    print(f"Average daily cost plot:  {output_dir / 'average_daily_costs.png'}")
    print(f"Savings plot:             {output_dir / 'savings_comparison_over_period.png'}")


if __name__ == "__main__":
    main()
