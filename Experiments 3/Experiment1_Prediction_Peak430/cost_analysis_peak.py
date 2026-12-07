#!/usr/bin/env python3
"""
Analyze experiment folders by date.

This script:
1) Reads `daily_summary.csv` inside dated folders like `2026-02-19_peak`
   and collects daily LED costs for each configured approach.
2) Finds the daily log CSV inside each dated folder, reads the configured
   LED PPFD columns, and extracts the daily maximum LED PPFD for each approach.
3) Plots:
   - cumulative cost over the selected period
   - final total cost over the selected period
   - daily max LED PPFD for each approach
   - daily max reduction of one approach vs another
   - cumulative sum of daily max reductions over the period
   - daily percent max reduction
   - increased cost vs max reduction tradeoff
4) Prints pairwise cost-efficiency comparisons.

Typical folder structure:
    your_script.py
    2026-02-19_peak/
        daily_summary.csv
        log_20260219_run0430_photo0430_dur16h_pred_alpha0_vs_0.2.csv
    2026-02-20_peak/
        daily_summary.csv
        log_20260220_run0430_photo0430_dur16h_pred_alpha0_vs_0.2.csv
    ...

Edit only the CONFIG section for most use cases.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd


# ============================================================
# CONFIG: change mostly only this section
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

# Inclusive analysis period. Set to None to disable one side.
START_DATE = "2026-03-20"  # inclusive
END_DATE = "2026-04-15"    # inclusive

# Folder/file naming
DATE_FOLDER_SUFFIX = "_peak"
DAILY_SUMMARY_CSV = "daily_summary.csv"

# Daily log CSV lookup:
# 1) If True and `daily_summary.csv` has a `log_csv` column, the script
#    first tries to use the referenced file name.
# 2) If that fails, it falls back to the glob pattern below.
PREFER_LOG_PATH_FROM_DAILY_SUMMARY = True
LOG_CSV_GLOB_PATTERN = "log_*_pred_alpha0_vs_*.csv"

# Use the display labels you want to appear in plots and terminal output.
APPROACHES = {
    "alpha=0": {
        "base_dir": BASE_DIR,
        "folder_suffix": DATE_FOLDER_SUFFIX,
        "daily_summary_csv": DAILY_SUMMARY_CSV,
        "cost_column": "led_cost_alpha0",
        "max_ppfd_column": "led_ppfd_alpha0",
    },
    "alpha=0.2": {
        "base_dir": BASE_DIR,
        "folder_suffix": DATE_FOLDER_SUFFIX,
        "daily_summary_csv": DAILY_SUMMARY_CSV,
        "cost_column": "led_cost_alpha_other",
        "max_ppfd_column": "led_ppfd_alpha_other",
    },
}

# Pairwise cost comparisons to print.
COMPARISON_PAIRS = [
    ("alpha=0", "alpha=0.2"),
]

# For max-PPFD reduction plots:
# reduction = baseline_max_ppfd - compare_max_ppfd
REDUCTION_BASELINE = "alpha=0"
REDUCTION_COMPARE = "alpha=0.2"

# Output / plotting
OUTPUT_DIR = BASE_DIR / "cost_analysis_outputs"
SAVE_PLOTS = True
SHOW_PLOTS = True
FIG_DPI = 150
# ============================================================


DATE_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})")


def discover_date_folders(base_dir: Path, folder_suffix: str) -> List[Tuple[pd.Timestamp, Path]]:
    """Find dated folders like 2026-02-19_peak."""
    base_dir = Path(base_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Base directory does not exist: {base_dir}")

    dated_folders: List[Tuple[pd.Timestamp, Path]] = []
    for item in base_dir.iterdir():
        if not item.is_dir():
            continue
        if folder_suffix and not item.name.endswith(folder_suffix):
            continue

        match = DATE_PATTERN.match(item.name)
        if not match:
            continue

        day = pd.to_datetime(match.group(1), format="%Y-%m-%d", errors="coerce")
        if pd.isna(day):
            continue

        dated_folders.append((day.normalize(), item))

    dated_folders.sort(key=lambda x: x[0])
    return dated_folders


def in_period(day: pd.Timestamp, start: Optional[str], end: Optional[str]) -> bool:
    """Check if day is inside the inclusive date range."""
    if start is not None:
        start_ts = pd.to_datetime(start).normalize()
        if day < start_ts:
            return False
    if end is not None:
        end_ts = pd.to_datetime(end).normalize()
        if day > end_ts:
            return False
    return True


def read_csv_cached(path: Path, cache: Dict[Path, pd.DataFrame]) -> pd.DataFrame:
    """Read CSV once and cache it."""
    path = Path(path).resolve()
    if path not in cache:
        cache[path] = pd.read_csv(path)
    return cache[path]


def extract_scalar(df: pd.DataFrame, column: str, source: Path) -> float:
    """Extract a scalar numeric value from a summary column."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in {source}")

    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        raise ValueError(f"Column '{column}' in {source} has no numeric value")
    return float(series.iloc[0])


def find_log_csv(
    folder: Path,
    daily_summary_df: Optional[pd.DataFrame],
    prefer_from_summary: bool,
    glob_pattern: str,
) -> Path:
    """
    Find the daily log CSV inside the folder.
    Preference order:
    1) basename from daily_summary['log_csv'] if available
    2) glob pattern inside the folder
    """
    folder = Path(folder)

    if prefer_from_summary and daily_summary_df is not None and "log_csv" in daily_summary_df.columns:
        raw = daily_summary_df["log_csv"].dropna()
        if not raw.empty:
            raw_value = str(raw.iloc[0]).strip()
            if raw_value:
                candidate_exact = Path(raw_value)
                if candidate_exact.exists():
                    return candidate_exact

                candidate_local = folder / Path(raw_value).name
                if candidate_local.exists():
                    return candidate_local

    matches = sorted(folder.glob(glob_pattern))
    if not matches:
        raise FileNotFoundError(
            f"No log CSV found in {folder} using pattern '{glob_pattern}'"
        )
    if len(matches) > 1:
        print(f"Warning: multiple log CSVs found in {folder}. Using: {matches[0].name}")
    return matches[0]


def collect_daily_metrics() -> pd.DataFrame:
    """
    Collect daily cost and daily max LED PPFD for each configured approach.
    Returns a tidy dataframe with columns:
        date, approach, cost, max_led_ppfd, folder, daily_summary_file, log_file
    """
    csv_cache: Dict[Path, pd.DataFrame] = {}
    rows: List[Dict[str, object]] = []

    for approach_name, cfg in APPROACHES.items():
        base_dir = Path(cfg["base_dir"])
        folder_suffix = str(cfg.get("folder_suffix", DATE_FOLDER_SUFFIX))
        daily_summary_csv = str(cfg.get("daily_summary_csv", DAILY_SUMMARY_CSV))
        cost_column = str(cfg["cost_column"])
        max_ppfd_column = str(cfg["max_ppfd_column"])

        dated_folders = discover_date_folders(base_dir, folder_suffix)

        for day, folder in dated_folders:
            if not in_period(day, START_DATE, END_DATE):
                continue

            summary_path = folder / daily_summary_csv
            if not summary_path.exists():
                print(f"Warning: missing {daily_summary_csv} in {folder}")
                continue

            try:
                daily_summary_df = read_csv_cached(summary_path, csv_cache)
                cost_value = extract_scalar(daily_summary_df, cost_column, summary_path)

                log_path = find_log_csv(
                    folder=folder,
                    daily_summary_df=daily_summary_df,
                    prefer_from_summary=PREFER_LOG_PATH_FROM_DAILY_SUMMARY,
                    glob_pattern=LOG_CSV_GLOB_PATTERN,
                )
                log_df = read_csv_cached(log_path, csv_cache)

                if max_ppfd_column not in log_df.columns:
                    raise KeyError(f"Column '{max_ppfd_column}' not found in {log_path}")

                max_ppfd_value = float(pd.to_numeric(log_df[max_ppfd_column], errors="coerce").max())

                rows.append(
                    {
                        "date": day,
                        "approach": approach_name,
                        "cost": cost_value,
                        "max_led_ppfd": max_ppfd_value,
                        "folder": str(folder),
                        "daily_summary_file": str(summary_path),
                        "log_file": str(log_path),
                    }
                )
            except Exception as exc:
                print(f"Warning: failed on {folder} for {approach_name}: {exc}")

    if not rows:
        raise RuntimeError("No daily metrics were collected. Check the config and file names.")

    df = pd.DataFrame(rows).sort_values(["date", "approach"]).reset_index(drop=True)
    return df


def make_cost_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics_df.pivot_table(index="date", columns="approach", values="cost", aggfunc="first")
        .sort_index()
    )


def make_max_ppfd_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics_df.pivot_table(index="date", columns="approach", values="max_led_ppfd", aggfunc="first")
        .sort_index()
    )


def compute_cost_summary(cost_df: pd.DataFrame) -> pd.DataFrame:
    totals = cost_df.sum(axis=0, skipna=True)
    avg_daily = cost_df.mean(axis=0, skipna=True)
    count_days = cost_df.count(axis=0)
    return pd.DataFrame(
        {
            "total_cost": totals,
            "average_daily_cost": avg_daily,
            "num_days": count_days,
        }
    ).sort_values("total_cost")


def print_efficiency_comparisons(cost_summary_df: pd.DataFrame) -> None:
    print("\n=== Efficiency / savings comparisons ===")
    for left, right in COMPARISON_PAIRS:
        if left not in cost_summary_df.index or right not in cost_summary_df.index:
            print(f"Skipping comparison ({left} vs {right}) because one approach is missing.")
            continue

        left_total = float(cost_summary_df.loc[left, "total_cost"])
        right_total = float(cost_summary_df.loc[right, "total_cost"])

        delta = right_total - left_total
        pct = (delta / right_total * 100.0) if right_total != 0 else float("nan")

        if delta > 0:
            print(f"{left} vs {right}: {left} saves ${delta:.4f} ({pct:.2f}%) compared to {right}")
        elif delta < 0:
            print(f"{left} vs {right}: {left} costs ${-delta:.4f} ({-pct:.2f}%) more than {right}")
        else:
            print(f"{left} vs {right}: same total cost")


def compute_reduction_table(
    max_ppfd_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    baseline: str,
    compare: str,
) -> pd.DataFrame:
    if baseline not in max_ppfd_df.columns:
        raise KeyError(f"Reduction baseline '{baseline}' not found in max PPFD table")
    if compare not in max_ppfd_df.columns:
        raise KeyError(f"Reduction compare '{compare}' not found in max PPFD table")
    if baseline not in cost_df.columns:
        raise KeyError(f"Cost baseline '{baseline}' not found in cost table")
    if compare not in cost_df.columns:
        raise KeyError(f"Cost compare '{compare}' not found in cost table")

    baseline_series = max_ppfd_df[baseline]
    compare_series = max_ppfd_df[compare]
    baseline_cost = cost_df[baseline]
    compare_cost = cost_df[compare]

    reduction_abs = baseline_series - compare_series
    reduction_pct = 100.0 * reduction_abs / baseline_series.replace(0, pd.NA)
    cumulative_reduction_abs = reduction_abs.fillna(0).cumsum()

    increased_cost = compare_cost - baseline_cost
    increased_cost_pct = 100.0 * increased_cost / baseline_cost.replace(0, pd.NA)
    cumulative_increased_cost = increased_cost.fillna(0).cumsum()

    return pd.DataFrame(
        {
            "baseline_max_ppfd": baseline_series,
            "compare_max_ppfd": compare_series,
            "reduction_abs": reduction_abs,
            "reduction_pct": reduction_pct,
            "cumulative_reduction_abs": cumulative_reduction_abs,
            "baseline_cost": baseline_cost,
            "compare_cost": compare_cost,
            "increased_cost": increased_cost,
            "increased_cost_pct": increased_cost_pct,
            "cumulative_increased_cost": cumulative_increased_cost,
        }
    )


def save_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=True)


def plot_cumulative_cost(cost_df: pd.DataFrame, output_dir: Path) -> None:
    cumulative_df = cost_df.fillna(0).cumsum()

    plt.figure(figsize=(10, 5))
    for col in cumulative_df.columns:
        plt.plot(cumulative_df.index, cumulative_df[col], marker="o", label=col)
    plt.title("Cumulative LED Cost Over Period")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Cost [$]")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(output_dir / "cumulative_cost_over_period.png", dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def plot_final_total_cost(cost_summary_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(cost_summary_df.index, cost_summary_df["total_cost"])
    plt.title("Final Total LED Cost Over Period")
    plt.xlabel("Approach")
    plt.ylabel("Total Cost [$]")
    plt.xticks(rotation=20)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(output_dir / "final_total_cost_over_period.png", dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def plot_daily_max_ppfd(max_ppfd_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    for col in max_ppfd_df.columns:
        plt.plot(max_ppfd_df.index, max_ppfd_df[col], marker="o", label=col)
    plt.title("Daily Max LED PPFD")
    plt.xlabel("Date")
    plt.ylabel("Max LED PPFD")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(output_dir / "daily_max_led_ppfd.png", dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def plot_daily_reduction(reduction_df: pd.DataFrame, baseline: str, compare: str, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(reduction_df.index, reduction_df["reduction_abs"], marker="o")
    plt.axhline(0, linewidth=1)
    plt.title(f"Daily Max LED PPFD Reduction: {compare} vs {baseline}")
    plt.xlabel("Date")
    plt.ylabel(f"Reduction in max LED PPFD ({baseline} - {compare})")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(output_dir / "daily_max_led_ppfd_reduction.png", dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def plot_daily_reduction_pct(reduction_df: pd.DataFrame, baseline: str, compare: str, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(reduction_df.index, reduction_df["reduction_pct"], marker="o")
    plt.axhline(0, linewidth=1)
    plt.title(f"Daily Percent Max LED PPFD Reduction: {compare} vs {baseline}")
    plt.xlabel("Date")
    plt.ylabel(f"Percent reduction in max LED PPFD [%] ({baseline} - {compare}) / {baseline}")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(output_dir / "daily_max_led_ppfd_reduction_percent.png", dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def plot_cumulative_reduction(reduction_df: pd.DataFrame, baseline: str, compare: str, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(reduction_df.index, reduction_df["cumulative_reduction_abs"], marker="o")
    plt.axhline(0, linewidth=1)
    plt.title(f"Cumulative Sum of Daily Max LED PPFD Reduction: {compare} vs {baseline}")
    plt.xlabel("Date")
    plt.ylabel(f"Cumulative sum of daily max reduction ({baseline} - {compare})")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(output_dir / "cumulative_max_led_ppfd_reduction.png", dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def plot_increased_cost_vs_reduction(reduction_df: pd.DataFrame, baseline: str, compare: str, output_dir: Path) -> None:
    tradeoff_df = reduction_df[["increased_cost", "reduction_abs"]].dropna()

    plt.figure(figsize=(8, 6))
    plt.scatter(tradeoff_df["increased_cost"], tradeoff_df["reduction_abs"])

    for day, row in tradeoff_df.iterrows():
        plt.annotate(day.strftime("%m-%d"), (row["increased_cost"], row["reduction_abs"]), fontsize=8)

    plt.axhline(0, linewidth=1)
    plt.axvline(0, linewidth=1)
    plt.title(f"Increased Cost vs Max LED PPFD Reduction: {compare} vs {baseline}")
    plt.xlabel(f"Increased cost [$] ({compare} - {baseline})")
    plt.ylabel(f"Max LED PPFD reduction ({baseline} - {compare})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(output_dir / "increased_cost_vs_max_led_ppfd_reduction.png", dpi=FIG_DPI)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def print_reduction_summary(reduction_df: pd.DataFrame, baseline: str, compare: str) -> None:
    valid_pct = pd.to_numeric(reduction_df["reduction_pct"], errors="coerce").dropna()
    valid_cost_increase_pct = pd.to_numeric(reduction_df["increased_cost_pct"], errors="coerce").dropna()
    valid_abs = pd.to_numeric(reduction_df["reduction_abs"], errors="coerce").dropna()

    total_abs = float(pd.to_numeric(reduction_df["reduction_abs"], errors="coerce").fillna(0).sum())
    avg_abs = float(valid_abs.mean()) if not valid_abs.empty else float("nan")
    max_abs = float(valid_abs.max()) if not valid_abs.empty else float("nan")
    avg_pct = float(valid_pct.mean()) if not valid_pct.empty else float("nan")
    avg_cost_increase_pct = float(valid_cost_increase_pct.mean()) if not valid_cost_increase_pct.empty else float("nan")

    print("\n=== Max LED PPFD reduction summary ===")
    print(f"Reference baseline: {baseline}")
    print(f"Compared approach: {compare}")
    print(f"Total absolute reduction over period: {total_abs:.4f}")
    if pd.notna(avg_abs):
        print(f"Average daily absolute reduction: {avg_abs:.4f}")
    else:
        print("Average daily absolute reduction: n/a")
    if pd.notna(max_abs):
        print(f"Maximum single-day absolute reduction: {max_abs:.4f}")
    else:
        print("Maximum single-day absolute reduction: n/a")
    if pd.notna(avg_pct):
        print(f"Average daily percent reduction: {avg_pct:.2f}%")
    else:
        print("Average daily percent reduction: n/a")
    if pd.notna(avg_cost_increase_pct):
        print(f"Average daily cost increase: {avg_cost_increase_pct:.2f}%")
    else:
        print("Average daily cost increase: n/a")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df = collect_daily_metrics()
    cost_df = make_cost_table(metrics_df)
    max_ppfd_df = make_max_ppfd_table(metrics_df)
    cost_summary_df = compute_cost_summary(cost_df)
    reduction_df = compute_reduction_table(
        max_ppfd_df=max_ppfd_df,
        cost_df=cost_df,
        baseline=REDUCTION_BASELINE,
        compare=REDUCTION_COMPARE,
    )

    save_table(metrics_df.set_index(["date", "approach"]), OUTPUT_DIR / "daily_metrics_tidy.csv")
    save_table(cost_df, OUTPUT_DIR / "daily_costs_by_approach.csv")
    save_table(max_ppfd_df, OUTPUT_DIR / "daily_max_led_ppfd_by_approach.csv")
    save_table(cost_summary_df, OUTPUT_DIR / "cost_summary_over_period.csv")
    save_table(reduction_df, OUTPUT_DIR / "daily_max_led_ppfd_reduction.csv")

    print("\n=== Cost summary over period ===")
    print(cost_summary_df.to_string(float_format=lambda x: f"{x:.4f}"))
    print_efficiency_comparisons(cost_summary_df)
    print_reduction_summary(reduction_df, REDUCTION_BASELINE, REDUCTION_COMPARE)

    plot_cumulative_cost(cost_df, OUTPUT_DIR)
    plot_final_total_cost(cost_summary_df, OUTPUT_DIR)
    plot_daily_max_ppfd(max_ppfd_df, OUTPUT_DIR)
    plot_daily_reduction(reduction_df, REDUCTION_BASELINE, REDUCTION_COMPARE, OUTPUT_DIR)
    plot_daily_reduction_pct(reduction_df, REDUCTION_BASELINE, REDUCTION_COMPARE, OUTPUT_DIR)
    plot_cumulative_reduction(reduction_df, REDUCTION_BASELINE, REDUCTION_COMPARE, OUTPUT_DIR)
    plot_increased_cost_vs_reduction(reduction_df, REDUCTION_BASELINE, REDUCTION_COMPARE, OUTPUT_DIR)

    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
