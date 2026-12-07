#!/usr/bin/env python3
"""
Combined electricity cost and LED PPFD analysis script.

This file merges two analyses:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 PART 1 — Cost analysis  (analyze_costs.py)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Reads `daily_summary.csv` from plain YYYY-MM-DD folders and compares
cumulative electricity costs for prediction, heuristic, and baseline.

Expected layout:
    2026-02-19/daily_summary.csv
    2026-02-20/daily_summary.csv
    ...

Outputs (written to <COSTS_BASE_DIR>/cost_analysis/):
    cost_summary_filtered.csv       per-day costs + cumulative + daily savings
    period_statistics.csv           one-row aggregate summary (incl. always-on)
    cumulative_costs.png            (always-on shown as dashed reference line)
    total_period_costs.png
    average_daily_costs.png
    savings_comparison_over_period.png

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 PART 2 — Peak (LED PPFD) analysis  (cost_analysis_peak.py)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Reads `daily_summary.csv` and a per-day log CSV from YYYY-MM-DD_peak
folders. Tracks LED costs and daily max LED PPFD per alpha approach.

Expected layout:
    2026-02-19_peak/daily_summary.csv
    2026-02-19_peak/log_20260219_*.csv
    ...

Outputs (written to <PEAK_BASE_DIR>/cost_analysis_outputs/):
    daily_metrics_tidy.csv
    daily_costs_by_approach.csv
    daily_max_led_ppfd_by_approach.csv
    cost_summary_over_period.csv
    daily_max_led_ppfd_reduction.csv
    cumulative_cost_over_period.png
    final_total_cost_over_period.png
    daily_max_led_ppfd.png
    daily_max_led_ppfd_reduction.png
    daily_max_led_ppfd_reduction_percent.png
    cumulative_max_led_ppfd_reduction.png
    increased_cost_vs_max_led_ppfd_reduction.png
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd


# ════════════════════════════════════════════════════════════════════
#  PART 1 CONFIG — cost analysis
# ════════════════════════════════════════════════════════════════════
# If USE_CONFIG_PERIOD is True the values below are used.
# If False the script falls back to --start-date / --end-date CLI args.
COSTS_USE_CONFIG_PERIOD = True
COSTS_START_DATE = "2026-02-20"        # inclusive  e.g. "2026-02-19"
COSTS_END_DATE   = "2026-03-19"        # inclusive  e.g. "2026-03-15"
COSTS_BASE_DIR   = None                # None → same directory as this script
COSTS_CSV_NAME   = "daily_summary.csv"

# ── Always-on experiment ──────────────────────────────────────────
# A fixed reference representing LEDs running continuously at full power.
# Daily cost = ALWAYS_ON_COST_PER_SQM_PER_DAY × ALWAYS_ON_AREA_SQM
# Set ALWAYS_ON_AREA_SQM to your actual grow area in m².
ALWAYS_ON_COST_PER_SQM_PER_DAY = 0.2332   # $/m²/day  (measured constant)
ALWAYS_ON_AREA_SQM              = 1.0      # m²  ← update to your actual area
# Derived daily cost (used in all calculations):
ALWAYS_ON_DAILY_COST = ALWAYS_ON_COST_PER_SQM_PER_DAY * ALWAYS_ON_AREA_SQM
# ════════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════════
#  PART 2 CONFIG — peak / LED PPFD analysis
# ════════════════════════════════════════════════════════════════════
PEAK_BASE_DIR = Path(__file__).resolve().parent

PEAK_START_DATE = "2026-03-20"   # inclusive; set to None to disable
PEAK_END_DATE   = "2026-04-15"   # inclusive; set to None to disable

PEAK_DATE_FOLDER_SUFFIX = "_peak"
PEAK_DAILY_SUMMARY_CSV  = "daily_summary.csv"

# If True and daily_summary.csv has a `log_csv` column, that path is
# tried first; otherwise the glob pattern below is used.
PEAK_PREFER_LOG_PATH_FROM_DAILY_SUMMARY = True
PEAK_LOG_CSV_GLOB_PATTERN = "log_*_pred_alpha0_vs_*.csv"

# Approaches: keys are display labels used in plots and terminal output.
PEAK_APPROACHES = {
    "alpha=0": {
        "base_dir": PEAK_BASE_DIR,
        "folder_suffix": PEAK_DATE_FOLDER_SUFFIX,
        "daily_summary_csv": PEAK_DAILY_SUMMARY_CSV,
        "cost_column": "led_cost_alpha0",
        "max_ppfd_column": "led_ppfd_alpha0",
    },
    "alpha=0.2": {
        "base_dir": PEAK_BASE_DIR,
        "folder_suffix": PEAK_DATE_FOLDER_SUFFIX,
        "daily_summary_csv": PEAK_DAILY_SUMMARY_CSV,
        "cost_column": "led_cost_alpha_other",
        "max_ppfd_column": "led_ppfd_alpha_other",
    },
}

PEAK_COMPARISON_PAIRS = [("alpha=0", "alpha=0.2")]
PEAK_REDUCTION_BASELINE = "alpha=0"
PEAK_REDUCTION_COMPARE  = "alpha=0.2"

PEAK_OUTPUT_DIR = PEAK_BASE_DIR / "cost_analysis_outputs"
PEAK_SAVE_PLOTS = True
PEAK_SHOW_PLOTS = True
PEAK_FIG_DPI    = 150
# ════════════════════════════════════════════════════════════════════


# ──────────────────────────────────────────────────────────────────
#  Shared helpers
# ──────────────────────────────────────────────────────────────────

_DATE_FOLDER_RE   = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATE_PREFIX_RE   = re.compile(r"^(\d{4}-\d{2}-\d{2})")

PRED_COL = "prediction_total_electricity_cost_$"
HEUR_COL = "heuristic_total_electricity_cost_$"
BASE_COL = "baseline_total_electricity_cost_$"
_COST_REQUIRED_COLUMNS = [PRED_COL, HEUR_COL, BASE_COL]


# ══════════════════════════════════════════════════════════════════
#  PART 1 — Cost analysis functions
# ══════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combined electricity cost and LED PPFD analysis."
    )
    parser.add_argument("--base-dir",    type=Path, default=None)
    parser.add_argument("--start-date",  type=str,  default=None)
    parser.add_argument("--end-date",    type=str,  default=None)
    parser.add_argument("--csv-name",    type=str,  default="daily_summary.csv")
    return parser.parse_args()


def _resolve_costs_settings(args: argparse.Namespace) -> tuple[Path, str | None, str | None, str]:
    if COSTS_USE_CONFIG_PERIOD:
        base_dir = (
            Path(COSTS_BASE_DIR).expanduser().resolve()
            if COSTS_BASE_DIR
            else Path(__file__).resolve().parent
        )
        return base_dir, COSTS_START_DATE, COSTS_END_DATE, COSTS_CSV_NAME
    else:
        base_dir = (args.base_dir or Path(__file__).resolve().parent).resolve()
        return base_dir, args.start_date, args.end_date, args.csv_name


def _find_plain_date_folders(base_dir: Path, csv_name: str) -> list[Path]:
    """Return plain YYYY-MM-DD folders (no suffix)."""
    if base_dir.is_dir() and _DATE_FOLDER_RE.match(base_dir.name):
        if (base_dir / csv_name).exists():
            return [base_dir]
    folders = [
        p for p in base_dir.iterdir()
        if p.is_dir() and _DATE_FOLDER_RE.match(p.name)
    ]
    return sorted(folders, key=lambda p: p.name)


def _safe_read_one_day(csv_path: Path) -> dict | None:
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"[WARN] Could not read {csv_path}: {exc}")
        return None

    missing = [c for c in _COST_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print(f"[WARN] Missing columns in {csv_path}: {missing}")
        return None
    if df.empty:
        print(f"[WARN] Empty file: {csv_path}")
        return None

    row = df.iloc[-1]
    return {
        "date":             pd.to_datetime(row.get("date", csv_path.parent.name), errors="coerce"),
        "folder":           csv_path.parent.name,
        "prediction_cost":  pd.to_numeric(row[PRED_COL], errors="coerce"),
        "heuristic_cost":   pd.to_numeric(row[HEUR_COL], errors="coerce"),
        "baseline_cost":    pd.to_numeric(row[BASE_COL], errors="coerce"),
    }


def _collect_costs(base_dir: Path, csv_name: str) -> pd.DataFrame:
    records: list[dict] = []
    for folder in _find_plain_date_folders(base_dir, csv_name):
        csv_path = folder / csv_name
        if not csv_path.exists():
            print(f"[WARN] Missing file: {csv_path}")
            continue
        record = _safe_read_one_day(csv_path)
        if record is not None:
            records.append(record)

    if not records:
        raise FileNotFoundError(
            f"No usable '{csv_name}' files found under: {base_dir}"
        )
    df = pd.DataFrame(records)
    df = df.dropna(subset=["date", "prediction_cost", "heuristic_cost", "baseline_cost"])
    return df.sort_values("date").reset_index(drop=True)


def _filter_period(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    out = df.copy()
    if start:
        out = out[out["date"] >= pd.to_datetime(start)]
    if end:
        out = out[out["date"] <= pd.to_datetime(end)]
    out = out.reset_index(drop=True)
    if out.empty:
        raise ValueError("No data remains after applying the selected date range.")
    # Always-on is a fixed cost the same every day — inject it here so it
    # flows into all downstream calculations automatically.
    out["always_on_cost"] = ALWAYS_ON_DAILY_COST
    return out


def _pct_savings(reference: float, candidate: float) -> float:
    """Positive = candidate is cheaper than reference."""
    if pd.isna(reference) or reference == 0:
        return float("nan")
    return (reference - candidate) / reference * 100.0


def _add_cumulative_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, key in [
        ("prediction_cost", "prediction"),
        ("heuristic_cost",  "heuristic"),
        ("baseline_cost",   "baseline"),
        ("always_on_cost",  "always_on"),
    ]:
        out[f"{key}_cumulative_cost"] = out[col].cumsum()

    # Cumulative savings (positive = left side is cheaper than right side)
    pairs = [
        ("baseline",   "heuristic"),
        ("baseline",   "prediction"),
        ("baseline",   "always_on"),
        ("prediction", "heuristic"),
        ("prediction", "always_on"),
        ("heuristic",  "always_on"),
    ]
    for cheaper, costlier in pairs:
        key = f"{cheaper}_vs_{costlier}"
        out[f"{key}_cumulative_savings_$"] = (
            out[f"{costlier}_cumulative_cost"] - out[f"{cheaper}_cumulative_cost"]
        )
        out[f"{key}_cumulative_savings_%"] = [
            _pct_savings(c, ch)
            for c, ch in zip(out[f"{costlier}_cumulative_cost"], out[f"{cheaper}_cumulative_cost"])
        ]

    # Daily savings columns
    for cheaper, costlier in pairs:
        key = f"{cheaper}_vs_{costlier}"
        out[f"daily_{key}_savings_$"] = out[f"{costlier}_cost"] - out[f"{cheaper}_cost"]
        out[f"daily_{key}_savings_%"] = [
            _pct_savings(c, ch)
            for c, ch in zip(out[f"{costlier}_cost"], out[f"{cheaper}_cost"])
        ]

    return out


def _fmt_date(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def _compute_period_statistics(df: pd.DataFrame) -> dict:
    n = len(df)
    pred, heur, base = df["prediction_cost"], df["heuristic_cost"], df["baseline_cost"]
    ao = df["always_on_cost"]  # constant series

    pred_total, heur_total, base_total = float(pred.sum()), float(heur.sum()), float(base.sum())
    ao_total = float(ao.sum())

    pred_avg,   heur_avg,   base_avg   = float(pred.mean()), float(heur.mean()), float(base.mean())
    ao_avg = float(ao.mean())   # == ALWAYS_ON_DAILY_COST

    pred_std = float(pred.std(ddof=1)) if n > 1 else float("nan")
    heur_std = float(heur.std(ddof=1)) if n > 1 else float("nan")
    base_std = float(base.std(ddof=1)) if n > 1 else float("nan")
    ao_std   = 0.0   # constant by definition

    pred_med, heur_med, base_med = float(pred.median()), float(heur.median()), float(base.median())
    ao_med = ao_avg

    daily_mins = df[["prediction_cost", "heuristic_cost", "baseline_cost", "always_on_cost"]].idxmin(axis=1)
    label_map  = {
        "prediction_cost": "Prediction", "heuristic_cost": "Heuristic",
        "baseline_cost": "Baseline",     "always_on_cost": "Always-on",
    }
    days_cheapest = daily_mins.map(label_map).value_counts().to_dict()

    def _cv(std, avg): return (std / avg * 100) if avg else float("nan")

    stats: dict = {
        "n_days":        n,
        "period_start":  _fmt_date(df["date"].iloc[0]),
        "period_end":    _fmt_date(df["date"].iloc[-1]),
        # ── Totals ──
        "prediction_total_cost_$":   pred_total,
        "heuristic_total_cost_$":    heur_total,
        "baseline_total_cost_$":     base_total,
        "always_on_total_cost_$":    ao_total,
        # ── Averages ──
        "prediction_avg_daily_cost_$":  pred_avg,
        "heuristic_avg_daily_cost_$":   heur_avg,
        "baseline_avg_daily_cost_$":    base_avg,
        "always_on_avg_daily_cost_$":   ao_avg,
        # ── Std dev ──
        "prediction_std_daily_cost_$":  pred_std,
        "heuristic_std_daily_cost_$":   heur_std,
        "baseline_std_daily_cost_$":    base_std,
        "always_on_std_daily_cost_$":   ao_std,
        # ── CV ──
        "prediction_cv_daily_cost_%":   _cv(pred_std, pred_avg),
        "heuristic_cv_daily_cost_%":    _cv(heur_std, heur_avg),
        "baseline_cv_daily_cost_%":     _cv(base_std, base_avg),
        "always_on_cv_daily_cost_%":    0.0,
        # ── Medians ──
        "prediction_median_daily_cost_$":  pred_med,
        "heuristic_median_daily_cost_$":   heur_med,
        "baseline_median_daily_cost_$":    base_med,
        "always_on_median_daily_cost_$":   ao_med,
        # ── Min/max (always_on is constant so min == max) ──
        "prediction_min_cost_$":   float(pred.min()),
        "prediction_min_cost_date": _fmt_date(df["date"].iloc[int(pred.idxmin())]),
        "prediction_max_cost_$":   float(pred.max()),
        "prediction_max_cost_date": _fmt_date(df["date"].iloc[int(pred.idxmax())]),
        "heuristic_min_cost_$":    float(heur.min()),
        "heuristic_min_cost_date":  _fmt_date(df["date"].iloc[int(heur.idxmin())]),
        "heuristic_max_cost_$":    float(heur.max()),
        "heuristic_max_cost_date":  _fmt_date(df["date"].iloc[int(heur.idxmax())]),
        "baseline_min_cost_$":     float(base.min()),
        "baseline_min_cost_date":   _fmt_date(df["date"].iloc[int(base.idxmin())]),
        "baseline_max_cost_$":     float(base.max()),
        "baseline_max_cost_date":   _fmt_date(df["date"].iloc[int(base.idxmax())]),
        "always_on_min_cost_$":    ao_avg,
        "always_on_max_cost_$":    ao_avg,
        # ── Days cheapest ──
        "days_prediction_was_cheapest": days_cheapest.get("Prediction", 0),
        "days_heuristic_was_cheapest":  days_cheapest.get("Heuristic",  0),
        "days_baseline_was_cheapest":   days_cheapest.get("Baseline",   0),
        "days_always_on_was_cheapest":  days_cheapest.get("Always-on",  0),
        # ── Always-on config (for traceability) ──
        "always_on_cost_per_sqm_per_day_$": ALWAYS_ON_COST_PER_SQM_PER_DAY,
        "always_on_area_sqm":               ALWAYS_ON_AREA_SQM,
    }

    # Savings vs always-on (and all original pairs)
    saving_pairs = [
        ("baseline",   "heuristic",  base_total,  heur_total),
        ("baseline",   "prediction", base_total,  pred_total),
        ("baseline",   "always_on",  base_total,  ao_total),
        ("prediction", "heuristic",  pred_total,  heur_total),
        ("prediction", "always_on",  pred_total,  ao_total),
        ("heuristic",  "always_on",  heur_total,  ao_total),
    ]
    for cheaper, costlier, c_tot, co_tot in saving_pairs:
        key = f"{cheaper}_vs_{costlier}"
        stats[f"{key}_total_savings_$"]    = co_tot - c_tot
        stats[f"{key}_total_savings_%"]    = _pct_savings(co_tot, c_tot)
        stats[f"{key}_avg_daily_savings_$"] = (co_tot - c_tot) / n

    return stats


def _print_costs_summary(df: pd.DataFrame) -> None:
    stats = _compute_period_statistics(df)
    n = stats["n_days"]

    print(f"\n=== PART 1: Cost analysis — {stats['period_start']} → {stats['period_end']}  ({n} days) ===")
    print(f"  Always-on reference: ${ALWAYS_ON_COST_PER_SQM_PER_DAY}/m²/day × {ALWAYS_ON_AREA_SQM} m² = ${ALWAYS_ON_DAILY_COST:.4f}/day")

    print("\n── Daily cost arrays ──")
    print(f"  Dates:      {[d.strftime('%Y-%m-%d') for d in df['date']]}")
    print(f"  Prediction: {df['prediction_cost'].tolist()}")
    print(f"  Heuristic:  {df['heuristic_cost'].tolist()}")
    print(f"  Baseline:   {df['baseline_cost'].tolist()}")
    print(f"  Always-on:  {df['always_on_cost'].tolist()}")

    print("\n── Totals ──")
    for label, key in [
        ("Prediction", "prediction"), ("Heuristic", "heuristic"),
        ("Baseline",   "baseline"),   ("Always-on", "always_on"),
    ]:
        print(f"  {label:<12} ${stats[f'{key}_total_cost_$']:.4f}")

    print("\n── Averages / Std dev / Median (per day) ──")
    for label, key in [
        ("Prediction", "prediction"), ("Heuristic", "heuristic"),
        ("Baseline",   "baseline"),   ("Always-on", "always_on"),
    ]:
        cv = stats[f"{key}_cv_daily_cost_%"]
        cv_str = f"{cv:.1f}%" if cv == cv else "0.0% (constant)"
        print(
            f"  {label:<12}  avg=${stats[f'{key}_avg_daily_cost_$']:.4f}"
            f"  std=${stats[f'{key}_std_daily_cost_$']:.4f}"
            f"  median=${stats[f'{key}_median_daily_cost_$']:.4f}"
            f"  CV={cv_str}"
        )

    print("\n── Min / max days ──")
    for label, key in [("Prediction", "prediction"), ("Heuristic", "heuristic"), ("Baseline", "baseline")]:
        print(
            f"  {label:<12}  min=${stats[f'{key}_min_cost_$']:.4f} on {stats[f'{key}_min_cost_date']}"
            f"   max=${stats[f'{key}_max_cost_$']:.4f} on {stats[f'{key}_max_cost_date']}"
        )
    print(f"  {'Always-on':<12}  ${stats['always_on_avg_daily_cost_$']:.4f}/day (constant)")

    print("\n── Days each approach was cheapest ──")
    print(f"  Prediction: {stats['days_prediction_was_cheapest']} / {n} days")
    print(f"  Heuristic:  {stats['days_heuristic_was_cheapest']} / {n} days")
    print(f"  Baseline:   {stats['days_baseline_was_cheapest']} / {n} days")
    print(f"  Always-on:  {stats['days_always_on_was_cheapest']} / {n} days")

    print("\n── Savings comparisons (total period) ──")
    saving_pairs = [
        ("Baseline vs Heuristic",    "baseline_vs_heuristic"),
        ("Baseline vs Prediction",   "baseline_vs_prediction"),
        ("Baseline vs Always-on",    "baseline_vs_always_on"),
        ("Prediction vs Heuristic",  "prediction_vs_heuristic"),
        ("Prediction vs Always-on",  "prediction_vs_always_on"),
        ("Heuristic vs Always-on",   "heuristic_vs_always_on"),
    ]
    for label, key in saving_pairs:
        s  = stats[f"{key}_total_savings_$"]
        sp = stats[f"{key}_total_savings_%"]
        sd = stats[f"{key}_avg_daily_savings_$"]
        direction = "saves" if s >= 0 else "costs extra"
        print(f"  {label:<28} {direction} ${abs(s):.4f} ({abs(sp):.2f}%)  = ${abs(sd):.4f}/day")

    cheapest = min(
        [("Prediction", stats["prediction_total_cost_$"]),
         ("Heuristic",  stats["heuristic_total_cost_$"]),
         ("Baseline",   stats["baseline_total_cost_$"]),
         ("Always-on",  stats["always_on_total_cost_$"])],
        key=lambda kv: kv[1],
    )
    print(f"\n  Lowest total cost: {cheapest[0]} (${cheapest[1]:.4f})")


def _make_costs_plots(df: pd.DataFrame, output_dir: Path) -> None:
    # 1 — Cumulative cost over time
    plt.figure(figsize=(10, 6))
    for col, label in [
        ("prediction_cumulative_cost", "Prediction"),
        ("heuristic_cumulative_cost",  "Heuristic"),
        ("baseline_cumulative_cost",   "Baseline"),
        ("always_on_cumulative_cost",  "Always-on"),
    ]:
        ls = "--" if label == "Always-on" else "-"
        plt.plot(df["date"], df[col], marker="o", linestyle=ls, label=label)
    plt.xlabel("Date"); plt.ylabel("Cumulative electricity cost ($)")
    plt.title("Cumulative electricity cost over selected period")
    plt.xticks(rotation=45); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(output_dir / "cumulative_costs.png", dpi=200); plt.close()

    # 2 — Total cost bar chart
    totals = {
        "Prediction": float(df["prediction_cost"].sum()),
        "Heuristic":  float(df["heuristic_cost"].sum()),
        "Baseline":   float(df["baseline_cost"].sum()),
        "Always-on":  float(df["always_on_cost"].sum()),
    }
    plt.figure(figsize=(9, 6))
    bars = plt.bar(list(totals.keys()), list(totals.values()),
                   color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    plt.ylabel("Total electricity cost ($)"); plt.title("Final total cost by approach")
    plt.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, totals.values()):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"${v:.3f}", ha="center", va="bottom")
    plt.tight_layout(); plt.savefig(output_dir / "total_period_costs.png", dpi=200); plt.close()

    # 3 — Average daily cost bar chart with std-dev error bars
    n = len(df)
    labels_keys = [("Prediction", "prediction"), ("Heuristic", "heuristic"),
                   ("Baseline",   "baseline"),   ("Always-on", "always_on")]
    avgs = {lbl: float(df[f"{key}_cost"].mean()) for lbl, key in labels_keys}
    stds = {
        lbl: float(df[f"{key}_cost"].std(ddof=1)) if n > 1 and key != "always_on" else 0.0
        for lbl, key in labels_keys
    }
    plt.figure(figsize=(9, 6))
    bars = plt.bar(
        list(avgs.keys()), list(avgs.values()),
        yerr=list(stds.values()), capsize=6,
        color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"],
        error_kw={"elinewidth": 1.5, "ecolor": "black"},
    )
    plt.ylabel("Average daily electricity cost ($)")
    plt.title("Average daily cost by approach (±1 std dev)")
    plt.grid(True, axis="y", alpha=0.3)
    for bar, avg, std in zip(bars, avgs.values(), stds.values()):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.0001,
                 f"${avg:.4f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout(); plt.savefig(output_dir / "average_daily_costs.png", dpi=200); plt.close()

    # 4 — Cumulative savings % over time vs always-on and between approaches
    plt.figure(figsize=(10, 6))
    for col, label in [
        ("baseline_vs_heuristic_cumulative_savings_%",   "Baseline vs Heuristic"),
        ("baseline_vs_prediction_cumulative_savings_%",  "Baseline vs Prediction"),
        ("baseline_vs_always_on_cumulative_savings_%",   "Baseline vs Always-on"),
        ("prediction_vs_heuristic_cumulative_savings_%", "Prediction vs Heuristic"),
        ("prediction_vs_always_on_cumulative_savings_%", "Prediction vs Always-on"),
        ("heuristic_vs_always_on_cumulative_savings_%",  "Heuristic vs Always-on"),
    ]:
        plt.plot(df["date"], df[col], marker="o", label=label)
    plt.xlabel("Date"); plt.ylabel("Cumulative savings (%)")
    plt.title("Efficiency / savings comparisons over selected period")
    plt.xticks(rotation=45); plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(output_dir / "savings_comparison_over_period.png", dpi=200); plt.close()


def run_costs_analysis(args: argparse.Namespace) -> tuple[pd.DataFrame, Path]:
    """Run Part 1 analysis. Returns (filtered_df, output_dir) for combined use."""
    base_dir, start_date, end_date, csv_name = _resolve_costs_settings(args)

    all_costs = _collect_costs(base_dir=base_dir, csv_name=csv_name)
    filtered  = _filter_period(all_costs, start_date, end_date)
    filtered  = _add_cumulative_columns(filtered)

    output_dir = base_dir / "cost_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    filtered.to_csv(output_dir / "cost_summary_filtered.csv", index=False)

    stats = _compute_period_statistics(filtered)
    pd.DataFrame([stats]).to_csv(output_dir / "period_statistics.csv", index=False)

    _make_costs_plots(filtered, output_dir)
    _print_costs_summary(filtered)

    print("\n── Active settings (Part 1) ──")
    print(f"  Base directory: {base_dir}")
    print(f"  Start date:     {start_date}")
    print(f"  End date:       {end_date}")
    print(f"  CSV filename:   {csv_name}")

    print("\n── Saved files (Part 1) ──")
    print(f"  Per-day summary CSV:     {output_dir / 'cost_summary_filtered.csv'}")
    print(f"  Period statistics CSV:   {output_dir / 'period_statistics.csv'}")
    print(f"  Cumulative cost plot:    {output_dir / 'cumulative_costs.png'}")
    print(f"  Total cost plot:         {output_dir / 'total_period_costs.png'}")
    print(f"  Average daily cost plot: {output_dir / 'average_daily_costs.png'}")
    print(f"  Savings plot:            {output_dir / 'savings_comparison_over_period.png'}")

    return filtered, output_dir


# ══════════════════════════════════════════════════════════════════
#  PART 2 — Peak / LED PPFD analysis functions
# ══════════════════════════════════════════════════════════════════

def _discover_peak_date_folders(base_dir: Path, folder_suffix: str) -> List[Tuple[pd.Timestamp, Path]]:
    base_dir = Path(base_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Base directory does not exist: {base_dir}")

    dated: List[Tuple[pd.Timestamp, Path]] = []
    for item in base_dir.iterdir():
        if not item.is_dir():
            continue
        if folder_suffix and not item.name.endswith(folder_suffix):
            continue
        match = _DATE_PREFIX_RE.match(item.name)
        if not match:
            continue
        day = pd.to_datetime(match.group(1), format="%Y-%m-%d", errors="coerce")
        if pd.isna(day):
            continue
        dated.append((day.normalize(), item))

    dated.sort(key=lambda x: x[0])
    return dated


def _in_period(day: pd.Timestamp, start: Optional[str], end: Optional[str]) -> bool:
    if start and day < pd.to_datetime(start).normalize():
        return False
    if end and day > pd.to_datetime(end).normalize():
        return False
    return True


def _read_csv_cached(path: Path, cache: Dict[Path, pd.DataFrame]) -> pd.DataFrame:
    path = Path(path).resolve()
    if path not in cache:
        cache[path] = pd.read_csv(path)
    return cache[path]


def _extract_scalar(df: pd.DataFrame, column: str, source: Path) -> float:
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in {source}")
    series = pd.to_numeric(df[column], errors="coerce").dropna()
    if series.empty:
        raise ValueError(f"Column '{column}' in {source} has no numeric value")
    return float(series.iloc[0])


def _find_log_csv(
    folder: Path,
    daily_summary_df: Optional[pd.DataFrame],
    prefer_from_summary: bool,
    glob_pattern: str,
) -> Path:
    folder = Path(folder)
    if prefer_from_summary and daily_summary_df is not None and "log_csv" in daily_summary_df.columns:
        raw = daily_summary_df["log_csv"].dropna()
        if not raw.empty:
            raw_value = str(raw.iloc[0]).strip()
            if raw_value:
                candidate = Path(raw_value)
                if candidate.exists():
                    return candidate
                candidate_local = folder / candidate.name
                if candidate_local.exists():
                    return candidate_local

    matches = sorted(folder.glob(glob_pattern))
    if not matches:
        raise FileNotFoundError(f"No log CSV found in {folder} using pattern '{glob_pattern}'")
    if len(matches) > 1:
        print(f"Warning: multiple log CSVs in {folder}. Using: {matches[0].name}")
    return matches[0]


def _collect_peak_metrics() -> pd.DataFrame:
    csv_cache: Dict[Path, pd.DataFrame] = {}
    rows: List[Dict] = []

    for approach_name, cfg in PEAK_APPROACHES.items():
        base_dir       = Path(cfg["base_dir"])
        folder_suffix  = str(cfg.get("folder_suffix", PEAK_DATE_FOLDER_SUFFIX))
        summary_csv    = str(cfg.get("daily_summary_csv", PEAK_DAILY_SUMMARY_CSV))
        cost_col       = str(cfg["cost_column"])
        ppfd_col       = str(cfg["max_ppfd_column"])

        for day, folder in _discover_peak_date_folders(base_dir, folder_suffix):
            if not _in_period(day, PEAK_START_DATE, PEAK_END_DATE):
                continue

            summary_path = folder / summary_csv
            if not summary_path.exists():
                print(f"Warning: missing {summary_csv} in {folder}")
                continue

            try:
                summary_df  = _read_csv_cached(summary_path, csv_cache)
                cost_value  = _extract_scalar(summary_df, cost_col, summary_path)
                log_path    = _find_log_csv(
                    folder, summary_df,
                    PEAK_PREFER_LOG_PATH_FROM_DAILY_SUMMARY,
                    PEAK_LOG_CSV_GLOB_PATTERN,
                )
                log_df      = _read_csv_cached(log_path, csv_cache)
                if ppfd_col not in log_df.columns:
                    raise KeyError(f"Column '{ppfd_col}' not found in {log_path}")
                max_ppfd = float(pd.to_numeric(log_df[ppfd_col], errors="coerce").max())
                rows.append({
                    "date": day, "approach": approach_name,
                    "cost": cost_value, "max_led_ppfd": max_ppfd,
                    "folder": str(folder),
                    "daily_summary_file": str(summary_path),
                    "log_file": str(log_path),
                })
            except Exception as exc:
                print(f"Warning: failed on {folder} for {approach_name}: {exc}")

    if not rows:
        raise RuntimeError("No peak daily metrics were collected. Check the config and file names.")

    return pd.DataFrame(rows).sort_values(["date", "approach"]).reset_index(drop=True)


def _make_cost_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics_df.pivot_table(index="date", columns="approach", values="cost", aggfunc="first")
        .sort_index()
    )


def _make_max_ppfd_table(metrics_df: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics_df.pivot_table(index="date", columns="approach", values="max_led_ppfd", aggfunc="first")
        .sort_index()
    )


def _compute_cost_summary(cost_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "total_cost":        cost_df.sum(skipna=True),
        "average_daily_cost": cost_df.mean(skipna=True),
        "num_days":          cost_df.count(),
    }).sort_values("total_cost")


def _print_efficiency_comparisons(cost_summary_df: pd.DataFrame) -> None:
    print("\n=== Efficiency / savings comparisons ===")
    for left, right in PEAK_COMPARISON_PAIRS:
        if left not in cost_summary_df.index or right not in cost_summary_df.index:
            print(f"Skipping ({left} vs {right}): one approach is missing.")
            continue
        left_total  = float(cost_summary_df.loc[left,  "total_cost"])
        right_total = float(cost_summary_df.loc[right, "total_cost"])
        delta = right_total - left_total
        pct   = (delta / right_total * 100.0) if right_total else float("nan")
        if delta > 0:
            print(f"  {left} vs {right}: {left} saves ${delta:.4f} ({pct:.2f}%) vs {right}")
        elif delta < 0:
            print(f"  {left} vs {right}: {left} costs ${-delta:.4f} ({-pct:.2f}%) more than {right}")
        else:
            print(f"  {left} vs {right}: same total cost")


def _compute_reduction_table(
    max_ppfd_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    baseline: str,
    compare: str,
) -> pd.DataFrame:
    for label, df_check, col in [
        ("PPFD baseline", max_ppfd_df, baseline),
        ("PPFD compare",  max_ppfd_df, compare),
        ("cost baseline", cost_df, baseline),
        ("cost compare",  cost_df, compare),
    ]:
        if col not in df_check.columns:
            raise KeyError(f"{label} '{col}' not found in table")

    reduction_abs          = max_ppfd_df[baseline] - max_ppfd_df[compare]
    reduction_pct          = 100.0 * reduction_abs / max_ppfd_df[baseline].replace(0, pd.NA)
    cumulative_reduction   = reduction_abs.fillna(0).cumsum()
    increased_cost         = cost_df[compare] - cost_df[baseline]
    increased_cost_pct     = 100.0 * increased_cost / cost_df[baseline].replace(0, pd.NA)
    cumulative_cost_inc    = increased_cost.fillna(0).cumsum()

    return pd.DataFrame({
        "baseline_max_ppfd":        max_ppfd_df[baseline],
        "compare_max_ppfd":         max_ppfd_df[compare],
        "reduction_abs":            reduction_abs,
        "reduction_pct":            reduction_pct,
        "cumulative_reduction_abs": cumulative_reduction,
        "baseline_cost":            cost_df[baseline],
        "compare_cost":             cost_df[compare],
        "increased_cost":           increased_cost,
        "increased_cost_pct":       increased_cost_pct,
        "cumulative_increased_cost": cumulative_cost_inc,
    })


def _save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True)


def _peak_savefig(path: Path) -> None:
    if PEAK_SAVE_PLOTS:
        plt.savefig(path, dpi=PEAK_FIG_DPI)
    if PEAK_SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def _plot_peak_cumulative_cost(cost_df: pd.DataFrame, output_dir: Path) -> None:
    cum = cost_df.fillna(0).cumsum()
    plt.figure(figsize=(10, 5))
    for col in cum.columns:
        plt.plot(cum.index, cum[col], marker="o", label=col)
    plt.title("Cumulative LED Cost Over Period"); plt.xlabel("Date"); plt.ylabel("Cumulative Cost [$]")
    plt.xticks(rotation=45); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    _peak_savefig(output_dir / "cumulative_cost_over_period.png")


def _plot_peak_final_total(cost_summary_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(8, 5))
    plt.bar(cost_summary_df.index, cost_summary_df["total_cost"])
    plt.title("Final Total LED Cost Over Period"); plt.xlabel("Approach"); plt.ylabel("Total Cost [$]")
    plt.xticks(rotation=20); plt.grid(True, axis="y", alpha=0.3); plt.tight_layout()
    _peak_savefig(output_dir / "final_total_cost_over_period.png")


def _plot_peak_daily_max_ppfd(max_ppfd_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    for col in max_ppfd_df.columns:
        plt.plot(max_ppfd_df.index, max_ppfd_df[col], marker="o", label=col)
    plt.title("Daily Max LED PPFD"); plt.xlabel("Date"); plt.ylabel("Max LED PPFD")
    plt.xticks(rotation=45); plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    _peak_savefig(output_dir / "daily_max_led_ppfd.png")


def _plot_peak_reduction(reduction_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(reduction_df.index, reduction_df["reduction_abs"], marker="o")
    plt.axhline(0, linewidth=1)
    plt.title(f"Daily Max LED PPFD Reduction: {PEAK_REDUCTION_COMPARE} vs {PEAK_REDUCTION_BASELINE}")
    plt.xlabel("Date"); plt.ylabel(f"Reduction ({PEAK_REDUCTION_BASELINE} − {PEAK_REDUCTION_COMPARE})")
    plt.xticks(rotation=45); plt.grid(True, alpha=0.3); plt.tight_layout()
    _peak_savefig(output_dir / "daily_max_led_ppfd_reduction.png")


def _plot_peak_reduction_pct(reduction_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(reduction_df.index, reduction_df["reduction_pct"], marker="o")
    plt.axhline(0, linewidth=1)
    plt.title(f"Daily % Max LED PPFD Reduction: {PEAK_REDUCTION_COMPARE} vs {PEAK_REDUCTION_BASELINE}")
    plt.xlabel("Date"); plt.ylabel("% reduction"); plt.xticks(rotation=45); plt.grid(True, alpha=0.3); plt.tight_layout()
    _peak_savefig(output_dir / "daily_max_led_ppfd_reduction_percent.png")


def _plot_peak_cumulative_reduction(reduction_df: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(reduction_df.index, reduction_df["cumulative_reduction_abs"], marker="o")
    plt.axhline(0, linewidth=1)
    plt.title(f"Cumulative Max LED PPFD Reduction: {PEAK_REDUCTION_COMPARE} vs {PEAK_REDUCTION_BASELINE}")
    plt.xlabel("Date"); plt.ylabel("Cumulative reduction"); plt.xticks(rotation=45); plt.grid(True, alpha=0.3); plt.tight_layout()
    _peak_savefig(output_dir / "cumulative_max_led_ppfd_reduction.png")


def _plot_peak_cost_vs_reduction(reduction_df: pd.DataFrame, output_dir: Path) -> None:
    td = reduction_df[["increased_cost", "reduction_abs"]].dropna()
    plt.figure(figsize=(8, 6))
    plt.scatter(td["increased_cost"], td["reduction_abs"])
    for day, row in td.iterrows():
        plt.annotate(day.strftime("%m-%d"), (row["increased_cost"], row["reduction_abs"]), fontsize=8)
    plt.axhline(0, linewidth=1); plt.axvline(0, linewidth=1)
    plt.title(f"Increased Cost vs Max LED PPFD Reduction: {PEAK_REDUCTION_COMPARE} vs {PEAK_REDUCTION_BASELINE}")
    plt.xlabel(f"Increased cost [$] ({PEAK_REDUCTION_COMPARE} − {PEAK_REDUCTION_BASELINE})")
    plt.ylabel(f"Max PPFD reduction ({PEAK_REDUCTION_BASELINE} − {PEAK_REDUCTION_COMPARE})")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    _peak_savefig(output_dir / "increased_cost_vs_max_led_ppfd_reduction.png")


def _print_reduction_summary(reduction_df: pd.DataFrame) -> None:
    baseline, compare = PEAK_REDUCTION_BASELINE, PEAK_REDUCTION_COMPARE
    valid_pct      = pd.to_numeric(reduction_df["reduction_pct"],      errors="coerce").dropna()
    valid_cost_pct = pd.to_numeric(reduction_df["increased_cost_pct"], errors="coerce").dropna()
    valid_abs      = pd.to_numeric(reduction_df["reduction_abs"],      errors="coerce").dropna()

    total_abs    = float(pd.to_numeric(reduction_df["reduction_abs"], errors="coerce").fillna(0).sum())
    avg_abs      = float(valid_abs.mean())      if not valid_abs.empty      else float("nan")
    max_abs      = float(valid_abs.max())       if not valid_abs.empty      else float("nan")
    avg_pct      = float(valid_pct.mean())      if not valid_pct.empty      else float("nan")
    avg_cost_pct = float(valid_cost_pct.mean()) if not valid_cost_pct.empty else float("nan")

    print("\n=== Max LED PPFD reduction summary ===")
    print(f"  Baseline: {baseline}   Compare: {compare}")
    print(f"  Total absolute reduction over period:   {total_abs:.4f}")
    print(f"  Average daily absolute reduction:       {avg_abs:.4f}" if pd.notna(avg_abs) else "  Average daily absolute reduction: n/a")
    print(f"  Maximum single-day absolute reduction:  {max_abs:.4f}" if pd.notna(max_abs) else "  Maximum single-day reduction: n/a")
    print(f"  Average daily percent reduction:        {avg_pct:.2f}%" if pd.notna(avg_pct) else "  Average daily percent reduction: n/a")
    print(f"  Average daily cost increase:            {avg_cost_pct:.2f}%" if pd.notna(avg_cost_pct) else "  Average daily cost increase: n/a")


def run_peak_analysis() -> tuple[pd.DataFrame, Path]:
    """Run Part 2 analysis. Returns (cost_df, output_dir) for combined use.

    cost_df is date-indexed with one column per alpha approach.
    """
    PEAK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df      = _collect_peak_metrics()
    cost_df         = _make_cost_table(metrics_df)
    max_ppfd_df     = _make_max_ppfd_table(metrics_df)
    cost_summary_df = _compute_cost_summary(cost_df)
    reduction_df    = _compute_reduction_table(
        max_ppfd_df, cost_df, PEAK_REDUCTION_BASELINE, PEAK_REDUCTION_COMPARE
    )

    _save_table(metrics_df.set_index(["date", "approach"]), PEAK_OUTPUT_DIR / "daily_metrics_tidy.csv")
    _save_table(cost_df,         PEAK_OUTPUT_DIR / "daily_costs_by_approach.csv")
    _save_table(max_ppfd_df,     PEAK_OUTPUT_DIR / "daily_max_led_ppfd_by_approach.csv")
    _save_table(cost_summary_df, PEAK_OUTPUT_DIR / "cost_summary_over_period.csv")
    _save_table(reduction_df,    PEAK_OUTPUT_DIR / "daily_max_led_ppfd_reduction.csv")

    print("\n=== PART 2: Peak / LED PPFD analysis ===")
    print("\n── Cost summary over period ──")
    print(cost_summary_df.to_string(float_format=lambda x: f"{x:.4f}"))
    _print_efficiency_comparisons(cost_summary_df)
    _print_reduction_summary(reduction_df)

    _plot_peak_cumulative_cost(cost_df, PEAK_OUTPUT_DIR)
    _plot_peak_final_total(cost_summary_df, PEAK_OUTPUT_DIR)
    _plot_peak_daily_max_ppfd(max_ppfd_df, PEAK_OUTPUT_DIR)
    _plot_peak_reduction(reduction_df, PEAK_OUTPUT_DIR)
    _plot_peak_reduction_pct(reduction_df, PEAK_OUTPUT_DIR)
    _plot_peak_cumulative_reduction(reduction_df, PEAK_OUTPUT_DIR)
    _plot_peak_cost_vs_reduction(reduction_df, PEAK_OUTPUT_DIR)

    print(f"\n── Saved files (Part 2) ──")
    print(f"  Output directory: {PEAK_OUTPUT_DIR}")

    return cost_df, PEAK_OUTPUT_DIR


# ══════════════════════════════════════════════════════════════════
#  COMBINED — all experiments in one plot and one CSV
# ══════════════════════════════════════════════════════════════════

# Display label and column-name mapping for every series.
# Edit the labels here if you want different names in plots/CSV.
_COMBINED_SERIES = [
    # (display_label,   column_in_combined_df,   line_style)
    ("Prediction",      "prediction_cost",        "-"),
    ("Heuristic",       "heuristic_cost",         "-"),
    ("Baseline",        "baseline_cost",          "-"),
    ("Always-on",       "always_on_cost",         "--"),
    ("Peak alpha=0",    "peak_alpha0_cost",        "-"),
    ("Peak alpha=0.2",  "peak_alpha02_cost",       "-"),
]

# Consistent colours so the same series always gets the same colour
_SERIES_COLORS = {
    "Prediction":     "#4C72B0",
    "Heuristic":      "#DD8452",
    "Baseline":       "#55A868",
    "Always-on":      "#C44E52",
    "Peak alpha=0":   "#8172B2",
    "Peak alpha=0.2": "#937860",
}


def _build_combined_df(
    costs_df: pd.DataFrame,
    peak_cost_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge Part-1 and Part-2 costs into a single date-indexed DataFrame.

    costs_df    — filtered Part-1 df, has a 'date' column
    peak_cost_df — Part-2 pivot table indexed by date, columns = alpha labels
    """
    # Part-1 side: keep only the raw cost columns + date
    p1 = costs_df[["date", "prediction_cost", "heuristic_cost",
                   "baseline_cost", "always_on_cost"]].copy()
    p1 = p1.set_index("date")

    # Part-2 side: rename columns to safe identifiers
    rename = {}
    for col in peak_cost_df.columns:
        safe = "peak_" + re.sub(r"[^a-zA-Z0-9]", "", str(col)) + "_cost"
        rename[col] = safe
    p2 = peak_cost_df.rename(columns=rename)

    # Outer join so dates present in only one source still appear (as NaN)
    combined = p1.join(p2, how="outer").sort_index()
    combined.index.name = "date"
    return combined


def _run_combined_comparison(
    costs_df: pd.DataFrame,
    peak_cost_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Produce combined CSV and plots with all experiments together."""
    output_dir.mkdir(parents=True, exist_ok=True)

    combined = _build_combined_df(costs_df, peak_cost_df)

    # ── 1. Save combined daily CSV ────────────────────────────────
    csv_path = output_dir / "all_costs_daily.csv"
    combined.to_csv(csv_path)

    # ── Build per-series display info for only columns that exist ──
    active_series = [
        (label, col, ls)
        for label, col, ls in _COMBINED_SERIES
        if col in combined.columns
    ]

    # ── 2. Cumulative cost plot ───────────────────────────────────
    plt.figure(figsize=(12, 6))
    for label, col, ls in active_series:
        s = combined[col].dropna()
        if s.empty:
            continue
        cum = s.cumsum()
        plt.plot(cum.index, cum.values, marker="o", markersize=4,
                 linestyle=ls, label=label, color=_SERIES_COLORS.get(label))
    plt.xlabel("Date")
    plt.ylabel("Cumulative cost ($)")
    plt.title("All experiments — cumulative cost")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "all_costs_cumulative.png", dpi=200)
    plt.close()

    # ── 3. Total cost bar chart ───────────────────────────────────
    totals = {
        label: float(combined[col].sum(skipna=True))
        for label, col, _ in active_series
        if col in combined.columns
    }
    colors = [_SERIES_COLORS.get(lbl, "#888888") for lbl in totals]
    plt.figure(figsize=(11, 6))
    bars = plt.bar(list(totals.keys()), list(totals.values()), color=colors)
    plt.ylabel("Total cost ($)")
    plt.title("All experiments — total cost over period")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, totals.values()):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"${v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "all_costs_total_bar.png", dpi=200)
    plt.close()

    # ── 4. Average daily cost bar chart with std-dev error bars ───
    avgs, stds = {}, {}
    for label, col, _ in active_series:
        s = combined[col].dropna()
        avgs[label] = float(s.mean()) if not s.empty else 0.0
        stds[label] = float(s.std(ddof=1)) if len(s) > 1 else 0.0
    # Always-on is constant — zero std by definition
    if "Always-on" in stds:
        stds["Always-on"] = 0.0

    colors = [_SERIES_COLORS.get(lbl, "#888888") for lbl in avgs]
    plt.figure(figsize=(11, 6))
    bars = plt.bar(
        list(avgs.keys()), list(avgs.values()),
        yerr=list(stds.values()), capsize=5,
        color=colors, error_kw={"elinewidth": 1.5, "ecolor": "black"},
    )
    plt.ylabel("Average daily cost ($)")
    plt.title("All experiments — average daily cost (±1 std dev)")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, axis="y", alpha=0.3)
    for bar, avg, std in zip(bars, avgs.values(), stds.values()):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + std + 0.0001,
                 f"${avg:.4f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "all_costs_avg_daily_bar.png", dpi=200)
    plt.close()

    # ── 5. Daily cost line chart (raw, not cumulative) ────────────
    plt.figure(figsize=(12, 6))
    for label, col, ls in active_series:
        s = combined[col].dropna()
        if s.empty:
            continue
        plt.plot(s.index, s.values, marker="o", markersize=4,
                 linestyle=ls, label=label, color=_SERIES_COLORS.get(label))
    plt.xlabel("Date")
    plt.ylabel("Daily cost ($)")
    plt.title("All experiments — daily cost")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output_dir / "all_costs_daily_line.png", dpi=200)
    plt.close()

    # ── Terminal summary ──────────────────────────────────────────
    print("\n=== COMBINED: all experiments ===")
    print(f"  {'Series':<18}  {'Total $':>10}  {'Avg $/day':>10}  {'Std $/day':>10}  {'Days':>5}")
    print("  " + "-" * 62)
    for label, col, _ in active_series:
        s = combined[col].dropna()
        if s.empty:
            print(f"  {label:<18}  {'n/a':>10}")
            continue
        n   = len(s)
        tot = s.sum()
        avg = s.mean()
        std = s.std(ddof=1) if n > 1 else 0.0
        print(f"  {label:<18}  ${tot:>9.4f}  ${avg:>9.4f}  ${std:>9.4f}  {n:>5}")

    print("\n── Saved combined files ──")
    print(f"  Daily CSV:              {csv_path}")
    print(f"  Cumulative cost plot:   {output_dir / 'all_costs_cumulative.png'}")
    print(f"  Total cost bar chart:   {output_dir / 'all_costs_total_bar.png'}")
    print(f"  Avg daily bar chart:    {output_dir / 'all_costs_avg_daily_bar.png'}")
    print(f"  Daily line chart:       {output_dir / 'all_costs_daily_line.png'}")


# ══════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    args = _parse_args()

    print("\n" + "═" * 60)
    print("  Running Part 1 — Cost analysis")
    print("═" * 60)
    costs_df, costs_output_dir = run_costs_analysis(args)

    print("\n" + "═" * 60)
    print("  Running Part 2 — Peak / LED PPFD analysis")
    print("═" * 60)
    peak_cost_df, _ = run_peak_analysis()

    print("\n" + "═" * 60)
    print("  Running Combined — all experiments together")
    print("═" * 60)
    _run_combined_comparison(costs_df, peak_cost_df, costs_output_dir / "combined")


if __name__ == "__main__":
    main()
