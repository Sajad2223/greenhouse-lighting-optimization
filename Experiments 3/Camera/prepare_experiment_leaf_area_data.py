#!/usr/bin/env python3
"""Prepare greenhouse lettuce leaf-area data for experiment analysis.

This script reads pot-level leaf-area measurements, assigns replicate and
treatment metadata from camera/date, cleans each pot time series transparently,
and writes analysis-ready long and summary CSV files.

Treatment maps, replicate date ranges, and default cleaning thresholds are kept
near the top of the file so they are easy to edit.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SQ_IN_TO_SQ_CM = 6.4516
POT_DIAMETER_INCHES = 4.0


# ---------------------------------------------------------------------------
# Editable experiment setup
# ---------------------------------------------------------------------------

REPLICATE_RANGES: dict[int, tuple[str, str]] = {
    1: ("2026-02-20", "2026-03-19"),
    2: ("2026-03-20", "2026-04-15"),
}

TREATMENT_MAPS: dict[int, list[dict[str, Any]]] = {
    1: [
        {"treatment_order": 1, "experiment": "Always on", "cameras": [1, 2]},
        {"treatment_order": 2, "experiment": "Peak start at 4:30 AM", "cameras": [3, 4]},
        {"treatment_order": 3, "experiment": "Prediction based", "cameras": [5, 6]},
        {"treatment_order": 4, "experiment": "Peak start at 11:00 AM", "cameras": [7, 8]},
        {"treatment_order": 5, "experiment": "Heuristic based", "cameras": [9, 10]},
        {"treatment_order": 6, "experiment": "Always off", "cameras": [11, 12]},
    ],
    2: [
        {"treatment_order": 1, "experiment": "Always off", "cameras": [1, 2]},
        {"treatment_order": 2, "experiment": "Peak start at 11:00 AM", "cameras": [3, 4]},
        {"treatment_order": 3, "experiment": "Heuristic based", "cameras": [5, 6]},
        {"treatment_order": 4, "experiment": "Peak start at 4:30 AM", "cameras": [7, 8]},
        {"treatment_order": 5, "experiment": "Prediction based", "cameras": [9, 10]},
        {"treatment_order": 6, "experiment": "Always on", "cameras": [11, 12]},
    ],
}

CULTIVAR_CANONICAL = {
    "hydrolique": "Hydrolique",
    "rabello": "Rabello",
    "sungari": "Sungari",
}


# ---------------------------------------------------------------------------
# Editable default cleaning thresholds
# ---------------------------------------------------------------------------

DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_MAX_GAP_DAYS_FOR_INTERPOLATION = 2
DEFAULT_MAX_DAILY_RELATIVE_INCREASE = 2.5
DEFAULT_MAX_DAILY_RELATIVE_DECREASE = 0.35
DEFAULT_USE_AUTO_DETECTED_DEFAULTS = True
DEFAULT_CULTIVAR_SEQUENCE = ("Hydrolique", "Rabello", "Sungari")

MIN_POT_DIAMETER_PIXELS = 10.0
MAX_POT_DIAMETER_PIXELS = 2000.0
MIN_SCALE_PIXELS_PER_INCH = 1.0
MAX_SCALE_PIXELS_PER_INCH = 1000.0

ROLLING_MEDIAN_WINDOW_DAYS = 5
ROLLING_MAD_Z_THRESHOLD = 5.0
MIN_POINTS_FOR_OUTLIER_DETECTION = 5
MIN_ABSOLUTE_CHANGE_TO_FLAG_SQ_IN = 1.0
MAX_DAILY_ABSOLUTE_INCREASE_SQ_IN = 30.0
EARLY_PLANT_AREA_THRESHOLD_SQ_IN = 1.0

OUTPUT_POT_CSV = "cleaned_leaf_area_by_pot_replicates.csv"
OUTPUT_DAILY_SUMMARY_CSV = "cleaned_leaf_area_daily_summary.csv"
OUTPUT_CAMERA_SUMMARY_CSV = "cleaned_leaf_area_camera_summary.csv"
OUTPUT_FINAL_STATS_CSV = "final_leaf_area_for_statistics.csv"
OUTPUT_REPORT_CSV = "leaf_area_cleaning_report.csv"


CANONICAL_COLUMNS = [
    "date",
    "replicate",
    "replicate_day",
    "experiment",
    "treatment_order",
    "camera_id",
    "camera_pair",
    "pot_id",
    "lettuce_cultivar",
    "selected_image_path",
    "leaf_area_sq_in_raw",
    "leaf_area_sq_cm_raw",
    "leaf_area_sq_in_clean",
    "leaf_area_sq_cm_clean",
    "segmentation_confidence",
    "is_reliable_raw",
    "is_reliable_clean",
    "cleaning_action",
    "cleaning_reason",
]


COLUMN_ALIASES: dict[str, set[str]] = {
    "date": {
        "date",
        "capture_date",
        "image_date",
        "day",
    },
    "camera_id": {
        "camera_id",
        "camera",
        "camera_number",
        "cameraid",
        "cam",
        "cam_id",
    },
    "pot_id": {
        "pot_id",
        "pot",
        "potid",
        "plant_id",
        "plant",
    },
    "lettuce_cultivar": {
        "lettuce_cultivar",
        "lettuce_cultivar_name",
        "cultivar",
        "lettuce_cultivar",
        "lettuce_variety",
        "plant_type",
        "variety",
    },
    "selected_image_path": {
        "selected_image_path",
        "image_path",
        "selected_path",
        "selected_image",
        "file_path",
    },
    "leaf_area_sq_in": {
        "leaf_area_sq_in",
        "leaf_area_square_inches",
        "leaf_area_square_in",
        "leaf_area_sq_inches",
        "leaf_area_in2",
        "leaf_area_inches2",
        "leaf_area_squareinch",
    },
    "leaf_area_sq_cm": {
        "leaf_area_sq_cm",
        "leaf_area_square_centimeters",
        "leaf_area_square_cm",
        "leaf_area_cm2",
        "leaf_area_centimeters2",
    },
    "leaf_area_pixels": {
        "leaf_area_pixels",
        "leaf_area_pixel",
        "leaf_area_px",
        "leaf_pixels",
    },
    "segmentation_confidence": {
        "segmentation_confidence",
        "confidence",
        "mask_confidence",
        "seg_confidence",
    },
    "reliability_flag": {
        "reliability_flag",
        "reliable",
        "is_reliable",
        "quality_flag",
    },
    "reason_removed": {
        "reason_removed",
        "removal_reason",
        "reason",
        "rejection_reason",
        "cleaning_reason",
    },
    "pot_diameter_pixels": {
        "pot_diameter_pixels",
        "pot_diameter_px",
        "diameter_pixels",
        "pot_diameter",
    },
    "scale_pixels_per_inch": {
        "scale_pixels_per_inch",
        "pixels_per_inch",
        "px_per_inch",
        "scale_ppi",
    },
}


@dataclass(frozen=True)
class CleaningConfig:
    confidence_threshold: float
    max_gap_days_for_interpolation: int
    max_daily_relative_increase: float
    max_daily_relative_decrease: float
    use_auto_detected_defaults: bool
    default_cultivar_sequence: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare greenhouse lettuce leaf-area CSVs for experiment analysis."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("leaf_area_by_pot.csv"),
        help="Pot-level CSV produced by estimate_leaf_area.py. Default: leaf_area_by_pot.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for cleaned CSV outputs. Default: current directory.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help=f"Minimum segmentation confidence. Default: {DEFAULT_CONFIDENCE_THRESHOLD}.",
    )
    parser.add_argument(
        "--max-gap-days-for-interpolation",
        type=int,
        default=DEFAULT_MAX_GAP_DAYS_FOR_INTERPOLATION,
        help=(
            "Maximum consecutive missing/removed days to linearly interpolate "
            f"when bounded by valid values. Default: {DEFAULT_MAX_GAP_DAYS_FOR_INTERPOLATION}."
        ),
    )
    parser.add_argument(
        "--max-daily-relative-increase",
        type=float,
        default=DEFAULT_MAX_DAILY_RELATIVE_INCREASE,
        help=(
            "Maximum allowed one-day relative increase before a point is flagged. "
            f"Default: {DEFAULT_MAX_DAILY_RELATIVE_INCREASE}."
        ),
    )
    parser.add_argument(
        "--max-daily-relative-decrease",
        type=float,
        default=DEFAULT_MAX_DAILY_RELATIVE_DECREASE,
        help=(
            "Maximum allowed one-day relative decrease before a point is flagged. "
            f"Default: {DEFAULT_MAX_DAILY_RELATIVE_DECREASE}."
        ),
    )
    parser.add_argument(
        "--save-debug-plots",
        action="store_true",
        help="Save per-pot raw/cleaned time-series plots under debug_cleaning_plots/.",
    )
    parser.add_argument(
        "--disable-auto-detected-defaults",
        action="store_true",
        help=(
            "Do not promote auto-detected Unknown pots into default pot IDs/cultivars. "
            "By default, auto rows get stable default IDs and a Hydrolique/Rabello/Sungari cycle."
        ),
    )
    parser.add_argument(
        "--default-cultivar-sequence",
        default=",".join(DEFAULT_CULTIVAR_SEQUENCE),
        help=(
            "Comma-separated cultivar cycle used for auto-detected default pot mapping. "
            f"Default: {','.join(DEFAULT_CULTIVAR_SEQUENCE)}."
        ),
    )
    parser.add_argument(
        "--debug-plot-dir",
        type=Path,
        default=Path("debug_cleaning_plots"),
        help="Debug plot directory. Default: debug_cleaning_plots.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity. Default: INFO.",
    )
    return parser.parse_args()


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(levelname)s: %(message)s",
    )


def normalize_column_name(name: str) -> str:
    """Normalize a column name for alias matching."""

    normalized = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower())
    return normalized.strip("_")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename known input columns to canonical internal names."""

    normalized_to_original = {normalize_column_name(col): col for col in df.columns}
    rename_map: dict[str, str] = {}
    found: set[str] = set()

    for canonical, aliases in COLUMN_ALIASES.items():
        normalized_aliases = {normalize_column_name(alias) for alias in aliases}
        normalized_aliases.add(normalize_column_name(canonical))
        for alias in normalized_aliases:
            if alias in normalized_to_original:
                original = normalized_to_original[alias]
                if original not in rename_map:
                    rename_map[original] = canonical
                    found.add(canonical)
                break

    standardized = df.rename(columns=rename_map).copy()

    expected = ["date", "camera_id", "pot_id", "lettuce_cultivar", "leaf_area_sq_in"]
    for column in expected:
        if column not in standardized.columns:
            logging.warning("Expected input column missing after standardization: %s", column)

    return standardized


def parse_camera_number(value: Any) -> int | None:
    """Parse camera number from values such as 2, CAM2, or camera_02."""

    if pd.isna(value):
        return None
    text = str(value).strip()
    match = re.search(r"(\d{1,2})", text)
    if not match:
        return None
    camera = int(match.group(1))
    if 1 <= camera <= 12:
        return camera
    return None


def camera_id(camera_number: int | float | str | None) -> str:
    """Format a camera number as camera_XX."""

    if camera_number is None or pd.isna(camera_number):
        return ""
    return f"camera_{int(camera_number):02d}"


def camera_pair_label(camera_numbers: list[int]) -> str:
    """Format the two-camera treatment pair label."""

    return "-".join(camera_id(camera) for camera in sorted(camera_numbers))


def standardize_cultivar(value: Any) -> str:
    """Return canonical cultivar name when known."""

    if pd.isna(value):
        return "Unknown"
    text = str(value).strip()
    if not text:
        return "Unknown"
    key = re.sub(r"[^a-z0-9]+", "", text.lower())
    return CULTIVAR_CANONICAL.get(key, text.strip().title())


def parse_auto_pot_position(pot_id: Any) -> int | None:
    """Parse auto-detected pot position from IDs such as auto_001."""

    if pd.isna(pot_id):
        return None
    match = re.search(r"auto[_-]?(\d+)", str(pot_id).strip(), flags=re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1))


def is_unknown_cultivar(value: Any) -> bool:
    """Return True for missing or unknown cultivar labels."""

    if pd.isna(value):
        return True
    return str(value).strip().lower() in {"", "unknown", "nan", "none", "na", "n/a"}


def apply_auto_detected_defaults(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Assign default stable pot IDs and cultivars to auto-detected rows.

    The default pot ID includes replicate, camera, and auto-detected pot
    position. Cultivar assignment cycles through the configured cultivar
    sequence by pot position. This is a pragmatic default; edit the cultivar
    sequence or replace it with verified mappings when exact pot layout is
    available.
    """

    df = df.copy()
    df["default_auto_mapping_applied"] = False
    df["default_auto_pot_position"] = np.nan
    if not config.use_auto_detected_defaults:
        return df

    sequence = tuple(config.default_cultivar_sequence) or DEFAULT_CULTIVAR_SEQUENCE
    valid_sequence = tuple(CULTIVAR_CANONICAL.get(cultivar.lower(), cultivar) for cultivar in sequence)

    auto_position = df["pot_id"].apply(parse_auto_pot_position)
    auto_mask = auto_position.notna()
    if not auto_mask.any():
        return df

    df.loc[auto_mask, "default_auto_mapping_applied"] = True
    df.loc[auto_mask, "default_auto_pot_position"] = auto_position[auto_mask].astype(int)

    for row_index in df[auto_mask].index:
        replicate = df.at[row_index, "replicate"]
        camera_number = df.at[row_index, "camera_number"]
        position = int(df.at[row_index, "default_auto_pot_position"])
        if pd.isna(replicate) or pd.isna(camera_number):
            continue
        df.at[row_index, "pot_id"] = f"R{int(replicate):02d}_C{int(camera_number):02d}_P{position:03d}"
        if is_unknown_cultivar(df.at[row_index, "lettuce_cultivar"]):
            df.at[row_index, "lettuce_cultivar"] = valid_sequence[(position - 1) % len(valid_sequence)]

    logging.info(
        "Applied default pot IDs/cultivars to %s auto-detected rows.",
        int(auto_mask.sum()),
    )
    return df


def append_reason(existing: Any, reason: str) -> str:
    """Append a semicolon-separated cleaning reason."""

    if reason == "":
        return "" if pd.isna(existing) else str(existing)
    if existing is None or pd.isna(existing) or str(existing).strip() == "":
        return reason
    existing_text = str(existing)
    parts = [part.strip() for part in existing_text.split(";") if part.strip()]
    if reason not in parts:
        parts.append(reason)
    return "; ".join(parts)


def split_reason_text(value: Any) -> set[str]:
    """Split semicolon-separated reason text into normalized reason tokens."""

    if value is None or pd.isna(value):
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def auto_default_reason_only(reason_removed: Any) -> bool:
    """Return True when previous unreliability only came from missing mapping metadata."""

    reasons = split_reason_text(reason_removed)
    if not reasons:
        return False
    allowed = {"cultivar_not_configured", "pot_mapping_auto_detected"}
    return reasons.issubset(allowed)


def previous_reliability_is_ok(
    value: Any,
    reason_removed: Any = "",
    default_auto_mapping_applied: bool = False,
) -> bool:
    """Interpret reliability flags from the previous script."""

    if pd.isna(value):
        return True
    text = str(value).strip().lower()
    if text in {"", "true", "yes", "y", "1", "reliable", "ok", "pass", "passed"}:
        return True
    if text in {"false", "no", "n", "0", "unreliable", "bad", "fail", "failed", "removed"}:
        if default_auto_mapping_applied and auto_default_reason_only(reason_removed):
            return True
        return False
    return "unreliable" not in text and "fail" not in text and "remove" not in text


def build_replicate_lookup() -> dict[int, dict[int, dict[str, Any]]]:
    """Build replicate -> camera -> treatment metadata lookup."""

    lookup: dict[int, dict[int, dict[str, Any]]] = {}
    for replicate, treatments in TREATMENT_MAPS.items():
        lookup[replicate] = {}
        for treatment in treatments:
            cameras = [int(camera) for camera in treatment["cameras"]]
            pair = camera_pair_label(cameras)
            for camera in cameras:
                lookup[replicate][camera] = {
                    "experiment": treatment["experiment"],
                    "treatment_order": int(treatment["treatment_order"]),
                    "camera_pair": pair,
                }
    return lookup


def assign_replicate_for_date(value: pd.Timestamp) -> tuple[int | None, int | None]:
    """Assign replicate number and replicate day from date."""

    if pd.isna(value):
        return None, None
    for replicate, (start_text, end_text) in REPLICATE_RANGES.items():
        start = pd.Timestamp(start_text)
        end = pd.Timestamp(end_text)
        if start <= value <= end:
            return replicate, int((value - start).days) + 1
    return None, None


def standardize_input_data(df: pd.DataFrame, config: CleaningConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse dates, cameras, cultivars, leaf-area columns, and treatment metadata."""

    original_rows = len(df)
    df = standardize_columns(df)

    if "date" not in df.columns:
        raise ValueError("Input CSV must contain a date column.")
    if "camera_id" not in df.columns:
        raise ValueError("Input CSV must contain a camera column.")

    df = df.copy()
    df["_source_row"] = np.arange(len(df))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_date_count = int(df["date"].isna().sum())
    if invalid_date_count:
        logging.warning("Rows with invalid dates: %s", invalid_date_count)

    df["camera_number"] = df["camera_id"].apply(parse_camera_number)
    invalid_camera_count = int(df["camera_number"].isna().sum())
    if invalid_camera_count:
        logging.warning("Rows with invalid camera IDs: %s", invalid_camera_count)
    df["camera_id"] = df["camera_number"].apply(camera_id)

    if "pot_id" not in df.columns:
        df["pot_id"] = ""
    df["pot_id"] = df["pot_id"].fillna("").astype(str).str.strip()

    if "lettuce_cultivar" not in df.columns:
        df["lettuce_cultivar"] = "Unknown"
    df["lettuce_cultivar"] = df["lettuce_cultivar"].apply(standardize_cultivar)

    if "selected_image_path" not in df.columns:
        df["selected_image_path"] = ""
    df["selected_image_path"] = df["selected_image_path"].fillna("").astype(str)

    if "pot_diameter_pixels" not in df.columns:
        logging.warning("Pot diameter column missing; pot diameter check will flag rows unreliable.")
        df["pot_diameter_pixels"] = np.nan
    df["pot_diameter_pixels"] = pd.to_numeric(df["pot_diameter_pixels"], errors="coerce")

    if "scale_pixels_per_inch" not in df.columns:
        logging.warning(
            "Scale pixels-per-inch column missing; it will be estimated from 4-inch pot diameter where possible."
        )
        df["scale_pixels_per_inch"] = np.nan
    df["scale_pixels_per_inch"] = pd.to_numeric(df["scale_pixels_per_inch"], errors="coerce")
    scale_missing = df["scale_pixels_per_inch"].isna() & df["pot_diameter_pixels"].notna()
    df.loc[scale_missing, "scale_pixels_per_inch"] = (
        df.loc[scale_missing, "pot_diameter_pixels"] / POT_DIAMETER_INCHES
    )

    if (
        "leaf_area_sq_in" not in df.columns
        and "leaf_area_sq_cm" not in df.columns
        and "leaf_area_pixels" in df.columns
    ):
        leaf_area_pixels = pd.to_numeric(df["leaf_area_pixels"], errors="coerce")
        scale = pd.to_numeric(df["scale_pixels_per_inch"], errors="coerce")
        df["leaf_area_sq_in"] = leaf_area_pixels / (scale**2)

    if "leaf_area_sq_in" not in df.columns and "leaf_area_sq_cm" not in df.columns:
        raise ValueError(
            "Input CSV must contain leaf area in square inches, square centimeters, or pixels with scale."
        )
    if "leaf_area_sq_in" not in df.columns:
        df["leaf_area_sq_in"] = pd.to_numeric(df["leaf_area_sq_cm"], errors="coerce") / SQ_IN_TO_SQ_CM
    if "leaf_area_sq_cm" not in df.columns:
        df["leaf_area_sq_cm"] = pd.to_numeric(df["leaf_area_sq_in"], errors="coerce") * SQ_IN_TO_SQ_CM

    df["leaf_area_sq_in_raw"] = pd.to_numeric(df["leaf_area_sq_in"], errors="coerce")
    df["leaf_area_sq_cm_raw"] = pd.to_numeric(df["leaf_area_sq_cm"], errors="coerce")

    if "segmentation_confidence" not in df.columns:
        logging.warning("Segmentation confidence column missing; confidence check will be skipped.")
        df["segmentation_confidence"] = np.nan
    df["segmentation_confidence"] = pd.to_numeric(df["segmentation_confidence"], errors="coerce")

    if "reliability_flag" not in df.columns:
        logging.warning("Reliability flag column missing; previous-script reliability will be assumed true.")
        df["reliability_flag"] = ""
    if "reason_removed" not in df.columns:
        df["reason_removed"] = ""

    replicate_values = df["date"].apply(assign_replicate_for_date)
    df["replicate"] = replicate_values.apply(lambda item: item[0])
    df["replicate_day"] = replicate_values.apply(lambda item: item[1])

    outside_replicate_count = int(df["replicate"].isna().sum())
    if outside_replicate_count:
        logging.warning("Rows outside configured replicate date ranges: %s", outside_replicate_count)

    treatment_lookup = build_replicate_lookup()
    experiments: list[str] = []
    treatment_orders: list[int | float] = []
    camera_pairs: list[str] = []
    unmapped_camera_count = 0
    for replicate, camera_number in zip(df["replicate"], df["camera_number"]):
        if pd.isna(replicate) or pd.isna(camera_number):
            experiments.append("")
            treatment_orders.append(np.nan)
            camera_pairs.append("")
            continue
        treatment = treatment_lookup.get(int(replicate), {}).get(int(camera_number))
        if treatment is None:
            unmapped_camera_count += 1
            experiments.append("")
            treatment_orders.append(np.nan)
            camera_pairs.append("")
            continue
        experiments.append(str(treatment["experiment"]))
        treatment_orders.append(int(treatment["treatment_order"]))
        camera_pairs.append(str(treatment["camera_pair"]))

    if unmapped_camera_count:
        logging.warning("Rows with cameras not found in treatment maps: %s", unmapped_camera_count)

    df["experiment"] = experiments
    df["treatment_order"] = treatment_orders
    df["camera_pair"] = camera_pairs

    valid = df["replicate"].notna() & df["experiment"].ne("")
    valid_df = df[valid].copy()
    valid_df["replicate"] = valid_df["replicate"].astype(int)
    valid_df["replicate_day"] = valid_df["replicate_day"].astype(int)
    valid_df["treatment_order"] = valid_df["treatment_order"].astype(int)
    valid_df["date"] = valid_df["date"].dt.normalize()
    valid_df = apply_auto_detected_defaults(valid_df, config)

    counts = {
        "raw_rows": original_rows,
        "invalid_date_rows": invalid_date_count,
        "invalid_camera_rows": invalid_camera_count,
        "outside_replicate_rows": outside_replicate_count,
        "unmapped_camera_rows": unmapped_camera_count,
        "valid_replicate_rows": len(valid_df),
        "default_auto_mapping_rows": int(valid_df.get("default_auto_mapping_applied", False).sum()),
    }
    return valid_df, counts


def evaluate_raw_reliability(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Flag raw measurements before time-series cleaning."""

    df = df.copy()
    reliable_values: list[bool] = []
    reasons: list[str] = []

    confidence_present = df["segmentation_confidence"].notna().any()
    for row in df.itertuples(index=False):
        row_reliable = True
        row_reasons: list[str] = []

        previous_reason = getattr(row, "reason_removed", "")
        default_auto_mapping = bool(getattr(row, "default_auto_mapping_applied", False))
        previous_ok = previous_reliability_is_ok(
            getattr(row, "reliability_flag", ""),
            reason_removed=previous_reason,
            default_auto_mapping_applied=default_auto_mapping,
        )
        if not previous_ok:
            row_reliable = False
            row_reasons.append("previous_script_unreliable")
        elif default_auto_mapping and auto_default_reason_only(previous_reason):
            row_reasons.append("default_auto_pot_id_and_cultivar_assigned")

        area = getattr(row, "leaf_area_sq_in_raw")
        if pd.isna(area):
            row_reliable = False
            row_reasons.append("leaf_area_missing")
        elif float(area) <= 0:
            row_reliable = False
            row_reasons.append("leaf_area_zero_or_negative")

        confidence = getattr(row, "segmentation_confidence")
        if confidence_present:
            if pd.isna(confidence):
                row_reliable = False
                row_reasons.append("segmentation_confidence_missing")
            elif float(confidence) < config.confidence_threshold:
                row_reliable = False
                row_reasons.append("segmentation_confidence_below_threshold")

        diameter = getattr(row, "pot_diameter_pixels")
        if pd.isna(diameter):
            row_reliable = False
            row_reasons.append("pot_diameter_pixels_missing")
        elif not (MIN_POT_DIAMETER_PIXELS <= float(diameter) <= MAX_POT_DIAMETER_PIXELS):
            row_reliable = False
            row_reasons.append("pot_diameter_pixels_unrealistic")

        scale = getattr(row, "scale_pixels_per_inch")
        if pd.isna(scale):
            row_reliable = False
            row_reasons.append("scale_pixels_per_inch_missing")
        elif not (MIN_SCALE_PIXELS_PER_INCH <= float(scale) <= MAX_SCALE_PIXELS_PER_INCH):
            row_reliable = False
            row_reasons.append("scale_pixels_per_inch_unrealistic")

        reason_text = "" if pd.isna(previous_reason) else str(previous_reason).strip()
        for reason in row_reasons:
            reason_text = append_reason(reason_text, reason)

        reliable_values.append(row_reliable)
        reasons.append(reason_text)

    df["is_reliable_raw"] = reliable_values
    df["raw_reliability_reason"] = reasons
    return df


def empty_daily_row(
    day: pd.Timestamp,
    replicate: int,
    camera_number: int,
    pot_id: str,
    cultivar: str,
    experiment: str,
    treatment_order: int,
    camera_pair: str,
) -> dict[str, Any]:
    """Create one inserted missing-day row."""

    replicate_start = pd.Timestamp(REPLICATE_RANGES[replicate][0])
    return {
        "date": day,
        "replicate": replicate,
        "replicate_day": int((day - replicate_start).days) + 1,
        "experiment": experiment,
        "treatment_order": treatment_order,
        "camera_id": camera_id(camera_number),
        "camera_pair": camera_pair,
        "camera_number": camera_number,
        "pot_id": pot_id,
        "lettuce_cultivar": cultivar,
        "selected_image_path": "",
        "leaf_area_sq_in_raw": np.nan,
        "leaf_area_sq_cm_raw": np.nan,
        "leaf_area_sq_in_clean": np.nan,
        "leaf_area_sq_cm_clean": np.nan,
        "segmentation_confidence": np.nan,
        "is_reliable_raw": False,
        "is_reliable_clean": False,
        "cleaning_action": "missing_day",
        "cleaning_reason": "no_measurement_for_series_day",
        "raw_reliability_reason": "",
        "_source_row": np.nan,
    }


def choose_daily_rows(group: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose one best raw row per date and return duplicate rows separately."""

    if group.empty:
        return group.copy(), group.copy()

    sort_cols = ["date", "is_reliable_raw", "segmentation_confidence", "leaf_area_sq_in_raw"]
    ascending = [True, False, False, False]
    sorted_group = group.sort_values(sort_cols, ascending=ascending, na_position="last")
    chosen = sorted_group.drop_duplicates("date", keep="first").copy()
    duplicate_mask = ~sorted_group.index.isin(chosen.index)
    duplicates = sorted_group[duplicate_mask].copy()
    return chosen, duplicates


def rolling_median_and_mad(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return centered rolling median and median absolute deviation."""

    rolling_median = values.rolling(
        window=ROLLING_MEDIAN_WINDOW_DAYS,
        center=True,
        min_periods=3,
    ).median()
    abs_dev = (values - rolling_median).abs()
    rolling_mad = abs_dev.rolling(
        window=ROLLING_MEDIAN_WINDOW_DAYS,
        center=True,
        min_periods=3,
    ).median()
    return rolling_median, rolling_mad


def mark_row(
    df: pd.DataFrame,
    index: int,
    action: str,
    reason: str,
    reliable_clean: bool,
    clean_value: float | None = None,
) -> None:
    """Set cleaning fields for one row."""

    df.at[index, "cleaning_action"] = action
    df.at[index, "cleaning_reason"] = append_reason(df.at[index, "cleaning_reason"], reason)
    df.at[index, "is_reliable_clean"] = reliable_clean
    if clean_value is None:
        df.at[index, "leaf_area_sq_in_clean"] = np.nan
        df.at[index, "leaf_area_sq_cm_clean"] = np.nan
    else:
        df.at[index, "leaf_area_sq_in_clean"] = round(float(clean_value), 6)
        df.at[index, "leaf_area_sq_cm_clean"] = round(float(clean_value) * SQ_IN_TO_SQ_CM, 6)


def apply_time_series_cleaning(series: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Clean one complete daily pot time series."""

    series = series.sort_values("date").reset_index(drop=True)

    measured_mask = series["leaf_area_sq_in_raw"].notna()
    reliable_mask = series["is_reliable_raw"].astype(bool) & measured_mask

    series.loc[measured_mask & reliable_mask, "leaf_area_sq_in_clean"] = series.loc[
        measured_mask & reliable_mask, "leaf_area_sq_in_raw"
    ]
    series.loc[measured_mask & reliable_mask, "leaf_area_sq_cm_clean"] = series.loc[
        measured_mask & reliable_mask, "leaf_area_sq_cm_raw"
    ]
    series.loc[measured_mask & reliable_mask, "is_reliable_clean"] = True
    series.loc[measured_mask & reliable_mask, "cleaning_action"] = "accepted"
    series.loc[measured_mask & reliable_mask, "cleaning_reason"] = series.loc[
        measured_mask & reliable_mask, "raw_reliability_reason"
    ].fillna("")

    unreliable_measured = measured_mask & ~reliable_mask
    series.loc[unreliable_measured, "is_reliable_clean"] = False
    series.loc[unreliable_measured, "cleaning_action"] = "removed"
    series.loc[unreliable_measured, "cleaning_reason"] = series.loc[
        unreliable_measured, "raw_reliability_reason"
    ].fillna("raw_measurement_unreliable")

    clean_values = pd.to_numeric(series["leaf_area_sq_in_clean"], errors="coerce")
    reliable_count = int(clean_values.notna().sum())

    if reliable_count >= MIN_POINTS_FOR_OUTLIER_DETECTION:
        rolling_median, rolling_mad = rolling_median_and_mad(clean_values)
        for idx, value in clean_values.dropna().items():
            median_value = rolling_median.loc[idx]
            mad_value = rolling_mad.loc[idx]
            if pd.isna(median_value) or pd.isna(mad_value) or float(mad_value) <= 0:
                continue
            diff = abs(float(value) - float(median_value))
            robust_z = diff / (1.4826 * float(mad_value))
            if robust_z > ROLLING_MAD_Z_THRESHOLD and diff > MIN_ABSOLUTE_CHANGE_TO_FLAG_SQ_IN:
                mark_row(
                    series,
                    idx,
                    "removed",
                    "extreme_outlier_rolling_mad",
                    False,
                )

    previous_clean: float | None = None
    for idx, row in series.iterrows():
        value = row["leaf_area_sq_in_clean"]
        if pd.isna(value):
            continue
        value = float(value)
        if previous_clean is None:
            previous_clean = value
            continue

        increase = value - previous_clean
        decrease = previous_clean - value
        relative_increase = increase / previous_clean if previous_clean > 0 else np.inf
        relative_decrease = decrease / previous_clean if previous_clean > 0 else np.inf

        large_increase = (
            previous_clean >= EARLY_PLANT_AREA_THRESHOLD_SQ_IN
            and increase > MIN_ABSOLUTE_CHANGE_TO_FLAG_SQ_IN
            and relative_increase > config.max_daily_relative_increase
        ) or increase > MAX_DAILY_ABSOLUTE_INCREASE_SQ_IN

        sharp_decrease = (
            previous_clean >= EARLY_PLANT_AREA_THRESHOLD_SQ_IN
            and decrease > MIN_ABSOLUTE_CHANGE_TO_FLAG_SQ_IN
            and relative_decrease > config.max_daily_relative_decrease
        )

        if large_increase:
            mark_row(
                series,
                idx,
                "removed",
                "implausible_daily_relative_increase",
                False,
            )
            continue
        if sharp_decrease:
            mark_row(
                series,
                idx,
                "removed",
                "sharp_daily_decrease",
                False,
            )
            continue

        previous_clean = value

    series = interpolate_short_gaps(series, config)
    series = smooth_remaining_decreases(series, config)
    return series


def interpolate_short_gaps(series: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Linearly interpolate short internal gaps bounded by clean values."""

    values = pd.to_numeric(series["leaf_area_sq_in_clean"], errors="coerce")
    dates = pd.to_datetime(series["date"])
    indexed = pd.Series(values.to_numpy(dtype=float), index=dates)
    interpolated = indexed.interpolate(
        method="time",
        limit=config.max_gap_days_for_interpolation,
        limit_area="inside",
    )

    for idx, (old_value, new_value) in enumerate(zip(indexed.to_numpy(), interpolated.to_numpy())):
        if not pd.isna(old_value) or pd.isna(new_value):
            continue
        action = str(series.at[idx, "cleaning_action"])
        if action == "missing_day":
            reason = "interpolated_missing_day_from_bounding_measurements"
        else:
            reason = "interpolated_removed_measurement_from_bounding_measurements"
        mark_row(series, idx, "interpolated", reason, True, float(new_value))
    return series


def smooth_remaining_decreases(series: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Clamp remaining large decreases when justified by configured threshold."""

    previous_clean: float | None = None
    for idx, row in series.iterrows():
        value = row["leaf_area_sq_in_clean"]
        if pd.isna(value):
            continue
        value = float(value)
        if previous_clean is None:
            previous_clean = value
            continue

        decrease = previous_clean - value
        relative_decrease = decrease / previous_clean if previous_clean > 0 else 0.0
        if (
            previous_clean >= EARLY_PLANT_AREA_THRESHOLD_SQ_IN
            and decrease > MIN_ABSOLUTE_CHANGE_TO_FLAG_SQ_IN
            and relative_decrease > config.max_daily_relative_decrease
        ):
            mark_row(
                series,
                idx,
                "smoothed",
                "smoothed_large_decrease_to_previous_clean_value",
                True,
                previous_clean,
            )
            continue

        previous_clean = max(previous_clean, value)
    return series


def prepare_non_completeable_series(group: pd.DataFrame) -> pd.DataFrame:
    """Keep unstable/unknown series rows without inserting synthetic missing days."""

    result = group.copy()
    result["leaf_area_sq_in_clean"] = np.nan
    result["leaf_area_sq_cm_clean"] = np.nan
    result["is_reliable_clean"] = False
    result["cleaning_action"] = "removed"

    reasons: list[str] = []
    for row in result.itertuples(index=False):
        reason = getattr(row, "raw_reliability_reason", "")
        if not is_stable_pot_id(getattr(row, "pot_id", "")):
            reason = append_reason(reason, "unstable_auto_or_missing_pot_id_not_completed")
        if not is_known_cultivar(getattr(row, "lettuce_cultivar", "")):
            reason = append_reason(reason, "unknown_or_unconfigured_cultivar_not_completed")
        reasons.append(reason)
    result["cleaning_reason"] = reasons
    return result


def complete_and_clean_time_series(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Create complete daily series and clean each pot/camera/cultivar series."""

    group_cols = [
        "replicate",
        "experiment",
        "treatment_order",
        "camera_number",
        "camera_id",
        "camera_pair",
        "pot_id",
        "lettuce_cultivar",
    ]
    output_parts: list[pd.DataFrame] = []
    duplicate_parts: list[pd.DataFrame] = []

    for group_key, group in df.groupby(group_cols, dropna=False):
        (
            replicate,
            experiment,
            treatment_order,
            camera_number,
            _camera_id,
            camera_pair,
            pot_id,
            cultivar,
        ) = group_key
        if pd.isna(replicate) or pd.isna(camera_number):
            continue

        if not is_stable_pot_id(pot_id) or not is_known_cultivar(cultivar):
            output_parts.append(prepare_non_completeable_series(group))
            continue

        chosen, duplicates = choose_daily_rows(group)
        if not duplicates.empty:
            duplicates = duplicates.copy()
            duplicates["leaf_area_sq_in_clean"] = np.nan
            duplicates["leaf_area_sq_cm_clean"] = np.nan
            duplicates["is_reliable_clean"] = False
            duplicates["cleaning_action"] = "removed"
            duplicates["cleaning_reason"] = duplicates.get("raw_reliability_reason", "").apply(
                lambda reason: append_reason(reason, "duplicate_measurement_same_series_day")
            )
            duplicate_parts.append(duplicates)

        start_text, end_text = REPLICATE_RANGES[int(replicate)]
        all_days = pd.date_range(start_text, end_text, freq="D")
        day_rows = [
            empty_daily_row(
                day=day,
                replicate=int(replicate),
                camera_number=int(camera_number),
                pot_id=str(pot_id),
                cultivar=str(cultivar),
                experiment=str(experiment),
                treatment_order=int(treatment_order),
                camera_pair=str(camera_pair),
            )
            for day in all_days
        ]
        daily = pd.DataFrame(day_rows)
        chosen_by_date = chosen.set_index("date", drop=False)

        for idx, day in enumerate(all_days):
            if day not in chosen_by_date.index:
                continue
            source = chosen_by_date.loc[day]
            if isinstance(source, pd.DataFrame):
                source = source.iloc[0]
            for column in daily.columns:
                if column in source.index:
                    daily.at[idx, column] = source[column]

        cleaned = apply_time_series_cleaning(daily, config)
        output_parts.append(cleaned)

    combined_parts = output_parts + duplicate_parts
    if not combined_parts:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    result = pd.concat(combined_parts, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return result


def output_pot_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return detailed pot-level output in the required column order."""

    for column in CANONICAL_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan
    output = df[CANONICAL_COLUMNS].copy()
    output = output.sort_values(
        ["replicate", "experiment", "camera_id", "pot_id", "lettuce_cultivar", "date"],
        na_position="last",
    )
    return output


def reliable_clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows used for summaries."""

    known_cultivar = df["lettuce_cultivar"].isin(CULTIVAR_CANONICAL.values())
    return df[df["is_reliable_clean"].astype(bool) & known_cultivar].copy()


def is_known_cultivar(cultivar: Any) -> bool:
    """Return True for configured lettuce cultivars."""

    return str(cultivar) in set(CULTIVAR_CANONICAL.values())


def is_stable_pot_id(pot_id: Any) -> bool:
    """Return True for pot IDs suitable for daily time-series completion."""

    if pd.isna(pot_id):
        return False
    text = str(pot_id).strip()
    if text == "":
        return False
    return not text.lower().startswith("auto_")


def write_daily_summary(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write daily summary by replicate, experiment, cultivar, and date."""

    reliable = reliable_clean_data(df)
    if reliable.empty:
        summary = pd.DataFrame(
            columns=[
                "date",
                "replicate",
                "replicate_day",
                "experiment",
                "treatment_order",
                "lettuce_cultivar",
                "number_of_reliable_pots",
                "number_of_cameras",
                "mean_leaf_area_sq_in",
                "std_leaf_area_sq_in",
                "median_leaf_area_sq_in",
                "mean_leaf_area_sq_cm",
                "std_leaf_area_sq_cm",
                "median_leaf_area_sq_cm",
            ]
        )
    else:
        summary = (
            reliable.groupby(
                ["date", "replicate", "replicate_day", "experiment", "treatment_order", "lettuce_cultivar"],
                as_index=False,
            )
            .agg(
                number_of_reliable_pots=("pot_id", "count"),
                number_of_cameras=("camera_id", "nunique"),
                mean_leaf_area_sq_in=("leaf_area_sq_in_clean", "mean"),
                std_leaf_area_sq_in=("leaf_area_sq_in_clean", "std"),
                median_leaf_area_sq_in=("leaf_area_sq_in_clean", "median"),
                mean_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "mean"),
                std_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "std"),
                median_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "median"),
            )
            .sort_values(["replicate", "replicate_day", "experiment", "lettuce_cultivar"])
        )
    summary.to_csv(output_path, index=False, na_rep="")
    return summary


def write_camera_summary(df: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write daily summary by camera, replicate, experiment, and cultivar."""

    reliable = reliable_clean_data(df)
    if reliable.empty:
        summary = pd.DataFrame(
            columns=[
                "date",
                "replicate",
                "replicate_day",
                "experiment",
                "treatment_order",
                "camera_id",
                "camera_pair",
                "lettuce_cultivar",
                "number_of_reliable_pots",
                "mean_leaf_area_sq_in",
                "std_leaf_area_sq_in",
                "mean_leaf_area_sq_cm",
                "std_leaf_area_sq_cm",
            ]
        )
    else:
        summary = (
            reliable.groupby(
                [
                    "date",
                    "replicate",
                    "replicate_day",
                    "experiment",
                    "treatment_order",
                    "camera_id",
                    "camera_pair",
                    "lettuce_cultivar",
                ],
                as_index=False,
            )
            .agg(
                number_of_reliable_pots=("pot_id", "count"),
                mean_leaf_area_sq_in=("leaf_area_sq_in_clean", "mean"),
                std_leaf_area_sq_in=("leaf_area_sq_in_clean", "std"),
                mean_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "mean"),
                std_leaf_area_sq_cm=("leaf_area_sq_cm_clean", "std"),
            )
            .sort_values(["replicate", "replicate_day", "camera_id", "lettuce_cultivar"])
        )
    summary.to_csv(output_path, index=False, na_rep="")
    return summary


def write_final_statistics(summary: pd.DataFrame, camera_summary: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write a wide-format CSV for statistical analysis."""

    base_columns = [
        "replicate",
        "replicate_day",
        "date",
        "experiment",
        "treatment_order",
        "lettuce_cultivar",
        "mean_leaf_area_sq_in",
        "std_leaf_area_sq_in",
        "mean_leaf_area_sq_cm",
        "std_leaf_area_sq_cm",
        "number_of_reliable_pots",
        "number_of_cameras",
    ]
    if summary.empty:
        final = pd.DataFrame(columns=base_columns)
    else:
        final = summary[base_columns].copy()
        if not camera_summary.empty:
            camera_pivot = camera_summary.pivot_table(
                index=["replicate", "replicate_day", "date", "experiment", "lettuce_cultivar"],
                columns="camera_id",
                values="mean_leaf_area_sq_in",
                aggfunc="mean",
            )
            camera_pivot.columns = [f"{column}_mean_leaf_area_sq_in" for column in camera_pivot.columns]
            camera_pivot = camera_pivot.reset_index()
            final = final.merge(
                camera_pivot,
                on=["replicate", "replicate_day", "date", "experiment", "lettuce_cultivar"],
                how="left",
            )
    final = final.sort_values(["replicate", "replicate_day", "experiment", "lettuce_cultivar"])
    final.to_csv(output_path, index=False, na_rep="")
    return final


def split_reasons(reason_series: pd.Series) -> pd.Series:
    """Split semicolon-separated reasons and return reason counts."""

    reasons: list[str] = []
    for value in reason_series.dropna():
        for part in str(value).split(";"):
            part = part.strip()
            if part:
                reasons.append(part)
    if not reasons:
        return pd.Series(dtype=int)
    return pd.Series(reasons).value_counts()


def add_metric(rows: list[dict[str, Any]], section: str, group: str, metric: str, value: Any) -> None:
    rows.append({"section": section, "group": group, "metric": metric, "value": value})


def summarize_group(df: pd.DataFrame, group_column: str, section: str) -> list[dict[str, Any]]:
    """Build grouped cleaning report rows."""

    rows: list[dict[str, Any]] = []
    if group_column not in df.columns:
        return rows
    for group_value, group in df.groupby(group_column, dropna=False):
        label = "" if pd.isna(group_value) else str(group_value)
        add_metric(rows, section, label, "rows", len(group))
        add_metric(rows, section, label, "raw_reliable_rows", int(group["is_reliable_raw"].astype(bool).sum()))
        add_metric(rows, section, label, "clean_reliable_rows", int(group["is_reliable_clean"].astype(bool).sum()))
        add_metric(rows, section, label, "removed_rows", int((group["cleaning_action"] == "removed").sum()))
        add_metric(rows, section, label, "missing_day_rows", int((group["cleaning_action"] == "missing_day").sum()))
        add_metric(rows, section, label, "interpolated_rows", int((group["cleaning_action"] == "interpolated").sum()))
        add_metric(rows, section, label, "smoothed_rows", int((group["cleaning_action"] == "smoothed").sum()))
    return rows


def write_cleaning_report(
    df: pd.DataFrame,
    initial_counts: dict[str, int],
    output_path: Path,
) -> pd.DataFrame:
    """Write a tidy data-cleaning report CSV."""

    rows: list[dict[str, Any]] = []
    for metric, value in initial_counts.items():
        add_metric(rows, "input", "all", metric, value)

    add_metric(rows, "overall", "all", "output_rows", len(df))
    add_metric(rows, "overall", "all", "rows_kept", int(df["is_reliable_clean"].astype(bool).sum()))
    add_metric(rows, "overall", "all", "rows_removed", int((df["cleaning_action"] == "removed").sum()))
    add_metric(rows, "overall", "all", "missing_days_inserted", int((df["cleaning_action"] == "missing_day").sum()))
    add_metric(rows, "overall", "all", "interpolated_values", int((df["cleaning_action"] == "interpolated").sum()))
    add_metric(rows, "overall", "all", "smoothed_values", int((df["cleaning_action"] == "smoothed").sum()))

    removed_mask = df["cleaning_action"].eq("removed")
    reason_counts = split_reasons(df.loc[removed_mask, "cleaning_reason"])
    outlier_count = int(reason_counts.get("extreme_outlier_rolling_mad", 0))
    add_metric(rows, "overall", "all", "outliers_removed", outlier_count)
    for reason, count in reason_counts.items():
        add_metric(rows, "removed_by_reason", str(reason), "rows", int(count))

    action_counts = df["cleaning_action"].fillna("").value_counts()
    for action, count in action_counts.items():
        add_metric(rows, "cleaning_action", str(action), "rows", int(count))

    rows.extend(summarize_group(df, "replicate", "by_replicate"))
    rows.extend(summarize_group(df, "experiment", "by_experiment"))
    rows.extend(summarize_group(df, "camera_id", "by_camera"))
    rows.extend(summarize_group(df, "lettuce_cultivar", "by_lettuce_cultivar"))

    report = pd.DataFrame(rows, columns=["section", "group", "metric", "value"])
    report.to_csv(output_path, index=False)
    return report


def sanitize_filename(text: Any) -> str:
    """Sanitize text for use in debug plot filenames."""

    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))
    return value.strip("_") or "unknown"


def save_debug_plots(df: pd.DataFrame, output_dir: Path) -> None:
    """Save optional per-series raw/cleaned debug plots."""

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning("matplotlib is not installed; debug plots will not be saved.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    group_cols = ["replicate", "experiment", "camera_id", "pot_id", "lettuce_cultivar"]
    for group_key, group in df.groupby(group_cols, dropna=False):
        replicate, experiment, camera, pot_id, cultivar = group_key
        group = group.copy()
        group["date_dt"] = pd.to_datetime(group["date"], errors="coerce")
        group = group.sort_values("date_dt")

        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(
            group["date_dt"],
            group["leaf_area_sq_in_raw"],
            linestyle="none",
            marker="o",
            markersize=4,
            label="raw",
            alpha=0.65,
        )
        ax.plot(
            group["date_dt"],
            group["leaf_area_sq_in_clean"],
            linestyle="-",
            marker=".",
            label="clean",
            linewidth=1.5,
        )
        rejected = group[group["cleaning_action"].eq("removed")]
        if not rejected.empty:
            ax.plot(
                rejected["date_dt"],
                rejected["leaf_area_sq_in_raw"],
                linestyle="none",
                marker="x",
                color="red",
                label="removed",
            )
        interpolated = group[group["cleaning_action"].eq("interpolated")]
        if not interpolated.empty:
            ax.plot(
                interpolated["date_dt"],
                interpolated["leaf_area_sq_in_clean"],
                linestyle="none",
                marker="s",
                color="orange",
                label="interpolated",
            )
        smoothed = group[group["cleaning_action"].eq("smoothed")]
        if not smoothed.empty:
            ax.plot(
                smoothed["date_dt"],
                smoothed["leaf_area_sq_in_clean"],
                linestyle="none",
                marker="D",
                color="purple",
                label="smoothed",
            )
        ax.set_title(f"Rep {replicate} | {experiment} | {camera} | {pot_id} | {cultivar}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Leaf area (sq in)")
        ax.legend(loc="best", fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()

        path = (
            output_dir
            / f"replicate_{int(replicate):02d}"
            / sanitize_filename(experiment)
            / sanitize_filename(camera)
        )
        path.mkdir(parents=True, exist_ok=True)
        filename = f"{sanitize_filename(pot_id)}_{sanitize_filename(cultivar)}.png"
        fig.savefig(path / filename, dpi=140)
        plt.close(fig)


def prepare_experiment_data(args: argparse.Namespace) -> None:
    """Run the full experiment data preparation workflow."""

    cultivar_sequence = tuple(
        standardize_cultivar(cultivar)
        for cultivar in str(args.default_cultivar_sequence).split(",")
        if cultivar.strip()
    )
    if not cultivar_sequence:
        cultivar_sequence = DEFAULT_CULTIVAR_SEQUENCE

    config = CleaningConfig(
        confidence_threshold=float(args.confidence_threshold),
        max_gap_days_for_interpolation=int(args.max_gap_days_for_interpolation),
        max_daily_relative_increase=float(args.max_daily_relative_increase),
        max_daily_relative_decrease=float(args.max_daily_relative_decrease),
        use_auto_detected_defaults=not bool(args.disable_auto_detected_defaults),
        default_cultivar_sequence=cultivar_sequence,
    )

    input_csv = args.input_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Reading pot-level leaf-area CSV: %s", input_csv)
    raw_df = pd.read_csv(input_csv)
    logging.info("Loaded %s raw rows.", len(raw_df))

    standardized, initial_counts = standardize_input_data(raw_df, config)
    logging.info("Rows inside replicate windows with mapped cameras: %s", len(standardized))

    standardized = evaluate_raw_reliability(standardized, config)
    cleaned = complete_and_clean_time_series(standardized, config)
    pot_output = output_pot_columns(cleaned)

    pot_csv = output_dir / OUTPUT_POT_CSV
    daily_csv = output_dir / OUTPUT_DAILY_SUMMARY_CSV
    camera_csv = output_dir / OUTPUT_CAMERA_SUMMARY_CSV
    final_csv = output_dir / OUTPUT_FINAL_STATS_CSV
    report_csv = output_dir / OUTPUT_REPORT_CSV

    pot_output.to_csv(pot_csv, index=False, na_rep="")
    logging.info("Wrote detailed pot-level cleaned CSV: %s", pot_csv)

    daily_summary = write_daily_summary(pot_output, daily_csv)
    logging.info("Wrote daily replicate/experiment/cultivar summary: %s", daily_csv)

    camera_summary = write_camera_summary(pot_output, camera_csv)
    logging.info("Wrote camera-level daily summary: %s", camera_csv)

    final_stats = write_final_statistics(daily_summary, camera_summary, final_csv)
    logging.info("Wrote final wide-format statistics CSV: %s", final_csv)

    report = write_cleaning_report(pot_output, initial_counts, report_csv)
    logging.info("Wrote cleaning report: %s", report_csv)

    if args.save_debug_plots:
        debug_dir = args.debug_plot_dir.resolve()
        logging.info("Saving debug cleaning plots under %s", debug_dir)
        save_debug_plots(pot_output, debug_dir)

    logging.info("Output rows: %s", len(pot_output))
    logging.info("Reliable cleaned rows: %s", int(pot_output["is_reliable_clean"].astype(bool).sum()))
    logging.info("Daily summary rows: %s", len(daily_summary))
    logging.info("Camera summary rows: %s", len(camera_summary))
    logging.info("Final statistics rows: %s", len(final_stats))
    logging.info("Report rows: %s", len(report))


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    prepare_experiment_data(args)


if __name__ == "__main__":
    main()


# Example commands:
# python prepare_experiment_leaf_area_data.py --input-csv leaf_area_by_pot.csv --output-dir .
# python prepare_experiment_leaf_area_data.py --input-csv leaf_area_by_pot.csv --output-dir . --confidence-threshold 0.35
# python prepare_experiment_leaf_area_data.py --input-csv leaf_area_by_pot.csv --output-dir . --save-debug-plots
