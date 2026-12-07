#!/usr/bin/env python3
"""Estimate lettuce leaf area from selected greenhouse images.

The script reads images produced by ``select_best_images.py``, segments green
leaf tissue inside configured pot ROIs, converts pixels to physical area using
the 4-inch pot diameter, and writes pot-level and cultivar-level CSV outputs.

Important customization points:
 - Pot/cultivar mapping and ROIs live in the config file.
 - HSV and Excess Green thresholds live in the config file.
 - Filename parsing for selected images is in ``parse_selected_image_path``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SQ_IN_TO_SQ_CM = 6.4516


DEFAULT_CONFIG: dict[str, Any] = {
    "pot_diameter_inches": 4.0,
    "coordinate_units": "pixels",
    "roi_diameter_multiplier": 1.0,
    "segmentation": {
        "hsv_green_lower": [25, 35, 30],
        "hsv_green_upper": [95, 255, 255],
        "excess_green_threshold": 20.0,
        "combine_hsv_and_exg": "or",
        "morph_kernel_size": 5,
        "morph_open_iterations": 1,
        "morph_close_iterations": 2,
        "min_leaf_contour_area_pixels": 50,
        "max_leaf_contour_area_fraction": 0.90,
    },
    "reliability": {
        "min_blur_laplacian_variance": 40.0,
        "min_leaf_area_fraction_roi": 0.001,
        "max_leaf_area_fraction_roi": 0.85,
        "min_segmentation_confidence": 0.25,
        "enable_outlier_filter": True,
        "outlier_window_days": 5,
        "outlier_min_neighbors": 3,
        "outlier_mad_threshold": 5.0,
        "outlier_min_absolute_sq_in": 2.0,
        "outlier_min_relative_change": 0.60,
    },
    "auto_detection": {
        "enabled": True,
        "method": "hough_circles",
        "max_auto_pots": 36,
        "pot_roi_padding_pixels": 8,
        "min_center_distance_pixels": None,
        "min_pot_radius_pixels": None,
        "max_pot_radius_pixels": None,
        "hough_dp": 1.2,
        "hough_param1": 100,
        "hough_param2": 45,
        "padding_pixels": 20,
        "min_contour_area_pixels": 500,
    },
    "cameras": {},
}


MEASUREMENT_COLUMNS = [
    "date",
    "camera_id",
    "pot_id",
    "lettuce_cultivar",
    "selected_image_path",
    "leaf_area_pixels",
    "leaf_area_square_inches",
    "leaf_area_square_centimeters",
    "pot_diameter_pixels",
    "scale_pixels_per_inch",
    "segmentation_confidence",
    "reliability_flag",
    "reason_removed",
    "blur_laplacian_variance",
    "roi_x",
    "roi_y",
    "roi_width",
    "roi_height",
    "leaf_area_fraction_roi",
    "measurement_notes",
]


@dataclass(frozen=True)
class SelectedImage:
    """One selected camera-day image."""

    path: Path
    capture_date: date
    camera_key: str


@dataclass
class SegmentationResult:
    """Leaf segmentation result for one ROI."""

    mask: np.ndarray
    used_contours: list[np.ndarray]
    rejected_contours: list[np.ndarray]
    leaf_area_pixels: int
    confidence: float
    leaf_area_fraction_roi: float


@dataclass
class DebugPot:
    """Information needed to draw one pot in a debug image."""

    pot_id: str
    roi: tuple[int, int, int, int]
    mask: np.ndarray
    used_contours: list[np.ndarray]
    rejected_contours: list[np.ndarray]
    reliable: bool
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate lettuce leaf area by pot from selected greenhouse images."
    )
    parser.add_argument(
        "--selected-dir",
        type=Path,
        default=Path("selected_images"),
        help="Directory produced by select_best_images.py. Default: selected_images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for CSV outputs. Default: current directory.",
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        default=Path("config_example.yaml"),
        help="JSON or YAML config file with camera/pot mappings. Default: config_example.yaml.",
    )
    parser.add_argument(
        "--save-debug-images",
        action="store_true",
        help="Save ROI and mask overlays under debug_leaf_masks/.",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("debug_leaf_masks"),
        help="Debug image output directory. Default: debug_leaf_masks.",
    )
    parser.add_argument(
        "--no-outlier-filter",
        action="store_true",
        help="Disable nearby-day outlier filtering even if enabled in config.",
    )
    return parser.parse_args()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries."""

    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: Path) -> dict[str, Any]:
    """Load JSON or YAML config and merge it with defaults."""

    if not config_path.exists():
        print(f"Warning: config file not found: {config_path}")
        print("Using built-in defaults and automatic pot detection where possible.")
        return DEFAULT_CONFIG

    suffix = config_path.suffix.lower()
    with config_path.open("r", encoding="utf-8") as handle:
        if suffix == ".json":
            user_config = json.load(handle)
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required for YAML config files. Install requirements.txt "
                    "or use a JSON config file."
                ) from exc
            user_config = yaml.safe_load(handle) or {}
        else:
            raise ValueError(f"Unsupported config format: {config_path}")

    if not isinstance(user_config, dict):
        raise ValueError(f"Config root must be a mapping/dictionary: {config_path}")
    return deep_merge(DEFAULT_CONFIG, user_config)


def parse_date_from_text(text: str) -> date | None:
    """Parse YYYY-MM-DD or YYYYMMDD from text."""

    for match in re.finditer(r"(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)", text):
        year, month, day = (int(group) for group in match.groups())
        try:
            return date(year, month, day)
        except ValueError:
            continue
    return None


def camera_key_from_int(camera_id: int) -> str:
    return f"camera_{camera_id:02d}"


def parse_camera_key_from_text(text: str) -> str | None:
    """Parse camera IDs from folder or filename text."""

    patterns = [
        r"(?i)(?<![A-Za-z0-9])camera[_\-\s]?0?(\d{1,2})(?!\d)",
        r"(?i)(?<![A-Za-z0-9])CAM(?:ERA)?[_\-\s]?0?(\d{1,2})(?!\d)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return camera_key_from_int(int(match.group(1)))
    return None


def parse_selected_image_path(path: Path) -> SelectedImage | None:
    """Parse date and camera ID from a selected image path.

    Default selected images look like:
        selected_images/camera_01/2026-04-02.jpg

    If you change the selected image naming scheme, adjust this function.
    """

    path_text = " ".join([path.stem, *path.parts])
    capture_date = parse_date_from_text(path_text)
    camera_key = parse_camera_key_from_text(path_text)
    if capture_date is None or camera_key is None:
        return None
    return SelectedImage(path=path, capture_date=capture_date, camera_key=camera_key)


def discover_selected_images(selected_dir: Path) -> dict[tuple[date, str], Path]:
    """Find selected images and map them by date/camera."""

    image_map: dict[tuple[date, str], Path] = {}
    if not selected_dir.exists():
        print(f"Warning: selected image directory does not exist: {selected_dir}")
        return image_map

    for path in sorted(selected_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parsed = parse_selected_image_path(path)
        if parsed is None:
            print(f"Skipping selected image with unparsed date/camera: {path}")
            continue
        key = (parsed.capture_date, parsed.camera_key)
        if key in image_map:
            print(f"Warning: duplicate selected image for {key}; keeping first: {image_map[key]}")
            continue
        image_map[key] = path
    return image_map


def get_camera_config(config: dict[str, Any], camera_key: str) -> dict[str, Any]:
    """Return config for camera_XX, accepting a few common key variants."""

    cameras = config.get("cameras", {}) or {}
    if camera_key in cameras:
        return cameras[camera_key] or {}
    camera_number = int(camera_key.split("_")[1])
    variants = [str(camera_number), f"CAM{camera_number}", f"cam{camera_number}"]
    for variant in variants:
        if variant in cameras:
            return cameras[variant] or {}
    return {}


def configured_camera_keys(config: dict[str, Any]) -> set[str]:
    """Return normalized camera keys present in config."""

    keys: set[str] = set()
    for raw_key in (config.get("cameras", {}) or {}).keys():
        parsed = parse_camera_key_from_text(str(raw_key))
        if parsed:
            keys.add(parsed)
            continue
        if str(raw_key).isdigit():
            keys.add(camera_key_from_int(int(raw_key)))
    return keys


def read_image(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def append_reason(existing: Any, reason: str) -> str:
    if existing is None or (isinstance(existing, float) and math.isnan(existing)) or str(existing) == "":
        return reason
    if reason in str(existing).split("; "):
        return str(existing)
    return f"{existing}; {reason}"


def numeric_list(value: Any, expected_len: int, field_name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != expected_len:
        raise ValueError(f"{field_name} must be a list of {expected_len} numbers")
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain only numbers") from exc


def values_are_fractional(values: list[float]) -> bool:
    return all(0.0 <= value <= 1.0 for value in values)


def resolve_roi(
    pot_config: dict[str, Any],
    camera_config: dict[str, Any],
    global_config: dict[str, Any],
    image_shape: tuple[int, int, int],
) -> tuple[int, int, int, int] | None:
    """Resolve a pot ROI from config.

    Supported forms:
    - roi: [x, y, width, height]
    - center: [x, y] plus roi_size: [width, height]
    - center: [x, y] plus pot_diameter_pixels

    Coordinates can be pixels or fractions if ``coordinate_units: fraction`` is
    set globally/camera/pot, or if all values are in the 0..1 range.
    """

    image_height, image_width = image_shape[:2]
    units = pot_config.get(
        "coordinate_units",
        camera_config.get("coordinate_units", global_config.get("coordinate_units", "pixels")),
    )

    if "roi" in pot_config:
        roi = numeric_list(pot_config["roi"], 4, "roi")
        fractional = units == "fraction" or values_are_fractional(roi)
        if fractional:
            x, y, width, height = (
                roi[0] * image_width,
                roi[1] * image_height,
                roi[2] * image_width,
                roi[3] * image_height,
            )
        else:
            x, y, width, height = roi
    elif "center" in pot_config:
        center = numeric_list(pot_config["center"], 2, "center")
        fractional_center = units == "fraction" or values_are_fractional(center)
        cx = center[0] * image_width if fractional_center else center[0]
        cy = center[1] * image_height if fractional_center else center[1]

        if "roi_size" in pot_config:
            roi_size = numeric_list(pot_config["roi_size"], 2, "roi_size")
            fractional_size = units == "fraction" or values_are_fractional(roi_size)
            roi_width = roi_size[0] * image_width if fractional_size else roi_size[0]
            roi_height = roi_size[1] * image_height if fractional_size else roi_size[1]
        else:
            diameter_pixels = float(
                pot_config.get(
                    "pot_diameter_pixels",
                    camera_config.get("pot_diameter_pixels", 0.0),
                )
                or 0.0
            )
            if diameter_pixels <= 0:
                return None
            multiplier = float(pot_config.get("roi_diameter_multiplier", global_config["roi_diameter_multiplier"]))
            roi_width = diameter_pixels * multiplier
            roi_height = diameter_pixels * multiplier

        x = cx - roi_width / 2.0
        y = cy - roi_height / 2.0
        width = roi_width
        height = roi_height
    else:
        return None

    x_i = max(0, int(round(x)))
    y_i = max(0, int(round(y)))
    right = min(image_width, int(round(x + width)))
    bottom = min(image_height, int(round(y + height)))
    width_i = right - x_i
    height_i = bottom - y_i
    if width_i <= 2 or height_i <= 2:
        return None
    return x_i, y_i, width_i, height_i


def resolve_pot_diameter_pixels(
    pot_config: dict[str, Any],
    camera_config: dict[str, Any],
    global_config: dict[str, Any],
    roi: tuple[int, int, int, int] | None,
) -> tuple[float | None, str]:
    """Resolve pot diameter in pixels and return a note about the source."""

    for source, value in (
        ("pot_config", pot_config.get("pot_diameter_pixels")),
        ("camera_config", camera_config.get("pot_diameter_pixels")),
    ):
        if value is None:
            continue
        diameter = float(value)
        if diameter > 0:
            return diameter, f"pot_diameter_pixels_from_{source}"

    if roi is not None:
        _x, _y, width, height = roi
        multiplier = float(pot_config.get("roi_diameter_multiplier", global_config["roi_diameter_multiplier"]))
        if multiplier > 0:
            estimated = min(width, height) / multiplier
            return estimated, "pot_diameter_pixels_estimated_from_roi; verify_scale"

    return None, "missing_pot_diameter_pixels"


def image_blur_score(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def segment_leaf_mask(roi_bgr: np.ndarray, config: dict[str, Any]) -> SegmentationResult:
    """Segment green lettuce leaves in one ROI."""

    segmentation = config["segmentation"]
    hsv_lower = np.array(segmentation["hsv_green_lower"], dtype=np.uint8)
    hsv_upper = np.array(segmentation["hsv_green_upper"], dtype=np.uint8)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

    b, g, r = cv2.split(roi_bgr.astype(np.float32))
    excess_green = 2.0 * g - r - b
    exg_mask = (excess_green > float(segmentation["excess_green_threshold"])).astype(np.uint8) * 255

    combine_method = str(segmentation.get("combine_hsv_and_exg", "or")).lower()
    if combine_method == "and":
        raw_mask = cv2.bitwise_and(hsv_mask, exg_mask)
    else:
        raw_mask = cv2.bitwise_or(hsv_mask, exg_mask)

    kernel_size = max(1, int(segmentation.get("morph_kernel_size", 5)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=max(0, int(segmentation.get("morph_open_iterations", 1))),
    )
    cleaned = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=max(0, int(segmentation.get("morph_close_iterations", 2))),
    )

    contours, _hierarchy = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = float(roi_bgr.shape[0] * roi_bgr.shape[1])
    min_area = float(segmentation.get("min_leaf_contour_area_pixels", 50))
    max_area = roi_area * float(segmentation.get("max_leaf_contour_area_fraction", 0.90))

    used_contours: list[np.ndarray] = []
    rejected_contours: list[np.ndarray] = []
    filtered_mask = np.zeros(cleaned.shape, dtype=np.uint8)
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if min_area <= area <= max_area:
            used_contours.append(contour)
            cv2.drawContours(filtered_mask, [contour], -1, 255, thickness=-1)
        else:
            rejected_contours.append(contour)

    leaf_area_pixels = int(np.count_nonzero(filtered_mask))
    leaf_area_fraction = float(leaf_area_pixels) / roi_area if roi_area else 0.0
    raw_area = int(np.count_nonzero(raw_mask))
    retained_fraction = float(leaf_area_pixels) / float(raw_area) if raw_area else 0.0

    if leaf_area_pixels > 0:
        mean_saturation = float(np.mean(hsv[:, :, 1][filtered_mask > 0]))
    else:
        mean_saturation = 0.0
    saturation_score = clamp(mean_saturation / 120.0)

    reliability = config["reliability"]
    min_fraction = float(reliability["min_leaf_area_fraction_roi"])
    max_fraction = float(reliability["max_leaf_area_fraction_roi"])
    if min_fraction <= leaf_area_fraction <= max_fraction:
        coverage_score = 1.0
    elif leaf_area_fraction < min_fraction:
        coverage_score = clamp(leaf_area_fraction / max(min_fraction, 1e-9))
    else:
        coverage_score = clamp((1.0 - leaf_area_fraction) / max(1.0 - max_fraction, 1e-9))

    confidence = clamp(0.45 * retained_fraction + 0.35 * saturation_score + 0.20 * coverage_score)

    return SegmentationResult(
        mask=filtered_mask,
        used_contours=used_contours,
        rejected_contours=rejected_contours,
        leaf_area_pixels=leaf_area_pixels,
        confidence=round(confidence, 6),
        leaf_area_fraction_roi=round(leaf_area_fraction, 6),
    )


def base_measurement_row(
    capture_date: date,
    camera_key: str,
    pot_id: str,
    cultivar: str,
    selected_image_path: Path | None,
) -> dict[str, Any]:
    """Create a measurement row with blank numeric values."""

    return {
        "date": capture_date.isoformat(),
        "camera_id": camera_key,
        "pot_id": pot_id,
        "lettuce_cultivar": cultivar,
        "selected_image_path": str(selected_image_path) if selected_image_path else "",
        "leaf_area_pixels": np.nan,
        "leaf_area_square_inches": np.nan,
        "leaf_area_square_centimeters": np.nan,
        "pot_diameter_pixels": np.nan,
        "scale_pixels_per_inch": np.nan,
        "segmentation_confidence": np.nan,
        "reliability_flag": "unreliable",
        "reason_removed": "",
        "blur_laplacian_variance": np.nan,
        "roi_x": np.nan,
        "roi_y": np.nan,
        "roi_width": np.nan,
        "roi_height": np.nan,
        "leaf_area_fraction_roi": np.nan,
        "measurement_notes": "",
    }


def measure_one_pot(
    image_bgr: np.ndarray,
    image_path: Path,
    capture_date: date,
    camera_key: str,
    pot_config: dict[str, Any],
    camera_config: dict[str, Any],
    global_config: dict[str, Any],
    blur_variance: float,
) -> tuple[dict[str, Any], DebugPot | None]:
    """Measure one configured pot ROI."""

    pot_id = str(pot_config.get("pot_id", "unknown_pot"))
    cultivar = str(pot_config.get("cultivar", pot_config.get("lettuce_cultivar", "Unknown")))
    row = base_measurement_row(capture_date, camera_key, pot_id, cultivar, image_path)
    row["blur_laplacian_variance"] = round(float(blur_variance), 3)

    reasons: list[str] = []
    notes: list[str] = []

    roi = resolve_roi(pot_config, camera_config, global_config, image_bgr.shape)
    if roi is None:
        row["reason_removed"] = "pot_roi_missing_or_invalid"
        return row, None

    x, y, width, height = roi
    row.update({"roi_x": x, "roi_y": y, "roi_width": width, "roi_height": height})

    pot_diameter_pixels, diameter_note = resolve_pot_diameter_pixels(
        pot_config, camera_config, global_config, roi
    )
    notes.append(diameter_note)
    if pot_diameter_pixels is None or pot_diameter_pixels <= 0:
        reasons.append("scale_reference_missing")
    else:
        scale_pixels_per_inch = pot_diameter_pixels / float(global_config["pot_diameter_inches"])
        row["pot_diameter_pixels"] = round(float(pot_diameter_pixels), 3)
        row["scale_pixels_per_inch"] = round(float(scale_pixels_per_inch), 6)

    roi_bgr = image_bgr[y : y + height, x : x + width]
    result = segment_leaf_mask(roi_bgr, global_config)

    row["leaf_area_pixels"] = int(result.leaf_area_pixels)
    row["segmentation_confidence"] = result.confidence
    row["leaf_area_fraction_roi"] = result.leaf_area_fraction_roi

    if pot_diameter_pixels and pot_diameter_pixels > 0:
        scale_pixels_per_inch = pot_diameter_pixels / float(global_config["pot_diameter_inches"])
        leaf_area_sq_in = result.leaf_area_pixels / (scale_pixels_per_inch**2)
        row["leaf_area_square_inches"] = round(float(leaf_area_sq_in), 6)
        row["leaf_area_square_centimeters"] = round(float(leaf_area_sq_in * SQ_IN_TO_SQ_CM), 6)

    reliability = global_config["reliability"]
    if blur_variance < float(reliability["min_blur_laplacian_variance"]):
        reasons.append("image_blurry")
    if result.leaf_area_fraction_roi < float(reliability["min_leaf_area_fraction_roi"]):
        reasons.append("leaf_mask_too_small_or_pot_not_visible")
    if result.leaf_area_fraction_roi > float(reliability["max_leaf_area_fraction_roi"]):
        reasons.append("leaf_mask_too_large")
    if result.confidence < float(reliability["min_segmentation_confidence"]):
        reasons.append("low_segmentation_confidence")
    if cultivar.lower() == "unknown":
        reasons.append("cultivar_not_configured")
    if camera_config.get("mapping_verified") is False or pot_config.get("mapping_verified") is False:
        reasons.append("pot_mapping_not_verified")
    if "verify_scale" in diameter_note:
        notes.append("set explicit pot_diameter_pixels when ROI is not exactly pot diameter")

    row["reliability_flag"] = "unreliable" if reasons else "reliable"
    row["reason_removed"] = "; ".join(reasons)
    row["measurement_notes"] = "; ".join(notes)

    debug_pot = DebugPot(
        pot_id=pot_id,
        roi=roi,
        mask=result.mask,
        used_contours=result.used_contours,
        rejected_contours=result.rejected_contours,
        reliable=not reasons,
        reason=row["reason_removed"],
    )
    return row, debug_pot


def auto_detect_circular_pot_configs(image_bgr: np.ndarray, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Create rough pot ROIs from circular pot rims using Hough circles."""

    auto_config = config["auto_detection"]
    if not bool(auto_config.get("enabled", True)):
        return []

    image_height, image_width = image_bgr.shape[:2]
    min_dim = min(image_width, image_height)
    min_radius = int(auto_config.get("min_pot_radius_pixels") or max(10, round(min_dim * 0.052)))
    max_radius = int(auto_config.get("max_pot_radius_pixels") or max(min_radius + 5, round(min_dim * 0.095)))
    min_dist = int(auto_config.get("min_center_distance_pixels") or max(20, round(min_dim * 0.115)))
    padding = int(auto_config.get("pot_roi_padding_pixels", 8))
    max_pots = int(auto_config.get("max_auto_pots", 36))

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=float(auto_config.get("hough_dp", 1.2)),
        minDist=min_dist,
        param1=float(auto_config.get("hough_param1", 100)),
        param2=float(auto_config.get("hough_param2", 45)),
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []

    raw_circles = np.round(circles[0]).astype(int).tolist()
    accepted: list[tuple[int, int, int]] = []
    for cx, cy, radius in raw_circles:
        if radius <= 0:
            continue
        if cx + radius < 0 or cy + radius < 0 or cx - radius > image_width or cy - radius > image_height:
            continue
        too_close = any(math.hypot(cx - ax, cy - ay) < min_dist * 0.70 for ax, ay, _ar in accepted)
        if too_close:
            continue
        accepted.append((cx, cy, radius))
        if len(accepted) >= max_pots:
            break

    if len(accepted) > 6:
        median_radius = float(np.median([radius for _cx, _cy, radius in accepted]))
        row_tolerance = max(12.0, median_radius * 0.80)
        row_clusters: list[list[tuple[int, int, int]]] = []
        for circle in sorted(accepted, key=lambda item: item[1]):
            for cluster in row_clusters:
                cluster_center = float(np.mean([item[1] for item in cluster]))
                if abs(circle[1] - cluster_center) <= row_tolerance:
                    cluster.append(circle)
                    break
            else:
                row_clusters.append([circle])
        multi_pot_rows = [cluster for cluster in row_clusters if len(cluster) > 1]
        if len(multi_pot_rows) >= 2:
            accepted = [circle for cluster in multi_pot_rows for circle in cluster]

    accepted.sort(key=lambda circle: (circle[1], circle[0]))
    pots: list[dict[str, Any]] = []
    for index, (cx, cy, radius) in enumerate(accepted, start=1):
        x = max(0, cx - radius - padding)
        y = max(0, cy - radius - padding)
        right = min(image_width, cx + radius + padding)
        bottom = min(image_height, cy + radius + padding)
        pots.append(
            {
                "pot_id": f"auto_{index:03d}",
                "cultivar": "Unknown",
                "roi": [x, y, right - x, bottom - y],
                "pot_diameter_pixels": radius * 2,
                "auto_detected": True,
                "auto_detection_method": "hough_circles",
            }
        )
    return pots


def auto_detect_green_component_configs(image_bgr: np.ndarray, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Create rough fallback ROIs from green connected components."""

    auto_config = config["auto_detection"]
    if not bool(auto_config.get("enabled", True)):
        return []

    full_result = segment_leaf_mask(image_bgr, config)
    contours = sorted(full_result.used_contours, key=cv2.contourArea, reverse=True)
    max_pots = int(auto_config.get("max_auto_pots", 36))
    padding = int(auto_config.get("padding_pixels", 20))
    min_area = float(auto_config.get("min_contour_area_pixels", 500))
    image_height, image_width = image_bgr.shape[:2]

    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        x = max(0, x - padding)
        y = max(0, y - padding)
        right = min(image_width, x + width + 2 * padding)
        bottom = min(image_height, y + height + 2 * padding)
        boxes.append((x, y, right - x, bottom - y))
        if len(boxes) >= max_pots:
            break

    boxes.sort(key=lambda box: (box[1], box[0]))
    pots: list[dict[str, Any]] = []
    for index, box in enumerate(boxes, start=1):
        x, y, width, height = box
        pots.append(
            {
                "pot_id": f"auto_{index:03d}",
                "cultivar": "Unknown",
                "roi": [x, y, width, height],
                "pot_diameter_pixels": min(width, height),
                "auto_detected": True,
                "auto_detection_method": "green_components",
            }
        )
    return pots


def auto_detect_pot_configs(image_bgr: np.ndarray, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Create rough pot ROIs when a camera has no configured mapping.

    The primary fallback detects circular pot rims. If that fails, the script
    falls back to green connected components. Auto-detected rows are always
    marked unreliable later because cultivar identity and ROI calibration need
    user verification for final analysis.
    """

    method = str(config["auto_detection"].get("method", "hough_circles")).lower()
    if method in {"hough", "hough_circles", "circles"}:
        pots = auto_detect_circular_pot_configs(image_bgr, config)
        if pots:
            return pots
        return auto_detect_green_component_configs(image_bgr, config)
    if method in {"green", "green_components"}:
        return auto_detect_green_component_configs(image_bgr, config)
    if method in {"none", "disabled"}:
        return []
    raise ValueError(f"Unsupported auto_detection.method: {method}")


def draw_debug_image(image_bgr: np.ndarray, debug_pots: list[DebugPot], output_path: Path) -> None:
    """Save a side-by-side debug image with ROIs, masks, and contours."""

    annotated = image_bgr.copy()
    mask_overlay = image_bgr.copy()
    full_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)

    for pot in debug_pots:
        x, y, width, height = pot.roi
        color = (0, 180, 0) if pot.reliable else (0, 0, 220)
        cv2.rectangle(annotated, (x, y), (x + width, y + height), color, 2)
        cv2.putText(
            annotated,
            pot.pot_id,
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        roi_mask = full_mask[y : y + height, x : x + width]
        roi_mask[pot.mask > 0] = 255

        shifted_used = [contour + np.array([[[x, y]]], dtype=contour.dtype) for contour in pot.used_contours]
        shifted_rejected = [
            contour + np.array([[[x, y]]], dtype=contour.dtype) for contour in pot.rejected_contours
        ]
        cv2.drawContours(annotated, shifted_used, -1, (0, 255, 255), 2)
        cv2.drawContours(annotated, shifted_rejected, -1, (0, 0, 255), 1)

    mask_overlay[full_mask > 0] = (0, 220, 0)
    blended_mask = cv2.addWeighted(image_bgr, 0.55, mask_overlay, 0.45, 0)
    panel = np.hstack([annotated, blended_mask])

    cv2.putText(panel, "ROIs and contours", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(
        panel,
        "Leaf mask overlay",
        (image_bgr.shape[1] + 20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise OSError(f"OpenCV failed to write debug image: {output_path}")


def add_missing_image_rows(
    rows: list[dict[str, Any]],
    image_map: dict[tuple[date, str], Path],
    config: dict[str, Any],
) -> None:
    """Add explicit unreliable rows for configured pots missing a camera-day image."""

    all_dates = sorted({capture_date for capture_date, _camera_key in image_map})
    if not all_dates:
        return

    for camera_key in sorted(configured_camera_keys(config)):
        camera_config = get_camera_config(config, camera_key)
        pots = camera_config.get("pots", []) or []
        if not pots:
            continue
        for capture_date in all_dates:
            if (capture_date, camera_key) in image_map:
                continue
            for pot_config in pots:
                pot_id = str(pot_config.get("pot_id", "unknown_pot"))
                cultivar = str(pot_config.get("cultivar", pot_config.get("lettuce_cultivar", "Unknown")))
                row = base_measurement_row(capture_date, camera_key, pot_id, cultivar, None)
                row["reason_removed"] = "camera_day_image_missing"
                rows.append(row)


def apply_outlier_filter(df: pd.DataFrame, config: dict[str, Any], disabled: bool = False) -> pd.DataFrame:
    """Flag strong nearby-day outliers per camera/pot."""

    if disabled or not bool(config["reliability"].get("enable_outlier_filter", True)):
        return df
    if df.empty:
        return df

    reliability = config["reliability"]
    window_days = int(reliability.get("outlier_window_days", 5))
    min_neighbors = int(reliability.get("outlier_min_neighbors", 3))
    mad_threshold = float(reliability.get("outlier_mad_threshold", 5.0))
    min_abs = float(reliability.get("outlier_min_absolute_sq_in", 2.0))
    min_relative = float(reliability.get("outlier_min_relative_change", 0.60))

    df = df.copy()
    df["_date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    df["_area"] = pd.to_numeric(df["leaf_area_square_inches"], errors="coerce")

    reliable_mask = df["reliability_flag"].eq("reliable") & df["_area"].notna() & df["_date_dt"].notna()
    for (_camera_key, _pot_id), group in df[reliable_mask].groupby(["camera_id", "pot_id"]):
        group = group.sort_values("_date_dt")
        for row_index, row in group.iterrows():
            current_date = row["_date_dt"]
            current_area = float(row["_area"])
            within_window = group[
                (group.index != row_index)
                & ((group["_date_dt"] - current_date).abs().dt.days <= window_days)
            ]
            if len(within_window) < min_neighbors:
                continue

            neighbor_areas = within_window["_area"].astype(float).to_numpy()
            median = float(np.median(neighbor_areas))
            mad = float(np.median(np.abs(neighbor_areas - median)))
            diff = abs(current_area - median)

            if mad > 0:
                robust_sigma = 1.4826 * mad
                is_outlier = diff > mad_threshold * robust_sigma and diff > min_abs
            else:
                relative_limit = max(min_abs, abs(median) * min_relative)
                is_outlier = diff > relative_limit

            if is_outlier:
                df.at[row_index, "reliability_flag"] = "unreliable"
                df.at[row_index, "reason_removed"] = append_reason(
                    df.at[row_index, "reason_removed"], "outlier_vs_nearby_days"
                )

    return df.drop(columns=["_date_dt", "_area"])


def write_summary(df: pd.DataFrame, output_path: Path) -> None:
    """Write reliable cultivar averages by camera/date."""

    if df.empty:
        summary = pd.DataFrame(
            columns=[
                "date",
                "camera_id",
                "lettuce_cultivar",
                "number_of_reliable_pots",
                "mean_leaf_area_square_inches",
                "std_leaf_area_square_inches",
                "mean_leaf_area_square_centimeters",
                "std_leaf_area_square_centimeters",
            ]
        )
    else:
        reliable = df[
            df["reliability_flag"].eq("reliable")
            & df["lettuce_cultivar"].fillna("").str.lower().ne("unknown")
        ].copy()
        reliable["leaf_area_square_inches"] = pd.to_numeric(
            reliable["leaf_area_square_inches"], errors="coerce"
        )
        reliable["leaf_area_square_centimeters"] = pd.to_numeric(
            reliable["leaf_area_square_centimeters"], errors="coerce"
        )
        summary = (
            reliable.groupby(["date", "camera_id", "lettuce_cultivar"], as_index=False)
            .agg(
                number_of_reliable_pots=("pot_id", "count"),
                mean_leaf_area_square_inches=("leaf_area_square_inches", "mean"),
                std_leaf_area_square_inches=("leaf_area_square_inches", "std"),
                mean_leaf_area_square_centimeters=("leaf_area_square_centimeters", "mean"),
                std_leaf_area_square_centimeters=("leaf_area_square_centimeters", "std"),
            )
            .sort_values(["date", "camera_id", "lettuce_cultivar"])
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_path, index=False, na_rep="")


def estimate_leaf_area(args: argparse.Namespace) -> None:
    selected_dir = args.selected_dir.resolve()
    output_dir = args.output_dir.resolve()
    debug_dir = args.debug_dir.resolve()
    config = load_config(args.config_file.resolve())

    image_map = discover_selected_images(selected_dir)
    print(f"Discovered {len(image_map)} selected camera-day images under {selected_dir}")
    if not configured_camera_keys(config):
        print(
            "Warning: no active camera mappings found in config. "
            "Automatic detections will be marked unreliable and cultivar summaries will be empty."
        )

    rows: list[dict[str, Any]] = []
    attempted_images = 0
    images_with_measurements = 0
    configured_measurements = 0
    auto_measurements = 0

    for (capture_date, camera_key), image_path in sorted(image_map.items()):
        attempted_images += 1
        image_bgr = read_image(image_path)
        if image_bgr is None:
            camera_config = get_camera_config(config, camera_key)
            pots = camera_config.get("pots", []) or []
            if not pots:
                row = base_measurement_row(capture_date, camera_key, "", "", image_path)
                row["reason_removed"] = "selected_image_unreadable"
                rows.append(row)
            for pot_config in pots:
                row = base_measurement_row(
                    capture_date,
                    camera_key,
                    str(pot_config.get("pot_id", "unknown_pot")),
                    str(pot_config.get("cultivar", pot_config.get("lettuce_cultivar", "Unknown"))),
                    image_path,
                )
                row["reason_removed"] = "selected_image_unreadable"
                rows.append(row)
            continue

        camera_config = get_camera_config(config, camera_key)
        pot_configs = list(camera_config.get("pots", []) or [])
        used_auto_detection = False
        if not pot_configs:
            pot_configs = auto_detect_pot_configs(image_bgr, config)
            used_auto_detection = True

        if not pot_configs:
            row = base_measurement_row(capture_date, camera_key, "", "", image_path)
            row["reason_removed"] = "no_pot_mapping_for_camera"
            rows.append(row)
            continue

        images_with_measurements += 1
        blur_variance = image_blur_score(image_bgr)
        debug_pots: list[DebugPot] = []
        for pot_config in pot_configs:
            row, debug_pot = measure_one_pot(
                image_bgr=image_bgr,
                image_path=image_path,
                capture_date=capture_date,
                camera_key=camera_key,
                pot_config=pot_config,
                camera_config=camera_config,
                global_config=config,
                blur_variance=blur_variance,
            )
            if used_auto_detection:
                row["reliability_flag"] = "unreliable"
                row["reason_removed"] = append_reason(row["reason_removed"], "pot_mapping_auto_detected")
                method = pot_config.get("auto_detection_method", "auto")
                row["measurement_notes"] = append_reason(
                    row["measurement_notes"],
                    f"auto_detection_method={method}; add manual ROI/cultivar mapping for final analysis",
                )
                auto_measurements += 1
            else:
                configured_measurements += 1
            rows.append(row)
            if debug_pot is not None:
                debug_pot.reliable = row["reliability_flag"] == "reliable"
                debug_pot.reason = row["reason_removed"]
                debug_pots.append(debug_pot)

        if args.save_debug_images and debug_pots:
            debug_path = debug_dir / camera_key / f"{capture_date.isoformat()}_debug.jpg"
            draw_debug_image(image_bgr, debug_pots, debug_path)

        if attempted_images % 50 == 0:
            print(f"Processed {attempted_images} selected images...")

    add_missing_image_rows(rows, image_map, config)

    df = pd.DataFrame(rows, columns=MEASUREMENT_COLUMNS)
    df = apply_outlier_filter(df, config, disabled=args.no_outlier_filter)
    df = df.sort_values(["date", "camera_id", "pot_id"], na_position="last")

    output_dir.mkdir(parents=True, exist_ok=True)
    pot_csv = output_dir / "leaf_area_by_pot.csv"
    summary_csv = output_dir / "leaf_area_summary_by_camera.csv"
    df.to_csv(pot_csv, index=False, na_rep="")
    write_summary(df, summary_csv)

    reliable_count = int(df["reliability_flag"].eq("reliable").sum()) if not df.empty else 0
    unreliable_count = int(df["reliability_flag"].eq("unreliable").sum()) if not df.empty else 0

    print(f"Processed {attempted_images} selected images.")
    print(f"Images with configured or auto-detected pot measurements: {images_with_measurements}")
    print(f"Configured pot measurements: {configured_measurements}")
    print(f"Auto-detected fallback measurements: {auto_measurements}")
    print(f"Reliable measurements: {reliable_count}")
    print(f"Unreliable measurements: {unreliable_count}")
    if reliable_count == 0:
        print(
            "Warning: no reliable measurements were produced. "
            "Add verified camera/pot/cultivar mappings to the config to generate cultivar averages."
        )
    print(f"Pot-level CSV written to {pot_csv}")
    print(f"Summary CSV written to {summary_csv}")
    if args.save_debug_images:
        print(f"Debug images written under {debug_dir}")


def main() -> None:
    args = parse_args()
    estimate_leaf_area(args)


if __name__ == "__main__":
    main()
