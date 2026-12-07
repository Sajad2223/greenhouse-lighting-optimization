#!/usr/bin/env python3
"""Select the best daily greenhouse image for each camera.

The script recursively scans the input directory and an optional captures
directory, parses each image filename/path for a date and camera ID, scores
image quality, and writes one selected JPEG per camera per day.

Filename parsing is intentionally isolated in ``parse_image_metadata`` and the
helper functions above it. Edit those functions if your camera software changes
the naming convention.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DEFAULT_EXCLUDED_DIRS = {
    "__pycache__",
    ".git",
    "selected_images",
    "debug_leaf_masks",
}


@dataclass(frozen=True)
class ParsedMetadata:
    """Date/camera information parsed from an image path."""

    capture_date: date | None
    camera_id: int | None
    sweep: str | None
    capture_time: str | None
    notes: str


@dataclass
class ImageQuality:
    """Quality metrics and aggregate score for an image."""

    readable: bool
    score: float
    blur_score: float
    exposure_score: float
    contrast_score: float
    resolution_score: float
    green_fraction: float
    width: int
    height: int
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select the best daily image for each camera from greenhouse sweeps."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="Root directory to scan recursively. Default: current directory.",
    )
    parser.add_argument(
        "--captures-dir",
        type=Path,
        default=Path("captures"),
        help="Additional captures directory to scan. Default: ./captures.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("selected_images"),
        help="Directory where selected images are written. Default: selected_images.",
    )
    parser.add_argument(
        "--log-csv",
        type=Path,
        default=Path("selected_image_log.csv"),
        help="CSV log path. Default: selected_image_log.csv.",
    )
    parser.add_argument(
        "--camera-count",
        type=int,
        default=12,
        help="Expected number of cameras. Used for warnings only. Default: 12.",
    )
    parser.add_argument(
        "--use-file-mtime-for-missing-date",
        action="store_true",
        help=(
            "Use file modification date when no date can be parsed from the "
            "filename or parent folders. Disabled by default to avoid hidden assumptions."
        ),
    )
    parser.add_argument(
        "--preserve-metadata-in-name",
        action="store_true",
        help=(
            "Name selected files like YYYY-MM-DD_sweep005_052457.jpg. "
            "Default keeps the requested YYYY-MM-DD.jpg structure."
        ),
    )
    parser.add_argument(
        "--min-green-fraction",
        type=float,
        default=0.002,
        help="Apply a small quality penalty below this green-pixel fraction. Default: 0.002.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Score and log images without writing selected image files.",
    )
    return parser.parse_args()


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def parse_date_from_text(text: str) -> date | None:
    """Parse common date forms from text.

    Supported examples:
    - 2026-04-02
    - 20260402

    Adjust this helper if your filename contains another date format such as
    MMDDYYYY or a greenhouse-specific run ID.
    """

    for match in re.finditer(r"(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)", text):
        year, month, day = (int(group) for group in match.groups())
        try:
            return date(year, month, day)
        except ValueError:
            continue
    return None


def parse_camera_id_from_text(text: str) -> int | None:
    """Parse camera ID from text.

    Default patterns handle names such as CAM3, CAM03, camera_03, and camera-3.
    Edit this helper if your camera IDs are encoded as module positions or IPs.
    """

    patterns = [
        # Negative lookarounds avoid treating surrounding letters/digits as
        # part of the camera token while still allowing underscores after the
        # number, e.g. CAM12_20260304 and loop004_cam03_20260327.
        r"(?i)(?<![A-Za-z0-9])CAM(?:ERA)?[_\-\s]?0?(\d{1,2})(?!\d)",
        r"(?i)(?<![A-Za-z0-9])camera[_\-\s]?0?(\d{1,2})(?!\d)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            camera_id = int(match.group(1))
            if 1 <= camera_id <= 99:
                return camera_id
    return None


def parse_sweep_from_text(text: str) -> str | None:
    """Parse optional sweep metadata such as sweep005."""

    match = re.search(r"(?i)(?<![A-Za-z0-9])(?:sweep|loop)[_\-\s]?(\d{1,4})(?!\d)", text)
    if not match:
        return None
    return f"sweep{int(match.group(1)):03d}"


def parse_time_from_text(text: str) -> str | None:
    """Parse optional capture time as HHMMSS.

    The common local pattern is CAM3_20260402_052457_700.jpg. This function
    looks for a six-digit time after a parsed date. Adjust here if your files
    include timezone offsets or different separators.
    """

    patterns = [
        r"20\d{2}[-_]?[01]\d[-_]?[0-3]\d[_\-\s]?([0-2]\d[0-5]\d[0-5]\d)",
        r"(?<!\d)([0-2]\d[0-5]\d[0-5]\d)(?!\d)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def parse_image_metadata(path: Path, use_file_mtime_for_missing_date: bool = False) -> ParsedMetadata:
    """Parse date, camera ID, sweep, and time from a path.

    This is the main customization point for new filename conventions. The
    default parser inspects both the file stem and all parent folder names, so
    date folders such as ``2026-04-02_v_2`` are supported even for files named
    ``latest_CAM8.jpg``.
    """

    path_text = " ".join([path.stem, *path.parts])
    capture_date = parse_date_from_text(path_text)
    camera_id = parse_camera_id_from_text(path_text)
    sweep = parse_sweep_from_text(path_text)
    capture_time = parse_time_from_text(path_text)
    notes: list[str] = []

    if capture_date is None and use_file_mtime_for_missing_date:
        capture_date = datetime.fromtimestamp(path.stat().st_mtime).date()
        notes.append("date_from_file_mtime")
    elif capture_date is None:
        notes.append("missing_date")

    if camera_id is None:
        notes.append("missing_camera_id")

    return ParsedMetadata(
        capture_date=capture_date,
        camera_id=camera_id,
        sweep=sweep,
        capture_time=capture_time,
        notes="; ".join(notes),
    )


def should_skip_path(path: Path, root: Path, excluded_dirs: set[str]) -> bool:
    """Return True when an image path is inside generated or ignored folders."""

    try:
        relative_parts = path.relative_to(root).parts
    except ValueError:
        relative_parts = path.parts
    return any(part in excluded_dirs for part in relative_parts)


def iter_image_files(input_dir: Path, captures_dir: Path, output_dir: Path) -> Iterable[Path]:
    """Yield image files from the input tree and captures directory without duplicates."""

    roots = [input_dir.resolve()]
    captures_resolved = captures_dir.resolve()
    captures_already_under_input = False
    if captures_resolved.exists():
        try:
            captures_resolved.relative_to(roots[0])
            captures_already_under_input = True
        except ValueError:
            captures_already_under_input = False
    if captures_resolved.exists() and captures_resolved not in roots and not captures_already_under_input:
        roots.append(captures_resolved)

    excluded_dirs = set(DEFAULT_EXCLUDED_DIRS)
    excluded_dirs.add(output_dir.name)

    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            print(f"Warning: scan root does not exist and will be skipped: {root}")
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            if should_skip_path(resolved, root, excluded_dirs):
                continue
            seen.add(resolved)
            yield resolved


def read_image(path: Path) -> np.ndarray | None:
    """Read an image with OpenCV, returning None for unreadable files."""

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def estimate_green_fraction(image_bgr: np.ndarray) -> float:
    """Estimate green plant area fraction for optional scoring penalty."""

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Broad lettuce-green threshold. Tune these values for your greenhouse
    # lighting if good images are being penalized.
    lower_green = np.array([25, 35, 30], dtype=np.uint8)
    upper_green = np.array([95, 255, 255], dtype=np.uint8)
    hsv_mask = cv2.inRange(hsv, lower_green, upper_green)

    b, g, r = cv2.split(image_bgr.astype(np.float32))
    excess_green = 2.0 * g - r - b
    exg_mask = excess_green > 20.0
    combined = (hsv_mask > 0) | exg_mask
    return float(np.count_nonzero(combined)) / float(combined.size)


def score_image_quality(path: Path, min_green_fraction: float) -> ImageQuality:
    """Compute robust image-quality metrics and an aggregate score."""

    image = read_image(path)
    if image is None:
        return ImageQuality(
            readable=False,
            score=-math.inf,
            blur_score=0.0,
            exposure_score=0.0,
            contrast_score=0.0,
            resolution_score=0.0,
            green_fraction=0.0,
            width=0,
            height=0,
            reason="unreadable_or_corrupted",
        )

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_score = clamp(laplacian_variance / 500.0)

    mean_intensity = float(np.mean(gray))
    dark_fraction = float(np.mean(gray < 20))
    bright_fraction = float(np.mean(gray > 235))
    mean_score = 1.0 - abs(mean_intensity - 127.5) / 127.5
    saturation_penalty = clamp((dark_fraction + bright_fraction) / 0.35)
    exposure_score = clamp(mean_score * (1.0 - 0.7 * saturation_penalty))

    contrast = float(np.std(gray))
    contrast_score = clamp(contrast / 64.0)

    megapixels = (width * height) / 1_000_000.0
    resolution_score = clamp(math.sqrt(megapixels) / math.sqrt(12.0))

    green_fraction = estimate_green_fraction(image)
    green_penalty = 0.0
    if green_fraction < min_green_fraction:
        green_penalty = clamp((min_green_fraction - green_fraction) / max(min_green_fraction, 1e-9))

    score = (
        0.35 * blur_score
        + 0.25 * exposure_score
        + 0.20 * contrast_score
        + 0.15 * resolution_score
        + 0.05 * clamp(green_fraction / 0.03)
    )
    score -= 0.10 * green_penalty

    concerns: list[str] = []
    if blur_score < 0.20:
        concerns.append("possibly_blurry")
    if exposure_score < 0.25:
        concerns.append("poor_exposure")
    if contrast_score < 0.20:
        concerns.append("low_contrast")
    if green_fraction < min_green_fraction:
        concerns.append("very_little_green_area")

    return ImageQuality(
        readable=True,
        score=round(float(score), 6),
        blur_score=round(float(laplacian_variance), 3),
        exposure_score=round(float(exposure_score), 6),
        contrast_score=round(float(contrast_score), 6),
        resolution_score=round(float(resolution_score), 6),
        green_fraction=round(float(green_fraction), 6),
        width=width,
        height=height,
        reason="; ".join(concerns) if concerns else "quality_ok",
    )


def build_output_name(capture_date: date, metadata: ParsedMetadata, preserve_metadata: bool) -> str:
    """Build the selected JPEG filename."""

    base = capture_date.isoformat()
    if preserve_metadata:
        extras = [item for item in (metadata.sweep, metadata.capture_time) if item]
        if extras:
            base = f"{base}_{'_'.join(extras)}"
    return f"{base}.jpg"


def write_selected_image(source_path: Path, selected_path: Path) -> None:
    """Write selected image as a JPEG, converting formats when needed."""

    selected_path.parent.mkdir(parents=True, exist_ok=True)
    image = read_image(source_path)
    if image is None:
        raise ValueError(f"Cannot write unreadable selected image: {source_path}")
    ok = cv2.imwrite(str(selected_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise OSError(f"OpenCV failed to write selected image: {selected_path}")


def make_log_row(
    path: Path,
    metadata: ParsedMetadata,
    quality: ImageQuality,
    selected_path: Path | None,
    status: str,
    reason: str,
) -> dict[str, object]:
    """Create one CSV row for a candidate image."""

    return {
        "date": metadata.capture_date.isoformat() if metadata.capture_date else "",
        "camera_id": f"camera_{metadata.camera_id:02d}" if metadata.camera_id else "",
        "selected_image_path": str(selected_path) if selected_path else "",
        "original_image_path": str(path),
        "image_quality_score": quality.score if math.isfinite(quality.score) else "",
        "blur_score": quality.blur_score,
        "exposure_score": quality.exposure_score,
        "contrast_score": quality.contrast_score,
        "resolution_score": quality.resolution_score,
        "green_fraction": quality.green_fraction,
        "width": quality.width,
        "height": quality.height,
        "readable": quality.readable,
        "status": status,
        "reason": reason,
        "parser_notes": metadata.notes,
        "sweep": metadata.sweep or "",
        "capture_time": metadata.capture_time or "",
    }


def write_log_csv(rows: list[dict[str, object]], csv_path: Path) -> None:
    """Write the selection/rejection log CSV."""

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "date",
        "camera_id",
        "selected_image_path",
        "original_image_path",
        "image_quality_score",
        "blur_score",
        "exposure_score",
        "contrast_score",
        "resolution_score",
        "green_fraction",
        "width",
        "height",
        "readable",
        "status",
        "reason",
        "parser_notes",
        "sweep",
        "capture_time",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def select_best_images(args: argparse.Namespace) -> None:
    input_dir = args.input_dir.resolve()
    captures_dir = args.captures_dir.resolve()
    output_dir = args.output_dir.resolve()
    log_csv = args.log_csv.resolve()

    print(f"Scanning images under {input_dir}")
    if captures_dir.exists():
        print(f"Also scanning captures directory {captures_dir}")

    grouped: dict[tuple[date, int], list[tuple[Path, ParsedMetadata, ImageQuality]]] = defaultdict(list)
    skipped_rows: list[dict[str, object]] = []
    total_images = 0

    empty_quality = ImageQuality(
        readable=False,
        score=-math.inf,
        blur_score=0.0,
        exposure_score=0.0,
        contrast_score=0.0,
        resolution_score=0.0,
        green_fraction=0.0,
        width=0,
        height=0,
        reason="not_scored",
    )

    for path in iter_image_files(input_dir, captures_dir, output_dir):
        total_images += 1
        metadata = parse_image_metadata(path, args.use_file_mtime_for_missing_date)
        if metadata.capture_date is None or metadata.camera_id is None:
            reason = metadata.notes or "metadata_parse_failed"
            skipped_rows.append(make_log_row(path, metadata, empty_quality, None, "skipped", reason))
            continue

        quality = score_image_quality(path, args.min_green_fraction)
        if not quality.readable:
            skipped_rows.append(make_log_row(path, metadata, quality, None, "skipped", quality.reason))
            continue
        grouped[(metadata.capture_date, metadata.camera_id)].append((path, metadata, quality))

        if total_images % 250 == 0:
            print(f"Scored {total_images} image files...")

    print(f"Found {total_images} image files.")
    print(f"Grouped readable images into {len(grouped)} camera-day groups.")

    rows: list[dict[str, object]] = []
    rows.extend(skipped_rows)
    selected_count = 0
    missing_camera_days: list[str] = []

    for (capture_date, camera_id), candidates in sorted(grouped.items()):
        selected_path, selected_metadata, selected_quality = max(
            candidates,
            key=lambda item: (
                item[2].score,
                item[2].blur_score,
                item[2].exposure_score,
                item[2].width * item[2].height,
            ),
        )
        camera_folder = output_dir / f"camera_{camera_id:02d}"
        output_name = build_output_name(capture_date, selected_metadata, args.preserve_metadata_in_name)
        selected_output_path = camera_folder / output_name

        if not args.dry_run:
            write_selected_image(selected_path, selected_output_path)

        selected_count += 1
        for candidate_path, metadata, quality in candidates:
            is_selected = candidate_path == selected_path
            status = "selected" if is_selected else "rejected"
            reason = (
                f"selected_best_of_{len(candidates)}_candidates; {quality.reason}"
                if is_selected
                else f"lower_quality_than_selected; {quality.reason}"
            )
            rows.append(
                make_log_row(
                    candidate_path,
                    metadata,
                    quality,
                    selected_output_path,
                    status,
                    reason,
                )
            )

    dates = sorted({capture_date for capture_date, _camera_id in grouped})
    for capture_date in dates:
        present_cameras = {camera_id for day, camera_id in grouped if day == capture_date}
        for camera_id in range(1, args.camera_count + 1):
            if camera_id not in present_cameras:
                missing_camera_days.append(f"{capture_date.isoformat()}:camera_{camera_id:02d}")

    write_log_csv(rows, log_csv)

    print(f"Selected {selected_count} camera-day images.")
    if args.dry_run:
        print("Dry run enabled: selected images were not written.")
    else:
        print(f"Selected images written under {output_dir}")
    print(f"Selection log written to {log_csv}")
    if missing_camera_days:
        preview = ", ".join(missing_camera_days[:20])
        suffix = "..." if len(missing_camera_days) > 20 else ""
        print(f"Warning: missing camera-day groups: {preview}{suffix}")


def main() -> None:
    args = parse_args()
    select_best_images(args)


if __name__ == "__main__":
    main()
