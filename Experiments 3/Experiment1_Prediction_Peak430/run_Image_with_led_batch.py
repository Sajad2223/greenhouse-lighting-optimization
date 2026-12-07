#!/usr/bin/env python3
"""
run_Image_with_led_batch.py
---------------------------
Put this file NEXT TO Image_with_led_stable.py and run:

  python3 run_Image_with_led_batch.py --runs 10

What it does:
  - Runs Image_with_led_stable.py N times (as a subprocess)
  - Parses its stdout to detect per-camera OK/FAIL (and fail_reason when available)
  - Saves:
      * per-run logs
      * a step-by-step CSV of every camera result
      * a JSON summary
  - Prints a final failure count per camera

Notes:
  - This script assumes Image_with_led_stable.py prints lines like:
      === Pair 1: LED 1-2 -> CAM 1,2 ===
      [CAM 7] fail_reason=...
      [OK ] CAM 2 saved ...
      [FAIL] CAM 7 failed after ...
  - If Image_with_led_stable.py changes its log format, update the regex patterns below.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PAIR_RE = re.compile(r"^=== Pair (\d+): LED ([0-9]+-[0-9]+) -> CAM (\d+),(\d+) ===\s*$")
OK_RE   = re.compile(r"^\[OK \]\s+CAM (\d+)\s+saved\s+(.+)\s+\((\d+)\s+bytes\)\s*$")
FAIL_RE = re.compile(r"^\[FAIL\]\s+CAM (\d+)\s+failed\b.*$")
FAIL_REASON_RE = re.compile(r"^\[CAM (\d+)\]\s+fail_reason=(.+)\s*$")
JPEG_SANITY_FAIL_RE = re.compile(r"^\[CAM (\d+)\]\s+received bytes but failed JPEG sanity check.*$")


def now_label() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass
class StepRecord:
    run_idx: int
    pair_idx: Optional[int]
    module: Optional[str]
    cam_id: int
    status: str  # "OK" or "FAIL"
    reason: str
    image_path: str
    image_bytes: int
    timestamp: str


def run_once(
    run_idx: int,
    script_path: Path,
    python_exe: str,
    out_dir: Path,
    tee: bool = True,
    extra_args: Optional[List[str]] = None,
) -> Tuple[List[StepRecord], Dict[int, str], int]:
    """Run the stable script once and parse its stdout."""
    extra_args = extra_args or []
    cmd = [python_exe, str(script_path)] + extra_args

    log_file = out_dir / f"run_{run_idx:03d}.log"

    current_pair: Optional[int] = None
    current_module: Optional[str] = None

    last_reason_by_cam: Dict[int, str] = {}
    status_by_cam: Dict[int, str] = {}
    step_records: List[StepRecord] = []

    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    ) as proc, open(log_file, "w", encoding="utf-8") as lf:

        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            lf.write(line + "\n")
            if tee:
                print(line)

            m = PAIR_RE.match(line)
            if m:
                current_pair = int(m.group(1))
                current_module = m.group(2)
                continue

            m = FAIL_REASON_RE.match(line)
            if m:
                cam_id = int(m.group(1))
                last_reason_by_cam[cam_id] = m.group(2).strip()
                continue

            m = JPEG_SANITY_FAIL_RE.match(line)
            if m:
                cam_id = int(m.group(1))
                last_reason_by_cam[cam_id] = "jpeg_sanity_check_failed"
                continue

            m = OK_RE.match(line)
            if m:
                cam_id = int(m.group(1))
                img_path = m.group(2).strip()
                nbytes = int(m.group(3))
                status_by_cam[cam_id] = "OK"

                step_records.append(
                    StepRecord(
                        run_idx=run_idx,
                        pair_idx=current_pair,
                        module=current_module,
                        cam_id=cam_id,
                        status="OK",
                        reason="",
                        image_path=img_path,
                        image_bytes=nbytes,
                        timestamp=datetime.now().isoformat(timespec="seconds"),
                    )
                )
                continue

            m = FAIL_RE.match(line)
            if m:
                cam_id = int(m.group(1))
                status_by_cam[cam_id] = "FAIL"
                reason = last_reason_by_cam.get(cam_id, "")
                step_records.append(
                    StepRecord(
                        run_idx=run_idx,
                        pair_idx=current_pair,
                        module=current_module,
                        cam_id=cam_id,
                        status="FAIL",
                        reason=reason,
                        image_path="",
                        image_bytes=0,
                        timestamp=datetime.now().isoformat(timespec="seconds"),
                    )
                )
                continue

        proc.wait()

    return step_records, status_by_cam, proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10, help="How many times to run Image_with_led_stable.py")
    ap.add_argument("--script", type=str, default="Image_with_led_stable.py", help="Path to the stable script")
    ap.add_argument("--python", type=str, default=sys.executable, help="Python executable to run the stable script")
    ap.add_argument("--out", type=str, default="batch_runs", help="Output folder (created if missing)")
    ap.add_argument("--sleep", type=float, default=10.0, help="Seconds to sleep between runs")
    ap.add_argument("--no-tee", action="store_true", help="Do not print stable script output to console")
    args, extra = ap.parse_known_args()

    runs = args.runs
    if runs <= 0:
        print("ERROR: --runs must be >= 1")
        return 2

    script_path = Path(args.script)
    if not script_path.is_file():
        script_path = (Path(__file__).resolve().parent / args.script)
    if not script_path.is_file():
        print(f"ERROR: could not find stable script: {args.script}")
        return 2

    out_base = Path(args.out)
    out_dir = out_base / now_label()
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "steps.csv"
    summary_path = out_dir / "summary.json"

    fail_counts: Dict[int, int] = {i: 0 for i in range(1, 13)}
    seen_counts: Dict[int, int] = {i: 0 for i in range(1, 13)}
    returncodes: List[int] = []
    all_steps: List[StepRecord] = []

    print(f"[batch] stable script: {script_path}")
    print(f"[batch] runs: {runs}")
    print(f"[batch] output: {out_dir}")

    for run_idx in range(1, runs + 1):
        print("\n#############################")
        print(f"# RUN {run_idx}/{runs}")
        print("#############################")

        steps, status_by_cam, rc = run_once(
            run_idx=run_idx,
            script_path=script_path,
            python_exe=args.python,
            out_dir=out_dir,
            tee=(not args.no_tee),
            extra_args=extra,
        )
        returncodes.append(rc)
        all_steps.extend(steps)

        for cam_id, status in status_by_cam.items():
            if 1 <= cam_id <= 12:
                seen_counts[cam_id] += 1
                if status == "FAIL":
                    fail_counts[cam_id] += 1

        if rc != 0:
            print(f"[batch] WARNING: run {run_idx} exited with return code {rc}")

        if run_idx < runs and args.sleep > 0:
            time.sleep(args.sleep)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_idx", "pair_idx", "module", "cam_id", "status", "reason", "image_path", "image_bytes", "timestamp"])
        for s in all_steps:
            w.writerow([s.run_idx, s.pair_idx, s.module, s.cam_id, s.status, s.reason, s.image_path, s.image_bytes, s.timestamp])

    summary = {
        "runs": runs,
        "script": str(script_path),
        "created": datetime.now().isoformat(timespec="seconds"),
        "returncodes": returncodes,
        "per_camera": {
            str(cam_id): {
                "seen": seen_counts[cam_id],
                "fails": fail_counts[cam_id],
                "fail_rate": (fail_counts[cam_id] / seen_counts[cam_id]) if seen_counts[cam_id] > 0 else None,
            }
            for cam_id in range(1, 13)
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=============================")
    print("FINAL FAILURE COUNTS (per camera)")
    print("=============================")
    for cam_id in range(1, 13):
        seen = seen_counts[cam_id]
        fails = fail_counts[cam_id]
        if seen > 0:
            rate = 100.0 * fails / seen
            print(f"CAM {cam_id:2d}: fails {fails:3d} / {seen:3d}  ({rate:5.1f}%)")
        else:
            print(f"CAM {cam_id:2d}: no data (never reported OK/FAIL)")

    print(f"\n[batch] saved steps CSV: {csv_path}")
    print(f"[batch] saved summary JSON: {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
