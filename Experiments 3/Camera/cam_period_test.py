#!/usr/bin/env python3
"""
cam_period_test.py
------------------
"No light" periodic camera capture sweep.

What it does:
- Creates an output folder named: YYYY-MM-DD_no_light
  - If that folder already exists, it creates: YYYY-MM-DD_no_light_v1, _v2, ...
- Repeats the sweep N times (CONFIG["n_loops"])
- Each sweep captures one JPEG from CAM 1..12 (configurable) using:
  1) MQTT retained IP topic (e.g., greenhouse/cam/<id>/ip)
  2) HTTP GET http://<ip>/capture
- Saves images into the run folder with filenames that include loop + cam + timestamp.

Run:
- IDE: just run this file (uses CONFIG below)
- Terminal (optional overrides):
    python3 cam_period_test.py --n-loops 3 --cams 1-12

Dependencies:
  pip install requests paho-mqtt
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import requests
except Exception as e:  # pragma: no cover
    raise SystemExit(f"Missing dependency 'requests'. Install with: pip install requests\n{e}")

try:
    import paho.mqtt.client as mqtt
except Exception as e:  # pragma: no cover
    raise SystemExit(f"Missing dependency 'paho-mqtt'. Install with: pip install paho-mqtt\n{e}")


# ============================================================
# CONFIG (EDIT THIS)  <-- used when you run the file in an IDE
# ============================================================
CONFIG = {
    # Repeats of the full CAM sweep
    "n_loops": 5,

    # Cameras to capture (inclusive ranges supported)
    "cams": "1-12",  # supports: "1-12" or "1,2,5,7-9"

    # Output root directory (the dated folder is created inside this)
    "out_base_dir": str(Path(__file__).with_name("captures")),

    # Folder tag suffix (folder name becomes: YYYY-MM-DD_<tag>)
    "folder_tag": "no_light",

    # MQTT settings for retrieving retained camera IPs
    "mqtt_broker": "broker.hivemq.com",
    "mqtt_port": 1883,
    "mqtt_keepalive_s": 30,
    "mqtt_username": "",  # optional
    "mqtt_password": "",  # optional

    # Topic for each camera's retained IP
    # Example: greenhouse/cam/12/ip
    "cam_ip_topic_fmt": "greenhouse/cam/{cam_id}/ip",

    # How long to wait for IP topics on startup (seconds)
    "ip_wait_timeout_s": 20.0,

    # HTTP capture endpoint on each camera
    "capture_path": "/capture",

    # Capture retries
    "http_attempts": 4,
    "double_shot": True,        # if True: on failure, immediately try a second GET
    "double_shot_delay_s": 0.4,  # delay between the two quick GETs
    "http_timeout_s": 100.0,      # requests timeout (seconds)

    # Pauses
    "pause_between_cams_s": 3.0,
    "pause_between_loops_s": 0.0,

    # Logging / CSV
    "write_csv": True,
    "csv_name": "cam_capture_results.csv",

    # If True, prints status for each capture
    "print_each_capture": True,
}


# --------------------------
# Helpers
# --------------------------
def parse_cam_list(spec: str) -> List[int]:
    """
    spec examples:
      "1-12"
      "1,2,5,7-9"
      "3"
    Returns sorted unique list.
    """
    spec = (spec or "").strip()
    if not spec:
        raise ValueError("Empty camera list")

    cams = set()
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for p in parts:
        if "-" in p:
            a, b = p.split("-", 1)
            a = int(a.strip())
            b = int(b.strip())
            lo, hi = (a, b) if a <= b else (b, a)
            for k in range(lo, hi + 1):
                cams.add(k)
        else:
            cams.add(int(p))
    return sorted(cams)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def make_run_folder(base_dir: Path, *, tag: str) -> Path:
    """
    Creates a folder named YYYY-MM-DD_<tag>.
    If it already exists, uses _v1, _v2, ...
    """
    date_str = datetime.now().strftime("%Y-%m-%d")
    base_name = f"{date_str}_{tag}"
    candidate = base_dir / base_name
    if not candidate.exists():
        ensure_dir(candidate)
        return candidate

    # If repeated, create v1, v2, ...
    for v in range(1, 10_000):
        cand = base_dir / f"{base_name}_v{v}"
        if not cand.exists():
            ensure_dir(cand)
            return cand

    raise RuntimeError("Could not create a unique run folder (too many versions).")


def is_valid_jpeg(data: bytes, *, min_bytes: int = 1500) -> bool:
    if not data or len(data) < min_bytes:
        return False
    return data.startswith(b"\xff\xd8") and data.rstrip().endswith(b"\xff\xd9")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def safe_ip_from_payload(payload: str) -> str:
    """
    Accepts either:
      "192.168.1.20"
      "http://192.168.1.20"
      "192.168.1.20:80"
    Returns host[:port] without scheme.
    """
    s = (payload or "").strip()
    s = re.sub(r"^\s*https?://", "", s, flags=re.IGNORECASE)
    s = s.strip().strip("/")
    return s


@dataclass
class CaptureResult:
    loop_idx: int
    cam_id: int
    ok: bool
    ip: str
    elapsed_s: float
    filename: str
    note: str


# --------------------------
# MQTT IP resolver
# --------------------------
class CamIpResolver:
    def __init__(
        self,
        *,
        broker: str,
        port: int,
        keepalive_s: int,
        username: str,
        password: str,
        topic_fmt: str,
    ) -> None:
        self.broker = broker
        self.port = int(port)
        self.keepalive_s = int(keepalive_s)
        self.username = (username or "").strip()
        self.password = (password or "").strip()
        self.topic_fmt = topic_fmt

        self._client = mqtt.Client()
        if self.username:
            self._client.username_pw_set(self.username, self.password)

        self._ips: Dict[int, str] = {}
        self._connected = False

        def on_connect(client, userdata, flags, rc):
            self._connected = (rc == 0)

        def on_message(client, userdata, msg):
            try:
                payload = msg.payload.decode("utf-8", errors="ignore").strip()
            except Exception:
                payload = ""
            if not payload:
                return

            # Try to extract cam_id from the topic using the provided fmt.
            # We expect fmt like ".../{cam_id}/..." so find the first integer in the topic.
            m = re.search(r"(\d+)", msg.topic)
            if not m:
                return
            cam_id = int(m.group(1))
            self._ips[cam_id] = safe_ip_from_payload(payload)

        self._client.on_connect = on_connect
        self._client.on_message = on_message

    def connect_and_subscribe(self, cam_ids: List[int]) -> None:
        self._client.connect(self.broker, self.port, keepalive=self.keepalive_s)
        self._client.loop_start()
        # Subscribe to all needed topics
        for cid in cam_ids:
            topic = self.topic_fmt.format(cam_id=cid)
            self._client.subscribe(topic, qos=0)

    def wait_for_ips(self, cam_ids: List[int], timeout_s: float) -> Dict[int, str]:
        deadline = time.time() + float(timeout_s)
        needed = set(cam_ids)
        while time.time() < deadline:
            if needed.issubset(self._ips.keys()):
                break
            time.sleep(0.05)
        return {cid: self._ips.get(cid, "") for cid in cam_ids}

    def get_ip(self, cam_id: int) -> str:
        return self._ips.get(cam_id, "")

    def close(self) -> None:
        try:
            self._client.loop_stop()
        except Exception:
            pass
        try:
            self._client.disconnect()
        except Exception:
            pass


# --------------------------
# Capture
# --------------------------
def capture_one(
    *,
    session: requests.Session,
    ip: str,
    capture_path: str,
    attempts: int,
    double_shot: bool,
    double_shot_delay_s: float,
    timeout_s: float,
) -> Tuple[bool, float, bytes, str]:
    """
    Returns (ok, elapsed_s, jpeg_bytes, note)
    """
    url = f"http://{ip}{capture_path}"
    t0 = time.time()

    last_note = "unknown_error"
    for k in range(1, int(attempts) + 1):
        try:
            r = session.get(url, timeout=timeout_s)
            data = r.content or b""
            if r.status_code == 200 and is_valid_jpeg(data):
                return True, time.time() - t0, data, "ok"
            last_note = f"http{r.status_code}_badjpeg={not is_valid_jpeg(data)} bytes={len(data)}"
        except Exception as e:
            last_note = f"{type(e).__name__}: {e}"

        if double_shot:
            try:
                time.sleep(float(double_shot_delay_s))
                r2 = session.get(url, timeout=timeout_s)
                data2 = r2.content or b""
                if r2.status_code == 200 and is_valid_jpeg(data2):
                    return True, time.time() - t0, data2, "ok(double_shot)"
                last_note = f"double_http{r2.status_code}_badjpeg={not is_valid_jpeg(data2)} bytes={len(data2)}"
            except Exception as e:
                last_note = f"double_{type(e).__name__}: {e}"

        # Backoff
        if k < int(attempts):
            time.sleep(0.3 * (2 ** (k - 1)) + random.uniform(0.0, 0.2))

    return False, time.time() - t0, b"", last_note


# --------------------------
# Args parsing with CONFIG fallback
# --------------------------
def parse_args_with_config() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    ap.add_argument("--n-loops", type=int, default=None, help="Number of full sweeps over all cameras")
    ap.add_argument("--cams", type=str, default=None, help='Camera list/range: "1-12" or "1,2,5,7-9"')
    ap.add_argument("--out-base-dir", type=str, default=None, help="Base directory for run folder")

    ap.add_argument("--mqtt-broker", type=str, default=None)
    ap.add_argument("--mqtt-port", type=int, default=None)
    ap.add_argument("--cam-ip-topic-fmt", type=str, default=None)

    ap.add_argument("--capture-path", type=str, default=None)
    ap.add_argument("--http-attempts", type=int, default=None)
    ap.add_argument("--http-timeout-s", type=float, default=None)

    ap.add_argument("--pause-between-cams-s", type=float, default=None)
    ap.add_argument("--pause-between-loops-s", type=float, default=None)

    ap.add_argument("--write-csv", action="store_true", default=None)
    ap.add_argument("--no-write-csv", action="store_false", dest="write_csv", default=None)

    args = ap.parse_args()

    def pick(arg_val, cfg_key):
        return arg_val if arg_val is not None else CONFIG[cfg_key]

    args.n_loops = int(pick(args.n_loops, "n_loops"))
    if args.n_loops <= 0:
        raise SystemExit("--n-loops must be >= 1 (or set CONFIG['n_loops'])")

    args.cams = pick(args.cams, "cams")
    args.out_base_dir = pick(args.out_base_dir, "out_base_dir")

    args.mqtt_broker = pick(args.mqtt_broker, "mqtt_broker")
    args.mqtt_port = int(pick(args.mqtt_port, "mqtt_port"))
    args.cam_ip_topic_fmt = pick(args.cam_ip_topic_fmt, "cam_ip_topic_fmt")

    args.capture_path = pick(args.capture_path, "capture_path")
    args.http_attempts = int(pick(args.http_attempts, "http_attempts"))
    args.http_timeout_s = float(pick(args.http_timeout_s, "http_timeout_s"))

    args.pause_between_cams_s = float(pick(args.pause_between_cams_s, "pause_between_cams_s"))
    args.pause_between_loops_s = float(pick(args.pause_between_loops_s, "pause_between_loops_s"))

    args.write_csv = bool(pick(args.write_csv, "write_csv"))

    return args


# --------------------------
# Main
# --------------------------
def main() -> int:
    args = parse_args_with_config()

    cams = parse_cam_list(args.cams)

    out_base_dir = Path(args.out_base_dir).expanduser().resolve()
    ensure_dir(out_base_dir)

    run_dir = make_run_folder(out_base_dir, tag=str(CONFIG["folder_tag"]))
    print(f"[OUT] {run_dir}")

    # Setup MQTT IP resolver
    resolver = CamIpResolver(
        broker=str(args.mqtt_broker),
        port=int(args.mqtt_port),
        keepalive_s=int(CONFIG["mqtt_keepalive_s"]),
        username=str(CONFIG["mqtt_username"]),
        password=str(CONFIG["mqtt_password"]),
        topic_fmt=str(args.cam_ip_topic_fmt),
    )
    resolver.connect_and_subscribe(cams)

    ip_map = resolver.wait_for_ips(cams, timeout_s=float(CONFIG["ip_wait_timeout_s"]))
    missing = [cid for cid, ip in ip_map.items() if not ip]
    if missing:
        print(f"[WARN] Missing retained IP for cams: {missing}. Will still attempt capture and re-check as needed.")

    session = requests.Session()

    results: List[CaptureResult] = []

    for loop_idx in range(1, int(args.n_loops) + 1):
        print(f"\n==================== Loop {loop_idx}/{args.n_loops} ====================")

        for cam_id in cams:
            # Use cached IP; if missing, wait a little and try again
            ip = resolver.get_ip(cam_id) or ip_map.get(cam_id, "")
            if not ip:
                # give it a short extra wait in case retained arrives late
                ip_map2 = resolver.wait_for_ips([cam_id], timeout_s=3.0)
                ip = ip_map2.get(cam_id, "") or resolver.get_ip(cam_id)

            tstamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"loop{loop_idx:03d}_cam{cam_id:02d}_{tstamp}.jpg"
            out_path = run_dir / filename

            if not ip:
                res = CaptureResult(
                    loop_idx=loop_idx,
                    cam_id=cam_id,
                    ok=False,
                    ip="",
                    elapsed_s=0.0,
                    filename=filename,
                    note="missing_ip",
                )
                results.append(res)
                if CONFIG["print_each_capture"]:
                    print(f"[FAIL] loop={loop_idx:03d} cam={cam_id:02d} ip=? -> missing_ip")
                if args.pause_between_cams_s > 0:
                    time.sleep(args.pause_between_cams_s)
                continue

            ok, elapsed, jpeg_bytes, note = capture_one(
                session=session,
                ip=ip,
                capture_path=str(args.capture_path),
                attempts=int(args.http_attempts),
                double_shot=bool(CONFIG["double_shot"]),
                double_shot_delay_s=float(CONFIG["double_shot_delay_s"]),
                timeout_s=float(args.http_timeout_s),
            )

            if ok:
                try:
                    atomic_write_bytes(out_path, jpeg_bytes)
                except Exception as e:
                    ok = False
                    note = f"save_error: {type(e).__name__}: {e}"

            res = CaptureResult(
                loop_idx=loop_idx,
                cam_id=cam_id,
                ok=bool(ok),
                ip=str(ip),
                elapsed_s=float(elapsed),
                filename=filename,
                note=str(note),
            )
            results.append(res)

            if CONFIG["print_each_capture"]:
                status = "OK" if ok else "FAIL"
                print(f"[{status}] loop={loop_idx:03d} cam={cam_id:02d} ip={ip} t={elapsed:.2f}s file={filename} note={note}")

            if args.pause_between_cams_s > 0:
                time.sleep(args.pause_between_cams_s)

        if args.pause_between_loops_s > 0 and loop_idx < int(args.n_loops):
            time.sleep(args.pause_between_loops_s)

    # Summary
    failures: Dict[int, int] = {cid: 0 for cid in cams}
    totals: Dict[int, int] = {cid: 0 for cid in cams}
    for r in results:
        totals[r.cam_id] += 1
        if not r.ok:
            failures[r.cam_id] += 1

    print("\n######################### SUMMARY #########################")
    for cid in cams:
        f = failures.get(cid, 0)
        t = totals.get(cid, 0)
        rate = (100.0 * f / t) if t else 0.0
        print(f"  CAM{cid:02d}: {t - f}/{t} ok | {f} fail ({rate:.1f}%)")

    # CSV
    if bool(CONFIG["write_csv"]) and bool(args.write_csv):
        csv_path = run_dir / str(CONFIG["csv_name"])
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["loop", "cam_id", "ok", "ip", "elapsed_s", "filename", "note"])
                for r in results:
                    w.writerow([r.loop_idx, r.cam_id, int(r.ok), r.ip, f"{r.elapsed_s:.3f}", r.filename, r.note])
            print(f"\n[CSV] Wrote {len(results)} rows -> {csv_path}")
        except Exception as e:
            print(f"[WARN] Could not write CSV: {type(e).__name__}: {e}")

    resolver.close()
    session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
