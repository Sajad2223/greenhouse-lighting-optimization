#!/usr/bin/env python3
"""
cam.py
------
Robust ESP32-CAM receiver:
- MQTT: read retained IP only (greenhouse/cam/<CAM_ID>/ip)
- HTTP: GET /capture to download JPEG
- If capture fails: "double-shot" (two requests with delay) + multi-attempt retry w/ backoff
- Validates JPEG bytes, saves atomically, optional latest copy

Run from IDE (no args): uses CONFIG below.
Run from terminal (args override CONFIG):
  python3 cam.py --cam-id 12 --write-latest
"""

from __future__ import annotations

import argparse
import os
import random
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import requests
import paho.mqtt.client as mqtt


# ============================================================
# CONFIG (EDIT THIS)  <-- used when you run the file in an IDE
# ============================================================
CONFIG = {
    "cam_id": 12,                       # REQUIRED for IDE-run
    "mqtt_broker": "broker.hivemq.com",
    "mqtt_port": 1883,
    "topic_prefix": "greenhouse/",
    "ip_override": None,                # e.g. "10.140.16.228" to bypass MQTT

    "out_dir": str(Path(__file__).with_name("captures")),
    "http_path": "/capture",
    "health_path": "/health",

    "mqtt_wait_s": 20.0,

    # Robustness / retries
    "attempts": 4,                      # overall attempts (each attempt uses double-shot)
    "between_attempt_s": 1.2,           # base delay between attempts
    "double_shot_delay_s": 0.9,         # delay between the two quick requests

    # HTTP timeouts
    "connect_timeout_s": 20.5,
    "read_timeout_s": 90.0,

    # JPEG validation
    "min_jpeg_bytes": 1024,

    # Options
    "write_latest": True,               # also writes latest_CAM<ID>.jpg
    "tcp_probe": False,                 # quick TCP:80 probe before HTTP
    "verbose": True,
}


DEFAULT_HTTP_PATH = "/capture"
DEFAULT_HEALTH_PATH = "/health"


# --------------------------
# Helpers / Validation
# --------------------------
def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def is_probably_jpeg(data: bytes, min_len: int) -> Tuple[bool, str]:
    if not data:
        return False, "empty body"
    if len(data) < min_len:
        return False, f"too small ({len(data)} bytes < {min_len})"
    if not (len(data) >= 2 and data[0] == 0xFF and data[1] == 0xD8):
        return False, f"missing JPEG SOI; head={data[:12]!r}"
    if len(data) >= 2 and not (data[-2] == 0xFF and data[-1] == 0xD9):
        return True, "jpeg_ok_no_eoi"
    return True, "jpeg_ok"


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def short_exc(e: Exception, max_len: int = 180) -> str:
    s = f"{type(e).__name__}: {e}"
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def can_open_tcp(ip: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout_s):
            return True
    except Exception:
        return False


# --------------------------
# MQTT retained IP fetch
# --------------------------
def get_ip_via_mqtt(
    broker: str,
    port: int,
    topic: str,
    timeout_s: float,
    client_id_prefix: str = "cam_grabber",
) -> str:
    got_ip: dict = {"ip": None}

    def on_connect(client, userdata, flags, rc, properties=None):
        client.subscribe(topic, qos=1)

    def on_message(client, userdata, msg):
        try:
            ip = msg.payload.decode("utf-8", errors="ignore").strip()
            if ip:
                got_ip["ip"] = ip
        except Exception:
            pass

    client_id = f"{client_id_prefix}_{int(time.time())}_{random.randint(1000,9999)}"
    client = mqtt.Client(client_id=client_id)
    client.on_connect = on_connect
    client.on_message = on_message

    client.connect(broker, port, keepalive=20)
    client.loop_start()

    t0 = time.time()
    try:
        while time.time() - t0 < timeout_s:
            if got_ip["ip"]:
                return got_ip["ip"]
            time.sleep(0.05)
    finally:
        client.loop_stop()
        client.disconnect()

    raise TimeoutError(f"Did not receive IP within {timeout_s}s on topic: {topic}")


# --------------------------
# HTTP capture
# --------------------------
@dataclass
class HttpConfig:
    http_path: str
    health_path: str
    connect_timeout_s: float
    read_timeout_s: float
    min_jpeg_len: int
    user_agent: str = "cam_http_grab_robust/1.1"


class CameraGrabber:
    def __init__(self, http_cfg: HttpConfig):
        self.http_cfg = http_cfg
        self.session = requests.Session()
        # ESP32 servers can be more stable with Connection: close
        self.base_headers = {
            "Accept": "image/jpeg,*/*;q=0.8",
            "User-Agent": self.http_cfg.user_agent,
            "Connection": "close",
        }

    def _get(self, url: str) -> requests.Response:
        return self.session.get(
            url,
            headers=self.base_headers,
            timeout=(self.http_cfg.connect_timeout_s, self.http_cfg.read_timeout_s),
            stream=True,
        )

    def try_health(self, ip: str) -> Optional[str]:
        url = f"http://{ip}{self.http_cfg.health_path}"
        try:
            r = self._get(url)
            text = r.content[:400].decode("utf-8", errors="replace")
            return f"HTTP {r.status_code} {r.headers.get('Content-Type','')}: {text}"
        except Exception as e:
            return f"health_error: {short_exc(e)}"

    def fetch_capture_once(self, ip: str) -> Tuple[Optional[bytes], str]:
        url = f"http://{ip}{self.http_cfg.http_path}"
        try:
            r = self._get(url)

            if r.status_code != 200:
                head = b""
                try:
                    head = r.raw.read(200)
                except Exception:
                    pass
                return None, f"bad_status={r.status_code} ctype={r.headers.get('Content-Type','')} head={head!r}"

            max_bytes = 8 * 1024 * 1024
            chunks = []
            total = 0
            for chunk in r.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    return None, f"too_large>{max_bytes} bytes"

            data = b"".join(chunks)
            ok, why = is_probably_jpeg(data, self.http_cfg.min_jpeg_len)
            if not ok:
                return None, f"jpeg_invalid: {why} ctype={r.headers.get('Content-Type','')}"
            return data, why

        except requests.exceptions.Timeout as e:
            return None, f"timeout: {short_exc(e)}"
        except requests.exceptions.ConnectionError as e:
            return None, f"conn_error: {short_exc(e)}"
        except Exception as e:
            return None, f"error: {short_exc(e)}"

    def fetch_with_double_shot(self, ip: str, second_shot_delay_s: float) -> Tuple[Optional[bytes], str]:
        data, reason = self.fetch_capture_once(ip)
        if data is not None:
            return data, reason

        time.sleep(second_shot_delay_s)

        data2, reason2 = self.fetch_capture_once(ip)
        if data2 is not None:
            return data2, f"second_shot_ok ({reason2})"

        return None, f"double_shot_failed: first={reason} second={reason2}"


# --------------------------
# Cache IP locally
# --------------------------
def read_cached_ip(cache_file: Path) -> Optional[str]:
    try:
        s = cache_file.read_text(encoding="utf-8").strip()
        return s or None
    except Exception:
        return None


def write_cached_ip(cache_file: Path, ip: str) -> None:
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(ip.strip() + "\n", encoding="utf-8")
    except Exception:
        pass


# --------------------------
# Arg parsing with CONFIG fallback
# --------------------------
def add_bool_pair(ap: argparse.ArgumentParser, name: str, help_text: str):
    """
    Adds:
      --<name>        sets True
      --no-<name>     sets False
    Default is None so CONFIG can decide when not provided.
    """
    ap.add_argument(f"--{name}", dest=name.replace("-", "_"), action="store_const", const=True, default=None, help=help_text)
    ap.add_argument(f"--no-{name}", dest=name.replace("-", "_"), action="store_const", const=False, default=None,
                    help=f"Disable: {help_text}")


def parse_args_with_config() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    # Make cam-id optional (CONFIG supplies it for IDE-run)
    ap.add_argument("--cam-id", type=int, default=None)

    ap.add_argument("--mqtt-broker", default=None)
    ap.add_argument("--mqtt-port", type=int, default=None)
    ap.add_argument("--topic-prefix", default=None)
    ap.add_argument("--ip-override", default=None)

    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--http-path", default=None)
    ap.add_argument("--health-path", default=None)

    ap.add_argument("--mqtt-wait-s", type=float, default=None)
    ap.add_argument("--attempts", type=int, default=None)
    ap.add_argument("--between-attempt-s", type=float, default=None)
    ap.add_argument("--double-shot-delay-s", type=float, default=None)
    ap.add_argument("--connect-timeout-s", type=float, default=None)
    ap.add_argument("--read-timeout-s", type=float, default=None)
    ap.add_argument("--min-jpeg-bytes", type=int, default=None)

    add_bool_pair(ap, "write-latest", "Also write latest_CAM<ID>.jpg (atomic)")
    add_bool_pair(ap, "tcp-probe", "Before HTTP, probe TCP:80 quickly to fail fast")
    add_bool_pair(ap, "verbose", "Verbose logs")

    args = ap.parse_args()

    # Merge: CLI overrides CONFIG
    def pick(key: str, arg_value, cfg_key: str):
        return arg_value if arg_value is not None else CONFIG[cfg_key]

    # Required: cam_id must exist after merge
    args.cam_id = pick("cam_id", args.cam_id, "cam_id")
    if args.cam_id is None:
        raise SystemExit("cam_id is not set. Set CONFIG['cam_id'] or pass --cam-id N")

    args.mqtt_broker = pick("mqtt_broker", args.mqtt_broker, "mqtt_broker")
    args.mqtt_port = pick("mqtt_port", args.mqtt_port, "mqtt_port")
    args.topic_prefix = pick("topic_prefix", args.topic_prefix, "topic_prefix")
    args.ip_override = pick("ip_override", args.ip_override, "ip_override")

    args.out_dir = pick("out_dir", args.out_dir, "out_dir")
    args.http_path = pick("http_path", args.http_path, "http_path")
    args.health_path = pick("health_path", args.health_path, "health_path")

    args.mqtt_wait_s = pick("mqtt_wait_s", args.mqtt_wait_s, "mqtt_wait_s")
    args.attempts = pick("attempts", args.attempts, "attempts")
    args.between_attempt_s = pick("between_attempt_s", getattr(args, "between_attempt_s"), "between_attempt_s")
    args.double_shot_delay_s = pick("double_shot_delay_s", getattr(args, "double_shot_delay_s"), "double_shot_delay_s")
    args.connect_timeout_s = pick("connect_timeout_s", args.connect_timeout_s, "connect_timeout_s")
    args.read_timeout_s = pick("read_timeout_s", args.read_timeout_s, "read_timeout_s")
    args.min_jpeg_bytes = pick("min_jpeg_bytes", args.min_jpeg_bytes, "min_jpeg_bytes")

    args.write_latest = pick("write_latest", args.write_latest, "write_latest")
    args.tcp_probe = pick("tcp_probe", args.tcp_probe, "tcp_probe")
    args.verbose = pick("verbose", args.verbose, "verbose")

    return args


# --------------------------
# Main
# --------------------------
def main() -> int:
    args = parse_args_with_config()

    cam_id = int(args.cam_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    topic_ip = f"{args.topic_prefix}cam/{cam_id}/ip"
    cache_file = out_dir / f"CAM{cam_id}_last_ip.txt"

    def log(msg: str) -> None:
        print(msg, flush=True)

    def vlog(msg: str) -> None:
        if args.verbose:
            print(msg, flush=True)

    # 1) Determine IP
    ip: Optional[str] = None
    if args.ip_override:
        ip = str(args.ip_override).strip()
        log(f"[CFG] Using IP override: {ip}")
    else:
        cached = read_cached_ip(cache_file)
        if cached:
            ip = cached
            vlog(f"[CACHE] Using cached IP={ip} (will attempt MQTT refresh)")

        try:
            log(f"[MQTT] Waiting for retained IP on: {topic_ip}")
            ip_mqtt = get_ip_via_mqtt(args.mqtt_broker, int(args.mqtt_port), topic_ip, float(args.mqtt_wait_s))
            log(f"[MQTT] Got IP: {ip_mqtt}")
            ip = ip_mqtt
            write_cached_ip(cache_file, ip_mqtt)
        except Exception as e:
            if ip:
                log(f"[MQTT] Failed ({short_exc(e)}). Using cached IP={ip}")
            else:
                log(f"[MQTT] Failed and no cached IP: {short_exc(e)}")
                return 2

    assert ip is not None

    http_cfg = HttpConfig(
        http_path=args.http_path or DEFAULT_HTTP_PATH,
        health_path=args.health_path or DEFAULT_HEALTH_PATH,
        connect_timeout_s=float(args.connect_timeout_s),
        read_timeout_s=float(args.read_timeout_s),
        min_jpeg_len=int(args.min_jpeg_bytes),
    )
    grabber = CameraGrabber(http_cfg)

    # 2) Capture with retries (each attempt uses double-shot)
    last_reason = "no_attempts"
    for attempt in range(1, int(args.attempts) + 1):
        if args.tcp_probe:
            if not can_open_tcp(ip, 80, timeout_s=0.6):
                last_reason = "tcp_probe_failed"
                log(f"[TRY {attempt}/{args.attempts}] TCP probe failed for {ip}:80")
                if not args.ip_override:
                    try:
                        ip2 = get_ip_via_mqtt(args.mqtt_broker, int(args.mqtt_port), topic_ip, timeout_s=2.5)
                        if ip2 and ip2 != ip:
                            log(f"[MQTT] IP updated: {ip} -> {ip2}")
                            ip = ip2
                            write_cached_ip(cache_file, ip2)
                    except Exception:
                        pass
                time.sleep(float(args.between_attempt_s))
                continue

        vlog(f"[TRY {attempt}/{args.attempts}] GET http://{ip}{args.http_path} (double-shot)")
        data, reason = grabber.fetch_with_double_shot(ip, second_shot_delay_s=float(args.double_shot_delay_s))
        last_reason = reason

        if data is not None:
            ts = _now_tag()
            out_path = out_dir / f"CAM{cam_id}_{ts}.jpg"
            atomic_write(out_path, data)

            if args.write_latest:
                latest_path = out_dir / f"latest_CAM{cam_id}.jpg"
                atomic_write(latest_path, data)

            log(f"[OK] Saved {len(data)} bytes -> {out_path} ({reason})")
            return 0

        log(f"[FAIL] Attempt {attempt}/{args.attempts}: {reason}")
        health = grabber.try_health(ip)
        if health:
            vlog(f"[HEALTH] {health}")

        if not args.ip_override:
            try:
                ip2 = get_ip_via_mqtt(args.mqtt_broker, int(args.mqtt_port), topic_ip, timeout_s=2.5)
                if ip2 and ip2 != ip:
                    log(f"[MQTT] IP updated: {ip} -> {ip2}")
                    ip = ip2
                    write_cached_ip(cache_file, ip2)
            except Exception:
                pass

        base = float(args.between_attempt_s)
        jitter = random.uniform(0.0, 0.35)
        time.sleep(base + jitter)

    log(f"[ERR] Capture failed after {args.attempts} attempts. Last reason: {last_reason}")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
