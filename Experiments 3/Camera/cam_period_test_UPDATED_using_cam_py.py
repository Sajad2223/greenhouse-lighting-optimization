#!/usr/bin/env python3
"""
cam_period_test.py (updated)
---------------------------
Sequence runner that:
  - Turns ON LED modules in pairs (1-2, 3-4, ..., 11-12) at a configurable PWM%
  - Captures images from CAMs in the corresponding pair (cam1+cam2, cam3+cam4, ..., cam11+cam12)
  - Turns OFF the LED pair before moving to the next pair
  - Repeats the whole sweep N times

Key behaviors (per your request):
  * Uses your robust cam.py logic for MQTT-retained IP + HTTP capture (imported as a module).
  * Saves all images into a date-named folder (YYYY-MM-DD, or YYYY-MM-DD_v_2, v_3, ...).
  * Writes/reads cached camera IPs next to this file: CAM1_last_ip.txt, CAM2_last_ip.txt, ...
  * Designed to run directly from an IDE using CONFIG below (CLI args optional).

Place this file next to:
  - cam.py
  - led_pwm_sender_updated.py
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

# Ensure we can import local sibling modules (cam.py, led_pwm_sender_updated.py)
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import cam as cam_mod
except Exception as e:
    raise SystemExit(f"ERROR: Could not import cam.py next to this file. Details: {e}")

try:
    import led_pwm_sender_updated as led_mod
except Exception as e:
    raise SystemExit(f"ERROR: Could not import led_pwm_sender_updated.py next to this file. Details: {e}")


# ============================================================
# CONFIG (EDIT THIS)  <-- used when you run the file in an IDE
# ============================================================
CONFIG = {
    # Number of full sweeps over (1-2 .. 11-12)
    "n_sweeps": 5,

    # LED ON PWM percent (0..100)
    "pwm_on_percent": 100.0,

    # Timing
    "settle_after_led_on_s": 10,   # wait after turning LEDs ON before first capture
    "pause_between_cams_s": 1.0,   # wait between cam A and cam B capture within a pair
    "settle_after_led_off_s": 2.0, # wait after turning LEDs OFF before next pair
    "pause_between_pairs_s": 1.0,  # extra pause between pairs (optional)

    # --------------------------
    # LED MQTT (LOCAL broker)
    # --------------------------
    # These match led_pwm_sender_updated.py defaults.
    "led_mqtt_broker": "127.0.0.1",
    "led_mqtt_port": 1883,
    "led_topic_prefix": "",         # e.g. "greenhouse/led/" if your ESP32 LED modules subscribe to that
    "led_qos": 2,
    "led_retain": True,

    # --------------------------
    # Camera IP MQTT + HTTP capture (from cam.py defaults)
    # --------------------------
    # By default, we inherit cam.py CONFIG so you don't accidentally mismatch brokers/topics.
    # You can still override here if needed.
    "cam_mqtt_broker": cam_mod.CONFIG.get("mqtt_broker", "broker.hivemq.com"),
    "cam_mqtt_port": int(cam_mod.CONFIG.get("mqtt_port", 1883)),
    "cam_topic_prefix": cam_mod.CONFIG.get("topic_prefix", "greenhouse/"),   # topic becomes: <prefix>cam/<id>/ip
    "cam_mqtt_wait_s": float(cam_mod.CONFIG.get("mqtt_wait_s", 20.0)),

    # Robustness / retries (inherit cam.py defaults)
    "cam_attempts": int(cam_mod.CONFIG.get("attempts", 4)),
    "cam_between_attempt_s": float(cam_mod.CONFIG.get("between_attempt_s", 1.2)),
    "cam_double_shot_delay_s": float(cam_mod.CONFIG.get("double_shot_delay_s", 0.9)),
    "cam_tcp_probe": bool(cam_mod.CONFIG.get("tcp_probe", False)),
    "cam_verbose": bool(cam_mod.CONFIG.get("verbose", True)),

    # HTTP params (inherit cam.py defaults)
    "http_path": cam_mod.CONFIG.get("http_path", "/capture"),
    "health_path": cam_mod.CONFIG.get("health_path", "/health"),
    "connect_timeout_s": float(cam_mod.CONFIG.get("connect_timeout_s", 12.5)),
    "read_timeout_s": float(cam_mod.CONFIG.get("read_timeout_s", 100.0)),
    "min_jpeg_bytes": int(cam_mod.CONFIG.get("min_jpeg_bytes", 1024)),

    # Output folder base: images go in <this_dir>/<date_or_date_vN>/
    "out_base_dir": str(_THIS_DIR),

    # Also write latest_CAM<ID>.jpg inside the output folder
    "write_latest": True,

    # Safety: turn LEDs off on exit (best-effort)
    "ensure_all_off_on_exit": True,
}


ALLOWED_LED_MODULES = ("1-2", "3-4", "5-6", "7-8", "9-10", "11-12")


# --------------------------
# Utilities
# --------------------------
def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def make_date_folder(base_dir: Path) -> Path:
    date_name = datetime.now().strftime("%Y-%m-%d")
    p0 = base_dir / date_name
    if not p0.exists():
        p0.mkdir(parents=True, exist_ok=True)
        return p0

    k = 2
    while True:
        pk = base_dir / f"{date_name}_v_{k}"
        if not pk.exists():
            pk.mkdir(parents=True, exist_ok=True)
            return pk
        k += 1


def parse_pair(module: str) -> Tuple[int, int]:
    a, b = module.split("-")
    return int(a), int(b)


def log(msg: str) -> None:
    print(msg, flush=True)


def vlog(enabled: bool, msg: str) -> None:
    if enabled:
        print(msg, flush=True)


# --------------------------
# IP cache file: next to THIS script (per your request)
# --------------------------
def ip_cache_path(cam_id: int) -> Path:
    return _THIS_DIR / f"CAM{cam_id}_last_ip.txt"


def read_cached_ip_local(cam_id: int) -> Optional[str]:
    return cam_mod.read_cached_ip(ip_cache_path(cam_id))


def write_cached_ip_local(cam_id: int, ip: str) -> None:
    cam_mod.write_cached_ip(ip_cache_path(cam_id), ip)


# --------------------------
# Camera capture using cam.py internals
# --------------------------
@dataclass
class CamRuntimeCfg:
    mqtt_broker: str
    mqtt_port: int
    topic_prefix: str
    mqtt_wait_s: float

    attempts: int
    between_attempt_s: float
    double_shot_delay_s: float
    tcp_probe: bool
    verbose: bool

    http_path: str
    health_path: str
    connect_timeout_s: float
    read_timeout_s: float
    min_jpeg_bytes: int

    write_latest: bool


def get_cam_ip(cam_id: int, cfg: CamRuntimeCfg) -> str:
    topic_ip = f"{cfg.topic_prefix}cam/{cam_id}/ip"
    cached = read_cached_ip_local(cam_id)
    if cached:
        vlog(cfg.verbose, f"[CACHE] CAM{cam_id} cached IP={cached} (will attempt MQTT refresh)")
    try:
        vlog(cfg.verbose, f"[MQTT] CAM{cam_id} waiting retained IP on topic: {topic_ip} @ {cfg.mqtt_broker}:{cfg.mqtt_port}")
        ip = cam_mod.get_ip_via_mqtt(
            broker=cfg.mqtt_broker,
            port=int(cfg.mqtt_port),
            topic=topic_ip,
            timeout_s=float(cfg.mqtt_wait_s),
            client_id_prefix=f"cam_period_{cam_id}",
        )
        write_cached_ip_local(cam_id, ip)
        return ip
    except Exception as e:
        if cached:
            log(f"[MQTT] CAM{cam_id} failed to fetch IP ({cam_mod.short_exc(e)}). Using cached IP={cached}")
            return cached
        raise


def capture_cam(cam_id: int, out_dir: Path, sweep_idx: int, module: str, cfg: CamRuntimeCfg) -> Tuple[bool, str, Optional[Path]]:
    """
    Returns: (ok, reason, saved_path)
    """
    try:
        ip = get_cam_ip(cam_id, cfg)
    except Exception as e:
        return False, f"ip_error: {cam_mod.short_exc(e)}", None

    http_cfg = cam_mod.HttpConfig(
        http_path=cfg.http_path,
        health_path=cfg.health_path,
        connect_timeout_s=float(cfg.connect_timeout_s),
        read_timeout_s=float(cfg.read_timeout_s),
        min_jpeg_len=int(cfg.min_jpeg_bytes),
    )
    grabber = cam_mod.CameraGrabber(http_cfg)

    last_reason = "no_attempts"
    for attempt in range(1, int(cfg.attempts) + 1):
        if cfg.tcp_probe:
            if not cam_mod.can_open_tcp(ip, 80, timeout_s=0.6):
                last_reason = "tcp_probe_failed"
                log(f"[TRY {attempt}/{cfg.attempts}] CAM{cam_id} TCP probe failed for {ip}:80")
                # Try quick IP refresh
                try:
                    ip2 = cam_mod.get_ip_via_mqtt(cfg.mqtt_broker, int(cfg.mqtt_port),
                                                  f"{cfg.topic_prefix}cam/{cam_id}/ip",
                                                  timeout_s=2.5,
                                                  client_id_prefix=f"cam_period_refresh_{cam_id}")
                    if ip2 and ip2 != ip:
                        log(f"[MQTT] CAM{cam_id} IP updated: {ip} -> {ip2}")
                        ip = ip2
                        write_cached_ip_local(cam_id, ip2)
                except Exception:
                    pass
                time.sleep(float(cfg.between_attempt_s))
                continue

        vlog(cfg.verbose, f"[TRY {attempt}/{cfg.attempts}] CAM{cam_id} GET http://{ip}{cfg.http_path} (double-shot)")
        data, reason = grabber.fetch_with_double_shot(ip, second_shot_delay_s=float(cfg.double_shot_delay_s))
        last_reason = reason

        if data is not None:
            ts = now_tag()
            fname = f"sweep{int(sweep_idx):03d}_module{module}_CAM{cam_id}_{ts}.jpg"
            out_path = out_dir / fname
            cam_mod.atomic_write(out_path, data)

            if cfg.write_latest:
                latest_path = out_dir / f"latest_CAM{cam_id}.jpg"
                cam_mod.atomic_write(latest_path, data)

            return True, reason, out_path

        log(f"[FAIL] CAM{cam_id} attempt {attempt}/{cfg.attempts}: {reason}")
        health = grabber.try_health(ip)
        if health:
            vlog(cfg.verbose, f"[HEALTH] CAM{cam_id} {health}")

        # Try IP refresh between attempts
        try:
            ip2 = cam_mod.get_ip_via_mqtt(cfg.mqtt_broker, int(cfg.mqtt_port),
                                          f"{cfg.topic_prefix}cam/{cam_id}/ip",
                                          timeout_s=2.5,
                                          client_id_prefix=f"cam_period_refresh_{cam_id}")
            if ip2 and ip2 != ip:
                log(f"[MQTT] CAM{cam_id} IP updated: {ip} -> {ip2}")
                ip = ip2
                write_cached_ip_local(cam_id, ip2)
        except Exception:
            pass

        base = float(cfg.between_attempt_s)
        jitter = random.uniform(0.0, 0.35)
        time.sleep(base + jitter)

    return False, f"capture_failed: {last_reason}", None


# --------------------------
# LED control using led_pwm_sender_updated.py
# --------------------------
class LedController:
    def __init__(self, broker: str, port: int, prefix: str, qos: int, retain: bool, verbose: bool = True):
        self.broker = broker
        self.port = port
        self.prefix = prefix
        self.qos = qos
        self.retain = retain
        self.verbose = verbose
        self.pub = led_mod.MqttPublisher(
            host=broker,
            port=int(port),
            client_id=f"led_period_{int(time.time())}_{random.randint(1000,9999)}",
            keepalive=30,
            verbose=verbose,
        )

    def connect(self) -> None:
        self.pub.connect(timeout=12.0)

    def set_pwm(self, module: str, pwm_percent: float) -> None:
        pwm_percent = float(led_mod.clamp(float(pwm_percent), 0.0, 100.0))
        topic = led_mod.build_topic(self.prefix, module)
        payload = led_mod.build_payload(pwm_percent)
        self.pub.publish(topic, payload, qos=int(self.qos), retain=bool(self.retain), timeout=6.0)

    def close(self) -> None:
        self.pub.close()


def all_leds_off(led: LedController) -> None:
    for m in ALLOWED_LED_MODULES:
        try:
            led.set_pwm(m, 0.0)
        except Exception:
            pass


# --------------------------
# Args / CONFIG merge
# --------------------------
def parse_args_with_config() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LED pair -> capture CAM pair runner (uses cam.py + led_pwm_sender_updated.py).")

    ap.add_argument("--n-sweeps", type=int, default=None)
    ap.add_argument("--pwm-on-percent", type=float, default=None)

    ap.add_argument("--led-mqtt-broker", default=None)
    ap.add_argument("--led-mqtt-port", type=int, default=None)
    ap.add_argument("--led-topic-prefix", default=None)

    ap.add_argument("--cam-mqtt-broker", default=None)
    ap.add_argument("--cam-mqtt-port", type=int, default=None)
    ap.add_argument("--cam-topic-prefix", default=None)

    ap.add_argument("--out-base-dir", default=None)

    ap.add_argument("--quiet", action="store_true", help="Less prints (camera verbose off, LED verbose off).")

    args = ap.parse_args()

    def pick(name: str, arg_v, cfg_key: str):
        return arg_v if arg_v is not None else CONFIG[cfg_key]

    args.n_sweeps = pick("n_sweeps", args.n_sweeps, "n_sweeps")
    args.pwm_on_percent = pick("pwm_on_percent", args.pwm_on_percent, "pwm_on_percent")

    args.led_mqtt_broker = pick("led_mqtt_broker", args.led_mqtt_broker, "led_mqtt_broker")
    args.led_mqtt_port = pick("led_mqtt_port", args.led_mqtt_port, "led_mqtt_port")
    args.led_topic_prefix = pick("led_topic_prefix", args.led_topic_prefix, "led_topic_prefix")

    args.cam_mqtt_broker = pick("cam_mqtt_broker", args.cam_mqtt_broker, "cam_mqtt_broker")
    args.cam_mqtt_port = pick("cam_mqtt_port", args.cam_mqtt_port, "cam_mqtt_port")
    args.cam_topic_prefix = pick("cam_topic_prefix", args.cam_topic_prefix, "cam_topic_prefix")

    args.out_base_dir = pick("out_base_dir", args.out_base_dir, "out_base_dir")

    # Timing / other settings from CONFIG (IDE-run)
    for k in [
        "settle_after_led_on_s", "pause_between_cams_s", "settle_after_led_off_s", "pause_between_pairs_s",
        "led_qos", "led_retain",
        "cam_mqtt_wait_s",
        "cam_attempts", "cam_between_attempt_s", "cam_double_shot_delay_s", "cam_tcp_probe", "cam_verbose",
        "http_path", "health_path", "connect_timeout_s", "read_timeout_s", "min_jpeg_bytes",
        "write_latest", "ensure_all_off_on_exit",
    ]:
        setattr(args, k, CONFIG[k])

    if args.quiet:
        args.cam_verbose = False

    return args


# --------------------------
# Main
# --------------------------
def main() -> int:
    args = parse_args_with_config()

    pwm_on = float(args.pwm_on_percent)
    if not (0.0 <= pwm_on <= 100.0):
        raise SystemExit("pwm_on_percent must be within [0,100].")

    out_base = Path(str(args.out_base_dir)).expanduser().resolve()
    out_dir = make_date_folder(out_base)

    log(f"[OUT] Saving images to: {out_dir}")
    log(f"[IP]  Caching IPs next to this file: {_THIS_DIR}")

    cam_cfg = CamRuntimeCfg(
        mqtt_broker=str(args.cam_mqtt_broker),
        mqtt_port=int(args.cam_mqtt_port),
        topic_prefix=str(args.cam_topic_prefix),
        mqtt_wait_s=float(args.cam_mqtt_wait_s),

        attempts=int(args.cam_attempts),
        between_attempt_s=float(args.cam_between_attempt_s),
        double_shot_delay_s=float(args.cam_double_shot_delay_s),
        tcp_probe=bool(args.cam_tcp_probe),
        verbose=bool(args.cam_verbose),

        http_path=str(args.http_path),
        health_path=str(args.health_path),
        connect_timeout_s=float(args.connect_timeout_s),
        read_timeout_s=float(args.read_timeout_s),
        min_jpeg_bytes=int(args.min_jpeg_bytes),

        write_latest=bool(args.write_latest),
    )

    led_verbose = not bool(getattr(args, "quiet", False))
    led = LedController(
        broker=str(args.led_mqtt_broker),
        port=int(args.led_mqtt_port),
        prefix=str(args.led_topic_prefix),
        qos=int(args.led_qos),
        retain=bool(args.led_retain),
        verbose=led_verbose,
    )

    failures: Dict[int, int] = {i: 0 for i in range(1, 13)}

    try:
        led.connect()

        # Safety: start with all OFF
        all_leds_off(led)

        for sweep in range(1, int(args.n_sweeps) + 1):
            log(f"\n===== SWEEP {sweep}/{args.n_sweeps} =====")
            for module in ALLOWED_LED_MODULES:
                cam_a, cam_b = parse_pair(module)

                log(f"\n[LED] ON  module {module} -> {pwm_on:.1f}%")
                try:
                    led.set_pwm(module, pwm_on)
                except Exception as e:
                    log(f"[ERR] LED publish failed for module {module}: {type(e).__name__}: {e}")
                    # still try to continue (captures may be dark)
                time.sleep(float(args.settle_after_led_on_s))

                # Capture CAM A then CAM B
                for cam_id in (cam_a, cam_b):
                    ok, reason, saved = capture_cam(cam_id, out_dir=out_dir, sweep_idx=sweep, module=module, cfg=cam_cfg)
                    if ok:
                        log(f"[OK] CAM{cam_id} -> {saved} ({reason})")
                    else:
                        failures[cam_id] += 1
                        log(f"[FAIL] CAM{cam_id} ({reason})")
                    time.sleep(float(args.pause_between_cams_s))

                # Turn OFF this module before next
                log(f"[LED] OFF module {module}")
                try:
                    led.set_pwm(module, 0.0)
                except Exception as e:
                    log(f"[ERR] LED OFF publish failed for module {module}: {type(e).__name__}: {e}")

                time.sleep(float(args.settle_after_led_off_s))
                time.sleep(float(args.pause_between_pairs_s))

        # Summary
        log("\n===== SUMMARY (capture failures) =====")
        any_fail = False
        for cam_id in range(1, 13):
            if failures[cam_id] > 0:
                any_fail = True
            log(f"CAM{cam_id}: {failures[cam_id]} failures")
        return 0 if not any_fail else 2

    finally:
        if bool(args.ensure_all_off_on_exit):
            try:
                all_leds_off(led)
            except Exception:
                pass
        try:
            led.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
