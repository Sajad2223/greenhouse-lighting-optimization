#!/usr/bin/env python3
"""
Image_with_led_stable.py
------------------------
More robust version of your receiver/orchestrator.

Key upgrades vs your original:
  - Handles camera-side failures cleanly (meta len=0 or meta.err) => returns None quickly
  - Uses META-first assumption (your updated ESP32 code publishes META before chunks):
      * ignores chunks that arrive before META to prevent mixing old tail-chunks
  - Treats DONE as a hard end-of-stream:
      * if DONE arrives and chunks are missing => fail immediately (no waiting for timeout)
  - Optional JPEG sanity check to detect corrupted/mixed images
  - Auto-reconnect worker: if MQTT disconnects, it will keep trying to reconnect
  - Lower overhead chunk storage (list instead of dict once META is known)

Topics expected (per CAM N):
  Request: "CAM N/get"        payload: "get:<req_id>"
  Meta:    "CAM N/meta"       JSON: {"req_id":"...", "len":..., "chunk_size":..., "chunks":..., "err": "...", ...}
  Chunks:  "CAM N/chunk/<k>"  raw JPEG bytes
  Done:    "CAM N/done"       payload: req_id

Saves images into:
  ./camera_images/YYYY-MM-DD/      (or YYYY-MM-DD_v2, YYYY-MM-DD_v3, ...)

Runs on the Raspberry Pi (local MQTT broker), so broker defaults to 127.0.0.1.
"""

from __future__ import annotations

import json
import os
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Optional, Tuple, List

import paho.mqtt.client as mqtt


# =========================
# USER SETTINGS (EDIT HERE)
# =========================

MQTT_HOST = "127.0.0.1"
MQTT_PORT = 1883
MQTT_KEEPALIVE = 30

# If your LED topics use a prefix (only if you used it in your ESP32 LED code)
LED_TOPIC_PREFIX = ""  # e.g. "greenhouse/led/"  OR "" (empty) to match your sender file

# Choose LED PWM percent to use when "ON"
LED_PWM_ON_PERCENT = 60.0  # <-- change this (0..100)
LED_PWM_OFF_PERCENT = 0.0

# Publish options for LED commands
LED_QOS = 2
LED_RETAIN = False  # if True, the last PWM is retained on the broker

# Timing
LED_SETTLE_SECONDS = 0.25      # wait after turning LEDs ON before taking images
BETWEEN_CAMS_SECONDS = 0.05    # small gap between cam requests in the same pair

# Camera receive behavior
CAM_TIMEOUT_SECONDS = 15.0     # max wait per attempt
RETRY_DELAY_SECONDS = 7.0      # retry delay if no image / connect issue
CAM_ATTEMPTS = 2               # "retry once after 7 seconds" => 2 attempts total

# If DONE arrives before META, allow a short grace window for META to show up
DONE_META_GRACE_SECONDS = 0.7

# Sanity checks (recommended)
JPEG_SANITY_CHECK = True
MIN_JPEG_BYTES = 2000  # reject smaller "images" unless you expect tiny frames

# Output
BASE_OUTPUT_DIR = "./camera_images"


# =========================
# Helpers
# =========================

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def make_versioned_folder(base_dir: str) -> str:
    date_str = datetime.now().strftime("%Y-%m-%d")
    os.makedirs(base_dir, exist_ok=True)

    folder = os.path.join(base_dir, date_str)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        return folder

    v = 2
    while True:
        folder_v = os.path.join(base_dir, f"{date_str}_v{v}")
        if not os.path.exists(folder_v):
            os.makedirs(folder_v, exist_ok=True)
            return folder_v
        v += 1

def ts_label() -> str:
    # e.g. 20260209_153012_123
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

def led_module_for_pair(pair_idx_1based: int) -> str:
    a = 2 * pair_idx_1based - 1
    b = 2 * pair_idx_1based
    return f"{a}-{b}"

def cams_for_pair(pair_idx_1based: int) -> Tuple[int, int]:
    a = 2 * pair_idx_1based - 1
    b = 2 * pair_idx_1based
    return a, b

def led_topic(module: str) -> str:
    return f"{LED_TOPIC_PREFIX}{module}"

def led_payload(pwm_percent: float) -> str:
    return json.dumps({"pwm_percent": float(pwm_percent)}, separators=(",", ":"))

def is_likely_jpeg(buf: bytes) -> bool:
    if not buf or len(buf) < 4:
        return False
    # JPEG SOI: FF D8 ... and often ends with FF D9
    if not (buf[0] == 0xFF and buf[1] == 0xD8):
        return False
    # end marker isn't always present in some edge cases, but it's a good signal
    if len(buf) >= 2 and not (buf[-2] == 0xFF and buf[-1] == 0xD9):
        return False
    return True


# =========================
# Camera RX state
# =========================

@dataclass
class CamRxState:
    expected_req_id: str = ""
    meta: Optional[dict] = None

    # We only start accepting chunks AFTER meta arrives (prevents mixing old tail chunks)
    total_chunks: int = 0
    chunks_list: Optional[List[Optional[bytes]]] = None
    received_count: int = 0

    done_seen: bool = False
    done_time: float = 0.0

    fail_reason: str = ""
    event: threading.Event = field(default_factory=threading.Event)
    image_bytes: Optional[bytes] = None

    def reset_for_req(self, req_id: str):
        self.expected_req_id = req_id
        self.meta = None
        self.total_chunks = 0
        self.chunks_list = None
        self.received_count = 0
        self.done_seen = False
        self.done_time = 0.0
        self.fail_reason = ""
        self.image_bytes = None
        self.event.clear()

    def on_meta(self, meta: dict):
        rid = str(meta.get("req_id", "")).strip()
        if self.expected_req_id and rid and rid != self.expected_req_id:
            return  # ignore unrelated meta

        self.meta = meta

        # Camera-side error / no image
        err = str(meta.get("err", "")).strip()
        try:
            total_len = int(meta.get("len", 0))
            total_chunks = int(meta.get("chunks", 0))
        except Exception:
            total_len = 0
            total_chunks = 0

        if err or total_len <= 0 or total_chunks <= 0:
            self.fail_reason = err or "no_image"
            self.image_bytes = None
            self.event.set()
            return

        self.total_chunks = total_chunks
        self.chunks_list = [None] * total_chunks
        self.received_count = 0

        # If DONE already arrived, we may fail fast later if chunks missing
        self._try_finalize()

    def on_chunk(self, seq: int, payload: bytes):
        if self.chunks_list is None:
            # meta not received yet => ignore to avoid mixing with old request
            return

        if seq < 0 or seq >= self.total_chunks:
            return

        if self.chunks_list[seq] is None:
            self.chunks_list[seq] = payload
            self.received_count += 1

        self._try_finalize()

    def on_done(self, done_rid: str):
        if self.expected_req_id and done_rid and done_rid != self.expected_req_id:
            return
        self.done_seen = True
        self.done_time = time.time()
        self._try_finalize()

    def _try_finalize(self):
        # If already finished, do nothing
        if self.event.is_set():
            return

        # If meta says failure, we already set event in on_meta
        if self.meta is not None:
            err = str(self.meta.get("err", "")).strip()
            try:
                total_len = int(self.meta.get("len", 0))
                total_chunks = int(self.meta.get("chunks", 0))
            except Exception:
                total_len = 0
                total_chunks = 0

            if err or total_len <= 0 or total_chunks <= 0:
                self.fail_reason = err or "no_image"
                self.image_bytes = None
                self.event.set()
                return

        # Success path: meta present and all chunks received
        if self.meta is not None and self.chunks_list is not None and self.received_count == self.total_chunks:
            try:
                total_len = int(self.meta["len"])
            except Exception:
                total_len = 0

            buf = bytearray()
            for part in self.chunks_list:
                if part is None:
                    # shouldn't happen given received_count == total_chunks
                    self.fail_reason = "missing_chunk"
                    self.image_bytes = None
                    self.event.set()
                    return
                buf.extend(part)

            self.image_bytes = bytes(buf[:total_len])
            self.fail_reason = ""
            self.event.set()
            return

        # Fast-fail after DONE: if DONE is seen and meta is present but chunks are missing, they won't arrive.
        if self.done_seen and self.meta is not None and self.chunks_list is not None:
            if self.received_count != self.total_chunks:
                self.fail_reason = f"missing_chunks_after_done ({self.received_count}/{self.total_chunks})"
                self.image_bytes = None
                self.event.set()


# =========================
# MQTT Orchestrator
# =========================

class Orchestrator:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._connected = False
        self._closing = False
        self._lock = threading.Lock()
        self._reconnect_running = False

        self.cam_states: Dict[int, CamRxState] = {i: CamRxState() for i in range(1, 13)}

        try:
            self.client = mqtt.Client(
                client_id=f"pi-led-cam-orchestrator-{int(time.time())}",
                clean_session=True,
                protocol=mqtt.MQTTv311,
            )
        except Exception:
            self.client = mqtt.Client()

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

        # Backoff for manual reconnect loop
        try:
            self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        except Exception:
            pass

        # Helps avoid message loss under bursty chunk traffic
        try:
            self.client.max_inflight_messages_set(50)
            self.client.max_queued_messages_set(0)  # unlimited queue in client
        except Exception:
            pass

    def _on_connect(self, client, userdata, flags, rc):
        self._connected = (rc == 0)
        if rc != 0:
            print(f"[mqtt] connect failed rc={rc}")
            return

        # Subscribe once to all camera topics (1..12)
        for cam_id in range(1, 13):
            client.subscribe(f"CAM {cam_id}/meta", qos=2)
            client.subscribe(f"CAM {cam_id}/chunk/#", qos=2)
            client.subscribe(f"CAM {cam_id}/done", qos=2)

        print(f"[mqtt] connected to {self.host}:{self.port} and subscribed to CAM 1..12 topics")

    def _on_disconnect(self, client, userdata, rc):
        self._connected = False
        if self._closing:
            return
        print(f"[mqtt] disconnected rc={rc} -> auto-reconnect enabled")

        # kick off reconnect worker once
        if not self._reconnect_running:
            self._reconnect_running = True
            threading.Thread(target=self._reconnect_worker, daemon=True).start()

    def _reconnect_worker(self):
        # Keep trying until connected or closing
        while not self._closing and not self._connected:
            try:
                time.sleep(1.5)
                self.client.reconnect()
                # on_connect will set _connected
            except Exception as e:
                # keep trying with backoff-ish delay
                print(f"[mqtt] reconnect failed: {e}")
                time.sleep(2.0)
        self._reconnect_running = False

    def _on_message(self, client, userdata, msg):
        topic = msg.topic
        if not topic.startswith("CAM "):
            return

        # Expect: "CAM N/meta" or "CAM N/chunk/k" or "CAM N/done"
        parts = topic.split("/", 2)
        if len(parts) < 2:
            return

        prefix = parts[0]  # "CAM N"
        try:
            cam_id = int(prefix.replace("CAM ", "").strip())
        except Exception:
            return
        if cam_id < 1 or cam_id > 12:
            return

        rest = "/".join(parts[1:])  # "meta" or "chunk/k" or "done"

        with self._lock:
            st = self.cam_states[cam_id]

            if rest == "meta":
                try:
                    meta = json.loads(msg.payload.decode(errors="ignore"))
                except Exception:
                    return
                st.on_meta(meta)
                return

            if rest.startswith("chunk/"):
                try:
                    seq = int(rest.split("/", 1)[1])
                except Exception:
                    return
                st.on_chunk(seq, bytes(msg.payload))
                return

            if rest == "done":
                done_rid = msg.payload.decode(errors="ignore").strip()
                st.on_done(done_rid)
                return

    def connect_with_retry(self, attempts: int = 2, retry_delay: float = RETRY_DELAY_SECONDS) -> None:
        last_err = None
        for a in range(attempts):
            try:
                print(f"[mqtt] connecting to {self.host}:{self.port} (attempt {a+1}/{attempts}) ...")
                self.client.connect(self.host, self.port, keepalive=MQTT_KEEPALIVE)
                self.client.loop_start()

                # wait for connect
                t0 = time.time()
                while not self._connected and (time.time() - t0) < 10.0:
                    time.sleep(0.05)

                if not self._connected:
                    raise TimeoutError("connect timeout")

                return
            except Exception as e:
                last_err = e
                try:
                    self.client.loop_stop()
                except Exception:
                    pass
                try:
                    self.client.disconnect()
                except Exception:
                    pass

                if a < attempts - 1:
                    print(f"[mqtt] connect failed: {e} | retry in {retry_delay:.1f}s")
                    time.sleep(retry_delay)

        raise RuntimeError(f"Could not connect to MQTT broker after {attempts} attempts: {last_err}")

    def close(self) -> None:
        self._closing = True
        try:
            self.client.loop_stop()
        except Exception:
            pass
        try:
            self.client.disconnect()
        except Exception:
            pass

    def _wait_connected(self, timeout_s: float = 3.0) -> bool:
        t0 = time.time()
        while not self._connected and (time.time() - t0) < timeout_s:
            time.sleep(0.05)
        return self._connected

    def publish_led_pwm(self, module: str, pwm_percent: float) -> None:
        pwm_percent = clamp(pwm_percent, 0.0, 100.0)
        t = led_topic(module)
        p = led_payload(pwm_percent)

        if not self._wait_connected():
            print(f"[LED] not connected -> best-effort publish skipped module={module}")
            return

        info = self.client.publish(t, payload=p, qos=LED_QOS, retain=LED_RETAIN)
        try:
            info.wait_for_publish(timeout=5.0)
        except Exception:
            pass
        print(f"[LED] module={module} pwm={pwm_percent:.1f}% topic={t}")

    def request_camera_image(self, cam_id: int, timeout_s: float = CAM_TIMEOUT_SECONDS) -> Optional[bytes]:
        if cam_id < 1 or cam_id > 12:
            raise ValueError("cam_id must be 1..12")

        if not self._wait_connected():
            return None

        req_id = f"{int(time.time()*1000)}_{cam_id}"
        with self._lock:
            self.cam_states[cam_id].reset_for_req(req_id)

        # publish request
        req_topic = f"CAM {cam_id}/get"
        payload = f"get:{req_id}"
        self.client.publish(req_topic, payload=payload, qos=2, retain=False)

        # wait with DONE/meta grace logic
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            # short wait slices so we can react to DONE quickly
            if self.cam_states[cam_id].event.wait(timeout=0.05):
                break

            with self._lock:
                st = self.cam_states[cam_id]
                if st.done_seen and not st.event.is_set() and st.meta is None:
                    # DONE came before META; wait a little, then fail fast
                    if (time.time() - st.done_time) > DONE_META_GRACE_SECONDS:
                        st.fail_reason = "done_without_meta"
                        st.image_bytes = None
                        st.event.set()

        if not self.cam_states[cam_id].event.is_set():
            return None

        with self._lock:
            st = self.cam_states[cam_id]
            img = st.image_bytes
            reason = st.fail_reason

        if img is None:
            # optional: print reason
            if reason:
                print(f"[CAM {cam_id}] fail_reason={reason}")
            return None

        # Optional JPEG sanity check
        if JPEG_SANITY_CHECK:
            if len(img) < MIN_JPEG_BYTES or not is_likely_jpeg(img):
                print(f"[CAM {cam_id}] received bytes but failed JPEG sanity check (len={len(img)})")
                return None

        return img


# =========================
# Main sequence
# =========================

def main() -> int:
    pwm_on = clamp(LED_PWM_ON_PERCENT, 0.0, 100.0)
    pwm_off = clamp(LED_PWM_OFF_PERCENT, 0.0, 100.0)

    out_folder = make_versioned_folder(BASE_OUTPUT_DIR)
    print(f"[save] folder: {out_folder}")

    orch = Orchestrator(MQTT_HOST, MQTT_PORT)
    orch.connect_with_retry(attempts=2, retry_delay=RETRY_DELAY_SECONDS)

    try:
        # 6 LED modules: 1-2, 3-4, 5-6, 7-8, 9-10, 11-12
        for pair_idx in range(1, 7):
            module = led_module_for_pair(pair_idx)
            cam_a, cam_b = cams_for_pair(pair_idx)

            print(f"\n=== Pair {pair_idx}: LED {module} -> CAM {cam_a},{cam_b} ===")

            # Always turn off at end even if something fails
            try:
                orch.publish_led_pwm(module, pwm_on)
                time.sleep(LED_SETTLE_SECONDS)

                for cam_id in (cam_a, cam_b):
                    img = None
                    for attempt in range(CAM_ATTEMPTS):
                        img = orch.request_camera_image(cam_id, timeout_s=CAM_TIMEOUT_SECONDS)
                        if img:
                            break
                        if attempt < CAM_ATTEMPTS - 1:
                            print(f"[CAM {cam_id}] no image -> retry in {RETRY_DELAY_SECONDS:.1f}s")
                            time.sleep(RETRY_DELAY_SECONDS)

                    if img:
                        fname = f"cam_{cam_id}_{module.replace('-', '_')}_{ts_label()}.jpg"
                        fpath = os.path.join(out_folder, fname)
                        with open(fpath, "wb") as f:
                            f.write(img)
                        print(f"[OK ] CAM {cam_id} saved {fpath} ({len(img)} bytes)")
                    else:
                        print(f"[FAIL] CAM {cam_id} failed after {CAM_ATTEMPTS} attempts")

                    time.sleep(BETWEEN_CAMS_SECONDS)

            finally:
                orch.publish_led_pwm(module, pwm_off)
                time.sleep(0.05)

        print("\nDone.")
        return 0

    finally:
        orch.close()


if __name__ == "__main__":
    raise SystemExit(main())
