#!/usr/bin/env python3
"""
Greenhouse Pi MQTT Controller (Robust)
- Receives telemetry from ESP32s: greenhouse/<device>/telemetry
- Logs telemetry to:
    1) CSV (one row per sensor)
    2) SQLite (raw + per-sensor rows)
- Sends commands back: greenhouse/<device>/cmd  (QoS1)
- Tracks ACKs from ESP32s: greenhouse/<device>/ack (QoS1) with seq + retries

Install:
  python3 -m pip install paho-mqtt

Run:
  python3 greenhouse_pi_mqtt.py

Assumes Mosquitto is running on the Pi:
  sudo apt update
  sudo apt install -y mosquitto mosquitto-clients
  sudo systemctl enable --now mosquitto
"""

import json
import os
import sys
import time
import signal
import random
import sqlite3
import threading
import queue
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, List

import paho.mqtt.client as mqtt


# ========================= CONFIG =========================
BROKER_HOST = "127.0.0.1"
BROKER_PORT = 1883
KEEPALIVE_S = 30

BASE_TOPIC = "greenhouse"

TOPIC_TELEMETRY = f"{BASE_TOPIC}/+/telemetry"
TOPIC_STATUS    = f"{BASE_TOPIC}/+/status"
TOPIC_ACK       = f"{BASE_TOPIC}/+/ack"

# If you enabled Mosquitto username/password:
MQTT_USERNAME = None  # "user"
MQTT_PASSWORD = None  # "pass"

# Command / ACK tracking
CMD_QOS = 1
ACK_QOS = 1
CMD_RETAIN = False          # set True if you want ESP32 to receive last setpoint after reboot
ACK_TIMEOUT_S = 3.0         # resend if no ack within this time
ACK_MAX_RETRIES = 3

# Logging
LOG_DIR = "./logs"
CSV_ENABLED = True
SQLITE_ENABLED = True

SQLITE_PATH = os.path.join(LOG_DIR, "telemetry.db")

# Write pipeline (keeps MQTT callback fast)
WRITE_QUEUE_MAX = 5000  # if full, new logs will be dropped with warning

# Safety: drop huge payloads
MAX_PAYLOAD_BYTES = 32768

# Example control policy (edit as you like)
TEMP_HIGH_C = 28.0
TEMP_LOW_C  = 24.0
# =========================================================


def ts_now() -> float:
    return time.time()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def topic_for(device: str, leaf: str) -> str:
    return f"{BASE_TOPIC}/{device}/{leaf}"


def parse_device_from_topic(topic: str) -> Optional[str]:
    # greenhouse/<device>/<leaf>
    parts = topic.split("/")
    if len(parts) >= 3 and parts[0] == BASE_TOPIC:
        return parts[1]
    return None


def safe_json_loads(payload: bytes) -> Tuple[Optional[dict], Optional[str]]:
    try:
        return json.loads(payload.decode("utf-8")), None
    except Exception as e:
        return None, str(e)


def get_csv_path(device: str, day: str) -> str:
    # One CSV per device per day
    return os.path.join(LOG_DIR, "csv", device, f"{day}.csv")


def iso_day(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


@dataclass
class PendingCmd:
    device: str
    seq: int
    payload: dict
    topic: str
    last_send_ts: float
    retries: int
    mqtt_mid: Optional[int] = None


class TelemetryLogger:
    """Background writer for CSV + SQLite (threaded)."""

    def __init__(self, q: "queue.Queue[dict]") -> None:
        self.q = q
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

        self.csv_headers_written = set()  # (device, day) keys

        self.sqlite_conn = None
        if SQLITE_ENABLED:
            ensure_dir(LOG_DIR)
            self.sqlite_conn = sqlite3.connect(SQLITE_PATH, check_same_thread=False)
            self._init_sqlite()

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=3)
        if self.sqlite_conn:
            try:
                self.sqlite_conn.close()
            except Exception:
                pass

    def _init_sqlite(self) -> None:
        assert self.sqlite_conn is not None
        c = self.sqlite_conn.cursor()
        c.execute("PRAGMA journal_mode=WAL;")
        c.execute("PRAGMA synchronous=NORMAL;")

        c.execute("""
        CREATE TABLE IF NOT EXISTS telemetry_raw (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recv_ts REAL NOT NULL,
            device TEXT NOT NULL,
            topic TEXT NOT NULL,
            seq INTEGER,
            ms INTEGER,
            rssi INTEGER,
            payload_json TEXT NOT NULL
        );
        """)
        c.execute("""
        CREATE TABLE IF NOT EXISTS telemetry_sensor (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            recv_ts REAL NOT NULL,
            device TEXT NOT NULL,
            seq INTEGER,
            ms INTEGER,
            rssi INTEGER,
            sensor_id INTEGER,
            sensor_name TEXT,
            unit TEXT,
            ok INTEGER,
            value REAL
        );
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_sensor_device_ts ON telemetry_sensor(device, recv_ts);")
        self.sqlite_conn.commit()

    def _write_csv_rows(self, rows: List[dict]) -> None:
        # rows are already per-sensor dicts; group by (device, day)
        import csv

        for row in rows:
            device = row["device"]
            day = row["day"]
            path = get_csv_path(device, day)
            ensure_dir(os.path.dirname(path))

            key = (device, day)
            need_header = not os.path.exists(path) or key not in self.csv_headers_written

            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if need_header:
                    w.writeheader()
                    self.csv_headers_written.add(key)
                w.writerow(row)

    def _write_sqlite(self, raw_row: dict, sensor_rows: List[dict]) -> None:
        if not self.sqlite_conn:
            return
        c = self.sqlite_conn.cursor()
        c.execute(
            "INSERT INTO telemetry_raw (recv_ts, device, topic, seq, ms, rssi, payload_json) VALUES (?,?,?,?,?,?,?)",
            (raw_row["recv_ts"], raw_row["device"], raw_row["topic"], raw_row.get("seq"),
             raw_row.get("ms"), raw_row.get("rssi"), raw_row["payload_json"]),
        )
        if sensor_rows:
            c.executemany(
                """INSERT INTO telemetry_sensor
                   (recv_ts, device, seq, ms, rssi, sensor_id, sensor_name, unit, ok, value)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                [(
                    r["recv_ts"], r["device"], r.get("seq"), r.get("ms"), r.get("rssi"),
                    r.get("sensor_id"), r.get("sensor_name"), r.get("unit"),
                    1 if r.get("ok") else 0,
                    r.get("value") if r.get("value") is not None else None
                ) for r in sensor_rows]
            )
        self.sqlite_conn.commit()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                # item contains: raw_row, sensor_rows
                raw_row = item["raw_row"]
                sensor_rows = item["sensor_rows"]

                if CSV_ENABLED and sensor_rows:
                    self._write_csv_rows(sensor_rows)

                if SQLITE_ENABLED:
                    self._write_sqlite(raw_row, sensor_rows)

            except Exception as e:
                print(f"[LOG] write error: {e}", file=sys.stderr)

            finally:
                self.q.task_done()


class GreenhouseController:
    def __init__(self) -> None:
        self.client = mqtt.Client(
            client_id=f"pi_ctl_{os.getpid()}_{random.randint(1000,9999)}",
            clean_session=True,
        )
        if MQTT_USERNAME and MQTT_PASSWORD:
            self.client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

        # Built-in reconnect backoff
        self.client.reconnect_delay_set(min_delay=1, max_delay=60)

        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message

        self.connected = False

        # Pending commands awaiting ack: (device, seq) -> PendingCmd
        self.pending: Dict[Tuple[str, int], PendingCmd] = {}
        self.pending_lock = threading.Lock()

        # Log write queue + worker
        ensure_dir(LOG_DIR)
        self.write_q: "queue.Queue[dict]" = queue.Queue(maxsize=WRITE_QUEUE_MAX)
        self.logger = TelemetryLogger(self.write_q)
        self.logger.start()

        # ACK monitor thread
        self.stop_event = threading.Event()
        self.ack_thread = threading.Thread(target=self._ack_monitor_loop, daemon=True)

    def start(self) -> None:
        self.ack_thread.start()
        self._connect_forever()

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.client.disconnect()
        except Exception:
            pass
        try:
            self.client.loop_stop()
        except Exception:
            pass
        self.logger.stop()

    # ---------- MQTT lifecycle ----------
    def on_connect(self, client, userdata, flags, rc, properties=None):
        self.connected = (rc == 0)
        if self.connected:
            print("[MQTT] Connected.")
            client.subscribe([(TOPIC_TELEMETRY, 0), (TOPIC_STATUS, 1), (TOPIC_ACK, ACK_QOS)])
            print(f"[MQTT] Subscribed: {TOPIC_TELEMETRY}, {TOPIC_STATUS}, {TOPIC_ACK}")
        else:
            print(f"[MQTT] Connect failed rc={rc}")

    def on_disconnect(self, client, userdata, rc, properties=None):
        self.connected = False
        if rc != 0:
            print(f"[MQTT] Unexpected disconnect rc={rc}. Auto-reconnect enabled.")
        else:
            print("[MQTT] Disconnected cleanly.")

    def on_message(self, client, userdata, msg):
        if msg.payload is None:
            return
        if len(msg.payload) > MAX_PAYLOAD_BYTES:
            print(f"[WARN] Dropping too-large payload ({len(msg.payload)}B) topic={msg.topic}")
            return

        if msg.topic.endswith("/status"):
            dev = parse_device_from_topic(msg.topic) or "unknown"
            status = msg.payload.decode("utf-8", errors="replace").strip()
            print(f"[STATUS] {dev}: {status}")
            return

        if msg.topic.endswith("/ack"):
            self._handle_ack(msg.topic, msg.payload)
            return

        if not msg.topic.endswith("/telemetry"):
            return

        self._handle_telemetry(msg.topic, msg.payload)

    # ---------- Telemetry ----------
    def _handle_telemetry(self, topic: str, payload: bytes) -> None:
        recv_ts = ts_now()
        device = parse_device_from_topic(topic) or "unknown"

        data, err = safe_json_loads(payload)
        if err or not isinstance(data, dict):
            print(f"[WARN] Bad telemetry JSON from {device}: {err}")
            return

        seq = data.get("seq")
        ms = data.get("ms")
        rssi = data.get("rssi")
        sensors = data.get("s", [])

        # Print small live info
        scount = len(sensors) if isinstance(sensors, list) else 0
        print(f"[RX] {device} seq={seq} sensors={scount} rssi={rssi}")

        # Build per-sensor rows for CSV/SQLite
        day = iso_day(recv_ts)
        sensor_rows: List[dict] = []
        if isinstance(sensors, list):
            for s in sensors:
                if not isinstance(s, dict):
                    continue
                sensor_rows.append({
                    "recv_ts": recv_ts,
                    "day": day,
                    "device": device,
                    "topic": topic,
                    "seq": seq,
                    "ms": ms,
                    "rssi": rssi,
                    "sensor_id": s.get("id"),
                    "sensor_name": s.get("name"),
                    "unit": s.get("unit"),
                    "ok": bool(s.get("ok", True)),
                    "value": s.get("value"),
                })

        raw_row = {
            "recv_ts": recv_ts,
            "device": device,
            "topic": topic,
            "seq": seq,
            "ms": ms,
            "rssi": rssi,
            "payload_json": payload.decode("utf-8", errors="replace"),
        }

        # Enqueue log write (non-blocking)
        try:
            self.write_q.put_nowait({"raw_row": raw_row, "sensor_rows": sensor_rows})
        except queue.Full:
            print("[LOG] WARNING: write queue full; dropping logs")

        # Decide and send commands (example policy)
        cmd = self.compute_command(device, data)
        if cmd is not None:
            self.send_command(device, cmd)

    # ---------- Example control policy (EDIT) ----------
    def compute_command(self, device: str, telemetry: dict) -> Optional[dict]:
        """
        Return a command dict to publish, or None if no command needed.

        Command format recommended:
          {"seq": <int>, "ts": <float>, "set": {...}}
        ESP32 should ACK:
          {"seq": <same>, "ok": true}
        """
        sensors = telemetry.get("s", [])
        if not isinstance(sensors, list):
            return None

        # Find temp_air value (by name) as an example
        temp = None
        for s in sensors:
            if isinstance(s, dict) and s.get("name") == "temp_air" and s.get("ok", True):
                v = s.get("value")
                if isinstance(v, (int, float)):
                    temp = float(v)
                    break

        if temp is None:
            return None

        # Simple hysteresis
        if temp > TEMP_HIGH_C:
            return {"set": {"fan_pwm": 200, "mode": "cooling"}}
        if temp < TEMP_LOW_C:
            return {"set": {"fan_pwm": 0, "mode": "idle"}}

        return None

    # ---------- Commands + ACK tracking ----------
    def _next_seq(self) -> int:
        # monotonic-ish seq (milliseconds mod 1e9)
        return int(time.time() * 1000) % 1_000_000_000

    def send_command(self, device: str, cmd_body: dict) -> None:
        if not self.connected:
            print(f"[CMD] Not connected; skip command to {device}")
            return

        seq = self._next_seq()
        cmd = {
            "seq": seq,
            "ts": ts_now(),
            **cmd_body,
        }

        topic = topic_for(device, "cmd")
        payload = json.dumps(cmd, separators=(",", ":")).encode("utf-8")

        mid = self.client.publish(topic, payload=payload, qos=CMD_QOS, retain=CMD_RETAIN).mid

        pc = PendingCmd(
            device=device,
            seq=seq,
            payload=cmd,
            topic=topic,
            last_send_ts=ts_now(),
            retries=0,
            mqtt_mid=mid,
        )
        with self.pending_lock:
            self.pending[(device, seq)] = pc

        print(f"[CMD] Sent to {device} seq={seq} qos={CMD_QOS} retain={CMD_RETAIN} mid={mid}")

    def _handle_ack(self, topic: str, payload: bytes) -> None:
        device = parse_device_from_topic(topic) or "unknown"
        data, err = safe_json_loads(payload)
        if err or not isinstance(data, dict):
            print(f"[ACK] Bad ACK JSON from {device}: {err}")
            return

        seq = data.get("seq")
        ok = data.get("ok", True)

        if not isinstance(seq, int):
            print(f"[ACK] Missing/invalid seq from {device}: {data}")
            return

        key = (device, seq)
        with self.pending_lock:
            pc = self.pending.pop(key, None)

        if pc:
            print(f"[ACK] {device} seq={seq} ok={ok} ✅ (cleared pending)")
        else:
            print(f"[ACK] {device} seq={seq} ok={ok} (no pending match)")

    def _ack_monitor_loop(self) -> None:
        while not self.stop_event.is_set():
            time.sleep(0.5)

            if not self.connected:
                continue

            resend_list: List[PendingCmd] = []
            drop_list: List[Tuple[str, int]] = []

            with self.pending_lock:
                for key, pc in list(self.pending.items()):
                    age = ts_now() - pc.last_send_ts
                    if age < ACK_TIMEOUT_S:
                        continue
                    if pc.retries >= ACK_MAX_RETRIES:
                        drop_list.append(key)
                    else:
                        resend_list.append(pc)

                for key in drop_list:
                    self.pending.pop(key, None)

            for key in drop_list:
                dev, seq = key
                print(f"[CMD] FAIL {dev} seq={seq} (no ACK after {ACK_MAX_RETRIES} retries) ❌")

            for pc in resend_list:
                # Re-publish same payload
                payload = json.dumps(pc.payload, separators=(",", ":")).encode("utf-8")
                mid = self.client.publish(pc.topic, payload=payload, qos=CMD_QOS, retain=CMD_RETAIN).mid

                with self.pending_lock:
                    # It might have been acked while we were resending
                    k = (pc.device, pc.seq)
                    if k in self.pending:
                        self.pending[k].last_send_ts = ts_now()
                        self.pending[k].retries += 1
                        self.pending[k].mqtt_mid = mid

                print(f"[CMD] Resent {pc.device} seq={pc.seq} retry={pc.retries+1}/{ACK_MAX_RETRIES} mid={mid}")

    # ---------- Connect loop ----------
    def _connect_forever(self) -> None:
        while not self.stop_event.is_set():
            try:
                print(f"[MQTT] Connecting to {BROKER_HOST}:{BROKER_PORT} ...")
                self.client.connect(BROKER_HOST, BROKER_PORT, KEEPALIVE_S)
                self.client.loop_forever(retry_first_connection=True)
            except Exception as e:
                # Backoff with jitter (in case broker is down)
                delay = min(60.0, 1.0 + random.random() * 3.0)
                print(f"[MQTT] Connect/loop error: {e}. Retry in {delay:.1f}s")
                time.sleep(delay)


def main():
    ensure_dir(LOG_DIR)
    ensure_dir(os.path.join(LOG_DIR, "csv"))

    ctl = GreenhouseController()

    def _handle_sig(signum, frame):
        print("\n[SYS] Stopping...")
        ctl.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    ctl.start()


if __name__ == "__main__":
    main()
