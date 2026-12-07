#!/usr/bin/env python3
import json
import csv
import time
import os
import signal
from datetime import datetime

import paho.mqtt.client as mqtt

BROKER_HOST = "localhost"   # broker is on the Pi
BROKER_PORT = 1883
TOPIC_SUB   = "greenhouse/esp32/+/sensor"   # + matches any chipid
TOPIC_STAT  = "greenhouse/esp32/+/status"

LOG_DIR = "./logs"
os.makedirs(LOG_DIR, exist_ok=True)
log_path = os.path.join(LOG_DIR, f"sensors_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

running = True

CSV_HEADER = [
    "rx_time_iso",
    "chipid",
    "esp_ts_ms",
    "temp_c",
    "hum_pct",
    "ppfd",
    "rssi",
    "topic",
    "payload_json",
]

def handle_sigint(sig, frame):
    global running
    running = False

signal.signal(signal.SIGINT, handle_sigint)
signal.signal(signal.SIGTERM, handle_sigint)

def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[MQTT] connected, reason_code={reason_code}")
    client.subscribe(TOPIC_SUB, qos=0)
    client.subscribe(TOPIC_STAT, qos=0)

def on_disconnect(client, userdata, reason_code, properties=None):
    print(f"[MQTT] disconnected, reason_code={reason_code}")

def parse_topic_chipid(topic: str) -> str:
    # greenhouse/esp32/<chipid>/sensor
    parts = topic.split("/")
    if len(parts) >= 4:
        return parts[2]
    return "unknown"

def _as_number(x):
    """Convert common JSON types (number or numeric string) to float/int-ish; otherwise return None."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, str):
        s = x.strip()
        if s == "":
            return None
        try:
            # try int first if it looks like int, else float
            if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
                return int(s)
            return float(s)
        except ValueError:
            return None
    return None

def on_message(client, userdata, msg):
    topic = msg.topic
    payload = msg.payload.decode("utf-8", errors="replace").strip()
    chipid = parse_topic_chipid(topic)

    if topic.endswith("/status"):
        print(f"[STATUS] {chipid}: {payload}")
        return

    # sensor topic (JSON)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        print(f"[WARN] Non-JSON payload on {topic}: {payload}")
        return

    # Extract ALL values used by ESP32_test3
    ts_ms   = _as_number(data.get("ts_ms"))
    temp_c  = _as_number(data.get("temp_c"))
    hum_pct = _as_number(data.get("hum_pct"))
    ppfd    = _as_number(data.get("ppfd"))
    rssi    = _as_number(data.get("rssi"))

    now_iso = datetime.now().isoformat(timespec="seconds")
    print(
        f"[SENSOR] {now_iso} chip={chipid} "
        f"temp={temp_c}C hum={hum_pct}% ppfd={ppfd} rssi={rssi} topic={topic}"
    )

    # Write to CSV (also store full payload for future extra fields)
    row = [now_iso, chipid, ts_ms, temp_c, hum_pct, ppfd, rssi, topic, payload]
    userdata["csv_writer"].writerow(row)
    userdata["csv_file"].flush()

def main():
    print(f"[LOG] Writing CSV to: {log_path}")
    f = open(log_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(CSV_HEADER)
    f.flush()

    userdata = {"csv_file": f, "csv_writer": writer}

    client = mqtt.Client(
        client_id=f"pi-subscriber-{int(time.time())}",
        userdata=userdata,
        protocol=mqtt.MQTTv311
    )

    # Auto reconnect behavior
    client.reconnect_delay_set(min_delay=1, max_delay=10)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    # Connect loop (robust)
    while True:
        try:
            client.connect(BROKER_HOST, BROKER_PORT, keepalive=20)
            break
        except Exception as e:
            print(f"[MQTT] connect failed: {e}; retrying in 2s...")
            time.sleep(2)

    client.loop_start()

    try:
        while running:
            time.sleep(0.2)
    finally:
        print("[MQTT] shutting down...")
        try:
            client.loop_stop()
            client.disconnect()
        except Exception:
            pass
        f.close()
        print("[DONE]")

if __name__ == "__main__":
    main()
