#!/usr/bin/env python3
"""
led_photoperiod_1_2_standalone.py
---------------------------------
Standalone daily photoperiod scheduler for LED module "1-2".

What it does (every day):
  - At START_TIME_HHMM (e.g., 04:30), publishes PWM_ON_PERCENT to module topic (e.g., "1-2")
  - After PHOTOPERIOD_HOURS (e.g., 16 hours), publishes 0% (OFF)
  - If you start the script mid-day, it immediately sets the correct state (ON if within photoperiod, else OFF)

MQTT payload format:
  {"pwm_percent": <float>}
Topic format:
  <TOPIC_PREFIX><MODULE_TOPIC>
"""

# =========================
# CONFIG (EDIT THESE)
# =========================
TIMEZONE = "America/New_York"

START_TIME_HHMM = "04:30"      # start time each day (24h HH:MM)
PHOTOPERIOD_HOURS = 16.0       # hours ON after start time
PWM_ON_PERCENT = 100.0          # PWM % during photoperiod (0..100)

MQTT_BROKER_HOST = "127.0.0.1" # your Pi Mosquitto host
MQTT_BROKER_PORT = 1883

MODULE_TOPIC = "11-12"           # MUST match ESP32 subscribe topic
TOPIC_PREFIX = ""              # optional, e.g. "greenhouse/led/"

MQTT_QOS = 2                   # 0/1/2
MQTT_RETAIN = True             # retain last command on broker

HEARTBEAT_MIN = 5.0            # re-publish ON PWM every 5 minutes during photoperiod (set None to disable)
VERBOSE = True
EXIT_AFTER_END = True        # if True: exit right after the photoperiod ends (after sending OFF)
# =========================


import json
import sys
import time
from datetime import datetime, timedelta

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None  # type: ignore

try:
    import paho.mqtt.client as mqtt
except ImportError:
    print(
        "ERROR: paho-mqtt is not installed.\n"
        "Install:\n"
        "  pip3 install paho-mqtt\n",
        file=sys.stderr,
    )
    raise


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def parse_hhmm(s: str) -> tuple[int, int]:
    s = s.strip()
    parts = s.split(":")
    if len(parts) != 2:
        raise ValueError("START_TIME_HHMM must be HH:MM (e.g., 04:30)")
    h = int(parts[0])
    m = int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError("START_TIME_HHMM must be valid 24h time HH:MM")
    return h, m


def build_topic(prefix: str, module: str) -> str:
    return f"{prefix}{module}"


def build_payload(pwm_percent: float) -> str:
    return json.dumps({"pwm_percent": float(pwm_percent)}, separators=(",", ":"))


class MqttPublisher:
    def __init__(self, host: str, port: int, client_id: str, keepalive: int = 30, verbose: bool = True):
        self.host = host
        self.port = port
        self.keepalive = keepalive
        self.verbose = verbose
        self._connected = False

        # Support both old/new paho-mqtt callback API
        try:
            self.client = mqtt.Client(
                client_id=client_id,
                clean_session=True,
                protocol=mqtt.MQTTv311,
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,  # type: ignore[attr-defined]
            )
        except Exception:
            self.client = mqtt.Client(client_id=client_id, clean_session=True, protocol=mqtt.MQTTv311)

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

        try:
            self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        except Exception:
            pass

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        self._connected = True
        if self.verbose:
            print(f"[MQTT] Connected to {self.host}:{self.port} (reason_code={reason_code})")

    def _on_disconnect(self, client, userdata, reason_code, properties=None):
        self._connected = False
        if self.verbose:
            print(f"[MQTT] Disconnected (reason_code={reason_code}). Will auto-reconnect...")

    def connect(self, timeout: float = 10.0) -> None:
        if self.verbose:
            print(f"[MQTT] Connecting to {self.host}:{self.port} ...")
        self.client.connect(self.host, self.port, keepalive=self.keepalive)
        self.client.loop_start()

        t0 = time.time()
        while not self._connected and (time.time() - t0) < timeout:
            time.sleep(0.05)

        if not self._connected:
            raise TimeoutError(f"Could not connect to MQTT broker at {self.host}:{self.port} within {timeout} seconds.")

    def publish(self, topic: str, payload: str, qos: int, retain: bool, timeout: float = 5.0) -> None:
        if not self._connected:
            t0 = time.time()
            while not self._connected and (time.time() - t0) < timeout:
                time.sleep(0.05)

        if not self._connected:
            raise ConnectionError("MQTT not connected (publish failed).")

        info = self.client.publish(topic, payload, qos=qos, retain=retain)
        info.wait_for_publish(timeout=timeout)

        if self.verbose:
            r = "retain" if retain else "no-retain"
            print(f"[PUB] {datetime.now().isoformat(timespec='seconds')} topic={topic} qos={qos} {r} payload={payload}")

    def close(self) -> None:
        try:
            self.client.loop_stop()
        except Exception:
            pass
        try:
            self.client.disconnect()
        except Exception:
            pass


def compute_state_and_next_transition(now: datetime, start_h: int, start_m: int, photoperiod_hours: float):
    """
    Returns:
      desired_on (bool),
      start_dt (datetime for current/next start),
      end_dt (datetime for corresponding end),
      next_transition_dt (datetime)
    """
    start_dt_today = now.replace(hour=start_h, minute=start_m, second=0, microsecond=0)
    end_dt_today = start_dt_today + timedelta(hours=float(photoperiod_hours))

    if now < start_dt_today:
        # Before today's start -> OFF until start
        return False, start_dt_today, end_dt_today, start_dt_today

    if start_dt_today <= now < end_dt_today:
        # Within photoperiod -> ON until end
        return True, start_dt_today, end_dt_today, end_dt_today

    # After today's end -> OFF until tomorrow start
    start_dt_tomorrow = start_dt_today + timedelta(days=1)
    end_dt_tomorrow = start_dt_tomorrow + timedelta(hours=float(photoperiod_hours))
    return False, start_dt_tomorrow, end_dt_tomorrow, start_dt_tomorrow


def main():
    if ZoneInfo is None:
        raise RuntimeError("zoneinfo not available. Use Python 3.9+ (recommended on Raspberry Pi OS).")

    tz = ZoneInfo(TIMEZONE)
    start_h, start_m = parse_hhmm(START_TIME_HHMM)

    pwm_on = clamp(float(PWM_ON_PERCENT), 0.0, 100.0)
    topic = build_topic(TOPIC_PREFIX, MODULE_TOPIC)

    client_id = f"pi-photoperiod-{MODULE_TOPIC.replace('-', '')}"
    pub = MqttPublisher(MQTT_BROKER_HOST, MQTT_BROKER_PORT, client_id=client_id, verbose=VERBOSE)

    def publish_pwm(pwm: float):
        payload = build_payload(clamp(float(pwm), 0.0, 100.0))
        pub.publish(topic, payload, qos=int(MQTT_QOS), retain=bool(MQTT_RETAIN))

    last_state = None  # None/True/False
    last_heartbeat = 0.0

    try:
        pub.connect(timeout=10.0)

        while True:
            now = datetime.now(tz)
            desired_on, start_dt, end_dt, next_transition = compute_state_and_next_transition(
                now, start_h, start_m, PHOTOPERIOD_HOURS
            )

            # If state changed (or first loop), publish the new PWM
            if desired_on != last_state:
                if desired_on:
                    if VERBOSE:
                        print(f"[SCHED] ON  from {start_dt} until {end_dt}")
                    publish_pwm(pwm_on)
                    last_heartbeat = time.time()  # start 5-min timer from the ON command
                else:
                    if VERBOSE:
                        print(f"[SCHED] OFF until next start at {start_dt}")
                    publish_pwm(0.0)
                    last_heartbeat = 0.0  # disable heartbeat until we turn ON again

                    # Optional: exit after we finish today's photoperiod (useful with cron)
                    if EXIT_AFTER_END and last_state is True:
                        if VERBOSE:
                            print("[SCHED] Photoperiod ended; EXIT_AFTER_END=True so exiting now.")
                        break
                last_state = desired_on

            # Optional heartbeat re-publish
            if HEARTBEAT_MIN is not None and last_state is True:
                hb_sec = max(1.0, float(HEARTBEAT_MIN) * 60.0)
                if time.time() - last_heartbeat >= hb_sec:
                    if VERBOSE:
                        print("[HEARTBEAT] Re-publishing PWM_ON during photoperiod")
                    publish_pwm(pwm_on)
                    last_heartbeat = time.time()

            # Sleep until next transition (cap to keep it robust)
            seconds_to_next = max(0.0, (next_transition - now).total_seconds())

            # If heartbeat is enabled, don't sleep past it
            if HEARTBEAT_MIN is not None and last_state is True:
                hb_sec = max(1.0, float(HEARTBEAT_MIN) * 60.0)
                seconds_to_next = min(seconds_to_next, hb_sec)

            time.sleep(min(seconds_to_next, 60.0))

    except KeyboardInterrupt:
        if VERBOSE:
            print("\n[EXIT] Ctrl+C received. Sending PWM=0 and exiting...")
        try:
            publish_pwm(0.0)
        except Exception:
            pass
    finally:
        pub.close()


if __name__ == "__main__":
    main()
