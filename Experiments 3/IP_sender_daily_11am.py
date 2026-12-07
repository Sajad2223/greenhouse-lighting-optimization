#!/usr/bin/env python3
"""
Publish Raspberry Pi LAN IP to HiveMQ (public broker) via MQTT.

- Publishes when IP changes
- ALSO republishes once per day at a fixed local time (default: 11:00) even if IP didn't change
  (useful if you want the broker/subscribers to always see a "fresh" message)
- Uses retain=True so subscribers get last IP instantly
- Retries MQTT connection with backoff
- Stores last published IP and last daily publish date in local files

Tested with paho-mqtt 1.x and 2.x (auto-handles callback API differences).
"""

import time
import socket
import logging
from pathlib import Path
from datetime import datetime, date, time as dt_time

import paho.mqtt.client as mqtt

# -----------------------------
# USER SETTINGS
# -----------------------------
MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_KEEPALIVE = 60

# Use a unique topic to avoid collisions on the public broker:
# Example: raspi/<yourname-or-project>/<pi_name>/ip
MQTT_TOPIC = "raspi/greenhouse1/pi1/ip"

# Optional: status topic (online/offline)
MQTT_STATUS_TOPIC = "raspi/greenhouse1/pi1/status"

PUBLISH_QOS = 1
PUBLISH_RETAIN = True

CHECK_EVERY_SECONDS = 5

# Force a republish once per day at this LOCAL time (Pi's timezone)
DAILY_REPUBLISH_HOUR = 11
DAILY_REPUBLISH_MINUTE = 0

STATE_DIR = Path.home() / ".raspi_ip_publisher"
LAST_IP_FILE = STATE_DIR / "last_ip.txt"
LAST_DAILY_PUBLISH_FILE = STATE_DIR / "last_daily_publish_date.txt"

LOG_LEVEL = logging.INFO
# -----------------------------


def get_local_ip() -> str | None:
    """
    Best-effort way to get the Pi's LAN IP without external dependencies.
    It does not need internet; it just asks the OS which interface would be used.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # This doesn't actually send packets, but forces OS routing selection
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        if ip and ip != "127.0.0.1":
            return ip
    except Exception:
        pass
    finally:
        try:
            s.close()
        except Exception:
            pass

    # Fallback: hostname resolve (can return 127.0.0.1 on some setups)
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and ip != "127.0.0.1":
            return ip
    except Exception:
        pass

    return None


def load_last_ip() -> str | None:
    try:
        if LAST_IP_FILE.exists():
            return LAST_IP_FILE.read_text().strip() or None
    except Exception:
        pass
    return None


def save_last_ip(ip: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LAST_IP_FILE.write_text(ip)


def load_last_daily_publish_date() -> date | None:
    """Returns the local date we last performed the daily republish."""
    try:
        if LAST_DAILY_PUBLISH_FILE.exists():
            txt = LAST_DAILY_PUBLISH_FILE.read_text().strip()
            if not txt:
                return None
            return date.fromisoformat(txt)
    except Exception:
        pass
    return None


def save_last_daily_publish_date(d: date) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LAST_DAILY_PUBLISH_FILE.write_text(d.isoformat())


def daily_republish_due(now: datetime, last_daily: date | None) -> bool:
    """
    True if:
      - current local time is at/after today's scheduled republish time, AND
      - we haven't done the daily republish yet today.
    """
    today = now.date()
    if last_daily == today:
        return False

    target = datetime.combine(today, dt_time(DAILY_REPUBLISH_HOUR, DAILY_REPUBLISH_MINUTE))
    return now >= target


class MqttIpPublisher:
    def __init__(self) -> None:
        self.connected = False

        # Make client_id somewhat unique
        host = socket.gethostname()
        self.client_id = f"{host}-ip-pub"

        self.client = self._make_client()

        # LWT (Last Will) so others can see if Pi goes offline
        try:
            self.client.will_set(MQTT_STATUS_TOPIC, payload="offline", qos=1, retain=True)
        except Exception:
            pass

        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect

    def _make_client(self) -> mqtt.Client:
        """
        Handle paho-mqtt 1.x and 2.x.
        paho-mqtt 2.x prefers CallbackAPIVersion.VERSION2.
        """
        try:
            # paho-mqtt 2.x style
            return mqtt.Client(
                client_id=self.client_id,
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                clean_session=True,
            )
        except TypeError:
            # paho-mqtt 1.x style
            return mqtt.Client(client_id=self.client_id, clean_session=True)

    def on_connect(self, client, userdata, flags, reason_code, properties=None):
        self.connected = True
        logging.info("MQTT connected (reason_code=%s)", reason_code)

        # Publish online status
        try:
            client.publish(MQTT_STATUS_TOPIC, payload="online", qos=1, retain=True)
        except Exception as e:
            logging.warning("Status publish failed: %s", e)

    def on_disconnect(self, client, userdata, reason_code, properties=None):
        self.connected = False
        logging.warning("MQTT disconnected (reason_code=%s)", reason_code)

    def connect_with_retry(self) -> None:
        backoff = 1
        while True:
            try:
                logging.info("Connecting to MQTT %s:%d ...", MQTT_BROKER, MQTT_PORT)
                self.client.connect(MQTT_BROKER, MQTT_PORT, MQTT_KEEPALIVE)
                self.client.loop_start()

                # wait up to ~10 seconds for connect callback
                t0 = time.time()
                while not self.connected and (time.time() - t0) < 10:
                    time.sleep(0.1)

                if self.connected:
                    return

                raise RuntimeError("MQTT connect timed out")

            except Exception as e:
                logging.error("MQTT connect failed: %s", e)
                try:
                    self.client.loop_stop()
                except Exception:
                    pass
                time.sleep(backoff)
                backoff = min(backoff * 2, 30)

    def publish_ip(self, ip: str) -> bool:
        if not self.connected:
            return False

        try:
            info = self.client.publish(
                MQTT_TOPIC, payload=ip, qos=PUBLISH_QOS, retain=PUBLISH_RETAIN
            )
            info.wait_for_publish(timeout=5)
            if info.rc == mqtt.MQTT_ERR_SUCCESS:
                logging.info("Published IP to %s: %s", MQTT_TOPIC, ip)
                return True
            logging.error("Publish failed rc=%s", info.rc)
            return False
        except Exception as e:
            logging.error("Publish exception: %s", e)
            return False

    def close(self):
        try:
            self.client.publish(MQTT_STATUS_TOPIC, payload="offline", qos=1, retain=True)
        except Exception:
            pass
        try:
            self.client.loop_stop()
        except Exception:
            pass
        try:
            self.client.disconnect()
        except Exception:
            pass


def main():
    time.sleep(50)
    logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s [%(levelname)s] %(message)s")

    publisher = MqttIpPublisher()
    publisher.connect_with_retry()

    last_ip = load_last_ip()
    last_daily = load_last_daily_publish_date()

    logging.info("Last saved IP: %s", last_ip)
    logging.info("Last daily republish date: %s", last_daily)

    try:
        while True:
            ip = get_local_ip()
            if ip is None:
                logging.warning("Could not determine local IP (retrying).")
                time.sleep(CHECK_EVERY_SECONDS)
                continue

            now = datetime.now()
            force_daily = daily_republish_due(now, last_daily)

            if ip != last_ip or force_daily:
                reason = "IP changed" if ip != last_ip else "daily republish"
                logging.info("Publishing (%s): %s -> %s", reason, last_ip, ip)

                if publisher.publish_ip(ip):
                    save_last_ip(ip)
                    last_ip = ip

                    if force_daily:
                        save_last_daily_publish_date(now.date())
                        last_daily = now.date()

            time.sleep(CHECK_EVERY_SECONDS)

    except KeyboardInterrupt:
        logging.info("Exiting...")
    finally:
        publisher.close()


if __name__ == "__main__":
    main()
