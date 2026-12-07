#!/usr/bin/env python3
"""
led_pwm_sender.py
-----------------
Publish LED PWM commands to your LOCAL MQTT broker (Mosquitto on Raspberry Pi)
for the ESP32 multi-LED Option-B firmware.

Publishes JSON like:
  {"led": 1, "mode": "prediction", "pwm_percent": 52.5}

Default topic (matches the ESP32 firmware I provided):
  greenhouse/esp32/<ESP32_ID>/led/cmd

Examples:
  # Send LED1 prediction 55%
  python3 led_pwm_sender.py --esp32-id 1 --led 1 --mode prediction --pwm 55

  # Send LED2 heuristic 70% and retain it
  python3 led_pwm_sender.py --esp32-id 1 --led 2 --mode heuristic --pwm 70 --retain

  # Interactive mode (type pwm values; 'q' to quit)
  python3 led_pwm_sender.py --interactive --esp32-id 1 --led 1 --mode prediction

  # Re-send every 2 seconds (useful for testing)
  python3 led_pwm_sender.py --esp32-id 1 --led 1 --mode prediction --pwm 40 --repeat 2
"""

import argparse
import json
import sys
import time
from typing import Optional

try:
    import paho.mqtt.client as mqtt
except ImportError:
    print("ERROR: paho-mqtt is not installed.\n"
          "Install (recommended in a venv):\n"
          "  python3 -m venv venv\n"
          "  source venv/bin/activate\n"
          "  pip install paho-mqtt\n", file=sys.stderr)
    raise


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class MqttPublisher:
    def __init__(self, host: str, port: int, client_id: str, keepalive: int = 30, verbose: bool = True):
        self.host = host
        self.port = port
        self.keepalive = keepalive
        self.verbose = verbose
        self._connected = False

        # Support both old and new paho-mqtt callback API without warnings when possible
        try:
            self.client = mqtt.Client(
                client_id=client_id,
                clean_session=True,
                protocol=mqtt.MQTTv311,
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,  # type: ignore[attr-defined]
            )
        except Exception:
            # Older paho-mqtt versions don't support callback_api_version
            self.client = mqtt.Client(client_id=client_id, clean_session=True, protocol=mqtt.MQTTv311)

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

        # Auto-reconnect backoff
        try:
            self.client.reconnect_delay_set(min_delay=1, max_delay=30)
        except Exception:
            pass

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):  # paho v2 uses reason_code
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

    def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False, timeout: float = 5.0) -> None:
        if not self._connected:
            # Let the client attempt reconnect in background; wait briefly
            t0 = time.time()
            while not self._connected and (time.time() - t0) < timeout:
                time.sleep(0.05)

        if not self._connected:
            raise ConnectionError("MQTT not connected (publish failed).")

        info = self.client.publish(topic, payload, qos=qos, retain=retain)
        info.wait_for_publish(timeout=timeout)

        if self.verbose:
            r = "retain" if retain else "no-retain"
            print(f"[PUB] topic={topic} qos={qos} {r} payload={payload}")

    def close(self) -> None:
        try:
            self.client.loop_stop()
        except Exception:
            pass
        try:
            self.client.disconnect()
        except Exception:
            pass


def build_topic(esp32_id: int) -> str:
    return f"greenhouse/esp32/{esp32_id}/led/cmd"


def build_payload(led: int, mode: str, pwm: float) -> str:
    msg = {
        "led": int(led),
        "mode": str(mode),
        "pwm_percent": float(pwm),
    }
    return json.dumps(msg, separators=(",", ":"))


def parse_args():
    p = argparse.ArgumentParser(description="Send PWM commands to ESP32 LEDs via LOCAL MQTT.")
    p.add_argument("--broker", default="127.0.0.1", help="MQTT broker host (default: 127.0.0.1, i.e., this Pi).")
    p.add_argument("--port", type=int, default=1883, help="MQTT broker port (default: 1883).")
    p.add_argument("--esp32-id", type=int, default=1, help="ESP32_ID used in the topic (default: 1).")
    p.add_argument("--led", type=int, default=1, help="LED number (1-based). You can change this any time.")
    p.add_argument("--mode", choices=["prediction", "heuristic"], default="prediction",
                   help="Which controller mode this PWM belongs to.")
    p.add_argument("--pwm", type=float, default=None, help="PWM percent (0..100). If omitted, use --interactive.")
    p.add_argument("--qos", type=int, default=0, choices=[0, 1, 2], help="MQTT QoS (default: 0).")
    p.add_argument("--retain", action="store_true", help="Publish with retain flag (optional).")
    p.add_argument("--repeat", type=float, default=None,
                   help="Re-publish every N seconds (e.g., --repeat 2).")
    p.add_argument("--interactive", action="store_true",
                   help="Interactive mode: type PWM values; 'q' to quit.")
    p.add_argument("--quiet", action="store_true", help="Less prints.")
    return p.parse_args()


def interactive_loop(pub: MqttPublisher, topic: str, led: int, mode: str, qos: int, retain: bool):
    print("Interactive mode. Enter PWM (0..100). Commands: 'q' quit, 'led N', 'mode prediction|heuristic'.")
    cur_led = led
    cur_mode = mode

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        if line.lower() in ("q", "quit", "exit"):
            break

        if line.lower().startswith("led "):
            try:
                cur_led = int(line.split()[1])
                print(f"Now controlling LED {cur_led}")
            except Exception:
                print("Usage: led 1")
            continue

        if line.lower().startswith("mode "):
            m = line.split()[1].lower() if len(line.split()) > 1 else ""
            if m in ("prediction", "heuristic"):
                cur_mode = m
                print(f"Now mode = {cur_mode}")
            else:
                print("Usage: mode prediction")
            continue

        # otherwise treat as pwm value
        try:
            pwm = float(line)
        except ValueError:
            print("Enter a number 0..100, or commands: led N, mode <prediction|heuristic>, q")
            continue

        pwm = clamp(pwm, 0.0, 100.0)
        payload = build_payload(cur_led, cur_mode, pwm)
        try:
            pub.publish(topic, payload, qos=qos, retain=retain)
        except Exception as e:
            print(f"Publish failed: {e}")


def main():
    args = parse_args()
    verbose = not args.quiet

    topic = build_topic(args.esp32_id)
    client_id = f"pi-led-sender-esp32{args.esp32_id}"

    pub = MqttPublisher(args.broker, args.port, client_id=client_id, verbose=verbose)

    try:
        pub.connect(timeout=10.0)

        if args.interactive or args.pwm is None:
            interactive_loop(pub, topic, args.led, args.mode, args.qos, args.retain)
            return

        pwm = clamp(args.pwm, 0.0, 100.0)
        payload = build_payload(args.led, args.mode, pwm)

        if args.repeat is None:
            pub.publish(topic, payload, qos=args.qos, retain=args.retain)
        else:
            period = max(0.05, float(args.repeat))
            if verbose:
                print(f"[INFO] Re-publishing every {period}s. Ctrl+C to stop.")
            while True:
                pub.publish(topic, payload, qos=args.qos, retain=args.retain)
                time.sleep(period)

    except KeyboardInterrupt:
        pass
    finally:
        pub.close()


if __name__ == "__main__":
    main()
