#!/usr/bin/env python3
"""
led_pwm_sender.py
-----------------
Publish LED PWM commands to your LOCAL MQTT broker (Mosquitto on Raspberry Pi)
for ESP32 LED modules that subscribe by *module topic*.

You choose the LED module topic from:
  "1-2", "3-4", "5-6", "7-8", "9-10", "11-12"

Payload (clean JSON):
  {"pwm_percent":52.5}

Topic:
  <prefix><module>
By default prefix is empty, so topics are exactly: "1-2", "3-4", ...

Examples:
  # Send 55% PWM to module "1-2"
  python3 led_pwm_sender.py --module 1-2 --pwm 55

  # Send 70% and retain it
  python3 led_pwm_sender.py --module 7-8 --pwm 70 --retain

  # If you prefer a namespaced topic, use a prefix on BOTH sender + ESP32, e.g.:
  # topic becomes greenhouse/led/1-2
  python3 led_pwm_sender.py --prefix greenhouse/led/ --module 1-2 --pwm 60

  # Interactive mode
  python3 led_pwm_sender.py --interactive --module 1-2
"""

import argparse
import json
import sys
import time

try:
    import paho.mqtt.client as mqtt
except ImportError:
    print(
        "ERROR: paho-mqtt is not installed.\n"
        "Install (recommended in a venv):\n"
        "  python3 -m venv venv\n"
        "  source venv/bin/activate\n"
        "  pip install paho-mqtt\n",
        file=sys.stderr,
    )
    raise


ALLOWED_MODULES = ("1-2", "3-4", "5-6", "7-8", "9-10", "11-12")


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
            raise TimeoutError(
                f"Could not connect to MQTT broker at {self.host}:{self.port} within {timeout} seconds."
            )

    def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = True, timeout: float = 5.0) -> None:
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


def build_topic(prefix: str, module: str) -> str:
    # keep prefix exactly as user provided (empty is allowed)
    return f"{prefix}{module}"


def build_payload(pwm_percent: float) -> str:
    msg = {"pwm_percent": float(pwm_percent)}
    return json.dumps(msg, separators=(",", ":"))


def parse_args():
    p = argparse.ArgumentParser(description="Send PWM commands to ESP32 LED modules via LOCAL MQTT.")
    p.add_argument("--broker", default="127.0.0.1", help="MQTT broker host (default: 127.0.0.1, i.e., this Pi).")
    p.add_argument("--port", type=int, default=1883, help="MQTT broker port (default: 1883).")
    p.add_argument(
        "--prefix",
        default="",
        help='Optional topic prefix (default: ""). Example: greenhouse/led/ (topic becomes greenhouse/led/1-2).',
    )
    p.add_argument("--module", choices=ALLOWED_MODULES, default="1-2", help="Which LED module to control.")
    p.add_argument("--pwm", type=float, default=None, help="PWM percent (0..100). If omitted, use --interactive.")
    p.add_argument("--qos", type=int, default=2, choices=[0, 1, 2], help="MQTT QoS (default: 0).")
#     p.add_argument("--retain", action="store_true", help="Publish with retain flag (optional).")
    p.add_argument("--retain", dest="retain", action="store_true", default=True,
                   help="Publish with retain flag (default: ON).")
    p.add_argument("--no-retain", dest="retain", action="store_false",
                   help="Disable MQTT retained message.")

    p.add_argument("--repeat", type=float, default=None, help="Re-publish every N seconds (e.g., --repeat 2).")
    p.add_argument("--interactive", action="store_true", help="Interactive mode: type PWM values; 'q' to quit.")
    p.add_argument("--quiet", action="store_true", help="Less prints.")
    return p.parse_args()


def interactive_loop(pub: MqttPublisher, prefix: str, module: str, qos: int, retain: bool):
    cur_module = module
    print(
        "Interactive mode. Enter PWM (0..100). Commands:\n"
        "  - q                quit\n"
        "  - module <name>     set module (one of: 1-2, 3-4, 5-6, 7-8, 9-10, 11-12)\n"
    )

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

        if line.lower().startswith("module "):
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip() in ALLOWED_MODULES:
                cur_module = parts[1].strip()
                print(f"Now controlling module {cur_module}")
            else:
                print("Usage: module 1-2")
            continue

        # otherwise treat as pwm value
        try:
            pwm = float(line)
        except ValueError:
            print("Enter a number 0..100, or commands: module <1-2|...|11-12>, q")
            continue

        pwm = clamp(pwm, 0.0, 100.0)
        topic = build_topic(prefix, cur_module)
        payload = build_payload(pwm)
        try:
            pub.publish(topic, payload, qos=qos, retain=retain)
        except Exception as e:
            print(f"Publish failed: {e}")


def main():
    args = parse_args()
    verbose = not args.quiet

    topic = build_topic(args.prefix, args.module)
    client_id = f"pi-led-sender-{args.module.replace('-', '')}"

    pub = MqttPublisher(args.broker, args.port, client_id=client_id, verbose=verbose)

    try:
        pub.connect(timeout=10.0)

        if args.interactive or args.pwm is None:
            interactive_loop(pub, args.prefix, args.module, args.qos, args.retain)
            return

        pwm = clamp(args.pwm, 0.0, 100.0)
        payload = build_payload(pwm)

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
