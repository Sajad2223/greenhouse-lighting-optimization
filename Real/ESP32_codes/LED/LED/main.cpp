// IMPORTANT NOTE (fix for Arduino auto-prototype):
// Put enums / types BEFORE includes so Arduino's auto-generated prototypes can see them.

enum RunState {
  ST_CLOUD_CONNECT,
  ST_CLOUD_WAIT_IP,
  ST_LOCAL_CONNECT,
  ST_LOCAL_RUN
};

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClient.h>
#include <PubSubClient.h>

// ======================================================
// WIFI SETTINGS
// ======================================================
static const char* WIFI_SSID     = "";
static const char* WIFI_PASSWORD = "";

// ======================================================
// CLOUD MQTT (ONLY for fetching Raspberry Pi IP)
// ======================================================
static const char* CLOUD_BROKER = "broker.hivemq.com";
static const uint16_t CLOUD_PORT = 1883;

// Must match your Raspberry Pi publisher topic (retained IP)
static const char* CLOUD_TOPIC_IP     = "raspi/greenhouse1/pi1/ip";
static const char* CLOUD_TOPIC_STATUS = "raspi/greenhouse1/pi1/status";   // optional
static const char* CLOUD_TOPIC_ACK    = "raspi/greenhouse1/pi1/ip_ack";   // optional

// ======================================================
// LOCAL MQTT (Raspberry Pi Mosquitto)
// ======================================================
static const uint16_t LOCAL_PORT = 1883;

// Give each ESP32 a unique numeric ID (only used for MQTT client-id strings).
static const int ESP32_ID = 912873817263;

// Choose the LED module/topic this ESP32 should subscribe to:
//   "1-2", "3-4", "5-6", "7-8", "9-10", "11-12"
static const char* LED_MODULE = "9-10";

// If you want to namespace topics, set a prefix (must match the Python sender).
// Examples:
//   ""                  -> topic is exactly "1-2"
//   "greenhouse/led/"    -> topic is "greenhouse/led/1-2"
static const char* LOCAL_TOPIC_PREFIX = "";

// ======================================================
// LED / PWM SETTINGS
// ======================================================
static const float SCALE = 0.83f;     // 100% -> 83% (linear). Set 1.0 if you don't want scaling.
static const uint32_t PWM_FREQ = 1000;
static const uint8_t PWM_RES = 8;
static const uint32_t MAX_DUTY = ((1UL << PWM_RES) - 1UL);

// Define multiple LED outputs on this ESP32 (PWM will be applied to ALL outputs equally)
struct LedOut {
  uint8_t pin;
  int8_t  channel;    // used on core 2.x; on core 3.x it's optional but we keep it for clarity
  bool inverted;      // true means 0% -> MAX_DUTY (OFF), 100% -> 0 (ON)
};

static LedOut LEDS[] = {
  {2, 0, true},  // LED A: GPIO2, channel 0
  {4, 1, true},  // LED B: GPIO4, channel 1
};
static const int LED_COUNT = sizeof(LEDS) / sizeof(LEDS[0]);

// ======================================================
// ROBUSTNESS / TIMERS
// ======================================================
static const unsigned long WIFI_RETRY_MS           = 3000;
static const unsigned long MQTT_RETRY_MS           = 3000;
static const unsigned long CLOUD_FETCH_TIMEOUT_MS  = 15000; // no IP arrives -> retry
static const unsigned long LOCAL_CONNECT_GRACE_MS  = 12000; // can't connect locally -> refresh IP
static const unsigned long LOCAL_TO_CLOUD_FAIL_MS  = 15000; // local disconnected too long -> refresh IP

// ======================================================
// INTERNALS
// ======================================================
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

RunState state = ST_CLOUD_CONNECT;
unsigned long stateEnteredMs = 0;

bool usingCloud = true;

String piIpStr = "";
bool piIpArrived = false;

// For mqtt.setServer(host,port) we keep a stable C string
char localHost[64] = {0};

unsigned long lastWifiAttemptMs = 0;
unsigned long lastMqttAttemptMs = 0;
unsigned long lastLocalGoodMs   = 0;

String localCmdTopic;

// ======================================================
// HELPERS
// ======================================================
static void enterState(RunState s) {
  state = s;
  stateEnteredMs = millis();
  lastMqttAttemptMs = 0;
}

static void connectWiFiNonBlocking() {
  if (WiFi.status() == WL_CONNECTED) return;

  unsigned long now = millis();
  if (now - lastWifiAttemptMs < WIFI_RETRY_MS) return;
  lastWifiAttemptMs = now;

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

static String payloadToString(const byte* payload, unsigned int length) {
  String msg;
  msg.reserve(length + 1);
  for (unsigned int i = 0; i < length; i++) msg += (char)payload[i];
  msg.trim();
  return msg;
}

static bool isLikelyIpString(const String& s) {
  int dots = 0;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '.') dots++;
    else if (!(c >= '0' && c <= '9')) return false;
  }
  if (dots != 3) return false;

  int a, b, c, d;
  if (sscanf(s.c_str(), "%d.%d.%d.%d", &a, &b, &c, &d) != 4) return false;
  if (a < 0 || a > 255 || b < 0 || b > 255 || c < 0 || c > 255 || d < 0 || d > 255) return false;
  return true;
}

static bool mqttConnectNonBlocking(const String& clientId) {
  if (WiFi.status() != WL_CONNECTED) return false;
  if (mqtt.connected()) return true;

  unsigned long now = millis();
  if (now - lastMqttAttemptMs < MQTT_RETRY_MS) return false;
  lastMqttAttemptMs = now;

  return mqtt.connect(clientId.c_str());
}

// ======================================================
// LEDC COMPATIBILITY LAYER (ESP32 core 2.x vs 3.x)
//   - Core 2.x: ledcSetup / ledcAttachPin / ledcWrite(channel,...)
//   - Core 3.x: ledcAttach or ledcAttachChannel / ledcWrite(pin,...) / ledcWriteChannel(...)
// ======================================================
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  #define LEDC_NEW_API 1
#else
  #define LEDC_NEW_API 0
#endif

static bool ledc_attach_pin(uint8_t pin, uint32_t freq, uint8_t res, int8_t channel) {
#if LEDC_NEW_API
  // Prefer deterministic channel if possible
  bool ok = ledcAttachChannel(pin, freq, res, channel);
  if (!ok) {
    // Fallback to auto-channel attach
    ok = ledcAttach(pin, freq, res);
  }
  return ok;
#else
  ledcSetup(channel, freq, res);
  ledcAttachPin(pin, channel);
  return true;
#endif
}

static void ledc_write_duty(uint8_t pin, int8_t channel, uint32_t duty) {
#if LEDC_NEW_API
  (void)channel;
  ledcWrite(pin, duty);
#else
  (void)pin;
  ledcWrite(channel, duty);
#endif
}

// ======================================================
// LED PWM CONTROL
// ======================================================
static void apply_pwm_percent_to_led(int ledIdx, float pwm_percent) {
  if (ledIdx < 0 || ledIdx >= LED_COUNT) return;

  if (pwm_percent < 0.0f) pwm_percent = 0.0f;
  if (pwm_percent > 100.0f) pwm_percent = 100.0f;

  float scaled = pwm_percent * SCALE;
  if (scaled < 0.0f) scaled = 0.0f;
  if (scaled > 100.0f) scaled = 100.0f;

  uint32_t duty_raw = (uint32_t)lround((scaled / 100.0f) * (float)MAX_DUTY);
  uint32_t duty = LEDS[ledIdx].inverted ? (MAX_DUTY - duty_raw) : duty_raw;

  ledc_write_duty(LEDS[ledIdx].pin, LEDS[ledIdx].channel, duty);

  Serial.printf("[LED%d] pwm=%.2f%% scaled=%.2f%% duty=%lu/%lu inv=%d\n",
                ledIdx + 1, pwm_percent, scaled,
                (unsigned long)duty, (unsigned long)MAX_DUTY,
                (int)LEDS[ledIdx].inverted);
}

static void apply_pwm_percent_to_all(float pwm_percent) {
  for (int i = 0; i < LED_COUNT; i++) {
    apply_pwm_percent_to_led(i, pwm_percent);
  }
}

// ======================================================
// LIGHTWEIGHT JSON PARSING (NO ArduinoJson)
// Expected payload:
//   {"pwm_percent":65.0}
// Also accepts:
//   {"pwm":65.0}
//   65.0            (plain number)
// ======================================================
static bool extractFloatField(const String& json, const char* key, float& outVal) {
  int k = json.indexOf(key);
  if (k < 0) return false;
  int colon = json.indexOf(':', k);
  if (colon < 0) return false;

  int i = colon + 1;
  while (i < (int)json.length() && (json[i] == ' ' || json[i] == '\t')) i++;

  int j = i;
  if (j < (int)json.length() && (json[j] == '+' || json[j] == '-')) j++;

  bool any = false;
  while (j < (int)json.length()) {
    char c = json[j];
    if (isDigit(c) || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') { j++; any = true; }
    else break;
  }
  if (!any) return false;

  outVal = json.substring(i, j).toFloat();
  return true;
}

static bool parse_pwm_cmd(const String& msg, float& pwm_percent_out) {
  String s = msg;
  s.trim();
  if (s.length() == 0) return false;

  if (s[0] == '{') {
    float pwm = NAN;
    if (!extractFloatField(s, "\"pwm_percent\"", pwm) &&
        !extractFloatField(s, "pwm_percent", pwm) &&
        !extractFloatField(s, "\"pwm\"", pwm) &&
        !extractFloatField(s, "pwm", pwm)) {
      return false;
    }
    pwm_percent_out = pwm;
    return true;
  }

  // Plain numeric payload
  bool hasDigit = false;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (isDigit(c)) { hasDigit = true; break; }
  }
  if (!hasDigit) return false;

  pwm_percent_out = s.toFloat();
  return true;
}

// ======================================================
// MQTT CALLBACK
// ======================================================
static void mqttCallback(char* topic, byte* payload, unsigned int length) {
  String t = String(topic);
  String msg = payloadToString(payload, length);

  if (usingCloud) {
    if (t == CLOUD_TOPIC_IP) {
      if (isLikelyIpString(msg)) {
        piIpStr = msg;
        piIpArrived = true;

        strncpy(localHost, piIpStr.c_str(), sizeof(localHost) - 1);
        localHost[sizeof(localHost) - 1] = '\0';

        Serial.print("[CLOUD] Received Pi IP: ");
        Serial.println(piIpStr);

        if (mqtt.connected()) {
          String ack = "ESP32_LED got IP: " + piIpStr;
          mqtt.publish(CLOUD_TOPIC_ACK, ack.c_str(), true);
        }
      } else {
        Serial.print("[CLOUD] Ignored invalid IP payload: ");
        Serial.println(msg);
      }
    } else if (t == CLOUD_TOPIC_STATUS) {
      Serial.print("[CLOUD] Pi status: ");
      Serial.println(msg);
    }
    return;
  }

  if (t == localCmdTopic) {
    float pwm;
    if (!parse_pwm_cmd(msg, pwm)) {
      Serial.print("[LOCAL] Bad PWM payload: ");
      Serial.println(msg);
      return;
    }

    Serial.printf("[LOCAL] cmd module=%s pwm=%.2f\n", LED_MODULE, pwm);

    // Apply to ALL LED outputs on this ESP32
    apply_pwm_percent_to_all(pwm);
  }
}

// ======================================================
// BROKER SWITCHING
// ======================================================
static void setCloudBroker() {
  usingCloud = true;
  mqtt.disconnect();
  mqtt.setServer(CLOUD_BROKER, CLOUD_PORT);
  mqtt.setCallback(mqttCallback);
}

static void setLocalBroker() {
  usingCloud = false;
  mqtt.disconnect();
  if (strlen(localHost) == 0) return;
  mqtt.setServer(localHost, LOCAL_PORT);
  mqtt.setCallback(mqttCallback);
}

// ======================================================
// SETUP / LOOP
// ======================================================
void setup() {
  Serial.begin(115200);
  delay(200);

  // Build local command topic: <LOCAL_TOPIC_PREFIX><LED_MODULE>
  localCmdTopic = String(LOCAL_TOPIC_PREFIX) + String(LED_MODULE);

  // ----- LEDC initialization (compatible with core 2.x and 3.x) -----
  for (int i = 0; i < LED_COUNT; i++) {
    bool ok = ledc_attach_pin(LEDS[i].pin, PWM_FREQ, PWM_RES, LEDS[i].channel);
    Serial.printf("[LED%d] attach pin=%u ch=%d ok=%d inv=%d\n",
                  i + 1, LEDS[i].pin, (int)LEDS[i].channel, (int)ok, (int)LEDS[i].inverted);

    // Start OFF
    uint32_t offDuty = LEDS[i].inverted ? MAX_DUTY : 0;
    ledc_write_duty(LEDS[i].pin, LEDS[i].channel, offDuty);
  }

  // WiFi init
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setAutoReconnect(true);

  mqtt.setCallback(mqttCallback);

  Serial.println("[BOOT] Flow: CLOUD -> get Pi IP -> LOCAL subscribe module topic");
  Serial.print("[BOOT] Module: ");
  Serial.println(LED_MODULE);
  Serial.print("[BOOT] Local cmd topic: ");
  Serial.println(localCmdTopic);

  enterState(ST_CLOUD_CONNECT);
}

void loop() {
  connectWiFiNonBlocking();

  if (WiFi.status() != WL_CONNECTED) {
    delay(10);
    return;
  }

  if (mqtt.connected()) mqtt.loop();

  unsigned long now = millis();

  switch (state) {
    case ST_CLOUD_CONNECT: {
      setCloudBroker();

      String clientId = "esp32-led-ipfetch-" + String(ESP32_ID);
      if (mqttConnectNonBlocking(clientId)) {
        Serial.println("[CLOUD] Connected. Subscribing to IP topic...");
        mqtt.subscribe(CLOUD_TOPIC_IP, 0);
        mqtt.subscribe(CLOUD_TOPIC_STATUS, 0); // optional
        piIpArrived = false;
        enterState(ST_CLOUD_WAIT_IP);
      }
      break;
    }

    case ST_CLOUD_WAIT_IP: {
      if (piIpArrived && strlen(localHost) > 0) {
        Serial.println("[CLOUD] IP received. Switching to LOCAL MQTT...");
        mqtt.disconnect();
        enterState(ST_LOCAL_CONNECT);
        break;
      }

      if (now - stateEnteredMs > CLOUD_FETCH_TIMEOUT_MS) {
        Serial.println("[CLOUD] Timeout waiting for IP. Retrying...");
        mqtt.disconnect();
        enterState(ST_CLOUD_CONNECT);
      }
      break;
    }

    case ST_LOCAL_CONNECT: {
      if (strlen(localHost) == 0) {
        Serial.println("[LOCAL] No Pi IP yet. Going back to CLOUD...");
        enterState(ST_CLOUD_CONNECT);
        break;
      }

      setLocalBroker();

      String clientId = "esp32-led-" + String(ESP32_ID);
      if (mqttConnectNonBlocking(clientId)) {
        Serial.print("[LOCAL] Connected. Subscribing to ");
        Serial.println(localCmdTopic);
        mqtt.subscribe(localCmdTopic.c_str(), 0);

        lastLocalGoodMs = now;
        enterState(ST_LOCAL_RUN);
        break;
      }

      if (now - stateEnteredMs > LOCAL_CONNECT_GRACE_MS) {
        Serial.println("[LOCAL] Can't connect. Revolver: fetch IP from CLOUD again...");
        mqtt.disconnect();
        piIpArrived = false;
        enterState(ST_CLOUD_CONNECT);
      }
      break;
    }

    case ST_LOCAL_RUN: {
      if (!mqtt.connected()) {
        if (now - lastLocalGoodMs > LOCAL_TO_CLOUD_FAIL_MS) {
          Serial.println("[LOCAL] Disconnected too long. Revolver: fetch IP from CLOUD again...");
          mqtt.disconnect();
          piIpArrived = false;
          enterState(ST_CLOUD_CONNECT);
        }
        break;
      }

      lastLocalGoodMs = now;
      break;
    }
  }

  delay(5);
}
