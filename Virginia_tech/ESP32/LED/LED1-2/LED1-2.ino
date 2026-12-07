// IMPORTANT NOTE (fix for Arduino auto-prototype):
// Put enum BEFORE includes.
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
// USER SETTINGS
// ======================================================
static const char* WIFI_SSID     = "";
static const char* WIFI_PASSWORD = "";

// ---- Name your module (compile per ESP32) ----
// Make sure it CONTAINS one of these substrings:  "1-2","3-4","5-6","7-8","9-10","11-12"
static const char* MODULE_NAME = "esp32-led-1-2";

// --- CLOUD broker (only used to fetch Raspberry Pi IP) ---
static const char* CLOUD_BROKER = "broker.hivemq.com";
static const uint16_t CLOUD_PORT = 1883;

// Must match your Raspberry Pi publisher topic
static const char* CLOUD_TOPIC_IP     = "raspi/greenhouse1/pi1/ip";
static const char* CLOUD_TOPIC_STATUS = "raspi/greenhouse1/pi1/status";   // optional
static const char* CLOUD_TOPIC_ACK    = "raspi/greenhouse1/pi1/ip_ack";   // optional

// --- LOCAL broker (on Raspberry Pi) ---
static const uint16_t LOCAL_PORT = 1883;

// ======================================================
// LED / PWM (LEDC) SETTINGS
// ======================================================

// Choose LEDC API: 1 = new (ledcAttachChannel + ledcWrite(pin,duty))
//                 0 = legacy (ledcSetup + ledcAttachPin + ledcWrite(channel,duty))
#define USE_NEW_LEDC_API 1

static const int LED_PIN_A = 2;   // GPIO2
static const int LED_PIN_B = 4;   // GPIO4

static const bool PWM_INVERTED = false;  // set true ONLY if your driver is inverted

static const uint8_t LED_CH_A = 0;
static const uint8_t LED_CH_B = 1;
static const uint32_t PWM_FREQ = 1000;
static const uint8_t PWM_RES = 8;
static const uint32_t MAX_DUTY = ((1UL << PWM_RES) - 1UL); // 255 for 8-bit

// ======================================================
// TIMING / ROBUSTNESS
// ======================================================
static const unsigned long WIFI_RETRY_MS           = 3000;
static const unsigned long MQTT_RETRY_MS           = 3000;
static const unsigned long CLOUD_FETCH_TIMEOUT_MS  = 15000;
static const unsigned long LOCAL_CONNECT_GRACE_MS  = 12000;
static const unsigned long LOCAL_TO_CLOUD_FAIL_MS  = 15000;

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

// Stable C-string for setServer()
char localHost[64] = {0};

unsigned long lastWifiAttemptMs = 0;
unsigned long lastMqttAttemptMs = 0;
unsigned long lastLocalGoodMs   = 0;

String localTopicPwm;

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

static String chooseTopicFromModuleName(const String& name) {
  const char* topics[] = {"1-2","3-4","5-6","7-8","9-10","11-12"};

  for (auto t : topics) {
    if (name.indexOf(t) >= 0) return String(t);
    // also accept underscores in name like "1_2"
    String alt = String(t);
    alt.replace("-", "_");
    if (name.indexOf(alt) >= 0) return String(t);
  }
  // fallback
  return String("1-2");
}

// ======================================================
// LED PWM CONTROL
// Payload options supported:
//   - "128"        => raw duty (0..255 for 8-bit)
//   - "50%"        => percent (0..100) converted to duty
//   - JSON: {"duty":128}  or {"pwm_percent":50}
// ======================================================
static void writeDutyBoth(uint32_t duty_raw) {
  if (duty_raw > MAX_DUTY) duty_raw = MAX_DUTY;
  uint32_t duty = PWM_INVERTED ? (MAX_DUTY - duty_raw) : duty_raw;

#if USE_NEW_LEDC_API
  bool okA = ledcWrite((uint8_t)LED_PIN_A, duty);
  bool okB = ledcWrite((uint8_t)LED_PIN_B, duty);
  if (!okA) ledcWrite(LED_CH_A, duty);
  if (!okB) ledcWrite(LED_CH_B, duty);
#else
  ledcWrite(LED_CH_A, duty);
  ledcWrite(LED_CH_B, duty);
#endif

  Serial.printf("[LED] duty_raw=%lu duty=%lu/%lu (inv=%d) -> GPIO%d,GPI0%d\n",
                (unsigned long)duty_raw, (unsigned long)duty, (unsigned long)MAX_DUTY,
                (int)PWM_INVERTED, LED_PIN_A, LED_PIN_B);
}

static bool parseDutyFromPayload(const String& msg, uint32_t* duty_out) {
  String s = msg;
  s.trim();
  if (s.length() == 0) return false;

  // JSON support (very lightweight parsing)
  if (s[0] == '{') {
    int kDuty = s.indexOf("\"duty\"");
    if (kDuty < 0) kDuty = s.indexOf("duty");
    int kPct  = s.indexOf("pwm_percent");

    if (kDuty >= 0) {
      int colon = s.indexOf(':', kDuty);
      if (colon < 0) return false;
      String num = s.substring(colon + 1);
      num.replace("}", ""); num.replace(",", ""); num.trim();
      long v = num.toInt();
      if (v < 0) v = 0;
      *duty_out = (uint32_t)v;
      return true;
    }

    if (kPct >= 0) {
      int colon = s.indexOf(':', kPct);
      if (colon < 0) return false;
      String num = s.substring(colon + 1);
      num.replace("}", ""); num.replace(",", ""); num.trim();
      float pct = num.toFloat();
      if (pct < 0) pct = 0;
      if (pct > 100) pct = 100;
      *duty_out = (uint32_t)round((pct / 100.0f) * (float)MAX_DUTY);
      return true;
    }

    return false;
  }

  // Percent format like "50%"
  if (s.endsWith("%")) {
    s.remove(s.length() - 1);
    s.trim();
    float pct = s.toFloat();
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    *duty_out = (uint32_t)round((pct / 100.0f) * (float)MAX_DUTY);
    return true;
  }

  // Raw duty integer
  long v = s.toInt();            // "128" -> 128, "128.0" -> 128
  if (v == 0 && s != "0" && s != "0.0" && s != "0.00") return false;
  if (v < 0) v = 0;
  *duty_out = (uint32_t)v;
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
          String ack = String(MODULE_NAME) + " got IP: " + piIpStr;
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

  // LOCAL broker: expect PWM on selected topic (e.g., "7-8")
  if (t == localTopicPwm) {
    uint32_t duty_raw = 0;
    if (!parseDutyFromPayload(msg, &duty_raw)) {
      Serial.print("[LOCAL] Bad PWM payload: ");
      Serial.println(msg);
      return;
    }
    writeDutyBoth(duty_raw);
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

  // WiFi hostname (optional)
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(MODULE_NAME);

  // Choose the topic from MODULE_NAME
  localTopicPwm = chooseTopicFromModuleName(String(MODULE_NAME));
  Serial.printf("[CFG] MODULE_NAME=%s -> subscribing to LOCAL topic: %s\n",
                MODULE_NAME, localTopicPwm.c_str());

  // ----- LEDC init -----
#if USE_NEW_LEDC_API
  bool okA = ledcAttachChannel(LED_PIN_A, PWM_FREQ, PWM_RES, (int8_t)LED_CH_A);
  bool okB = ledcAttachChannel(LED_PIN_B, PWM_FREQ, PWM_RES, (int8_t)LED_CH_B);
  Serial.printf("[LED] ledcAttachChannel A=%d B=%d (pinA=%d chA=%d, pinB=%d chB=%d)\n",
                (int)okA, (int)okB, LED_PIN_A, LED_CH_A, LED_PIN_B, LED_CH_B);
#else
  ledcSetup(LED_CH_A, PWM_FREQ, PWM_RES);
  ledcSetup(LED_CH_B, PWM_FREQ, PWM_RES);
  ledcAttachPin(LED_PIN_A, LED_CH_A);
  ledcAttachPin(LED_PIN_B, LED_CH_B);
  Serial.printf("[LED] legacy LEDC OK (pinA=%d chA=%d, pinB=%d chB=%d)\n",
                LED_PIN_A, LED_CH_A, LED_PIN_B, LED_CH_B);
#endif

  // Start OFF
  writeDutyBoth(0);

  // WiFi connect
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setAutoReconnect(true);

  mqtt.setCallback(mqttCallback);

  Serial.println("[BOOT] CLOUD -> get IP -> LOCAL subscribe PWM topic");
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
      String clientId = String("esp32-ipfetch-") + MODULE_NAME;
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
        Serial.println("[LOCAL] No Pi IP yet. Back to CLOUD...");
        enterState(ST_CLOUD_CONNECT);
        break;
      }

      setLocalBroker();
      String clientId = String("esp32-led-") + MODULE_NAME;

      if (mqttConnectNonBlocking(clientId)) {
        Serial.print("[LOCAL] Connected. Subscribing to: ");
        Serial.println(localTopicPwm);
        mqtt.subscribe(localTopicPwm.c_str(), 0);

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
