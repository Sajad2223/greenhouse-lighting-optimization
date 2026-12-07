// ESP32_PPFD_on_demand.ino
// ------------------------------------------------------------
// Computes PPFD continuously (ADS1115) and ONLY publishes PPFD
// when requested over MQTT.
//
// Topics (per-module):
//   Publish:  "PPFD <N>"          e.g., "PPFD 1"
//   Request:  "PPFD <N>/get"      payload: "get" (anything triggers reply)
//   Status :  "PPFD <N>/status"   (online/offline + optional messages)
//
// Keep the "revolver" logic from your original code:
// - Connect to CLOUD MQTT only to fetch the Raspberry Pi local broker IP (retained).
// - Then connect to LOCAL MQTT (Pi Mosquitto) for request/response traffic.
// ------------------------------------------------------------

// IMPORTANT NOTE (fix for Arduino auto-prototype):
// Put the RunState enum BEFORE all includes.
enum RunState {
  ST_CLOUD_CONNECT,
  ST_CLOUD_WAIT_IP,
  ST_LOCAL_CONNECT,
  ST_LOCAL_RUN
};

#include <WiFi.h>
#include <WiFiClient.h>
#include <PubSubClient.h>
#include <Wire.h>
#include <time.h>
#include <Adafruit_ADS1X15.h>

// =======================
// USER SETTINGS
// =======================
static const char* WIFI_SSID      = "";
static const char* WIFI_PASSWORD  = "";
// static const char* WIFI_SSID      = "";
// static const char* WIFI_PASSWORD  =  "";   // no password
// Set THIS module number (1..6) so it uses topics "PPFD 1" .. "PPFD 6"
static const int   MODULE_NUMBER  = 4;

// Optional human-readable ID for MQTT client ID
static const char* ESP32_ID       = "ESP32_4";

// =======================
// ADS1115 / PPFD SETTINGS
// =======================
static const int I2C_SDA_PIN = 21;
static const int I2C_SCL_PIN = 22;

static const uint8_t ADS1115_ADDR = 0x48;
static const uint8_t PPFD_ADS_CH  = 1;   // A1

Adafruit_ADS1115 ads;
adsGain_t adsGain = GAIN_SIXTEEN;
static bool adsReady = false;

// --- Calibration (keep your own numbers) ---
static const float SENSOR_OFFSET_V = 0.0f;      // V
static const float SENSOR_SCALE    = 100000.0f; // PPFD per volt

static float rawToVolts(int16_t raw) {
  float lsb = 0.0000625f; // default for GAIN_TWO
  if (adsGain == GAIN_TWOTHIRDS)      lsb = 0.0001875f;
  else if (adsGain == GAIN_ONE)       lsb = 0.000125f;
  else if (adsGain == GAIN_TWO)       lsb = 0.0000625f;
  else if (adsGain == GAIN_FOUR)      lsb = 0.00003125f;
  else if (adsGain == GAIN_EIGHT)     lsb = 0.000015625f;
  else if (adsGain == GAIN_SIXTEEN)   lsb = 0.0000078125f;

  // single-ended reads should be >= 0
  if (raw < 0) raw = 0;
  return (float)raw * lsb;
}

static float voltageToPPFD(float volts) {
  float ppfd = (volts - SENSOR_OFFSET_V) * SENSOR_SCALE;
  if (ppfd < 0.0f) ppfd = 0.0f;
  return ppfd;
}

// One PPFD sample (not averaged)
static float readPPFDSample() {
  if (!adsReady) return -1.0f;
  int16_t raw = ads.readADC_SingleEnded(PPFD_ADS_CH);
  float volts = rawToVolts(raw);
  return voltageToPPFD(volts);
}

// =======================
// 5-MINUTE MOVING AVERAGE (non-blocking)
// =======================
// Goal: publish the average PPFD over the *last ~5 minutes*.
//
// Implementation:
//  - Take one PPFD sample every SAMPLE_PERIOD_MS.
//  - Accumulate samples into 1-minute bins.
//  - Compute the average over the most recent 5 minute-bins.
//
// Startup behavior:
//  - Before we have 5 full minutes, we average only the samples we have.
static const uint32_t SAMPLE_PERIOD_MS = 250;     // sampling interval (ms)
static const uint8_t  WINDOW_MINUTES   = 5;       // 5-minute window
static const uint32_t MINUTE_MS        = 60000UL;

struct MinuteBin {
  uint32_t minuteTag;  // floor(millis()/MINUTE_MS)
  double   sum;
  uint32_t count;
};

static MinuteBin bins[WINDOW_MINUTES];
static unsigned long lastSampleMs = 0;
static float latestPpfdAvg5Min = -1.0f;

static void resetBin(uint8_t idx, uint32_t tag) {
  bins[idx].minuteTag = tag;
  bins[idx].sum = 0.0;
  bins[idx].count = 0;
}

static void compute5MinAverage(uint32_t nowMinuteTag) {
  uint32_t oldestAllowed = (nowMinuteTag >= (WINDOW_MINUTES - 1))
                             ? (nowMinuteTag - (WINDOW_MINUTES - 1))
                             : 0;

  double sum = 0.0;
  uint32_t count = 0;

  for (uint8_t i = 0; i < WINDOW_MINUTES; i++) {
    if (bins[i].count == 0) continue;
    if (bins[i].minuteTag < oldestAllowed || bins[i].minuteTag > nowMinuteTag) continue;
    sum += bins[i].sum;
    count += bins[i].count;
  }

  if (count > 0) latestPpfdAvg5Min = (float)(sum / (double)count);
}

static void updatePpfdEstimator(unsigned long nowMs) {
  if (!adsReady) {
    latestPpfdAvg5Min = -1.0f;
    return;
  }

  if (nowMs - lastSampleMs < SAMPLE_PERIOD_MS) return;
  lastSampleMs = nowMs;

  float s = readPPFDSample();
  if (s < 0.0f) return;

  uint32_t minuteTag = (uint32_t)(nowMs / MINUTE_MS);
  uint8_t idx = (uint8_t)(minuteTag % WINDOW_MINUTES);

  // New minute entering this slot => clear it
  if (bins[idx].minuteTag != minuteTag) {
    resetBin(idx, minuteTag);
  }

  bins[idx].sum += (double)s;
  bins[idx].count += 1;

  compute5MinAverage(minuteTag);
}

// =======================
// MQTT (CLOUD -> IP fetch, then LOCAL)
// =======================

// --- CLOUD broker (only used to fetch Pi IP) ---
static const char*     CLOUD_BROKER = "broker.hivemq.com";
static const uint16_t  CLOUD_PORT   = 1883;

// Must match your Raspberry Pi publisher topic
static const char* CLOUD_TOPIC_IP     = "raspi/greenhouse1/pi1/ip";
static const char* CLOUD_TOPIC_STATUS = "raspi/greenhouse1/pi1/status";   // optional
static const char* CLOUD_TOPIC_ACK    = "raspi/greenhouse1/pi1/ip_ack";   // optional

// --- LOCAL broker (on Raspberry Pi) ---
static const uint16_t LOCAL_PORT = 1883;

// =======================
// TOPICS (LOCAL)
// =======================
String topicPPFDValue;   // "PPFD N"
String topicPPFDReq;     // "PPFD N/get"
String topicStatus;      // "PPFD N/status"

// =======================
// TIMING / ROBUSTNESS
// =======================
static const unsigned long WIFI_RETRY_MS     = 3000;
static const unsigned long MQTT_RETRY_MS     = 3000;
static const unsigned long CLOUD_FETCH_TIMEOUT_MS = 15000;
static const unsigned long LOCAL_CONNECT_GRACE_MS  = 12000;
static const unsigned long LOCAL_TO_CLOUD_FAIL_MS  = 15000;

// =======================
// INTERNALS
// =======================
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

RunState state = ST_CLOUD_CONNECT;
unsigned long stateEnteredMs = 0;

bool usingCloud = true;

String piIpStr = "";
bool piIpArrived = false;

// Keep a stable C-string for PubSubClient.setServer()
char localHost[64] = {0};

unsigned long lastWifiAttemptMs = 0;
unsigned long lastMqttAttemptMs = 0;
unsigned long lastLocalGoodMs   = 0;

// ===== Client ID pieces (MAC + ESP32_ID) =====
static String macCompact = "";
static String baseClientId = "";

// =======================
// HELPERS
// =======================
static bool isLikelyIpString(const String& s) {
  if (s.length() < 7 || s.length() > 63) return false;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (!((c >= '0' && c <= '9') || c == '.')) return false;
  }
  return true;
}

static String payloadToString(byte* payload, unsigned int length) {
  String msg;
  msg.reserve(length + 1);
  for (unsigned int i = 0; i < length; i++) msg += (char)payload[i];
  msg.trim();
  return msg;
}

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

// Convert MAC to compact hex (no colons), e.g. "A1B2C3D4E5F6"
static String getMacCompact() {
  uint8_t mac[6];
  WiFi.macAddress(mac);
  char buf[13];
  snprintf(buf, sizeof(buf), "%02X%02X%02X%02X%02X%02X",
           mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
  return String(buf);
}

// Build a unique client ID: "<prefix>-<ESP32_ID>-<MAC>"
static String buildClientId(const char* prefix) {
  // baseClientId already = ESP32_ID + "-" + MAC
  return String(prefix) + "-" + baseClientId;
}

static bool mqttConnectNonBlocking(const String& clientId,
                                  const char* willTopic = nullptr,
                                  const char* willMsg = nullptr,
                                  bool willRetain = true) {
  if (WiFi.status() != WL_CONNECTED) return false;
  if (mqtt.connected()) return true;

  unsigned long now = millis();
  if (now - lastMqttAttemptMs < MQTT_RETRY_MS) return false;
  lastMqttAttemptMs = now;

  bool ok = false;
  if (willTopic && willMsg) {
    ok = mqtt.connect(clientId.c_str(),
                      nullptr, nullptr,
                      willTopic, 0, willRetain, willMsg);
  } else {
    ok = mqtt.connect(clientId.c_str());
  }
  return ok;
}

// =======================
// PUBLISH PPFD (reply)
// =======================
static void publishPpfdNow() {
  if (!mqtt.connected()) return;

  // If we have no samples yet (startup), take one now so we can reply.
  if (latestPpfdAvg5Min < 0.0f) {
    float s = readPPFDSample();
    if (s >= 0.0f) {
      unsigned long nowMs = millis();
      uint32_t minuteTag = (uint32_t)(nowMs / MINUTE_MS);
      uint8_t idx = (uint8_t)(minuteTag % WINDOW_MINUTES);
      if (bins[idx].minuteTag != minuteTag) resetBin(idx, minuteTag);
      bins[idx].sum += (double)s;
      bins[idx].count += 1;
      compute5MinAverage(minuteTag);
    }
  }

  char payload[32];
  // send plain numeric (easy to parse)
  snprintf(payload, sizeof(payload), "%.3f", latestPpfdAvg5Min);
  mqtt.publish(topicPPFDValue.c_str(), payload, false);
}

// =======================
// MQTT CALLBACK
// =======================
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
          String ack = "ESP got IP: " + piIpStr;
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

  // LOCAL: PPFD request
  if (t == topicPPFDReq) {
    // Anything triggers a reply; typical payload is "get"
    publishPpfdNow();
    return;
  }

  // Optional: accept "get" directly on the value topic too
  if (t == topicPPFDValue) {
    if (msg.equalsIgnoreCase("get") || msg == "?") {
      publishPpfdNow();
    }
  }
}

// =======================
// BROKER SWITCHING
// =======================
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

// =======================
// SETUP / LOOP
// =======================
void setup() {
  Serial.begin(115200);
  delay(250);

  // ----- Topics -----
  topicPPFDValue = String("PPFD ") + String(MODULE_NUMBER);
  topicPPFDReq   = topicPPFDValue + "/get";
  topicStatus    = topicPPFDValue + "/status";

  // ----- WiFi -----
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  // ----- Build client ID base = ESP32_ID + "-" + MAC -----
  macCompact = getMacCompact();                 // e.g. A1B2C3D4E5F6
  baseClientId = String(ESP32_ID) + "-" + macCompact;

  Serial.print("[ID] ESP32_ID: ");
  Serial.println(ESP32_ID);
  Serial.print("[ID] MAC: ");
  Serial.println(macCompact);
  Serial.print("[ID] baseClientId: ");
  Serial.println(baseClientId);

  // ----- ADS1115 -----
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  if (!ads.begin(ADS1115_ADDR)) {
    Serial.println("[PPFD] Failed to initialize ADS1115. PPFD will be -1.");
    adsReady = false;
  } else {
    adsReady = true;
    ads.setGain(adsGain);
    Serial.println("[PPFD] ADS1115 initialized OK.");

    int16_t raw = ads.readADC_SingleEnded(PPFD_ADS_CH);
    float v = rawToVolts(raw);
    Serial.print("[PPFD] Raw=");
    Serial.print(raw);
    Serial.print("  Volts=");
    Serial.println(v, 6);
  }

  // ----- 5-minute moving average bins init -----
  for (uint8_t i = 0; i < WINDOW_MINUTES; i++) {
    resetBin(i, 0xFFFFFFFFu);
  }

  // ----- Time (optional, but harmless to keep) -----
  configTzTime("EST5EDT,M3.2.0/2,M11.1.0/2", "pool.ntp.org", "time.nist.gov", "time.google.com");

  mqtt.setCallback(mqttCallback);

  enterState(ST_CLOUD_CONNECT);
}

void loop() {
  // Keep WiFi alive
  connectWiFiNonBlocking();

  if (WiFi.status() != WL_CONNECTED) {
    delay(10);
    return;
  }

  // Update PPFD continuously (non-blocking)
  unsigned long now = millis();
  updatePpfdEstimator(now);

  // Always pump MQTT loop when connected
  if (mqtt.connected()) mqtt.loop();

  switch (state) {
    case ST_CLOUD_CONNECT: {
      setCloudBroker();

      // Client ID now includes MAC + ESP32_ID
      String clientId = buildClientId("cloud-ipfetch");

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

      // Client ID now includes MAC + ESP32_ID
      String clientId = buildClientId("local-ppfd");

      // LWT for local broker
      const char* willTopic = topicStatus.c_str();
      const char* willMsg   = "offline";

      if (mqttConnectNonBlocking(clientId, willTopic, willMsg, true)) {
        Serial.print("[LOCAL] Connected to Pi broker at ");
        Serial.println(localHost);

        mqtt.publish(topicStatus.c_str(), "online", true);

        // Subscribe to PPFD requests
        mqtt.subscribe(topicPPFDReq.c_str(), 0);

        // Optional: allow "get" on the same PPFD value topic
        mqtt.subscribe(topicPPFDValue.c_str(), 0);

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
        } else {
          enterState(ST_LOCAL_CONNECT);
        }
        break;
      }

      lastLocalGoodMs = now;
      // No periodic publishing here. We ONLY publish in response to requests.
      break;
    }
  }

  delay(2);
}
