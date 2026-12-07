// ESP32CAM_AIThinker_MQTT_ImageChunked.ino
// ------------------------------------------------------------
// 1) Connect WiFi
// 2) Connect CLOUD MQTT (HiveMQ) to fetch Raspberry Pi LOCAL broker IP (retained)
// 3) Switch to LOCAL MQTT (Pi Mosquitto)
// 4) On request, capture UXGA JPEG and publish in chunks over LOCAL MQTT
// ------------------------------------------------------------

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClient.h>
#include <PubSubClient.h>
#include "esp_system.h"
#include "esp_camera.h"

// --------- SET THIS PER CAMERA (1..12) ----------
static const int CAM_ID = 1;  // <-- CHANGE to 1..12 for each module

// =======================
// WiFi
// =======================
static const char* WIFI_SSID     = "";
static const char* WIFI_PASSWORD = "";

// =======================
// MQTT (CLOUD -> IP fetch, then LOCAL)
// =======================

// --- CLOUD broker (only used to fetch Pi IP) ---
static const char*     CLOUD_BROKER = "broker.hivemq.com";
static const uint16_t  CLOUD_PORT   = 1883;

// Must match your Raspberry Pi publisher topic (retained IP)
static const char* CLOUD_TOPIC_IP     = "raspi/greenhouse1/pi1/ip";
static const char* CLOUD_TOPIC_STATUS = "raspi/greenhouse1/pi1/status";  // optional
static const char* CLOUD_TOPIC_ACK    = "raspi/greenhouse1/pi1/ip_ack";  // optional

// --- LOCAL broker (on Raspberry Pi) ---
static const uint16_t LOCAL_PORT = 1883;

// =======================
// Camera config (AI Thinker OV2640)
// =======================
// Pin map for AI-Thinker ESP32-CAM
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// User-requested "highest quality" settings
// static const framesize_t CAM_FRAME_SIZE = FRAMESIZE_UXGA; // 1600x1200
// static const int         CAM_JPEG_QUALITY = 8;            // lower=better (0-63)
// static const int         CAM_FB_COUNT = 2;
static const framesize_t CAM_FRAME_SIZE = FRAMESIZE_SVGA; // 1280x1024
static const int         CAM_JPEG_QUALITY = 12;           // slightly more compression
static const int         CAM_FB_COUNT = 1; 

// MQTT chunking
static const size_t CHUNK_SIZE = 4096; // bytes per MQTT publish (safe)
static const uint32_t CLOUD_IP_TIMEOUT_MS = 30000;
static const uint32_t RECONNECT_BACKOFF_MS = 2000;

// =======================
// State machine
// =======================
enum RunState {
  ST_WIFI_CONNECT,
  ST_CLOUD_CONNECT,
  ST_CLOUD_WAIT_IP,
  ST_LOCAL_CONNECT,
  ST_LOCAL_RUN
};

static RunState state = ST_WIFI_CONNECT;

// =======================
// Globals
// =======================
static WiFiClient net;
static PubSubClient mqtt(net);

static String localBrokerIp = "";
static uint32_t stateEnterMs = 0;
static uint32_t lastReconnectTryMs = 0;
static int localFailCount = 0;

// Topics (per module)
static String topicReq;
static String topicMeta;
static String topicDone;
static String topicStatus;

static String makeChunkTopic(int seq) {
  char buf[64];
  // e.g. "CAM 1/chunk/12"
  snprintf(buf, sizeof(buf), "CAM %d/chunk/%d", CAM_ID, seq);
  return String(buf);
}

static String makeClientId(const char* tag) {
  // Random client ID each connect: ESP32CAM-<ID>-<tag>-<randhex>
  uint32_t r = esp_random();
  char buf[80];
  snprintf(buf, sizeof(buf), "ESP32CAM-%d-%s-%08X", CAM_ID, tag, r);
  return String(buf);
}

static void publishStatus(const String& msg) {
  if (mqtt.connected()) mqtt.publish(topicStatus.c_str(), msg.c_str(), false);
}

// Very small payload parser:
// Accept "get" or "get:<req_id>"
static String parseReqId(const uint8_t* payload, unsigned int length) {
  String s;
  s.reserve(length);
  for (unsigned int i = 0; i < length; i++) s += (char)payload[i];
  s.trim();

  if (s.startsWith("get:")) {
    String rid = s.substring(4);
    rid.trim();
    if (rid.length() > 0) return rid;
  }
  // fallback: generate id
  return String((uint32_t)millis());
}

static bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;

  config.pixel_format = PIXFORMAT_JPEG;

  // Requested "max-ish"
  config.frame_size   = CAM_FRAME_SIZE;
  config.jpeg_quality = CAM_JPEG_QUALITY;
  config.fb_count     = CAM_FB_COUNT;

  // Prefer PSRAM for large frames
  if (psramFound()) {
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode   = CAMERA_GRAB_LATEST;
  } else {
    // If no PSRAM, reduce to avoid crashes
    config.frame_size   = FRAMESIZE_SVGA;
    config.jpeg_quality = 12;
    config.fb_count     = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[cam] init failed 0x%x\n", err);
    return false;
  }
  Serial.println("[cam] initialized");
  return true;
}

static void sendImageOverMqtt(const String& reqId) {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb || fb->format != PIXFORMAT_JPEG) {
    publishStatus("capture_failed");
    if (fb) esp_camera_fb_return(fb);
    Serial.println("[cam] capture failed");
    return;
  }

  const size_t len = fb->len;
  const int chunks = (int)((len + CHUNK_SIZE - 1) / CHUNK_SIZE);

  // META first
  // Keep meta small (PubSubClient publish QoS0)
  String meta = "{";
  meta += "\"req_id\":\"" + reqId + "\",";
  meta += "\"len\":" + String((uint32_t)len) + ",";
  meta += "\"chunk_size\":" + String((uint32_t)CHUNK_SIZE) + ",";
  meta += "\"chunks\":" + String(chunks) + ",";
  meta += "\"w\":1600,\"h\":1200,";
  meta += "\"quality\":" + String(CAM_JPEG_QUALITY) + ",";
  meta += "\"frame\":\"UXGA\"";
  meta += "}";

  mqtt.publish(topicMeta.c_str(), meta.c_str(), false);

  // Publish chunks
  for (int i = 0; i < chunks; i++) {
    size_t off = (size_t)i * CHUNK_SIZE;
    size_t n = (off + CHUNK_SIZE <= len) ? CHUNK_SIZE : (len - off);

    String t = makeChunkTopic(i);
    mqtt.publish(t.c_str(), fb->buf + off, n, false);

    // small yield to keep WiFi/MQTT happy
    delay(2);
    mqtt.loop();
  }

  // DONE last
  mqtt.publish(topicDone.c_str(), reqId.c_str(), false);

  esp_camera_fb_return(fb);
  Serial.printf("[cam] sent image req_id=%s len=%u chunks=%d\n", reqId.c_str(), (unsigned)len, chunks);
}

static bool looksLikeIPv4(const String& s) {
  // very lightweight check
  int dots = 0;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '.') dots++;
    else if (c < '0' || c > '9') return false;
  }
  return (dots == 3);
}

static void mqttCallback(char* topic, uint8_t* payload, unsigned int length) {
  String t(topic);

  // CLOUD: waiting for IP
  if (state == ST_CLOUD_WAIT_IP && t == CLOUD_TOPIC_IP) {
    String msg;
    msg.reserve(length);
    for (unsigned int i = 0; i < length; i++) msg += (char)payload[i];
    msg.trim();

    // accept plain IP like "192.168.1.10"
    if (looksLikeIPv4(msg)) {
      localBrokerIp = msg;
    } else {
      // also accept JSON like {"ip":"192.168.1.10"}
      int p = msg.indexOf("\"ip\"");
      if (p >= 0) {
        int q1 = msg.indexOf("\"", p + 4);
        q1 = msg.indexOf("\"", q1 + 1); // quote after :
        int q2 = msg.indexOf("\"", q1 + 1);
        if (q1 >= 0 && q2 > q1) {
          String ip = msg.substring(q1 + 1, q2);
          ip.trim();
          if (looksLikeIPv4(ip)) localBrokerIp = ip;
        }
      }
    }

    if (localBrokerIp.length() > 0) {
      Serial.printf("[cloud] got local broker IP: %s\n", localBrokerIp.c_str());
      if (CLOUD_TOPIC_ACK) mqtt.publish(CLOUD_TOPIC_ACK, localBrokerIp.c_str(), false);
      // switch to local
      mqtt.disconnect();
      state = ST_LOCAL_CONNECT;
      stateEnterMs = millis();
    }
    return;
  }

  // LOCAL: request image
  if (state == ST_LOCAL_RUN && t == topicReq) {
    String reqId = parseReqId(payload, length);
    sendImageOverMqtt(reqId);
    return;
  }
}

static void ensureWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.printf("[wifi] connecting to %s\n", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[wifi] connected. IP=%s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("[wifi] connect timeout");
  }
}

static bool connectMqttCloud() {
  mqtt.setServer(CLOUD_BROKER, CLOUD_PORT);
  mqtt.setCallback(mqttCallback);
  mqtt.setBufferSize((int)(CHUNK_SIZE + 256)); // safe even though cloud doesn't send chunks

  String cid = makeClientId("CLOUD");
  Serial.printf("[cloud] connecting as %s\n", cid.c_str());

  // LWT optional
  String willMsg = String("offline CAM ") + CAM_ID;
  bool ok = mqtt.connect(cid.c_str(), CLOUD_TOPIC_STATUS, 0, true, willMsg.c_str());
  if (!ok) {
    Serial.printf("[cloud] connect failed, rc=%d\n", mqtt.state());
    return false;
  }

  mqtt.publish(CLOUD_TOPIC_STATUS, (String("online CAM ") + CAM_ID).c_str(), true);
  mqtt.subscribe(CLOUD_TOPIC_IP, 0); // retained IP should arrive quickly
  Serial.println("[cloud] subscribed to IP topic");
  return true;
}

static bool connectMqttLocal() {
  if (localBrokerIp.length() == 0) return false;

  mqtt.setServer(localBrokerIp.c_str(), LOCAL_PORT);
  mqtt.setCallback(mqttCallback);
  mqtt.setBufferSize((int)(CHUNK_SIZE + 256));

  String cid = makeClientId("LOCAL");
  Serial.printf("[local] connecting to %s:%u as %s\n", localBrokerIp.c_str(), LOCAL_PORT, cid.c_str());

  String willMsg = String("offline CAM ") + CAM_ID;
  bool ok = mqtt.connect(cid.c_str(), topicStatus.c_str(), 0, true, willMsg.c_str());
  if (!ok) {
    Serial.printf("[local] connect failed, rc=%d\n", mqtt.state());
    return false;
  }

  mqtt.publish(topicStatus.c_str(), (String("online CAM ") + CAM_ID).c_str(), true);
  mqtt.subscribe(topicReq.c_str(), 0);

  Serial.printf("[local] subscribed: %s\n", topicReq.c_str());
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(200);

  // Build per-module topics
  topicReq    = String("CAM ") + CAM_ID + "/get";
  topicMeta   = String("CAM ") + CAM_ID + "/meta";
  topicDone   = String("CAM ") + CAM_ID + "/done";
  topicStatus = String("CAM ") + CAM_ID + "/status";

  // Init camera
  if (!initCamera()) {
    Serial.println("[fatal] camera init failed");
  }

  state = ST_WIFI_CONNECT;
  stateEnterMs = millis();
}

void loop() {
  ensureWiFi();
  if (WiFi.status() != WL_CONNECTED) {
    delay(500);
    return;
  }

  // Run state machine
  switch (state) {
    case ST_WIFI_CONNECT: {
      state = ST_CLOUD_CONNECT;
      stateEnterMs = millis();
      break;
    }

    case ST_CLOUD_CONNECT: {
      if (millis() - lastReconnectTryMs < RECONNECT_BACKOFF_MS) break;
      lastReconnectTryMs = millis();

      if (connectMqttCloud()) {
        state = ST_CLOUD_WAIT_IP;
        stateEnterMs = millis();
      }
      break;
    }

    case ST_CLOUD_WAIT_IP: {
      mqtt.loop();

      if (localBrokerIp.length() > 0) {
        // callback will transition
        break;
      }
      if (millis() - stateEnterMs > CLOUD_IP_TIMEOUT_MS) {
        Serial.println("[cloud] IP fetch timeout; retry cloud connect");
        mqtt.disconnect();
        state = ST_CLOUD_CONNECT;
        stateEnterMs = millis();
      }
      break;
    }

    case ST_LOCAL_CONNECT: {
      if (millis() - lastReconnectTryMs < RECONNECT_BACKOFF_MS) break;
      lastReconnectTryMs = millis();

      if (connectMqttLocal()) {
        localFailCount = 0;
        state = ST_LOCAL_RUN;
        stateEnterMs = millis();
      } else {
        localFailCount++;
        // If local keeps failing, re-fetch IP from cloud (Pi IP may have changed)
        if (localFailCount >= 5) {
          Serial.println("[local] too many failures; re-fetch IP from cloud");
          localFailCount = 0;
          localBrokerIp = "";
          mqtt.disconnect();
          state = ST_CLOUD_CONNECT;
          stateEnterMs = millis();
        }
      }
      break;
    }

    case ST_LOCAL_RUN: {
      if (!mqtt.connected()) {
        Serial.println("[local] disconnected -> reconnect");
        state = ST_LOCAL_CONNECT;
        stateEnterMs = millis();
        break;
      }
      mqtt.loop();
      break;
    }
  }

  delay(5);
}
