// ESP32CAM_AIThinker_MQTT_ImageChunked.ino (stabilized capture)
// ------------------------------------------------------------
// Improvements:
//  - Robust capture retry + warmup frames
//  - Camera recover (deinit/init) and optional PWDN power-cycle
//  - Auto-downgrade to safer camera profile after repeated failures
//  - Always publishes /done even on failure (prevents Python hangs)
//  - Reduced heap churn during chunk publishing (no per-chunk String alloc)
//  - META reports real w/h/profile instead of hardcoded UXGA
// ------------------------------------------------------------

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClient.h>
#include <PubSubClient.h>
#include "esp_system.h"
#include "esp_camera.h"
#include "driver/gpio.h"

// --------- SET THIS PER CAMERA (1..12) ----------
static const int CAM_ID = 1;  // <-- CHANGE to 1..12 for each module

// =======================
// WiFi
// =======================
// static const char* WIFI_SSID     = "";
// static const char* WIFI_PASSWORD = "";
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

// MQTT chunking
static const size_t   CHUNK_SIZE = 4096; // bytes per publish
static const uint32_t CLOUD_IP_TIMEOUT_MS = 30000;
static const uint32_t RECONNECT_BACKOFF_MS = 2000;

// Capture robustness knobs
static const int      CAPTURE_MAX_ATTEMPTS = 6;        // per request
static const uint32_t CAPTURE_RETRY_DELAY_MS = 80;
static const int      WARMUP_FRAMES = 2;               // discard after (re)init
static const int      FAILS_BEFORE_RECOVER = 3;        // deinit/init every N streak
static const int      FAILS_BEFORE_DOWNGRADE = 6;      // switch to safer profile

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

// -----------------------
// Camera profiles (auto-downgrade)
// -----------------------
struct CamProfile {
  framesize_t fs;
  int jpeg_quality;     // 0..63 (lower = better quality, larger payload)
  int fb_count;
  int xclk_hz;
  const char* name;
  uint16_t w;
  uint16_t h;
};

static const CamProfile PROFILES[] = {
  // Profile 0: “higher” (needs good power + PSRAM)
  { FRAMESIZE_UXGA, 12, 2, 20000000, "UXGA_q12_x20M", 1600, 1200 },
  // Profile 1: “default stable”
  { FRAMESIZE_SVGA, 12, 2, 20000000, "SVGA_q12_x20M", 800,  600  },
  // Profile 2: “safe mode” (most stable on weak power)
  { FRAMESIZE_VGA,  15, 1, 10000000, "VGA_q15_x10M",  640,  480  }
};

static int      g_profile = 1;              // start here for stability
static uint32_t g_captureFailStreak = 0;
static camera_config_t g_camCfg;
static bool    g_camInited = false;

// -----------------------
// Helpers
// -----------------------
static String makeClientId(const char* tag) {
  uint32_t r = esp_random();
  char buf[80];
  snprintf(buf, sizeof(buf), "ESP32CAM-%d-%s-%08X", CAM_ID, tag, r);
  return String(buf);
}

static void publishStatus(const String& msg) {
  if (mqtt.connected()) mqtt.publish(topicStatus.c_str(), msg.c_str(), false);
}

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
  return String((uint32_t)millis());
}

static bool looksLikeIPv4(const String& s) {
  int dots = 0;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '.') dots++;
    else if (c < '0' || c > '9') return false;
  }
  return (dots == 3);
}

static void cameraWarmup(int frames) {
  for (int i = 0; i < frames; i++) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
    delay(30);
    yield();
  }
}

static void buildCamConfigFromProfile(int idx) {
  const CamProfile& p = PROFILES[idx];

  memset(&g_camCfg, 0, sizeof(g_camCfg));
  g_camCfg.ledc_channel = LEDC_CHANNEL_0;
  g_camCfg.ledc_timer   = LEDC_TIMER_0;
  g_camCfg.pin_d0       = Y2_GPIO_NUM;
  g_camCfg.pin_d1       = Y3_GPIO_NUM;
  g_camCfg.pin_d2       = Y4_GPIO_NUM;
  g_camCfg.pin_d3       = Y5_GPIO_NUM;
  g_camCfg.pin_d4       = Y6_GPIO_NUM;
  g_camCfg.pin_d5       = Y7_GPIO_NUM;
  g_camCfg.pin_d6       = Y8_GPIO_NUM;
  g_camCfg.pin_d7       = Y9_GPIO_NUM;
  g_camCfg.pin_xclk     = XCLK_GPIO_NUM;
  g_camCfg.pin_pclk     = PCLK_GPIO_NUM;
  g_camCfg.pin_vsync    = VSYNC_GPIO_NUM;
  g_camCfg.pin_href     = HREF_GPIO_NUM;
  g_camCfg.pin_sscb_sda = SIOD_GPIO_NUM;
  g_camCfg.pin_sscb_scl = SIOC_GPIO_NUM;
  g_camCfg.pin_pwdn     = PWDN_GPIO_NUM;
  g_camCfg.pin_reset    = RESET_GPIO_NUM;

  g_camCfg.xclk_freq_hz = p.xclk_hz;
  g_camCfg.pixel_format = PIXFORMAT_JPEG;
  g_camCfg.frame_size   = p.fs;
  g_camCfg.jpeg_quality = p.jpeg_quality;
  g_camCfg.fb_count     = p.fb_count;

  if (psramFound()) {
    g_camCfg.fb_location = CAMERA_FB_IN_PSRAM;
    g_camCfg.grab_mode   = CAMERA_GRAB_LATEST;
  } else {
    // no PSRAM => force safest settings
    g_camCfg.frame_size   = FRAMESIZE_VGA;
    g_camCfg.jpeg_quality = 15;
    g_camCfg.fb_count     = 1;
    g_camCfg.fb_location  = CAMERA_FB_IN_DRAM;
    g_camCfg.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  }
}

static void cameraPowerCyclePWDN() {
  // Optional: power-cycle the camera module via PWDN pin.
  // Works on many AI-Thinker boards; harmless if it doesn't.
  gpio_set_direction((gpio_num_t)PWDN_GPIO_NUM, GPIO_MODE_OUTPUT);
  gpio_set_level((gpio_num_t)PWDN_GPIO_NUM, 1); // power down
  delay(120);
  gpio_set_level((gpio_num_t)PWDN_GPIO_NUM, 0); // power up
  delay(120);
}

static bool cameraInitWithProfile(int idx) {
  if (idx < 0) idx = 0;
  if (idx > (int)(sizeof(PROFILES)/sizeof(PROFILES[0])) - 1) idx = (int)(sizeof(PROFILES)/sizeof(PROFILES[0])) - 1;

  g_profile = idx;

  if (g_camInited) {
    esp_camera_deinit();
    g_camInited = false;
    delay(120);
  }

  buildCamConfigFromProfile(g_profile);

  Serial.printf("[cam] init profile=%d (%s) psram=%s\n",
                g_profile, PROFILES[g_profile].name, psramFound() ? "yes" : "no");

  esp_err_t err = esp_camera_init(&g_camCfg);
  if (err != ESP_OK) {
    Serial.printf("[cam] init failed 0x%x\n", err);
    return false;
  }

  g_camInited = true;
  cameraWarmup(WARMUP_FRAMES);
  Serial.println("[cam] initialized");
  return true;
}

static bool cameraRecover(bool allowDowngrade) {
  Serial.printf("[cam] recover (allowDowngrade=%d) streak=%u\n", allowDowngrade ? 1 : 0, (unsigned)g_captureFailStreak);

  // Deinit + power-cycle + reinit
  if (g_camInited) {
    esp_camera_deinit();
    g_camInited = false;
    delay(150);
  }

  cameraPowerCyclePWDN();

  // Try same profile first
  if (cameraInitWithProfile(g_profile)) return true;

  // If allowed, downgrade profile
  if (allowDowngrade) {
    int next = g_profile + 1;
    if (next <= (int)(sizeof(PROFILES)/sizeof(PROFILES[0])) - 1) {
      Serial.printf("[cam] downgrading to profile=%d (%s)\n", next, PROFILES[next].name);
      if (cameraInitWithProfile(next)) return true;
    }
  }

  return false;
}

static camera_fb_t* captureJpegRobust() {
  for (int attempt = 1; attempt <= CAPTURE_MAX_ATTEMPTS; attempt++) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb && fb->format == PIXFORMAT_JPEG && fb->len > 0) {
      g_captureFailStreak = 0;
      return fb;
    }

    if (fb) esp_camera_fb_return(fb);

    g_captureFailStreak++;
    Serial.printf("[cam] capture failed (attempt=%d/%d, streak=%u)\n",
                  attempt, CAPTURE_MAX_ATTEMPTS, (unsigned)g_captureFailStreak);

    // Periodic recovery
    if (g_captureFailStreak % FAILS_BEFORE_RECOVER == 0) {
      cameraRecover(false);
    }
    // Downgrade if it keeps happening
    if (g_captureFailStreak % FAILS_BEFORE_DOWNGRADE == 0) {
      cameraRecover(true);
    }

    // give time for sensor/power + service WiFi/MQTT
    mqtt.loop();
    yield();
    delay(CAPTURE_RETRY_DELAY_MS);
  }
  return nullptr;
}

static void publishErrorMetaDone(const String& reqId, const char* err) {
  char meta[256];
  snprintf(meta, sizeof(meta),
           "{\"req_id\":\"%s\",\"len\":0,\"chunk_size\":%u,\"chunks\":0,"
           "\"err\":\"%s\",\"profile\":\"%s\"}",
           reqId.c_str(), (unsigned)CHUNK_SIZE, err, PROFILES[g_profile].name);

  mqtt.publish(topicMeta.c_str(), meta, false);
  mqtt.publish(topicDone.c_str(), reqId.c_str(), false);
}

static void sendImageOverMqtt(const String& reqId) {
  camera_fb_t* fb = captureJpegRobust();
  if (!fb) {
    publishStatus("capture_failed");
    publishErrorMetaDone(reqId, "capture_failed");
    return;
  }

  const size_t len = fb->len;
  const int chunks = (int)((len + CHUNK_SIZE - 1) / CHUNK_SIZE);
  const CamProfile& p = PROFILES[g_profile];

  // META first
  char meta[256];
  snprintf(meta, sizeof(meta),
           "{\"req_id\":\"%s\",\"len\":%u,\"chunk_size\":%u,\"chunks\":%d,"
           "\"w\":%u,\"h\":%u,\"quality\":%d,\"profile\":\"%s\"}",
           reqId.c_str(),
           (unsigned)len,
           (unsigned)CHUNK_SIZE,
           chunks,
           (unsigned)p.w, (unsigned)p.h,
           p.jpeg_quality,
           p.name);

  mqtt.publish(topicMeta.c_str(), meta, false);

  // Publish chunks (no per-chunk String allocations)
  char chunkTopic[64];
  for (int i = 0; i < chunks; i++) {
    size_t off = (size_t)i * CHUNK_SIZE;
    size_t n = (off + CHUNK_SIZE <= len) ? CHUNK_SIZE : (len - off);

    snprintf(chunkTopic, sizeof(chunkTopic), "CAM %d/chunk/%d", CAM_ID, i);

    // If publish fails (e.g., disconnected), stop early but still release fb + done
    if (!mqtt.publish(chunkTopic, fb->buf + off, n, false)) {
      Serial.println("[mqtt] publish chunk failed (disconnected or packet too large?)");
      publishStatus("publish_failed");
      break;
    }

    delay(2);
    mqtt.loop();
    yield();
  }

  // DONE last (always)
  mqtt.publish(topicDone.c_str(), reqId.c_str(), false);

  esp_camera_fb_return(fb);
  Serial.printf("[cam] sent image req_id=%s len=%u chunks=%d profile=%s\n",
                reqId.c_str(), (unsigned)len, chunks, p.name);
}

// -----------------------
// MQTT callback
// -----------------------
static void mqttCallback(char* topic, uint8_t* payload, unsigned int length) {
  String t(topic);

  // CLOUD: waiting for IP
  if (state == ST_CLOUD_WAIT_IP && t == CLOUD_TOPIC_IP) {
    String msg;
    msg.reserve(length);
    for (unsigned int i = 0; i < length; i++) msg += (char)payload[i];
    msg.trim();

    if (looksLikeIPv4(msg)) {
      localBrokerIp = msg;
    } else {
      // also accept JSON like {"ip":"192.168.1.10"}
      int key = msg.indexOf("\"ip\"");
      if (key >= 0) {
        int colon = msg.indexOf(":", key);
        int q1 = msg.indexOf("\"", colon);
        int q2 = msg.indexOf("\"", q1 + 1);
        if (colon >= 0 && q1 >= 0 && q2 > q1) {
          String ip = msg.substring(q1 + 1, q2);
          ip.trim();
          if (looksLikeIPv4(ip)) localBrokerIp = ip;
        }
      }
    }

    if (localBrokerIp.length() > 0) {
      Serial.printf("[cloud] got local broker IP: %s\n", localBrokerIp.c_str());
      if (CLOUD_TOPIC_ACK) mqtt.publish(CLOUD_TOPIC_ACK, localBrokerIp.c_str(), false);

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

// -----------------------
// Connectivity helpers
// -----------------------
static void ensureWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.printf("[wifi] connecting to %s\n", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) {
    delay(250);
    Serial.print(".");
    yield();
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    WiFi.setSleep(false); // helps stability
    Serial.printf("[wifi] connected. IP=%s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("[wifi] connect timeout");
  }
}

static bool connectMqttCloud() {
  mqtt.setServer(CLOUD_BROKER, CLOUD_PORT);
  mqtt.setCallback(mqttCallback);
  mqtt.setBufferSize((int)(CHUNK_SIZE + 256));

  String cid = makeClientId("CLOUD");
  Serial.printf("[cloud] connecting as %s\n", cid.c_str());

  String willMsg = String("offline CAM ") + CAM_ID;
  bool ok = mqtt.connect(cid.c_str(), CLOUD_TOPIC_STATUS, 0, true, willMsg.c_str());
  if (!ok) {
    Serial.printf("[cloud] connect failed, rc=%d\n", mqtt.state());
    return false;
  }

  mqtt.publish(CLOUD_TOPIC_STATUS, (String("online CAM ") + CAM_ID).c_str(), true);
  mqtt.subscribe(CLOUD_TOPIC_IP, 0);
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

  topicReq    = String("CAM ") + CAM_ID + "/get";
  topicMeta   = String("CAM ") + CAM_ID + "/meta";
  topicDone   = String("CAM ") + CAM_ID + "/done";
  topicStatus = String("CAM ") + CAM_ID + "/status";

  // Start camera (default stable profile)
  if (!cameraInitWithProfile(g_profile)) {
    Serial.println("[cam] initial init failed -> trying safe profile");
    cameraInitWithProfile(2);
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
        // callback transitions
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
