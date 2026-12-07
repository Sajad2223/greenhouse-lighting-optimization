/*
  ESP32-CAM_HTTP_Capture_MQTT_IP_BESTPRACTICE.ino
  ----------------------------------------------
  - HTTP GET /capture returns a JPEG image
  - Publishes the camera's local IP to MQTT (broker.hivemq.com:1883), retained
  - Publishes IP:
      1) on boot (after MQTT connects)
      2) when IP changes
      3) every 12 hours

  Best-practice capture behavior (for LED on -> photo workflows):
  - DO NOT rely on a big delay inside the HTTP handler (it can cause client timeouts).
  - Prefer: caller waits (you said 2s), then camera does 1–2 warmup frames and returns the “real” frame.
  - Adds a capture mutex + “busy” response to prevent overlapping captures.
  - Optional small pre-delay inside handler (default 0) if you ever need it.

  URL:
    http://<CAM_IP>/           -> info
    http://<CAM_IP>/health     -> JSON health
    http://<CAM_IP>/capture    -> JPEG

  MQTT Topics (default):
    greenhouse/cam/<CAM_ID>/ip        (retained)
    greenhouse/cam/<CAM_ID>/status    (retained)
*/

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiClient.h>
#include <PubSubClient.h>
#include <ESPmDNS.h>

#include "esp_camera.h"
#include "esp_http_server.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

// =========================
// CONFIG (EDIT THESE)
// =========================
static const int CAM_ID = 11;  // <-- set CAM number here (1..12)

// WiFi
static const char* WIFI_SSID     = "";
static const char* WIFI_PASSWORD = "";

// CLOUD MQTT (HiveMQ public)
static const char*     CLOUD_BROKER = "broker.hivemq.com";
static const uint16_t  CLOUD_PORT   = 1883;

// MQTT topic prefix (make it unique to you to avoid collisions on public broker)
static const char* TOPIC_PREFIX = "greenhouse/";

// Republish period (ms) - every 12 hours
static const uint32_t IP_PUBLISH_PERIOD_MS = 12UL * 60UL * 60UL * 1000UL;

// -------- Capture best-practice knobs --------
// You said: caller waits 2s after LED ON before requesting /capture.
// Best practice: keep handler delay = 0, use warmup frames.
static const uint32_t CAPTURE_PRE_DELAY_MS = 0;     // set to 2000 only if you CANNOT delay in caller
static const int      WARMUP_SHOTS         = 2;     // 1–2 is typical
static const uint32_t WARMUP_GAP_MS        = 500;   // small gap between warmup frames
static const uint32_t MIN_JPEG_LEN_BYTES   = 5 * 1024; // basic sanity check (tweak if needed)
static const int      CAPTURE_RETRIES      = 2;     // retries if fb null / too small / not JPEG

// Camera profile (reliability-first defaults)
static const framesize_t CAM_FRAME_SIZE_PSRAM = FRAMESIZE_VGA; // can bump to SVGA/XGA if stable
static const int         CAM_JPEG_QUALITY_PSRAM = 12;          // lower = better quality (10–12 ok)
static const int         CAM_FB_COUNT_PSRAM = 2;               // double buffer if PSRAM is stable

static const framesize_t CAM_FRAME_SIZE_NO_PSRAM = FRAMESIZE_VGA;
static const int         CAM_JPEG_QUALITY_NO_PSRAM = 12;
static const int         CAM_FB_COUNT_NO_PSRAM = 1;

// =========================
// AI Thinker ESP32-CAM pins
// =========================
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

// =========================
// Globals
// =========================
WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);
httpd_handle_t httpServer = nullptr;

String hostname;
String topic_ip;
String topic_status;

uint32_t lastIpPublishMs = 0;
IPAddress lastPublishedIp;
bool lastPublishedIpValid = false;

// Capture mutex (prevents overlapping capture requests)
SemaphoreHandle_t g_captureMutex = nullptr;

// =========================
// Helpers
// =========================
static inline void rtos_delay_ms(uint32_t ms) {
  if (ms == 0) return;
  vTaskDelay(pdMS_TO_TICKS(ms));
}

static bool jpeg_has_markers(const uint8_t* buf, size_t len) {
  if (!buf || len < 4) return false;
  // SOI = FF D8, EOI = FF D9
  return (buf[0] == 0xFF && buf[1] == 0xD8 && buf[len - 2] == 0xFF && buf[len - 1] == 0xD9);
}

String mac_no_colons() {
  String mac = WiFi.macAddress(); // "AA:BB:CC:DD:EE:FF"
  mac.replace(":", "");
  return mac;
}

// =========================
// Camera init/deinit
// =========================
bool deinit_camera() {
  esp_err_t err = esp_camera_deinit();
  return (err == ESP_OK);
}

bool init_camera() {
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

  if (psramFound()) {
    config.frame_size   = CAM_FRAME_SIZE_PSRAM;
    config.jpeg_quality = CAM_JPEG_QUALITY_PSRAM;
    config.fb_count     = CAM_FB_COUNT_PSRAM;
  } else {
    config.frame_size   = CAM_FRAME_SIZE_NO_PSRAM;
    config.jpeg_quality = CAM_JPEG_QUALITY_NO_PSRAM;
    config.fb_count     = CAM_FB_COUNT_NO_PSRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] init failed: 0x%x\n", (int)err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_framesize(s, config.frame_size);
  }

  Serial.printf("[CAM] init ok. framesize=%d jpeg_q=%d fb_count=%d\n",
                (int)config.frame_size, (int)config.jpeg_quality, (int)config.fb_count);
  return true;
}

// =========================
// Robust capture routine
// =========================
camera_fb_t* capture_jpeg_robust() {
  // Optional pre-delay (default 0; you said you wait 2s in caller)
  rtos_delay_ms(CAPTURE_PRE_DELAY_MS);

  // Warmup shots (discard)
  for (int i = 0; i < WARMUP_SHOTS; i++) {
    camera_fb_t* warm = esp_camera_fb_get();
    if (warm) esp_camera_fb_return(warm);
    rtos_delay_ms(WARMUP_GAP_MS);
  }

  for (int attempt = 0; attempt <= CAPTURE_RETRIES; attempt++) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
      Serial.printf("[CAP] fb_get failed (attempt %d)\n", attempt + 1);
    } else {
      bool ok = true;
      if (fb->format != PIXFORMAT_JPEG) ok = false;
      if (fb->len < MIN_JPEG_LEN_BYTES) ok = false;
      if (!jpeg_has_markers(fb->buf, fb->len)) ok = false;

      if (ok) return fb;

      Serial.printf("[CAP] bad jpeg (len=%u fmt=%d) attempt %d\n",
                    (unsigned)fb->len, (int)fb->format, attempt + 1);
      esp_camera_fb_return(fb);
    }

    // Recovery ladder: small delay -> reinit camera on later attempts
    rtos_delay_ms(120);

    if (attempt >= 1) {
      Serial.println("[CAP] reinit camera...");
      deinit_camera();
      rtos_delay_ms(80);
      if (!init_camera()) {
        Serial.println("[CAP] reinit failed");
      }
      rtos_delay_ms(80);
    }
  }

  return nullptr;
}

// =========================
// HTTP Handlers
// =========================
static esp_err_t handle_root(httpd_req_t* req) {
  String msg;
  msg += "ESP32-CAM is running.\n";
  msg += "GET /capture for JPEG.\n";
  msg += "GET /health for JSON.\n";
  httpd_resp_set_type(req, "text/plain");
  return httpd_resp_send(req, msg.c_str(), HTTPD_RESP_USE_STRLEN);
}

static esp_err_t handle_health(httpd_req_t* req) {
  String json = "{";
  json += "\"cam_id\":" + String(CAM_ID) + ",";
  json += "\"ip\":\"" + WiFi.localIP().toString() + "\",";
  json += "\"psram\":" + String(psramFound() ? "true" : "false") + ",";
  json += "\"heap\":" + String((unsigned)ESP.getFreeHeap());
  if (psramFound()) {
    json += ",\"psram_free\":" + String((unsigned)ESP.getFreePsram());
  }
  json += "}";

  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, json.c_str(), HTTPD_RESP_USE_STRLEN);
}

static esp_err_t handle_capture(httpd_req_t* req) {
  // Try-lock (fast): if busy, return 503.
  if (!g_captureMutex || xSemaphoreTake(g_captureMutex, 0) != pdTRUE) {
    httpd_resp_set_type(req, "text/plain");
    httpd_resp_set_hdr(req, "Retry-After", "1");
    return httpd_resp_send(req, "BUSY: capture in progress", HTTPD_RESP_USE_STRLEN);
  }

  // Ensure we always release mutex
  esp_err_t out = ESP_FAIL;

  camera_fb_t* fb = capture_jpeg_robust();
  if (!fb) {
    httpd_resp_set_type(req, "text/plain");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_send(req, "Camera capture failed", HTTPD_RESP_USE_STRLEN);
    out = ESP_FAIL;
    xSemaphoreGive(g_captureMutex);
    return out;
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  out = httpd_resp_send(req, (const char*)fb->buf, fb->len);

  esp_camera_fb_return(fb);
  xSemaphoreGive(g_captureMutex);
  return out;
}

bool start_http_server() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = 80;
  cfg.max_uri_handlers = 8;
  cfg.stack_size = 8192;   // bigger stack helps stability under load
  cfg.recv_wait_timeout = 10;
  cfg.send_wait_timeout = 10;

  if (httpd_start(&httpServer, &cfg) != ESP_OK) {
    Serial.println("[HTTP] start failed");
    return false;
  }

  httpd_uri_t uri_root = { .uri="/", .method=HTTP_GET, .handler=handle_root, .user_ctx=nullptr };
  httpd_uri_t uri_cap  = { .uri="/capture", .method=HTTP_GET, .handler=handle_capture, .user_ctx=nullptr };
  httpd_uri_t uri_h    = { .uri="/health", .method=HTTP_GET, .handler=handle_health, .user_ctx=nullptr };

  httpd_register_uri_handler(httpServer, &uri_root);
  httpd_register_uri_handler(httpServer, &uri_cap);
  httpd_register_uri_handler(httpServer, &uri_h);

  Serial.println("[HTTP] server started on port 80");
  return true;
}

// =========================
// MQTT helpers
// =========================
void mqtt_publish_ip_and_status() {
  if (!mqtt.connected()) return;

  IPAddress ip = WiFi.localIP();
  String ipStr = ip.toString();

  mqtt.publish(topic_ip.c_str(), ipStr.c_str(), true);

  String status = String("{\"status\":\"online\",\"ip\":\"") + ipStr + "\",\"cam_id\":" + CAM_ID + "}";
  mqtt.publish(topic_status.c_str(), status.c_str(), true);

  lastPublishedIp = ip;
  lastPublishedIpValid = true;
  lastIpPublishMs = millis();

  Serial.printf("[MQTT] Published IP=%s to %s (retained)\n", ipStr.c_str(), topic_ip.c_str());
}

bool mqtt_connect() {
  if (mqtt.connected()) return true;

  String clientId = String("esp32cam_") + CAM_ID + "_" + mac_no_colons();

  Serial.printf("[MQTT] Connecting as %s ...\n", clientId.c_str());
  String willMsg = String("{\"status\":\"offline\",\"cam_id\":") + CAM_ID + "}";

  bool ok = mqtt.connect(
    clientId.c_str(),
    topic_status.c_str(), // LWT topic
    0,                    // QoS 0 (PubSubClient)
    true,                 // retained
    willMsg.c_str()
  );

  if (ok) {
    Serial.println("[MQTT] Connected");
    mqtt_publish_ip_and_status();
  } else {
    Serial.printf("[MQTT] Failed rc=%d\n", mqtt.state());
  }
  return ok;
}

// =========================
// WiFi connect
// =========================
void wifi_connect() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);

  Serial.printf("[WIFI] Connecting to %s ...\n", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print(".");
    if (millis() - t0 > 20000) {
      Serial.println("\n[WIFI] Timeout, retrying...");
      t0 = millis();
      WiFi.disconnect(true);
      delay(250);
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
  }

  Serial.println();
  Serial.printf("[WIFI] Connected. IP: %s\n", WiFi.localIP().toString().c_str());
}

// =========================
// Setup/Loop
// =========================
void setup() {
  Serial.begin(115200);
  Serial.setDebugOutput(false);
  delay(300);

  g_captureMutex = xSemaphoreCreateMutex();

  hostname = String("cam-") + CAM_ID;
  topic_ip = String(TOPIC_PREFIX) + "cam/" + CAM_ID + "/ip";
  topic_status = String(TOPIC_PREFIX) + "cam/" + CAM_ID + "/status";

  Serial.printf("[BOOT] CAM_ID=%d host=%s\n", CAM_ID, hostname.c_str());
  Serial.printf("[BOOT] topic_ip=%s\n", topic_ip.c_str());
  Serial.printf("[MEM] PSRAM found: %s\n", psramFound() ? "YES" : "NO");
  Serial.printf("[MEM] Free heap: %u bytes\n", (unsigned)ESP.getFreeHeap());
  if (psramFound()) Serial.printf("[MEM] Free PSRAM: %u bytes\n", (unsigned)ESP.getFreePsram());

  if (!init_camera()) {
    Serial.println("[BOOT] Camera init failed. Rebooting in 3s...");
    delay(3000);
    ESP.restart();
  }

  wifi_connect();

  // Optional mDNS: cam-<id>.local
  if (MDNS.begin(hostname.c_str())) {
    Serial.printf("[MDNS] http://%s.local/\n", hostname.c_str());
  } else {
    Serial.println("[MDNS] failed");
  }

  mqtt.setServer(CLOUD_BROKER, CLOUD_PORT);

  start_http_server();
  mqtt_connect();
}

void loop() {
  // Keep WiFi alive
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[WIFI] Disconnected, reconnecting...");
    wifi_connect();
  }

  // Keep MQTT alive
  if (!mqtt.connected()) {
    mqtt_connect();
  }
  mqtt.loop();

  // Publish IP/status when:
  //  1) on boot / reconnect
  //  2) IP changes
  //  3) every 12 hours
  if (mqtt.connected() && WiFi.status() == WL_CONNECTED) {
    uint32_t now = millis();
    IPAddress curIp = WiFi.localIP();

    bool ipChanged  = (!lastPublishedIpValid) || (curIp != lastPublishedIp);
    bool periodicDue = (uint32_t)(now - lastIpPublishMs) >= IP_PUBLISH_PERIOD_MS;

    if (ipChanged || periodicDue) {
      mqtt_publish_ip_and_status();
    }
  }

  delay(5);
}
