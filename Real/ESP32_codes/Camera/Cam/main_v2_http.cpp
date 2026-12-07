/*
  ESP32-CAM_HTTP_Capture_MQTT_IP.ino
  ---------------------------------
  - HTTP GET /capture returns a JPEG image
  - Publishes the camera's local IP to MQTT (broker.hivemq.com:1883), retained
  - Publishes IP:
      1) on boot (after MQTT connects)
      2) when IP changes
      3) every 12 hours

  URL:
    http://<CAM_IP>/           -> info
    http://<CAM_IP>/capture    -> JPEG

  MQTT Topics (default):
    greenhouse/cam/<CAM_ID>/ip        (retained)
    greenhouse/cam/<CAM_ID>/status    (retained)

  Notes:
  - The IP is your local LAN IP; the Python downloader must be on the same LAN/VPN.
*/

#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <ESPmDNS.h>

#include "esp_camera.h"
#include "esp_http_server.h"

// =========================
// CONFIG (EDIT THESE)
// =========================
static const int CAM_ID = 12;  // <-- set CAM number here (1..12)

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

// Last publish tracking
uint32_t lastIpPublishMs = 0;      // last periodic publish timestamp (ms)
IPAddress lastPublishedIp;         // last IP we published
bool lastPublishedIpValid = false; // have we published at least once?

// =========================
// Camera init
// =========================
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

  // If PSRAM is available, use higher resolution / better buffers
  if (psramFound()) {
    config.frame_size   = FRAMESIZE_XGA; // 1024x768
    config.jpeg_quality = 10;            // lower is better quality (10-12 ok)
    config.fb_count     = 2;
  } else {
    config.frame_size   = FRAMESIZE_VGA; // 640x480
    config.jpeg_quality = 12;
    config.fb_count     = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] init failed: 0x%x\n", (int)err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  // Optional tweaks
  s->set_framesize(s, config.frame_size);
  return true;
}

// =========================
// HTTP Handlers
// =========================
static esp_err_t handle_root(httpd_req_t* req) {
  const char* msg =
    "ESP32-CAM is running.\n"
    "GET /capture for JPEG.\n";
  httpd_resp_set_type(req, "text/plain");
  return httpd_resp_send(req, msg, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t handle_capture(httpd_req_t* req) {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    httpd_resp_set_type(req, "text/plain");
    httpd_resp_send(req, "Camera capture failed", HTTPD_RESP_USE_STRLEN);
    return ESP_FAIL;
  }

  // Must be JPEG (we configured PIXFORMAT_JPEG)
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t res = httpd_resp_send(req, (const char*)fb->buf, fb->len);

  esp_camera_fb_return(fb);
  return res;
}

bool start_http_server() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.max_uri_handlers = 8;
  config.stack_size = 8192;

  if (httpd_start(&httpServer, &config) != ESP_OK) {
    Serial.println("[HTTP] start failed");
    return false;
  }

  httpd_uri_t uri_root = {
    .uri       = "/",
    .method    = HTTP_GET,
    .handler   = handle_root,
    .user_ctx  = nullptr
  };

  httpd_uri_t uri_cap = {
    .uri       = "/capture",
    .method    = HTTP_GET,
    .handler   = handle_capture,
    .user_ctx  = nullptr
  };

  httpd_register_uri_handler(httpServer, &uri_root);
  httpd_register_uri_handler(httpServer, &uri_cap);

  Serial.println("[HTTP] server started on port 80");
  return true;
}

// =========================
// MQTT helpers
// =========================
String mac_no_colons() {
  String mac = WiFi.macAddress(); // "AA:BB:CC:DD:EE:FF"
  mac.replace(":", "");
  return mac;
}

void mqtt_publish_ip_and_status() {
  if (!mqtt.connected()) return;

  IPAddress ip = WiFi.localIP();
  String ipStr = ip.toString();

  // Retained so Python can fetch it anytime
  mqtt.publish(topic_ip.c_str(), ipStr.c_str(), true);

  String status = String("{\"status\":\"online\",\"ip\":\"") + ipStr + "\",\"cam_id\":" + CAM_ID + "}";
  mqtt.publish(topic_status.c_str(), status.c_str(), true);

  // Track last published IP + time (for change-detect + 12h periodic)
  lastPublishedIp = ip;
  lastPublishedIpValid = true;
  lastIpPublishMs = millis();

  Serial.printf("[MQTT] Published IP=%s to %s (retained)\n", ipStr.c_str(), topic_ip.c_str());
}

bool mqtt_connect() {
  if (mqtt.connected()) return true;

  String clientId = String("esp32cam_") + CAM_ID + "_" + mac_no_colons();

  Serial.printf("[MQTT] Connecting as %s ...\n", clientId.c_str());
  // Optional LWT
  String willMsg = String("{\"status\":\"offline\",\"cam_id\":") + CAM_ID + "}";
  bool ok = mqtt.connect(
    clientId.c_str(),
    topic_status.c_str(),  // will topic
    0,                     // will qos (PubSubClient effectively QoS0)
    true,                  // will retained
    willMsg.c_str()
  );

  if (ok) {
    Serial.println("[MQTT] Connected");
    // Publish on boot (and on reconnects)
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

  hostname = String("cam-") + CAM_ID;
  topic_ip = String(TOPIC_PREFIX) + "cam/" + CAM_ID + "/ip";
  topic_status = String(TOPIC_PREFIX) + "cam/" + CAM_ID + "/status";

  Serial.printf("[BOOT] CAM_ID=%d host=%s\n", CAM_ID, hostname.c_str());
  Serial.printf("[BOOT] topic_ip=%s\n", topic_ip.c_str());
  Serial.printf("[MEM] PSRAM found: %s\n", psramFound() ? "YES" : "NO");
  if (psramFound()) {
    Serial.printf("[MEM] Free PSRAM: %u bytes\n", (unsigned)ESP.getFreePsram());
  }
  Serial.printf("[MEM] Free heap: %u bytes\n", (unsigned)ESP.getFreeHeap());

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

  // Start HTTP
  start_http_server();

  // Initial MQTT connect/publish (publishes on success)
  mqtt_connect();
}

void loop() {
  // Keep WiFi alive
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[WIFI] Disconnected, reconnecting...");
    wifi_connect();
    // after WiFi reconnect, MQTT likely needs reconnect too (handled below)
  }

  // Keep MQTT alive
  if (!mqtt.connected()) {
    mqtt_connect(); // publishes immediately on successful connect
  }
  mqtt.loop();

  // Publish IP/status when:
  //  1) on boot / reconnect (mqtt_connect -> mqtt_publish_ip_and_status)
  //  2) IP changes
  //  3) every 12 hours
  if (mqtt.connected() && WiFi.status() == WL_CONNECTED) {
    uint32_t now = millis();
    IPAddress curIp = WiFi.localIP();

    bool ipChanged = (!lastPublishedIpValid) || (curIp != lastPublishedIp);
    bool periodicDue = (uint32_t)(now - lastIpPublishMs) >= IP_PUBLISH_PERIOD_MS;

    if (ipChanged || periodicDue) {
      mqtt_publish_ip_and_status(); // updates lastPublishedIp + lastIpPublishMs
    }
  }

  delay(5);
}
