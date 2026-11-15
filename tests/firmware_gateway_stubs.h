/* Host-only substitutes for SDK I/O; tests execute the real gateway state machine. */
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
typedef int esp_err_t;
typedef int esp_now_send_status_t;
typedef int esp_now_send_info_t;
typedef int portMUX_TYPE;
typedef unsigned UBaseType_t;
typedef void *QueueHandle_t;
typedef struct { int rssi; } host_rx_ctrl_t;
typedef struct { uint8_t *src_addr; host_rx_ctrl_t *rx_ctrl; } esp_now_recv_info_t;
typedef struct { uint8_t peer_addr[6]; int channel, ifidx; bool encrypt; } esp_now_peer_info_t;
typedef struct { int unused; } wifi_init_config_t;
#define WIFI_INIT_CONFIG_DEFAULT() ((wifi_init_config_t){0})
#define CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG 1
#define CONFIG_FREERTOS_NUMBER_OF_CORES 1
#define ENABLE_DATA_CSV_PRINT 0
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL(x) ((void)(x))
#define portEXIT_CRITICAL(x) ((void)(x))
#define pdTRUE 1
#define pdPASS 1
#define pdMS_TO_TICKS(x) (x)
#define portMAX_DELAY 0xffffffffu
#define tskNO_AFFINITY -1
#define ESP_OK 0
#define ESP_FAIL -1
#define ESP_ERR_TIMEOUT -2
#define ESP_ERR_NVS_NO_FREE_PAGES -3
#define ESP_ERR_NVS_NEW_VERSION_FOUND -4
#define ESP_NOW_SEND_SUCCESS 0
#define WIFI_MODE_STA 0
#define WIFI_IF_STA 0
#define WIFI_PS_NONE 0
#define WIFI_SECOND_CHAN_NONE 0
#define ESP_LOGI(...) ((void)0)
#define ESP_LOGW(...) ((void)0)
#define ESP_LOGD(...) ((void)0)
#define ESP_LOGE(...) ((void)0)
#define ESP_ERROR_CHECK(x) ((void)0)
static int nvs_flash_init(void) { return ESP_OK; }
static int esp_now_send(const uint8_t *mac, const uint8_t *data, size_t size) { return ESP_OK; }
static int xQueueReceive(QueueHandle_t q, void *data, unsigned ticks) { return 0; }
static QueueHandle_t xQueueCreate(unsigned count, unsigned size) { return NULL; }
static void vTaskDelay(unsigned ticks) {}
static void vTaskPrioritySet(void *task, unsigned priority) {}
static int xTaskCreate(void (*task)(void *), const char *name, unsigned stack, void *arg,
                       unsigned priority, void *handle) { return 0; }
#ifdef _WIN32
#define flockfile(file) ((void)0)
#define funlockfile(file) ((void)0)
#endif
static int64_t host_now_us;
static int64_t esp_timer_get_time(void) { return host_now_us; }
static int xQueueSend(QueueHandle_t q, const void *p, unsigned t)
{ (void)q; (void)p; (void)t; return pdTRUE; }
static unsigned uxQueueMessagesWaiting(QueueHandle_t q) { (void)q; return 0; }
