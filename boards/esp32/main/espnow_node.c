#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <inttypes.h>

#include "driver/i2c_master.h"
#include "driver/gpio.h"

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "nvs_flash.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_err.h"
#include "espnow_protocol.h"
#include "imu_config.h"
#include "espnow_tuning.h"
#include "espnow_packet_queue.h"

#define TAG "ESPNOW_NODE"

#define ESPNOW_CHANNEL ESPNOW_PROTOCOL_CHANNEL
#ifndef ESPNOW_NODE_ID
#define ESPNOW_NODE_ID 1
#endif
#define NODE_ID ESPNOW_NODE_ID
#define HEARTBEAT_MAGIC ESPNOW_HEARTBEAT_MAGIC
#define SYNC_REQ_MAGIC ESPNOW_SYNC_REQ_MAGIC
#define SYNC_RESP_MAGIC ESPNOW_SYNC_RESP_MAGIC
#define IMU_DATA_MAGIC ESPNOW_IMU_DATA_MAGIC
#define MAX_FIFO_EVENTS ESPNOW_PROTOCOL_MAX_FIFO_EVENTS
#define IMU_DATA_HEADER_SIZE ESPNOW_IMU_DATA_HEADER_SIZE
#define HEALTH_REPORT_INTERVAL_US 10000000LL
#define FIFO_TAG_GYRO ESPNOW_FIFO_TAG_GYRO
#define FIFO_TAG_ACCEL ESPNOW_FIFO_TAG_ACCEL
#define FIFO_TAG_TIMESTAMP ESPNOW_FIFO_TAG_TIMESTAMP

static const uint8_t broadcast_mac[6] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff
};

/* =========================
 * Heartbeat packet
 * ========================= */

typedef espnow_heartbeat_v2_packet_t heartbeat_packet_t;
typedef espnow_sync_request_packet_t sync_request_packet_t;
typedef espnow_sync_response_packet_t sync_response_packet_t;
typedef espnow_retransmit_request_packet_t retransmit_request_packet_t;
typedef espnow_fifo_event_t fifo_event_t;
typedef espnow_imu_data_packet_t imu_data_packet_t;

typedef struct {
    sync_request_packet_t request;
    int64_t t1_us;
    uint8_t src_mac[6];
} sync_request_item_t;

/*
 * Data/heartbeat/sync responses go unicast to the gateway once its MAC is known
 * (learned from the first SYNC request). Unicast frames are ACKed and retried by
 * the Wi-Fi MAC; broadcast frames are not, so with 8 transmitters every collision
 * was a lost packet. Other nodes also stop waking up for each other's data frames.
 */
static uint8_t gateway_mac[6];
static uint32_t anchor_min_read_us;  /* fastest timestamp read so far; 0 = none yet */
static volatile bool gateway_mac_known = false;

static SemaphoreHandle_t espnow_send_mutex;
static uint32_t imu_data_packet_sequence;
static QueueHandle_t sync_request_queue;
static QueueHandle_t retransmit_request_queue;
static QueueHandle_t imu_tx_queue;
#define IMU_TX_QUEUE_LENGTH 8
#define IMU_TX_MAX_AGE_US 250000LL
static SemaphoreHandle_t retransmit_cache_mutex;

typedef struct {
    bool valid;
    uint16_t length;
    imu_data_packet_t packet;
} retransmit_cache_entry_t;

static retransmit_cache_entry_t retransmit_cache[ESPNOW_RETX_CACHE_SIZE];
static uint32_t retransmit_cache_next;

/* One outstanding ESP-NOW send per node, including retransmissions. */
#define ESPNOW_SEND_LOCK_WAIT_MS 100
#define ESPNOW_SEND_DONE_WAIT_MS 200

typedef struct {
    esp_now_send_status_t status;
    int64_t callback_us;
} espnow_send_result_t;

typedef struct {
    uint32_t api_ok;
    uint32_t api_fail;
    uint32_t cb_ok;
    uint32_t cb_fail;
    uint32_t cb_timeout;
    uint32_t lock_timeout;
    uint32_t pending_block;
    uint32_t late_cb;
    uint32_t cb_queue_drop;
    uint32_t heartbeat_send_ok;
    uint32_t heartbeat_send_fail;
    uint32_t sync_response_send_ok;
    uint32_t sync_response_send_fail;
    uint32_t retransmit_requests_received;
    uint32_t retransmit_queue_drops;
    uint32_t retransmit_packets_sent;
    uint32_t retransmit_packet_failures;
    uint32_t retransmit_cache_misses;
    uint32_t imu_send_ok;
    uint32_t imu_send_fail;
    uint32_t imu_stale_drops;
    int64_t cb_max_us;
} espnow_tx_stats_t;

typedef struct {
    uint32_t fifo_words;
    uint32_t gyro_samples;
    uint32_t accel_samples;
    uint32_t timestamp_samples;
    uint32_t unknown_tags;
    uint32_t overflow_observations;
    uint32_t fifo_status_errors;
    uint32_t fifo_data_errors;
    uint32_t timestamp_anchor_errors;
    uint32_t imu_packets_enqueued;
    uint32_t imu_queue_drops;
    uint32_t imu_queue_drop_words;
    uint16_t fifo_level_high_water;
    uint8_t last_unknown_tag;
    esp_err_t last_fifo_status_error;
    esp_err_t last_fifo_data_error;
    esp_err_t last_timestamp_anchor_error;
} node_fifo_diagnostics_t;

static QueueHandle_t espnow_send_done_queue;
static portMUX_TYPE espnow_tx_stats_lock = portMUX_INITIALIZER_UNLOCKED;
static espnow_tx_stats_t espnow_tx_stats;

/* These two fields are accessed only while espnow_send_mutex is held. */
static bool espnow_send_pending;
static int64_t espnow_pending_start_us;

/* =========================
 * LSM6DSV16X 설정
 * ========================= */

#define I2C_PORT        I2C_NUM_0
/* GPIO8 is an ESP32-C3 strapping pin; validate the SDA level at reset. */
#define I2C_SDA_GPIO    GPIO_NUM_8
#define I2C_SCL_GPIO    GPIO_NUM_10

#define IMU_I2C_ADDR    0x6B

#define REG_WHO_AM_I           0x0F
#define WHO_AM_I_LSM6DSV16X    0x70

#define REG_CTRL1              0x10
#define REG_CTRL2              0x11
#define REG_CTRL3              0x12
#define REG_CTRL6              0x15  /* FS_G[3:0]: 0000=125, 0001=250, 0010=500, 0011=1000, 0100=2000 dps */
#define REG_CTRL8              0x17  /* FS_XL[1:0]: 00=2g, 01=4g, 10=8g, 11=16g */
/* Chip defaults (never written before) were +-125 dps / +-2 g: the slow arm raises
 * in the 2026-11-05 session already peaked at 105 dps. Verify against the
 * LSM6DSV16X datasheet CTRL6/CTRL8 tables before flashing. */
#define IMU_CTRL6_FS_G_1000DPS 0x03
#define IMU_CTRL8_FS_XL_8G     0x02
/* Reported in heartbeat v2 and stored in every session; keep equal to the register values above. */
#define IMU_GYRO_FS_DPS        1000
#define IMU_ACCEL_FS_G         8
/* Bump together with the NODE_START build string. */
#define NODE_FIRMWARE_BUILD    6
/* Anchor reads slower than the fastest one seen by more than this were preempted mid-read. */
#define ANCHOR_MAX_EXTRA_US    300
#define REG_FIFO_CTRL1         0x07
#define REG_FIFO_CTRL2         0x08
#define REG_FIFO_CTRL3         0x09
#define REG_FIFO_CTRL4         0x0A
#define REG_FIFO_STATUS1       0x1B
#define REG_FIFO_STATUS2       0x1C
#define REG_FIFO_DATA_OUT_TAG  0x78
#define REG_FUNCTIONS_ENABLE   0x50
#define REG_TIMESTAMP0         0x40
#define FIFO_WATERMARK_WORDS   32

static i2c_master_bus_handle_t bus_handle;
static i2c_master_dev_handle_t imu_handle;

/* =========================
 * Wi-Fi / ESP-NOW 초기화
 * ========================= */

static void init_wifi(void)
{
    esp_err_t ret = nvs_flash_init();

    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }

    ESP_ERROR_CHECK(ret);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t wifi_config = WIFI_INIT_CONFIG_DEFAULT();

    ESP_ERROR_CHECK(esp_wifi_init(&wifi_config));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    ESP_ERROR_CHECK(
        esp_wifi_set_channel(
            ESPNOW_CHANNEL,
            WIFI_SECOND_CHAN_NONE
        )
    );
}

/* =========================
 * ESP-NOW 전송 직렬화
 * ========================= */

static void tx_stat_increment(uint32_t *counter)
{
    portENTER_CRITICAL(&espnow_tx_stats_lock);
    (*counter)++;
    portEXIT_CRITICAL(&espnow_tx_stats_lock);
}

static void tx_stat_record_heartbeat(esp_err_t result)
{
    portENTER_CRITICAL(&espnow_tx_stats_lock);
    if (result == ESP_OK) {
        espnow_tx_stats.heartbeat_send_ok++;
    } else {
        espnow_tx_stats.heartbeat_send_fail++;
    }
    portEXIT_CRITICAL(&espnow_tx_stats_lock);
}

static void tx_stat_record_sync_response(esp_err_t result)
{
    portENTER_CRITICAL(&espnow_tx_stats_lock);
    if (result == ESP_OK) {
        espnow_tx_stats.sync_response_send_ok++;
    } else {
        espnow_tx_stats.sync_response_send_fail++;
    }
    portEXIT_CRITICAL(&espnow_tx_stats_lock);
}

static void cache_imu_packet(const uint8_t *data, size_t length)
{
    if (data == NULL || length < IMU_DATA_HEADER_SIZE ||
        length > sizeof(imu_data_packet_t) ||
        retransmit_cache_mutex == NULL) {
        return;
    }

    imu_data_packet_t packet = {0};
    memcpy(&packet, data, length);
    if (packet.magic != IMU_DATA_MAGIC ||
        packet.word_count == 0 || packet.word_count > MAX_FIFO_EVENTS ||
        length != IMU_DATA_HEADER_SIZE +
            (size_t)packet.word_count * sizeof(fifo_event_t)) {
        return;
    }

    if (xSemaphoreTake(
            retransmit_cache_mutex,
            pdMS_TO_TICKS(20)
        ) != pdTRUE) {
        return;
    }

    retransmit_cache_entry_t *entry =
        &retransmit_cache[
            retransmit_cache_next++ % ESPNOW_RETX_CACHE_SIZE
        ];
    entry->valid = false;
    entry->length = (uint16_t)length;
    entry->packet = packet;
    entry->valid = true;
    xSemaphoreGive(retransmit_cache_mutex);
}

static bool find_cached_imu_packet(
    uint32_t packet_seq,
    imu_data_packet_t *packet_out,
    size_t *length_out
)
{
    if (packet_out == NULL || length_out == NULL ||
        retransmit_cache_mutex == NULL ||
        xSemaphoreTake(
            retransmit_cache_mutex,
            pdMS_TO_TICKS(20)
        ) != pdTRUE) {
        return false;
    }

    bool found = false;
    for (size_t i = 0; i < ESPNOW_RETX_CACHE_SIZE; i++) {
        const retransmit_cache_entry_t *entry = &retransmit_cache[i];
        if (entry->valid && entry->packet.packet_seq == packet_seq) {
            *packet_out = entry->packet;
            *length_out = entry->length;
            found = true;
            break;
        }
    }

    xSemaphoreGive(retransmit_cache_mutex);
    return found;
}

/* ESP-NOW send callbacks run in the Wi-Fi task, not in an ISR. */
static void on_data_sent(
    const esp_now_send_info_t *tx_info,
    esp_now_send_status_t status
)
{
    (void)tx_info;

    const espnow_send_result_t result = {
        .status = status,
        .callback_us = esp_timer_get_time()
    };

    /* No waits, serial logging, or subsequent sends in this callback. */
    if (xQueueSend(espnow_send_done_queue, &result, 0) != pdTRUE) {
        tx_stat_increment(&espnow_tx_stats.cb_queue_drop);
    }
}

/* Caller holds espnow_send_mutex, including when processing a late result. */
static void record_send_result(
    const espnow_send_result_t *result,
    bool late
)
{
    const int64_t elapsed_us =
        result->callback_us - espnow_pending_start_us;

    portENTER_CRITICAL(&espnow_tx_stats_lock);

    if (result->status == ESP_NOW_SEND_SUCCESS) {
        espnow_tx_stats.cb_ok++;
    } else {
        espnow_tx_stats.cb_fail++;
    }

    if (late) {
        espnow_tx_stats.late_cb++;
    }

    if (elapsed_us > espnow_tx_stats.cb_max_us) {
        espnow_tx_stats.cb_max_us = elapsed_us;
    }

    portEXIT_CRITICAL(&espnow_tx_stats_lock);

    espnow_send_pending = false;
}

static esp_err_t espnow_send_serialized(
    uint8_t *data,
    size_t data_len,
    size_t timestamp_offset
)
{
    const bool stamp_timestamp = timestamp_offset != SIZE_MAX;
    if (data == NULL || data_len == 0 ||
        (stamp_timestamp &&
         (data_len < sizeof(int64_t) ||
          timestamp_offset > data_len - sizeof(int64_t)))) {
        return ESP_ERR_INVALID_ARG;
    }

    if (espnow_send_mutex == NULL ||
        espnow_send_done_queue == NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    if (xSemaphoreTake(
            espnow_send_mutex,
            pdMS_TO_TICKS(ESPNOW_SEND_LOCK_WAIT_MS)
        ) != pdTRUE) {
        tx_stat_increment(&espnow_tx_stats.lock_timeout);
        return ESP_ERR_TIMEOUT;
    }

    espnow_send_result_t result;

    /*
     * A timeout does NOT cancel the radio send.
     * Never issue a new send until the previous callback
     * has actually been received.
     */
    if (espnow_send_pending) {
        if (xQueueReceive(
                espnow_send_done_queue,
                &result,
                0
            ) != pdTRUE) {
            tx_stat_increment(&espnow_tx_stats.pending_block);
            xSemaphoreGive(espnow_send_mutex);
            return ESP_ERR_TIMEOUT;
        }

        record_send_result(&result, true);
    }

    /*
     * Stamp after all serialization waits.
     * memcpy supports packed fields.
     * This is API-submit time, not a hardware radio timestamp.
     */
    const int64_t submit_us = esp_timer_get_time();

    if (stamp_timestamp) {
        memcpy(
            data + timestamp_offset,
            &submit_us,
            sizeof(submit_us)
        );

        uint32_t magic = 0;
        if (data_len >= sizeof(magic)) {
            memcpy(&magic, data, sizeof(magic));
        }
        if (magic == IMU_DATA_MAGIC) {
            cache_imu_packet(data, data_len);
        }
    }

    espnow_pending_start_us = submit_us;
    espnow_send_pending = true;

    esp_err_t err = esp_now_send(
        gateway_mac_known ? gateway_mac : broadcast_mac,
        data,
        data_len
    );

    if (err != ESP_OK) {
        espnow_send_pending = false;
        tx_stat_increment(&espnow_tx_stats.api_fail);
        xSemaphoreGive(espnow_send_mutex);
        return err;
    }

    tx_stat_increment(&espnow_tx_stats.api_ok);

    if (xQueueReceive(
            espnow_send_done_queue,
            &result,
            pdMS_TO_TICKS(ESPNOW_SEND_DONE_WAIT_MS)
        ) != pdTRUE) {
        /*
         * Keep pending=true.
         * A later call may consume the late callback.
         */
        tx_stat_increment(&espnow_tx_stats.cb_timeout);
        xSemaphoreGive(espnow_send_mutex);
        return ESP_ERR_TIMEOUT;
    }

    record_send_result(&result, false);

    err = (result.status == ESP_NOW_SEND_SUCCESS)
        ? ESP_OK
        : ESP_FAIL;

    xSemaphoreGive(espnow_send_mutex);

    return err;
}

static void print_tx_summary(void)
{
    espnow_tx_stats_t stats;

    portENTER_CRITICAL(&espnow_tx_stats_lock);
    stats = espnow_tx_stats;
    portEXIT_CRITICAL(&espnow_tx_stats_lock);

    /*
     * Cumulative since boot.
     * Includes IMU, heartbeat, and SYNC responses.
     * Broadcast completion does not confirm Gateway reception.
     */
    ESP_LOGI(
        TAG,
        "TX_SUMMARY,node=%u"
        ",api_ok=%" PRIu32
        ",api_fail=%" PRIu32
        ",cb_ok=%" PRIu32
        ",cb_fail=%" PRIu32
        ",cb_timeout=%" PRIu32
        ",lock_timeout=%" PRIu32
        ",pending_block=%" PRIu32
        ",late_cb=%" PRIu32
        ",cb_queue_drop=%" PRIu32
        ",heartbeat_send_ok=%" PRIu32
        ",heartbeat_send_fail=%" PRIu32
        ",sync_response_send_ok=%" PRIu32
        ",sync_response_send_fail=%" PRIu32
        ",retx_requests_rx=%" PRIu32
        ",retx_queue_drops=%" PRIu32
        ",retx_packets_sent=%" PRIu32
        ",retx_packet_fail=%" PRIu32
        ",retx_cache_miss=%" PRIu32
        ",imu_send_ok=%" PRIu32 ",imu_send_fail=%" PRIu32
        ",imu_stale_drops=%" PRIu32
        ",cb_max_us=%" PRId64,
        (unsigned)NODE_ID,
        stats.api_ok,
        stats.api_fail,
        stats.cb_ok,
        stats.cb_fail,
        stats.cb_timeout,
        stats.lock_timeout,
        stats.pending_block,
        stats.late_cb,
        stats.cb_queue_drop,
        stats.heartbeat_send_ok,
        stats.heartbeat_send_fail,
        stats.sync_response_send_ok,
        stats.sync_response_send_fail,
        stats.retransmit_requests_received,
        stats.retransmit_queue_drops,
        stats.retransmit_packets_sent,
        stats.retransmit_packet_failures,
        stats.retransmit_cache_misses,
        stats.imu_send_ok, stats.imu_send_fail, stats.imu_stale_drops,
        stats.cb_max_us
    );
}

static void imu_data_packet_reset(
    imu_data_packet_t *packet,
    bool overflow_seen
)
{
    memset(packet, 0, sizeof(*packet));

    packet->magic = IMU_DATA_MAGIC;
    packet->node_id = NODE_ID;
    packet->packet_seq = imu_data_packet_sequence++;
    packet->fifo_overflow_flag = overflow_seen ? 1U : 0U;
}
static esp_err_t read_sensor_timestamp_anchor(
    uint32_t *sensor_ticks,
    int64_t *node_time_us
);

static void enqueue_fifo_packet(
    imu_data_packet_t *packet,
    node_fifo_diagnostics_t *diagnostics
)
{
    if (packet == NULL || diagnostics == NULL ||
        packet->word_count == 0) {
        return;
    }

    /*
     * packed 구조체 멤버의 주소를 직접 넘기지 않고
     * 정렬된 지역 변수에 먼저 저장한다.
     */
    uint32_t sensor_anchor_ticks = 0;
    int64_t sensor_anchor_node_us = 0;

    packet->sensor_anchor_valid = 0;
    packet->sensor_anchor_ticks = 0;
    packet->sensor_anchor_node_us = 0;

    esp_err_t anchor_err =
        read_sensor_timestamp_anchor(
            &sensor_anchor_ticks,
            &sensor_anchor_node_us
        );

    if (anchor_err == ESP_OK) {
        /*
         * 읽기가 끝난 뒤 packed 구조체에 값 복사
         */
        packet->sensor_anchor_ticks =
            sensor_anchor_ticks;

        packet->sensor_anchor_node_us =
            sensor_anchor_node_us;

        packet->sensor_anchor_valid = 1;
    } else {
        diagnostics->timestamp_anchor_errors++;
        diagnostics->last_timestamp_anchor_error = anchor_err;
    }

    /* This field carries enqueue time until the TX task stamps submission time.
     * Anchor I2C reads stay exclusively in the FIFO task. */
    packet->tx_time_us = esp_timer_get_time();
    if (espnow_queue_latest(imu_tx_queue, packet, &diagnostics->imu_queue_drops,
                            &diagnostics->imu_queue_drop_words)) {
        diagnostics->imu_packets_enqueued++;
    }
}

static void imu_tx_task(void *arg)
{
    (void)arg;
    imu_data_packet_t packet;
    while (true) {
        if (xQueueReceive(imu_tx_queue, &packet, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        if (esp_timer_get_time() - packet.tx_time_us > IMU_TX_MAX_AGE_US) {
            tx_stat_increment(&espnow_tx_stats.imu_stale_drops);
            continue;
        }
        size_t length = IMU_DATA_HEADER_SIZE + packet.word_count * sizeof(fifo_event_t);
        esp_err_t err = espnow_send_serialized((uint8_t *)&packet, length,
                                              offsetof(imu_data_packet_t, tx_time_us));
        tx_stat_increment(err == ESP_OK ? &espnow_tx_stats.imu_send_ok
                                        : &espnow_tx_stats.imu_send_fail);
    }
}

static void on_data_received(
    const esp_now_recv_info_t *recv_info,
    const uint8_t *data,
    int data_len
)
{
    if (data == NULL || data_len <= 0) {
        return;
    }

    if (data_len == sizeof(retransmit_request_packet_t)) {
        retransmit_request_packet_t request;
        memcpy(&request, data, sizeof(request));
        if (request.magic != ESPNOW_RETX_REQ_MAGIC ||
            request.node_id != NODE_ID ||
            request.packet_count == 0 ||
            request.packet_count > ESPNOW_RETX_CACHE_SIZE) {
            return;
        }

        tx_stat_increment(&espnow_tx_stats.retransmit_requests_received);
        if (xQueueSend(retransmit_request_queue, &request, 0) != pdTRUE) {
            tx_stat_increment(&espnow_tx_stats.retransmit_queue_drops);
            ESP_LOGW(TAG, "RETX request queue full");
        }
        return;
    }

    if (data_len != sizeof(sync_request_packet_t)) {
        return;
    }

    int64_t t1_us = esp_timer_get_time();

    sync_request_packet_t request;
    memcpy(&request, data, sizeof(request));

    if (request.magic != SYNC_REQ_MAGIC) {
        return;
    }

    sync_request_item_t item = {
        .request = request,
        .t1_us = t1_us
    };
    if (recv_info != NULL) {
        memcpy(item.src_mac, recv_info->src_addr, sizeof(item.src_mac));
    }

    if (xQueueSend(sync_request_queue, &item, 0) != pdTRUE) {
        ESP_LOGW(TAG, "SYNC request queue full");
    }
}

static void retransmit_task(void *arg)
{
    (void)arg;
    retransmit_request_packet_t request;

    while (true) {
        if (xQueueReceive(
                retransmit_request_queue,
                &request,
                portMAX_DELAY
            ) != pdTRUE) {
            continue;
        }

        for (uint8_t i = 0; i < request.packet_count; i++) {
            imu_data_packet_t packet;
            size_t packet_length = 0;
            const uint32_t packet_seq = request.first_packet_seq + i;

            if (!find_cached_imu_packet(
                    packet_seq, &packet, &packet_length
                )) {
                tx_stat_increment(
                    &espnow_tx_stats.retransmit_cache_misses
                );
                continue;
            }

            esp_err_t err = espnow_send_serialized(
                (uint8_t *)&packet,
                packet_length,
                SIZE_MAX
            );
            tx_stat_increment(
                err == ESP_OK
                    ? &espnow_tx_stats.retransmit_packets_sent
                    : &espnow_tx_stats.retransmit_packet_failures
            );
        }
    }
}

static void sync_response_task(void *arg)
{
    (void)arg;

    sync_request_item_t item;

    while (true) {
        if (xQueueReceive(
                sync_request_queue,
                &item,
                portMAX_DELAY
            ) == pdTRUE) {

            /* Learn the gateway MAC in task context (not in the Wi-Fi callback) and
             * switch all later sends to unicast. Follow the SYNC sender if it changes
             * (gateway board swapped), otherwise every send would go to a MAC that no
             * longer ACKs until the node is reset. The MAC is swapped under the send
             * lock so a send never sees half an address. */
            static const uint8_t zero_mac[6] = {0};
            if (memcmp(item.src_mac, zero_mac, 6) != 0 &&
                (!gateway_mac_known || memcmp(item.src_mac, gateway_mac, 6) != 0)) {
                esp_now_peer_info_t gw = {0};
                memcpy(gw.peer_addr, item.src_mac, 6);
                gw.channel = ESPNOW_CHANNEL;
                gw.ifidx = WIFI_IF_STA;
                gw.encrypt = false;
                esp_err_t peer_err = esp_now_add_peer(&gw);
                if (peer_err != ESP_OK && peer_err != ESP_ERR_ESPNOW_EXIST) {
                    ESP_LOGW(TAG, "GATEWAY_PEER add failed: %s", esp_err_to_name(peer_err));
                } else if (xSemaphoreTake(
                               espnow_send_mutex,
                               pdMS_TO_TICKS(ESPNOW_SEND_LOCK_WAIT_MS)
                           ) == pdTRUE) {
                    espnow_configure_peer_rate(item.src_mac);
                    const bool replaced = gateway_mac_known;
                    memcpy(gateway_mac, item.src_mac, 6);
                    gateway_mac_known = true;
                    xSemaphoreGive(espnow_send_mutex);
                    ESP_LOGI(TAG, "GATEWAY_PEER,mac=%02X:%02X:%02X:%02X:%02X:%02X,unicast=1,replaced=%u",
                             item.src_mac[0], item.src_mac[1], item.src_mac[2],
                             item.src_mac[3], item.src_mac[4], item.src_mac[5],
                             replaced ? 1U : 0U);
                }
            }

            /* Independent node slots avoid eight immediate broadcast replies.
             * t1 is captured before this delay and t2 after the send lock. */
            vTaskDelay(pdMS_TO_TICKS(
                NODE_ID * ESPNOW_SYNC_RESPONSE_SLOT_MS
            ));

            sync_response_packet_t response = {
                .magic = SYNC_RESP_MAGIC,
                .node_id = NODE_ID,
                .sequence = item.request.sequence,
                .t0_us = item.request.t0_us,
                .t1_us = item.t1_us,
                .t2_us = 0
            };

            esp_err_t err = espnow_send_serialized(
                (uint8_t *)&response,
                sizeof(response),
                offsetof(sync_response_packet_t, t2_us)
            );

            tx_stat_record_sync_response(err);

            if (err == ESP_OK) {
                ESP_LOGD(
                    TAG,
                    "SYNC_RESP,node=%u,seq=%" PRIu32
                    ",t1_us=%" PRId64
                    ",t2_us=%" PRId64,
                    response.node_id,
                    response.sequence,
                    response.t1_us,
                    response.t2_us
                );
            }
        }
    }
}

/* =========================
 * I2C 함수
 * ========================= */

static esp_err_t i2c_init(void)
{
    i2c_master_bus_config_t bus_config = {
        .i2c_port = I2C_PORT,
        .sda_io_num = I2C_SDA_GPIO,
        .scl_io_num = I2C_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };

    esp_err_t err = i2c_new_master_bus(
        &bus_config,
        &bus_handle
    );

    if (err != ESP_OK) {
        return err;
    }

    i2c_device_config_t device_config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = IMU_I2C_ADDR,
        .scl_speed_hz = 100000,
    };

    return i2c_master_bus_add_device(
        bus_handle,
        &device_config,
        &imu_handle
    );
}

static esp_err_t write_reg(uint8_t reg, uint8_t value)
{
    uint8_t tx_data[2] = {
        reg,
        value
    };

    esp_err_t err = i2c_master_transmit(
        imu_handle,
        tx_data,
        sizeof(tx_data),
        100
    );

    if (err != ESP_OK) {
        ESP_LOGE(
            TAG,
            "I2C_WRITE_FAIL,reg=0x%02X,value=0x%02X,error=%s",
            (unsigned)reg,
            (unsigned)value,
            esp_err_to_name(err)
        );
    }

    return err;
}

static esp_err_t read_regs(
    uint8_t reg,
    uint8_t *data,
    size_t length
)
{
    return i2c_master_transmit_receive(
        imu_handle,
        &reg,
        1,
        data,
        length,
        100
    );
}

static int16_t read_int16_le(const uint8_t *data)
{
    uint16_t value =
        ((uint16_t)data[0]) |
        ((uint16_t)data[1] << 8);

    return (int16_t)value;
}

static uint32_t read_uint32_le(const uint8_t *data)
{
    return
        ((uint32_t)data[0]) |
        ((uint32_t)data[1] << 8) |
        ((uint32_t)data[2] << 16) |
        ((uint32_t)data[3] << 24);
}
static esp_err_t read_sensor_timestamp_anchor(
    uint32_t *sensor_ticks,
    int64_t *node_time_us
)
{
    if (sensor_ticks == NULL ||
        node_time_us == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    uint8_t raw_timestamp[4] = {0};

    int64_t before_us =
        esp_timer_get_time();

    esp_err_t err = read_regs(
        REG_TIMESTAMP0,
        raw_timestamp,
        sizeof(raw_timestamp)
    );

    int64_t after_us =
        esp_timer_get_time();

    if (err != ESP_OK) {
        return err;
    }

    /* A read preempted by the Wi-Fi task makes the midpoint wrong by up to half
     * the stall. One such anchor pushed the gateway's clock-fit residual over
     * 1 ms and invalidated the node's sample times for ~32 s (until the outlier
     * left the 32-point history), which the PC treats as "node lost".
     * The normal duration depends on the bus speed (1 + 4 bytes at the 100 kHz
     * used here take ~0.7 ms), so compare with the fastest read seen instead of
     * a fixed limit: a fixed 400 us rejected every anchor at 100 kHz. */
    const uint32_t read_us = (uint32_t)(after_us - before_us);
    if (anchor_min_read_us == 0 || read_us < anchor_min_read_us) {
        anchor_min_read_us = read_us;
    }
    if (read_us > anchor_min_read_us + ANCHOR_MAX_EXTRA_US) {
        return ESP_ERR_TIMEOUT;
    }

    *sensor_ticks =
        read_uint32_le(raw_timestamp);

    /*
     * I2C 읽기 전후의 중간 시각을
     * 센서 timestamp의 Node 시간으로 사용
     */
    *node_time_us =
        before_us + ((after_us - before_us) / 2);

    return ESP_OK;
}
/* =========================
 * IMU 확인
 * ========================= */

static esp_err_t check_device(void)
{
    uint8_t who_am_i = 0;

    esp_err_t err = read_regs(
        REG_WHO_AM_I,
        &who_am_i,
        1
    );

    if (err != ESP_OK) {
        return err;
    }

    ESP_LOGI(
        TAG,
        "WHO_AM_I = 0x%02X",
        who_am_i
    );

    if (who_am_i != WHO_AM_I_LSM6DSV16X) {
        ESP_LOGE(
            TAG,
            "Unexpected device ID. Expected 0x70."
        );

        return ESP_ERR_INVALID_RESPONSE;
    }

    ESP_LOGI(TAG, "LSM6DSV16X detected");

    return ESP_OK;
}

/* =========================
 * FIFO 설정
 * ========================= */

static esp_err_t fifo_configure(void)
{
    esp_err_t err;

    err = write_reg(REG_FIFO_CTRL4, 0x00);
    if (err != ESP_OK) {
        return err;
    }

    vTaskDelay(pdMS_TO_TICKS(10));

    err = write_reg(REG_CTRL3, 0x44);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_FUNCTIONS_ENABLE, 0x40);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_CTRL1, IMU_ODR_REGISTER_VALUE);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_CTRL2, IMU_ODR_REGISTER_VALUE);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_CTRL6, IMU_CTRL6_FS_G_1000DPS);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_CTRL8, IMU_CTRL8_FS_XL_8G);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(
        REG_FIFO_CTRL1,
        FIFO_WATERMARK_WORDS
    );

    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_FIFO_CTRL2, 0x00);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_FIFO_CTRL3, IMU_FIFO_BDR_REGISTER_VALUE);
    if (err != ESP_OK) {
        return err;
    }

    err = write_reg(REG_FIFO_CTRL4, 0x46);
    if (err != ESP_OK) {
        return err;
    }

    vTaskDelay(pdMS_TO_TICKS(100));

    ESP_LOGI(TAG, "FIFO configured");
    ESP_LOGI(TAG, "Accelerometer ODR = %u Hz", ESPNOW_IMU_RATE_HZ);
    ESP_LOGI(TAG, "Gyroscope ODR = %u Hz", ESPNOW_IMU_RATE_HZ);

    ESP_LOGI(
        TAG,
        "FIFO watermark = %d words",
        FIFO_WATERMARK_WORDS
    );

    return ESP_OK;
}

/* =========================
 * FIFO 상태 읽기
 * ========================= */

static esp_err_t fifo_read_status(
    uint16_t *fifo_level,
    bool *overflow
)
{
    uint8_t status[2] = {0};

    esp_err_t err = read_regs(
        REG_FIFO_STATUS1,
        status,
        2
    );

    if (err != ESP_OK) {
        return err;
    }

    *fifo_level =
        ((uint16_t)status[0]) |
        (((uint16_t)status[1] & 0x01) << 8);

    *overflow =
        ((status[1] & 0x40) != 0) ||
        ((status[1] & 0x08) != 0);

    return ESP_OK;
}

/* =========================
 * FIFO word 읽기
 * ========================= */

static esp_err_t fifo_read_word(
    uint8_t *tag,
    int16_t *x,
    int16_t *y,
    int16_t *z,
    uint32_t *timestamp_ticks
)
{
    uint8_t fifo_word[7] = {0};

    esp_err_t err = read_regs(
        REG_FIFO_DATA_OUT_TAG,
        fifo_word,
        sizeof(fifo_word)
    );

    if (err != ESP_OK) {
        return err;
    }

    *tag = (fifo_word[0] >> 3) & 0x1F;

    if (*tag == FIFO_TAG_TIMESTAMP) {
        *timestamp_ticks =
            read_uint32_le(&fifo_word[1]);

        *x = 0;
        *y = 0;
        *z = 0;
    } else {
        *x = read_int16_le(&fifo_word[1]);
        *y = read_int16_le(&fifo_word[3]);
        *z = read_int16_le(&fifo_word[5]);
        *timestamp_ticks = 0;
    }

    return ESP_OK;
}

static void log_fifo_health(
    const node_fifo_diagnostics_t *diagnostics,
    int64_t window_us,
    bool overflow_seen
)
{
    ESP_LOGI(
        TAG,
        "NODE_HEALTH,node=%u,window_ms=%" PRId64
        ",fifo_words=%" PRIu32 ",gyro=%" PRIu32
        ",accel=%" PRIu32 ",timestamp=%" PRIu32
        ",unknown_tags=%" PRIu32 ",last_unknown_tag=0x%02X"
        ",fifo_level_high_water=%u,overflow_seen=%u"
        ",overflow_status_reads=%" PRIu32
        ",fifo_status_errors=%" PRIu32
        ",fifo_data_errors=%" PRIu32
        ",anchor_read_errors=%" PRIu32
        ",imu_enqueued=%" PRIu32 ",imu_queue_drops=%" PRIu32
        ",imu_queue_drop_words=%" PRIu32
        ",last_status_error=%s,last_data_error=%s"
        ",last_anchor_error=%s",
        (unsigned)NODE_ID,
        window_us / 1000,
        diagnostics->fifo_words,
        diagnostics->gyro_samples,
        diagnostics->accel_samples,
        diagnostics->timestamp_samples,
        diagnostics->unknown_tags,
        (unsigned)diagnostics->last_unknown_tag,
        (unsigned)diagnostics->fifo_level_high_water,
        overflow_seen ? 1U : 0U,
        diagnostics->overflow_observations,
        diagnostics->fifo_status_errors,
        diagnostics->fifo_data_errors,
        diagnostics->timestamp_anchor_errors,
        diagnostics->imu_packets_enqueued,
        diagnostics->imu_queue_drops,
        diagnostics->imu_queue_drop_words,
        esp_err_to_name(diagnostics->last_fifo_status_error),
        esp_err_to_name(diagnostics->last_fifo_data_error),
        esp_err_to_name(diagnostics->last_timestamp_anchor_error)
    );
}

static int64_t report_fifo_health_if_due(
    node_fifo_diagnostics_t *diagnostics,
    bool *overflow_seen,
    int64_t last_report_us,
    int64_t now_us
)
{
    if (now_us - last_report_us < HEALTH_REPORT_INTERVAL_US) {
        return last_report_us;
    }

    log_fifo_health(
        diagnostics,
        now_us - last_report_us,
        *overflow_seen
    );
    print_tx_summary();

    *diagnostics = (node_fifo_diagnostics_t){0};
    *overflow_seen = false;
    return now_us;
}

/* =========================
 * FIFO polling task
 * ========================= */

static void fifo_poll_task(void *arg)
{
    (void)arg;

    node_fifo_diagnostics_t diagnostics = {0};
    bool overflow_seen = false;
    uint32_t raw_examples_logged = 0;
    int64_t last_report_us = esp_timer_get_time();
    imu_data_packet_t tx_packet = {0};
    bool tx_packet_active = false;
    int64_t packet_started_us = 0;

    vTaskDelay(pdMS_TO_TICKS(NODE_ID * 10U));

    while (true) {
        uint16_t fifo_level = 0;
        bool overflow = false;

        esp_err_t err = fifo_read_status(
            &fifo_level,
            &overflow
        );

        if (err != ESP_OK) {
            diagnostics.fifo_status_errors++;
            diagnostics.last_fifo_status_error = err;

            last_report_us = report_fifo_health_if_due(
                &diagnostics,
                &overflow_seen,
                last_report_us,
                esp_timer_get_time()
            );
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }

        if (fifo_level > diagnostics.fifo_level_high_water) {
            diagnostics.fifo_level_high_water = fifo_level;
        }

        if (overflow) {
            overflow_seen = true;
            diagnostics.overflow_observations++;
            if (tx_packet_active) {
                tx_packet.fifo_overflow_flag = 1;
            }
        }

        for (uint16_t i = 0; i < fifo_level; i++) {
            uint8_t tag = 0;
            int16_t x = 0;
            int16_t y = 0;
            int16_t z = 0;
            uint32_t timestamp_ticks = 0;

            err = fifo_read_word(
                &tag,
                &x,
                &y,
                &z,
                &timestamp_ticks
            );

            if (err != ESP_OK) {
                diagnostics.fifo_data_errors++;
                diagnostics.last_fifo_data_error = err;
                break;
            }

            diagnostics.fifo_words++;

            if (tx_packet_active &&
                tx_packet.word_count >= MAX_FIFO_EVENTS) {
                enqueue_fifo_packet(&tx_packet, &diagnostics);
                tx_packet_active = false;
            }

            if (!tx_packet_active) {
                imu_data_packet_reset(
                    &tx_packet,
                    overflow
                );

                tx_packet_active = true;
                packet_started_us = esp_timer_get_time();
            }

            fifo_event_t *event =
                &tx_packet.events[tx_packet.word_count];

            event->tag = tag;
            event->x = x;
            event->y = y;
            event->z = z;
            event->timestamp_ticks = timestamp_ticks;

            tx_packet.word_count++;

            if (tag == FIFO_TAG_GYRO) {
                diagnostics.gyro_samples++;

                if (raw_examples_logged < 6) {
                    ESP_LOGI(
                        TAG,
                        "IMU_RAW,node=%u,kind=gyro,x=%" PRId16
                        ",y=%" PRId16 ",z=%" PRId16,
                        (unsigned)NODE_ID,
                        x,
                        y,
                        z
                    );

                    raw_examples_logged++;
                }
            } else if (tag == FIFO_TAG_ACCEL) {
                diagnostics.accel_samples++;

                if (raw_examples_logged < 12) {
                    ESP_LOGI(
                        TAG,
                        "IMU_RAW,node=%u,kind=accel,x=%" PRId16
                        ",y=%" PRId16 ",z=%" PRId16,
                        (unsigned)NODE_ID,
                        x,
                        y,
                        z
                    );

                    raw_examples_logged++;
                }
            } else if (tag == FIFO_TAG_TIMESTAMP) {
                diagnostics.timestamp_samples++;

                if (raw_examples_logged < 18) {
                    ESP_LOGI(
                        TAG,
                        "IMU_RAW,node=%u,kind=timestamp,ticks=%" PRIu32,
                        (unsigned)NODE_ID,
                        timestamp_ticks
                    );

                    raw_examples_logged++;
                }
            } else {
                diagnostics.unknown_tags++;
                diagnostics.last_unknown_tag = tag;
            }
        }

        if (tx_packet_active && tx_packet.word_count > 0 &&
            (tx_packet.word_count >= MAX_FIFO_EVENTS ||
             esp_timer_get_time() - packet_started_us >=
                ESPNOW_IMU_BATCH_MAX_DELAY_US)) {
            enqueue_fifo_packet(&tx_packet, &diagnostics);
            tx_packet_active = false;
        }

        last_report_us = report_fifo_health_if_due(
            &diagnostics,
            &overflow_seen,
            last_report_us,
            esp_timer_get_time()
        );

        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

/* =========================
 * app_main
 * ========================= */

void app_main(void)
{
    ESP_LOGI(
        TAG,
        "NODE_START,build=BATCH_60HZ_V6_QUEUED_TX,fw_build=%u,gyro_fs_dps=%u,accel_fs_g=%u"
        ",node=%u,channel=%u,i2c_port=%d,sda_gpio=%d"
        ",scl_gpio=%d,imu_addr=0x%02X,fifo_odr_hz=%u,phy_mbps=%u",
        (unsigned)NODE_FIRMWARE_BUILD,
        (unsigned)IMU_GYRO_FS_DPS,
        (unsigned)IMU_ACCEL_FS_G,
        (unsigned)NODE_ID,
        (unsigned)ESPNOW_CHANNEL,
        (int)I2C_PORT,
        (int)I2C_SDA_GPIO,
        (int)I2C_SCL_GPIO,
        (unsigned)IMU_I2C_ADDR,
        (unsigned)ESPNOW_IMU_RATE_HZ,
        (unsigned)ESPNOW_PHY_RATE_MBPS
    );

    init_wifi();

    ESP_ERROR_CHECK(esp_now_init());

    esp_now_peer_info_t peer = {0};

    memcpy(peer.peer_addr, broadcast_mac, 6);
    peer.channel = ESPNOW_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;

    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(espnow_configure_peer_rate(broadcast_mac));

    ESP_LOGI(TAG, "ESP-NOW sender ready");

    espnow_send_mutex = xSemaphoreCreateMutex();

    if (espnow_send_mutex == NULL) {
        ESP_LOGE(TAG, "ESP-NOW send mutex creation failed");
        return;
    }

    espnow_send_done_queue = xQueueCreate(
        1,
        sizeof(espnow_send_result_t)
    );

    if (espnow_send_done_queue == NULL) {
        ESP_LOGE(TAG, "ESP-NOW send result queue creation failed");
        return;
    }

    ESP_ERROR_CHECK(
        esp_now_register_send_cb(on_data_sent)
    );

    sync_request_queue = xQueueCreate(
        8,
        sizeof(sync_request_item_t)
    );
    retransmit_request_queue = xQueueCreate(
        8,
        sizeof(retransmit_request_packet_t)
    );
    retransmit_cache_mutex = xSemaphoreCreateMutex();
    imu_tx_queue = xQueueCreate(IMU_TX_QUEUE_LENGTH, sizeof(imu_data_packet_t));

    if (sync_request_queue == NULL ||
        retransmit_request_queue == NULL ||
        retransmit_cache_mutex == NULL || imu_tx_queue == NULL) {
        ESP_LOGE(TAG, "SYNC or retransmit queue/cache creation failed");
        return;
    }

    ESP_ERROR_CHECK(
        esp_now_register_recv_cb(on_data_received)
    );

    if (xTaskCreate(
        sync_response_task,
        "sync_response",
        3072,
        NULL,
        6,
        NULL
    ) != pdPASS) {
        ESP_LOGE(TAG, "SYNC response task creation failed");
        return;
    }

    if (xTaskCreate(
        retransmit_task,
        "retransmit",
        4096,
        NULL,
        5,
        NULL
    ) != pdPASS) {
        ESP_LOGE(TAG, "Retransmit task creation failed");
        return;
    }

    esp_err_t err = i2c_init();

    if (err != ESP_OK) {
        ESP_LOGE(
            TAG,
            "I2C initialization failed: %s",
            esp_err_to_name(err)
        );

        return;
    }

    vTaskDelay(pdMS_TO_TICKS(100));

    esp_err_t probe_6a = i2c_master_probe(
        bus_handle,
        0x6A,
        100
    );

    esp_err_t probe_6b = i2c_master_probe(
        bus_handle,
        0x6B,
        100
    );

    ESP_LOGI(
        TAG,
        "I2C_PROBE,probe_6a=%s,probe_6b=%s",
        esp_err_to_name(probe_6a),
        esp_err_to_name(probe_6b)
    );

    err = check_device();

    if (err != ESP_OK) {
        ESP_LOGE(
            TAG,
            "IMU check failed: %s",
            esp_err_to_name(err)
        );

        return;
    }

    err = fifo_configure();

    if (err != ESP_OK) {
        ESP_LOGE(
            TAG,
            "FIFO configuration failed: %s",
            esp_err_to_name(err)
        );

        return;
    }

    if (xTaskCreate(imu_tx_task, "imu_tx", 4096, NULL, 5, NULL) != pdPASS) {
        ESP_LOGE(TAG, "IMU TX task creation failed");
        return;
    }

    if (xTaskCreate(
        fifo_poll_task,
        "fifo_poll",
        4096,
        NULL,
        5,
        NULL
    ) != pdPASS) {
        ESP_LOGE(TAG, "FIFO polling task creation failed");
        return;
    }

    uint32_t sequence = 0;

    while (true) {
        heartbeat_packet_t packet = {
            .magic = HEARTBEAT_MAGIC,
            .node_id = NODE_ID,
            .sequence = sequence++,
            .tx_time_us = 0,
            .firmware_build = NODE_FIRMWARE_BUILD,
            .gyro_fs_dps = IMU_GYRO_FS_DPS,
            .accel_fs_g = IMU_ACCEL_FS_G
        };

        esp_err_t send_err = espnow_send_serialized(
            (uint8_t *)&packet,
            sizeof(packet),
            offsetof(heartbeat_packet_t, tx_time_us)
        );

        tx_stat_record_heartbeat(send_err);

        vTaskDelay(pdMS_TO_TICKS(ESPNOW_HEARTBEAT_PERIOD_MS));
    }
}
