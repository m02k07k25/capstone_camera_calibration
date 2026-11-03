#include <inttypes.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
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

#define TAG "ESPNOW_NODE_TEST"

#ifndef ESPNOW_NODE_ID
#define ESPNOW_NODE_ID 1
#endif

#if ESPNOW_NODE_ID < 1 || ESPNOW_NODE_ID > ESPNOW_PROTOCOL_MAX_NODE_ID
#error "ESPNOW_NODE_ID must be between 1 and 8"
#endif

#ifndef ESPNOW_TEST_LOAD_MULTIPLIER
#define ESPNOW_TEST_LOAD_MULTIPLIER 1
#endif
#ifndef ESPNOW_TEST_SAMPLES_PER_PACKET
#define ESPNOW_TEST_SAMPLES_PER_PACKET 5
#endif
#define SAMPLE_RATE_HZ (ESPNOW_IMU_RATE_HZ * ESPNOW_TEST_LOAD_MULTIPLIER)
#define SAMPLE_PERIOD_US (1000000 / SAMPLE_RATE_HZ)
#define SAMPLES_PER_PACKET ESPNOW_TEST_SAMPLES_PER_PACKET
#define SYNC_QUEUE_LENGTH 8
#define RETX_REQUEST_QUEUE_LENGTH 8
#define SAMPLE_QUEUE_LENGTH 128
#define HEALTH_REPORT_INTERVAL_MS 10000
#define SYNC_RESPONSE_SLOT_MS ESPNOW_SYNC_RESPONSE_SLOT_MS
#define HEARTBEAT_PERIOD_MS ESPNOW_HEARTBEAT_PERIOD_MS
#define TX_CALLBACK_TIMEOUT_MS 200
#define TEST_RETX_CACHE_SIZE (ESPNOW_RETX_CACHE_SIZE * ESPNOW_TEST_LOAD_MULTIPLIER)

static const uint8_t broadcast_mac[6] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff
};

typedef struct {
    espnow_sync_request_packet_t request;
    int64_t receive_time_us;
} sync_request_item_t;

typedef struct {
    int64_t node_time_us;
    uint32_t sensor_ticks;
    int16_t gyro[3];
    int16_t accel[3];
} synthetic_sample_t;

typedef struct {
    esp_now_send_status_t status;
    int64_t callback_time_us;
} send_result_t;

typedef espnow_retransmit_request_packet_t retransmit_request_packet_t;

typedef struct {
    bool valid;
    uint16_t length;
    espnow_imu_data_packet_t packet;
} retransmit_cache_entry_t;

typedef struct {
    uint32_t samples_generated;
    uint32_t sample_queue_drops;
    uint32_t data_packets_sent;
    uint32_t data_packet_failures;
    uint32_t heartbeat_packets_sent;
    uint32_t heartbeat_send_failures;
    uint32_t sync_requests_received;
    uint32_t sync_queue_drops;
    uint32_t retransmit_queue_drops;
    uint32_t sync_responses_sent;
    uint32_t sync_response_failures;
    uint32_t send_api_failures;
    uint32_t send_callback_failures;
    uint32_t send_callback_timeouts;
    uint32_t send_callback_queue_drops;
    uint32_t retransmit_requests_received;
    uint32_t retransmit_packets_sent;
    uint32_t retransmit_packet_failures;
    uint32_t retransmit_cache_misses;
    int64_t send_callback_max_us;
} node_test_stats_t;

static QueueHandle_t sample_queue;
static QueueHandle_t sync_request_queue;
static QueueHandle_t send_result_queue;
static QueueHandle_t retransmit_request_queue;
static SemaphoreHandle_t send_mutex;
static SemaphoreHandle_t retransmit_cache_mutex;
static esp_timer_handle_t sample_timer;
static retransmit_cache_entry_t retransmit_cache[TEST_RETX_CACHE_SIZE];
static uint32_t retransmit_cache_next;

static uint32_t data_packet_sequence;
static uint32_t heartbeat_sequence;
static uint32_t next_sample_sequence;
static bool send_pending;
static int64_t pending_send_time_us;

static portMUX_TYPE stats_lock = portMUX_INITIALIZER_UNLOCKED;
static node_test_stats_t stats;

static void stats_increment(uint32_t *counter)
{
    portENTER_CRITICAL(&stats_lock);
    (*counter)++;
    portEXIT_CRITICAL(&stats_lock);
}

static node_test_stats_t stats_snapshot(void)
{
    node_test_stats_t snapshot;

    portENTER_CRITICAL(&stats_lock);
    snapshot = stats;
    portEXIT_CRITICAL(&stats_lock);

    return snapshot;
}

static void cache_imu_packet(const uint8_t *data, size_t length)
{
    if (data == NULL || length < ESPNOW_IMU_DATA_HEADER_SIZE ||
        length > sizeof(espnow_imu_data_packet_t) ||
        retransmit_cache_mutex == NULL) {
        return;
    }

    espnow_imu_data_packet_t packet = {0};
    memcpy(&packet, data, length);
    if (packet.magic != ESPNOW_IMU_DATA_MAGIC ||
        packet.word_count == 0 ||
        packet.word_count > ESPNOW_PROTOCOL_MAX_FIFO_EVENTS ||
        length != ESPNOW_IMU_DATA_HEADER_SIZE +
            (size_t)packet.word_count * sizeof(espnow_fifo_event_t)) {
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
            retransmit_cache_next++ % TEST_RETX_CACHE_SIZE
        ];
    entry->valid = false;
    entry->length = (uint16_t)length;
    entry->packet = packet;
    entry->valid = true;
    xSemaphoreGive(retransmit_cache_mutex);
}

static bool find_cached_imu_packet(
    uint32_t packet_seq,
    espnow_imu_data_packet_t *packet_out,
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
    for (size_t i = 0; i < TEST_RETX_CACHE_SIZE; i++) {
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

static int16_t make_axis_value(
    uint32_t sample_sequence,
    uint32_t multiplier,
    uint32_t node_offset,
    uint32_t range
)
{
    const uint32_t phase =
        (sample_sequence * multiplier + node_offset) % range;

    return (int16_t)((int32_t)phase - (int32_t)(range / 2));
}

static synthetic_sample_t make_sample(uint32_t sequence, int64_t node_time_us)
{
    const uint32_t node_offset = (uint32_t)ESPNOW_NODE_ID * 113U;
    synthetic_sample_t sample = {
        .node_time_us = node_time_us,
        .sensor_ticks = (uint32_t)(node_time_us / 25),
        .gyro = {
            make_axis_value(sequence, 17U, node_offset, 2001U),
            make_axis_value(sequence, 29U, node_offset + 401U, 2001U),
            make_axis_value(sequence, 43U, node_offset + 809U, 2001U)
        },
        .accel = {
            make_axis_value(sequence, 31U, node_offset, 32001U),
            make_axis_value(sequence, 47U, node_offset + 4001U, 32001U),
            make_axis_value(sequence, 59U, node_offset + 8009U, 32001U)
        }
    };

    return sample;
}

static void sample_timer_callback(void *arg)
{
    (void)arg;

    const uint32_t sequence = next_sample_sequence++;
    const synthetic_sample_t sample =
        make_sample(sequence, esp_timer_get_time());

    stats_increment(&stats.samples_generated);

    if (xQueueSend(sample_queue, &sample, 0) != pdTRUE) {
        stats_increment(&stats.sample_queue_drops);
    }
}

static void on_data_sent(
    const esp_now_send_info_t *tx_info,
    esp_now_send_status_t status
)
{
    (void)tx_info;

    const send_result_t result = {
        .status = status,
        .callback_time_us = esp_timer_get_time()
    };

    if (xQueueSend(send_result_queue, &result, 0) != pdTRUE) {
        stats_increment(&stats.send_callback_queue_drops);
    }
}

static void record_send_result(const send_result_t *result)
{
    const int64_t elapsed_us =
        result->callback_time_us - pending_send_time_us;

    portENTER_CRITICAL(&stats_lock);
    if (result->status != ESP_NOW_SEND_SUCCESS) {
        stats.send_callback_failures++;
    }
    if (elapsed_us > stats.send_callback_max_us) {
        stats.send_callback_max_us = elapsed_us;
    }
    portEXIT_CRITICAL(&stats_lock);

    send_pending = false;
}

static esp_err_t send_packet_serialized(
    uint8_t *data,
    size_t data_length,
    size_t timestamp_offset
)
{
    const bool stamp_timestamp = timestamp_offset != SIZE_MAX;
    if (data == NULL || data_length == 0 ||
        (stamp_timestamp &&
         (timestamp_offset > data_length ||
          data_length - timestamp_offset < sizeof(int64_t)))) {
        return ESP_ERR_INVALID_ARG;
    }

    if (xSemaphoreTake(send_mutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }

    send_result_t result;
    if (send_pending) {
        if (xQueueReceive(send_result_queue, &result, 0) != pdTRUE) {
            xSemaphoreGive(send_mutex);
            return ESP_ERR_TIMEOUT;
        }

        record_send_result(&result);
    }

    const int64_t submit_time_us = esp_timer_get_time();
    if (stamp_timestamp) {
        memcpy(
            data + timestamp_offset,
            &submit_time_us,
            sizeof(submit_time_us)
        );

        uint32_t magic = 0;
        if (data_length >= sizeof(magic)) {
            memcpy(&magic, data, sizeof(magic));
        }
        if (magic == ESPNOW_IMU_DATA_MAGIC) {
            cache_imu_packet(data, data_length);
        }
    }

    pending_send_time_us = submit_time_us;
    send_pending = true;

    const esp_err_t send_error = esp_now_send(
        broadcast_mac,
        data,
        data_length
    );

    if (send_error != ESP_OK) {
        send_pending = false;
        stats_increment(&stats.send_api_failures);
        xSemaphoreGive(send_mutex);
        return send_error;
    }

    if (xQueueReceive(
            send_result_queue,
            &result,
            pdMS_TO_TICKS(TX_CALLBACK_TIMEOUT_MS)
        ) != pdTRUE) {
        stats_increment(&stats.send_callback_timeouts);
        xSemaphoreGive(send_mutex);
        return ESP_ERR_TIMEOUT;
    }

    record_send_result(&result);
    xSemaphoreGive(send_mutex);

    return result.status == ESP_NOW_SEND_SUCCESS ? ESP_OK : ESP_FAIL;
}

static void on_data_received(
    const esp_now_recv_info_t *recv_info,
    const uint8_t *data,
    int data_length
)
{
    (void)recv_info;

    if (data == NULL || data_length <= 0) {
        return;
    }

    if (data_length == sizeof(retransmit_request_packet_t)) {
        retransmit_request_packet_t request;
        memcpy(&request, data, sizeof(request));
        if (request.magic != ESPNOW_RETX_REQ_MAGIC ||
            request.node_id != ESPNOW_NODE_ID ||
            request.packet_count == 0 ||
            request.packet_count > ESPNOW_RETX_CACHE_SIZE) {
            return;
        }

        stats_increment(&stats.retransmit_requests_received);
        if (xQueueSend(retransmit_request_queue, &request, 0) != pdTRUE) {
            stats_increment(&stats.retransmit_queue_drops);
        }
        return;
    }

    if (data_length != sizeof(espnow_sync_request_packet_t)) {
        return;
    }

    sync_request_item_t item = {
        .receive_time_us = esp_timer_get_time()
    };
    memcpy(&item.request, data, sizeof(item.request));

    if (item.request.magic != ESPNOW_SYNC_REQ_MAGIC) {
        return;
    }

    stats_increment(&stats.sync_requests_received);
    if (xQueueSend(sync_request_queue, &item, 0) != pdTRUE) {
        stats_increment(&stats.sync_queue_drops);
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
            ) != pdTRUE) {
            continue;
        }

        /* Stagger broadcast replies so multiple test nodes do not collide. */
        vTaskDelay(pdMS_TO_TICKS(
            ESPNOW_NODE_ID * SYNC_RESPONSE_SLOT_MS
        ));

        espnow_sync_response_packet_t response = {
            .magic = ESPNOW_SYNC_RESP_MAGIC,
            .node_id = ESPNOW_NODE_ID,
            .sequence = item.request.sequence,
            .t0_us = item.request.t0_us,
            .t1_us = item.receive_time_us,
            .t2_us = 0
        };

        const esp_err_t err = send_packet_serialized(
            (uint8_t *)&response,
            sizeof(response),
            offsetof(espnow_sync_response_packet_t, t2_us)
        );

        stats_increment(
            err == ESP_OK
                ? &stats.sync_responses_sent
                : &stats.sync_response_failures
        );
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
            espnow_imu_data_packet_t packet;
            size_t packet_length = 0;
            const uint32_t packet_seq = request.first_packet_seq + i;

            if (!find_cached_imu_packet(
                    packet_seq, &packet, &packet_length
                )) {
                stats_increment(&stats.retransmit_cache_misses);
                continue;
            }

            const esp_err_t err = send_packet_serialized(
                (uint8_t *)&packet,
                packet_length,
                SIZE_MAX
            );
            stats_increment(
                err == ESP_OK
                    ? &stats.retransmit_packets_sent
                    : &stats.retransmit_packet_failures
            );
        }
    }
}

static void heartbeat_task(void *arg)
{
    (void)arg;

    vTaskDelay(pdMS_TO_TICKS(ESPNOW_NODE_ID * 3U));
    TickType_t last_wake = xTaskGetTickCount();

    while (true) {
        espnow_heartbeat_packet_t heartbeat = {
            .magic = ESPNOW_HEARTBEAT_MAGIC,
            .node_id = ESPNOW_NODE_ID,
            .sequence = heartbeat_sequence++,
            .tx_time_us = 0
        };

        const esp_err_t err = send_packet_serialized(
            (uint8_t *)&heartbeat,
            sizeof(heartbeat),
            offsetof(espnow_heartbeat_packet_t, tx_time_us)
        );

        stats_increment(
            err == ESP_OK
                ? &stats.heartbeat_packets_sent
                : &stats.heartbeat_send_failures
        );

        vTaskDelayUntil(
            &last_wake,
            pdMS_TO_TICKS(HEARTBEAT_PERIOD_MS)
        );
    }
}

static void append_sample_events(
    espnow_imu_data_packet_t *packet,
    const synthetic_sample_t *sample
)
{
    const uint8_t index = packet->word_count;
    espnow_fifo_event_t *gyro = &packet->events[index];
    *gyro = (espnow_fifo_event_t) {
        .tag = ESPNOW_FIFO_TAG_GYRO,
        .x = sample->gyro[0],
        .y = sample->gyro[1],
        .z = sample->gyro[2]
    };
    packet->word_count++;

    const uint8_t accel_index = packet->word_count;
    espnow_fifo_event_t *accel = &packet->events[accel_index];
    *accel = (espnow_fifo_event_t) {
        .tag = ESPNOW_FIFO_TAG_ACCEL,
        .x = sample->accel[0],
        .y = sample->accel[1],
        .z = sample->accel[2]
    };
    packet->word_count++;

    const uint8_t timestamp_index = packet->word_count;
    espnow_fifo_event_t *timestamp = &packet->events[timestamp_index];
    *timestamp = (espnow_fifo_event_t) {
        .tag = ESPNOW_FIFO_TAG_TIMESTAMP,
        .timestamp_ticks = sample->sensor_ticks
    };
    packet->word_count++;
}

static void data_task(void *arg)
{
    (void)arg;

    synthetic_sample_t samples[SAMPLES_PER_PACKET];
    size_t sample_count = 0;

    while (true) {
        synthetic_sample_t sample;
        if (xQueueReceive(sample_queue, &sample, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        samples[sample_count++] = sample;
        if (sample_count < SAMPLES_PER_PACKET) {
            continue;
        }

        espnow_imu_data_packet_t packet = {0};
        packet.magic = ESPNOW_IMU_DATA_MAGIC;
        packet.node_id = ESPNOW_NODE_ID;
        packet.packet_seq = data_packet_sequence++;
        packet.sensor_anchor_valid = 1;

        for (size_t i = 0; i < sample_count; i++) {
            append_sample_events(&packet, &samples[i]);
        }

        const synthetic_sample_t *anchor = &samples[sample_count - 1];
        packet.sensor_anchor_ticks = anchor->sensor_ticks;
        packet.sensor_anchor_node_us = anchor->node_time_us;

        const size_t packet_length =
            ESPNOW_IMU_DATA_HEADER_SIZE +
            (size_t)packet.word_count * sizeof(espnow_fifo_event_t);

        const esp_err_t err = send_packet_serialized(
            (uint8_t *)&packet,
            packet_length,
            offsetof(espnow_imu_data_packet_t, tx_time_us)
        );

        stats_increment(
            err == ESP_OK
                ? &stats.data_packets_sent
                : &stats.data_packet_failures
        );

        sample_count = 0;
    }
}

static void health_task(void *arg)
{
    (void)arg;

    while (true) {
        vTaskDelay(pdMS_TO_TICKS(HEALTH_REPORT_INTERVAL_MS));
        const node_test_stats_t snapshot = stats_snapshot();

        ESP_LOGI(
            TAG,
            "NODE_TEST_HEALTH,node=%u,samples=%" PRIu32
            ",sample_queue_drops=%" PRIu32
            ",data_packets=%" PRIu32
            ",data_fail=%" PRIu32
            ",heartbeat=%" PRIu32
            ",heartbeat_fail=%" PRIu32
            ",sync_requests=%" PRIu32
            ",sync_response=%" PRIu32
            ",sync_fail=%" PRIu32
            ",sync_queue_drops=%" PRIu32
            ",retx_requests_rx=%" PRIu32
            ",retx_packets_sent=%" PRIu32
            ",retx_packet_fail=%" PRIu32
            ",retx_cache_miss=%" PRIu32
            ",retx_queue_drops=%" PRIu32
            ",send_api_fail=%" PRIu32
            ",send_callback_fail=%" PRIu32
            ",send_callback_timeout=%" PRIu32
            ",send_callback_queue_drops=%" PRIu32
            ",send_callback_max_us=%" PRId64,
            (unsigned)ESPNOW_NODE_ID,
            snapshot.samples_generated,
            snapshot.sample_queue_drops,
            snapshot.data_packets_sent,
            snapshot.data_packet_failures,
            snapshot.heartbeat_packets_sent,
            snapshot.heartbeat_send_failures,
            snapshot.sync_requests_received,
            snapshot.sync_responses_sent,
            snapshot.sync_response_failures,
            snapshot.sync_queue_drops,
            snapshot.retransmit_requests_received,
            snapshot.retransmit_packets_sent,
            snapshot.retransmit_packet_failures,
            snapshot.retransmit_cache_misses,
            snapshot.retransmit_queue_drops,
            snapshot.send_api_failures,
            snapshot.send_callback_failures,
            snapshot.send_callback_timeouts,
            snapshot.send_callback_queue_drops,
            snapshot.send_callback_max_us
        );
    }
}

static void init_wifi(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES ||
        err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }

    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    const wifi_init_config_t wifi_config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&wifi_config));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(
        ESPNOW_PROTOCOL_CHANNEL,
        WIFI_SECOND_CHAN_NONE
    ));
}

static bool create_task(
    TaskFunction_t entry,
    const char *name,
    uint32_t stack_size,
    UBaseType_t priority
)
{
    if (xTaskCreate(entry, name, stack_size, NULL, priority, NULL) == pdPASS) {
        return true;
    }

    ESP_LOGE(TAG, "Task creation failed: %s", name);
    return false;
}

void app_main(void)
{
    ESP_LOGI(
        TAG,
        "NODE_TEST_START,node=%u,channel=%u,sample_rate_hz=%u"
        ",samples_per_packet=%u,imu=none,retx_cache=%u"
        ",base_rate_hz=%u,load_multiplier=%u,phy_mbps=%u",
        (unsigned)ESPNOW_NODE_ID,
        (unsigned)ESPNOW_PROTOCOL_CHANNEL,
        (unsigned)SAMPLE_RATE_HZ,
        (unsigned)SAMPLES_PER_PACKET,
        (unsigned)TEST_RETX_CACHE_SIZE,
        (unsigned)ESPNOW_IMU_RATE_HZ,
        (unsigned)ESPNOW_TEST_LOAD_MULTIPLIER,
        (unsigned)ESPNOW_PHY_RATE_MBPS
    );

    sample_queue = xQueueCreate(
        SAMPLE_QUEUE_LENGTH,
        sizeof(synthetic_sample_t)
    );
    sync_request_queue = xQueueCreate(
        SYNC_QUEUE_LENGTH,
        sizeof(sync_request_item_t)
    );
    retransmit_request_queue = xQueueCreate(
        RETX_REQUEST_QUEUE_LENGTH,
        sizeof(retransmit_request_packet_t)
    );
    send_result_queue = xQueueCreate(1, sizeof(send_result_t));
    send_mutex = xSemaphoreCreateMutex();
    retransmit_cache_mutex = xSemaphoreCreateMutex();

    if (sample_queue == NULL || sync_request_queue == NULL ||
        retransmit_request_queue == NULL || send_result_queue == NULL ||
        send_mutex == NULL || retransmit_cache_mutex == NULL) {
        ESP_LOGE(TAG, "Queue or mutex creation failed");
        return;
    }

    init_wifi();
    ESP_ERROR_CHECK(esp_now_init());

    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, broadcast_mac, sizeof(broadcast_mac));
    peer.channel = ESPNOW_PROTOCOL_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(espnow_configure_peer_rate(broadcast_mac));

    ESP_ERROR_CHECK(esp_now_register_send_cb(on_data_sent));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_data_received));

    const esp_timer_create_args_t timer_args = {
        .callback = sample_timer_callback,
        .arg = NULL,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "synthetic_imu"
    };
    ESP_ERROR_CHECK(esp_timer_create(&timer_args, &sample_timer));

    if (!create_task(sync_response_task, "sync_response", 3072, 6) ||
        !create_task(retransmit_task, "retransmit", 4096, 5) ||
        !create_task(heartbeat_task, "heartbeat", 3072, 5) ||
        !create_task(data_task, "synthetic_data", 4096, 5) ||
        !create_task(health_task, "node_test_health", 3072, 3)) {
        return;
    }

    /* Give nodes with different IDs separate sample phases on the air. */
    vTaskDelay(pdMS_TO_TICKS(ESPNOW_NODE_ID * 2U));
    ESP_ERROR_CHECK(esp_timer_start_periodic(
        sample_timer,
        SAMPLE_PERIOD_US
    ));

    ESP_LOGI(TAG, "NODE_TEST_READY,node=%u", (unsigned)ESPNOW_NODE_ID);
}
