#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <inttypes.h>
#include <stdio.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "nvs_flash.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_err.h"
#include "sdkconfig.h"
#include "espnow_protocol.h"
#include "espnow_tuning.h"
#if !defined(CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG)
#include "driver/uart.h"
#include "driver/uart_vfs.h"
#endif

#define TAG "ESPNOW_GATEWAY"
#define ESPNOW_CHANNEL ESPNOW_PROTOCOL_CHANNEL
#define HEARTBEAT_MAGIC ESPNOW_HEARTBEAT_MAGIC
#define IMU_DATA_MAGIC ESPNOW_IMU_DATA_MAGIC
#define SYNC_REQ_MAGIC ESPNOW_SYNC_REQ_MAGIC
#define SYNC_RESP_MAGIC ESPNOW_SYNC_RESP_MAGIC
#define MAX_FIFO_EVENTS ESPNOW_PROTOCOL_MAX_FIFO_EVENTS
#define MAX_NODE_ID ESPNOW_PROTOCOL_MAX_NODE_ID
#define RX_QUEUE_LENGTH 64
#define RETX_REQUEST_QUEUE_LENGTH 16
#define DATA_PRINT_QUEUE_LENGTH 128
#define RX_WORKER_PRIORITY 5
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
#define DATA_OUTPUT_CORE 1
#else
#define DATA_OUTPUT_CORE tskNO_AFFINITY
#endif
#define FIFO_TAG_GYRO ESPNOW_FIFO_TAG_GYRO
#define FIFO_TAG_ACCEL ESPNOW_FIFO_TAG_ACCEL
#define FIFO_TAG_TIMESTAMP ESPNOW_FIFO_TAG_TIMESTAMP
#define HEALTH_REPORT_INTERVAL_US 10000000LL
#define DEBUG_TRACE_INTERVAL_US 10000000LL
#define NODE_STALE_TIMEOUT_US 1000000LL
#define NODE_RESTART_CLOCK_BACKSTEP_US 1000000LL

#define RX_KIND_HEARTBEAT 1
#define RX_KIND_IMU_DATA  2
#define RX_KIND_SYNC_RESP 3

#define SYNC_HISTORY_SIZE 12
#define SYNC_BEST_COUNT 3

#define SENSOR_CLOCK_HISTORY_SIZE 32
#define SENSOR_CLOCK_MIN_POINTS 16
#define SENSOR_CLOCK_INTERVAL_US 1000000LL
#define SENSOR_CLOCK_MIN_SPAN_US 15000000LL
#define SENSOR_CLOCK_MAX_GAP_US 5000000LL
#define SENSOR_CLOCK_MAX_RESIDUAL_US 1000.0
#define RX_REORDER_SLOTS 8
#define RETX_RETRY_INTERVAL_US 20000LL
#define RETX_GIVEUP_AFTER_US 80000LL
#define RETX_MAX_ATTEMPTS 3
#ifndef ENABLE_DATA_CSV_PRINT
#define ENABLE_DATA_CSV_PRINT 1
#endif
#if ENABLE_DATA_CSV_PRINT
#define DATA_PRINT_QUEUE_CAPACITY DATA_PRINT_QUEUE_LENGTH
#else
#define DATA_PRINT_QUEUE_CAPACITY 0
#endif

typedef espnow_heartbeat_packet_t heartbeat_packet_t;
typedef espnow_heartbeat_v2_packet_t heartbeat_v2_packet_t;
typedef espnow_sync_request_packet_t sync_request_packet_t;
typedef espnow_sync_response_packet_t sync_response_packet_t;
typedef espnow_retransmit_request_packet_t retransmit_request_packet_t;
typedef espnow_fifo_event_t fifo_event_t;
typedef espnow_imu_data_packet_t imu_data_packet_t;

typedef struct {
    uint8_t node_id;
    uint32_t packet_seq;
    int64_t packet_tx_us;
    int64_t gateway_rx_us;
    uint32_t sensor_ticks;
    int64_t sensor_gateway_us;
    int16_t gyro_x;
    int16_t gyro_y;
    int16_t gyro_z;
    int16_t accel_x;
    int16_t accel_y;
    int16_t accel_z;
} data_print_item_t;

#define IMU_DATA_HEADER_SIZE ESPNOW_IMU_DATA_HEADER_SIZE

typedef struct {
    uint8_t kind;
    int64_t rx_time_us;
    uint8_t source_mac[6];
    int8_t rssi;
    union {
        heartbeat_v2_packet_t heartbeat;  /* v1 heartbeats are stored with zeroed v2 fields */
        imu_data_packet_t imu_data;
        sync_response_packet_t sync_response;
    };
} rx_item_t;

typedef struct {
    bool valid;
    uint8_t count;
    int64_t rtt_us[SYNC_HISTORY_SIZE];
    int64_t offset_us[SYNC_HISTORY_SIZE];
    int64_t selected_offset_us;
    int64_t selected_rtt_us;
} sync_state_t;

typedef struct {
    bool valid;
    uint8_t count;
    uint32_t ticks[SENSOR_CLOCK_HISTORY_SIZE];
    int64_t node_us[SENSOR_CLOCK_HISTORY_SIZE];
    double us_per_tick;
    double max_residual_us;
} sensor_clock_state_t;

typedef struct {
    bool have_gyro;
    bool have_accel;
    bool have_timestamp;
    int16_t gyro_x;
    int16_t gyro_y;
    int16_t gyro_z;
    int16_t accel_x;
    int16_t accel_y;
    int16_t accel_z;
    uint32_t timestamp_ticks;
} sample_assembly_t;

typedef struct {
    sample_assembly_t sample;
    bool seen;
    bool have_last_packet_seq;
    bool have_last_heartbeat_seq;
    uint32_t last_packet_seq;
    uint32_t last_heartbeat_seq;
    int64_t last_heartbeat_tx_us;
    bool restart_candidate;
    uint32_t restart_candidate_seq;
    int64_t restart_candidate_tx_us;
    uint32_t restarts_total;
    int64_t last_rx_us;
    int64_t last_time_check_us;
    int64_t last_anchor_log_us;
    int64_t last_sample_time_log_us;
    uint32_t heartbeats;
    uint32_t heartbeat_gap_events;
    uint32_t sync_responses;
    uint32_t invalid_sync_responses;
    uint32_t data_packets;
    uint32_t samples;
    uint32_t words;
    uint32_t gyro_events;
    uint32_t accel_events;
    uint32_t timestamp_events;
    uint32_t unknown_events;
    uint32_t packet_gaps;
    uint32_t missing_packets;
    uint32_t sequence_non_forward_events;
    uint32_t partial_samples_discarded;
    uint32_t retransmit_requests;
    uint32_t retransmit_packets_recovered;
    uint32_t late_packets_dropped;
    uint32_t reorder_full_events;
    uint32_t overflow_packets;
    uint32_t clock_resets;
    uint32_t clock_fit_rejections;
    uint8_t firmware_build;   /* from heartbeat v2; 0 = older firmware */
    uint16_t gyro_fs_dps;
    uint8_t accel_fs_g;
} node_runtime_t;

typedef struct {
    bool known;
    uint8_t mac[6];
    uint8_t conflicting_mac[6];
    int8_t rssi;
    uint32_t conflicts;
} node_identity_t;

typedef struct {
    uint32_t queue_drops;
    uint32_t empty_payloads;
    uint32_t invalid_lengths;
    uint32_t invalid_magic;
    uint32_t invalid_node_ids;
    uint32_t invalid_word_counts;
    uint32_t sync_request_api_ok;
    uint32_t sync_request_api_fail;
    uint32_t retransmit_request_api_ok;
    uint32_t retransmit_request_api_fail;
    uint32_t pc_sync_requests;
    uint32_t pc_sync_invalid_lines;
    uint32_t pc_sync_responses;
    uint32_t pc_sync_tx_timeouts;
    uint32_t data_output_errors;
    UBaseType_t queue_high_water;
} gateway_diagnostics_t;

typedef struct {
    bool valid;
    bool retransmit_requested;
    int64_t rx_time_us;
    imu_data_packet_t packet;
} buffered_imu_packet_t;

typedef struct {
    buffered_imu_packet_t packets[RX_REORDER_SLOTS];
    bool gap_active;
    uint32_t gap_sequence;
    uint8_t requested_count;
    uint8_t request_attempts;
    int64_t gap_started_us;
    int64_t last_request_us;
} rx_reorder_state_t;

typedef struct {
    esp_now_send_status_t status;
} gateway_send_result_t;

static const uint8_t broadcast_mac[6] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff
};

static QueueHandle_t rx_queue;
static QueueHandle_t retransmit_request_queue;
static QueueHandle_t gateway_send_done_queue;
static QueueHandle_t data_print_queue;
static portMUX_TYPE gateway_diagnostics_lock = portMUX_INITIALIZER_UNLOCKED;
static gateway_diagnostics_t gateway_diagnostics;
static uint32_t data_print_drops_total;
static UBaseType_t data_print_queue_high_water;

static sync_state_t sync_states[MAX_NODE_ID + 1];
static sensor_clock_state_t sensor_clocks[MAX_NODE_ID + 1];
static node_runtime_t node_runtime[MAX_NODE_ID + 1];
static node_identity_t node_identities[MAX_NODE_ID + 1];
static rx_reorder_state_t rx_reorder[MAX_NODE_ID + 1];
static bool gateway_send_pending;

static void gateway_diagnostics_increment(uint32_t *counter)
{
    portENTER_CRITICAL(&gateway_diagnostics_lock);
    (*counter)++;
    portEXIT_CRITICAL(&gateway_diagnostics_lock);
}

static void gateway_diagnostics_note_queue_depth(UBaseType_t depth)
{
    portENTER_CRITICAL(&gateway_diagnostics_lock);
    if (depth > gateway_diagnostics.queue_high_water) {
        gateway_diagnostics.queue_high_water = depth;
    }
    portEXIT_CRITICAL(&gateway_diagnostics_lock);
}

static void reset_sample_assembly(sample_assembly_t *sample)
{
    memset(sample, 0, sizeof(*sample));
}

static bool sample_assembly_is_partial(const sample_assembly_t *sample)
{
    return sample->have_gyro || sample->have_accel || sample->have_timestamp;
}

#if ENABLE_DATA_CSV_PRINT
static void data_print_task(void *arg)
{
    (void)arg;
    data_print_item_t item;
    char line[256];

    while (true) {
        if (xQueueReceive(
                data_print_queue,
                &item,
                portMAX_DELAY
            ) != pdTRUE) {
            continue;
        }

        const int length = snprintf(
            line, sizeof(line),
            "DATA,%u,%" PRIu32 ",%" PRId64 ",%" PRId64
            ",%" PRIu32 ",%" PRId64
            ",%" PRId16 ",%" PRId16 ",%" PRId16
            ",%" PRId16 ",%" PRId16 ",%" PRId16 "\n",
            (unsigned)item.node_id,
            item.packet_seq,
            item.packet_tx_us,
            item.gateway_rx_us,
            item.sensor_ticks,
            item.sensor_gateway_us,
            item.gyro_x, item.gyro_y, item.gyro_z,
            item.accel_x, item.accel_y, item.accel_z
        );
        if (length <= 0 || (size_t)length >= sizeof(line)) {
            gateway_diagnostics_increment(&gateway_diagnostics.data_output_errors);
            continue;
        }
        flockfile(stdout);
        bool output_ok;
#if defined(CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG)
        output_ok = fwrite(line, 1, (size_t)length, stdout) == (size_t)length;
        output_ok = (fflush(stdout) == 0) && output_ok;
#else
        /* IDF 5.5 UART VFS calls uart_write_bytes once per character.
         * Submit the whole CSV row directly; retain the stdout lock so DATA,
         * health logs, and PC_SYNC responses stay ordered. */
        output_ok = fflush(stdout) == 0;
        output_ok = (uart_write_bytes(UART_NUM_0, line, (size_t)length) == length)
            && output_ok;
#endif
        funlockfile(stdout);
        if (!output_ok) {
            gateway_diagnostics_increment(&gateway_diagnostics.data_output_errors);
        }
    }
}
#endif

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
        esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE)
    );
}

static void on_data_sent(
    const esp_now_send_info_t *tx_info,
    esp_now_send_status_t status
)
{
    (void)tx_info;
    const gateway_send_result_t result = {.status = status};
    if (gateway_send_done_queue != NULL) {
        (void)xQueueSend(gateway_send_done_queue, &result, 0);
    }
}

static esp_err_t gateway_send_broadcast(
    const uint8_t *data,
    size_t length
)
{
    gateway_send_result_t result;

    if (gateway_send_pending) {
        if (xQueueReceive(gateway_send_done_queue, &result, 0) != pdTRUE) {
            return ESP_ERR_TIMEOUT;
        }
        gateway_send_pending = false;
    }

    esp_err_t err = esp_now_send(broadcast_mac, data, length);
    if (err != ESP_OK) {
        return err;
    }

    gateway_send_pending = true;
    if (xQueueReceive(
            gateway_send_done_queue,
            &result,
            pdMS_TO_TICKS(100)
        ) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }

    gateway_send_pending = false;
    return result.status == ESP_NOW_SEND_SUCCESS ? ESP_OK : ESP_FAIL;
}

static void enqueue_item(rx_item_t *item, const esp_now_recv_info_t *info)
{
    if (info != NULL) {
        memcpy(item->source_mac, info->src_addr, sizeof(item->source_mac));
        if (info->rx_ctrl != NULL) {
            item->rssi = info->rx_ctrl->rssi;
        }
    }
    if (rx_queue == NULL || xQueueSend(rx_queue, item, 0) != pdTRUE) {
        gateway_diagnostics_increment(&gateway_diagnostics.queue_drops);
        return;
    }

    gateway_diagnostics_note_queue_depth(uxQueueMessagesWaiting(rx_queue));
}

static void on_data_received(
    const esp_now_recv_info_t *recv_info,
    const uint8_t *data,
    int data_len
)
{
    if (data == NULL || data_len <= 0) {
        gateway_diagnostics_increment(&gateway_diagnostics.empty_payloads);
        return;
    }

    int64_t rx_time_us = esp_timer_get_time();
    size_t length = (size_t)data_len;

    if (length == sizeof(sync_response_packet_t)) {
        sync_response_packet_t packet;
        memcpy(&packet, data, sizeof(packet));

        if (packet.magic != SYNC_RESP_MAGIC ||
            packet.node_id == 0 || packet.node_id > MAX_NODE_ID) {
            if (packet.magic != SYNC_RESP_MAGIC) {
                gateway_diagnostics_increment(&gateway_diagnostics.invalid_magic);
            } else {
                gateway_diagnostics_increment(&gateway_diagnostics.invalid_node_ids);
            }
            return;
        }

        rx_item_t item = {
            .kind = RX_KIND_SYNC_RESP,
            .rx_time_us = rx_time_us
        };
        item.sync_response = packet;
        enqueue_item(&item, recv_info);
        return;
    }

    if (length == sizeof(heartbeat_packet_t) ||
        length == sizeof(heartbeat_v2_packet_t)) {
        /* Older node firmware sends 17 bytes; its IMU fields stay 0 (unknown). */
        heartbeat_v2_packet_t packet = {0};
        memcpy(&packet, data, length);

        if (packet.magic != HEARTBEAT_MAGIC ||
            packet.node_id == 0 || packet.node_id > MAX_NODE_ID) {
            if (packet.magic != HEARTBEAT_MAGIC) {
                gateway_diagnostics_increment(&gateway_diagnostics.invalid_magic);
            } else {
                gateway_diagnostics_increment(&gateway_diagnostics.invalid_node_ids);
            }
            return;
        }

        rx_item_t item = {
            .kind = RX_KIND_HEARTBEAT,
            .rx_time_us = rx_time_us
        };
        item.heartbeat = packet;
        enqueue_item(&item, recv_info);
        return;
    }

    if (length < IMU_DATA_HEADER_SIZE ||
        length > sizeof(imu_data_packet_t)) {
        gateway_diagnostics_increment(&gateway_diagnostics.invalid_lengths);
        return;
    }

    imu_data_packet_t packet = {0};
    memcpy(&packet, data, length);

    if (packet.magic != IMU_DATA_MAGIC) {
        gateway_diagnostics_increment(&gateway_diagnostics.invalid_magic);
        return;
    }

    if (packet.node_id == 0 || packet.node_id > MAX_NODE_ID) {
        gateway_diagnostics_increment(&gateway_diagnostics.invalid_node_ids);
        return;
    }

    if (packet.word_count == 0 || packet.word_count > MAX_FIFO_EVENTS) {
        gateway_diagnostics_increment(&gateway_diagnostics.invalid_word_counts);
        return;
    }

    size_t expected_length =
        IMU_DATA_HEADER_SIZE +
        (size_t)packet.word_count * sizeof(fifo_event_t);

    if (length != expected_length) {
        gateway_diagnostics_increment(&gateway_diagnostics.invalid_lengths);
        return;
    }

    rx_item_t item = {
        .kind = RX_KIND_IMU_DATA,
        .rx_time_us = rx_time_us
    };
    item.imu_data = packet;
    enqueue_item(&item, recv_info);
}

/* Observe source identity in the RX worker, never log from the Wi-Fi callback.
 * Two MACs using one node ID can look like congestion or a missing eighth node. */
static void note_node_identity(const rx_item_t *item)
{
    uint8_t id = item->kind == RX_KIND_IMU_DATA ? item->imu_data.node_id :
        item->kind == RX_KIND_HEARTBEAT ? item->heartbeat.node_id :
        item->sync_response.node_id;
    if (id == 0 || id > MAX_NODE_ID) {
        return;
    }
    node_identity_t *identity = &node_identities[id];
    if (!identity->known) {
        memcpy(identity->mac, item->source_mac, sizeof(identity->mac));
        identity->known = true;
    }
    if (memcmp(identity->mac, item->source_mac, sizeof(identity->mac)) != 0) {
        identity->conflicts++;
        memcpy(identity->conflicting_mac, item->source_mac, sizeof(identity->mac));
    } else {
        identity->rssi = item->rssi;
    }
}

static void sync_request_task(void *arg)
{
    (void)arg;
    uint32_t sequence = 0;
    int64_t last_sync_us = esp_timer_get_time() - 1000000LL;

    while (true) {
        retransmit_request_packet_t retransmit_request;
        if (xQueueReceive(
                retransmit_request_queue,
                &retransmit_request,
                pdMS_TO_TICKS(10)
            ) == pdTRUE) {
            esp_err_t err = gateway_send_broadcast(
                (const uint8_t *)&retransmit_request,
                sizeof(retransmit_request)
            );
            gateway_diagnostics_increment(
                err == ESP_OK
                    ? &gateway_diagnostics.retransmit_request_api_ok
                    : &gateway_diagnostics.retransmit_request_api_fail
            );
        }

        int64_t now_us = esp_timer_get_time();
        if (now_us - last_sync_us >= 1000000LL) {
            sync_request_packet_t request = {
                .magic = SYNC_REQ_MAGIC,
                .sequence = sequence++,
                .t0_us = now_us
            };

            esp_err_t err = gateway_send_broadcast(
                (const uint8_t *)&request,
                sizeof(request)
            );

            if (err == ESP_OK) {
                gateway_diagnostics_increment(
                    &gateway_diagnostics.sync_request_api_ok
                );
            } else {
                gateway_diagnostics_increment(
                    &gateway_diagnostics.sync_request_api_fail
                );
            }
            last_sync_us = now_us;
        }
    }
}

static void process_sync_response(
    const sync_response_packet_t *response,
    int64_t t3_us
)
{
    uint8_t node_id = response->node_id;
    if (node_id == 0 || node_id > MAX_NODE_ID) {
        return;
    }

    if (response->t0_us < 0 || response->t1_us < 0 ||
        t3_us < response->t0_us ||
        response->t2_us < response->t1_us) {
        node_runtime[node_id].invalid_sync_responses++;
        return;
    }

    int64_t rtt_us =
        (t3_us - response->t0_us) -
        (response->t2_us - response->t1_us);

    if (rtt_us < 0) {
        node_runtime[node_id].invalid_sync_responses++;
        return;
    }

    int64_t offset_us =
        ((response->t1_us - response->t0_us) +
         (response->t2_us - t3_us)) / 2;

    node_runtime_t *node = &node_runtime[node_id];
    node->seen = true;
    node->last_rx_us = t3_us;
    node->sync_responses++;

    sync_state_t *state = &sync_states[node_id];
    state->rtt_us[state->count] = rtt_us;
    state->offset_us[state->count] = offset_us;
    state->count++;

    if (state->count >= SYNC_HISTORY_SIZE) {
        int best_index[SYNC_BEST_COUNT] = {-1, -1, -1};

        for (int i = 0; i < SYNC_HISTORY_SIZE; i++) {
            for (int j = 0; j < SYNC_BEST_COUNT; j++) {
                if (best_index[j] < 0 ||
                    state->rtt_us[i] < state->rtt_us[best_index[j]]) {
                    for (int k = SYNC_BEST_COUNT - 1; k > j; k--) {
                        best_index[k] = best_index[k - 1];
                    }
                    best_index[j] = i;
                    break;
                }
            }
        }

        int64_t selected_offsets[SYNC_BEST_COUNT];
        for (int i = 0; i < SYNC_BEST_COUNT; i++) {
            selected_offsets[i] = state->offset_us[best_index[i]];
        }

        for (int i = 0; i < SYNC_BEST_COUNT - 1; i++) {
            for (int j = i + 1; j < SYNC_BEST_COUNT; j++) {
                if (selected_offsets[i] > selected_offsets[j]) {
                    int64_t temp = selected_offsets[i];
                    selected_offsets[i] = selected_offsets[j];
                    selected_offsets[j] = temp;
                }
            }
        }

        state->selected_offset_us = selected_offsets[1];
        state->selected_rtt_us = state->rtt_us[best_index[0]];
        state->valid = true;
        state->count = 0;

        ESP_LOGD(
            TAG,
            "SYNC_ESTIMATE,node=%u,offset_us=%" PRId64
            ",best_rtt_us=%" PRId64,
            (unsigned)node_id,
            state->selected_offset_us, state->selected_rtt_us
        );
    }

    ESP_LOGD(
        TAG,
        "SYNC_RESULT,node=%u,seq=%" PRIu32
        ",t0=%" PRId64 ",t1=%" PRId64
        ",t2=%" PRId64 ",t3=%" PRId64
        ",rtt_us=%" PRId64 ",offset_us=%" PRId64,
        (unsigned)node_id, response->sequence,
        response->t0_us, response->t1_us, response->t2_us,
        t3_us, rtt_us, offset_us
    );
}

/* true means that the previous clock history was discarded. */
static bool update_sensor_clock(
    uint8_t node_id,
    uint32_t ticks,
    int64_t node_us
)
{
    sensor_clock_state_t *state = &sensor_clocks[node_id];
    bool reset = false;

    if (state->count > 0) {
        unsigned last = state->count - 1;
        int64_t elapsed = node_us - state->node_us[last];
        uint32_t tick_step = ticks - state->ticks[last];

        if (elapsed < 0 ||
            elapsed > SENSOR_CLOCK_MAX_GAP_US ||
            (elapsed >= SENSOR_CLOCK_INTERVAL_US &&
             (tick_step == 0 || tick_step >= 0x80000000u))) {
            memset(state, 0, sizeof(*state));
            memset(&sync_states[node_id], 0, sizeof(sync_states[node_id]));
            reset = true;
            node_runtime[node_id].clock_resets++;
            ESP_LOGW(
                TAG,
                "SENSOR_CLOCK_RESET,node=%u,elapsed_us=%" PRId64
                ",tick_step=%" PRIu32,
                (unsigned)node_id, elapsed, tick_step
            );
        } else if (elapsed < SENSOR_CLOCK_INTERVAL_US) {
            return false;
        }
    }

    if (state->count == SENSOR_CLOCK_HISTORY_SIZE) {
        memmove(state->ticks, state->ticks + 1,
                (SENSOR_CLOCK_HISTORY_SIZE - 1) * sizeof(state->ticks[0]));
        memmove(state->node_us, state->node_us + 1,
                (SENSOR_CLOCK_HISTORY_SIZE - 1) * sizeof(state->node_us[0]));
        state->count--;
    }

    unsigned index = state->count++;
    state->ticks[index] = ticks;
    state->node_us[index] = node_us;
    state->valid = false;

    int64_t span_us = node_us - state->node_us[0];
    if (state->count < SENSOR_CLOCK_MIN_POINTS ||
        span_us < SENSOR_CLOCK_MIN_SPAN_US) {
        return reset;
    }

    double x_mean = 0.0;
    double y_mean = 0.0;

    for (unsigned i = 0; i < state->count; i++) {
        x_mean += (double)(uint32_t)(state->ticks[i] - state->ticks[0]);
        y_mean += (double)(state->node_us[i] - state->node_us[0]);
    }
    x_mean /= state->count;
    y_mean /= state->count;

    double sxx = 0.0;
    double sxy = 0.0;

    for (unsigned i = 0; i < state->count; i++) {
        double x =
            (double)(uint32_t)(state->ticks[i] - state->ticks[0]) - x_mean;
        double y =
            (double)(state->node_us[i] - state->node_us[0]) - y_mean;
        sxx += x * x;
        sxy += x * y;
    }

    if (sxx <= 0.0) {
        node_runtime[node_id].clock_fit_rejections++;
        return reset;
    }

    double us_per_tick = sxy / sxx;
    double intercept_us = y_mean - us_per_tick * x_mean;
    double max_residual_us = 0.0;

    for (unsigned i = 0; i < state->count; i++) {
        double x = (double)(uint32_t)(state->ticks[i] - state->ticks[0]);
        double y = (double)(state->node_us[i] - state->node_us[0]);
        double error = y - (intercept_us + us_per_tick * x);
        double absolute_error = error < 0.0 ? -error : error;
        if (absolute_error > max_residual_us) {
            max_residual_us = absolute_error;
        }
    }

    state->max_residual_us = max_residual_us;

    /* Diagnostic limits, not a guarantee of synchronization accuracy. */
    if (!(us_per_tick >= 10.0 && us_per_tick <= 40.0) ||
        max_residual_us > SENSOR_CLOCK_MAX_RESIDUAL_US) {
        node_runtime[node_id].clock_fit_rejections++;
        ESP_LOGD(
            TAG,
            "SENSOR_CLOCK_REJECT,node=%u,tick_us=%.6f,max_residual_us=%.1f",
            (unsigned)node_id, us_per_tick, max_residual_us
        );
        return reset;
    }

    state->us_per_tick = us_per_tick;
    state->max_residual_us = max_residual_us;
    state->valid = true;

    ESP_LOGD(
        TAG,
        "SENSOR_CLOCK_ESTIMATE,node=%u,anchors=%u"
        ",span_us=%" PRId64 ",tick_us=%.6f,max_residual_us=%.1f",
        (unsigned)node_id, (unsigned)state->count,
        span_us, us_per_tick, max_residual_us
    );

    return reset;
}

static int64_t convert_sensor_ticks_to_gateway_us(
    uint8_t node_id,
    uint32_t sample_ticks,
    uint32_t anchor_ticks,
    int64_t anchor_node_us,
    int64_t node_gateway_offset_us
)
{
    if (node_id == 0 || node_id > MAX_NODE_ID ||
        !sensor_clocks[node_id].valid) {
        return -1;
    }

    uint32_t raw_delta = sample_ticks - anchor_ticks;
    int64_t delta_ticks = (raw_delta & 0x80000000u)
        ? (int64_t)raw_delta - 4294967296LL
        : (int64_t)raw_delta;

    double delta_us =
        (double)delta_ticks * sensor_clocks[node_id].us_per_tick;
    int64_t rounded_delta_us =
        (int64_t)(delta_us >= 0.0 ? delta_us + 0.5 : delta_us - 0.5);

    return anchor_node_us + rounded_delta_us - node_gateway_offset_us;
}

/* Only the RX worker owns these states. Keep diagnostics/identity, but never
 * join sample fragments, reorder entries or clock fits across node boots. */
static void reset_node_session(uint8_t node_id)
{
    node_runtime_t *node = &node_runtime[node_id];
    if (sample_assembly_is_partial(&node->sample)) {
        node->partial_samples_discarded++;
    }
    reset_sample_assembly(&node->sample);
    node->have_last_packet_seq = false;
    node->last_packet_seq = 0;
    node->have_last_heartbeat_seq = false;
    node->restart_candidate = false;
    node->last_time_check_us = 0;
    node->last_anchor_log_us = 0;
    node->last_sample_time_log_us = 0;
    node->restarts_total++;
    memset(&rx_reorder[node_id], 0, sizeof(rx_reorder[node_id]));
    memset(&sync_states[node_id], 0, sizeof(sync_states[node_id]));
    memset(&sensor_clocks[node_id], 0, sizeof(sensor_clocks[node_id]));
    ESP_LOGW(TAG, "NODE_RESTART,node=%u,restarts_total=%" PRIu32,
             (unsigned)node_id, node->restarts_total);
}

static void process_heartbeat(
    const heartbeat_v2_packet_t *packet,
    int64_t rx_time_us
)
{
    const uint8_t node_id = packet->node_id;
    if (node_id == 0 || node_id > MAX_NODE_ID) {
        return;
    }

    node_runtime_t *node = &node_runtime[node_id];
    node->seen = true;
    if (rx_time_us > node->last_rx_us) {
        node->last_rx_us = rx_time_us;
    }
    node->heartbeats++;
    /* Not reset per health window: the latest heartbeat tells which firmware runs. */
    node->firmware_build = packet->firmware_build;
    node->gyro_fs_dps = packet->gyro_fs_dps;
    node->accel_fs_g = packet->accel_fs_g;

    if (node->have_last_heartbeat_seq) {
        const uint32_t step = packet->sequence - node->last_heartbeat_seq;
        if (step == 0 || step >= 0x80000000u) {
            /* A reboot rolls back BOTH sequence and node uptime. Require two
             * advancing heartbeats below the previous uptime so one delayed
             * heartbeat cannot reset a healthy stream. A sequence wrap with
             * increasing uptime is ordinary forward progress. */
            if (step != 0 && packet->tx_time_us >= 0 &&
                node->last_heartbeat_tx_us > packet->tx_time_us &&
                node->last_heartbeat_tx_us - packet->tx_time_us >
                    NODE_RESTART_CLOCK_BACKSTEP_US) {
                uint32_t candidate_step =
                    packet->sequence - node->restart_candidate_seq;
                if (node->restart_candidate && candidate_step > 0 &&
                    candidate_step < 0x80000000u &&
                    packet->tx_time_us > node->restart_candidate_tx_us) {
                    reset_node_session(node_id);
                } else {
                    node->restart_candidate = true;
                    node->restart_candidate_seq = packet->sequence;
                    node->restart_candidate_tx_us = packet->tx_time_us;
                    return;
                }
            } else {
                return;
            }
        } else {
            node->restart_candidate = false;
        }
    }

    if (node->have_last_heartbeat_seq) {
        const uint32_t expected = node->last_heartbeat_seq + 1;
        if (packet->sequence != expected) {
            node->heartbeat_gap_events++;
        }
    }

    node->last_heartbeat_seq = packet->sequence;
    node->last_heartbeat_tx_us = packet->tx_time_us;
    node->have_last_heartbeat_seq = true;
}

static void discard_partial_sample(node_runtime_t *node)
{
    if (sample_assembly_is_partial(&node->sample)) {
        node->partial_samples_discarded++;
    }

    reset_sample_assembly(&node->sample);
}

static void process_imu_data(
    const imu_data_packet_t *packet,
    int64_t rx_time_us
)
{
    uint8_t node_id = packet->node_id;
    if (node_id == 0 || node_id > MAX_NODE_ID) {
        return;
    }

    node_runtime_t *node = &node_runtime[node_id];
    sample_assembly_t *sample = &node->sample;

    const uint32_t anchor_ticks = packet->sensor_anchor_ticks;
    const int64_t anchor_node_us = packet->sensor_anchor_node_us;
    const bool anchor_valid =
        packet->sensor_anchor_valid != 0 && anchor_node_us >= 0;

    if (anchor_valid &&
        update_sensor_clock(node_id, anchor_ticks, anchor_node_us)) {
        discard_partial_sample(node);
    }

    const sync_state_t *sync = &sync_states[node_id];
    const bool sample_time_valid =
        sync->valid && anchor_valid && sensor_clocks[node_id].valid;

    node->seen = true;
    if (rx_time_us > node->last_rx_us) {
        node->last_rx_us = rx_time_us;
    }
    node->data_packets++;
    node->words += packet->word_count;

    if (anchor_valid && sync->valid &&
        (node->last_anchor_log_us == 0 ||
         rx_time_us - node->last_anchor_log_us >= DEBUG_TRACE_INTERVAL_US)) {
        ESP_LOGD(
            TAG,
            "SENSOR_ANCHOR,node=%u,sensor_ticks=%" PRIu32
            ",node_us=%" PRId64 ",gateway_us=%" PRId64,
            (unsigned)node_id, anchor_ticks, anchor_node_us,
            anchor_node_us - sync->selected_offset_us
        );
        node->last_anchor_log_us = rx_time_us;
    }

    if (sync->valid &&
        rx_time_us - node->last_time_check_us >= DEBUG_TRACE_INTERVAL_US) {
        int64_t gw_tx_est_us =
            packet->tx_time_us - sync->selected_offset_us;
        ESP_LOGD(
            TAG,
            "TIME_CHECK,node=%u,seq=%" PRIu32
            ",node_tx_us=%" PRId64 ",offset_us=%" PRId64
            ",gw_tx_est_us=%" PRId64 ",gw_rx_us=%" PRId64
            ",rx_minus_tx_est_us=%" PRId64,
            (unsigned)node_id, packet->packet_seq,
            packet->tx_time_us, sync->selected_offset_us,
            gw_tx_est_us, rx_time_us, rx_time_us - gw_tx_est_us
        );
        node->last_time_check_us = rx_time_us;
    }

    if (node->have_last_packet_seq) {
        const uint32_t expected = node->last_packet_seq + 1;
        if (packet->packet_seq != expected) {
            const uint32_t missing = packet->packet_seq - expected;
            node->packet_gaps++;
            if (missing < 0x80000000u) {
                node->missing_packets += missing;
            } else {
                node->sequence_non_forward_events++;
            }
            discard_partial_sample(node);
        }
    }

    node->last_packet_seq = packet->packet_seq;
    node->have_last_packet_seq = true;

    if (packet->fifo_overflow_flag > 0) {
        node->overflow_packets++;
    }

    for (uint8_t i = 0; i < packet->word_count; i++) {
        const fifo_event_t *event = &packet->events[i];

        if (event->tag == FIFO_TAG_GYRO) {
            node->gyro_events++;
            sample->gyro_x = event->x;
            sample->gyro_y = event->y;
            sample->gyro_z = event->z;
            sample->have_gyro = true;
        } else if (event->tag == FIFO_TAG_ACCEL) {
            node->accel_events++;
            sample->accel_x = event->x;
            sample->accel_y = event->y;
            sample->accel_z = event->z;
            sample->have_accel = true;
        } else if (event->tag == FIFO_TAG_TIMESTAMP) {
            node->timestamp_events++;
            sample->timestamp_ticks = event->timestamp_ticks;
            sample->have_timestamp = true;
        } else {
            node->unknown_events++;
        }

        if (sample->have_gyro &&
            sample->have_accel &&
            sample->have_timestamp) {
            int64_t sample_gateway_us = -1;

            if (sample_time_valid) {
                sample_gateway_us = convert_sensor_ticks_to_gateway_us(
                    node_id,
                    sample->timestamp_ticks,
                    anchor_ticks,
                    anchor_node_us,
                    sync->selected_offset_us
                );
            }

            if (sample_time_valid &&
                (node->last_sample_time_log_us == 0 ||
                 rx_time_us - node->last_sample_time_log_us >= DEBUG_TRACE_INTERVAL_US)) {
                ESP_LOGD(
                    TAG,
                    "SAMPLE_TIME_CHECK,node=%u"
                    ",sample_ticks=%" PRIu32 ",anchor_ticks=%" PRIu32
                    ",anchor_gateway_us=%" PRId64
                    ",sample_gateway_us=%" PRId64 ",tick_us=%.6f",
                    (unsigned)node_id,
                    sample->timestamp_ticks, anchor_ticks,
                    anchor_node_us - sync->selected_offset_us,
                    sample_gateway_us, sensor_clocks[node_id].us_per_tick
                );
                node->last_sample_time_log_us = rx_time_us;
            }
            #if ENABLE_DATA_CSV_PRINT
            const data_print_item_t row = {
                .node_id = node_id,
                .packet_seq = packet->packet_seq,
                .packet_tx_us = packet->tx_time_us,
                .gateway_rx_us = rx_time_us,
                .sensor_ticks = sample->timestamp_ticks,
                .sensor_gateway_us = sample_gateway_us,
                .gyro_x = sample->gyro_x,
                .gyro_y = sample->gyro_y,
                .gyro_z = sample->gyro_z,
                .accel_x = sample->accel_x,
                .accel_y = sample->accel_y,
                .accel_z = sample->accel_z
            };

            if (data_print_queue == NULL ||
                xQueueSend(data_print_queue, &row, 0) != pdTRUE) {
                data_print_drops_total++;
            } else {
                const UBaseType_t queue_depth =
                    uxQueueMessagesWaiting(data_print_queue);
                if (queue_depth > data_print_queue_high_water) {
                    data_print_queue_high_water = queue_depth;
                }
            }
            #endif

            node->samples++;
            reset_sample_assembly(sample);
        }
    }
}

static buffered_imu_packet_t *find_buffered_packet(
    uint8_t node_id,
    uint32_t packet_seq
)
{
    rx_reorder_state_t *state = &rx_reorder[node_id];
    for (size_t i = 0; i < RX_REORDER_SLOTS; i++) {
        if (state->packets[i].valid &&
            state->packets[i].packet.packet_seq == packet_seq) {
            return &state->packets[i];
        }
    }
    return NULL;
}

static bool queue_retransmit_request(
    uint8_t node_id,
    uint32_t first_packet_seq,
    uint8_t packet_count
)
{
    if (packet_count == 0) {
        return false;
    }

    retransmit_request_packet_t request = {
        .magic = ESPNOW_RETX_REQ_MAGIC,
        .node_id = node_id,
        .first_packet_seq = first_packet_seq,
        .packet_count = packet_count
    };

    if (xQueueSend(retransmit_request_queue, &request, 0) != pdTRUE) {
        return false;
    }

    node_runtime[node_id].retransmit_requests++;
    return true;
}

static bool store_buffered_packet(
    uint8_t node_id,
    const imu_data_packet_t *packet,
    int64_t rx_time_us
)
{
    rx_reorder_state_t *state = &rx_reorder[node_id];
    if (find_buffered_packet(node_id, packet->packet_seq) != NULL) {
        return true;
    }

    for (size_t i = 0; i < RX_REORDER_SLOTS; i++) {
        buffered_imu_packet_t *slot = &state->packets[i];
        if (!slot->valid) {
            const uint32_t requested_delta =
                packet->packet_seq - state->gap_sequence;
            *slot = (buffered_imu_packet_t) {
                .valid = true,
                .retransmit_requested =
                    state->gap_active &&
                    requested_delta < state->requested_count,
                .rx_time_us = rx_time_us,
                .packet = *packet
            };
            return true;
        }
    }

    return false;
}

static bool find_next_buffered_packet(
    uint8_t node_id,
    uint32_t expected_seq,
    buffered_imu_packet_t **packet_out,
    uint32_t *distance_out
)
{
    rx_reorder_state_t *state = &rx_reorder[node_id];
    buffered_imu_packet_t *best_packet = NULL;
    uint32_t best_distance = UINT32_MAX;

    for (size_t i = 0; i < RX_REORDER_SLOTS; i++) {
        buffered_imu_packet_t *packet = &state->packets[i];
        if (!packet->valid) {
            continue;
        }

        uint32_t distance = packet->packet.packet_seq - expected_seq;
        if (distance > 0 && distance < 0x80000000u &&
            distance < best_distance) {
            best_packet = packet;
            best_distance = distance;
        }
    }

    if (best_packet == NULL) {
        return false;
    }

    *packet_out = best_packet;
    *distance_out = best_distance;
    return true;
}

static void request_gap_if_needed(uint8_t node_id, int64_t now_us)
{
    node_runtime_t *node = &node_runtime[node_id];
    rx_reorder_state_t *state = &rx_reorder[node_id];
    if (!node->have_last_packet_seq) {
        state->gap_active = false;
        return;
    }

    const uint32_t expected_seq = node->last_packet_seq + 1;
    buffered_imu_packet_t *next_packet = NULL;
    uint32_t gap_size = 0;
    if (!find_next_buffered_packet(
            node_id, expected_seq, &next_packet, &gap_size
        )) {
        state->gap_active = false;
        state->requested_count = 0;
        state->request_attempts = 0;
        return;
    }
    (void)next_packet;

    const uint8_t target_count = (uint8_t)(
        gap_size > ESPNOW_RETX_CACHE_SIZE
            ? ESPNOW_RETX_CACHE_SIZE
            : gap_size
    );

    if (!state->gap_active || state->gap_sequence != expected_seq) {
        state->gap_active = true;
        state->gap_sequence = expected_seq;
        state->requested_count = 0;
        state->request_attempts = 0;
        state->gap_started_us = now_us;
        state->last_request_us = now_us - RETX_RETRY_INTERVAL_US;
    }

    if (target_count > state->requested_count &&
        state->request_attempts < RETX_MAX_ATTEMPTS &&
        now_us - state->last_request_us >= RETX_RETRY_INTERVAL_US) {
        const uint8_t extension_count =
            target_count - state->requested_count;
        const uint32_t extension_start =
            state->gap_sequence + state->requested_count;
        if (queue_retransmit_request(
                node_id, extension_start, extension_count
            )) {
            state->requested_count = target_count;
            state->request_attempts++;
        }
        state->last_request_us = now_us;
    }
}

static void drain_reordered_packets(uint8_t node_id)
{
    node_runtime_t *node = &node_runtime[node_id];
    rx_reorder_state_t *state = &rx_reorder[node_id];

    while (node->have_last_packet_seq) {
        const uint32_t expected_seq = node->last_packet_seq + 1;
        buffered_imu_packet_t *slot =
            find_buffered_packet(node_id, expected_seq);
        if (slot == NULL) {
            break;
        }

        buffered_imu_packet_t packet = *slot;
        slot->valid = false;
        state->gap_active = false;
        process_imu_data(&packet.packet, packet.rx_time_us);
        if (packet.retransmit_requested) {
            node->retransmit_packets_recovered++;
        }
    }

    request_gap_if_needed(node_id, esp_timer_get_time());
}

static void queue_or_process_imu_data(
    const imu_data_packet_t *packet,
    int64_t rx_time_us
)
{
    const uint8_t node_id = packet->node_id;
    node_runtime_t *node = &node_runtime[node_id];

    if (!node->have_last_packet_seq) {
        process_imu_data(packet, rx_time_us);
        drain_reordered_packets(node_id);
        return;
    }

    const uint32_t expected_seq = node->last_packet_seq + 1;
    const uint32_t distance = packet->packet_seq - expected_seq;
    if (distance == 0) {
        const rx_reorder_state_t *state = &rx_reorder[node_id];
        const uint32_t requested_delta =
            packet->packet_seq - state->gap_sequence;
        const bool was_requested =
            state->gap_active && requested_delta < state->requested_count;
        process_imu_data(packet, rx_time_us);
        if (was_requested) {
            node->retransmit_packets_recovered++;
        }
        drain_reordered_packets(node_id);
        return;
    }

    if (distance < 0x80000000u) {
        if (store_buffered_packet(node_id, packet, rx_time_us)) {
            /* Recovery deadlines run from processing time, not a queued
             * packet's possibly old radio-arrival timestamp. */
            request_gap_if_needed(node_id, esp_timer_get_time());
        } else {
            /* A full reorder buffer cannot retain more successors while
             * waiting for a gap. Advance through the oldest retained packet
             * and count that gap, rather than silently dropping every new
             * packet and remaining permanently behind the sender's cache. */
            buffered_imu_packet_t *oldest = NULL;
            uint32_t oldest_distance = 0;
            if (find_next_buffered_packet(
                    node_id, expected_seq, &oldest, &oldest_distance)) {
                buffered_imu_packet_t saved = *oldest;
                oldest->valid = false;
                rx_reorder[node_id].gap_active = false;
                node->reorder_full_events++;
                process_imu_data(&saved.packet, saved.rx_time_us);
                drain_reordered_packets(node_id);
                queue_or_process_imu_data(packet, rx_time_us);
            }
        }
        return;
    }

    /* The packet is a duplicate or arrived after its recovery deadline. */
    node->late_packets_dropped++;
}

static void service_retransmit_timeouts(int64_t now_us)
{
    for (uint8_t node_id = 1; node_id <= MAX_NODE_ID; node_id++) {
        node_runtime_t *node = &node_runtime[node_id];
        rx_reorder_state_t *state = &rx_reorder[node_id];
        if (!state->gap_active || !node->have_last_packet_seq) {
            continue;
        }

        request_gap_if_needed(node_id, now_us);

        if (now_us - state->last_request_us >= RETX_RETRY_INTERVAL_US &&
            state->request_attempts < RETX_MAX_ATTEMPTS &&
            state->requested_count > 0) {
            if (queue_retransmit_request(
                    node_id,
                    state->gap_sequence,
                    state->requested_count
                )) {
                state->request_attempts++;
            }
            state->last_request_us = now_us;
        }

        if (now_us - state->gap_started_us < RETX_GIVEUP_AFTER_US) {
            continue;
        }

        buffered_imu_packet_t *next_packet = NULL;
        uint32_t distance = 0;
        if (!find_next_buffered_packet(
                node_id,
                node->last_packet_seq + 1,
                &next_packet,
                &distance
            )) {
            state->gap_active = false;
            continue;
        }
        (void)distance;

        buffered_imu_packet_t packet = *next_packet;
        next_packet->valid = false;
        state->gap_active = false;
        process_imu_data(&packet.packet, packet.rx_time_us);
        drain_reordered_packets(node_id);
    }
}

static void print_health_summary(int64_t now_us, int64_t window_us)
{
    gateway_diagnostics_t diagnostics;
    portENTER_CRITICAL(&gateway_diagnostics_lock);
    diagnostics = gateway_diagnostics;
    portEXIT_CRITICAL(&gateway_diagnostics_lock);

    const UBaseType_t queue_depth =
        rx_queue != NULL ? uxQueueMessagesWaiting(rx_queue) : 0;
    const UBaseType_t data_print_depth =
        data_print_queue != NULL
            ? uxQueueMessagesWaiting(data_print_queue)
            : 0;
    ESP_LOGI(
        TAG,
        "GATEWAY_HEALTH,uptime_ms=%" PRId64 ",window_ms=%" PRId64
        ",rx_queue_depth=%u,rx_queue_high_water=%u"
        ",data_queue_depth=%u,data_queue_high_water=%u"
        ",data_print_drops_total=%" PRIu32
        ",rx_queue_drops_total=%" PRIu32
        ",rx_empty_total=%" PRIu32 ",rx_bad_length_total=%" PRIu32
        ",rx_bad_magic_total=%" PRIu32 ",rx_bad_node_total=%" PRIu32
        ",rx_bad_word_count_total=%" PRIu32
        ",sync_request_api_ok_total=%" PRIu32
        ",sync_request_api_fail_total=%" PRIu32
        ",retx_request_api_ok_total=%" PRIu32
        ",retx_request_api_fail_total=%" PRIu32
        ",pc_sync_requests_total=%" PRIu32
        ",pc_sync_invalid_lines_total=%" PRIu32
        ",pc_sync_responses_total=%" PRIu32
        ",pc_sync_tx_timeouts_total=%" PRIu32
        ",data_output_errors_total=%" PRIu32,
        now_us / 1000,
        window_us / 1000,
        (unsigned)queue_depth,
        (unsigned)diagnostics.queue_high_water,
        (unsigned)data_print_depth,
        (unsigned)data_print_queue_high_water,
        data_print_drops_total,
        diagnostics.queue_drops,
        diagnostics.empty_payloads,
        diagnostics.invalid_lengths,
        diagnostics.invalid_magic,
        diagnostics.invalid_node_ids,
        diagnostics.invalid_word_counts,
        diagnostics.sync_request_api_ok,
        diagnostics.sync_request_api_fail,
        diagnostics.retransmit_request_api_ok,
        diagnostics.retransmit_request_api_fail,
        diagnostics.pc_sync_requests,
        diagnostics.pc_sync_invalid_lines,
        diagnostics.pc_sync_responses,
        diagnostics.pc_sync_tx_timeouts,
        diagnostics.data_output_errors
    );

    for (uint8_t node_id = 1; node_id <= MAX_NODE_ID; node_id++) {
        node_runtime_t *node = &node_runtime[node_id];
        if (!node->seen) {
            continue;
        }

        const int64_t rx_age_us = now_us - node->last_rx_us;
        const char *link_state =
            rx_age_us <= NODE_STALE_TIMEOUT_US ? "online" : "stale";
        const sync_state_t *sync = &sync_states[node_id];
        const sensor_clock_state_t *sensor_clock = &sensor_clocks[node_id];
        const node_identity_t *identity = &node_identities[node_id];

        ESP_LOGI(
            TAG,
            "NODE_HEALTH,node=%u,link=%s,window_ms=%" PRId64
            ",rx_age_ms=%" PRId64
            ",heartbeat_rx=%" PRIu32 ",heartbeat_gap_events=%" PRIu32
            ",sync_responses=%" PRIu32 ",sync_invalid=%" PRIu32
            ",imu_packets=%" PRIu32
            ",samples=%" PRIu32 ",words=%" PRIu32
            ",gyro=%" PRIu32 ",accel=%" PRIu32
            ",timestamp=%" PRIu32 ",unknown_tags=%" PRIu32
            ",packet_gap_events=%" PRIu32 ",missing_packets=%" PRIu32
            ",sequence_non_forward_events=%" PRIu32
            ",partial_samples_discarded=%" PRIu32
            ",retx_requests=%" PRIu32
            ",retx_recovered=%" PRIu32
            ",late_packets_dropped=%" PRIu32
            ",reorder_full_events=%" PRIu32
            ",overflow_packets=%" PRIu32 ",clock_resets=%" PRIu32
            ",clock_fit_rejects=%" PRIu32
            ",restarts_total=%" PRIu32
            ",sync_valid=%u,offset_us=%" PRId64 ",best_rtt_us=%" PRId64
            ",sensor_clock_valid=%u,tick_us=%.6f,clock_residual_us=%.1f"
            ",mac=%02X:%02X:%02X:%02X:%02X:%02X,rssi=%d"
            ",id_conflicts_total=%" PRIu32
            ",conflicting_mac=%02X:%02X:%02X:%02X:%02X:%02X"
            ",fw_build=%u,gyro_fs_dps=%u,accel_fs_g=%u",
            (unsigned)node_id, link_state, window_us / 1000, rx_age_us / 1000,
            node->heartbeats, node->heartbeat_gap_events,
            node->sync_responses, node->invalid_sync_responses,
            node->data_packets,
            node->samples, node->words,
            node->gyro_events, node->accel_events,
            node->timestamp_events, node->unknown_events,
            node->packet_gaps, node->missing_packets,
            node->sequence_non_forward_events,
            node->partial_samples_discarded,
            node->retransmit_requests,
            node->retransmit_packets_recovered,
            node->late_packets_dropped,
            node->reorder_full_events,
            node->overflow_packets, node->clock_resets,
            node->clock_fit_rejections,
            node->restarts_total,
            sync->valid ? 1U : 0U,
            sync->selected_offset_us, sync->selected_rtt_us,
            sensor_clock->valid ? 1U : 0U,
            sensor_clock->us_per_tick, sensor_clock->max_residual_us,
            identity->mac[0], identity->mac[1], identity->mac[2],
            identity->mac[3], identity->mac[4], identity->mac[5],
            (int)identity->rssi, identity->conflicts,
            identity->conflicting_mac[0], identity->conflicting_mac[1],
            identity->conflicting_mac[2], identity->conflicting_mac[3],
            identity->conflicting_mac[4], identity->conflicting_mac[5],
            (unsigned)node->firmware_build, (unsigned)node->gyro_fs_dps,
            (unsigned)node->accel_fs_g
        );

        node->heartbeats = 0;
        node->heartbeat_gap_events = 0;
        node->sync_responses = 0;
        node->invalid_sync_responses = 0;
        node->data_packets = 0;
        node->samples = 0;
        node->words = 0;
        node->gyro_events = 0;
        node->accel_events = 0;
        node->timestamp_events = 0;
        node->unknown_events = 0;
        node->packet_gaps = 0;
        node->missing_packets = 0;
        node->sequence_non_forward_events = 0;
        node->partial_samples_discarded = 0;
        node->retransmit_requests = 0;
        node->retransmit_packets_recovered = 0;
        node->late_packets_dropped = 0;
        node->reorder_full_events = 0;
        node->overflow_packets = 0;
        node->clock_resets = 0;
        node->clock_fit_rejections = 0;
    }
}
#if defined(CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG)
#define CONSOLE_TRANSPORT "USB_SERIAL_JTAG"
#define CONSOLE_BAUDRATE_LABEL "n/a"
#else
#define PC_SYNC_UART UART_NUM_0
#define CONSOLE_TRANSPORT "UART0"
#define STRINGIFY_INNER(value) #value
#define STRINGIFY(value) STRINGIFY_INNER(value)
#define CONSOLE_BAUDRATE_LABEL STRINGIFY(CONFIG_ESP_CONSOLE_UART_BAUDRATE)
#endif

static bool parse_pc_sync_request(
    const char *line,
    uint32_t *sequence
)
{
    const char prefix[] = "PC_SYNC_REQ,";
    const size_t prefix_len = sizeof(prefix) - 1;

    if (strncmp(line, prefix, prefix_len) != 0) {
        return false;
    }

    const char *p = line + prefix_len;

    if (*p == '\0') {
        return false;
    }

    uint32_t value = 0;

    for (; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') {
            return false;
        }

        uint32_t digit = (uint32_t)(*p - '0');

        if (value > (UINT32_MAX - digit) / 10u) {
            return false;
        }

        value = value * 10u + digit;
    }

    *sequence = value;
    return true;
}

static void init_pc_sync_console(void)
{
    fflush(stdout);

#if !defined(CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG)
    if (!uart_is_driver_installed(PC_SYNC_UART)) {
        ESP_ERROR_CHECK(
            uart_driver_install(
                PC_SYNC_UART,
                2048,
                8192,
                0,
                NULL,
                0
            )
        );
    }

    ESP_ERROR_CHECK(
        uart_set_baudrate(
            PC_SYNC_UART,
            CONFIG_ESP_CONSOLE_UART_BAUDRATE
        )
    );

    ESP_ERROR_CHECK(
        uart_set_rx_timeout(PC_SYNC_UART, 2)
    );

    uart_vfs_dev_use_driver(PC_SYNC_UART);
#else
    setvbuf(stdin, NULL, _IONBF, 0);
#endif
}

static int read_pc_sync_char(void)
{
#if defined(CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG)
    int ch = fgetc(stdin);
    if (ch == EOF) {
        clearerr(stdin);
    }
    return ch;
#else
    uint8_t ch;
    int received = uart_read_bytes(
        PC_SYNC_UART,
        &ch,
        1,
        portMAX_DELAY
    );

    return received == 1 ? (int)ch : EOF;
#endif
}

static esp_err_t wait_for_pc_sync_response_tx(void)
{
    if (fflush(stdout) != 0) {
        return ESP_FAIL;
    }

#if defined(CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG)
    return ESP_OK;
#else
    return uart_wait_tx_done(
        PC_SYNC_UART,
        pdMS_TO_TICKS(100)
    );
#endif
}

static void pc_sync_task(void *arg)
{
    (void)arg;

    char line[64];
    size_t used = 0;
    bool discard = false;

    while (true) {
        int input_char = read_pc_sync_char();
        if (input_char == EOF) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        uint8_t ch = (uint8_t)input_char;

        if (ch == '\r') {
            continue;
        }

        if (ch != '\n') {
            if (!discard) {
                if (ch >= 32 &&
                    ch <= 126 &&
                    used < sizeof(line) - 1) {
                    line[used++] = (char)ch;
                } else {
                    discard = true;
                }
            }

            continue;
        }

        /* 요청 한 줄을 모두 읽은 Gateway 시각 */
        const int64_t gateway_rx_us =
            esp_timer_get_time();

        line[used] = '\0';

        uint32_t sequence = 0;

        bool valid =
            !discard &&
            parse_pc_sync_request(line, &sequence);

        used = 0;
        discard = false;

        if (!valid) {
            gateway_diagnostics_increment(
                &gateway_diagnostics.pc_sync_invalid_lines
            );
            continue;
        }

        gateway_diagnostics_increment(
            &gateway_diagnostics.pc_sync_requests
        );

        /* 일반 DATA/로그 출력과 응답이 섞이지 않도록 잠금 */
        flockfile(stdout);

        esp_err_t err = wait_for_pc_sync_response_tx();

        if (err == ESP_OK) {
            /* 응답 출력을 시작하기 직전의 Gateway 시각 */
            const int64_t gateway_tx_us =
                esp_timer_get_time();

            printf(
                "PC_SYNC_RESP,%" PRIu32
                ",%" PRId64
                ",%" PRId64 "\n",
                sequence,
                gateway_rx_us,
                gateway_tx_us
            );

            fflush(stdout);
            gateway_diagnostics_increment(
                &gateway_diagnostics.pc_sync_responses
            );
        } else {
            gateway_diagnostics_increment(
                &gateway_diagnostics.pc_sync_tx_timeouts
            );
        }

        funlockfile(stdout);
    }
}

void app_main(void)
{
    init_pc_sync_console();

    if (xTaskCreate(
            pc_sync_task,
            "pc_sync",
            4096,
            NULL,
            5,
            NULL
        ) != pdPASS) {
        ESP_LOGE(TAG, "PC sync task creation failed");
        return;
    }

    ESP_LOGI(TAG, "PC_SYNC_READY");

    rx_queue = xQueueCreate(RX_QUEUE_LENGTH, sizeof(rx_item_t));
    if (rx_queue == NULL) {
        ESP_LOGE(TAG, "RX queue creation failed");
        return;
    }

    retransmit_request_queue = xQueueCreate(
        RETX_REQUEST_QUEUE_LENGTH,
        sizeof(retransmit_request_packet_t)
    );
    gateway_send_done_queue = xQueueCreate(1, sizeof(gateway_send_result_t));
    if (retransmit_request_queue == NULL ||
        gateway_send_done_queue == NULL) {
        ESP_LOGE(TAG, "Retransmit or send-result queue creation failed");
        return;
    }

#if ENABLE_DATA_CSV_PRINT
    data_print_queue = xQueueCreate(
        DATA_PRINT_QUEUE_LENGTH,
        sizeof(data_print_item_t)
    );
    if (data_print_queue == NULL) {
        ESP_LOGE(TAG, "DATA output queue creation failed");
        return;
    }

    if (xTaskCreatePinnedToCore(
            data_print_task,
            "data_print",
            4096,
            NULL,
            3,
            NULL,
            DATA_OUTPUT_CORE
        ) != pdPASS) {
        ESP_LOGE(TAG, "DATA output task creation failed");
        return;
    }
#endif

    ESP_LOGI(
        TAG,
        "GATEWAY_START,channel=%u,console=%s,baud=%s,rx_queue_capacity=%u"
        ",data_queue_capacity=%u,retx_cache=%u,reorder_slots=%u"
        ",retx_deadline_ms=%" PRId64 ",phy_mbps=%u,csv=%u"
        ",rx_worker_priority=%u,data_output_core=%d",
        (unsigned)ESPNOW_CHANNEL,
        CONSOLE_TRANSPORT,
        CONSOLE_BAUDRATE_LABEL,
        (unsigned)RX_QUEUE_LENGTH,
        (unsigned)DATA_PRINT_QUEUE_CAPACITY,
        (unsigned)ESPNOW_RETX_CACHE_SIZE,
        (unsigned)RX_REORDER_SLOTS,
        (int64_t)(RETX_GIVEUP_AFTER_US / 1000),
        (unsigned)ESPNOW_PHY_RATE_MBPS,
        (unsigned)ENABLE_DATA_CSV_PRINT,
        (unsigned)RX_WORKER_PRIORITY,
        (int)DATA_OUTPUT_CORE
    );

    init_wifi();
    ESP_ERROR_CHECK(esp_now_init());

    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, broadcast_mac, sizeof(broadcast_mac));
    peer.channel = ESPNOW_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;

    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(espnow_configure_peer_rate(broadcast_mac));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_data_received));
    ESP_ERROR_CHECK(esp_now_register_send_cb(on_data_sent));

    if (xTaskCreate(
            sync_request_task, "sync_request", 3072,
            NULL, 5, NULL
        ) != pdPASS) {
        ESP_LOGE(TAG, "SYNC task creation failed");
        return;
    }

    ESP_LOGI(TAG, "ESP-NOW receiver ready");

    printf(
        "DATA_HEADER,node_id,packet_seq,packet_tx_us,gateway_rx_us,"
        "sensor_timestamp_ticks,sensor_gateway_us,"
        "gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z\n"
    );
    fflush(stdout);

    rx_item_t item;
    int64_t last_summary_us = esp_timer_get_time();

    /* app_main normally runs at priority 1. A permanently runnable CSV task
     * at priority 3 can otherwise starve RX and turn gaps into a RETX storm. */
    vTaskPrioritySet(NULL, RX_WORKER_PRIORITY);

    while (true) {
        if (xQueueReceive(
                rx_queue, &item, pdMS_TO_TICKS(10)
            ) == pdTRUE) {
            note_node_identity(&item);
            if (item.kind == RX_KIND_HEARTBEAT) {
                process_heartbeat(&item.heartbeat, item.rx_time_us);
            } else if (item.kind == RX_KIND_IMU_DATA) {
                queue_or_process_imu_data(&item.imu_data, item.rx_time_us);
            } else if (item.kind == RX_KIND_SYNC_RESP) {
                process_sync_response(&item.sync_response, item.rx_time_us);
            }
        }

        int64_t now_us = esp_timer_get_time();
        service_retransmit_timeouts(now_us);
        if (now_us - last_summary_us >= HEALTH_REPORT_INTERVAL_US) {
            print_health_summary(now_us, now_us - last_summary_us);
            last_summary_us = now_us;
        }
    }
}
