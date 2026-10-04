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
#include "driver/uart.h"
#include "driver/uart_vfs.h"

#define TAG "ESPNOW_GATEWAY"
#define ESPNOW_CHANNEL 1

#define HEARTBEAT_MAGIC 0x48425431UL
#define IMU_DATA_MAGIC  0x494D5531UL
#define SYNC_REQ_MAGIC  0x53525131UL
#define SYNC_RESP_MAGIC 0x53525331UL

#define MAX_FIFO_EVENTS 16
#define MAX_NODE_ID 8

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
#define ENABLE_DATA_CSV_PRINT 1

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t sequence;
    int64_t tx_time_us;
} heartbeat_packet_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t sequence;
    int64_t t0_us;
} sync_request_packet_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t sequence;
    int64_t t0_us;
    int64_t t1_us;
    int64_t t2_us;
} sync_response_packet_t;

typedef struct __attribute__((packed)) {
    uint8_t tag;
    int16_t x;
    int16_t y;
    int16_t z;
    uint32_t timestamp_ticks;
} fifo_event_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t packet_seq;
    uint8_t word_count;
    uint32_t fifo_overflow_count;
    int64_t tx_time_us;

    uint8_t sensor_anchor_valid;
    uint32_t sensor_anchor_ticks;
    int64_t sensor_anchor_node_us;

    fifo_event_t events[MAX_FIFO_EVENTS];
} imu_data_packet_t;

#define IMU_DATA_HEADER_SIZE offsetof(imu_data_packet_t, events)

_Static_assert(sizeof(heartbeat_packet_t) == 17, "Heartbeat layout mismatch");
_Static_assert(sizeof(sync_request_packet_t) == 16, "Sync request layout mismatch");
_Static_assert(sizeof(sync_response_packet_t) == 33, "Sync response layout mismatch");
_Static_assert(sizeof(fifo_event_t) == 11, "FIFO event layout mismatch");
_Static_assert(IMU_DATA_HEADER_SIZE == 35, "IMU header layout mismatch");
_Static_assert(sizeof(imu_data_packet_t) == 211, "IMU packet layout mismatch");

typedef struct {
    uint8_t kind;
    int64_t rx_time_us;
    union {
        heartbeat_packet_t heartbeat;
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
} sensor_clock_state_t;

static const uint8_t broadcast_mac[6] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff
};

static QueueHandle_t rx_queue;
static volatile uint32_t rx_queue_drop_total;

static sync_state_t sync_states[MAX_NODE_ID + 1];
static sensor_clock_state_t sensor_clocks[MAX_NODE_ID + 1];

static int64_t last_sample_time_log_us[MAX_NODE_ID + 1];
static int64_t last_anchor_log_us[MAX_NODE_ID + 1];

static uint32_t last_packet_seq[MAX_NODE_ID + 1];
static bool have_last_packet_seq[MAX_NODE_ID + 1];

static uint32_t summary_packets[MAX_NODE_ID + 1];
static uint32_t summary_words[MAX_NODE_ID + 1];
static uint32_t summary_gyro[MAX_NODE_ID + 1];
static uint32_t summary_accel[MAX_NODE_ID + 1];
static uint32_t summary_timestamp[MAX_NODE_ID + 1];
static uint32_t summary_packet_gap[MAX_NODE_ID + 1];
static uint32_t summary_fifo_overflow[MAX_NODE_ID + 1];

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
    ESP_ERROR_CHECK(
        esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE)
    );
}

static void enqueue_item(const rx_item_t *item)
{
    if (xQueueSend(rx_queue, item, 0) != pdTRUE) {
        rx_queue_drop_total++;
    }
}

static void on_data_received(
    const esp_now_recv_info_t *recv_info,
    const uint8_t *data,
    int data_len
)
{
    (void)recv_info;

    if (data == NULL || data_len <= 0) {
        return;
    }

    int64_t rx_time_us = esp_timer_get_time();
    size_t length = (size_t)data_len;

    if (length == sizeof(sync_response_packet_t)) {
        sync_response_packet_t packet;
        memcpy(&packet, data, sizeof(packet));

        if (packet.magic != SYNC_RESP_MAGIC ||
            packet.node_id == 0 || packet.node_id > MAX_NODE_ID) {
            return;
        }

        rx_item_t item = {
            .kind = RX_KIND_SYNC_RESP,
            .rx_time_us = rx_time_us
        };
        item.sync_response = packet;
        enqueue_item(&item);
        return;
    }

    if (length == sizeof(heartbeat_packet_t)) {
        heartbeat_packet_t packet;
        memcpy(&packet, data, sizeof(packet));

        if (packet.magic != HEARTBEAT_MAGIC ||
            packet.node_id == 0 || packet.node_id > MAX_NODE_ID) {
            return;
        }

        rx_item_t item = {
            .kind = RX_KIND_HEARTBEAT,
            .rx_time_us = rx_time_us
        };
        item.heartbeat = packet;
        enqueue_item(&item);
        return;
    }

    if (length < IMU_DATA_HEADER_SIZE ||
        length > sizeof(imu_data_packet_t)) {
        return;
    }

    imu_data_packet_t packet = {0};
    memcpy(&packet, data, length);

    if (packet.magic != IMU_DATA_MAGIC ||
        packet.node_id == 0 || packet.node_id > MAX_NODE_ID ||
        packet.word_count == 0 || packet.word_count > MAX_FIFO_EVENTS) {
        return;
    }

    size_t expected_length =
        IMU_DATA_HEADER_SIZE +
        (size_t)packet.word_count * sizeof(fifo_event_t);

    if (length != expected_length) {
        return;
    }

    rx_item_t item = {
        .kind = RX_KIND_IMU_DATA,
        .rx_time_us = rx_time_us
    };
    item.imu_data = packet;
    enqueue_item(&item);
}

static void sync_request_task(void *arg)
{
    (void)arg;
    uint32_t sequence = 0;

    while (true) {
        sync_request_packet_t request = {
            .magic = SYNC_REQ_MAGIC,
            .sequence = sequence++,
            .t0_us = esp_timer_get_time()
        };

        esp_err_t err = esp_now_send(
            broadcast_mac,
            (const uint8_t *)&request,
            sizeof(request)
        );

        if (err == ESP_OK) {
            ESP_LOGI(
                TAG,
                "SYNC_REQ,seq=%" PRIu32 ",t0_us=%" PRId64,
                request.sequence, request.t0_us
            );
        } else {
            ESP_LOGE(
                TAG, "SYNC_REQ send failed: %s", esp_err_to_name(err)
            );
        }

        vTaskDelay(pdMS_TO_TICKS(1000));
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
        return;
    }

    int64_t rtt_us =
        (t3_us - response->t0_us) -
        (response->t2_us - response->t1_us);

    if (rtt_us < 0) {
        return;
    }

    int64_t offset_us =
        ((response->t1_us - response->t0_us) +
         (response->t2_us - t3_us)) / 2;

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

        ESP_LOGI(
            TAG,
            "SYNC_ESTIMATE,node=%u,offset_us=%" PRId64
            ",best_rtt_us=%" PRId64,
            (unsigned)node_id,
            state->selected_offset_us, state->selected_rtt_us
        );
    }

    ESP_LOGI(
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
            ESP_LOGW(TAG, "SENSOR_CLOCK_RESET,node=%u", (unsigned)node_id);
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

    /* Diagnostic limits, not a guarantee of synchronization accuracy. */
    if (!(us_per_tick >= 10.0 && us_per_tick <= 40.0) ||
        max_residual_us > SENSOR_CLOCK_MAX_RESIDUAL_US) {
        ESP_LOGW(
            TAG,
            "SENSOR_CLOCK_REJECT,node=%u,tick_us=%.6f,max_residual_us=%.1f",
            (unsigned)node_id, us_per_tick, max_residual_us
        );
        return reset;
    }

    state->us_per_tick = us_per_tick;
    state->valid = true;

    ESP_LOGI(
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

static void process_imu_data(
    const imu_data_packet_t *packet,
    int64_t rx_time_us
)
{
    uint8_t node_id = packet->node_id;
    if (node_id == 0 || node_id > MAX_NODE_ID) {
        return;
    }

    static int64_t last_time_check_us[MAX_NODE_ID + 1];
    static bool have_gyro[MAX_NODE_ID + 1];
    static bool have_accel[MAX_NODE_ID + 1];
    static bool have_timestamp[MAX_NODE_ID + 1];
    static int16_t gyro_x[MAX_NODE_ID + 1];
    static int16_t gyro_y[MAX_NODE_ID + 1];
    static int16_t gyro_z[MAX_NODE_ID + 1];
    static int16_t accel_x[MAX_NODE_ID + 1];
    static int16_t accel_y[MAX_NODE_ID + 1];
    static int16_t accel_z[MAX_NODE_ID + 1];
    static uint32_t sensor_timestamp_ticks[MAX_NODE_ID + 1];

    const uint32_t anchor_ticks = packet->sensor_anchor_ticks;
    const int64_t anchor_node_us = packet->sensor_anchor_node_us;
    const bool anchor_valid =
        packet->sensor_anchor_valid != 0 && anchor_node_us >= 0;

    if (anchor_valid &&
        update_sensor_clock(node_id, anchor_ticks, anchor_node_us)) {
        have_gyro[node_id] = false;
        have_accel[node_id] = false;
        have_timestamp[node_id] = false;
        have_last_packet_seq[node_id] = false;
        summary_fifo_overflow[node_id] = 0;
    }

    const sync_state_t *sync = &sync_states[node_id];
    const bool sample_time_valid =
        sync->valid && anchor_valid && sensor_clocks[node_id].valid;

    if (anchor_valid && sync->valid &&
        (last_anchor_log_us[node_id] == 0 ||
         rx_time_us - last_anchor_log_us[node_id] >= 1000000LL)) {
        ESP_LOGI(
            TAG,
            "SENSOR_ANCHOR,node=%u,sensor_ticks=%" PRIu32
            ",node_us=%" PRId64 ",gateway_us=%" PRId64,
            (unsigned)node_id, anchor_ticks, anchor_node_us,
            anchor_node_us - sync->selected_offset_us
        );
        last_anchor_log_us[node_id] = rx_time_us;
    }

    if (sync->valid &&
        rx_time_us - last_time_check_us[node_id] >= 1000000LL) {
        int64_t gw_tx_est_us =
            packet->tx_time_us - sync->selected_offset_us;
        ESP_LOGI(
            TAG,
            "TIME_CHECK,node=%u,seq=%" PRIu32
            ",node_tx_us=%" PRId64 ",offset_us=%" PRId64
            ",gw_tx_est_us=%" PRId64 ",gw_rx_us=%" PRId64
            ",rx_minus_tx_est_us=%" PRId64,
            (unsigned)node_id, packet->packet_seq,
            packet->tx_time_us, sync->selected_offset_us,
            gw_tx_est_us, rx_time_us, rx_time_us - gw_tx_est_us
        );
        last_time_check_us[node_id] = rx_time_us;
    }

    summary_packets[node_id]++;
    summary_words[node_id] += packet->word_count;

    if (have_last_packet_seq[node_id]) {
        uint32_t expected = last_packet_seq[node_id] + 1;
        if (packet->packet_seq != expected) {
            if (packet->packet_seq > expected) {
                summary_packet_gap[node_id] += packet->packet_seq - expected;
            } else {
                summary_packet_gap[node_id]++;
            }
        }
    }

    last_packet_seq[node_id] = packet->packet_seq;
    have_last_packet_seq[node_id] = true;

    if (packet->fifo_overflow_count > 0) {
        summary_fifo_overflow[node_id] = packet->fifo_overflow_count;
    }

    for (uint8_t i = 0; i < packet->word_count; i++) {
        const fifo_event_t *event = &packet->events[i];

        if (event->tag == 0x01) {
            summary_gyro[node_id]++;
            gyro_x[node_id] = event->x;
            gyro_y[node_id] = event->y;
            gyro_z[node_id] = event->z;
            have_gyro[node_id] = true;
        } else if (event->tag == 0x02) {
            summary_accel[node_id]++;
            accel_x[node_id] = event->x;
            accel_y[node_id] = event->y;
            accel_z[node_id] = event->z;
            have_accel[node_id] = true;
        } else if (event->tag == 0x04) {
            summary_timestamp[node_id]++;
            sensor_timestamp_ticks[node_id] = event->timestamp_ticks;
            have_timestamp[node_id] = true;
        }

        if (have_gyro[node_id] &&
            have_accel[node_id] &&
            have_timestamp[node_id]) {
            int64_t sample_gateway_us = -1;

            if (sample_time_valid) {
                sample_gateway_us = convert_sensor_ticks_to_gateway_us(
                    node_id,
                    sensor_timestamp_ticks[node_id],
                    anchor_ticks,
                    anchor_node_us,
                    sync->selected_offset_us
                );
            }

            if (sample_time_valid &&
                (last_sample_time_log_us[node_id] == 0 ||
                 rx_time_us - last_sample_time_log_us[node_id] >= 1000000LL)) {
                ESP_LOGI(
                    TAG,
                    "SAMPLE_TIME_CHECK,node=%u"
                    ",sample_ticks=%" PRIu32 ",anchor_ticks=%" PRIu32
                    ",anchor_gateway_us=%" PRId64
                    ",sample_gateway_us=%" PRId64 ",tick_us=%.6f",
                    (unsigned)node_id,
                    sensor_timestamp_ticks[node_id], anchor_ticks,
                    anchor_node_us - sync->selected_offset_us,
                    sample_gateway_us, sensor_clocks[node_id].us_per_tick
                );
                last_sample_time_log_us[node_id] = rx_time_us;
            }
            #if ENABLE_DATA_CSV_PRINT
            printf(
                "DATA,%u,%" PRIu32 ",%" PRId64 ",%" PRId64
                ",%" PRIu32 ",%" PRId64
                ",%" PRId16 ",%" PRId16 ",%" PRId16
                ",%" PRId16 ",%" PRId16 ",%" PRId16 "\n",
                (unsigned)node_id, packet->packet_seq,
                packet->tx_time_us, rx_time_us,
                sensor_timestamp_ticks[node_id], sample_gateway_us,
                gyro_x[node_id], gyro_y[node_id], gyro_z[node_id],
                accel_x[node_id], accel_y[node_id], accel_z[node_id]
            );
            #endif

            have_gyro[node_id] = false;
            have_accel[node_id] = false;
            have_timestamp[node_id] = false;
        }
    }
    #if ENABLE_DATA_CSV_PRINT
    fflush(stdout);
    #endif
}   

static void print_data_summary(void)
{
    for (uint8_t node_id = 1; node_id <= MAX_NODE_ID; node_id++) {
        if (summary_packets[node_id] == 0) {
            continue;
        }

        ESP_LOGI(
            TAG,
            "DATA_SUMMARY node=%u"
            " packets=%" PRIu32 " words=%" PRIu32
            " gyro=%" PRIu32 " accel=%" PRIu32
            " timestamp=%" PRIu32 " packet_gap=%" PRIu32
            " fifo_overflow=%" PRIu32 " queue_drop=%" PRIu32,
            (unsigned)node_id,
            summary_packets[node_id], summary_words[node_id],
            summary_gyro[node_id], summary_accel[node_id],
            summary_timestamp[node_id], summary_packet_gap[node_id],
            summary_fifo_overflow[node_id], rx_queue_drop_total
        );

        summary_packets[node_id] = 0;
        summary_words[node_id] = 0;
        summary_gyro[node_id] = 0;
        summary_accel[node_id] = 0;
        summary_timestamp[node_id] = 0;
        summary_packet_gap[node_id] = 0;
    }
}
#define PC_SYNC_UART UART_NUM_0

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

static void init_pc_sync_uart(void)
{
    fflush(stdout);

    if (!uart_is_driver_installed(PC_SYNC_UART)) {
        ESP_ERROR_CHECK(
            uart_driver_install(
                PC_SYNC_UART,
                2048,
                0,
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
}

static void pc_sync_task(void *arg)
{
    (void)arg;

    char line[64];
    size_t used = 0;
    bool discard = false;

    while (true) {
        uint8_t ch;

        int received = uart_read_bytes(
            PC_SYNC_UART,
            &ch,
            1,
            portMAX_DELAY
        );

        if (received != 1) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }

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
            continue;
        }

        /* 일반 DATA/로그 출력과 응답이 섞이지 않도록 잠금 */
        flockfile(stdout);

        fflush(stdout);

        esp_err_t err = uart_wait_tx_done(
            PC_SYNC_UART,
            pdMS_TO_TICKS(100)
        );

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
        }

        funlockfile(stdout);
    }
}

void app_main(void)
{
    init_pc_sync_uart();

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
    ESP_LOGI(TAG, "Gateway started");

    rx_queue = xQueueCreate(64, sizeof(rx_item_t));

    rx_queue = xQueueCreate(64, sizeof(rx_item_t));
    if (rx_queue == NULL) {
        ESP_LOGE(TAG, "RX queue creation failed");
        return;
    }

    init_wifi();
    ESP_ERROR_CHECK(esp_now_init());

    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, broadcast_mac, sizeof(broadcast_mac));
    peer.channel = ESPNOW_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;

    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(esp_now_register_recv_cb(on_data_received));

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

    while (true) {
        if (xQueueReceive(
                rx_queue, &item, pdMS_TO_TICKS(100)
            ) == pdTRUE) {
            if (item.kind == RX_KIND_HEARTBEAT) {
                ESP_LOGI(
                    TAG,
                    "RX,node=%u,seq=%" PRIu32
                    ",tx_us=%" PRId64 ",rx_us=%" PRId64,
                    (unsigned)item.heartbeat.node_id,
                    item.heartbeat.sequence,
                    item.heartbeat.tx_time_us, item.rx_time_us
                );
            } else if (item.kind == RX_KIND_IMU_DATA) {
                process_imu_data(&item.imu_data, item.rx_time_us);
            } else if (item.kind == RX_KIND_SYNC_RESP) {
                process_sync_response(&item.sync_response, item.rx_time_us);
            }
        }

        int64_t now_us = esp_timer_get_time();
        if (now_us - last_summary_us >= 1000000LL) {
            print_data_summary();
            last_summary_us = now_us;
        }
    }
}