#ifndef ESPNOW_PROTOCOL_H
#define ESPNOW_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#define ESPNOW_PROTOCOL_CHANNEL 1
#define ESPNOW_PROTOCOL_MAX_NODE_ID 8
#define ESPNOW_PROTOCOL_MAX_FIFO_EVENTS 16

#define ESPNOW_HEARTBEAT_MAGIC 0x48425431UL
#define ESPNOW_SYNC_REQ_MAGIC  0x53525131UL
#define ESPNOW_SYNC_RESP_MAGIC 0x53525331UL
#define ESPNOW_IMU_DATA_MAGIC  0x494D5531UL
#define ESPNOW_RETX_REQ_MAGIC  0x52545831UL

#define ESPNOW_RETX_CACHE_SIZE 16

#define ESPNOW_FIFO_TAG_GYRO      0x01
#define ESPNOW_FIFO_TAG_ACCEL     0x02
#define ESPNOW_FIFO_TAG_TIMESTAMP 0x04

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t sequence;
    int64_t tx_time_us;
} espnow_heartbeat_packet_t;

/*
 * Heartbeat v2: the same first 17 bytes plus the node's IMU configuration, so
 * every recording stores the raw-to-SI scale instead of assuming chip defaults.
 * The gateway accepts both lengths; v1 senders report 0 (unknown).
 */
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t sequence;
    int64_t tx_time_us;
    uint8_t firmware_build;
    uint16_t gyro_fs_dps;
    uint8_t accel_fs_g;
} espnow_heartbeat_v2_packet_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t sequence;
    int64_t t0_us;
} espnow_sync_request_packet_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t sequence;
    int64_t t0_us;
    int64_t t1_us;
    int64_t t2_us;
} espnow_sync_response_packet_t;

/* Broadcast by the gateway only when a data sequence gap is detected. */
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t first_packet_seq;
    uint8_t packet_count;
} espnow_retransmit_request_packet_t;

typedef struct __attribute__((packed)) {
    uint8_t tag;
    int16_t x;
    int16_t y;
    int16_t z;
    uint32_t timestamp_ticks;
} espnow_fifo_event_t;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint8_t node_id;
    uint32_t packet_seq;
    uint8_t word_count;
    uint32_t fifo_overflow_flag;
    int64_t tx_time_us;
    uint8_t sensor_anchor_valid;
    uint32_t sensor_anchor_ticks;
    int64_t sensor_anchor_node_us;
    espnow_fifo_event_t events[ESPNOW_PROTOCOL_MAX_FIFO_EVENTS];
} espnow_imu_data_packet_t;

#define ESPNOW_IMU_DATA_HEADER_SIZE \
    offsetof(espnow_imu_data_packet_t, events)

_Static_assert(sizeof(espnow_heartbeat_packet_t) == 17,
               "Heartbeat packet layout mismatch");
_Static_assert(sizeof(espnow_heartbeat_v2_packet_t) == 21,
               "Heartbeat v2 packet layout mismatch");
_Static_assert(offsetof(espnow_heartbeat_v2_packet_t, tx_time_us) ==
               offsetof(espnow_heartbeat_packet_t, tx_time_us),
               "Heartbeat v2 must extend v1");
_Static_assert(sizeof(espnow_sync_request_packet_t) == 16,
               "Sync request packet layout mismatch");
_Static_assert(sizeof(espnow_sync_response_packet_t) == 33,
               "Sync response packet layout mismatch");
_Static_assert(sizeof(espnow_retransmit_request_packet_t) == 10,
               "Retransmit request packet layout mismatch");
_Static_assert(sizeof(espnow_fifo_event_t) == 11,
               "FIFO event layout mismatch");
_Static_assert(ESPNOW_IMU_DATA_HEADER_SIZE == 35,
               "IMU data header layout mismatch");
_Static_assert(sizeof(espnow_imu_data_packet_t) == 211,
               "IMU data packet layout mismatch");

#endif
