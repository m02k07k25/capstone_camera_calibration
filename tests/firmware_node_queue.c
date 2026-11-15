#include <assert.h>
#include <stdbool.h>
#include <string.h>
#include "../boards/esp32/main/espnow_protocol.h"

typedef struct {
    espnow_imu_data_packet_t packets[2];
    unsigned count;
} host_queue_t;
typedef host_queue_t *QueueHandle_t;
#define pdTRUE 1

static int xQueueSend(QueueHandle_t q, const void *packet, unsigned ticks)
{
    assert(ticks == 0); /* A stalled radio must never make FIFO polling wait. */
    if (q->count == 2) return 0;
    memcpy(&q->packets[q->count++], packet, sizeof(q->packets[0]));
    return pdTRUE;
}

static int xQueueReceive(QueueHandle_t q, void *packet, unsigned ticks)
{
    assert(ticks == 0);
    if (!q->count) return 0;
    memcpy(packet, &q->packets[0], sizeof(q->packets[0]));
    memmove(q->packets, q->packets + 1, (--q->count) * sizeof(q->packets[0]));
    return pdTRUE;
}

#include "../boards/esp32/main/espnow_packet_queue.h"

int main(void)
{
    host_queue_t q = {0};
    uint32_t drops = 0, words = 0;
    for (unsigned i = 0; i < 100; i++) {
        espnow_imu_data_packet_t p = {.packet_seq = i, .word_count = 16,
            .sensor_anchor_valid = 1, .sensor_anchor_node_us = 1000000 + i * 60000};
        assert(espnow_queue_latest(&q, &p, &drops, &words));
    }
    assert(q.count == 2 && drops == 98 && words == 98 * 16);
    assert(q.packets[0].packet_seq == 98 && q.packets[1].packet_seq == 99);
    assert(q.packets[1].sensor_anchor_node_us == 6940000);
    espnow_imu_data_packet_t p;
    assert(xQueueReceive(&q, &p, 0) == pdTRUE && p.packet_seq == 98);
    assert(xQueueReceive(&q, &p, 0) == pdTRUE && p.packet_seq == 99);
    assert(xQueueReceive(&q, &p, 0) == 0);
    return 0;
}
