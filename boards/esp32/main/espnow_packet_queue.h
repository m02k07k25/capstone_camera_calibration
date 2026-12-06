#ifndef ESPNOW_PACKET_QUEUE_H
#define ESPNOW_PACKET_QUEUE_H

#include <stdbool.h>
#include <stdint.h>

#include "freertos/queue.h"
#include "espnow_protocol.h"

/* One producer, one consumer. Never wait for radio progress in the FIFO task.
 * A full queue sacrifices its oldest packet. Sequence numbers are assigned
 * before enqueue, so the gateway observes a gap instead of joining fragments. */
static inline bool espnow_queue_latest(
    QueueHandle_t queue, const espnow_imu_data_packet_t *packet,
    uint32_t *dropped_packets, uint32_t *dropped_words)
{
    if (xQueueSend(queue, packet, 0) == pdTRUE) {
        return true;
    }
    espnow_imu_data_packet_t discarded;
    if (xQueueReceive(queue, &discarded, 0) == pdTRUE) {
        (*dropped_packets)++;
        *dropped_words += discarded.word_count;
    }
    if (xQueueSend(queue, packet, 0) == pdTRUE) {
        return true;
    }
    (*dropped_packets)++;
    *dropped_words += packet->word_count;
    return false;
}

#endif
