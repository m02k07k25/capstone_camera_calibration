#include <assert.h>
#include "../boards/esp32/main/espnow_gateway.c"

static void heartbeat(uint32_t seq, int64_t tx_us)
{
    heartbeat_v2_packet_t p = {.node_id = 7, .sequence = seq, .tx_time_us = tx_us};
    process_heartbeat(&p, host_now_us);
    host_now_us += 500000;
}

static void seed(void)
{
    memset(node_runtime, 0, sizeof(node_runtime));
    memset(rx_reorder, 0, sizeof(rx_reorder));
    memset(sync_states, 0, sizeof(sync_states));
    memset(sensor_clocks, 0, sizeof(sensor_clocks));
    host_now_us = 1000000000;
    heartbeat(1600, 818000000);
    node_runtime[7].have_last_packet_seq = true;
    node_runtime[7].last_packet_seq = 6165;
    node_runtime[7].sample.have_gyro = true;
    rx_reorder[7].gap_active = true;
    rx_reorder[7].packets[0].valid = true;
    sync_states[7].valid = sensor_clocks[7].valid = true;
    node_runtime[8].last_packet_seq = 9000;
    sync_states[8].valid = sensor_clocks[8].valid = true;
}

int main(void)
{
    /* The observed failure: old seq=6165, new boot sends from zero. */
    seed();
    heartbeat(0, 200000);
    assert(node_runtime[7].have_last_packet_seq); /* one stale heartbeat is insufficient */
    heartbeat(1, 700000);
    assert(node_runtime[7].restarts_total == 1);
    assert(!node_runtime[7].have_last_packet_seq);
    assert(!node_runtime[7].sample.have_gyro);
    assert(!rx_reorder[7].gap_active && !rx_reorder[7].packets[0].valid);
    assert(!sync_states[7].valid && !sensor_clocks[7].valid);
    assert(node_runtime[8].last_packet_seq == 9000 && sync_states[8].valid);

    imu_data_packet_t p = {.node_id = 7, .packet_seq = 2, .word_count = 3};
    p.events[0].tag = FIFO_TAG_GYRO;
    p.events[1].tag = FIFO_TAG_ACCEL;
    p.events[2].tag = FIFO_TAG_TIMESTAMP;
    queue_or_process_imu_data(&p, host_now_us);
    assert(node_runtime[7].last_packet_seq == 2);
    assert(node_runtime[7].samples == 1 && node_runtime[7].late_packets_dropped == 0);
    /* Sensor clock must earn validity again, rather than reuse old history. */
    for (unsigned i = 0; i < 16; i++) {
        update_sensor_clock(7, i * 50000, 700000 + i * 1000000LL);
    }
    assert(sensor_clocks[7].valid);

    /* Temporary radio loss, duplicate/reordered heartbeat, uint32 wrap. */
    seed();
    heartbeat(1600, 818000000);
    heartbeat(1599, 817500000);
    heartbeat(1700, 868000000);
    assert(node_runtime[7].restarts_total == 0 && node_runtime[7].last_packet_seq == 6165);
    seed();
    heartbeat(1590, 813000000);
    heartbeat(1601, 818500000); /* current heartbeat cancels the candidate */
    heartbeat(1591, 813500000);
    assert(node_runtime[7].restarts_total == 0);
    seed();
    node_runtime[7].last_heartbeat_seq = UINT32_MAX;
    heartbeat(0, 818500000);
    assert(node_runtime[7].restarts_total == 0 && node_runtime[7].last_heartbeat_seq == 0);
    return 0;
}
