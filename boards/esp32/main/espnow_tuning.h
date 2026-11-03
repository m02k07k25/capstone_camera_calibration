#ifndef ESPNOW_TUNING_H
#define ESPNOW_TUNING_H

#include "esp_now.h"

#ifndef ESPNOW_PHY_RATE_MBPS
#define ESPNOW_PHY_RATE_MBPS 1
#endif

#define ESPNOW_SYNC_RESPONSE_SLOT_MS 10
#define ESPNOW_HEARTBEAT_PERIOD_MS 500
#define ESPNOW_IMU_BATCH_MAX_DELAY_US 40000LL

/* Keep 1 Mbps as the default; 6 Mbps is an opt-in throughput/range tradeoff. */
static inline esp_err_t espnow_configure_peer_rate(const uint8_t *mac)
{
#if ESPNOW_PHY_RATE_MBPS == 6
    esp_now_rate_config_t config = {
        .phymode = WIFI_PHY_MODE_11G,
        .rate = WIFI_PHY_RATE_6M,
    };
    return esp_now_set_peer_rate_config(mac, &config);
#elif ESPNOW_PHY_RATE_MBPS == 1
    (void)mac;
    return ESP_OK;
#else
#error "ESPNOW_PHY_RATE_MBPS must be 1 or 6"
#endif
}

#endif
