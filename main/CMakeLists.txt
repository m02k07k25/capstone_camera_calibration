idf_component_register(
    SRCS "espnow_node.c"
    INCLUDE_DIRS "."
    REQUIRES
        esp_wifi
        esp_event
        esp_netif
        nvs_flash
        esp_timer
        esp_driver_i2c
        esp_driver_gpio
)