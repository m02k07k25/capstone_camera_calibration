set(ESPNOW_ROLE "node" CACHE STRING "Firmware role: node, gateway, or imu_test")
set_property(CACHE ESPNOW_ROLE PROPERTY STRINGS node gateway imu_test)

if(ESPNOW_ROLE STREQUAL "node")
    set(APP_SOURCES "espnow_node.c")
    set(APP_REQUIRES
        esp_wifi
        esp_event
        esp_netif
        nvs_flash
        esp_timer
        esp_driver_i2c
        esp_driver_gpio
    )
elseif(ESPNOW_ROLE STREQUAL "gateway")
    set(APP_SOURCES "espnow_gateway.c")
    set(APP_REQUIRES
        esp_wifi
        esp_event
        esp_netif
        nvs_flash
        esp_timer
        esp_driver_uart
    )
elseif(ESPNOW_ROLE STREQUAL "imu_test")
    set(APP_SOURCES "imu_test.c")
    set(APP_REQUIRES
        esp_timer
        esp_driver_i2c
        esp_driver_gpio
        freertos
        log
    )
else()
    message(FATAL_ERROR "ESPNOW_ROLE must be node, gateway, or imu_test")
endif()

idf_component_register(
    SRCS ${APP_SOURCES}
    INCLUDE_DIRS "."
    REQUIRES ${APP_REQUIRES}
)
