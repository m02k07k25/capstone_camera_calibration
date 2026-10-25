set(ESPNOW_ROLE "node" CACHE STRING "Firmware role: node, node_test, gateway, or imu_test")
set_property(CACHE ESPNOW_ROLE PROPERTY STRINGS node node_test gateway imu_test)
set(ESPNOW_NODE_ID "1" CACHE STRING "ESP-NOW node ID (1-8)")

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
elseif(ESPNOW_ROLE STREQUAL "node_test")
    set(APP_SOURCES "node_test.c")
    set(APP_REQUIRES
        esp_wifi
        esp_event
        esp_netif
        nvs_flash
        esp_timer
        freertos
        log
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
    message(FATAL_ERROR "ESPNOW_ROLE must be node, node_test, gateway, or imu_test")
endif()

if(ESPNOW_ROLE STREQUAL "node" OR ESPNOW_ROLE STREQUAL "node_test")
    if(NOT ESPNOW_NODE_ID MATCHES "^[1-8]$")
        message(FATAL_ERROR "ESPNOW_NODE_ID must be an integer from 1 to 8")
    endif()
endif()

idf_component_register(
    SRCS ${APP_SOURCES}
    INCLUDE_DIRS "."
    REQUIRES ${APP_REQUIRES}
)

if(ESPNOW_ROLE STREQUAL "node" OR ESPNOW_ROLE STREQUAL "node_test")
    target_compile_definitions(
        ${COMPONENT_LIB}
        PRIVATE ESPNOW_NODE_ID=${ESPNOW_NODE_ID}
    )
endif()
