set(ESPNOW_ROLE "node" CACHE STRING "Firmware role: node, node_test, gateway, or imu_test")
set_property(CACHE ESPNOW_ROLE PROPERTY STRINGS node node_test gateway imu_test)
set(ESPNOW_NODE_ID "1" CACHE STRING "ESP-NOW node ID (1-8)")
set(ESPNOW_IMU_RATE_HZ "60" CACHE STRING "IMU/synthetic base sample rate: 60 or 120 Hz")
set(ESPNOW_PHY_RATE_MBPS "1" CACHE STRING "ESP-NOW PHY rate: 1 or 6 Mbps")
set(ESPNOW_TEST_LOAD_MULTIPLIER "1" CACHE STRING "Single-radio synthetic load multiplier (1-16)")
set(ESPNOW_TEST_SAMPLES_PER_PACKET "5" CACHE STRING "Synthetic samples per packet (1-5)")
option(ESPNOW_DATA_CSV "Print gateway DATA rows (disable only for radio isolation tests)" ON)

if(NOT ESPNOW_IMU_RATE_HZ MATCHES "^(60|120)$")
    message(FATAL_ERROR "ESPNOW_IMU_RATE_HZ must be 60 or 120")
endif()
if(NOT ESPNOW_PHY_RATE_MBPS MATCHES "^(1|6)$")
    message(FATAL_ERROR "ESPNOW_PHY_RATE_MBPS must be 1 or 6")
endif()
if(NOT ESPNOW_TEST_LOAD_MULTIPLIER MATCHES "^([1-9]|1[0-6])$")
    message(FATAL_ERROR "ESPNOW_TEST_LOAD_MULTIPLIER must be 1-16")
endif()
if(NOT ESPNOW_TEST_SAMPLES_PER_PACKET MATCHES "^[1-5]$")
    message(FATAL_ERROR "ESPNOW_TEST_SAMPLES_PER_PACKET must be 1-5")
endif()

if(ESPNOW_ROLE STREQUAL "node")
    set(APP_SOURCES "espnow_node.c")
elseif(ESPNOW_ROLE STREQUAL "node_test")
    set(APP_SOURCES "node_test.c")
elseif(ESPNOW_ROLE STREQUAL "gateway")
    set(APP_SOURCES "espnow_gateway.c")
elseif(ESPNOW_ROLE STREQUAL "imu_test")
    set(APP_SOURCES "imu_test.c")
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
    # IDF expands dependencies in a separate CMake pass which does not retain
    # custom role cache values. Keep this list independent of ESPNOW_ROLE.
    REQUIRES esp_wifi esp_event esp_netif nvs_flash esp_timer
             esp_driver_i2c esp_driver_gpio esp_driver_uart freertos log
)

target_compile_definitions(${COMPONENT_LIB} PRIVATE
    ESPNOW_IMU_RATE_HZ=${ESPNOW_IMU_RATE_HZ}
    ESPNOW_PHY_RATE_MBPS=${ESPNOW_PHY_RATE_MBPS}
    ESPNOW_TEST_LOAD_MULTIPLIER=${ESPNOW_TEST_LOAD_MULTIPLIER}
    ESPNOW_TEST_SAMPLES_PER_PACKET=${ESPNOW_TEST_SAMPLES_PER_PACKET}
    ENABLE_DATA_CSV_PRINT=$<BOOL:${ESPNOW_DATA_CSV}>
)

if(ESPNOW_ROLE STREQUAL "node" OR ESPNOW_ROLE STREQUAL "node_test")
    target_compile_definitions(
        ${COMPONENT_LIB}
        PRIVATE ESPNOW_NODE_ID=${ESPNOW_NODE_ID}
    )
endif()
