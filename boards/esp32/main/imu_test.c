#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <inttypes.h>

#include "driver/i2c_master.h"
#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_timer.h"

#define TAG "IMU_TEST"

#include "imu_config.h"

/* Keep the sensor pins and FIFO register setup aligned with espnow_node.c. */
#define I2C_PORT        I2C_NUM_0
#define I2C_SDA_GPIO    GPIO_NUM_8
#define I2C_SCL_GPIO    GPIO_NUM_10
#define IMU_I2C_ADDR    0x6B

#define REG_WHO_AM_I           0x0F
#define WHO_AM_I_LSM6DSV16X    0x70
#define REG_CTRL1              0x10
#define REG_CTRL2              0x11
#define REG_CTRL3              0x12
#define REG_CTRL6              0x15  /* gyro full scale, keep identical to espnow_node.c */
#define REG_CTRL8              0x17  /* accel full scale */
#define REG_FIFO_CTRL1         0x07
#define REG_FIFO_CTRL2         0x08
#define REG_FIFO_CTRL3         0x09
#define REG_FIFO_CTRL4         0x0A
#define REG_FIFO_STATUS1       0x1B
#define REG_FIFO_STATUS2       0x1C
#define REG_FIFO_DATA_OUT_TAG  0x78
#define REG_FUNCTIONS_ENABLE   0x50

#define FIFO_WATERMARK_WORDS   32
#define FIFO_TAG_GYRO          0x01
#define FIFO_TAG_ACCEL         0x02
#define FIFO_TAG_TIMESTAMP     0x04

static i2c_master_bus_handle_t bus_handle;
static i2c_master_dev_handle_t imu_handle;

static esp_err_t i2c_init(void)
{
    i2c_master_bus_config_t bus_config = {
        .i2c_port = I2C_PORT,
        .sda_io_num = I2C_SDA_GPIO,
        .scl_io_num = I2C_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };

    esp_err_t err = i2c_new_master_bus(&bus_config, &bus_handle);
    if (err != ESP_OK) {
        return err;
    }

    i2c_device_config_t device_config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = IMU_I2C_ADDR,
        .scl_speed_hz = 100000,
    };

    return i2c_master_bus_add_device(
        bus_handle,
        &device_config,
        &imu_handle
    );
}

static esp_err_t write_reg(uint8_t reg, uint8_t value)
{
    const uint8_t data[] = {reg, value};
    esp_err_t err = i2c_master_transmit(
        imu_handle,
        data,
        sizeof(data),
        100
    );

    if (err != ESP_OK) {
        ESP_LOGE(
            TAG,
            "I2C write failed: reg=0x%02X value=0x%02X error=%s",
            reg,
            value,
            esp_err_to_name(err)
        );
    }

    return err;
}

static esp_err_t read_regs(uint8_t reg, uint8_t *data, size_t length)
{
    return i2c_master_transmit_receive(
        imu_handle,
        &reg,
        1,
        data,
        length,
        100
    );
}

static int16_t read_int16_le(const uint8_t *data)
{
    uint16_t value = (uint16_t)data[0] |
                     ((uint16_t)data[1] << 8);
    return (int16_t)value;
}

static uint32_t read_uint32_le(const uint8_t *data)
{
    return (uint32_t)data[0] |
           ((uint32_t)data[1] << 8) |
           ((uint32_t)data[2] << 16) |
           ((uint32_t)data[3] << 24);
}

static esp_err_t check_device(void)
{
    uint8_t who_am_i = 0;
    esp_err_t err = read_regs(REG_WHO_AM_I, &who_am_i, 1);
    if (err != ESP_OK) {
        return err;
    }

    ESP_LOGI(TAG, "WHO_AM_I=0x%02X", who_am_i);
    if (who_am_i != WHO_AM_I_LSM6DSV16X) {
        ESP_LOGE(TAG, "Expected LSM6DSV16X WHO_AM_I=0x70");
        return ESP_ERR_INVALID_RESPONSE;
    }

    ESP_LOGI(TAG, "LSM6DSV16X detected at I2C address 0x%02X", IMU_I2C_ADDR);
    return ESP_OK;
}

static esp_err_t fifo_configure(void)
{
    esp_err_t err = write_reg(REG_FIFO_CTRL4, 0x00);
    if (err != ESP_OK) {
        return err;
    }
    vTaskDelay(pdMS_TO_TICKS(10));

    const struct {
        uint8_t reg;
        uint8_t value;
    } settings[] = {
        {REG_CTRL3, 0x44},
        {REG_FUNCTIONS_ENABLE, 0x40},
        {REG_CTRL1, IMU_ODR_REGISTER_VALUE},
        {REG_CTRL2, IMU_ODR_REGISTER_VALUE},
        {REG_CTRL6, 0x03},  /* +-1000 dps (35 mdps/LSB) */
        {REG_CTRL8, 0x02},  /* +-8 g (0.244 mg/LSB) */
        {REG_FIFO_CTRL1, FIFO_WATERMARK_WORDS},
        {REG_FIFO_CTRL2, 0x00},
        {REG_FIFO_CTRL3, IMU_FIFO_BDR_REGISTER_VALUE},
        {REG_FIFO_CTRL4, 0x46},
    };

    for (size_t i = 0; i < sizeof(settings) / sizeof(settings[0]); i++) {
        err = write_reg(settings[i].reg, settings[i].value);
        if (err != ESP_OK) {
            return err;
        }
    }

    vTaskDelay(pdMS_TO_TICKS(100));
    ESP_LOGI(TAG, "FIFO configured: accelerometer and gyroscope ODR=%u Hz", ESPNOW_IMU_RATE_HZ);
    return ESP_OK;
}

static esp_err_t fifo_read_status(uint16_t *fifo_level, bool *overflow)
{
    uint8_t status[2] = {0};
    esp_err_t err = read_regs(REG_FIFO_STATUS1, status, sizeof(status));
    if (err != ESP_OK) {
        return err;
    }

    *fifo_level = (uint16_t)status[0] |
                  (((uint16_t)status[1] & 0x01) << 8);
    *overflow = (status[1] & 0x40) != 0 ||
                (status[1] & 0x08) != 0;
    return ESP_OK;
}

static esp_err_t fifo_read_word(
    uint8_t *tag,
    int16_t *x,
    int16_t *y,
    int16_t *z,
    uint32_t *timestamp_ticks
)
{
    uint8_t word[7] = {0};
    esp_err_t err = read_regs(REG_FIFO_DATA_OUT_TAG, word, sizeof(word));
    if (err != ESP_OK) {
        return err;
    }

    *tag = (word[0] >> 3) & 0x1F;
    if (*tag == FIFO_TAG_TIMESTAMP) {
        *timestamp_ticks = read_uint32_le(&word[1]);
        *x = 0;
        *y = 0;
        *z = 0;
    } else {
        *x = read_int16_le(&word[1]);
        *y = read_int16_le(&word[3]);
        *z = read_int16_le(&word[5]);
        *timestamp_ticks = 0;
    }

    return ESP_OK;
}

static void imu_poll_task(void *arg)
{
    (void)arg;

    uint32_t gyro_count = 0;
    uint32_t accel_count = 0;
    uint32_t timestamp_count = 0;
    uint32_t unknown_count = 0;
    uint32_t read_errors = 0;
    bool overflow_seen = false;

    int16_t gyro_x = 0, gyro_y = 0, gyro_z = 0;
    int16_t accel_x = 0, accel_y = 0, accel_z = 0;
    bool gyro_valid = false;
    bool accel_valid = false;
    int64_t report_start_us = esp_timer_get_time();

    ESP_LOGI(TAG, "Reading sensor FIFO; ESP-NOW is not started");

    while (true) {
        uint16_t fifo_level = 0;
        bool overflow = false;
        esp_err_t err = fifo_read_status(&fifo_level, &overflow);

        if (err != ESP_OK) {
            read_errors++;
        } else {
            overflow_seen = overflow_seen || overflow;

            for (uint16_t i = 0; i < fifo_level; i++) {
                uint8_t tag = 0;
                int16_t x = 0, y = 0, z = 0;
                uint32_t timestamp_ticks = 0;

                err = fifo_read_word(
                    &tag,
                    &x,
                    &y,
                    &z,
                    &timestamp_ticks
                );
                if (err != ESP_OK) {
                    read_errors++;
                    break;
                }

                if (tag == FIFO_TAG_GYRO) {
                    gyro_count++;
                    gyro_x = x;
                    gyro_y = y;
                    gyro_z = z;
                    gyro_valid = true;
                } else if (tag == FIFO_TAG_ACCEL) {
                    accel_count++;
                    accel_x = x;
                    accel_y = y;
                    accel_z = z;
                    accel_valid = true;
                } else if (tag == FIFO_TAG_TIMESTAMP) {
                    timestamp_count++;
                } else {
                    unknown_count++;
                }
            }
        }

        int64_t now_us = esp_timer_get_time();
        int64_t elapsed_us = now_us - report_start_us;
        if (elapsed_us >= 1000000) {
            uint32_t gyro_hz_milli = (uint32_t)(
                (uint64_t)gyro_count * 1000000000ULL /
                (uint64_t)elapsed_us
            );
            uint32_t accel_hz_milli = (uint32_t)(
                (uint64_t)accel_count * 1000000000ULL /
                (uint64_t)elapsed_us
            );

            ESP_LOGI(
                TAG,
                "IMU_RATE elapsed_ms=%" PRId64
                " gyro=%" PRIu32 " gyro_hz=%" PRIu32 ".%03" PRIu32
                " accel=%" PRIu32 " accel_hz=%" PRIu32 ".%03" PRIu32
                " timestamp=%" PRIu32 " unknown=%" PRIu32
                " read_errors=%" PRIu32 " overflow=%d"
                " last_gyro_valid=%d raw=(%" PRId16 ",%" PRId16 ",%" PRId16 ")"
                " last_accel_valid=%d raw=(%" PRId16 ",%" PRId16 ",%" PRId16 ")",
                elapsed_us / 1000,
                gyro_count,
                gyro_hz_milli / 1000,
                gyro_hz_milli % 1000,
                accel_count,
                accel_hz_milli / 1000,
                accel_hz_milli % 1000,
                timestamp_count,
                unknown_count,
                read_errors,
                overflow_seen ? 1 : 0,
                gyro_valid ? 1 : 0,
                gyro_x,
                gyro_y,
                gyro_z,
                accel_valid ? 1 : 0,
                accel_x,
                accel_y,
                accel_z
            );

            gyro_count = 0;
            accel_count = 0;
            timestamp_count = 0;
            unknown_count = 0;
            read_errors = 0;
            overflow_seen = false;
            gyro_valid = false;
            accel_valid = false;
            report_start_us = now_us;
        }

        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

void app_main(void)
{
    ESP_LOGI(
        TAG,
        "IMU-only test: I2C port=%d SDA=%d SCL=%d address=0x%02X",
        I2C_PORT,
        I2C_SDA_GPIO,
        I2C_SCL_GPIO,
        IMU_I2C_ADDR
    );

    esp_err_t err = i2c_init();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "I2C initialization failed: %s", esp_err_to_name(err));
        return;
    }

    esp_err_t probe_6a = i2c_master_probe(bus_handle, 0x6A, 100);
    esp_err_t probe_6b = i2c_master_probe(bus_handle, 0x6B, 100);
    ESP_LOGI(TAG, "I2C_PROBE addr=0x6A result=%s", esp_err_to_name(probe_6a));
    ESP_LOGI(TAG, "I2C_PROBE addr=0x6B result=%s", esp_err_to_name(probe_6b));

    err = check_device();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "IMU check failed: %s", esp_err_to_name(err));
        return;
    }

    err = fifo_configure();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "FIFO configuration failed: %s", esp_err_to_name(err));
        return;
    }

    xTaskCreate(imu_poll_task, "imu_poll", 3072, NULL, 5, NULL);
}
