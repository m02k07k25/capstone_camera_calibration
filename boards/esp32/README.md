# ESP-NOW IMU 펌웨어

아래는 ESP32-C3 기반 IMU 수집 펌웨어의 빌드·시험 방법입니다.

- main/espnow_node.c: I2C IMU FIFO를 읽어 ESP-NOW로 전송하는 노드 펌웨어
- main/espnow_gateway.c: 노드 패킷 수신, 시간 동기화, UART CSV 출력 게이트웨이 펌웨어
- main/node_test.c: IMU 없이 합성 샘플을 전송하는 노드 시험 펌웨어
- main/imu_test.c: ESP-NOW 없이 IMU FIFO를 읽어 센서 샘플 수와 raw 값을 확인하는 테스트 펌웨어

## V6 노드: 센서 읽기와 송신 분리

FIFO 작업은 센서와 timestamp anchor를 읽어 최대 8패킷 큐에 복사합니다.
별도 `imu_tx` 작업만 무선 송신 완료를 기다리므로, 송신 지연이 FIFO 읽기를
막지 않습니다. 큐가 차면 가장 오래된 패킷을 버리며 `imu_queue_drops`와
`imu_queue_drop_words`를 10초 구간 `NODE_HEALTH`에 기록합니다. 송신 작업은
큐에서 꺼낸 시점에 250ms보다 오래된 패킷을 버리고 누적 `imu_stale_drops`로
기록합니다. `TX_SUMMARY`의 `imu_send_ok`/`imu_send_fail`은 실제 송신 결과입니다.
누락된 데이터는 보간하거나 재사용하지 않으며, 미리 부여한 packet sequence의
공백으로 게이트웨이가 누락을 감지합니다. FIFO anchor의 I2C 읽기는 센서 작업에만
남겨 두어 송신 작업과 I2C 접근이 경쟁하지 않게 했습니다.

패킷 형식은 그대로이며 heartbeat의 `fw_build=6`으로 적용 여부를 확인합니다.
이 변경은 **노드 펌웨어를 플래시**해야 적용됩니다. 게이트웨이 재시작 복구 수정과는
별개입니다. 먼저 한 노드를 적용·검증한 다음 각 ID를 유지해 다른 노드에 적용합니다.
무선 채널의 전송 실패 자체를 없애는 수정은 아니며, 손실이 센서 읽기까지 막는
연쇄 지연을 방지합니다.

## 노드 재시작 후 수신 복구

게이트웨이는 heartbeat의 순번과 노드 uptime이 함께 뒤로 돌아가면 재시작 후보로
판단합니다. uptime이 1초 넘게 감소한 뒤 이전 uptime보다 낮은 heartbeat가 순서대로
두 번 도착하면, 해당 노드의 마지막 데이터 순번·재정렬 버퍼·미완성 샘플·시간
동기화 모델을 초기화합니다. 다른 노드의 상태는 유지합니다. 중복 heartbeat나
순번의 정상적인 uint32 순환은 재시작으로 취급하지 않습니다.

이 수정은 기존 노드 패킷을 사용하므로 **게이트웨이만 다시 빌드·플래시**하면 됩니다.
`NODE_RESTART,node=7,...` 로그와 `NODE_HEALTH`의 누적 `restarts_total`로 복구를
확인합니다. 데이터 수신이 재개된 뒤에도 센서 시계 학습에 최소 약 15초가 필요합니다.
모니터를 먼저 종료해 COM 포트를 해제하고, 플래시 후 다시 모니터를 실행합니다.
진행 중이던 녹화는 새 세션으로 시작하세요.

실제 게이트웨이 C 코드를 호스트용 SDK 대체 함수와 함께 컴파일하는 회귀 테스트는
저장소 루트에서 실행합니다. 시스템에 native `gcc`가 필요합니다.

    .\.venv\Scripts\python.exe -m unittest tests.test_gateway_firmware -v

## 빌드

ESP-IDF 환경을 활성화한 뒤 이 폴더(`boards/esp32`)에서 실행합니다. 저장소 루트에서 시작했다면 먼저 이동합니다. 기본 역할은 node입니다.

    Set-Location boards/esp32

    idf.py set-target esp32c3
    idf.py -D ESPNOW_ROLE=node build

게이트웨이는 역할을 바꿔 빌드합니다.

    idf.py -D ESPNOW_ROLE=gateway build

노드 ID는 1~8로 지정합니다. 여러 노드를 사용할 때는 ID마다 따로 빌드하고 플래시합니다.

    idf.py -D ESPNOW_ROLE=node -D ESPNOW_NODE_ID=1 build

IMU만 단독으로 확인할 때는 아래 역할로 빌드하고 시리얼 모니터를 엽니다.

    idf.py -D ESPNOW_ROLE=imu_test build
    idf.py flash monitor

imu_test는 1초마다 가속도계와 자이로스코프 샘플 수/Hz, 마지막 raw 값, FIFO overflow와 I2C 읽기 오류 수를 출력합니다. 센서의 각 ODR은 기본 60 Hz입니다. `-D ESPNOW_IMU_RATE_HZ=120`으로 120 Hz 비교 빌드도 가능합니다. CTRL1/CTRL2 ODR과 FIFO_CTRL3 배치율을 함께 설정합니다.

역할을 바꾼 뒤에는 idf.py flash monitor로 플래시하고 로그를 확인할 수 있습니다. 기본 콘솔은 ESP32-C3의 USB Serial/JTAG이며, 로그·CSV·PC_SYNC 입력이 같은 콘솔을 사용합니다. USB 콘솔은 UART baud 설정을 사용하지 않습니다.

USB-C가 USB-to-UART 브리지로 연결된 보드라면 UART0 대체 설정을 사용할 수 있습니다. 이 프로필은 UART0 baud를 921600으로 설정합니다. 기존 `sdkconfig`와 분리된 설정으로 빌드하려면 다음과 같이 실행합니다.

    idf.py -B build-uart0 -D SDKCONFIG=build-uart0/sdkconfig -D SDKCONFIG_DEFAULTS=sdkconfig.defaults.uart0 -D ESPNOW_ROLE=gateway build

UART 콘솔에서는 PC 시리얼 모니터 baud도 921600으로 맞춰야 합니다. `sdkconfig.defaults`는 새 설정을 만들 때 기본값으로 적용되며, 이미 존재하는 `sdkconfig`의 값을 덮어쓰지 않습니다.

**COM3의 CH340 게이트웨이는 ESP32이며 ESP32-C3가 아닙니다.** 이 보드는 아래 별도 프로필을 사용합니다. UART0는 TX GPIO1/RX GPIO3입니다.

    idf.py -B build-gateway-esp32 -D IDF_TARGET=esp32 -D SDKCONFIG=build-gateway-esp32/sdkconfig -D SDKCONFIG_DEFAULTS=sdkconfig.defaults.esp32-uart0 -D ESPNOW_ROLE=gateway build
    idf.py -B build-gateway-esp32 -p COM3 -b 921600 flash

ESP-IDF 5.5에서 `CONFIG_ESP_CONSOLE_UART_DEFAULT=y`를 선택하면 console baud는 115200으로 고정됩니다. 두 UART 프로필은 baud 설정이 적용되도록 `CONFIG_ESP_CONSOLE_UART_CUSTOM=y`를 사용합니다. 기존 설정을 재사용하면 프로필이 적용되지 않을 수 있으므로 새 빌드 디렉터리를 사용하고, 빌드 후 `config/sdkconfig.h`의 `CONFIG_ESP_CONSOLE_UART_BAUDRATE` 및 부팅 로그의 `baud`를 확인합니다. 플래시 명령의 `-b`는 플래시 속도이며 실행 중 콘솔 속도를 바꾸지 않습니다.

이 baud 선택 조건은 [ESP-IDF 5.5 console Kconfig](https://github.com/espressif/esp-idf/blob/v5.5/components/esp_system/Kconfig)에 정의되어 있습니다.

## 기본 하드웨어 설정

- ESP-NOW 채널: 1
- 노드 ID: 1~8 (`ESPNOW_NODE_ID` 빌드 옵션으로 지정)
- IMU I2C: 포트 0, SDA GPIO 8, SCL GPIO 10, 주소 0x6B
- IMU 가속도/자이로 및 FIFO 배치율: 기본 60 Hz (`ESPNOW_IMU_RATE_HZ=60|120`)
- IMU 측정 범위: 자이로 ±1000 dps(CTRL6=0x03), 가속도 ±8 g(CTRL8=0x02). V3까지는 이 레지스터를 쓰지 않아 칩 기본값 ±125 dps / ±2 g였습니다.

노드를 여러 대 사용할 때는 각 노드의 ID가 겹치지 않게 펌웨어를 설정하세요.

## V4 노드 펌웨어 (2026-11)

- 측정 범위를 위 값으로 설정합니다. raw 값 환산 계수가 V3와 다릅니다(자이로 35 mdps/LSB, 가속도 0.244 mg/LSB).
- 첫 SYNC 요청에서 게이트웨이 MAC을 배운 뒤 데이터·heartbeat·SYNC 응답을 unicast로 보냅니다. unicast는 Wi-Fi MAC 계층에서 ACK·재전송되지만 broadcast는 충돌하면 그대로 유실됩니다.
- 센서 시각 기준(anchor) I2C 읽기가 지금까지 가장 빨랐던 읽기보다 300µs 넘게 느리면 그 기준을 버립니다. 늦어진 읽기 하나가 게이트웨이 시계 보정을 흔들어 노드 시각이 수십 초 무효가 되던 문제를 막습니다.
- V5(빌드 5): V4는 400µs 고정 한도를 썼는데, I2C 100kHz에서는 정상 읽기도 약 0.7ms라 모든 기준이 버려졌습니다. 그 결과 게이트웨이가 노드 시계를 맞추지 못해 PC에서 노드가 준비되지 않았습니다. V4를 플래시한 노드는 V5로 다시 플래시하세요(게이트웨이는 V4 그대로 사용 가능).
- V5는 SYNC를 보낸 게이트웨이 MAC이 바뀌면(게이트웨이 보드 교체) 새 MAC으로 unicast 대상을 바꿉니다. 로그 `GATEWAY_PEER,...,replaced=1`.
- heartbeat v2(21바이트)에 펌웨어 빌드 번호와 측정 범위를 싣고, 게이트웨이 `NODE_HEALTH`에 `fw_build`, `gyro_fs_dps`, `accel_fs_g`로 출력합니다. PC 수집 코드는 이 값을 `session.json`의 `imu_nodes`에 저장하고, 노드끼리 다르거나 값이 없으면 `warnings`에 남깁니다. V3 노드는 0(알 수 없음)으로 보입니다.

**게이트웨이와 노드 8대를 모두 같은 버전으로 다시 플래시**하세요. 플래시 후 노드 부팅 로그의 `NODE_START`에서 `fw_build=5,gyro_fs_dps=1000,accel_fs_g=8`, 이어서 `GATEWAY_PEER,...,unicast=1`이 나오는지 확인합니다. 게이트웨이 `NODE_HEALTH`에서도 모든 노드가 `fw_build=5`인지, `sensor_clock_valid=1`인지 확인합니다. 노드 로그의 `anchor_read_errors`는 거의 0이어야 합니다.

## 패킷 누락 복구

게이트웨이는 노드별 데이터 패킷 순번에서 공백을 발견하면 해당 노드에 10바이트 재전송 요청을 ESP-NOW 브로드캐스트합니다. 노드는 최근 16개 데이터 패킷을 보관하고, 게이트웨이는 최대 8개 후속 패킷을 순서대로 보관합니다. 누락 구간은 약 20ms 간격으로 최대 3회 요청하며, 80ms 안에 복구되지 않으면 남은 누락을 기록하고 수신을 이어갑니다.

이는 제한된 시간과 버퍼 안에서 동작하는 복구 기능입니다. 노드 캐시가 덮어써졌거나 요청·응답이 모두 유실되면 누락 데이터는 복원되지 않습니다. 기능을 사용하려면 게이트웨이와 노드 펌웨어를 모두 이 버전으로 업데이트해야 합니다.

## IMU 없이 노드 동기화 시험

`node_test` 역할은 IMU 센서 없이 기본 60Hz 샘플을 만들어 게이트웨이와 같은 ESP-NOW 패킷 형식으로 전송합니다. 게이트웨이의 시간 동기화와 패킷 재전송 요청에 응답합니다. 기본 샘플 5개를 한 데이터 패킷으로 묶으며, 게이트웨이의 센서 시계 보정 기준 때문에 유효한 센서 시각은 실행 후 약 15초가 지나야 확인할 수 있습니다.

각 테스트 보드의 노드 ID는 1~8 중 서로 다르게 지정하고, 보드마다 별도 빌드 디렉터리를 사용합니다.

    idf.py -B build-node-test-1 -D ESPNOW_ROLE=node_test -D ESPNOW_NODE_ID=1 build
    idf.py -B build-node-test-1 flash monitor

다른 보드는 빌드 디렉터리와 `ESPNOW_NODE_ID`를 해당 ID로 바꿉니다. 실행 중 10초마다 `NODE_TEST_HEALTH` 요약이 출력됩니다. 게이트웨이의 `DATA` CSV에서 `sensor_gateway_us`가 `-1`이 아닌 값으로 바뀌는지 확인하면 센서 시계 보정까지 완료된 것입니다.

60Hz 노드 8대는 초당 약 480개의 DATA 행을 출력합니다. 120Hz이면 약 960행입니다. UART0 921600의 8N1 전송 상한은 초당 92,160바이트이며, CSV 행 길이는 시각/정수 자릿수에 따라 달라집니다. `data_print_drops_total`이 증가하면 게이트웨이→PC 출력 병목입니다. `rx_queue_drops_total`, 노드별 `missing_packets`, `retx_recovered`도 함께 확인하세요.

## 전송량과 패킷 수 분리 시험

한 COM13 노드가 8대 분량을 보내도록 빌드할 수 있습니다. 노드 ID는 실제 보드와 같은 6을 유지합니다.

    idf.py -B build-load -D IDF_TARGET=esp32c3 -D SDKCONFIG=build-load/sdkconfig -D ESPNOW_ROLE=node_test -D ESPNOW_NODE_ID=6 -D ESPNOW_IMU_RATE_HZ=60 -D ESPNOW_TEST_LOAD_MULTIPLIER=8 -D ESPNOW_TEST_SAMPLES_PER_PACKET=5 build
    idf.py -B build-load -p COM13 flash
    python tools/benchmark_espnow.py --gateway COM3 --node COM13 --warmup 20 --seconds 30 --output outputs/espnow_benchmark/run1

마지막 Python 명령은 **저장소 루트**에서 실행합니다. Python 수집 환경의 pyserial만 필요하며 카메라를 열지 않습니다. 결과는 `summary.json`, `serial_COM3.log`, `serial_COM13.log`에 저장됩니다. 측정 시작 전 다른 시리얼 모니터를 닫습니다.

- `ESPNOW_TEST_LOAD_MULTIPLIER=1..16`: 합성 샘플 생성률 배수. `60×8=480`, `120×8=960`샘플/초입니다.
- `ESPNOW_TEST_SAMPLES_PER_PACKET=1..5`: 같은 샘플 수에서 패킷 수를 비교합니다. 480샘플/초는 5개씩 묶으면 약 96패킷/초, 1개씩 보내면 480패킷/초입니다.
- `ESPNOW_DATA_CSV=OFF`: 게이트웨이의 DATA 출력만 끄고 `NODE_HEALTH.samples`로 무선 수신을 확인합니다. PC 수집에는 `ON`으로 복구해야 합니다.
- `ESPNOW_PHY_RATE_MBPS=6`: 선택적 6Mbps 송신 시험입니다. 기본 1Mbps를 유지하며 높은 속도의 수신 거리/신체 차폐 영향은 실제 배치에서 별도 검증해야 합니다.

한 송신기의 8배 부하는 처리량 시험입니다. **독립된 보드 8대의 동시 송신 충돌, 숨은 노드, 전파 차폐, 8대 동기화 응답을 재현하지 않습니다.** 합성 `NODE_TEST_HEALTH` 카운터는 부팅 후 누적값이므로 구간 사이 증가량으로 비교하고, `sample_queue_drops`, `data_fail`, callback 오류가 늘면 송신기 자체 병목도 구분합니다. 시험 종료 후 COM13을 `ESPNOW_ROLE=node`, ID 6, 60Hz로 다시 플래시합니다.

합성 시험 노드의 재전송 캐시는 `16×부하 배수` 패킷입니다. 한 노드의 데이터 생성률만 8배로 높여도 캐시가 보존하는 **시간 길이**는 실제 단일 노드와 같게 유지합니다. 게이트웨이의 노드별 정렬 버퍼는 기존 8패킷이며, 이 역시 실제 8개 ID 시험과 한 ID의 8배 시험이 다른 이유입니다.

## 기본 통신 최적화와 진단

실제 IMU 노드는 FIFO를 20ms마다 읽되, 읽을 때마다 작은 패킷을 보내지 않고 최대 16개 이벤트 또는 첫 이벤트 후 40ms까지 모읍니다. 최대 지연에는 다음 FIFO 폴링과 무선 송신 대기가 더해집니다. 샘플 시각은 기존 센서 timestamp를 유지합니다. 패킷 형식과 PC의 DATA CSV 형식은 바뀌지 않습니다.

실제/합성 노드 모두 Wi-Fi 절전을 끄고, 동기화 응답에 노드 ID별 10ms 시차를 둡니다. FreeRTOS 기본 10ms tick에서도 시차가 사라지지 않습니다. heartbeat는 100ms에서 500ms 주기로 줄였으며 데이터 수신도 노드의 online 상태를 갱신합니다. 게이트웨이 UART TX 버퍼는 8192바이트로 버스트를 흡수하며, 지속 출력량이 UART 상한을 넘는 문제는 버퍼로 해결되지 않습니다.

게이트웨이 수신 루프는 기본 `app_main` 우선순위 1에서 5로 올리고, 듀얼 코어 ESP32에서는 CSV 출력 작업을 코어 1에 고정합니다. 수신 작업이 출력 작업에 밀려 큐가 넘치는 현상을 방지합니다. UART CSV는 `snprintf`로 한 행을 만든 뒤 `uart_write_bytes` 한 번으로 보냅니다. ESP-IDF 5.5의 UART VFS가 글자마다 `uart_write_bytes`를 호출하던 경로를 줄이되, stdout 잠금을 유지해 로그와 PC_SYNC 응답이 DATA 중간에 섞이지 않도록 합니다. USB Serial/JTAG는 기존 표준 출력 경로를 사용합니다.

글자별 호출은 [ESP-IDF 5.5 UART VFS 구현](https://github.com/espressif/esp-idf/blob/v5.5/components/esp_driver_uart/src/uart_vfs.c)에서 확인할 수 있습니다.

누락 복구의 80ms 타이머는 패킷이 무선으로 도착한 과거 시각이 아니라 수신 작업이 실제로 처리한 시각을 기준으로 합니다. 정렬 버퍼가 가득 차면 가장 오래 보관한 패킷부터 진행하며 누락을 기록합니다. 새 패킷을 계속 버리며 영구적으로 뒤처지지 않도록 한 처리이며, 이때 `reorder_full_events`가 증가합니다. 복구 요청의 확장도 최대 3회 제한에 포함합니다.

게이트웨이 `NODE_HEALTH`의 `mac`, `rssi`, `id_conflicts_total`, `conflicting_mac`으로 ID 중복도 검사합니다. 서로 다른 MAC이 같은 노드 ID를 쓰면 마지막 한 대가 연결되지 않는 것처럼 보일 수 있습니다. `id_conflicts_total>0`이면 ID를 먼저 확인합니다.

레지스터 값은 [ST LSM6DSV16X 데이터시트](https://www.st.com/resource/en/datasheet/lsm6dsv16x.pdf), 무선 프레임/기본 1Mbps/콜백 제약은 [ESP-IDF 5.5 ESP-NOW 문서](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32c3/api-reference/network/esp_now.html)를 기준으로 합니다.

## COM3 / COM13 실측 결과

게이트웨이는 **기존 ESP32 듀얼 코어, 160MHz**, 노드는 ESP32-C3 ID 6입니다. 카메라 없이 시리얼만 측정했습니다. 각 시험은 20초 준비 후 25초 측정했으며, 6Mbps 시험만 20초 측정했습니다. 한 물리 송신기에서 부하를 생성했습니다.

| 조건 | PC 수신 샘플/초 | 관측 |
|---|---:|---|
| 60Hz×8, 5샘플/패킷, 수신/출력 최적화 전 대조군 | 259.36 | RX 큐 가득 참, 누적 큐 누락 2210, watchdog 로그가 일부 CSV에 섞임 |
| 최적화 후 60Hz×8, 5샘플/패킷, 1Mbps | 480.02 | 측정 중 RX/CSV 큐 누락 0, 센서 시각 모두 유효 |
| 최적화 후 120Hz×8, 5샘플/패킷, 1Mbps | 960.64 | RX/CSV 큐 누락 0, 센서 시각 모두 유효 |
| 최적화 후 60Hz×8, 1샘플/패킷, 1Mbps | 462.32 | 게이트웨이 큐 누락 0, 송신 노드 생성 큐 누락 증가 |
| 최적화 후 60Hz×8, 1샘플/패킷, 6Mbps | 261.64 | 송신 생성 큐 누락 0, 무선/복구 경로 패킷 누락 증가 |
| 시험 종료 후 실제 IMU ID 6, 기본 60Hz·1Mbps | 58.64 | RX/CSV 큐 누락 0, 센서 FIFO overflow 0, 센서 시각 모두 유효 |

이 결과에서는 게이트웨이를 교체하지 않고도 960샘플/초를 처리했습니다. 개별 패킷을 과도하게 보내는 경우는 노드 쪽 송신 처리에서 먼저 밀렸습니다. 6Mbps는 이 배치에서 더 나쁜 결과였으므로 **기본 1Mbps와 묶음 전송을 유지**합니다. 이 짧은 단일 송신기 시험으로 실제 8대의 무선 경합이나 장시간 안정성을 보장하지 않습니다.

실제 IMU의 명목 설정은 60Hz이며 실측 센서 샘플률은 약 58.8Hz입니다. 묶음 전송 후 데이터 패킷은 약 16.3~16.4개/초로, 동일 60Hz의 이전 약 46~47개/초보다 약 65% 감소했습니다. COM13은 시험용 합성 노드가 아닌 실제 IMU 노드 ID 6·60Hz·기본 1Mbps 펌웨어로 되돌렸으며, COM3는 최종 게이트웨이 펌웨어와 UART 921600으로 동작합니다. 다른 물리 노드에도 동일 최적화를 적용하려면 ID를 각각 유지해 새 노드 펌웨어를 플래시해야 합니다.

노드 펌웨어를 플래시하면 패킷 sequence와 노드 시계가 초기화되므로 게이트웨이도 재시작한 뒤 약 20초 이상 시각 동기화를 기다리고 새 시험을 시작합니다. 진행 중인 한 수집 세션에 재부팅 전후 데이터를 섞지 않습니다.

원본 로그, 빌드 바이너리와 복구용 보드 백업은 저장소의 `outputs/espnow_benchmark_20261103/`에 보관하며 Git에서 제외합니다. [커밋된 측정 요약 JSON](benchmarks/20261103/report.json)에 조건, 실제 수신률, 송신기 누락 증가량, 유효 시각 샘플 수, 바이너리 해시와 원본 summary 경로가 있습니다. 생성기 누적 카운터는 구간 차이로 비교해야 하며, 대조군 RX 누락 2210은 게이트웨이 부팅 후 누적값입니다.

프로젝트 구조 변경 전의 빌드 캐시는 `outputs/legacy/firmware_builds/`로 보존했습니다. 캐시에 이전 절대 경로가 있으므로 새 위치에서 빌드 디렉터리를 생성합니다. VS Code ESP-IDF 확장으로 작업할 때에도 이 `boards/esp32` 폴더를 프로젝트로 엽니다.
