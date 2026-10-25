# ESP-NOW IMU 펌웨어

아래는 ESP32-C3 기반 IMU 수집 펌웨어의 빌드·시험 방법입니다.

- main/espnow_node.c: I2C IMU FIFO를 읽어 ESP-NOW로 전송하는 노드 펌웨어
- main/espnow_gateway.c: 노드 패킷 수신, 시간 동기화, UART CSV 출력 게이트웨이 펌웨어
- main/node_test.c: IMU 없이 합성 샘플을 전송하는 노드 시험 펌웨어
- main/imu_test.c: ESP-NOW 없이 IMU FIFO를 읽어 센서 샘플 수와 raw 값을 확인하는 테스트 펌웨어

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

imu_test는 1초마다 가속도계와 자이로스코프 샘플 수/Hz, 마지막 raw 값, FIFO overflow와 I2C 읽기 오류 수를 출력합니다. 센서의 각 ODR은 약 120 Hz로 설정되어 있습니다.

역할을 바꾼 뒤에는 idf.py flash monitor로 플래시하고 로그를 확인할 수 있습니다. 기본 콘솔은 ESP32-C3의 USB Serial/JTAG이며, 로그·CSV·PC_SYNC 입력이 같은 콘솔을 사용합니다. USB 콘솔은 UART baud 설정을 사용하지 않습니다.

USB-C가 USB-to-UART 브리지로 연결된 보드라면 UART0 대체 설정을 사용할 수 있습니다. 이 프로필은 UART0 baud를 921600으로 설정합니다. 기존 `sdkconfig`와 분리된 설정으로 빌드하려면 다음과 같이 실행합니다.

    idf.py -B build-uart0 -D SDKCONFIG=build-uart0/sdkconfig -D SDKCONFIG_DEFAULTS=sdkconfig.defaults.uart0 -D ESPNOW_ROLE=gateway build

UART 콘솔에서는 PC 시리얼 모니터 baud도 921600으로 맞춰야 합니다. `sdkconfig.defaults`는 새 설정을 만들 때 기본값으로 적용되며, 이미 존재하는 `sdkconfig`의 값을 덮어쓰지 않습니다.

## 기본 하드웨어 설정

- ESP-NOW 채널: 1
- 노드 ID: 1~8 (`ESPNOW_NODE_ID` 빌드 옵션으로 지정)
- IMU I2C: 포트 0, SDA GPIO 8, SCL GPIO 10, 주소 0x6B

노드를 여러 대 사용할 때는 각 노드의 ID가 겹치지 않게 펌웨어를 설정하세요.

## 패킷 누락 복구

게이트웨이는 노드별 데이터 패킷 순번에서 공백을 발견하면 해당 노드에 10바이트 재전송 요청을 ESP-NOW 브로드캐스트합니다. 노드는 최근 16개 데이터 패킷을 보관하고, 게이트웨이는 최대 8개 후속 패킷을 순서대로 보관합니다. 누락 구간은 약 20ms 간격으로 최대 3회 요청하며, 80ms 안에 복구되지 않으면 남은 누락을 기록하고 수신을 이어갑니다.

이는 제한된 시간과 버퍼 안에서 동작하는 복구 기능입니다. 노드 캐시가 덮어써졌거나 요청·응답이 모두 유실되면 누락 데이터는 복원되지 않습니다. 기능을 사용하려면 게이트웨이와 노드 펌웨어를 모두 이 버전으로 업데이트해야 합니다.

## IMU 없이 노드 동기화 시험

`node_test` 역할은 IMU 센서 없이 120Hz 샘플을 만들어 게이트웨이와 같은 ESP-NOW 패킷 형식으로 전송합니다. 게이트웨이의 시간 동기화와 패킷 재전송 요청에 응답합니다. 샘플 5개를 한 데이터 패킷으로 묶으며, 게이트웨이의 센서 시계 보정 기준 때문에 유효한 센서 시각은 실행 후 약 15초가 지나야 확인할 수 있습니다.

각 테스트 보드의 노드 ID는 1~8 중 서로 다르게 지정하고, 보드마다 별도 빌드 디렉터리를 사용합니다.

    idf.py -B build-node-test-1 -D ESPNOW_ROLE=node_test -D ESPNOW_NODE_ID=1 build
    idf.py -B build-node-test-1 flash monitor

다른 보드는 빌드 디렉터리와 `ESPNOW_NODE_ID`를 해당 ID로 바꿉니다. 실행 중 10초마다 `NODE_TEST_HEALTH` 요약이 출력됩니다. 게이트웨이의 `DATA` CSV에서 `sensor_gateway_us`가 `-1`이 아닌 값으로 바뀌는지 확인하면 센서 시계 보정까지 완료된 것입니다.

8개 노드를 켜면 게이트웨이가 초당 최대 960개의 DATA 행을 출력합니다. UART0 921600 설정에서는 CSV 출력이 병목이 될 수 있으므로 GATEWAY_HEALTH의 `data_print_drops_total`과 각 NODE_HEALTH의 samples를 함께 확인하세요.

프로젝트 구조 변경 전의 빌드 캐시는 `outputs/legacy/firmware_builds/`로 보존했습니다. 캐시에 이전 절대 경로가 있으므로 새 위치에서 빌드 디렉터리를 생성합니다. VS Code ESP-IDF 확장으로 작업할 때에도 이 `boards/esp32` 폴더를 프로젝트로 엽니다.
