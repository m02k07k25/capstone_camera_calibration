# ESP-NOW IMU 펌웨어

이 저장소에는 ESP32-C3 기반 IMU 수집 펌웨어만 둡니다.

- main/espnow_node.c: I2C IMU FIFO를 읽어 ESP-NOW로 전송하는 노드 펌웨어
- main/espnow_gateway.c: 노드 패킷 수신, 시간 동기화, UART CSV 출력 게이트웨이 펌웨어
- main/imu_test.c: ESP-NOW 없이 IMU FIFO를 읽어 센서 샘플 수와 raw 값을 확인하는 테스트 펌웨어

## 빌드

ESP-IDF 환경을 활성화한 뒤 저장소 루트에서 실행합니다. 기본 역할은 node입니다.

    idf.py set-target esp32c3
    idf.py -D ESPNOW_ROLE=node build

게이트웨이는 역할을 바꿔 빌드합니다.

    idf.py -D ESPNOW_ROLE=gateway build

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
- 노드 ID 기본값: 1 (main/espnow_node.c의 NODE_ID를 노드마다 다르게 설정)
- IMU I2C: 포트 0, SDA GPIO 8, SCL GPIO 10, 주소 0x6B

노드를 여러 대 사용할 때는 각 노드의 ID가 겹치지 않게 펌웨어를 설정하세요.
