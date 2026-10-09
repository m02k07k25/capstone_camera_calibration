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

역할을 바꾼 뒤에는 idf.py flash monitor로 플래시하고 로그를 확인할 수 있습니다. 게이트웨이의 CSV 출력은 UART_NUM_0 콘솔을 사용합니다.

## 기본 하드웨어 설정

- ESP-NOW 채널: 1
- 노드 ID 기본값: 1 (main/espnow_node.c의 NODE_ID를 노드마다 다르게 설정)
- IMU I2C: 포트 0, SDA GPIO 8, SCL GPIO 10, 주소 0x6B

노드를 여러 대 사용할 때는 각 노드의 ID가 겹치지 않게 펌웨어를 설정하세요.
