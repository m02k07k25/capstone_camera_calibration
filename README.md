# 카메라·IMU 통합 데이터 수집

기본 수집 모드는 USB 카메라 2대와 USB로 연결한 ESP32 게이트웨이 1대를 사용하며 IMU 노드 8대를 기다립니다. 포트나 장비가 부족할 때는 임시 단일 카메라 모드와 `--required-nodes`로 더 적은 노드를 사용해 영상·IMU 원본을 수집할 수 있습니다. 스테레오 3D 복원은 보정된 카메라 2대 세션에만 적용됩니다.

## 코드 구성과 출처

루트에서 `collect_data.py`로 데이터를 수집하고 `motion_demo.py`로 동작을 비교합니다.

```text
collect_data.py                 UI/CLI 실행 진입점
motion_demo.py                  동작 코칭 데모 실행 진입점
config/collection.json          Git으로 공유하는 실제 수집 설정
config/settings.py              설정 기본값·검증·경로 처리
environment/                   의존성 목록과 설치 스크립트
boards/esp32/                  ESP32 노드·게이트웨이 펌웨어와 ESP-IDF 설정
camera/calibration/boards/     인쇄용 ChArUco 보드와 보드 규격
camera/calibration/            ChArUco 검출·카메라별/스테레오 보정
camera/pose_estimation.py      2D 관절 검출
camera/stereo_pose.py          스테레오 3D 복원
models/runtime.py             모델 로딩·실행 장치 선택·추론
models/weights/                로컬 모델 가중치
collection/                   통합 수집·동기화·녹화 후 처리·데스크톱 UI
  cli.py                      명령 파싱·실행
  preview.py                  카메라·IMU 미리보기와 진단 로그
  ui/                         화면·백그라운드 제어·설정 폼·데모
tests/                        가상 장치·보정·기하 검증
data/                         수집 데이터
outputs/                      보정 결과·처리 결과
```

펌웨어는 `hardware_mk`, YOLO·스테레오 코드는 `camera`, ChArUco 코드는 기존 `develop`에서 가져왔습니다. 펌웨어 빌드는 [boards/esp32/README.md](boards/esp32/README.md), 환경 설치는 [environment/README.md](environment/README.md)를 참고하세요.

Python 수집 모듈의 역할과 호출 관계는 [collection/README.md](collection/README.md)에 정리했습니다.

## 데스크톱 수집 UI

```powershell
.\.venv\Scripts\python.exe collect_data.py ui
```

인자 없이 `collect_data.py`를 실행해도 같은 화면이 열립니다. 기존 `calibrate`, `record`, `process` 명령도 사용할 수 있습니다. UI는 Python 기본 Tkinter와 수집 의존성의 Pillow를 사용하며 별도 웹 서버나 계정이 필요하지 않습니다.

1. **장치 · 보정 설정**에서 카메라 번호, 해상도, COM 포트, 보드 크기, 노드별 부착 위치와 저장 폴더를 입력하고 **설정 저장**을 누릅니다. 설정 파일을 바꾸려면 **설정 파일 열기**를 사용합니다.
2. **카메라 확인**으로 두 영상과 실제 FPS, IMU 노드별 수신 속도·시각 동기화·누락을 함께 확인합니다. 영상은 저장하지 않으며 IMU와 시계 진단 로그는 `data/monitor/preview_<시각>/`에 남깁니다. IMU 포트 연결에 실패해도 카메라 영상과 오류 문구는 표시합니다. 별도 `monitor` 프로그램은 먼저 종료해 같은 COM 포트 사용을 피하세요. 미리보기 중 **수집 시작**을 누르면 카메라와 IMU 포트를 해제한 뒤 수집용으로 다시 연결합니다.
3. **카메라 보정 시작**을 누르면 같은 화면에서 ChArUco를 검출하고 이미지 쌍을 자동 저장합니다. 최소 쌍 수를 모으면 **촬영 완료 · 보정 계산** 버튼이 활성화됩니다. 다양한 자세로 20~30쌍 이상 모으는 것을 권장합니다. 중지하면 이전 활성 보정을 유지합니다.
4. 참가자 ID, 동작 이름, 수집 시간을 입력하고 **수집 시작**을 누릅니다. 두 카메라와 IMU 8개가 준비되면 타이머가 시작됩니다. 준비 시간은 수집 시간에 포함하지 않습니다. 실제 FPS, 노드별 동기화/누락 상태와 저장 프레임 수를 표시합니다.
5. **중지 · 파일 마무리**로 종료합니다. 창을 닫아도 먼저 저장 파일을 마무리합니다. **세션 기록**에서 완료/누락/실패 상태, FPS와 오류를 확인하고 세션 폴더를 열 수 있습니다.

카메라 위치·초점 변경이나 USB 재연결 후 장치 순서 변경은 자동 판별하지 못하므로 구도와 보정 상태를 직접 확인하세요. FPS는 요청값과 다를 수 있으며 UI에 실제 수신 속도를 따로 표시합니다. 카메라·시리얼·동기화 오류는 수집을 중단하고 원인을 기록합니다.

장치 없이 화면을 확인하려면 다음 명령을 사용합니다. 데모는 실제 장치 연결과 파일 저장을 하지 않으며, 설정 변경도 메모리에만 적용합니다.

```powershell
.\.venv\Scripts\python.exe collect_data.py ui --demo
```

다른 설정 파일은 `ui --config config/other.json`으로 지정합니다. 작은 화면에서는 대시보드와 설정 화면을 스크롤할 수 있습니다.

## 1. 환경과 장치 설정

기존 가상환경을 사용하거나 `python -m venv .venv`로 만듭니다. 수집만 할 때에는 PyTorch/YOLO가 필요하지 않습니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r environment/requirements-collect.txt
.\.venv\Scripts\python.exe collect_data.py ports
```

실제 사용할 [config/collection.json](config/collection.json)을 Git에 포함합니다. 기본 카메라 0·1 및 제공된 보드를 사용할 때에는 `gateway.port`의 COM 번호를 바꾸면 됩니다. 별도 예제 파일을 복사하거나 `init`을 실행할 필요가 없습니다. `record --port COM8`로 이번 실행의 COM만 덮어쓸 수도 있습니다.

상대 저장 경로는 **설정 파일이 있는 `config/` 폴더** 기준이므로 `../data/sessions`, `../outputs/collection_calibration`, `../camera/calibration/boards`가 프로젝트의 해당 폴더를 가리킵니다. 기본 설정과 모델 경로는 메인 파일 위치로부터 찾으므로 다른 작업 폴더에서 메인을 실행해도 같습니다.

- `cameras.a`, `cameras.b`: 서로 다른 카메라 번호. 기본 0, 1. 순서를 바꾸면 다시 보정합니다.
- `cameras.width/height/fps`: 기본 1920×1080, 30fps. 실제 해상도가 보정값과 다르면 수집을 거부합니다. FPS는 요청값이며 실제 프레임 시각은 CSV에 별도로 저장합니다.
- `gateway.port`: 실제 COM 포트. `record --port COM8`로 실행 시에만 바꿀 수도 있습니다.
- `gateway.baud`: 기본 921600. 네이티브 USB Serial/JTAG는 UART baud를 사용하지 않습니다. USB-to-UART 보드라면 펌웨어 baud와 일치해야 합니다. `hardware_hy`의 460800 설정을 그대로 쓰는 경우 이 값을 변경해야 합니다.
- `nodes.1.mount` ~ `nodes.8.mount`: 실제 센서 부착 위치. 기본 `null`이며 부착 위치를 임의로 가정하지 않습니다. AI 모델 순서는 왼쪽 위팔/아래팔/손, 오른쪽 위팔/아래팔/손, 골반, 가슴입니다. 실제 ID와의 대응을 직접 기록하세요.
- `board`: 실제 출력물의 **칸 수**, 칸 길이(mm), 마커 길이(mm), ArUco 사전. 기존 보드를 쓴다면 실측값과 사전을 일치시킵니다.

`idf.py monitor` 등 같은 COM 포트를 사용하는 프로그램은 종료합니다. 노드 ID는 1~8로 서로 다르게 빌드하고, 재전송 기능을 쓰려면 노드와 게이트웨이 모두 이 브랜치의 펌웨어를 사용합니다.

## 2. ChArUco 인쇄 보드 생성

사용하는 것은 QR처럼 보이는 **ArUco 마커와 체커 패턴을 결합한 ChArUco**입니다. 기본은 7×5칸, 칸 35mm, 마커 24.5mm, `DICT_5X5_100`입니다.

```powershell
.\.venv\Scripts\python.exe collect_data.py board
```

Git에 포함된 `camera/calibration/boards/charuco_board_A4.png`(A4 전체 페이지, 300 DPI)를 A4 가로 **100%/실제 크기**로 인쇄합니다. 용지에 맞추기는 끄고, 상단 100mm 눈금과 칸 크기를 자로 확인합니다. 평평하고 단단한 판에 부착합니다. 보드 설정을 바꾸면 위 명령으로 이 파일과 `board.json`을 다시 생성합니다.

OpenCV의 공식 설명: [ChArUco 검출](https://docs.opencv.org/4.11.0/df/d4a/tutorial_charuco_detection.html).

## 3. 촬영 전 카메라 보정

```powershell
.\.venv\Scripts\python.exe collect_data.py calibrate
```

한 명을 촬영할 실제 카메라 위치·초점·해상도를 먼저 정합니다. 두 카메라에서 같은 보드가 보이도록 위치, 거리, 기울기를 다양하게 바꿉니다. 양쪽의 공통 코너가 안정되면 자동 저장합니다. 각 자세에서 잠시 멈추고 **최소 15쌍, 가능하면 20~30쌍 이상**을 모은 뒤 `Q`/`ESC`를 누릅니다. 단순히 비슷한 자세를 반복한 이미지 수만 늘리지 마세요.

`config/collection.json`의 `calibration.stability_pixels`는 기준 위치에서 허용하는 코너 이동 거리(기본 10px), `stable_seconds`는 유지 시간(기본 1초), `capture_interval_seconds`는 저장 간격(기본 4초)입니다. 이동 허용치를 늘리거나 유지 시간을 줄이면 손떨림에 덜 민감해집니다. 보드는 각 자세에서 멈춘 채 촬영하고, 설정을 바꾸면 프로그램을 다시 실행합니다.

코드는 각 카메라의 내부 파라미터·왜곡과 두 카메라 사이 R/T·rectification·projection을 계산합니다. 최소 이미지 수, 실제 해상도, RMS 기준(기본 2px)을 통과해야 `active.json`을 갱신합니다. 이전 촬영 이미지를 덮어쓰지 않으며, 실패하면 이전 활성 보정은 보존됩니다. 새 보정 결과와 기존 활성 보정의 경로를 확인하세요.

카메라 위치·초점·줌·순서를 바꾸면 다시 보정합니다. 프로그램은 인덱스/해상도/설정 변경은 검사하지만, 카메라를 물리적으로 움직였는지 또는 USB 재연결로 장치 순서가 바뀌었는지는 감지할 수 없습니다. 서로 다른 해상도나 오래된 체커보드 보정 파일을 자동 재사용하지 않습니다.

이미 촬영한 ChArUco 이미지로 재계산할 수도 있습니다. 지정 폴더 아래에 같은 이름의 이미지가 `camera_a/`, `camera_b/`에 있어야 합니다.

```powershell
.\.venv\Scripts\python.exe collect_data.py calibrate --images data/my_charuco_pairs
```

## 4. 카메라·IMU 동시 수집

실시간으로 장치를 먼저 확인하려면 프로젝트 폴더의 `monitor_devices.cmd`를 더블클릭하거나 다음 명령을 실행합니다.

```powershell
.\.venv\Scripts\python.exe collect_data.py monitor
```

별도 창에 두 카메라 영상과 실제 해상도·FPS, 게이트웨이 동기화 응답, 노드 ID별 수신·시각 동기화 상태와 샘플 수가 표시됩니다. 기본 요청 해상도는 640×480이며, 드라이버가 다른 해상도를 선택하면 실제 값을 표시합니다. 스테레오 보정 파일이나 모든 노드가 없어도 계속 열려 있습니다. 영상 녹화는 하지 않고 `data/monitor/`에 진단용 시리얼 로그와 `status.json`을 남깁니다. `--single-camera`, `--required-nodes 2`, `--port COM10`, `--width 1920 --height 1080`으로 확인 구성을 지정할 수 있습니다. `종료` 버튼이나 `Esc`로 닫으면 장치를 해제합니다. 수집 명령을 실행하기 전에 확인 창을 닫으세요.

확인 화면에서 카메라 프레임 읽기가 연속 실패하면 해당 영상에 오류를 표시하고 2초 간격으로 다시 연결합니다. 창 크기를 바꾸면 두 영상이 각 영역 안에 맞춰집니다.

```powershell
.\.venv\Scripts\python.exe collect_data.py record --duration 60 --subject-id P01 --action shoulder_flexion
```

이번 촬영에서 보정부터 이어서 하려면 `record --calibrate --duration 60`을 사용합니다.

기본은 8개 노드가 준비된 뒤 녹화를 시작합니다. `--required-nodes N`으로 시작/유지에 필요한 유효 노드 수를 1~8 사이에서 지정할 수 있습니다. 노드는 센서 시각과 PC↔게이트웨이 시계 동기화가 유효해야 셉니다. 시각이 무효인 샘플이 잠깐 섞여도 `gateway.invalid_grace_seconds`(기본 1초)보다 길게 이어질 때만 노드를 잃은 것으로 판단합니다. 무효 샘플은 `imu_raw.csv`에 `sample_time_valid=0`으로 남습니다. `--duration`은 **준비 완료 이후**의 길이입니다. 펌웨어 센서 시계 보정에 최소 약 15초가 걸리며 기본 준비 제한 시간은 60초입니다. `--duration`을 생략하면 `Q`/`ESC` 또는 `Ctrl+C`까지 수집합니다. `--no-preview`로 화면 표시를 끌 수 있습니다.

### 임시 단일 카메라 수집

스테레오 보정이 없거나 카메라 한 대만 연결된 상태에서 영상과 IMU 원본을 확인하려면 다음 모드를 사용합니다.

```powershell
.\.venv\Scripts\python.exe collect_data.py record --single-camera --required-nodes 2 --port COM8 --duration 60 --subject-id P01 --action temporary_check
```

`--port` 값은 실제 게이트웨이 COM 포트로 바꾸세요. 이 모드는 설정의 `cameras.a`만 열고 스테레오 보정 파일을 요구하지 않습니다. 동기화된 노드 2대가 준비되고, 녹화 중에도 최소 2대가 유효한 동안 영상을 기록합니다. `--required-nodes`는 단일 카메라 모드 없이도 사용할 수 있으며, 생략하면 기존처럼 8대를 요구합니다.

단일 카메라 세션에는 `camera_a.avi`, `camera_a_frames.csv`, IMU/게이트웨이 로그와 `session.json`이 저장됩니다. 스테레오 3D 후처리는 적용되지 않으며, `process` 명령은 단일 카메라 세션에 명시적 오류를 반환합니다. 단일 카메라 모드에서는 `--calibrate`를 사용할 수 없습니다.

카메라별 획득 스레드·영상 저장 스레드와 시리얼 스레드가 독립적으로 실행됩니다. 수집 중에는 YOLO를 실행하지 않습니다. 영상 저장 큐 초과는 프레임 누락으로 기록하고 수집을 계속합니다. 카메라·시리얼 오류, 게이트웨이 재시작, 허용 시간을 초과한 IMU 유실은 수집을 중단합니다. IMU 원본과 실패 원인은 남습니다. 자동 재연결로 서로 다른 장치 시계를 하나의 연속 기록에 섞지 않습니다.

```text
data/sessions/session_<UTC 시각>/
  session.json                설정, 보정 파라미터 사본, 사람/동작, 시작·종료 시각, 코드 해시, 통계/오류
  camera_a.avi                카메라 A 원본 해상도 MJPG 영상
  camera_b.avi                스테레오 모드에서만 저장되는 카메라 B 영상
  camera_a_frames.csv         영상 프레임 인덱스, grab 전후·retrieve 완료 시각
  camera_b_frames.csv         스테레오 모드에서만 저장
  imu_raw.csv                 노드별 raw 가속도·자이로, 센서/보드/호스트 시각
  clock_sync.csv              PC_SYNC 왕복 시각과 채택/거부 여부·시계 모델
  gateway_raw.log             수신한 시리얼 바이트 그대로
  gateway_health.jsonl        펌웨어 GATEWAY_HEALTH/NODE_HEALTH 구조화 기록
  calibration.json            스테레오 보정 전체 파라미터(내부·왜곡·R/T·투영, RMS, mm 단위) 사본
  calibration_stereo.npz      process가 쓰는 스테레오 보정 사본 (calibration/stereo.npz와 동일)
  calibration/                스테레오 모드에서 사용한 보정 원본 6개와 해시 (단일 카메라 모드 제외)
```

스테레오 보정은 `calibration/`, 영상 옆의 `calibration.json`·`calibration_stereo.npz`, `session.json`의 `calibration`에 일부러 중복 저장합니다. 위 파일은 전부 분석에 필요한 한 세트이므로, 공유할 때는 파일을 골라 올리지 말고 세션 폴더를 통째로 압축해 보내세요. `process`는 `calibration/`이 없으면 영상 옆 사본을 해시 확인 후 사용합니다.

MJPG AVI는 손실 압축입니다. 프레임별 CSV의 `video_frame_index`가 해당 영상의 0부터 시작하는 인덱스입니다. AVI 재생 FPS나 프레임 번호로 촬영 시각을 역산하지 마세요. 호스트가 관측한 프레임만 셀 수 있으며 카메라 내부·USB 단계에서 이미 유실된 노출을 모두 검출할 수는 없습니다. 스테레오 모드에서 두 1080p 영상과 IMU를 함께 기록할 디스크 여유 공간/처리량을 확인하세요.

`imu_raw.csv`는 `warmup`, `record`, `drain` 구간을 보존합니다. 종료 시 지연 도착하는 IMU를 위해 약 0.3초 더 읽습니다. 분석 구간은 `session.json`의 시작/종료 시각으로 정합니다. `sensor_gateway_us=-1` 또는 PC 시계 모델이 준비되지 않은 샘플은 `sample_time_valid=0`이며 추정 시각을 채우지 않습니다. 한 데이터 패킷에 샘플이 여러 개 있으므로 `packet_seq`만으로 샘플 중복 제거를 하면 안 됩니다.

시계 모델은 PC 요청 전송·응답 수신 시각과 보드 요청 수신·응답 전송 시각으로 왕복 지연을 계산하고, 낮은 지연의 관측을 이용합니다. 충분한 시간 구간이 모이면 시계 속도 차이도 추정합니다. `sample_host_estimate_ns`는 재현 가능한 **온라인 추정값**입니다. 모든 원래 시각을 보존하므로 후처리에서 재계산할 수 있습니다. 이 값은 통신 지연 대칭을 가정하며 카메라의 실제 노출 시각이나 하드웨어 동기화를 보장하지 않습니다.

`session.json`의 `quality_flags`, 노드별 gap과 `gateway_health.jsonl`의 FIFO/큐 누락을 함께 검사합니다. 알려진 누락이 있으면 상태는 `complete_with_gaps`입니다. 펌웨어 진단은 10초 구간 단위여서 녹화 시작과 겹치는 구간의 문제도 표시될 수 있습니다. 상태가 `complete`여도 실제 장치의 모든 노출·샘플 보존을 입증한 것은 아닙니다.

`session.json`의 `imu_nodes`에는 노드별 펌웨어 빌드와 IMU 측정 범위(`fw_build`, `gyro_fs_dps`, `accel_fs_g`)가 저장됩니다. V4 노드 펌웨어가 heartbeat로 보고한 값이며, raw 값을 물리 단위로 바꿀 때 이 값을 씁니다. 측정 범위가 보고되지 않거나(V3 이하 펌웨어), 노드끼리 펌웨어가 다르거나, `nodes.N.mount`가 비어 있으면 `warnings`에 기록하고 수집 종료 시 출력합니다. 상태값에는 영향을 주지 않습니다.

## 5. 저장한 영상에서 YOLO 3D 복원

YOLO가 필요한 경우 추가 의존성을 설치합니다. 기존 CUDA용 PyTorch 환경이 있다면 그대로 사용합니다. 모델 가중치는 `models/weights/yolo26n-pose.pt`에 있어야 합니다. 모델 코드는 Git으로 공유하고 가중치는 로컬에 보관합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r environment/requirements.txt
.\.venv\Scripts\python.exe collect_data.py process --session data/sessions/SESSION_NAME --device auto
```

두 영상의 `grab_end_ns`를 기준으로 기본 20ms 이내의 가까운 프레임을 순서대로 한 번씩 대응시킨 뒤, 기존 `camera` 브랜치의 YOLO 검출·삼각측량을 실행합니다. 시차가 큰 프레임은 대응시키지 않습니다. 실제 노출 시차를 교정한 것은 아닙니다. 결과는 `derived/pose_<시각>/poses.jsonl`에 2D 관절·confidence, 유효성 mask를 포함한 COCO-17 3D(mm), 사용 프레임·시각으로 저장됩니다. `--limit 100`으로 일부만 처리할 수 있습니다.

새 수집 후처리는 관측 COCO-17을 저장합니다. 기존 `python -m camera.stereo_pose live`의 Body24는 관절 이름/표시용 근사이며 실제 SMPL 피팅이 아닙니다. 또한 `data-ai` 모델의 60 Hz 가속도·각속도·방향 입력으로 연결하려면 raw 단위 변환, 바이어스/부착 축 보정, 방향 추정과 재표본화가 별도로 필요합니다. 이 수집기는 raw 값을 보존하며 방향이나 물리 단위를 추측하지 않습니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

합성 ChArUco 영상으로 내부·스테레오 보정/해시 검증을 확인하고, 가상 카메라·8개 시리얼 노드로 실제 AVI/CSV 저장, 시각 대응, 노드 누락 시 시작 거부, 저장 과부하 처리를 검사합니다. 실제 장치 2대·IMU 8대의 처리량과 노출 시차는 현장에서 별도로 확인해야 합니다.

인쇄용 세로 A4 PDF는 `camera/calibration/boards/charuco_board_A4.pdf`에 있습니다. 실제 크기 100%로 인쇄하고 100mm 눈금과 35mm 칸을 확인하세요.

노트북에서 장비 일부만 사용할 때는 수집 UI의 **단일 카메라 수집**과 **필요 IMU 노드 수**를 선택하세요. 단일 카메라 모드에서는 스테레오 보정을 요구하지 않습니다. 카메라 확인도 선택한 단일 카메라 모드를 따릅니다.

## 동작 코칭 데모

자세 특징, DTW 시점 대응, 구간별 속도 조절 및 리뷰 생성 과정은 [동작 매칭 보고서](MOTION_MATCHING_REPORT.md)에 정리했습니다.

다른 PC에서는 `collect_data` 브랜치를 복제합니다.

```bash
git clone --branch collect_data https://github.com/m02k07k25/capstone_camera_calibration.git
cd capstone_camera_calibration
```

데모는 포함된 추론용 IMU 모델 `outputs/models/imu_fixed_demo_real42_60hz.pt`와 부착 보정 파일
`config/common_mount_calibration.json`을 기본값으로 사용합니다. 센서 부착 위치나 방향이 달라지면
새 부착 상태에 맞는 보정 파일을 데모 설정에서 지정합니다. 연결 전에 새 PC의
게이트웨이 포트와 카메라 번호를 맞춥니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r environment/requirements-demo.txt
.\.venv\Scripts\python.exe motion_demo.py --open
```

Linux에서는 다음과 같이 실행합니다.

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r environment/requirements-demo.txt
./.venv/bin/python motion_demo.py --open
```

브라우저에서 `http://127.0.0.1:8765`로 열 수 있습니다. **전문가 기록 → 연결 → 자세 피드백** 순서로
사용하며, 기존 촬영분에서는 **세션 불러오기**로 동작 한 번에 해당하는 구간을 지정할 수 있습니다.
관절 카드의 화살표가 팔을 움직일 방향을 보여주며,
카드를 누르면 그 장면으로 이동합니다.

전처리된 IMU 파일로 CLI 추론을 실행하려면 가상환경에서 다음 명령을 사용합니다.

```bash
python -m capstone_imu predict --model outputs/models/imu_fixed_demo_real42_60hz.pt --input input_imu.npz --output outputs/predictions/pose.npz --device cpu --stride 150
```

`input_imu.npz`에는 60 Hz로 전처리한 입력 파일의 경로를 지정합니다. 학습 데이터와 원본 수집 세션은
이 브랜치에 포함하지 않습니다.

전문가 기록과 사용자 기록은 자세 분석이 끝나면 자동으로 보관됩니다. **전문가 불러오기**와
**사용자 불러오기**의 기록 목록에서 원본 세션과 저장된 기록을 고릅니다. **전체 기록**으로 찾거나
폴더로 좁힐 수 있으며, `train_data`의 왼팔·오른팔 같은 하위 폴더는 동작별로 묶어 표시합니다.
마지막 폴더 선택은 역할별로 기억합니다.
양쪽에서 같은 세션과 구간을 선택해 비교할 수 있습니다. 전문가 기록에는 저장 이름을 지정할 수 있습니다.
불러오기의 기본 구간은 0~8초입니다. 녹화가 먼저 끝나면 실제로 기록된 구간을 사용합니다.
비교할 두 동작을 불러오면 같은 동작 단계에 맞춰 반복 재생하고, 전문가와 사용자의 시각을 따로 표시합니다.
**배속**은 함께 재생하는 속도를 바꿉니다. **원본 속도로 보기**는 각 기록의 시간으로 돌아갑니다.
전문가는 초록색, 사용자는 파란색으로 한 화면에 겹쳐 표시합니다. 분석이 끝나면 가장 뚜렷한 관절별
수정 구간을 사용자 재생 시각순으로 정리합니다. 리뷰 항목을 누르면 해당 자세에 멈춥니다.
카메라 2대 모드에서 **설정**의 자동 정렬을 켜면 시작과 끝이 관측된 동작 1회 안에서 자세를 매칭합니다.
**피드백 민감도**도 설정에서 조절할 수 있습니다.

전문가 쪽 **리스트**에서는 기존 수집 세션의 구간을 순서대로 추가해 반복 사용할 수 있습니다.
리스트는 데모 출력 폴더의 `lists/` 아래에 저장합니다. 불러온 뒤 **이전**과 **다음**으로 동작을 고릅니다.

**수집** 탭은 기존 수집기와 같은 형식으로 카메라 2대와 IMU 8개의 원본을 같은 세션에 저장합니다.
**연결**을 누르면 카메라 A/B의 프레임, 미수신 IMU 노드 번호, 마지막으로 활성화한 스테레오 보정을 확인합니다.
현재 설정과 보정이 맞고 모든 장치가 준비되면 **수집 시작**이 활성화됩니다. 수집기는 장치를 다시 열고
동기화를 확인한 뒤 저장을 시작합니다. 수집 화면에서 저장한 전문가 동작도 재생할 수 있습니다.

수집 세션은 `data/sessions` 아래에 날짜나 동작별로 정리할 수 있습니다. 추론 화면에서 직접 녹화한 카메라·IMU 원본은
`data/demo_recordings/`에 저장합니다. 기존 `outputs/motion_feedback/recordings/`도 불러올 수 있으며,
세션 폴더 이름을 유지해 옮기면 기존 리스트에서도 계속 찾을 수 있습니다. 분석한 전문가·사용자 동작은
`outputs/motion_feedback/`에 보관합니다. 재생 화면에서는 오른팔이 오른쪽으로 보이도록 좌우를 반전합니다.

- **IMU** 모드는 8개 센서와 게이트웨이를 사용합니다. 첫 3초 동안 차렷을 유지하고 기록 신호를
  기다리세요. 관절 회전도 저장되며, 피드백에서는 어깨·팔꿈치 각도와 몸통을 맞춘 뒤의 손목 사이 거리를 비교합니다.
  앞뒤 SMPL 자세가 확인되면 최대 3초의 공백을 관절 회전으로 보간합니다. 공백에 표시된 자세는 재생용입니다.
- **카메라 1대**는 영상 평면에서 본 각도를 비교합니다. 전문가와 사용자를 같은 카메라 위치·방향에서
  촬영하세요.
- **카메라 2대**는 스테레오 보정과 같은 카메라 순서·해상도가 필요합니다. 저장 세션을 불러오면
  그 세션에 보존한 보정을 사용합니다.

카메라 1대와 2대 모두 관절의 앞뒤 관측이 0.7초 이내면 그 사이를 보간해 재생합니다. 더 긴 누락에는
가까운 관측 자세를 최대 0.25초 동안 유지합니다. 피드백 점수는 관측된 자세로 계산합니다.

별도 **설정** 창에서 포트, 카메라 번호, 모델과 보정 파일을 지정합니다. Windows 노트북으로
옮길 때에는 이 저장소의 수집 코드와 학습 코드, 실측 파인튜닝 `.pt`, IMU 공통 보정 JSON을 복사하고,
카메라 모드에는 로컬 YOLO pose 가중치도 준비합니다.

### Windows 수집 시각 및 일시 누락 처리

PC 수집·동기화 시각은 `time.perf_counter_ns()`를 사용합니다. CSV와 세션의 기존 `*_monotonic_ns` 필드 이름은 호환성을 위해 유지하며, 같은 실행에서 모두 이 시계를 사용합니다.
수집 시작에는 선택한 수만큼 동기화된 IMU가 필요합니다. 시작 후 준비된 노드가 부족해져도 `gateway.loss_grace_seconds`(기본 10초) 동안 계속 기록합니다. 회복하면 계속 수집하며, 연속 유실이 허용 시간을 넘거나 게이트웨이가 재시작되면 중단합니다.
영상 저장 큐가 가득 차면 해당 프레임을 건너뛰고 `queue_overflows`에 집계합니다. 저장한 프레임의 CSV 인덱스·시각은 유지합니다. 누락은 `session.json`의 `imu_loss_events`, `quality_flags`, `complete_with_gaps` 상태에 기록하며, 동기화되지 않은 IMU 행은 `sample_time_valid=0`으로 남깁니다.
