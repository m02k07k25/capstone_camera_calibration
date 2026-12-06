# AMASS 기반 IMU → SMPL24 자세 추정

AMASS 모션 데이터와 SMPL 신체 모델을 이용해 가상 IMU 신호를 만들고, 8개 IMU 신호로부터 SMPL 24개 관절의 회전을 추정하는 프로젝트입니다.

- 입력: 8개 센서의 가속도·각속도·방향 정보, 50Hz
- 모델: 2층 양방향 LSTM
- 출력: 프레임별 24개 관절 회전행렬과 SMPL 축각 자세 72개 값

## 프로젝트 구조

실행 명령은 저장소 루트에서 python -m capstone_imu <명령> 형식으로 사용합니다.

~~~text
capstone_imu/
|-- core/        SMPL24 관절 정의, 회전 변환, 순전운동학
|-- data/
|   |-- amass/   AMASS 모션 선별 및 가상 IMU 데이터 생성
|   |   |-- legacy/ 이전 데이터 생성 코드
|   |-- imu/     센서 배치, 신호 계산, 재표본화
|   |-- rehab/   재활 동작 생성 및 데이터셋 조립
|-- training/    학습용 구간 분할과 모델 학습
|-- inference/   학습된 모델의 추론
|-- validation/  데이터 및 자세 라벨 검증
|-- tools/       데이터 확인과 시각화 도구
~~~

데이터·모델·학습 흐름을 관리하는 부분은 클래스로 구성했습니다. 회전 변환처럼 상태가 없는 계산은 함수로 유지했습니다.

| 클래스 | 역할 |
|---|---|
| AMASSVirtualDatasetBuilder | AMASS 모션을 가상 IMU 데이터로 변환하고 SMPL 모델을 재사용 |
| IMUSMPL24Model | IMU 입력에서 24개 관절 회전을 추정 |
| IMUSMPL24Trainer | 학습 배치와 에폭 처리 |
| IMUSMPL24Predictor | 학습된 모델로 자세 추정 |
| SequenceWindowDataset | 학습용 시퀀스 구간 제공 |
| GroupedBatchSampler | 한 시퀀스 단위로 학습 배치 구성 |

## 필요한 데이터와 모델

AMASS에서 받은 파일을 압축 해제해 데이터셋·사람·동작 폴더 구조를 유지한 채 아래 경로에 둡니다.

~~~text
data/raw/AMASS/
|-- ACCAD/
|-- BioMotionLab_NTroje/
|-- KIT/
~~~

SMPL for Python 다운로드에 포함된 모델 파일은 다음 이름으로 둡니다.

~~~text
models/smpl/
|-- SMPL_NEUTRAL.pkl
|-- SMPL_FEMALE.pkl
|-- SMPL_MALE.pkl
~~~

SMPL 모델 파일과 AMASS 데이터는 별도로 제공되는 라이선스 자료입니다. 저장소에는 포함하지 않으며, 사용 조건을 확인해야 합니다.

## 설치

Python 3.10 이상을 사용합니다. Python 2.7은 필요하지 않습니다. Windows PowerShell에서 저장소 루트로 이동한 뒤 실행합니다.

~~~powershell
python -m venv .venv
& .venv/Scripts/Activate.ps1
python -m pip install --no-build-isolation --no-deps chumpy==0.70
python -m pip install -r requirements-ai.txt
~~~

Chumpy는 구형 SMPL v1.1 PKL 파일을 읽기 위한 호환 패키지입니다. 데이터 생성기가 Python 3 환경에서 필요한 호환 처리를 수행합니다.

## AMASS 가상 IMU 데이터 생성

먼저 AMASS 동작을 검색하고 학습 후보 목록을 만듭니다.

~~~powershell
python -m capstone_imu amass-select --amass-root data/raw/AMASS
~~~

후보 목록을 사용해 가상 센서 신호와 SMPL 관절 회전 라벨을 생성합니다.

~~~powershell
python -m capstone_imu amass-build --amass-root data/raw/AMASS
~~~

기본 설정은 어깨 움직임을 기준으로 추천된 동작을 사용합니다. 추천 동작이 부족할 때는 유효한 전체 동작을 사용할 수 있습니다.

~~~powershell
python -m capstone_imu amass-build --amass-root data/raw/AMASS --include-all
~~~

생성 결과는 **outputs/amass_dataset_v1/**에 저장됩니다. 시퀀스마다 50Hz 가상 IMU, 24개 관절의 로컬·글로벌 회전, 관절 위치, SMPL 기준 관절 위치가 포함됩니다. 원본에 손 관절 라벨이 없는 동작은 손 관절 회전을 중립값으로 둡니다.

생성된 데이터를 검사합니다.

~~~powershell
python -m capstone_imu amass-validate --data-dir outputs/amass_dataset_v1
~~~

## 학습용 분할 및 모델 학습

5초(250프레임) 길이의 겹치지 않는 창을 만들고, 사람/원본 그룹이 train·validation·test 사이에 섞이지 않도록 분할 매니페스트를 작성합니다.

~~~powershell
python -m capstone_imu windows --data-dir outputs/amass_dataset_v1 --output-dir outputs/training_windows_v1 --target-windows 10000 --seed 42
~~~

분할 목록은 **outputs/training_windows_v1/train.csv**, **validation.csv**, **test.csv**에 저장됩니다. 목표보다 사용 가능한 창이 적으면 있는 만큼만 사용하며, 창을 복제해 수를 채우지 않습니다.

모델 학습은 다음 명령으로 시작합니다.

~~~powershell
python -m capstone_imu train --data-dir outputs/amass_dataset_v1 --output outputs/models/imu_smpl24_rotations.pt
~~~

학습 중 상체 관절 회전 오차와 순전운동학 관절 위치 오차를 확인하고, 가장 좋은 검증 결과를 모델 파일에 저장합니다. 학습된 BiLSTM과 TCN 체크포인트는 아래 실험 결과에 기록했습니다.

10,000개 창은 데이터 규모 목표이며 정확도 보장은 아닙니다. 실제 사용 전에는 홀드아웃 사람 데이터에서 성능을 확인해야 합니다.

## 자세 추론

학습된 모델과 가상 IMU 시퀀스를 입력으로 사용합니다.

~~~powershell
python -m capstone_imu predict --model outputs/models/imu_smpl24_rotations.pt --input outputs/amass_dataset_v1/amass_00001_imu.npz --output outputs/predictions/amass_00001_smpl24.npz
~~~

결과 파일에는 아래 정보가 저장됩니다.

- joint_local_rotations: [T, 24, 3, 3] 로컬 회전행렬
- joint_global_rotations: [T, 24, 3, 3] 글로벌 회전행렬
- smpl_pose_axis_angle: [T, 72] SMPL 축각 자세

SMPL 축각 자세에서 첫 3개 값은 루트의 global_orient이며, 나머지 69개 값은 23개 관절의 로컬 회전입니다.

## 재활 동작 데이터

기존 어깨 재활 동작 템플릿을 생성하고 데이터셋으로 조립하려면 다음 명령을 실행합니다.

~~~powershell
python -m capstone_imu rehab-templates
python -m capstone_imu rehab-build
python -m capstone_imu rehab-combine
~~~

## 생성 파일 관리

AMASS 원본 데이터, SMPL 모델 파일, 생성된 NPZ와 학습 중간 산출물은 저장소에 커밋하지 않습니다. 실험 재현과 추론을 위해 최종 BiLSTM·TCN 체크포인트만 `outputs/models/`에 포함합니다.

## 실험 결과

2026-10-05 기준으로 BiLSTM과 TCN을 같은 데이터 분할에서 각각 80에폭 학습했습니다. 입력은 8개 가상 IMU의 가속도·각속도·방향(센서당 12개, 총 96개 특성)이고, 출력은 SMPL 24관절 회전입니다.

| 항목 | BiLSTM | TCN |
|---|---:|---:|
| 학습 파라미터 | 2,375,824 | 2,430,352 |
| 최고 검증 에폭 | 77 | 77 |
| 테스트 상체 회전 오차 | 7.36° | 7.42° |
| 테스트 상체 관절 위치 오차 | 31.5 mm | **28.8 mm** |
| 테스트 전체 회전 오차 | **6.63°** | 6.64° |
| 테스트 전체 관절 위치 오차 | 33.5 mm | **32.8 mm** |
| 테스트 하체 회전 오차(참고) | 7.50° | 7.47° |
| 테스트 하체 관절 위치 오차(참고) | **53.3 mm** | 54.2 mm |

학습에는 유효 시퀀스 4,614개에서 확보한 비중복 5초 구간 10,000개를 사용했습니다. train/validation/test는 원본 사람 그룹 단위로 분리했고, 두 체크포인트의 실제 분할 목록이 일치하는 것을 확인했습니다.

두 모델의 회전 오차는 거의 같고, TCN의 상체 관절 위치 오차는 BiLSTM보다 약 2.7 mm 낮았습니다. 두 모델 모두 80에폭 제한에 도달했고 최고 검증 결과는 77에폭에서 나왔습니다. 이후 3에폭만 개선되지 않아 설정된 10에폭 조기종료 조건은 충족하지 않았습니다. 검증 오차는 후반에 정체되는 경향을 보였지만, 조기종료 기준으로 완전한 포화를 확인한 실험은 아닙니다.

TCN은 256채널, dilation `[1, 2, 4, 8, 16, 32]`의 팽창 합성곱 모델입니다. 같은 데이터로 다시 학습하려면 다음을 실행합니다.

~~~powershell
python -m capstone_imu train-tcn --data-dir outputs/amass_dataset_v1 --output outputs/models/imu_smpl24_tcn_rotations.pt --device cuda --channels 256 --epochs 80 --seed 42
~~~

최종 체크포인트는 `outputs/models/imu_smpl24_rotations.pt`(BiLSTM)와 `outputs/models/imu_smpl24_tcn_rotations.pt`(TCN)입니다. AMASS 원본과 생성된 학습 NPZ는 라이선스 및 용량 때문에 저장소에 포함하지 않습니다.

### 실측 대비 증강 옵션 (선택)

2026-11-05 실측 분석(`docs/real_data/report_20261105_ko.md`)에서 사전학습 모델이 월드 방위·센서 부착 오차에 민감했습니다. `train`/`train-tcn`에 아래 옵션을 켜면 학습 배치에만 증강을 적용합니다. 기본값은 모두 꺼져 있어 기존 결과와 동일합니다.

~~~powershell
# 가상 센서를 실제 부착 위치로 옮겨 가속도만 다시 계산(AMASS 원본·SMPL 불필요, 라벨·방향·각속도는 그대로)
python -m capstone_imu.data.amass.resynth_sensors --input outputs/amass_dataset_v1 `
  --output outputs/amass_dataset_v2_realpos --placement random
python -m capstone_imu train --data-dir outputs/amass_dataset_v2_realpos --output outputs/models/imu_smpl24_realpos.pt `
  --aug-rot-max-deg 10 --aug-tissue-gain 0.15 --aug-noise-frac 0.1 --aug-noise-lowpass --aug-chest-dropout 0.3
~~~

- `--aug-yaw`: 창마다 월드 yaw를 무작위 회전(루트 회전·관절 위치 라벨도 함께 회전)
- `--aug-mount-deg`: 센서 부착 각도 오차(표준편차, 도)
- `--aug-noise`: 가속도·각속도 노이즈와 창별 바이어스
- `--aug-chest-dropout`: 가슴 센서를 골반 센서로 대체할 확률(가슴 노드 없이 수집할 때 대비)
- `--aug-rot-max-deg`: 창·센서마다 고정된 회전(축 무작위, 각도 0~값 균등). 실측에서 카메라 대비 전완 3~6°, 상완 10~16°
- `--aug-noise-frac`: 가속도·각속도 백색 노이즈, 표준편차가 채널 학습 표준편차의 0~값 배. 실측 정지 노이즈는 0.4~3%
- `--aug-noise-lowpass`: 위 노이즈를 실제·가상 신호처럼 약 6 Hz로 대역 제한
- `--aug-tissue-gain`: 피부 위 센서 미끄러짐. 분절이 움직인 만큼 센서가 최대 값 비율로 덜/더 돌아감(상완 기준, 나머지 0.35배)
- `resynth_sensors --placement random`: 상완 25~75 % 지점 바깥면, 전완 30~70 % 손등 쪽, 손등, 천골, 흉골에 시퀀스마다 무작위 배치

실측 데이터 파인튜닝은 `capstone_imu/real/README_ko.md`를 참고하세요.
