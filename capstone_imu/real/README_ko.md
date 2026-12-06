# 실측 데이터 파인튜닝 파이프라인 (`capstone_imu.real`)

AMASS 가상 IMU로 사전학습한 BiLSTM/TCN을 **실제 착용 IMU + 스테레오 카메라 라벨**로 추가학습(파인튜닝)하고 평가하는 코드입니다.
2026-11-05 첫 실측 세션(60초, 팔 앞으로 들기 4회, 노드 7개)을 기준으로 만들었고, 다음 세션부터는 `prepare` → `train_real` 두 단계로 사용합니다.

## 모듈

| 파일 | 역할 |
|---|---|
| `session.py` | `imu_raw.csv` 로드, LSM6DSV16X raw → SI 단위(기본 ±125 dps / ±2 g, 펌웨어 기본값), 센서 시계 기반 시간축 |
| `imu_preprocess.py` | 6축 Mahony 자세 필터, IMU-only 캘리브레이션(N-pose 중력 + 첫 동작 회전축), 모델 입력(가속도·각속도·6D 자세, 50 Hz) 생성 |
| `video_pose2d.py` | AVI 전 프레임 YOLO 2D 관절(COCO-17) 추출 |
| `stereo_selfcal.py`, `stereo_joint.py` | ChArUco 보정이 없을 때 사람 관절 + 스크린 소실점으로 스테레오 자기보정 (2026-11-05 세션 전용 대체 수단) |
| `labels3d.py` | 삼각측량, 중력 정렬 월드 좌표계(z=위, x=초기 정면) |
| `calib_camera.py` | 카메라 라벨로 센서 부착 축·방위 보정(“제대로 된 캘리브레이션 자세”의 대용 실험) |
| `evaluate.py` | 뼈 방향 오차, 거상각(elevation) 오차, 팔꿈치 각도 오차, 어깨 기준 팔 관절 위치 오차 |
| `finetune.py` | 뼈 방향 코사인 손실 + 라벨 없는 관절 distillation 파인튜닝, yaw/노이즈 증강 |
| `run_cv.py`, `robustness.py`, `figures.py` | 2026-11-05 세션 실험(반복 단위 교차검증, 강건성, 그림) |
| `prepare.py`, `train_real.py` | **다음 세션용 범용 도구** |
| `smpl_template.py` | SMPL neutral 기본 자세 관절(근사값, FK용) |

## 다음 세션 사용법

`python -m capstone_imu real-prepare …` / `python -m capstone_imu real-train …`도 아래 모듈 명령과 같습니다.

1. 수집 시 `config/collection.json`의 `nodes.N.mount`에 모델 센서 이름(`left_upper_arm`, `left_forearm`, `left_hand`, `right_upper_arm`, `right_forearm`, `right_hand`, `pelvis`, `chest`)을 기록합니다.
2. 녹화 시작 직후 **N-pose 3초(차렷, 손바닥이 허벅지를 향함) → 팔을 옆으로 들어 T-pose 3초 → N-pose 3초**를 수행합니다.
3. `collect_data.py process`로 스테레오 3D 관절(`derived/pose_*/poses.jsonl`)을 만듭니다(가능하면 큰 YOLO 모델 사용).
4. 준비 파일 생성:

```powershell
python -m capstone_imu.real.prepare --imu data/sessions/S/imu_raw.csv --session-json data/sessions/S/session.json `
  --poses data/sessions/S/derived/pose_X/poses.jsonl --mapping config `
  --static 0 3 --calib-window 3 6 --calib-motion abduction --exclude-before 9 `
  --output outputs/prepared/S.npz
```

IMU 측정 범위는 V4 노드 펌웨어가 보고해 `session.json`의 `imu_nodes`에 저장되므로 자동으로 읽습니다(V4: ±1000 dps / ±8 g). 값이 없으면(V3 이하 펌웨어) 칩 기본값 ±125 dps / ±2 g를 가정하고, `--gyro-fs-dps/--accel-fs-g`를 주면 그 값을 씁니다. 노드끼리 값이 다르면 중단합니다.

5. 파인튜닝·평가:

```powershell
# 세션 S1,S2로 학습 → S3에서 평가, 체크포인트 저장(기존 predict CLI와 호환)
python -m capstone_imu.real.train_real --base outputs/models/imu_smpl24_rotations.pt `
  --train outputs/prepared/S1.npz outputs/prepared/S2.npz --test outputs/prepared/S3.npz `
  --steps 600 --output outputs/models/imu_smpl24_rotations_ft.pt

# 한 세션 안에서 반복 단위 교차검증
python -m capstone_imu.real.train_real --base outputs/models/imu_smpl24_rotations.pt --cv outputs/prepared/S1.npz
```

## 2026-11-05 세션 재현

```bash
PY=.venv/bin/python; D=<세션 폴더>; O=outputs/real_20261105
$PY -m capstone_imu.real.video_pose2d --video $D/camera_a.avi --output $O/pose2d_a.npz --model yolo26x-pose.pt
$PY -m capstone_imu.real.video_pose2d --video $D/camera_b.avi --output $O/pose2d_b.npz --model yolo26x-pose.pt
$PY -m capstone_imu.real.stereo_joint --pose-a $O/pose2d_a.npz --pose-b $O/pose2d_b.npz --output $O/stereo_joint.json
$PY -m capstone_imu.real.labels3d --pose-a $O/pose2d_a.npz --pose-b $O/pose2d_b.npz --calibration $O/stereo_joint.json --output $O/labels3d.npz
$PY -m capstone_imu.real.pipeline build --session-csv $D/imu_raw.csv --output $O/inputs_imuonly.npz
$PY -m capstone_imu.real.pipeline zeroshot --inputs $O/inputs_imuonly.npz --labels $O/labels3d.npz --output $O/zeroshot_imuonly.json
$PY -m capstone_imu.real.run_cv --setting imu_only --model bilstm --mode full --seeds 0 1 2 --steps 800
```

## 가정과 한계

- 라벨은 카메라 COCO-17 관절의 **뼈 방향**입니다. 손목 아래(손), 상완 비틀림(내·외회전), 전완 회내·회외는 라벨이 없습니다.
- `smpl_template.py`의 기본 자세 관절은 SMPL 파일 없이 기억값으로 넣은 근사값입니다(1~2 cm). 모든 비교에 같은 값을 쓰므로 방법 간 비교는 공정하지만, 절대 오차에는 수 도 정도의 편향이 있을 수 있습니다.
- 가슴 센서가 없으면 골반 센서를 가슴 입력으로 복사합니다.
- 6축 센서라 센서마다 방위(yaw)가 독립적입니다. 공통 방위는 N-pose(모든 분절이 정면) 가정과 첫 동작 회전축으로 정합니다.
