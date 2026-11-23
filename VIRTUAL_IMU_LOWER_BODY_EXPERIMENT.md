# 가상 IMU 하체 고정 실험 기록

2026-11-18 · 학습 작업 트리 `.worktrees/real-finetune`

## 실험 목적과 결론

실측에서는 상체 중심으로 움직이고 상체와 골반에 IMU 8개를 착용한다. 기존 AMASS 가상 동작에 들어 있는 골반·다리 움직임이 상체 추정 오차에 미치는 영향을 확인했다. 센서 부착 위치를 보정한 가상데이터와 실측 노이즈·패킷 간격을 모사한 가상데이터가 이미 있었으며, 이번 비교에는 같은 센서 배치의 이상적인 가상 IMU를 사용했다.

**하체를 고정한 가상 테스트에서 하체 회전 오차는 9.93°에서 1.35°로, 상체 회전 오차는 13.04°에서 12.15°로 줄었다.** 원래 움직임을 유지한 가상 테스트와 실측 테스트에서는 두 모델의 상체 성능이 비슷했다. 고정 모델의 가상 손목 회전 오차는 23.84°였고, 상완·전완의 방향 오차는 1.60°였다. 이 실험의 손목 노드는 전완을 따라가므로 손목 자체 회전을 추정하는 단서가 제한적이다.

## 가상데이터와 학습 조건

- `resynth_sensors --fix-lower-body`는 동작별 첫 프레임의 골반 위치와 방향을 유지하고, 양쪽 엉덩관절·무릎·발목·발의 상대 회전을 중립으로 둔다. 척추·팔의 상대 회전을 유지하면서 센서 위치·방향·가속도·각속도와 관절 라벨을 다시 계산한다.
- `project_back_pelvis_forearm_wrist` 배치로 AMASS 동작 4,311개를 생성했다. 원래 동작과 고정 동작은 같은 피험자 분할의 5초 구간을 사용했다. 학습 16,665개, 검증 2,640개, 테스트 2,639개에서 구간 식별자와 상체 회전 라벨이 일치했다.
- 두 모델은 같은 가상 사전학습 Geometry TCN과 기존 가상 학습셋으로 산출한 정규화를 사용했다. 학습 증강을 끈 상태에서 SGD, 학습률 0.001, 시드 42로 각각 15 epoch 추가 학습했다. 이상적 가상 검증셋의 상체 회전 오차로 기존 모델은 14 epoch, 고정 모델은 11 epoch를 선택했다.

## 테스트 결과

상체 회전은 양쪽 어깨·팔꿈치·손목의 부모 관절 기준 회전 오차 평균이다. 팔 방향은 양쪽 상완·전완 분절 방향의 각도 오차 평균이다.

| 가상 테스트 조건 | 지표 | 기존 데이터 학습 | 하체 고정 데이터 학습 |
|---|---|---:|---:|
| 기존 동작 | 상체 6관절 회전 | 12.00° | 12.05° |
| 하체 고정 동작 | 상체 6관절 회전 | 13.04° | 12.15° |
| 하체 고정 동작 | 어깨·팔꿈치 4관절 회전 | 6.89° | 6.30° |
| 하체 고정 동작 | 손목 2관절 회전 | 25.35° | 23.84° |
| 하체 고정 동작 | 하체 8관절 회전 | 9.93° | 1.35° |
| 하체 고정 동작 | 팔 방향 | 1.70° | 1.60° |

고정 테스트에서 상체 회전 오차 차이(고정 모델 − 기존 모델)는 −0.89°였다. 39개 피험자 그룹을 단위로 계산한 부트스트랩 95% 구간은 −1.50°에서 −0.25°였다. 기존 동작 테스트에서는 차이가 +0.05°였고 구간은 −0.31°에서 +0.43°였다.

가상 학습 직후 동일 착용자의 실측 테스트 7세션, 80구간에 적용했다. 기존 학습 모델에서 고정 학습 모델로 바꿨을 때 팔 방향은 10.84° → 10.93°, 팔 높이각은 7.94° → 7.86°, 팔꿈치 굽힘각은 11.18° → 11.31°였다. 이 수치는 기존 테스트 분할과 단일 시드에서 15 epoch 추가 학습한 결과다.

## 파일 위치

- [하체 고정 코드](.worktrees/real-finetune/capstone_imu/data/amass/resynth_sensors.py)와 [변환 테스트](.worktrees/real-finetune/tests/test_resynth_sensors.py). 학습 작업 트리의 전체 테스트 72개 통과.
- [상세 결과](.worktrees/real-finetune/outputs/fixed_lower_body_20261118/comparison.json), [평가 스크립트](.worktrees/real-finetune/outputs/fixed_lower_body_20261118/evaluate.py), [데이터 생성 기록](.worktrees/real-finetune/outputs/fixed_lower_body_20261118/sequences/resynth_manifest.json).
- [하체 고정 추론 모델](.worktrees/real-finetune/outputs/fixed_lower_body_20261118/fixed_best_clean.pt), [기존 동작 대조 모델](.worktrees/real-finetune/outputs/fixed_lower_body_20261118/moving_best_clean.pt). 같은 폴더의 `fixed.pt`, `moving.pt`에는 학습 상태와 검증 이력이 들어 있다.
- 학습 작업 트리의 `outputs/`에는 로컬 데이터·캐시·모델이 있으며 Git에서 제외된다. 기존 실측 조건을 모사한 가상데이터 실험은 [별도 기록](.worktrees/real-finetune/outputs/virtual_realistic_transfer_20261118/transfer_comparison.json)에 있다.

## 재현 명령

저장소 루트에서 실행한다. 학습 작업 트리의 기존 가상 시퀀스·캐시·초기 모델과 실측 평가용 전처리 결과가 필요하다. 아래 명령은 새 출력 폴더를 만들며 데이터와 캐시에 약 14 GiB를 사용한다. 학습 명령은 CUDA를 사용한다.

```bash
cd .worktrees/real-finetune
imu_python=../../.venv/bin/python
imu_control_cache=outputs/virtual_robust_20261118/cache_forearm
imu_base_model=outputs/models/imu_smpl24_forearm_assumption_best_clean_20261118.pt
imu_run_dir=$(mktemp -d "$PWD/outputs/fixed_lower_body_repro.XXXXXX")
mkdir -p "$imu_run_dir/fixed_cache"
cp "$imu_control_cache/normalization.pt" "$imu_run_dir/fixed_cache/normalization.pt"
cp outputs/fixed_lower_body_20261118/evaluate.py "$imu_run_dir/evaluate.py"

"$imu_python" -m capstone_imu.data.amass.resynth_sensors \
  --input outputs/amass_project_backpelvis_forearm_all --output "$imu_run_dir/sequences" \
  --placement project_back_pelvis_forearm_wrist --fix-lower-body --workers 8
"$imu_python" tools/cache_virtual_20261118.py \
  --data-dir "$imu_run_dir/sequences" --cache-name "$imu_run_dir/fixed_cache"

"$imu_python" -m capstone_imu.training.robust_tcn \
  --cache "$imu_control_cache" --base "$imu_base_model" --output "$imu_run_dir/moving.pt" \
  --geometry --epochs 15 --learning-rate 0.001 --seed 42 --device cuda
"$imu_python" -m capstone_imu.training.robust_tcn \
  --cache "$imu_run_dir/fixed_cache" --base "$imu_base_model" --output "$imu_run_dir/fixed.pt" \
  --geometry --epochs 15 --learning-rate 0.001 --seed 42 --device cuda
"$imu_python" "$imu_run_dir/evaluate.py"
```

## 노트북에서 카메라·IMU 추론 확인

2026-11-22 · `collect_data`의 `ea00d2e` 기준 · 대상 노트북 AMD Ryzen AI 5 430, Radeon 840M, RAM 16 GB

코칭 데모(`motion_demo.py`)는 카메라 1대, 카메라 2대, IMU를 각각 입력 모드로 선택한다. **수집을 마친 뒤 CPU에서 자세를 계산한다.** 카메라 2대 모드는 시간 차가 22 ms 이내인 프레임을 짝짓고, 약 0.1초 간격으로 선택한 두 영상을 한 번의 YOLO 배치로 처리한 뒤 카메라 보정값으로 3D 관절을 복원한다. 카메라 재생에서는 양쪽 모드 모두 짧은 누락을 보간하고, 자세 평가는 관측값을 사용한다. [데모 수집·추론 코드](capstone_imu/demo/capture.py), [재생 보간 코드](capstone_imu/demo/motion.py)

### 데스크톱 CPU 기준값

Intel i5-14500에서 PyTorch 스레드 4개로 저장된 6초 구간을 분석했다. 경과 시간은 수집 완료 후 입력을 읽고 재생 데이터를 준비하기까지의 측정값이다.

| 입력 모드 | 분석 입력 | 경과 시간 | 프로세스 최대 메모리 |
|---|---:|---:|---:|
| IMU 8개 | 300 샘플 | 0.79초 | 642 MiB |
| 카메라 1대 (`imgsz=640`) | 60 프레임 | 2.94초 | 767 MiB |
| 카메라 2대 (`imgsz=960`) | 57 프레임 쌍 | 6.72초 | 851 MiB |

카메라 2대 분석은 이 구간에서 평균 초당 약 8.5쌍이었다. 촬영 중 3D 자세 갱신 목표를 초당 8~10회로 두고 실측할 수 있다. 10회에는 프레임 쌍당 약 100 ms, 30회에는 약 33 ms가 주어진다. Radeon 840M에서의 처리량, 화면 표시까지의 지연, 공유 메모리 사용량은 미측정이다.

### GPU 실행 경로와 확인 순서

1. **PyTorch ROCm/HIP.** AMD는 Radeon 840M을 `gfx1152`로 분류하고 해당 아키텍처용 Windows ROCm 패키지를 제공한다. 노트북의 OS·드라이버·Python 버전에 맞는 빌드에서 `torch.version.hip`와 `torch.cuda.is_available()`을 확인한다. HIP 빌드에서도 PyTorch 장치 이름은 `cuda:0`이다. 이 조합에서 프로젝트의 두 모델이 실제로 GPU에서 실행되는지는 실기 확인이 필요하다. [AMD 호환성 표](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html), [AMD PyTorch 설치 안내](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html), [AMD gfx1152 패키지](https://stable.repo.amd.com/rocm/whl-next/rocm-sdk-device-gfx1152/), [PyTorch HIP 문서](https://docs.pytorch.org/docs/stable/notes/hip.html)
2. **카메라 2대 실시간 테스트.** 별도의 `camera.stereo_pose live`는 촬영 중 두 장의 영상을 `yolo26n-pose.pt`에 한 배치로 넣고 3D 관절을 표시한다. 아래 명령에서 카메라 번호·캡처 해상도·보정 경로를 노트북 설정에 맞춘다. 같은 장면에서 `--device cpu`와 `--device 0`을 비교하고, GPU가 인식되는지와 함께 FPS·관절 유효율을 확인한다. YOLO 입력 크기 `--imgsz`는 캡처 해상도와 별도로 조정할 수 있다. 가중치는 `models/weights/yolo26n-pose.pt`에 준비한다. [독립 스테레오 실행 코드](camera/stereo_pose.py), [YOLO 장치 선택 코드](models/runtime.py)
3. **IMU 추론.** 데모 모델 `outputs/models/imu_fixed_demo_real42.pt`는 Geometry TCN, 파라미터 656,416개, 입력 창 250 샘플(50 Hz에서 5초)이다. HIP가 작동하면 README의 전처리 완료 NPZ용 CLI에서 `--device cuda:0`으로 모델 계산을 시험할 수 있다. 보정과 회전 후처리에는 CPU를 함께 사용한다. 두 모델을 동시에 실행할 때는 우선 카메라를 GPU, IMU를 CPU에 배치하고 전체 지연을 측정한다. 코칭 화면에서 GPU를 선택하거나 두 모델을 동시에 분석하려면 별도 연결이 필요하다. [IMU 추론 명령](README.md#동작-코칭-데모), [IMU 장치 선택과 후처리](capstone_imu/inference/predictor.py)
4. **Windows에서 ONNX Runtime DirectML도 시험할 수 있다.** Radeon 840M은 DirectX 12를 지원한다. YOLO Pose와 IMU TCN을 각각 ONNX로 내보내고 `DmlExecutionProvider`에서 CPU 결과와 정확도·처리 시간을 비교한다. 프로젝트에 ONNX 실행 경로를 연결하는 작업이 필요하다. [Radeon 840M 사양](https://www.amd.com/en/products/processors/laptop/ryzen/ai-400-series/amd-ryzen-ai-5-430.html), [Ultralytics ONNX 내보내기](https://docs.ultralytics.com/integrations/onnx/), [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
$poseCalibrationDir = 'outputs/collection_calibration'
$poseCalibration = Get-Content (Join-Path $poseCalibrationDir 'active.json') -Raw | ConvertFrom-Json
$poseStereoPath = Join-Path $poseCalibrationDir $poseCalibration.files.'stereo.npz'.path
.\.venv\Scripts\python.exe -m camera.stereo_pose live `
  --camera-a $poseCalibration.camera_indices.a --camera-b $poseCalibration.camera_indices.b `
  --width $poseCalibration.image_size[0] --height $poseCalibration.image_size[1] `
  --backend $poseCalibration.backend --stereo-calibration $poseStereoPath --imgsz 640 --device cpu
```
