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
