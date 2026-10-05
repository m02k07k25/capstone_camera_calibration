# 발표용 시각화 자료

각 그림은 **PNG(슬라이드에 바로 삽입)**와 **SVG(크기 조절 가능한 벡터)**로 저장되어 있습니다.

| 파일 | 발표에서 보여주는 내용 |
|---|---|
| `imu_to_smpl_pipeline.png` | AMASS 동작에서 가상 IMU를 만들고, TCN이 SMPL 24관절 회전값을 예측하는 흐름 |
| `imu_sensor_layout.png` | 사람 골격에 표시한 가상 IMU 8개 위치와 센서별 이름 |
| `test_metrics_comparison.png` | 같은 홀드아웃 테스트 분할에서 BiLSTM과 TCN의 회전 오차 및 FK 관절 위치 오차 비교 |
| `tcn_test_pose_overlay.png` | 학습에 포함되지 않은 5초 테스트 구간의 정답 관절과 TCN 추론 결과 비교 |

## 해석할 때 참고할 점

- 데이터는 실제 착용 센서 측정이 아니라 **AMASS 동작에서 계산한 가상 IMU**입니다. 센서 위치 그림도 같은 가상 센서 좌표를 표시합니다.
- 성능 비교는 원본 동작 그룹을 분리해 둔 테스트 데이터 결과입니다. 회전 오차는 도 단위이며, MPJPE는 예측 회전으로 순전 운동학(FK)을 계산한 뒤 정답 관절 위치와 비교한 평균 거리입니다.
- 하체에는 IMU가 없으므로 하체 수치는 참고 결과입니다.
- 추론 그림의 5초 구간은 테스트 구간 중 **구간 평균 MPJPE가 전체 테스트 평균에 가장 가까운 창**으로 골랐습니다. 가장 잘 나온 사례를 골라 표시한 것이 아닙니다. 각 패널의 오차는 해당 시점의 24관절 MPJPE입니다.

## 다시 생성하기

저장된 데이터, 두 체크포인트, 테스트 구간 목록이 준비된 환경에서 프로젝트 가상환경으로 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m capstone_imu.tools.export_presentation_figures
```

스크립트는 `outputs/amass_dataset_v1/`, `outputs/models/imu_smpl24_rotations.pt`, `outputs/models/imu_smpl24_tcn_rotations.pt`, `outputs/training_windows_v1/test.csv`를 사용해 이 폴더의 PNG와 SVG를 갱신합니다. 입력 데이터와 모델 체크포인트는 저장소에 포함되지 않으므로, 새 환경에서는 먼저 같은 데이터와 학습 결과를 준비해야 합니다.
