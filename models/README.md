# 모델

- `runtime.py`: YOLO 로딩, CPU/GPU 선택, 두 영상의 묶음 추론
- `weights/yolo26n-pose.pt`: 기본 YOLO pose 가중치
- `weights/smpl/`: 로컬 SMPL 모델 파일
- `legacy/`: 이전 AI 작업의 로컬 잔여 파일 보관

모델 코드는 Git으로 공유합니다. `weights/`와 `legacy/`는 Git에서 제외합니다. 현재 로컬 가중치는 새 경로로 이동했습니다. 다른 환경에서 후처리를 실행할 때에는 `weights/yolo26n-pose.pt`를 준비하거나 `collect_data.py process --model <경로>`로 지정하세요.

`models` 패키지 자체를 불러올 때에는 torch/YOLO를 불러오지 않으므로 수집 기능은 모델 의존성 없이 실행됩니다. 추론 코드가 필요한 단계에서만 `runtime.py`를 불러옵니다.

## 60 Hz IMU 추론 모델

[60 Hz 추론 가중치](../outputs/models/imu_fixed_demo_real42_60hz.pt)는 IMU 8개의 입력 특징 96개를 사용합니다. 학습 구간은 5초(300프레임)이며, 정규화 통계와 센서 순서가 가중치 파일에 포함되어 있습니다. 60 Hz로 준비한 입력을 추론할 때 이 파일을 `--model`로 지정하세요.

가상데이터로 80에포크 학습한 뒤 실측 28세션으로 1,600에포크 파인튜닝했습니다. 검증 7세션에서 선택한 1,434에포크 가중치로 같은 착용자의 별도 테스트 7세션을 평가했습니다. 평균 위팔·전완 방향 오차는 4.06°, 팔 거상각 오차는 2.42°, 팔꿈치 각도 오차는 3.17°였습니다. [전체 평가 결과](../outputs/models/imu_fixed_demo_real42_60hz_results.json)
