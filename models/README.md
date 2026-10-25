# 모델

- `runtime.py`: YOLO 로딩, CPU/GPU 선택, 두 영상의 묶음 추론
- `weights/yolo26n-pose.pt`: 기본 YOLO pose 가중치
- `weights/smpl/`: 로컬 SMPL 모델 파일
- `legacy/`: 이전 AI 작업의 로컬 잔여 파일 보관

모델 코드는 Git으로 공유합니다. `weights/`와 `legacy/`는 Git에서 제외합니다. 현재 로컬 가중치는 새 경로로 이동했습니다. 다른 환경에서 후처리를 실행할 때에는 `weights/yolo26n-pose.pt`를 준비하거나 `collect_data.py process --model <경로>`로 지정하세요.

`models` 패키지 자체를 불러올 때에는 torch/YOLO를 불러오지 않으므로 수집 기능은 모델 의존성 없이 실행됩니다. 추론 코드가 필요한 단계에서만 `runtime.py`를 불러옵니다.
