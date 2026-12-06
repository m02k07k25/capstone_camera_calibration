# 카메라 처리

- `calibration/`: ChArUco 보드 생성·검출, 이미지 촬영, 내부/스테레오 보정
- `calibration/boards/`: 인쇄용 ChArUco PNG와 실제 보드 규격
- `pose_estimation.py`: YOLO 결과에서 COCO-17 2D 관절 추출
- `stereo_pose.py`: 두 카메라 관측으로 3D 관절 복원

일반적인 수집은 루트의 `collect_data.py`로 실행합니다. 개별 도구가 필요하면 프로젝트 루트에서 모듈로 실행합니다.

```powershell
python -m camera.calibration scan
python -m camera.calibration --help
python -m camera.pose_estimation --help
python -m camera.stereo_pose --help
```

YOLO 모델 로딩·장치 선택·추론은 `models/runtime.py`, 가중치는 `models/weights/`에서 관리합니다.
