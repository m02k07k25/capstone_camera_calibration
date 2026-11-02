# ChArUco 인쇄 보드

`charuco_board_A4.png`는 A4 가로 한 장에 인쇄하는 300 DPI 기본 보드입니다. 여백과 100mm 확인 눈금을 포함한 전체 페이지 PNG입니다. 규격은 `board.json`에 있으며, 실제 검출 설정은 `config/collection.json`의 `board`와 같습니다.

- 가로 7칸 × 세로 5칸
- 한 칸 35mm, ArUco 마커 24.5mm
- 사전 `DICT_5X5_100`

실제 크기 100%로 인쇄하고 용지 맞춤을 끕니다. 상단 100mm 눈금과 칸 크기를 자로 확인한 뒤 평평한 판에 붙입니다.

설정을 바꾼 경우 프로젝트 루트에서 `python collect_data.py board`로 PNG와 규격 파일을 다시 생성합니다. 생성·검출·카메라 보정 코드는 `camera/calibration/`에 있습니다.

인쇄용 `charuco_board_A4.pdf`는 보드를 회전해 담은 A4 세로 페이지입니다. 한 칸 35mm 크기를 유지하며 실제 크기 100%로 인쇄합니다.
