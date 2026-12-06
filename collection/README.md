# 수집 코드 구조

`collect_data.py`는 실행 진입점입니다. 명령 파싱은 `cli.py`, 실제 수집과 보정은 각 모듈에서 처리합니다. 기존 CLI 명령과 `ui --demo` 실행 방식은 같습니다.

| 모듈 | 역할 |
|---|---|
| `cli.py` | 인자 파싱, UI/보정/수집/후처리 명령 실행 |
| `calibrate.py` | 보드 생성, 보정 단계 실행, 활성 보정 검증·복사 |
| `record.py` | 영상·IMU 기록, 준비 조건 확인, 중지 시 파일 마무리 |
| `protocol.py` | 시리얼 데이터 파싱, PC↔게이트웨이 시계 모델 |
| `preview.py` | 카메라·IMU 미리보기, 수신 속도·동기화 표시와 진단 로그 |
| `process.py` | 저장된 프레임 대응, YOLO 기반 후처리 |
| `ui/app.py` | 화면 전환, 설정 저장, 작업 시작·종료 흐름 |
| `ui/controller.py` | 백그라운드 작업과 진행 상태·결과 전달 |
| `ui/dashboard.py` | 영상 표시, FPS·노드 상태, 수집 입력·버튼 |
| `ui/settings.py` | 장치·보드·저장 경로 설정 화면 |
| `ui/history.py` | 세션 목록과 선택한 세션의 오류 표시 |
| `ui/forms.py` | 설정 필드 정의와 입력값 변환·검증 |
| `ui/presentation.py` | 공통 상태 문구와 세션 요약 읽기 |
| `ui/theme.py` | 공통 색상·위젯·스타일 |
| `ui/demo.py` | 실제 장치와 파일 저장을 사용하지 않는 가상 데이터 |

UI 화면은 장치를 직접 열지 않습니다. `CollectionApp`이 컨트롤러에 작업을 요청하면 컨트롤러가 백그라운드 스레드에서 수집 모듈을 실행합니다. 최신 진행 상태는 한 개만 보관하고 완료·오류 결과는 큐로 전달합니다. Tk 위젯은 메인 스레드에서만 갱신합니다.

설정 폼은 기존 설정의 복사본을 검증한 뒤 저장하므로, 입력 오류가 현재 설정을 바꾸지 않습니다. 데모에서는 설정 변경도 메모리에만 적용합니다. 카메라 MJPG 설정 순서는 `camera/calibration/camera_io.py`에서 통일합니다.

테스트의 공통 가상 장치는 `tests/fakes.py`에서 관리합니다. GUI가 없는 환경에서도 CLI·컨트롤러·설정 검증 테스트를 실행할 수 있으며, Tk 화면 테스트는 디스플레이가 없으면 건너뜁니다.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
