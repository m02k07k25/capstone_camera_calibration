# 실행 환경

루트의 `.venv/`는 로컬 가상환경이고 Git에서 제외됩니다. 설치 목록과 설치 스크립트는 이 폴더에서 공유합니다.

```powershell
# 수집 환경
.\environment\setup.ps1

# YOLO 후처리 환경도 설치
.\environment\setup.ps1 -WithPose
```

직접 설치하려면 프로젝트 루트에서 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r environment/requirements-collect.txt
# YOLO를 쓸 때 추가
.\.venv\Scripts\python.exe -m pip install -r environment/requirements.txt
```

스크립트는 기존 가상환경이 있으면 재사용합니다. 기존 CUDA용 PyTorch 환경도 유지할 수 있습니다. ESP-IDF의 설정 파일과 빌드 진입점은 `boards/esp32/`에 있습니다.

데스크톱 UI는 `python collect_data.py ui`로 실행합니다. Python 기본 Tkinter와 수집 의존성의 Pillow를 사용합니다. `tkinter`를 찾을 수 없다면 Python 설치 프로그램에서 Tcl/Tk 구성 요소를 설치하세요. `ui --demo`로 장치 없이 확인할 수 있습니다.
