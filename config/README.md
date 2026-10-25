# 공유 수집 설정

`collection.json`은 예제가 아닌 실제 기본 설정이며 Git에 포함됩니다. 메인 프로그램이 이 파일을 자동으로 찾습니다.

제공된 ChArUco 보드와 카메라 0·1을 사용하는 환경에서는 다음 COM 번호를 변경합니다.

```json
"gateway": {
  "port": "COM7"
}
```

`python collect_data.py record --port COM8`처럼 실행 시에만 바꿀 수도 있습니다. 카메라 인덱스·해상도 또는 실제 인쇄 보드가 다르면 해당 설정도 맞춥니다. `nodes`의 부착 위치는 실제 장착에 맞춰 기록합니다.

저장 경로는 이 설정 파일이 있는 폴더를 기준으로 합니다.

| 설정 | 기본 경로 |
|---|---|
| `calibration.directory` | `../outputs/collection_calibration` |
| `output_directory` | `../data/sessions` |
| `board_output_directory` | `../camera/calibration/boards` |

기본값·검증 코드는 `settings.py`에 있습니다. 별도 설정이 필요할 때 `--config config/other.json`으로 지정할 수 있으며 `init --config config/other.json`으로 생성할 수 있습니다.
