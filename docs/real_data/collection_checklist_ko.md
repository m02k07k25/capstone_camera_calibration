# 다음 실측 수집 체크리스트

2026-11-05 세션 분석 결과를 바탕으로 정리했습니다. 근거는 `report_20261105_ko.md`를 참고하세요.

## A. 수집 전 (한 번만)

- [ ] 수집 PC의 `collect_data`에 V4 커밋 `a2e56e6`(펌웨어)·`60b5164`(PC 수집 코드) 받기: V4 펌웨어(±1000 dps/±8 g, unicast, anchor 검사, 측정 범위 보고) + PC 수집 코드(1초 유예, 보정 사본, `imu_nodes`/`warnings`)
- [ ] **게이트웨이 V4 이상, 노드 8대 모두 V5로 다시 플래시**(ID 유지). 노드 부팅 로그 `NODE_START`에 `fw_build=5,gyro_fs_dps=1000,accel_fs_g=8`, 이어서 `GATEWAY_PEER,...,unicast=1` 확인
- [ ] 8노드 시험 수집 후 `session.json`의 `imu_nodes`가 모두 같고 `warnings`가 비었는지 확인
- [ ] 센서마다 ID 스티커 부착, `config/collection.json`의 `nodes.N.mount`에 부위 이름 기록
  - `left_upper_arm`, `left_forearm`, `left_hand`, `right_upper_arm`, `right_forearm`, `right_hand`, `pelvis`, `chest`
  - 왼쪽/오른쪽은 **피험자 기준**
- [ ] 두 카메라: 같은 기종, 같은 해상도, 노출·fps 고정(자동 노출 끄기)

## B. 카메라 배치

- [ ] 머리 위로 팔을 끝까지 올려도 손이 화면 안에 있고, 골반~무릎까지 보이게(머리 위 30 cm 이상 여유)
- [ ] 두 카메라 사이 각도 60~90°(예: 정면 기준 좌·우 30~45°씩). 지금 23°는 깊이 정확도가 낮음
- [ ] 카메라 높이는 가슴 높이, 위로 기울이지 않기(지금 18° 위로 기울어짐)
- [ ] 위치를 정한 뒤 **ChArUco 스테레오 보정**(20~30쌍), `active.json` 갱신 확인
- [ ] 보정 후 카메라를 건드리지 않기(움직였으면 다시 보정)

## C. 센서 부착

| 부위 | 위치 | 주의 |
|---|---|---|
| 상완 | 상완 **중간~아래쪽 바깥면**(팔꿈치 위 평평한 곳) | 어깨(삼각근) 위 금지 — 이번에 약 30° 덜 회전 |
| 전완 | 전완 중간 바깥면 | |
| 손 | **손등** | 손목에 붙이면 전완과 같아짐 |
| 골반 | 허리 뒤 천골 위, 벨트로 | 바지 허리춤 금지 |
| 가슴 | 흉골 위, 밴드로 | 모델은 8개 입력을 가정 |

- [ ] 테이프보다 **탄력 밴드(벨크로)로 단단히**, 케이블·배터리가 흔들리지 않게

## D. 녹화 절차 (매 녹화)

1. 수집 시작, IMU 준비 완료 후 타이머 시작
2. **N-pose 3초**: 차렷, 팔은 몸 옆, 손바닥이 허벅지를 향함, 정면 보기
3. **T-pose 3초**: 팔을 옆으로 수평, 손바닥 아래
4. **N-pose 3초**
5. (가능하면) 몸통 앞으로 30° 숙였다 펴기 1회 — 골반·가슴 센서 방위용
6. 동작 수행(아래 E), 동작 사이 N-pose 2초
7. 끝나기 전 N-pose 3초 후 중지

## E. 동작 구성 (세션당 3~5분)

- 어깨 굴곡(앞으로 들기) / 외전(옆으로 들기) / 수평 외·내전 / 내·외회전 / 팔꿈치 굴곡 / 앞으로 뻗기 / 자유 동작
- 각 동작 5회 이상, 0~180° 전 범위 포함(학습에 없던 범위는 파인튜닝 후에도 오차가 큼)
- 같은 사람이라도 **센서를 다시 붙여 2세션 이상**, 가능하면 **여러 사람**
- 평가용으로 사람 또는 세션 하나는 학습에 쓰지 않기

## F. 보낼 파일 (세션 폴더 통째로)

파일을 골라 올리지 말고 `data/sessions/session_…` 폴더 자체를 압축해서 보냅니다. 아래는 전부 디버그용이 아니라 분석에 필요한 파일입니다.

- [ ] `session.json`, `imu_raw.csv`, `clock_sync.csv`, `gateway_health.jsonl`, `gateway_raw.log`
- [ ] `camera_a.avi`, `camera_b.avi`, `camera_a_frames.csv`, `camera_b_frames.csv`
- [ ] `calibration/`(스테레오 보정 사본), V4 커밋 이후에는 `calibration.json`·`calibration_stereo.npz`도
- [ ] 8노드가 실패한 시도라도 그 세션 폴더(`gateway_health.jsonl`로 원인 확인)
- [ ] 메모: 피험자 ID, 키·팔 길이(줄자), 동작 순서·시간, 특이사항

## G. 처리 (이 서버)

```bash
python -m capstone_imu.real.prepare --imu S/imu_raw.csv --session-json S/session.json \
  --poses S/derived/pose_X/poses.jsonl --mapping config --static 0 3 --calib-window 3 6 \
  --calib-motion abduction --exclude-before 9 --output outputs/prepared/S.npz
python -m capstone_imu.real.train_real --base outputs/models/imu_smpl24_rotations.pt \
  --train outputs/prepared/S1.npz --test outputs/prepared/S2.npz --output outputs/models/ft.pt
```
