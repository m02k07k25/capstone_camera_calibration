"""Configuration field definitions and validation without a GUI dependency."""

import copy
import math

from config.settings import validate_config

FIELD_GROUPS = [
    ("카메라 연결", "번호 · 해상도 · backend를 바꾸면 다시 보정하세요.", [
        ("cameras.a", "카메라 A 번호", int, None), ("cameras.b", "카메라 B 번호", int, None),
        ("cameras.backend", "연결 방식", str, ("dshow", "msmf", "auto")),
        ("cameras.width", "가로 해상도", int, None), ("cameras.height", "세로 해상도", int, None),
        ("cameras.fps", "요청 FPS", float, None)]),
    ("게이트웨이", "다른 시리얼 모니터는 종료하세요. 실제 동기화 상태는 수집 준비 중 확인합니다.", [
        ("gateway.port", "COM 포트", str, ()), ("gateway.baud", "Baud rate", int, None),
        ("gateway.warmup_timeout_seconds", "준비 제한 시간 (초)", float, None)]),
    ("ChArUco 보드 · 촬영", "출력물의 칸 수와 실측 크기를 입력하세요. 카메라 위치 · 초점을 바꾸면 재보정합니다.", [
        ("board.cols", "가로 칸 수", int, None), ("board.rows", "세로 칸 수", int, None),
        ("board.square_size", "칸 길이 (mm)", float, None), ("board.marker_size", "마커 길이 (mm)", float, None),
        ("calibration.min_views", "최소 이미지 쌍", int, None), ("calibration.max_rms_px", "허용 RMS (px)", float, None),
        ("calibration.capture_interval_seconds", "저장 간격 (초)", float, None),
        ("calibration.stable_seconds", "안정 유지 시간 (초)", float, None),
        ("calibration.stability_pixels", "허용 움직임 (px)", float, None)]),
    ("IMU 부착 위치", "실제 노드 ID에 맞춰 기록하세요. 비워 두면 미지정으로 저장합니다.", [
        (f"nodes.{i}.mount", f"노드 {i:02} 부착 위치", str, None) for i in range(1, 9)]),
    ("저장 위치", "상대 경로는 설정 파일이 있는 폴더 기준입니다.", [
        ("output_directory", "수집 데이터 폴더", str, None),
        ("calibration.directory", "보정 결과 폴더", str, None)])]

FIELD_SPECS = tuple(field for _, _, fields in FIELD_GROUPS for field in fields)


def field_values(config):
    values = {}
    for key, *_ in FIELD_SPECS:
        value = config
        for part in key.split('.'):
            value = value[part]
        values[key] = '' if value is None else str(value)
    return values


def apply_fields(config, values):
    """Return a validated copy; invalid edits never mutate the active settings."""
    updated = copy.deepcopy(config)
    for key, _, kind, _ in FIELD_SPECS:
        raw = values[key].strip()
        try:
            value = None if not raw and key.endswith('.mount') else kind(raw)
        except ValueError:
            raise ValueError(f'{key}: 숫자 입력을 확인하세요.') from None
        target = updated
        parts = key.split('.')
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    return validate_config(updated)


def recording_options(subject, action, duration, unlimited=False):
    subject, action = subject.strip(), action.strip()
    if not subject or not action:
        raise ValueError('참가자 ID와 동작 이름을 입력하세요.')
    try:
        seconds = None if unlimited else float(duration)
    except ValueError:
        raise ValueError('수집 시간은 0보다 큰 초 단위 숫자여야 합니다.') from None
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError('수집 시간은 0보다 큰 초 단위 숫자여야 합니다.')
    return dict(duration=seconds, subject_id=subject, action=action)
