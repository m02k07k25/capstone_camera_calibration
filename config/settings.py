"""Explicit device/board settings. Paths are relative to the configuration file."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "collection.json"


DEFAULT_CONFIG = {
    "schema_version": 1,
    "cameras": {"a": 0, "b": 1, "backend": "dshow", "width": 1920,
                "height": 1080, "fps": 30.0, "codec": "MJPG", "queue_frames": 16},
    "gateway": {"port": "COM7", "baud": 921600, "sync_interval_seconds": 1.0,
                "max_sync_rtt_ms": 100.0, "warmup_timeout_seconds": 60.0,
                "stale_seconds": 3.0, "invalid_grace_seconds": 1.0, "loss_grace_seconds": 10.0},
    "nodes": {str(i): {"mount": None} for i in range(1, 9)},
    "board": {"cols": 7, "rows": 5, "square_size": 35.0,
              "marker_size": 24.5, "dictionary": "DICT_5X5_100"},
    "board_output_directory": "../camera/calibration/boards",
    "calibration": {"directory": "../outputs/collection_calibration", "min_views": 15,
                    "max_rms_px": 2.0, "capture_interval_seconds": 4.0,
                    "stable_seconds": 1.0, "stability_pixels": 10.0},
    "output_directory": "../data/sessions",
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def positive(value, label: str, integer: bool = False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label}: 양의 {'정수' if integer else '수'}가 필요합니다.")
    if integer and not isinstance(value, int):
        raise ValueError(f"{label}: 정수가 필요합니다.")
    return value


def load_config(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return validate_config(data)


def validate_config(data: dict) -> dict:
    """Validate before saving settings as well as when reading them."""
    if data.get("schema_version") != 1:
        raise ValueError("지원하지 않는 collection 설정 버전입니다.")
    for name in ("cameras", "gateway", "nodes", "board", "calibration"):
        if not isinstance(data.get(name), dict):
            raise ValueError(f"설정에 {name} 객체가 필요합니다.")
    cameras, gateway, board = data["cameras"], data["gateway"], data["board"]
    for name in ("a", "b"):
        value = cameras[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("카메라 번호는 0 이상의 정수여야 합니다.")
    if cameras["a"] == cameras["b"]:
        raise ValueError("카메라 A/B 번호가 같습니다.")
    if cameras["backend"] not in ("auto", "dshow", "msmf"):
        raise ValueError("backend는 auto, dshow, msmf 중 하나입니다.")
    for name in ("width", "height", "queue_frames"):
        positive(cameras[name], f"cameras.{name}", integer=True)
    positive(cameras["fps"], "cameras.fps")
    if not isinstance(cameras["codec"], str) or len(cameras["codec"]) != 4:
        raise ValueError("codec은 MJPG 같은 4글자 FourCC입니다.")
    if not isinstance(gateway["port"], str) or not gateway["port"].strip():
        raise ValueError("gateway.port에 COM 포트를 지정하세요.")
    positive(gateway["baud"], "gateway.baud", integer=True)
    for name in ("sync_interval_seconds", "max_sync_rtt_ms", "warmup_timeout_seconds", "stale_seconds"):
        positive(gateway[name], f"gateway.{name}")
    # Older configuration files use the default grace for brief invalid sample times.
    positive(gateway.setdefault("invalid_grace_seconds", DEFAULT_CONFIG["gateway"]["invalid_grace_seconds"]),
             "gateway.invalid_grace_seconds")
    positive(gateway.setdefault("loss_grace_seconds", DEFAULT_CONFIG["gateway"]["loss_grace_seconds"]),
             "gateway.loss_grace_seconds")
    if set(data["nodes"]) != {str(i) for i in range(1, 9)}:
        raise ValueError("nodes에 ID 1~8을 각각 지정해야 합니다.")
    for node in data["nodes"].values():
        if not isinstance(node, dict) or (node.get("mount") is not None and not isinstance(node["mount"], str)):
            raise ValueError("각 node.mount는 부착 위치 문자열 또는 null입니다.")
    for name in ("cols", "rows"):
        if positive(board[name], f"board.{name}", integer=True) < 3:
            raise ValueError("ChArUco 보드는 각 방향에 최소 3칸이 필요합니다.")
    positive(board["square_size"], "board.square_size")
    positive(board["marker_size"], "board.marker_size")
    if board["marker_size"] >= board["square_size"]:
        raise ValueError("마커 크기는 한 칸 크기보다 작아야 합니다.")
    from camera.calibration.config import ARUCO_DICTIONARIES
    if board["dictionary"] not in ARUCO_DICTIONARIES:
        raise ValueError("지원하지 않는 ArUco 사전입니다.")
    if positive(data["calibration"]["min_views"], "calibration.min_views", integer=True) < 3:
        raise ValueError("최소 3쌍 이상의 보정 이미지가 필요합니다.")
    positive(data["calibration"]["max_rms_px"], "calibration.max_rms_px")
    for name in ("capture_interval_seconds", "stable_seconds", "stability_pixels"):
        # Older configuration files use the current capture defaults.
        value = data["calibration"].setdefault(name, DEFAULT_CONFIG["calibration"][name])
        positive(value, f"calibration.{name}")
    for value in (data["calibration"]["directory"], data["output_directory"], data["board_output_directory"]):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("저장 경로는 빈 문자열일 수 없습니다.")
    return data


def default_config() -> dict:
    return copy.deepcopy(DEFAULT_CONFIG)


def resolve_path(config_path: Path, value: str) -> Path:
    return (config_path.resolve().parent / value).resolve()
