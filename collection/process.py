"""Run the camera branch's YOLO + stereo geometry on timestamp-paired recordings."""

from __future__ import annotations

from argparse import Namespace
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .calibrate import FLAT_STEREO, FLAT_SUMMARY, digest, unique_directory
from config.settings import write_json


def frame_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as source:
        rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(source)]
    if any(row["video_frame_index"] != i for i, row in enumerate(rows)):
        raise ValueError("프레임 CSV의 영상 인덱스가 연속적이지 않습니다.")
    if any(b["grab_end_ns"] <= a["grab_end_ns"] for a, b in zip(rows, rows[1:])):
        raise ValueError("프레임 시각이 단조 증가하지 않습니다.")
    return rows


def pair_frames(a, b, tolerance_ns):
    """Greedy nearest-time pairing, monotonic and without reusing a B frame."""
    j = 0
    for first in a:
        if j >= len(b):
            break
        stamp = first["grab_end_ns"]
        while j + 1 < len(b) and abs(b[j + 1]["grab_end_ns"] - stamp) <= abs(b[j]["grab_end_ns"] - stamp):
            j += 1
        if abs(b[j]["grab_end_ns"] - stamp) <= tolerance_ns:
            yield first, b[j]
            j += 1


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class VideoReader:
    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        self.next_index = 0
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError(f"녹화 영상을 열지 못했습니다: {path}")

    def frame(self, index):
        if index < self.next_index:
            raise ValueError("영상 프레임 재사용/역순 요청")
        while self.next_index <= index:
            if not self.capture.grab():
                raise ValueError(f"영상이 CSV보다 짧습니다: frame {index}")
            self.next_index += 1
        ok, image = self.capture.retrieve()
        if not ok or image is None:
            raise ValueError(f"프레임 디코딩 실패: {index}")
        return image


def session_calibration(session: Path, metadata: dict) -> Path:
    """Stereo calibration saved with the session: calibration/ snapshot, else the flat copy beside the videos."""
    nested = session / "calibration" / "stereo.npz"
    if nested.is_file():
        manifest = json.loads((session / "calibration" / "manifest.json").read_text(encoding="utf-8"))
        path, expected = nested, manifest["files"]["stereo.npz"]["sha256"]
    elif (session / FLAT_STEREO).is_file():
        summary = metadata.get("calibration") or json.loads((session / FLAT_SUMMARY).read_text(encoding="utf-8"))
        path, expected = session / FLAT_STEREO, summary["source_sha256"]["stereo.npz"]
    else:
        raise ValueError(f"세션에 스테레오 보정 파일이 없습니다: calibration/stereo.npz 또는 {FLAT_STEREO}")
    if digest(path) != expected:
        raise ValueError("세션에 보존된 스테레오 보정 파일의 해시가 다릅니다.")
    return path


def process(session, model_path, device="auto", max_pair_gap_ms=20.0, limit=0):
    session = Path(session).resolve()
    metadata = json.loads((session / "session.json").read_text(encoding="utf-8"))
    if metadata.get("camera_mode") == "single":
        raise ValueError("단일 카메라 임시 세션은 현재 스테레오 3D 처리 대상이 아닙니다. 영상과 IMU 원본은 세션 폴더에 저장되어 있습니다.")
    a = frame_rows(session / "camera_a_frames.csv")
    b = frame_rows(session / "camera_b_frames.csv")
    if not a or not b:
        raise ValueError("두 카메라에 저장된 프레임이 필요합니다.")
    calibration_path = session_calibration(session, metadata)
    from camera.stereo_pose import load_stereo_calibration

    calibration = load_stereo_calibration(calibration_path)
    # Collection does not import torch/YOLO; only offline processing needs them.
    from models.runtime import load_model, predict_pair, resolve_device
    from camera.pose_estimation import result_payload
    from camera.stereo_pose import triangulate_keypoints, format_coco_3d

    model = load_model(Path(model_path))
    args = Namespace(device=resolve_device(device), conf=0.35, imgsz=640, max_persons=4)
    output = unique_directory(session / "derived", "pose")
    summary = {"schema_version": 1, "status": "processing", "source_session": metadata["session_id"],
               "model": str(Path(model_path).resolve()), "model_sha256": digest(Path(model_path)),
               "max_pair_gap_ms": max_pair_gap_ms, "pair_clock": "host grab_end_ns; exposure time unknown",
               "label_type": "stereo_triangulated_coco17", "units": "mm", "smpl_status": "not_fitted",
               "coordinate_system": {"origin": "rectified camera A", "x": "right", "y": "down", "z": "forward"},
               "source_frames_a": len(a), "source_frames_b": len(b), "processed_pairs": 0}
    readers = []
    write_json(output / "metadata.json", summary)
    try:
        readers = [VideoReader(session / "camera_a.avi")]
        readers.append(VideoReader(session / "camera_b.avi"))
        with (output / "poses.jsonl").open("w", encoding="utf-8") as target:
            for index, (first, second) in enumerate(pair_frames(a, b, round(max_pair_gap_ms * 1e6))):
                if limit and index >= limit:
                    break
                image_a = readers[0].frame(first["video_frame_index"])
                image_b = readers[1].frame(second["video_frame_index"])
                results = predict_pair(model, image_a, image_b, args)
                if len(results) != 2:
                    raise RuntimeError("YOLO 결과 수가 2개가 아닙니다.")
                pa, pb = result_payload(results[0], image_a), result_payload(results[1], image_b)
                reconstruction = triangulate_keypoints(pa, pb, calibration, 0.35, 20.0)
                item = {"pair_index": index, "timestamp_monotonic_ns": (first["grab_end_ns"] + second["grab_end_ns"]) // 2,
                        "camera_a": {"timing": first, "pose2d": pa}, "camera_b": {"timing": second, "pose2d": pb},
                        "pair_gap_ns": second["grab_end_ns"] - first["grab_end_ns"],
                        "coco17_3d": format_coco_3d(reconstruction["points_3d"], reconstruction["valid"],
                                                   reconstruction["confidence"], reconstruction["reprojection_error"]),
                        "valid_count": reconstruction["valid_count"]}
                target.write(json.dumps(json_safe(item), ensure_ascii=False, allow_nan=False) + "\n")
                summary["processed_pairs"] += 1
                if index % 30 == 0:
                    target.flush()
                    print(f"3D 처리: {index + 1}쌍")
        if summary["processed_pairs"] == 0:
            raise ValueError("허용 시차 안의 카메라 프레임 쌍이 없습니다.")
        summary["status"] = "complete"
    except BaseException as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        for reader in readers:
            reader.capture.release()
        write_json(output / "metadata.json", summary)
    print(f"YOLO 3D 결과: {output}")
    return output
