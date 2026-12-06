"""ChArUco setup: one board definition for capture, intrinsics, and stereo."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from config.settings import resolve_path, write_json


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_directory(root: Path, prefix: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = root / f"{prefix}_{stamp}"
    path.mkdir()  # Never reuse a previous capture/calibration session.
    return path


def board_arguments(config: dict) -> list[str]:
    return [token for key, value in config["board"].items()
            for token in ("--" + key.replace("_", "-"), str(value))]


def make_board(config: dict, config_path: Path) -> Path:
    from camera.calibration.cli import main
    root = resolve_path(config_path, config["board_output_directory"])
    if main(["generate-board", *board_arguments(config), "--output-dir", str(root)]):
        raise RuntimeError("ChArUco 보드를 생성하지 못했습니다.")
    write_json(root / "board.json", config["board"])
    return root / "charuco_board_A4.png"


def calibrate(config: dict, config_path: Path, images: Path | None = None, *, preview=True,
              stop_event=None, finish_event=None, on_progress=None) -> Path:
    from camera.calibration.cli import build_parser
    parser = build_parser()

    def invoke(arguments):
        check_cancelled()
        args = parser.parse_args(arguments)
        if args.command == "capture-pair":
            result = args.handler(args, preview=preview, stop_event=stop_event,
                                  finish_event=finish_event, on_progress=on_progress)
        else:
            if on_progress is not None:
                on_progress({"phase": "calibrating", "step": args.command})
            result = args.handler(args)
        if result != 0:
            raise RuntimeError("카메라 보정 단계가 실패했습니다.")

    def check_cancelled():
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("보정이 취소되었습니다. 이전 활성 보정은 유지합니다.")

    check_cancelled()
    root = resolve_path(config_path, config["calibration"]["directory"])
    run = unique_directory(root, "calibration")
    write_json(run / "settings.json", config)
    camera = config["cameras"]
    board = board_arguments(config)
    source = images.resolve() if images else run / "images"
    a, b = source / "camera_a", source / "camera_b"
    if images is None:
        capture_settings = config["calibration"]
        print("두 카메라에서 보드가 보이도록 위치·거리·기울기를 바꾸세요.")
        print("양쪽 코너가 안정되면 자동 저장합니다. 충분히 촬영한 뒤 Q/ESC로 보정을 시작합니다.")
        invoke(["capture-pair", *board, "--camera-a", str(camera["a"]), "--camera-b", str(camera["b"]),
                "--backend", camera["backend"], "--width", str(camera["width"]),
                "--height", str(camera["height"]), "--fps", str(camera["fps"]),
                "--output-a", str(a), "--output-b", str(b),
                "--interval", str(capture_settings["capture_interval_seconds"]),
                "--stable-seconds", str(capture_settings["stable_seconds"]),
                "--stability-pixels", str(capture_settings["stability_pixels"])])
    for name, folder in (("a", a), ("b", b)):
        invoke(["calibrate", *board, "--input-dir", str(folder), "--output", str(run / f"camera_{name}.npz"),
                "--corners-dir", str(run / f"corners_{name}"), "--min-views", str(config["calibration"]["min_views"])])
        summary = json.loads((run / f"camera_{name}.json").read_text(encoding="utf-8"))
        if not np.isfinite(summary["rms_reprojection_error"]) or summary["rms_reprojection_error"] > config["calibration"]["max_rms_px"]:
            raise ValueError(f"카메라 {name} RMS가 기준을 초과했습니다. 보드 자세와 초점을 확인하세요.")
    invoke(["stereo-calibrate", *board, "--input-a", str(a), "--input-b", str(b),
            "--calibration-a", str(run / "camera_a.npz"), "--calibration-b", str(run / "camera_b.npz"),
            "--output", str(run / "stereo.npz"), "--min-pairs", str(config["calibration"]["min_views"]),
            "--max-rms", str(config["calibration"]["max_rms_px"])])
    with np.load(run / "stereo.npz", allow_pickle=False) as data:
        if tuple(data["image_size"].reshape(-1)) != (camera["width"], camera["height"]):
            raise ValueError("실제 촬영 해상도가 설정과 다릅니다. cameras.width/height를 수정하고 다시 보정하세요.")
        if any(not np.isfinite(data[key]).all() for key in ("camera_matrix_a", "camera_matrix_b", "rotation", "translation", "projection_a", "projection_b", "rms_error")) or float(data["rms_error"].reshape(-1)[0]) > config["calibration"]["max_rms_px"] or np.linalg.norm(data["translation"]) <= 0:
            raise ValueError("유효한 스테레오 파라미터를 구하지 못했습니다. 보드를 다양하게 배치해 다시 촬영하세요.")
    manifest = {
        "schema_version": 1, "type": "ChArUco", "board": config["board"],
        "camera_indices": {"a": camera["a"], "b": camera["b"]},
        "image_size": [camera["width"], camera["height"]],
        "backend": camera["backend"], "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_images": str(source),
        "files": {name: {"path": str((run / name).relative_to(root)), "sha256": digest(run / name)}
                  for name in ("camera_a.npz", "camera_a.json", "camera_b.npz", "camera_b.json", "stereo.npz", "stereo.json")},
    }
    check_cancelled()
    write_json(root / "active.json", manifest)
    print(f"보정 설정 저장 완료: {root / 'active.json'}")
    return root / "active.json"


def validate_calibration(config: dict, config_path: Path) -> tuple[dict, dict[str, Path]]:
    root = resolve_path(config_path, config["calibration"]["directory"])
    active = root / "active.json"
    if not active.is_file():
        raise ValueError("먼저 collect_data.py calibrate로 ChArUco 보정을 완료하세요.")
    manifest = json.loads(active.read_text(encoding="utf-8"))
    cameras = config["cameras"]
    if manifest.get("type") != "ChArUco" or manifest.get("board") != config["board"]:
        raise ValueError("보정 당시 ChArUco 보드와 현재 설정이 다릅니다. 다시 보정하세요.")
    if manifest["camera_indices"] != {"a": cameras["a"], "b": cameras["b"]} or manifest["image_size"] != [cameras["width"], cameras["height"]] or manifest["backend"] != cameras["backend"]:
        raise ValueError("카메라 순서/해상도/backend가 보정 당시와 다릅니다. 다시 보정하세요.")
    paths = {}
    for name in ("camera_a.npz", "camera_a.json", "camera_b.npz", "camera_b.json", "stereo.npz", "stereo.json"):
        entry = manifest["files"][name]
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != entry["sha256"]:
            raise ValueError(f"보정 파일 경로/해시 검증 실패: {name}")
        paths[name] = path
    for name, key in (("camera_a.json", "rms_reprojection_error"), ("camera_b.json", "rms_reprojection_error"), ("stereo.json", "rms_stereo_error")):
        rms = json.loads(paths[name].read_text(encoding="utf-8"))[key]
        if not np.isfinite(rms) or rms > config["calibration"]["max_rms_px"]:
            raise ValueError(f"보정 오차 기준 초과: {name}")
    with np.load(paths["stereo.npz"], allow_pickle=False) as data:
        shapes = {"camera_matrix_a": (3, 3), "camera_matrix_b": (3, 3), "rotation": (3, 3),
                  "rectification_a": (3, 3), "rectification_b": (3, 3),
                  "projection_a": (3, 4), "projection_b": (3, 4)}
        for key, shape in shapes.items():
            if data[key].shape != shape or not np.isfinite(data[key]).all():
                raise ValueError(f"잘못된 스테레오 파라미터: {key}")
        if tuple(data["image_size"].reshape(-1)) != tuple(manifest["image_size"]):
            raise ValueError("보정 manifest와 NPZ 해상도가 다릅니다.")
    return manifest, paths


def snapshot_calibration(destination: Path, manifest: dict, paths: dict[str, Path]) -> None:
    destination.mkdir()
    for name, source in paths.items():
        shutil.copyfile(source, destination / name)
    write_json(destination / "manifest.json", manifest)


# Redundant copies kept directly beside the videos and imu_raw.csv, so the session
# folder stays usable for 3D processing even if the calibration/ subfolder is lost.
FLAT_STEREO = "calibration_stereo.npz"
FLAT_SUMMARY = "calibration.json"
STEREO_ARRAYS = ("camera_matrix_a", "dist_coeffs_a", "camera_matrix_b", "dist_coeffs_b", "rotation", "translation",
                 "essential", "fundamental", "rectification_a", "rectification_b", "projection_a", "projection_b",
                 "disparity_to_depth")


def _plain(array) -> list:
    array = np.asarray(array, dtype=np.float64)
    return np.where(np.isfinite(array), array, None).tolist()


def calibration_summary(manifest: dict, paths: dict[str, Path]) -> dict:
    """Every stereo parameter as plain JSON (lengths in mm), readable without NumPy."""
    with np.load(paths["stereo.npz"], allow_pickle=False) as data:
        arrays = {key: data[key] for key in STEREO_ARRAYS if key in data.files}
        stereo_rms = float(np.asarray(data["rms_error"]).reshape(-1)[0])
    cameras = {}
    for name in ("a", "b"):
        mono = json.loads(paths[f"camera_{name}.json"].read_text(encoding="utf-8"))
        cameras[name] = {"index": manifest["camera_indices"][name],
                         "camera_matrix": _plain(arrays.pop(f"camera_matrix_{name}")),
                         "dist_coeffs": _plain(np.ravel(arrays.pop(f"dist_coeffs_{name}"))),
                         "rms_reprojection_error_px": mono["rms_reprojection_error"]}
    stereo = {key: _plain(value) for key, value in arrays.items()}
    stereo.update(rms_stereo_error_px=stereo_rms, baseline_mm=float(np.linalg.norm(arrays["translation"])))
    return {"schema_version": 1, "type": manifest["type"], "created_utc": manifest.get("created_utc"),
            "board": manifest["board"], "image_size": manifest["image_size"], "backend": manifest["backend"],
            "length_unit": "mm", "convention": "OpenCV stereoCalibrate: X_b = rotation @ X_a + translation",
            "cameras": cameras, "stereo": stereo,
            "source_sha256": {name: entry["sha256"] for name, entry in manifest["files"].items()}}


def write_flat_calibration(session: Path, manifest: dict, paths: dict[str, Path]) -> dict:
    """Duplicate the stereo calibration next to the recordings and return its JSON summary."""
    shutil.copyfile(paths["stereo.npz"], session / FLAT_STEREO)
    summary = calibration_summary(manifest, paths)
    write_json(session / FLAT_SUMMARY, summary)
    return summary
