"""Validate and combine AMASS and synthetic rehab virtual-IMU sequences."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np


OUTPUT_DIRECTORY = Path("outputs/final_virtual_dataset")
DATA_DIRECTORY = OUTPUT_DIRECTORY / "sequences"
SOURCE_GROUPS = (
    ("amass", Path("outputs/amass_dataset_v1"), "amass_*_imu.npz"),
    ("rehab", Path("outputs/rehab_dataset"), "rehab_*_imu.npz"),
)
REQUIRED_KEYS = {
    "imu_data", "accelerometer", "gyroscope", "sensor_orientations", "sensor_positions",
    "target_joint_positions", "target_joint_rotations", "all_joint_positions",
    "all_local_rotations", "all_global_rotations", "smpl_rest_joints", "sensor_names",
    "target_joint_names", "all_joint_names", "frame_rate", "source_file", "source_group",
}


def validate_sequence(path: Path) -> tuple[int, float, str, str]:
    with np.load(path, allow_pickle=False) as data:
        missing = REQUIRED_KEYS - set(data.files)
        if missing:
            raise ValueError("missing fields: " + ", ".join(sorted(missing)))
        imu = np.asarray(data["imu_data"])
        sensor_orientations = np.asarray(data["sensor_orientations"])
        target_positions = np.asarray(data["target_joint_positions"])
        target_rotations = np.asarray(data["target_joint_rotations"])
        all_positions = np.asarray(data["all_joint_positions"])
        local_rotations = np.asarray(data["all_local_rotations"])
        global_rotations = np.asarray(data["all_global_rotations"])
        rest_joints = np.asarray(data["smpl_rest_joints"])
        sensor_names = [value.decode() if isinstance(value, bytes) else str(value) for value in data["sensor_names"]]
        joint_names = [value.decode() if isinstance(value, bytes) else str(value) for value in data["all_joint_names"]]
        frame_rate = float(np.asarray(data["frame_rate"]).reshape(()))
        source_file = str(np.asarray(data["source_file"]).reshape(()))
        source_group = str(np.asarray(data["source_group"]).reshape(()))

    frame_count = len(imu)
    expected_shapes = {
        "imu_data": (frame_count, 8, 6),
        "sensor_orientations": (frame_count, 8, 3, 3),
        "target_joint_positions": (frame_count, 8, 3),
        "target_joint_rotations": (frame_count, 8, 3, 3),
        "all_joint_positions": (frame_count, 24, 3),
        "all_local_rotations": (frame_count, 24, 3, 3),
        "all_global_rotations": (frame_count, 24, 3, 3),
        "smpl_rest_joints": (24, 3),
    }
    arrays = {
        "imu_data": imu,
        "sensor_orientations": sensor_orientations,
        "target_joint_positions": target_positions,
        "target_joint_rotations": target_rotations,
        "all_joint_positions": all_positions,
        "all_local_rotations": local_rotations,
        "all_global_rotations": global_rotations,
        "smpl_rest_joints": rest_joints,
    }
    for key, expected in expected_shapes.items():
        if arrays[key].shape != expected:
            raise ValueError(f"{key} has shape {arrays[key].shape}; expected {expected}")
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} contains NaN or infinity")
    if sensor_names != [
        "left_upper_arm", "left_forearm", "left_hand", "right_upper_arm",
        "right_forearm", "right_hand", "pelvis", "chest",
    ]:
        raise ValueError("sensor order does not match the model contract")
    if joint_names != [
        "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
        "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
        "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
    ]:
        raise ValueError("SMPL joint order does not match the 24-joint model contract")
    if frame_count < 3 or not np.isclose(frame_rate, 50.0):
        raise ValueError(f"expected at least 3 frames at 50 Hz, got {frame_count} frames at {frame_rate:g} Hz")
    determinant_error = np.abs(np.linalg.det(local_rotations) - 1.0).max()
    orthogonal_error = np.abs(local_rotations @ np.swapaxes(local_rotations, -1, -2) - np.eye(3)).max()
    if determinant_error > 2e-3 or orthogonal_error > 2e-3:
        raise ValueError(f"local rotations are not valid SO(3) matrices (det={determinant_error:g}, ortho={orthogonal_error:g})")
    return frame_count, frame_rate, source_file, source_group


def main() -> int:
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    index_rows = []
    total_frames = 0
    success_count = 0
    failed_count = 0
    for data_type, directory, pattern in SOURCE_GROUPS:
        files = sorted(directory.glob(pattern))
        print(f"\n{data_type}: {len(files)} sequences")
        for dataset_path in files:
            try:
                frame_count, frame_rate, source_file, source_group = validate_sequence(dataset_path)
                output_name = f"{data_type}_{dataset_path.name}"
                output_path = DATA_DIRECTORY / output_name
                shutil.copy2(dataset_path, output_path)
                duration = frame_count / frame_rate
                index_rows.append({
                    "dataset_file": output_name,
                    "data_type": data_type,
                    "source_file": source_file,
                    "source_group": source_group,
                    "frame_count": frame_count,
                    "frame_rate": frame_rate,
                    "duration_sec": round(duration, 3),
                    "status": "success",
                    "error": "",
                })
                total_frames += frame_count
                success_count += 1
            except Exception as error:
                failed_count += 1
                index_rows.append({
                    "dataset_file": dataset_path.name,
                    "data_type": data_type,
                    "source_file": "",
                    "source_group": "",
                    "frame_count": 0,
                    "frame_rate": 0,
                    "duration_sec": 0,
                    "status": "failed",
                    "error": str(error),
                })
                print(f"Skip {dataset_path.name}: {error}")

    index_path = OUTPUT_DIRECTORY / "dataset_index.csv"
    with index_path.open("w", newline="", encoding="utf-8-sig") as file:
        fields = ["dataset_file", "data_type", "source_file", "source_group", "frame_count", "frame_rate", "duration_sec", "status", "error"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(index_rows)
    total_windows = sum(
        max(0, (row["frame_count"] - 10 - 250) // 250 + 1)
        for row in index_rows if row["status"] == "success"
    )
    print(f"\nCombined sequences: {success_count}; rejected: {failed_count}")
    print(f"Total unique non-overlap 5s windows: {total_windows:,} / 10,000 target")
    print(f"Total motion duration: {total_frames / 50 / 3600:.2f} hours")
    print(f"Data: {DATA_DIRECTORY}; index: {index_path}")
    return 0 if success_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
