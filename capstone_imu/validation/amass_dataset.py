"""Validate generated virtual-IMU and SMPL24 rotation sequences."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from capstone_imu.core.imu_smpl24 import (
    JOINT_NAMES,
    SENSOR_NAMES,
    forward_kinematics,
    rest_joints_to_offsets,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/amass_dataset_v1"))
    parser.add_argument("--fk-tolerance-m", type=float, default=0.03)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    files = sorted(args.data_dir.glob("*_imu.npz"))
    if not files:
        raise SystemExit(f"No virtual-IMU sequences found in {args.data_dir}")
    failed = 0
    total_windows = 0
    for path in files:
        try:
            with np.load(path, allow_pickle=False) as data:
                imu = np.asarray(data["imu_data"], dtype=np.float32)
                local = np.asarray(data["all_local_rotations"], dtype=np.float32)
                global_rot = np.asarray(data["all_global_rotations"], dtype=np.float32)
                joints = np.asarray(data["all_joint_positions"], dtype=np.float32)
                rest = np.asarray(data["smpl_rest_joints"], dtype=np.float32)
                names = [value.decode() if isinstance(value, bytes) else str(value) for value in data["all_joint_names"]]
                sensor_names = [value.decode() if isinstance(value, bytes) else str(value) for value in data["sensor_names"]]
                rate = float(np.asarray(data["frame_rate"]).reshape(()))
            if imu.ndim != 3 or imu.shape[1:] != (8, 6):
                raise ValueError(f"imu_data shape is {imu.shape}, expected [T,8,6]")
            frame_count = len(imu)
            if local.shape != (frame_count, 24, 3, 3):
                raise ValueError(f"all_local_rotations shape is {local.shape}, expected [T,24,3,3]")
            if global_rot.shape != local.shape:
                raise ValueError(f"all_global_rotations shape is {global_rot.shape}, expected {local.shape}")
            if joints.shape != (frame_count, 24, 3) or rest.shape != (24, 3):
                raise ValueError(f"SMPL position/rest shapes are invalid: {joints.shape}, {rest.shape}")
            if not np.isclose(rate, 50.0):
                raise ValueError(f"frame rate is {rate:g}, expected 50 Hz")
            if names != list(JOINT_NAMES):
                raise ValueError("joint order does not match the canonical SMPL24 order")
            if sensor_names != list(SENSOR_NAMES):
                raise ValueError("sensor order does not match the model contract")
            if not all(np.isfinite(array).all() for array in (imu, local, global_rot, joints, rest)):
                raise ValueError("non-finite values or invalid 24-joint names")
            det_error = float(np.abs(np.linalg.det(local) - 1.0).max())
            ortho_error = float(np.abs(local @ np.swapaxes(local, -1, -2) - np.eye(3)).max())
            if det_error > 2e-3 or ortho_error > 2e-3:
                raise ValueError(f"rotations outside SO(3): det error {det_error:g}, orthogonality error {ortho_error:g}")

            offsets = rest_joints_to_offsets(torch.from_numpy(rest))
            reconstructed = forward_kinematics(
                torch.from_numpy(local).unsqueeze(0), offsets.unsqueeze(0)
            )[0].numpy()
            target = joints - joints[:, :1]
            fk_error = float(np.linalg.norm(reconstructed - target, axis=-1).mean())
            fk_max = float(np.linalg.norm(reconstructed - target, axis=-1).max())
            if fk_error > args.fk_tolerance_m:
                raise ValueError(
                    f"FK mean error {fk_error * 1000:.1f} mm exceeds {args.fk_tolerance_m * 1000:.1f} mm"
                )
            usable = max(0, frame_count - 10)
            total_windows += max(0, (usable - 250) // 250 + 1)
            print(
                f"OK {path.name}: {frame_count} frames, det error {det_error:.2g}, "
                f"FK mean/max {fk_error * 1000:.1f}/{fk_max * 1000:.1f} mm"
            )
        except Exception as error:
            failed += 1
            print(f"FAIL {path.name}: {error}")
    print(f"\nValidated {len(files) - failed}/{len(files)} sequences")
    print(f"Unique non-overlap 5s windows: {total_windows:,} / 10,000 target")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
