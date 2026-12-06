"""Predict per-frame SMPL24 local rotations from an eight-IMU NPZ sequence."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from capstone_imu.core.imu_smpl24 import (
    JOINT_NAMES,
    JOINT_PARENTS,
    SENSOR_NAMES,
    load_imu_features,
    load_model_checkpoint,
    rotation_6d_to_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="BiLSTM or TCN model checkpoint")
    parser.add_argument("--input", type=Path, required=True, help="NPZ with imu_data and sensor_orientations")
    parser.add_argument("--output", type=Path, required=True, help="New NPZ path for SMPL24 rotations")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--stride", type=int, default=0, help="Inference step; 0 uses one quarter window")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _global_rotations(local_rotations: np.ndarray) -> np.ndarray:
    result = np.zeros_like(local_rotations)
    for joint_index, parent_index in enumerate(JOINT_PARENTS):
        if parent_index < 0:
            result[:, joint_index] = local_rotations[:, joint_index]
        else:
            result[:, joint_index] = result[:, parent_index] @ local_rotations[:, joint_index]
    return result


@torch.no_grad()
def predict_sequence(
    model,
    features: np.ndarray,
    checkpoint: dict,
    device: torch.device,
    stride: int,
) -> np.ndarray:
    """Return local rotations [T,24,3,3], blending overlap by quaternion mean."""
    window_size = int(checkpoint["window_size"])
    if stride <= 0:
        stride = max(1, window_size // 4)
    if stride > window_size:
        raise ValueError("Inference stride must not exceed the model window size")
    if len(features) == 0:
        raise ValueError("Input sequence contains no frames")

    x_mean = checkpoint["input_mean"].to(device).view(1, 1, -1)
    x_std = checkpoint["input_std"].to(device).view(1, 1, -1).clamp_min(1e-3)
    frame_count = len(features)
    if frame_count < window_size:
        padded = np.pad(features, ((0, window_size - frame_count), (0, 0)), mode="edge")
        starts = [0]
    else:
        starts = list(range(0, frame_count - window_size + 1, stride))
        final_start = frame_count - window_size
        if starts[-1] != final_start:
            starts.append(final_start)
        padded = features

    weights = np.hanning(window_size + 2)[1:-1].astype(np.float64)
    quaternion_sum = np.zeros((len(padded), len(JOINT_NAMES), 4), dtype=np.float64)
    reference_quaternion = np.zeros_like(quaternion_sum)
    weight_sum = np.zeros(len(padded), dtype=np.float64)
    model.eval()
    for start in starts:
        stop = start + window_size
        window = torch.from_numpy(padded[start:stop].copy()).to(device).unsqueeze(0)
        normalized = (window - x_mean) / x_std
        predicted_6d = model(normalized)[0]
        predicted_matrices = rotation_6d_to_matrix(predicted_6d).cpu().numpy()
        # Flatten for SciPy < 1.16, whose Rotation accepts only [N, 3, 3].
        quaternions = Rotation.from_matrix(predicted_matrices.reshape(-1, 3, 3)).as_quat().reshape(
            predicted_matrices.shape[:-2] + (4,)
        )
        for frame_offset, frame_index in enumerate(range(start, stop)):
            weight = weights[frame_offset]
            current = quaternions[frame_offset]
            if weight_sum[frame_index] == 0:
                reference_quaternion[frame_index] = current
            signs = np.sign(np.sum(current * reference_quaternion[frame_index], axis=-1, keepdims=True))
            signs[signs == 0] = 1.0
            quaternion_sum[frame_index] += current * signs * weight
            weight_sum[frame_index] += weight

    norms = np.linalg.norm(quaternion_sum, axis=-1, keepdims=True)
    blended_quaternions = quaternion_sum / np.maximum(norms, 1e-12)
    blended = Rotation.from_quat(blended_quaternions.reshape(-1, 4)).as_matrix().reshape(
        blended_quaternions.shape[:-1] + (3, 3)
    ).astype(np.float32)
    return blended[:frame_count]


@dataclass(frozen=True)
class PosePrediction:
    """Typed output contract shared by prediction and file export."""

    smpl_pose_axis_angle: np.ndarray
    joint_local_rotations: np.ndarray
    joint_global_rotations: np.ndarray
    timestamps: np.ndarray
    frame_rate: float


class IMUSMPL24Predictor:
    """Load a trained checkpoint once and predict SMPL24 poses for sequences."""

    def __init__(self, model_path: Path, device_name: str = "auto") -> None:
        self.device = resolve_device(device_name)
        self.model, self.checkpoint = load_model_checkpoint(model_path, self.device)

    def predict(self, input_path: Path, stride: int = 0) -> PosePrediction:
        features, timestamps, frame_rate = load_imu_features(input_path)
        expected_rate = float(self.checkpoint.get("frame_rate_hz", frame_rate))
        if not np.isclose(frame_rate, expected_rate):
            raise ValueError(
                f"Input is sampled at {frame_rate:g} Hz but this model expects {expected_rate:g} Hz; "
                "resample the sequence before prediction"
            )
        local_rotations = predict_sequence(self.model, features, self.checkpoint, self.device, stride)
        global_rotations = _global_rotations(local_rotations)
        axis_angle = Rotation.from_matrix(local_rotations.reshape(-1, 3, 3)).as_rotvec()
        pose_axis_angle = axis_angle.reshape(len(local_rotations), 72).astype(np.float32)
        return PosePrediction(
            smpl_pose_axis_angle=pose_axis_angle,
            joint_local_rotations=local_rotations,
            joint_global_rotations=global_rotations,
            timestamps=timestamps,
            frame_rate=frame_rate,
        )

    @staticmethod
    def save(prediction: PosePrediction, output_path: Path, model_architecture: str = "unknown") -> None:
        np.savez_compressed(
            output_path,
            smpl_pose_axis_angle=prediction.smpl_pose_axis_angle,
            joint_local_rotations=prediction.joint_local_rotations,
            joint_global_rotations=prediction.joint_global_rotations,
            joint_names=np.asarray(JOINT_NAMES),
            sensor_names=np.asarray(SENSOR_NAMES),
            timestamps=prediction.timestamps,
            frame_rate=np.asarray(prediction.frame_rate, dtype=np.float32),
            rotation_representation=np.asarray("SMPL local rotations; root rotation is global_orient"),
            axis_angle_order=np.asarray("24 joints x 3; shape [T,72]"),
            model=np.asarray(model_architecture),
        )


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    predictor = IMUSMPL24Predictor(args.model, args.device)
    prediction = predictor.predict(args.input, args.stride)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    architecture = str(predictor.checkpoint.get("model_config", {}).get("architecture", "unknown"))
    predictor.save(prediction, args.output, architecture)
    print(f"Saved {len(prediction.joint_local_rotations)} frames of SMPL24 rotations: {args.output}")
    print(f"SMPL axis-angle shape: {prediction.smpl_pose_axis_angle.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
