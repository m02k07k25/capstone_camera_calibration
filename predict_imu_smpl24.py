"""Predict pelvis-frame SMPL24 joint positions for one IMU sequence NPZ."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from imu_smpl24 import JOINT_NAMES, SENSOR_NAMES, load_imu_features, load_model_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Checkpoint from train_imu_smpl24.py")
    parser.add_argument("--input", type=Path, required=True, help="NPZ with imu_data and sensor_orientations")
    parser.add_argument("--output", type=Path, required=True, help="New NPZ path for predicted joints")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--stride", type=int, default=0, help="Inference overlap step; 0 uses one quarter window")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict_sequence(
    model,
    features: np.ndarray,
    checkpoint: dict,
    device: torch.device,
    stride: int,
) -> np.ndarray:
    window_size = int(checkpoint["window_size"])
    if stride <= 0:
        stride = max(1, window_size // 4)
    if stride > window_size:
        raise ValueError("Inference stride must not exceed the model window size")
    if len(features) == 0:
        raise ValueError("Input sequence contains no frames")

    x_mean = checkpoint["input_mean"].to(device).view(1, 1, -1)
    x_std = checkpoint["input_std"].to(device).view(1, 1, -1).clamp_min(1e-3)
    y_mean = checkpoint["target_mean"].to(device).view(1, 1, len(JOINT_NAMES), 3)
    y_std = checkpoint["target_std"].to(device).view(1, 1, len(JOINT_NAMES), 3).clamp_min(1e-3)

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

    weights = np.hanning(window_size + 2)[1:-1].astype(np.float32)
    weighted_sum = np.zeros((len(padded), len(JOINT_NAMES), 3), dtype=np.float64)
    weight_sum = np.zeros(len(padded), dtype=np.float64)
    model.eval()
    for start in starts:
        stop = start + window_size
        window = torch.from_numpy(padded[start:stop].copy()).to(device).unsqueeze(0)
        normalized = (window - x_mean) / x_std
        normalized_prediction = model(normalized)
        prediction_m = (normalized_prediction * y_std + y_mean)[0].cpu().numpy()
        weighted_sum[start:stop] += prediction_m * weights[:, None, None]
        weight_sum[start:stop] += weights

    predictions = (weighted_sum / np.maximum(weight_sum[:, None, None], 1e-8)).astype(np.float32)
    return predictions[:frame_count]


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    device = resolve_device(args.device)
    model, checkpoint = load_model_checkpoint(args.model, device)
    features, timestamps, frame_rate = load_imu_features(args.input)
    expected_rate = float(checkpoint.get("frame_rate_hz", frame_rate))
    if not np.isclose(frame_rate, expected_rate):
        raise SystemExit(
            f"Input is sampled at {frame_rate:g} Hz but this model expects {expected_rate:g} Hz; "
            "resample the sequence before prediction"
        )
    predictions = predict_sequence(model, features, checkpoint, device, args.stride)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        smpl24_joints_pelvis_m=predictions,
        joint_names=np.asarray(JOINT_NAMES),
        sensor_names=np.asarray(SENSOR_NAMES),
        timestamps=timestamps,
        frame_rate=np.asarray(frame_rate, dtype=np.float32),
        coordinate_frame=np.asarray("pelvis IMU frame, pelvis-centered"),
        units=np.asarray("meters"),
        model=np.asarray("IMUSMPL24Model; predicts 24 joint positions, not SMPL axis-angle pose parameters"),
    )
    print(f"Saved {len(predictions)} frames of SMPL24 joint positions: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
