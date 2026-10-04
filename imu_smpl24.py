"""Shared data contract and temporal model for IMU-to-SMPL24 joint positions."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


SENSOR_NAMES = (
    "left_upper_arm",
    "left_forearm",
    "left_hand",
    "right_upper_arm",
    "right_forearm",
    "right_hand",
    "pelvis",
    "chest",
)

JOINT_NAMES = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
)

SENSOR_COUNT = len(SENSOR_NAMES)
JOINT_COUNT = len(JOINT_NAMES)
FEATURES_PER_SENSOR = 12  # accel(3), gyro(3), orientation 6D(6)
INPUT_SIZE = SENSOR_COUNT * FEATURES_PER_SENSOR
OUTPUT_SIZE = JOINT_COUNT * 3
DEFAULT_DILATIONS = (1, 2, 4, 8, 16)


def _text_array(value: Any) -> list[str]:
    result = []
    for item in np.asarray(value).reshape(-1):
        if isinstance(item, bytes):
            result.append(item.decode("utf-8"))
        else:
            result.append(str(item))
    return result


def _read_features(data: Any, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    required = {"imu_data", "sensor_orientations", "sensor_names"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"{path} is missing required fields: {', '.join(sorted(missing))}")

    imu = np.asarray(data["imu_data"], dtype=np.float32)
    orientations = np.asarray(data["sensor_orientations"], dtype=np.float32)
    sensor_names = _text_array(data["sensor_names"])
    if sensor_names != list(SENSOR_NAMES):
        raise ValueError(f"{path} sensor order does not match the model contract: {sensor_names}")
    if imu.ndim != 3 or imu.shape[1:] != (SENSOR_COUNT, 6):
        raise ValueError(f"{path} imu_data must have shape [T, {SENSOR_COUNT}, 6]; got {imu.shape}")
    if orientations.shape != (len(imu), SENSOR_COUNT, 3, 3):
        raise ValueError(
            f"{path} sensor_orientations must have shape [T, {SENSOR_COUNT}, 3, 3]; "
            f"got {orientations.shape}"
        )

    # The first two columns are a continuous 6D representation of each rotation.
    orientation_6d = orientations[:, :, :, :2].reshape(len(imu), SENSOR_COUNT, 6)
    features = np.concatenate((imu, orientation_6d), axis=2).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise ValueError(f"{path} contains non-finite IMU or orientation values")

    frame_rate = float(np.asarray(data["frame_rate"]).reshape(())) if "frame_rate" in data else 50.0
    if not np.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError(f"{path} has an invalid frame_rate: {frame_rate}")
    timestamps = np.asarray(data["timestamps"]) if "timestamps" in data else np.arange(len(imu)) / frame_rate
    return features.reshape(len(imu), INPUT_SIZE), orientations, timestamps, frame_rate


def load_imu_features(path: str | Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Load model inputs, timestamps, and rate from a generated or live IMU NPZ."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        features, _, timestamps, frame_rate = _read_features(data, path)
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if len(timestamps) != len(features) or not np.isfinite(timestamps).all():
        raise ValueError(f"{path} timestamps must contain one finite value per frame")
    return features, timestamps, frame_rate


def load_training_sequence(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Load inputs and pelvis-frame SMPL24 positions from one generated sequence."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        features, orientations, timestamps, frame_rate = _read_features(data, path)
        if "all_joint_positions" not in data or "all_joint_names" not in data:
            raise ValueError(f"{path} must contain all_joint_positions and all_joint_names")
        joint_names = _text_array(data["all_joint_names"])
        if joint_names != list(JOINT_NAMES):
            raise ValueError(f"{path} SMPL joint order does not match the model contract")
        joints = np.asarray(data["all_joint_positions"], dtype=np.float32)

    if joints.shape != (len(features), JOINT_COUNT, 3):
        raise ValueError(
            f"{path} all_joint_positions must have shape [T, {JOINT_COUNT}, 3]; got {joints.shape}"
        )
    if len(timestamps) != len(features) or not np.isfinite(timestamps).all():
        raise ValueError(f"{path} timestamps must contain one finite value per frame")
    if not np.isfinite(joints).all():
        raise ValueError(f"{path} contains non-finite SMPL joint positions")

    # Express every joint relative to the pelvis and in the pelvis IMU frame.
    relative_world = joints - joints[:, :1, :]
    pelvis_sensor_index = SENSOR_NAMES.index("pelvis")
    pelvis_world_from_local = orientations[:, pelvis_sensor_index]
    target = np.einsum("tji,tkj->tki", pelvis_world_from_local, relative_world)
    return features, target.astype(np.float32, copy=False), timestamps, frame_rate


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.activation = nn.GELU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.activation(value + self.layers(value))


class IMUSMPL24Model(nn.Module):
    """Dilated temporal convolution mapping 8 IMUs to 24 pelvis-frame joint positions."""

    def __init__(
        self,
        input_size: int = INPUT_SIZE,
        hidden_size: int = 128,
        dropout: float = 0.1,
        dilations: tuple[int, ...] = DEFAULT_DILATIONS,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_size, hidden_size, kernel_size=1)
        self.blocks = nn.Sequential(
            *(ResidualTemporalBlock(hidden_size, dilation, dropout) for dilation in dilations)
        )
        self.output_projection = nn.Conv1d(hidden_size, OUTPUT_SIZE, kernel_size=1)
        self.joint_count = JOINT_COUNT

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != INPUT_SIZE:
            raise ValueError(f"Expected input [batch, time, {INPUT_SIZE}], got {tuple(features.shape)}")
        hidden = self.input_projection(features.transpose(1, 2))
        hidden = self.blocks(hidden)
        output = self.output_projection(hidden).transpose(1, 2)
        output = output.reshape(output.shape[0], output.shape[1], self.joint_count, 3)
        # Targets are pelvis-centered, so the root joint is exactly the origin.
        return torch.cat((torch.zeros_like(output[:, :, :1]), output[:, :, 1:]), dim=2)


def load_model_checkpoint(path: str | Path, device: torch.device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before the weights_only argument
        checkpoint = torch.load(path, map_location=device)
    config = checkpoint["model_config"]
    model = IMUSMPL24Model(
        input_size=int(config["input_size"]),
        hidden_size=int(config["hidden_size"]),
        dropout=float(config["dropout"]),
        dilations=tuple(int(value) for value in config["dilations"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
