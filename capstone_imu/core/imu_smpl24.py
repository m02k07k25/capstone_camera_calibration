"""IMU-to-SMPL24 rotation model, dataset contract, and geometry helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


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

# SMPL kinematic tree in JOINT_NAMES order. The final hand joints attach to wrists.
JOINT_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)

SENSOR_COUNT = len(SENSOR_NAMES)
JOINT_COUNT = len(JOINT_NAMES)
FEATURES_PER_SENSOR = 12  # accel(3), gyro(3), orientation(6)
INPUT_SIZE = SENSOR_COUNT * FEATURES_PER_SENSOR
ROTATION_SIZE = 6
OUTPUT_SIZE = JOINT_COUNT * ROTATION_SIZE
DEFAULT_WINDOW_SECONDS = 5.0
DEFAULT_FRAME_RATE = 50.0


def _text_array(value: Any) -> list[str]:
    result = []
    for item in np.asarray(value).reshape(-1):
        if isinstance(item, bytes):
            result.append(item.decode("utf-8"))
        else:
            result.append(str(item))
    return result


def matrix_to_rotation_6d(matrices: np.ndarray | torch.Tensor):
    """Return the first two matrix columns, concatenated column-wise."""
    if isinstance(matrices, torch.Tensor):
        return torch.cat((matrices[..., :, 0], matrices[..., :, 1]), dim=-1)
    matrices = np.asarray(matrices)
    return np.concatenate((matrices[..., :, 0], matrices[..., :, 1]), axis=-1)


def rotation_6d_to_matrix(value: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Convert a continuous 6D representation to a proper rotation matrix."""
    if value.shape[-1] != 6:
        raise ValueError(f"Expected a final dimension of 6, got {tuple(value.shape)}")
    first = value[..., :3]
    second = value[..., 3:]

    first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    fallback_first = torch.zeros_like(first)
    fallback_first[..., 0] = 1.0
    col1 = torch.where(first_norm > eps, first / first_norm.clamp_min(eps), fallback_first)

    orthogonal = second - (col1 * second).sum(dim=-1, keepdim=True) * col1
    second_norm = torch.linalg.vector_norm(orthogonal, dim=-1, keepdim=True)
    least_aligned_axis = col1.abs().argmin(dim=-1)
    fallback_axis = F.one_hot(least_aligned_axis, num_classes=3).to(value.dtype)
    fallback_orthogonal = fallback_axis - (fallback_axis * col1).sum(dim=-1, keepdim=True) * col1
    fallback_orthogonal = F.normalize(fallback_orthogonal, dim=-1, eps=eps)
    col2 = torch.where(
        second_norm > eps,
        orthogonal / second_norm.clamp_min(eps),
        fallback_orthogonal,
    )
    col3 = F.normalize(torch.cross(col1, col2, dim=-1), dim=-1, eps=eps)
    return torch.stack((col1, col2, col3), dim=-1)


def rest_joints_to_offsets(rest_joints: torch.Tensor) -> torch.Tensor:
    """Convert global SMPL rest-joint coordinates into parent-relative offsets."""
    if rest_joints.shape[-2:] != (JOINT_COUNT, 3):
        raise ValueError(f"Expected rest joints [..., 24, 3], got {tuple(rest_joints.shape)}")
    offsets = rest_joints.clone()
    for joint_index, parent_index in enumerate(JOINT_PARENTS):
        if parent_index >= 0:
            offsets[..., joint_index, :] = rest_joints[..., joint_index, :] - rest_joints[..., parent_index, :]
    offsets[..., 0, :] = 0.0
    return offsets


def forward_kinematics(rotations: torch.Tensor, rest_offsets: torch.Tensor) -> torch.Tensor:
    """Apply 24 local rotations to rest offsets; returns pelvis-centered joints."""
    if rotations.shape[-3:] != (JOINT_COUNT, 3, 3):
        raise ValueError(f"Expected rotations [..., 24, 3, 3], got {tuple(rotations.shape)}")
    if rest_offsets.shape[-2:] != (JOINT_COUNT, 3):
        raise ValueError(f"Expected rest offsets [..., 24, 3], got {tuple(rest_offsets.shape)}")

    leading_shape = rotations.shape[:-3]
    if rest_offsets.ndim == 2:
        rest_offsets = rest_offsets.expand(*leading_shape, JOINT_COUNT, 3)
    elif rest_offsets.shape[:-2] != leading_shape:
        # A per-batch rest skeleton is shared across all frames.
        if len(leading_shape) >= 2 and rest_offsets.shape[:-2] == (leading_shape[0],):
            rest_offsets = rest_offsets.unsqueeze(1).expand(*leading_shape, JOINT_COUNT, 3)
        else:
            raise ValueError(
                f"Rest offsets {tuple(rest_offsets.shape)} do not match rotations {tuple(rotations.shape)}"
            )

    global_rotations: list[torch.Tensor] = []
    joints: list[torch.Tensor] = []
    for joint_index, parent_index in enumerate(JOINT_PARENTS):
        local_rotation = rotations[..., joint_index, :, :]
        if parent_index < 0:
            global_rotations.append(local_rotation)
            joints.append(torch.zeros_like(rest_offsets[..., joint_index, :]))
        else:
            parent_rotation = global_rotations[parent_index]
            global_rotations.append(parent_rotation @ local_rotation)
            offset = rest_offsets[..., joint_index, :].unsqueeze(-1)
            joints.append(joints[parent_index] + (parent_rotation @ offset).squeeze(-1))
    return torch.stack(joints, dim=-2)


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

    orientation_6d = matrix_to_rotation_6d(orientations)
    features = np.concatenate((imu, orientation_6d), axis=2).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise ValueError(f"{path} contains non-finite IMU or orientation values")

    frame_rate = float(np.asarray(data["frame_rate"]).reshape(())) if "frame_rate" in data else DEFAULT_FRAME_RATE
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


def load_training_sequence(path: str | Path):
    """Load IMU features, 24 local rotations, FK positions, and shape skeleton."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        features, _, timestamps, frame_rate = _read_features(data, path)
        if "all_local_rotations" not in data or "all_joint_positions" not in data:
            raise ValueError(f"{path} must contain all_local_rotations and all_joint_positions")
        if "smpl_rest_joints" not in data:
            raise ValueError(
                f"{path} is missing smpl_rest_joints; regenerate it with "
                "python -m capstone_imu.data.amass.build_dataset"
            )
        joint_names = _text_array(data["all_joint_names"])
        if joint_names != list(JOINT_NAMES):
            raise ValueError(f"{path} SMPL joint order does not match the model contract")
        rotations = np.asarray(data["all_local_rotations"], dtype=np.float32)
        joints = np.asarray(data["all_joint_positions"], dtype=np.float32)
        rest_joints = np.asarray(data["smpl_rest_joints"], dtype=np.float32)
        source_group = str(np.asarray(data["source_group"]).reshape(())) if "source_group" in data else path.stem

    if rotations.shape != (len(features), JOINT_COUNT, 3, 3):
        raise ValueError(
            f"{path} all_local_rotations must have shape [T, {JOINT_COUNT}, 3, 3]; got {rotations.shape}"
        )
    if joints.shape != (len(features), JOINT_COUNT, 3):
        raise ValueError(f"{path} all_joint_positions must have shape [T, 24, 3]; got {joints.shape}")
    if rest_joints.shape != (JOINT_COUNT, 3):
        raise ValueError(f"{path} smpl_rest_joints must have shape [24, 3]; got {rest_joints.shape}")
    if not all(np.isfinite(value).all() for value in (rotations, joints, rest_joints)):
        raise ValueError(f"{path} contains non-finite SMPL labels")
    if len(timestamps) != len(features) or not np.isfinite(timestamps).all():
        raise ValueError(f"{path} timestamps must contain one finite value per frame")

    # The model predicts pelvis-centered joint positions through FK.
    joints = joints - joints[:, :1, :]
    rotations_6d = matrix_to_rotation_6d(rotations).astype(np.float32, copy=False)
    offsets = rest_joints_to_offsets(torch.from_numpy(rest_joints)).numpy().astype(np.float32, copy=False)
    return features, rotations_6d, joints.astype(np.float32, copy=False), offsets, timestamps, frame_rate, source_group


class IMUSMPL24Model(nn.Module):
    """Two-layer bidirectional LSTM mapping eight IMUs to 24 local rotations."""

    def __init__(
        self,
        input_size: int = INPUT_SIZE,
        hidden_size: int = 256,
        dropout: float = 0.2,
        layers: int = 2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.output_projection = nn.Linear(hidden_size * 2, OUTPUT_SIZE)
        self.joint_count = JOINT_COUNT
        self.hidden_size = hidden_size
        self.layers = layers
        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.05)
        with torch.no_grad():
            identity_6d = torch.tensor((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
            self.output_projection.bias.copy_(identity_6d.repeat(JOINT_COUNT))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != INPUT_SIZE:
            raise ValueError(f"Expected input [batch, time, {INPUT_SIZE}], got {tuple(features.shape)}")
        hidden, _ = self.lstm(features)
        return self.output_projection(hidden).reshape(
            features.shape[0], features.shape[1], JOINT_COUNT, ROTATION_SIZE
        )


def load_model_checkpoint(path: str | Path, device: torch.device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before the weights_only argument
        checkpoint = torch.load(path, map_location=device)
    config = checkpoint["model_config"]
    architecture = config.get("architecture")
    if architecture == "imu_poser_style_bilstm_6d":
        model = IMUSMPL24Model(
            input_size=int(config["input_size"]),
            hidden_size=int(config["hidden_size"]),
            dropout=float(config["dropout"]),
            layers=int(config.get("layers", 2)),
        ).to(device)
    elif architecture == "imu_smpl24_dilated_tcn_6d":
        from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN

        model = IMUSMPL24TCN(
            input_size=int(config["input_size"]),
            channels=int(config["channels"]),
            dropout=float(config["dropout"]),
            dilations=tuple(int(value) for value in config["dilations"]),
        ).to(device)
    elif architecture == 'imu_smpl24_geometry_tcn_6d':
        from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24GeometryTCN
        model=IMUSMPL24GeometryTCN(checkpoint['input_mean'],checkpoint['input_std'],
            input_size=int(config['input_size']),channels=int(config['channels']),
            dropout=float(config['dropout']),dilations=tuple(int(v) for v in config['dilations'])).to(device)
    elif architecture == "imu_smpl24_tcn_orientation_fusion":
        from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN
        from capstone_imu.core.imu_orientation_fusion import OrientationFusedTCN

        backbone = IMUSMPL24TCN(
            input_size=int(config["input_size"]), channels=int(config["channels"]),
            dropout=float(config["dropout"]), dilations=tuple(int(value) for value in config["dilations"]),
        )
        model = OrientationFusedTCN(backbone, checkpoint["input_mean"], checkpoint["input_std"]).to(device)
    else:
        raise ValueError(
            f"Unsupported IMU-to-SMPL24 checkpoint architecture: {architecture!r}. "
            "Use a checkpoint produced by capstone_imu.training.trainer or "
            "capstone_imu.training.tcn_trainer. Older checkpoints predict joint positions."
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
