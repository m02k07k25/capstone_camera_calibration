"""Fuse a learned full-body pose with calibrated segment orientations from inputs.

This assumes sensor rotations already share a world frame and have been calibrated
to SMPL segment axes. It does not estimate sensor heading or mounting calibration.
"""
from __future__ import annotations

import torch
from torch import nn

from capstone_imu.core.imu_smpl24 import (
    INPUT_SIZE, JOINT_PARENTS, matrix_to_rotation_6d, rotation_6d_to_matrix,
)


class OrientationFusedTCN(nn.Module):
    architecture = "imu_smpl24_tcn_orientation_fusion"
    # Joint -> input sensor index. Legacy hand sensors are attached near wrists.
    OBSERVED = ((0, 6), (9, 7), (16, 0), (17, 3), (18, 1), (19, 4), (20, 2), (21, 5))

    def __init__(self, backbone: nn.Module, input_mean, input_std):
        super().__init__()
        self.backbone = backbone
        mean = torch.as_tensor(input_mean, dtype=torch.float32).reshape(1, 1, INPUT_SIZE).clone()
        std = torch.as_tensor(input_std, dtype=torch.float32).reshape(1, 1, INPUT_SIZE).clone()
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Fusion normalization must be finite with positive standard deviations")
        self.register_buffer("input_mean", mean)
        self.register_buffer("input_std", std)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        learned_local = rotation_6d_to_matrix(self.backbone(features))
        raw = (features * self.input_std + self.input_mean).reshape(*features.shape[:2], 8, 12)
        measured = rotation_6d_to_matrix(raw[..., 6:12])
        world = []
        for joint, parent in enumerate(JOINT_PARENTS):
            world.append(learned_local[:, :, joint] if parent < 0 else world[parent] @ learned_local[:, :, joint])
        # Keep unobserved global orientations from the learned pose. Derive local
        # rotations from the resulting complete tree, rather than mixing frames.
        for joint, sensor in self.OBSERVED:
            world[joint] = measured[:, :, sensor]
        local = [rotation if JOINT_PARENTS[joint] < 0 else
                 world[JOINT_PARENTS[joint]].transpose(-1, -2) @ rotation
                 for joint, rotation in enumerate(world)]
        return matrix_to_rotation_6d(torch.stack(local, dim=2))
