"""Optional 'realism' augmentation for AMASS virtual-IMU pretraining (opt-in, default off).

Motivated by the 2026-11-05 real session:
  * yaw:     the pretrained models' zero-shot error changed 24 -> 31 deg just by rotating the
             world heading, so the world yaw is randomised per window (labels rotate with it);
  * mount:   real sensors sit a few degrees (or tens, on soft tissue) off the virtual bone frame;
  * noise:   white noise + per-window bias on accel/gyro;
  * rot_max / noise_frac: bounded variants matched to the 2026-11-05 sessions (real vs camera bone axis
             3-6 deg on the forearm, 10-16 deg constant offset on the upper arm; static sensor noise
             0.4-3 % of the virtual channel std): a fixed per-window rotation of at most rot_max_deg and
             white noise whose std is at most noise_frac of each channel's training std;
  * chest:   the chest node was missing and was replaced by the pelvis at inference time.

Works on normalised batches inside the trainer: features are de-normalised, augmented in
physical units, and re-normalised with the training mean/std.
"""
from __future__ import annotations

import math

import torch

from capstone_imu.core.imu_smpl24 import matrix_to_rotation_6d, rotation_6d_to_matrix

PELVIS, CHEST = 6, 7


def yaw_matrix(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    z, o = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack((torch.stack((c, -s, z), -1), torch.stack((s, c, z), -1), torch.stack((z, z, o), -1)), -2)


def axis_angle_to_matrix(v: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-9)
    k = v / theta
    K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s = torch.sin(theta)[..., None]
    c = torch.cos(theta)[..., None]
    return torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K) + s * K + (1 - c) * (K @ K)


class RealismAugment:
    def __init__(self, input_mean, input_std, yaw: bool = False, mount_deg: float = 0.0, noise: bool = False,
                 chest_dropout: float = 0.0, seed: int = 0, rot_max_deg: float = 0.0, noise_frac: float = 0.0) -> None:
        self.mean = torch.as_tensor(input_mean, dtype=torch.float32).view(1, 1, 8, 12)
        self.std = torch.as_tensor(input_std, dtype=torch.float32).view(1, 1, 8, 12)
        self.yaw, self.mount_deg, self.noise, self.chest_dropout = yaw, mount_deg, noise, chest_dropout
        self.rot_max_deg, self.noise_frac = rot_max_deg, noise_frac
        self.generator = None
        self.seed = seed

    @property
    def enabled(self) -> bool:
        return (self.yaw or self.mount_deg > 0 or self.noise or self.chest_dropout > 0
                or self.rot_max_deg > 0 or self.noise_frac > 0)

    def config(self) -> dict:
        return {"yaw": self.yaw, "mount_deg": self.mount_deg, "noise": self.noise, "chest_dropout": self.chest_dropout,
                "rot_max_deg": self.rot_max_deg, "noise_frac": self.noise_frac}

    def _rand(self, *shape, device):
        if self.generator is None or self.generator.device != device:
            self.generator = torch.Generator(device=device)
            self.generator.manual_seed(self.seed)
        return torch.rand(*shape, device=device, generator=self.generator)

    def _randn(self, *shape, device):
        self._rand(1, device=device)  # make sure the generator exists on this device
        return torch.randn(*shape, device=device, generator=self.generator)

    @torch.no_grad()
    def __call__(self, features, target_6d, target_positions):
        """features [B,T,96] (normalised), target_6d [B,T,24,6], target_positions [B,T,24,3]."""
        if not self.enabled:
            return features, target_6d, target_positions
        device = features.device
        mean, std = self.mean.to(device), self.std.to(device)
        B, T = features.shape[:2]
        x = features.view(B, T, 8, 12) * std + mean
        acc, gyro = x[..., 0:3].clone(), x[..., 3:6].clone()
        col0, col1 = x[..., 6:9].clone(), x[..., 9:12].clone()
        rotations = []
        if self.mount_deg > 0:
            rotations.append(axis_angle_to_matrix(self._randn(B, 8, 3, device=device) * math.radians(self.mount_deg)))
        if self.rot_max_deg > 0:  # random axis, angle uniform in [0, rot_max_deg], fixed per window and sensor
            axis = self._randn(B, 8, 3, device=device)
            axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-9)
            angle = self._rand(B, 8, 1, device=device) * math.radians(self.rot_max_deg)
            rotations.append(axis_angle_to_matrix(axis * angle))
        for D in rotations:  # [B,8,3,3]: the sensor frame is off the bone frame by D
            R = torch.stack((col0, col1, torch.cross(col0, col1, dim=-1)), dim=-1)                       # [B,T,8,3,3]
            R = R @ D[:, None]
            col0, col1 = R[..., 0], R[..., 1]
            acc = torch.einsum("bsji,btsj->btsi", D, acc)    # D^T a
            gyro = torch.einsum("bsji,btsj->btsi", D, gyro)
        if self.yaw:
            Ry = yaw_matrix(self._rand(B, device=device) * 2 * math.pi)                              # [B,3,3]
            col0 = torch.einsum("bij,btsj->btsi", Ry, col0)
            col1 = torch.einsum("bij,btsj->btsi", Ry, col1)
            root = rotation_6d_to_matrix(target_6d[:, :, 0])
            target_6d = target_6d.clone()
            target_6d[:, :, 0] = matrix_to_rotation_6d(Ry[:, None] @ root)
            target_positions = torch.einsum("bij,btkj->btki", Ry, target_positions)
        if self.noise:
            acc = acc + 0.05 * self._randn(B, T, 8, 3, device=device) + 0.05 * self._randn(B, 1, 8, 3, device=device)
            gyro = gyro + 0.01 * self._randn(B, T, 8, 3, device=device) + 0.005 * self._randn(B, 1, 8, 3, device=device)
        if self.noise_frac > 0:  # white noise, std = U(0, noise_frac) x the channel's training std
            level = self._rand(B, 1, 8, 1, device=device) * self.noise_frac
            acc = acc + level * std[..., 0:3] * self._randn(B, T, 8, 3, device=device)
            gyro = gyro + level * std[..., 3:6] * self._randn(B, T, 8, 3, device=device)
        x = torch.cat((acc, gyro, col0, col1), dim=-1)
        if self.chest_dropout > 0:
            drop = self._rand(B, device=device) < self.chest_dropout
            x[drop, :, CHEST] = x[drop, :, PELVIS]
        return ((x - mean) / std).view(B, T, 96), target_6d, target_positions
