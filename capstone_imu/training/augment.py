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
  * tissue:  skin/soft-tissue slip that grows with the segment's own motion (upper arm on the deltoid
             under-rotated ~30 % on 2026-11-05): the sensor turns by v(t) = integral of G w_bone dt with a
             random gain matrix G per window (|G| up to tissue_gain on the upper arms, 0.35x elsewhere);
  * noise_lowpass: band-limit the noise_frac noise to ~6 Hz like the real (and virtual) 6 Hz filtering;
  * chest:   the chest node was missing and was replaced by the pelvis at inference time.

Works on normalised batches inside the trainer: features are de-normalised, augmented in
physical units, and re-normalised with the training mean/std.
"""
from __future__ import annotations

import math

import torch

from capstone_imu.core.imu_smpl24 import matrix_to_rotation_6d, rotation_6d_to_matrix

PELVIS, CHEST = 6, 7
DT = 1.0 / 50.0
TISSUE_SCALE = (1.0, 0.35, 0.35, 1.0, 0.35, 0.35, 0.35, 0.35)  # upper arms slip most


def band_limit(noise: torch.Tensor, taps: int = 9) -> torch.Tensor:
    """Low-pass [B,T,S,C] noise along T with a unit-energy Hann FIR (~6 Hz at 50 Hz); keeps white-noise std."""
    window = torch.hann_window(taps + 2, periodic=False, device=noise.device, dtype=noise.dtype)[1:-1]
    window = window / torch.linalg.vector_norm(window)
    B, T, S, C = noise.shape
    x = noise.permute(0, 2, 3, 1).reshape(B * S * C, 1, T)
    y = torch.nn.functional.conv1d(x, window.view(1, 1, -1), padding=taps // 2)
    return y.view(B, S, C, T).permute(0, 3, 1, 2)


def vee_rate(D: torch.Tensor, dt: float = DT) -> torch.Tensor:
    """Angular velocity of a rotation sequence D [B,T,S,3,3] in its own frame (first-order, per sample)."""
    M = D[:, :-1].transpose(-1, -2) @ D[:, 1:]
    w = torch.stack((M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]), -1) / (2 * dt)
    return torch.cat((w, w[:, -1:]), dim=1)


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
                 chest_dropout: float = 0.0, seed: int = 0, rot_max_deg: float = 0.0, noise_frac: float = 0.0,
                 tissue_gain: float = 0.0, noise_lowpass: bool = False, wobble_max_deg: float = 0.0, frame_rate: int = 50) -> None:
        self.dt = 1.0 / frame_rate
        self.mean = torch.as_tensor(input_mean, dtype=torch.float32).view(1, 1, 8, 12)
        self.std = torch.as_tensor(input_std, dtype=torch.float32).view(1, 1, 8, 12)
        self.yaw, self.mount_deg, self.noise, self.chest_dropout = yaw, mount_deg, noise, chest_dropout
        self.rot_max_deg, self.noise_frac = rot_max_deg, noise_frac
        self.tissue_gain, self.noise_lowpass = tissue_gain, noise_lowpass
        if not math.isfinite(wobble_max_deg) or wobble_max_deg < 0:
            raise ValueError('wobble_max_deg must be finite and non-negative')
        self.wobble_max_deg = wobble_max_deg
        self.generator = None
        self.seed = seed

    @property
    def enabled(self) -> bool:
        return (self.yaw or self.mount_deg > 0 or self.noise or self.chest_dropout > 0
                or self.rot_max_deg > 0 or self.noise_frac > 0 or self.tissue_gain > 0 or self.wobble_max_deg > 0)

    def config(self) -> dict:
        result = {"yaw": self.yaw, "mount_deg": self.mount_deg, "noise": self.noise, "chest_dropout": self.chest_dropout,
                "rot_max_deg": self.rot_max_deg, "noise_frac": self.noise_frac,
                "tissue_gain": self.tissue_gain, "noise_lowpass": self.noise_lowpass}
        if self.wobble_max_deg:result['wobble_max_deg']=self.wobble_max_deg
        return result

    def state_dict(self):
        """Keep augmentation draws reproducible across interrupted training."""
        return {'seed':self.seed,'generator_state':None if self.generator is None else self.generator.get_state().cpu()}

    def load_state_dict(self,state,device):
        self.seed=int(state['seed'])
        if state['generator_state'] is None:self.generator=None
        else:
            self.generator=torch.Generator(device=device)
            self.generator.set_state(state['generator_state'].cpu())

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
        if self.wobble_max_deg > 0:
            # Smooth rotational slip around a fixed sensor point, 0.4--1.5 Hz.
            # D(0)=I, |angle(D)|<=wobble_max_deg. Include D's own angular rate;
            # rotating orientation alone would make gyro and orientation inconsistent.
            axis=self._randn(B,8,3,device=device)
            axis=axis/torch.linalg.vector_norm(axis,dim=-1,keepdim=True).clamp_min(1e-9)
            amplitude=self._rand(B,8,1,device=device)*math.radians(self.wobble_max_deg)
            frequency=.4+1.1*self._rand(B,8,1,device=device)
            phase=2*math.pi*self._rand(B,8,1,device=device)
            tt=torch.arange(T,device=device,dtype=features.dtype).view(1,T,1,1)*self.dt
            argument=2*math.pi*frequency[:,None]*tt+phase[:,None]
            angle=.5*amplitude[:,None]*(torch.sin(argument)-torch.sin(phase[:,None]))
            rate=.5*amplitude[:,None]*2*math.pi*frequency[:,None]*torch.cos(argument)
            D=axis_angle_to_matrix(axis[:,None]*angle)
            R=torch.stack((col0,col1,torch.cross(col0,col1,dim=-1)),dim=-1)@D
            col0,col1=R[...,0],R[...,1]
            acc=torch.einsum('btsji,btsj->btsi',D,acc)
            gyro=torch.einsum('btsji,btsj->btsi',D,gyro)+axis[:,None]*rate
        if self.tissue_gain > 0:  # motion-dependent slip, composed with any preceding sensor perturbation
            scale = torch.tensor(TISSUE_SCALE, device=device).view(1, 8, 1, 1)
            gain = self._rand(B, 8, 1, 1, device=device) * self.tissue_gain * scale
            G = gain * self._randn(B, 8, 3, 3, device=device) / math.sqrt(3.0)
            v = torch.cumsum(torch.einsum("bsij,btsj->btsi", G, gyro), dim=1) * self.dt
            D = axis_angle_to_matrix(v - v[:, :1])                       # [B,T,8,3,3], identity at t0
            R = torch.stack((col0, col1, torch.cross(col0, col1, dim=-1)), dim=-1) @ D
            col0, col1 = R[..., 0], R[..., 1]
            acc = torch.einsum("btsji,btsj->btsi", D, acc)
            gyro = torch.einsum("btsji,btsj->btsi", D, gyro) + vee_rate(D, self.dt)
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
            n_acc, n_gyro = self._randn(B, T, 8, 3, device=device), self._randn(B, T, 8, 3, device=device)
            if self.noise_lowpass:
                n_acc, n_gyro = band_limit(n_acc), band_limit(n_gyro)
            acc = acc + level * std[..., 0:3] * n_acc
            gyro = gyro + level * std[..., 3:6] * n_gyro
        x = torch.cat((acc, gyro, col0, col1), dim=-1)
        if self.chest_dropout > 0:
            drop = self._rand(B, device=device) < self.chest_dropout
            x[drop, :, CHEST] = x[drop, :, PELVIS]
        return ((x - mean) / std).view(B, T, 96), target_6d, target_positions
