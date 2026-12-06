"""Invariants of the opt-in realism augmentation used for virtual-IMU pretraining."""
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from capstone_imu.core.imu_smpl24 import (JOINT_PARENTS, forward_kinematics, matrix_to_rotation_6d,
                                          rest_joints_to_offsets, rotation_6d_to_matrix)
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS
from capstone_imu.training.augment import RealismAugment

SENSOR_JOINTS = (16, 18, 20, 17, 19, 21, 0, 9)


def global_rotations(local):
    out = [None] * 24
    for j, p in enumerate(JOINT_PARENTS):
        out[j] = local[..., j, :, :] if p < 0 else out[p] @ local[..., j, :, :]
    return torch.stack(out, dim=-3)


def batch(B=3, T=20, seed=0):
    g = np.random.default_rng(seed)
    local = torch.from_numpy(Rotation.from_rotvec(g.normal(0, 0.4, (B * T * 24, 3))).as_matrix().reshape(B, T, 24, 3, 3)).float()
    glob = global_rotations(local)
    sensors = glob[:, :, list(SENSOR_JOINTS)]
    acc = torch.einsum("btsji,j->btsi", sensors, torch.tensor((0.0, 0.0, 9.80665)))
    gyro = torch.from_numpy(g.normal(0, 0.5, (B, T, 8, 3))).float()
    feats = torch.cat((acc, gyro, matrix_to_rotation_6d(sensors)), dim=-1)
    offsets = rest_joints_to_offsets(torch.from_numpy(SMPL_NEUTRAL_REST_JOINTS))
    pos = forward_kinematics(local, offsets)
    return feats, matrix_to_rotation_6d(local), pos, offsets


class AugmentTests(unittest.TestCase):
    def setUp(self):
        self.mean = np.random.default_rng(1).normal(0, 1, 96).astype(np.float32)
        self.std = np.random.default_rng(2).uniform(0.5, 2, 96).astype(np.float32)

    def norm(self, f):
        return (f.reshape(*f.shape[:2], 96) - torch.from_numpy(self.mean)) / torch.from_numpy(self.std)

    def denorm(self, x):
        return (x * torch.from_numpy(self.std) + torch.from_numpy(self.mean)).reshape(*x.shape[:2], 8, 12)

    def test_disabled_is_identity(self):
        feats, t6, pos, _ = batch()
        aug = RealismAugment(self.mean, self.std)
        x, a, b = aug(self.norm(feats), t6, pos)
        self.assertTrue(torch.equal(x, self.norm(feats)) and torch.equal(a, t6) and torch.equal(b, pos))

    def test_yaw_keeps_inputs_and_labels_consistent(self):
        feats, t6, pos, offsets = batch()
        aug = RealismAugment(self.mean, self.std, yaw=True, seed=3)
        x, t6_aug, pos_aug = aug(self.norm(feats), t6, pos)
        f = self.denorm(x)
        # orientation features must equal FK global rotations of the augmented targets at the sensor joints
        glob = global_rotations(rotation_6d_to_matrix(t6_aug))[:, :, list(SENSOR_JOINTS)]
        torch.testing.assert_close(f[..., 6:12], matrix_to_rotation_6d(glob), atol=1e-4, rtol=0)
        # positions follow the rotated root; non-root local rotations unchanged; acc/gyro (sensor frame) unchanged
        torch.testing.assert_close(pos_aug, forward_kinematics(rotation_6d_to_matrix(t6_aug), offsets), atol=1e-4, rtol=0)
        torch.testing.assert_close(t6_aug[:, :, 1:], t6[:, :, 1:])
        torch.testing.assert_close(f[..., :6], feats[..., :6], atol=1e-4, rtol=0)

    def test_mount_rotates_sensor_frame(self):
        feats, t6, pos, _ = batch()
        aug = RealismAugment(self.mean, self.std, mount_deg=20.0, seed=4)
        x, t6_aug, pos_aug = aug(self.norm(feats), t6, pos)
        f = self.denorm(x)
        # gravity measured in the new sensor frame must still be R'^T g (consistent with the new orientation)
        R_new = rotation_6d_to_matrix(f[..., 6:12])
        torch.testing.assert_close(f[..., :3], torch.einsum("btsji,j->btsi", R_new, torch.tensor((0.0, 0.0, 9.80665))), atol=1e-3, rtol=0)
        torch.testing.assert_close(torch.linalg.vector_norm(f[..., 3:6], dim=-1), torch.linalg.vector_norm(feats[..., 3:6], dim=-1), atol=1e-4, rtol=0)
        self.assertTrue(torch.equal(t6_aug, t6) and torch.equal(pos_aug, pos))

    def test_chest_dropout_copies_pelvis(self):
        feats, t6, pos, _ = batch(B=64)
        aug = RealismAugment(self.mean, self.std, chest_dropout=0.5, seed=5)
        f = self.denorm(aug(self.norm(feats), t6, pos)[0])
        dropped = (f[:, :, 7] - f[:, :, 6]).abs().amax(dim=(1, 2)) < 1e-4
        self.assertTrue(10 < int(dropped.sum()) < 54)


if __name__ == "__main__":
    unittest.main()
