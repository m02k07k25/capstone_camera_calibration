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
    def test_composed_motion_slip_wobble_and_mount_keep_gyro_orientation_consistent(self):
        from capstone_imu.training.augment import vee_rate
        T=250;t=np.arange(T)/50
        R=torch.tensor(Rotation.from_euler('z',.5*t).as_matrix(),dtype=torch.float32).reshape(1,T,1,3,3).expand(1,T,8,3,3)
        force=torch.einsum('btsji,j->btsi',R,torch.tensor([0.,0.,9.80665]))
        gyro=torch.zeros(1,T,8,3);gyro[...,2]=.5
        feats=torch.cat((force,gyro,matrix_to_rotation_6d(R)),dim=-1)
        r=matrix_to_rotation_6d(torch.eye(3).expand(1,T,24,3,3));p=torch.zeros(1,T,24,3)
        a=RealismAugment(self.mean,self.std,rot_max_deg=10.,wobble_max_deg=3.,tissue_gain=.15,seed=12)
        x,_,_=a(self.norm(feats),r,p);f=self.denorm(x);measured=rotation_6d_to_matrix(f[...,6:12])
        finite_rate=vee_rate(measured)[:,:-1]
        midpoint=(f[:,:-1,:,3:6]+f[:,1:,:,3:6])/2
        torch.testing.assert_close(finite_rate,midpoint,atol=.008,rtol=.04)

    def test_smooth_wobble_preserves_world_force_and_has_consistent_gyro(self):
        from capstone_imu.training.augment import vee_rate
        B,T=2,250
        identity=torch.eye(3).expand(B,T,8,3,3).clone()
        force=torch.tensor((0.,0.,9.80665)).expand(B,T,8,3).clone()
        feats=torch.cat((force,torch.zeros_like(force),matrix_to_rotation_6d(identity)),dim=-1)
        target=matrix_to_rotation_6d(torch.eye(3).expand(B,T,24,3,3).clone())
        pos=torch.zeros(B,T,24,3)
        aug=RealismAugment(self.mean,self.std,wobble_max_deg=3.,seed=9)
        x,r,p=aug(self.norm(feats),target,pos)
        f=self.denorm(x);D=rotation_6d_to_matrix(f[...,6:12])
        world_force=torch.einsum('btsij,btsj->btsi',D,f[...,:3])
        torch.testing.assert_close(world_force,force,atol=3e-5,rtol=0)
        angle=torch.acos(((D.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1))
        self.assertLessEqual(float(angle.max()),np.radians(3)+1e-5)
        torch.testing.assert_close(D[:,0],identity[:,0],atol=1e-6,rtol=0)
        # Midpoint finite-difference rate should match the analytic smooth slip rate.
        measured=vee_rate(D)[:,:-1]
        analytic=(f[:,:-1,:,3:6]+f[:,1:,:,3:6])/2
        torch.testing.assert_close(measured,analytic,atol=6e-4,rtol=.03)
        self.assertTrue(torch.equal(r,target) and torch.equal(p,pos))

    def test_augmentation_generator_restores_next_batch_exactly(self):
        feats,r,p,_=batch()
        a=RealismAugment(self.mean,self.std,rot_max_deg=10,wobble_max_deg=3,noise=True,seed=4)
        a(self.norm(feats),r,p);state=a.state_dict()
        expected=a(self.norm(feats),r,p)
        b=RealismAugment(self.mean,self.std,rot_max_deg=10,wobble_max_deg=3,noise=True,seed=999)
        b.load_state_dict(state,torch.device('cpu'))
        actual=b(self.norm(feats),r,p)
        for x,y in zip(expected,actual):self.assertTrue(torch.equal(x,y))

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

    def test_bounded_rotation_is_one_offset_per_sensor_within_max(self):
        feats, t6, pos, _ = batch(B=8)
        aug = RealismAugment(self.mean, self.std, rot_max_deg=10.0, seed=6)
        x, t6_aug, pos_aug = aug(self.norm(feats), t6, pos)
        f = self.denorm(x)
        R_old, R_new = rotation_6d_to_matrix(feats[..., 6:12]), rotation_6d_to_matrix(f[..., 6:12])
        D = R_old.transpose(-1, -2) @ R_new
        angle = torch.rad2deg(torch.arccos(((D.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
        self.assertLessEqual(float(angle.max()), 10.1)
        self.assertGreater(float(angle.mean()), 2.0)
        torch.testing.assert_close(D, D[:, :1].expand_as(D), atol=1e-4, rtol=0)  # same offset over the window
        torch.testing.assert_close(f[..., :3], torch.einsum("btsji,j->btsi", R_new, torch.tensor((0.0, 0.0, 9.80665))),
                                   atol=1e-3, rtol=0)
        self.assertTrue(torch.equal(t6_aug, t6) and torch.equal(pos_aug, pos))

    def test_noise_is_a_bounded_fraction_of_channel_scale(self):
        feats, t6, pos, _ = batch(B=16, T=200)
        aug = RealismAugment(self.mean, self.std, noise_frac=0.05, seed=7)
        dx = (aug(self.norm(feats), t6, pos)[0] - self.norm(feats)).reshape(16, 200, 8, 12)  # in channel stds
        sd = dx[..., :6].std(dim=1)
        self.assertLessEqual(float(sd.max()), 0.05 * 1.25)
        self.assertGreater(float(sd.mean()), 0.01)
        self.assertLess(float(dx[..., 6:].abs().max()), 1e-5)  # orientation channels untouched

    def test_tissue_slip_starts_at_zero_grows_with_motion_and_keeps_gravity_consistent(self):
        feats, t6, pos, _ = batch(B=8, T=100)
        still = feats.clone()
        still[..., 3:6] = 0.0  # no segment motion -> no slip
        aug = RealismAugment(self.mean, self.std, tissue_gain=0.3, seed=8)
        f_still = self.denorm(aug(self.norm(still), t6, pos)[0])
        torch.testing.assert_close(f_still[..., 6:12], still[..., 6:12], atol=1e-4, rtol=0)
        f = self.denorm(RealismAugment(self.mean, self.std, tissue_gain=0.3, seed=8)(self.norm(feats), t6, pos)[0])
        R_old, R_new = rotation_6d_to_matrix(feats[..., 6:12]), rotation_6d_to_matrix(f[..., 6:12])
        D = R_old.transpose(-1, -2) @ R_new
        angle = torch.rad2deg(torch.arccos(((D.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
        self.assertLess(float(angle[:, 0].max()), 0.5)                     # identity at the window start
        self.assertGreater(float(angle[:, -1].mean()), float(angle[:, 5].mean()))
        self.assertGreater(float(angle[:, -1, [0, 3]].mean()), float(angle[:, -1, [1, 4]].mean()))  # upper arms slip most
        torch.testing.assert_close(f[..., :3], torch.einsum("btsji,j->btsi", R_new, torch.tensor((0.0, 0.0, 9.80665))),
                                   atol=1e-3, rtol=0)

    def test_lowpass_noise_is_band_limited_and_bounded(self):
        feats, t6, pos, _ = batch(B=8, T=512)
        aug = RealismAugment(self.mean, self.std, noise_frac=0.05, noise_lowpass=True, seed=9)
        dx = (aug(self.norm(feats), t6, pos)[0] - self.norm(feats)).reshape(8, 512, 8, 12)[..., :6]
        power = torch.fft.rfft(dx, dim=1).abs().pow(2).mean(dim=(0, 2, 3))
        freqs = torch.fft.rfftfreq(512, d=1 / 50)
        self.assertLess(float(power[freqs > 12].mean()), 0.1 * float(power[freqs < 4].mean()))
        self.assertLessEqual(float(dx[:, 8:-8].std(dim=1).max()), 0.05 * 1.3)

    def test_chest_dropout_copies_pelvis(self):
        feats, t6, pos, _ = batch(B=64)
        aug = RealismAugment(self.mean, self.std, chest_dropout=0.5, seed=5)
        f = self.denorm(aug(self.norm(feats), t6, pos)[0])
        dropped = (f[:, :, 7] - f[:, :, 6]).abs().amax(dim=(1, 2)) < 1e-4
        self.assertTrue(10 < int(dropped.sum()) < 54)


if __name__ == "__main__":
    unittest.main()
