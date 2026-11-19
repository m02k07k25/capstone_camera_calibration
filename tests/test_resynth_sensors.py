"""Re-synthesising virtual IMUs at real sensor positions on a synthetic SMPL-like sequence."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from capstone_imu.data.amass.build_dataset import GRAVITY_WORLD, PARENTS, TARGET_JOINT_INDICES, calculate_virtual_imu
from capstone_imu.data.amass.resynth_sensors import (ARM_RANGES, SEGMENTS, TRUNK_RANGES, resynthesize, sensor_offsets,
                                                     sequence_rng)
from capstone_imu.data.amass.select_upper_body import LOWER_BODY_JOINTS
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS

REST = SMPL_NEUTRAL_REST_JOINTS.astype(np.float64)
ORIENT = [joint for _, joint, _ in SEGMENTS]


def forward_kinematics(local):
    T = len(local)
    G = np.zeros((T, 24, 3, 3))
    J = np.zeros((T, 24, 3))
    for j, p in enumerate(PARENTS):
        if p < 0:
            G[:, j] = local[:, j]
            J[:, j] = REST[j]
        else:
            G[:, j] = G[:, p] @ local[:, j]
            J[:, j] = J[:, p] + np.einsum("tij,j->ti", G[:, p], REST[j] - REST[p])
    return G, J


def sequence(local):
    G, J = forward_kinematics(local)
    original = np.stack([(J[:, 16] + J[:, 18]) / 2, (J[:, 18] + J[:, 20]) / 2, J[:, 22],
                         (J[:, 17] + J[:, 19]) / 2, (J[:, 19] + J[:, 21]) / 2, J[:, 23], J[:, 0], J[:, 9]], 1)
    orientations = G[:, ORIENT].astype(np.float32)
    acc, gyro, imu = calculate_virtual_imu(original.astype(np.float32), orientations, 50)
    return dict(all_joint_positions=J.astype(np.float32), all_global_rotations=G.astype(np.float32),
                smpl_rest_joints=REST.astype(np.float32), sensor_orientations=orientations, frame_rate=np.array(50),
                imu_data=imu, accelerometer=acc, gyroscope=gyro, sensor_positions=original.astype(np.float32),
                target_joint_rotations=np.zeros((len(J), 8, 3, 3), np.float32), source_group=np.array("synthetic"))


def random_motion(T=300, seed=0):
    g = np.random.default_rng(seed)
    t = np.arange(T) / 50.0
    local = np.tile(np.eye(3), (T, 24, 1, 1))
    for j in (0, 3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21):
        amp, freq, phase = g.uniform(0.1, 0.8, 3), g.uniform(0.2, 1.0, 3), g.uniform(0, 2 * np.pi, 3)
        local[:, j] = Rotation.from_rotvec(amp * np.sin(2 * np.pi * freq * t[:, None] + phase)).as_matrix()
    return local


class ResynthTests(unittest.TestCase):
    def test_forearm_bracelet_does_not_measure_hand_only_rotation(self):
        local=np.tile(np.eye(3),(300,24,1,1))
        local[:,20]=Rotation.from_euler('x',.5*np.sin(np.arange(300)/20)).as_matrix()
        data=sequence(local);source=self.save(data)
        hand=self.dir/'hand_imu.npz';forearm=self.dir/'forearm_imu.npz'
        resynthesize(source,hand,'project_back_pelvis',0)
        resynthesize(source,forearm,'project_back_pelvis_forearm_wrist',0)
        with np.load(hand) as h,np.load(forearm) as f:
            self.assertGreater(float(np.abs(h['gyroscope'][:,2]).max()),.1)
            self.assertLess(float(np.abs(f['gyroscope'][:,2]).max()),1e-5)
            np.testing.assert_allclose(f['sensor_orientations'][:,2],data['all_global_rotations'][:,18])
            np.testing.assert_array_equal(f['all_local_rotations'] if 'all_local_rotations' in f else f['target_joint_rotations'],
                data['all_local_rotations'] if 'all_local_rotations' in data else data['target_joint_rotations'])

    def test_back_pelvis_variant_keeps_arm_and_chest_positions(self):
        old=sensor_offsets(REST,'project');new=sensor_offsets(REST,'project_back_pelvis')
        np.testing.assert_array_equal(new[:6],old[:6])
        np.testing.assert_array_equal(new[7],old[7])
        np.testing.assert_array_equal(new[6,:2],old[6,:2])
        self.assertAlmostEqual(new[6,2],-old[6,2])

    def test_project_placement_matches_requested_body_locations(self):
        offsets = sensor_offsets(REST, "project")
        for left, right, fraction in ((0, 3, 0.2), (1, 4, 0.2), (2, 5, 0.0)):
            for index in (left, right):
                _, joint, child = SEGMENTS[index]
                bone = REST[child] - REST[joint]
                self.assertAlmostEqual(float(offsets[index] @ bone / (bone @ bone)), fraction)
                self.assertGreater(offsets[index][1], 0.0)
            self.assertLess(abs(float(offsets[left][1] - offsets[right][1])), 0.005)
        self.assertGreater(offsets[6][2], 0.0)
        self.assertGreater(offsets[7][2], 0.0)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, data, name="s_imu.npz"):
        path = self.dir / name
        np.savez_compressed(path, **data)
        return path

    def test_original_placement_reproduces_the_stored_imus(self):
        src = self.save(sequence(random_motion()))
        dst = self.dir / "out_imu.npz"
        resynthesize(src, dst, "original", 0)
        with np.load(src) as a, np.load(dst) as b:
            np.testing.assert_allclose(b["imu_data"], a["imu_data"], atol=2e-3)
            np.testing.assert_allclose(b["sensor_positions"], a["sensor_positions"], atol=1e-5)

    def test_fix_lower_body_regenerates_imus_and_preserves_relative_upper_motion(self):
        local = random_motion().astype(np.float32)
        t = np.arange(len(local)) / 50.0
        local[:, 4] = Rotation.from_euler("x", .6 * np.sin(t)).as_matrix()
        data = sequence(local)
        data["all_local_rotations"] = local
        data["all_joint_positions"][:, :, 0] += np.sin(t)[:, None]
        source = self.save(data)
        moving = self.dir / "moving_imu.npz"
        fixed = self.dir / "fixed_imu.npz"
        placement = "project_back_pelvis_forearm_wrist"
        resynthesize(source, moving, placement, 0)
        resynthesize(source, fixed, placement, 0, lower_body_fixed=True)

        with np.load(moving) as a, np.load(fixed) as b:
            anchored = [0, *LOWER_BODY_JOINTS]
            upper = [joint for joint in range(24) if joint not in anchored]
            joints = b["all_joint_positions"]
            rotations = b["all_global_rotations"]
            self.assertTrue(bool(b["lower_body_fixed"]))
            self.assertGreater(float(np.abs(a["gyroscope"][:, 6]).max()), 0.1)
            np.testing.assert_allclose(b["gyroscope"][:, 6], 0.0, atol=1e-6)
            expected_acceleration = rotations[:, 0].swapaxes(-1, -2) @ -GRAVITY_WORLD
            np.testing.assert_allclose(b["accelerometer"][:, 6], expected_acceleration, atol=1e-5)
            np.testing.assert_allclose(joints[:, anchored] - joints[:1, anchored], 0.0, atol=1e-7)
            np.testing.assert_allclose(rotations[:, anchored] - rotations[:1, anchored], 0.0, atol=1e-7)
            np.testing.assert_array_equal(b["all_local_rotations"][:, upper], local[:, upper])
            moving_joints = a["all_joint_positions"]
            moving_relative = (moving_joints[:, upper] - moving_joints[:, :1]) @ a["all_global_rotations"][:, 0]
            fixed_relative = (joints[:, upper] - joints[:, :1]) @ rotations[:, 0]
            np.testing.assert_allclose(moving_relative, fixed_relative, atol=1e-6)
            np.testing.assert_allclose(b["all_local_rotations"][:, LOWER_BODY_JOINTS] - np.eye(3), 0.0)
            np.testing.assert_array_equal(b["sensor_orientations"], rotations[:, b["sensor_joint_indices"]])
            np.testing.assert_array_equal(b["target_joint_positions"], joints[:, TARGET_JOINT_INDICES])
            np.testing.assert_array_equal(b["target_joint_rotations"], b["all_local_rotations"][:, TARGET_JOINT_INDICES])

    def test_moving_a_sensor_changes_only_the_accelerometer(self):
        data = sequence(random_motion(seed=1))
        src = self.save(data)
        dst = self.dir / "out_imu.npz"
        resynthesize(src, dst, "nominal", 0)
        with np.load(dst) as b:
            np.testing.assert_allclose(b["gyroscope"], data["gyroscope"], atol=1e-4)
            np.testing.assert_array_equal(b["sensor_orientations"], data["sensor_orientations"])
            np.testing.assert_array_equal(b["target_joint_rotations"], data["target_joint_rotations"])
            offsets = b["sensor_offsets_body"].astype(np.float64)
            expected = data["all_joint_positions"][:, ORIENT] + np.einsum(
                "tsij,sj->tsi", data["all_global_rotations"][:, ORIENT].astype(np.float64), offsets)
            np.testing.assert_allclose(b["sensor_positions"], expected, atol=1e-5)
            self.assertGreater(float(np.abs(b["accelerometer"] - data["accelerometer"]).max()), 0.05)

    def test_lever_arm_adds_the_centripetal_term(self):
        T, w = 400, 2.0  # left shoulder spins at w rad/s about the body z axis, everything else still
        local = np.tile(np.eye(3), (T, 24, 1, 1))
        local[:, 16] = Rotation.from_rotvec(np.outer(w * np.arange(T) / 50.0, (0, 0, 1))).as_matrix()
        data = sequence(local)
        src = self.save(data)
        dst = self.dir / "out_imu.npz"
        resynthesize(src, dst, "nominal", 0)
        delta = sensor_offsets(REST, "nominal")[0] - sensor_offsets(REST, "original")[0]
        expected = -w ** 2 * np.array((delta[0], delta[1], 0.0))  # w x (w x delta) in the bone frame
        with np.load(dst) as b:
            change = (b["accelerometer"][:, 0] - data["accelerometer"][:, 0])[60:-60].mean(0)
        np.testing.assert_allclose(change, expected, atol=2e-3)

    def test_inconsistent_frames_are_refused(self):
        data = sequence(random_motion(seed=2))
        data["all_joint_positions"] = data["all_joint_positions"][..., [1, 0, 2]]  # swapped axes
        with self.assertRaises(ValueError):
            resynthesize(self.save(data), self.dir / "out_imu.npz", "nominal", 0)

    def test_random_placement_stays_in_the_real_ranges_and_is_reproducible(self):
        for draw in range(50):
            offsets = sensor_offsets(REST, "random", np.random.default_rng(draw))
            for index, (sensor, joint, child) in enumerate(SEGMENTS):
                if child is None:
                    for value, (lo, hi) in zip(offsets[index], TRUNK_RANGES[sensor]):
                        self.assertTrue(lo <= value <= hi)
                    continue
                bone = REST[child] - REST[joint]
                along = offsets[index] @ bone / (bone @ bone)
                radius = np.linalg.norm(offsets[index] - along * bone)
                (f0, f1), (r0, r1), _ = ARM_RANGES[sensor.split("_", 1)[1]]
                self.assertTrue(f0 - 1e-9 <= along <= f1 + 1e-9 and r0 - 1e-9 <= radius <= r1 + 1e-9)
        a = sensor_offsets(REST, "random", sequence_rng(0, "x_imu.npz"))
        b = sensor_offsets(REST, "random", sequence_rng(0, "x_imu.npz"))
        c = sensor_offsets(REST, "random", sequence_rng(1, "x_imu.npz"))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, c))


if __name__ == "__main__":
    unittest.main()
