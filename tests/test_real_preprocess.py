"""Synthetic end-to-end checks of the real-IMU preprocessing conventions.

A known bone trajectory (N-pose -> forward flexion -> back) is observed by a sensor with a
random mounting rotation and an arbitrary own-world yaw. Calibration + input building must
recover the bone orientation in the shared world frame, and the accel/gyro features must
match the AMASS virtual-IMU convention (specific force / body rate in the bone frame).
"""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from capstone_imu.real.imu_preprocess import body_in_world, build_inputs, calibrate, npose_bone_in_body
from capstone_imu.real.session import GRAVITY, NodeStream


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def synthetic_node(sensor, node_id, R_sb, yaw_deg, rate=59.3, duration=20.0, peak_deg=150.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(-2.0, duration, 1.0 / rate)
    theta = np.radians(peak_deg) * (smoothstep((t - 2.0) / 5.0) - smoothstep((t - 10.0) / 5.0))
    R_wbody = body_in_world(0.0)
    axis_world = R_wbody @ np.array((-1.0, 0.0, 0.0))  # forward flexion axis
    R_wb0 = R_wbody @ npose_bone_in_body(sensor)
    R_wb = Rotation.from_rotvec(theta[:, None] * axis_world).as_matrix() @ R_wb0
    Y = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()  # sensor's own arbitrary world yaw
    R_ws = np.einsum("ij,tjk,kl->til", Y, R_wb, R_sb.T)
    accel = np.einsum("tji,j->ti", R_ws, np.array((0.0, 0.0, GRAVITY))) + rng.normal(0, 0.02, (len(t), 3))
    rel = np.einsum("tji,tjk->tik", R_ws[:-1], R_ws[1:])
    gyro = Rotation.from_matrix(rel).as_rotvec() / np.diff(t)[:, None]
    gyro = np.vstack((gyro, gyro[-1])) + rng.normal(0, 0.002, (len(t), 3))
    node = NodeStream(node_id=node_id, time_s=t, gyro_raw=None, accel_raw=None, gyro=gyro, accel=accel,
                      phase=np.array(["record"] * len(t)), sensor_ticks=np.arange(len(t)),
                      packet_seq=np.arange(len(t)), gyro_saturated=np.zeros(len(t), bool),
                      accel_saturated=np.zeros(len(t), bool))
    return node, t, R_wb


class RealPreprocessTests(unittest.TestCase):
    def test_body_in_world_faces_plus_x(self):
        R = body_in_world(0.0)
        np.testing.assert_allclose(R @ [0, 0, 1], [1, 0, 0], atol=1e-12)  # forward -> +x
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)  # left -> +y
        np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, 1], atol=1e-12)  # up -> +z

    def test_npose_arms_point_down(self):
        down = np.array((0.0, -1.0, 0.0))
        np.testing.assert_allclose(npose_bone_in_body("left_upper_arm") @ [1, 0, 0], down, atol=1e-12)
        np.testing.assert_allclose(npose_bone_in_body("right_upper_arm") @ [-1, 0, 0], down, atol=1e-12)

    def test_recovers_bone_orientation_and_feature_convention(self):
        rng = np.random.default_rng(3)
        nodes, truth = {}, {}
        sensors = {"left_upper_arm": 7, "left_forearm": 5, "left_hand": 4, "right_upper_arm": 1,
                   "right_forearm": 2, "right_hand": 3, "pelvis": 6}
        for i, (sensor, node_id) in enumerate(sensors.items()):
            R_sb = Rotation.random(random_state=10 + i).as_matrix()
            peak = 15.0 if sensor == "pelvis" else 150.0
            node, t, R_wb = synthetic_node(sensor, node_id, R_sb, yaw_deg=rng.uniform(-180, 180), peak_deg=peak, seed=i)
            nodes[node_id] = node
            truth[sensor] = (t, R_wb)
        biases = {k: np.zeros(3) for k in nodes}
        calib = calibrate(nodes, sensors, (0.0, 1.2), (1.5, 10.0), biases)
        t_out = np.arange(0.0, 18.0, 0.02)
        imu, ori, _ = build_inputs(nodes, calib, t_out, t0=0.6, biases=biases)
        names = ("left_upper_arm", "left_forearm", "left_hand", "right_upper_arm", "right_forearm", "right_hand", "pelvis", "chest")
        for sensor in ("left_upper_arm", "left_forearm", "left_hand", "right_upper_arm", "right_forearm", "right_hand"):
            t, R_wb = truth[sensor]
            true = Rotation.from_matrix(R_wb).as_quat()
            true_out = Rotation.from_quat(np.stack([np.interp(t_out, t, true[:, k]) for k in range(4)], 1)).as_matrix()
            got = ori[:, names.index(sensor)]
            err = np.degrees(np.linalg.norm(Rotation.from_matrix(np.einsum("tji,tjk->tik", got, true_out)).as_rotvec(), axis=1))
            self.assertLess(np.percentile(err, 95), 3.0, f"{sensor} orientation error {np.percentile(err, 95):.2f} deg")
            # accel feature = specific force in the bone frame = R_wb^T (0,0,g) for a rotating, non-translating bone
            expected_acc = np.einsum("tji,j->ti", got, np.array((0.0, 0.0, GRAVITY)))
            acc_err = np.linalg.norm(imu[:, names.index(sensor), :3] - expected_acc, axis=1)
            self.assertLess(np.median(acc_err), 0.3)


class FullScaleTests(unittest.TestCase):
    def test_full_scale_comes_from_firmware_report_in_session_json(self):
        import json
        from pathlib import Path
        import tempfile
        from capstone_imu.real.prepare import resolve_full_scale
        v4 = {"fw_build": 4, "gyro_fs_dps": 1000, "accel_fs_g": 8}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.json"
            path.write_text(json.dumps({"imu_nodes": {"1": v4, "2": v4}}))
            self.assertEqual(resolve_full_scale(None, None, path), (1000, 8))
            self.assertEqual(resolve_full_scale(2000, None, path), (2000, 8))  # explicit option wins
            path.write_text(json.dumps({"imu_nodes": {"1": v4, "2": dict(v4, gyro_fs_dps=0, accel_fs_g=0)}}))
            self.assertEqual(resolve_full_scale(None, None, path), (1000, 8))  # unknown node ignored
            path.write_text(json.dumps({"imu_nodes": {"1": v4, "2": dict(v4, gyro_fs_dps=125, accel_fs_g=2)}}))
            with self.assertRaises(SystemExit):
                resolve_full_scale(None, None, path)
            path.write_text(json.dumps({"config": {}}))  # pre-V4 session
            self.assertEqual(resolve_full_scale(None, None, path), (125, 2))
        self.assertEqual(resolve_full_scale(None, None, None), (125, 2))


if __name__ == "__main__":
    unittest.main()
