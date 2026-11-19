"""Camera-assisted sensor-to-segment calibration (stand-in for a proper calibration pose).

For each arm sensor the camera gives the segment direction d_W(t). With the sensor's
gravity-aligned orientation R_ws(t) (arbitrary yaw), we fit
    d_W(t) ~= Rz(psi) R_ws(t) a_S
i.e. the yaw offset psi between the sensor's world and the camera world, and the bone
axis a_S in the sensor frame. The twist about the bone axis is not observable from
directions; it is taken from the IMU-only (functional-axis) calibration.
Only frames inside `fit_mask` are used, so evaluation folds can exclude test frames.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .evaluate import unit
from .imu_preprocess import (MODEL_SENSORS, body_in_world, lowpass, mahony, npose_bone_in_body,
                             resample_rotations, resample_vectors)
from .smpl_template import SMPL_NEUTRAL_REST_JOINTS

# sensor -> (SMPL parent joint, child joint) defining its long axis, and the COCO pair it is fitted to
SENSOR_AXES = {
    "left_upper_arm": ((16, 18), (5, 7)),
    "left_forearm": ((18, 20), (7, 9)),
    "left_hand": ((20, 22), (7, 9)),     # wrist sensor: fitted to the forearm direction
    "right_upper_arm": ((17, 19), (6, 8)),
    "right_forearm": ((19, 21), (8, 10)),
    "right_hand": ((21, 23), (8, 10)),
}


def rz(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fit_axis_yaw(R_ws: np.ndarray, d_w: np.ndarray):
    """Return (psi, a_S, mean angular residual deg)."""
    def axis_for(psi):
        v = np.einsum("nji,nj->i", R_ws, d_w @ rz(psi))
        return v / np.linalg.norm(v)

    def cost(psi):
        a = axis_for(psi)
        pred = np.einsum("ij,njk,k->ni", rz(psi), R_ws, a)
        return float(np.mean(1.0 - (pred * d_w).sum(-1)))

    grid = np.radians(np.arange(-180, 180, 2.0))
    psi0 = grid[np.argmin([cost(p) for p in grid])]

    def full_cost(x):
        psi, th, ph = x
        a = np.array((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
        pred = np.einsum("ij,njk,k->ni", rz(psi), R_ws, a)
        return float(np.mean(1.0 - (pred * d_w).sum(-1)))

    a0 = axis_for(psi0)
    x0 = np.array((psi0, np.arccos(np.clip(a0[2], -1, 1)), np.arctan2(a0[1], a0[0])))
    res = minimize(full_cost, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 4000})
    psi, th, ph = res.x
    a = np.array((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
    pred = np.einsum("ij,njk,k->ni", rz(psi), R_ws, a)
    resid = np.degrees(np.arccos(np.clip((pred * d_w).sum(-1), -1, 1))).mean()
    return float(psi), a, float(resid)


def minimal_rotation(u, v):
    """Rotation matrix taking unit vector u to unit vector v along the shortest arc."""
    return Rotation.align_vectors([v], [u])[0].as_matrix()


def build_inputs_camera_calibrated(nodes, imu_only_calib, mapping, t_out, label_time, label_points, label_valid,
                                   fit_mask_label, biases, kp=1.0, ki=0.02, heading_deg=0.0, lpf_hz=6.0,
                                   static_t0=0.6):
    """Like imu_preprocess.build_inputs, but arm sensors use the camera-fitted axis and yaw.

    fit_mask_label: boolean over label frames allowed for fitting.
    Returns imu [T,8,6], ori [T,8,3,3], info dict.
    """
    rest = SMPL_NEUTRAL_REST_JOINTS
    R_wbody = body_in_world(heading_deg)
    imu = np.zeros((len(t_out), 8, 6))
    ori = np.zeros((len(t_out), 8, 3, 3))
    info = {}
    for index, sensor in enumerate(MODEL_SENSORS):
        source = sensor if sensor in mapping else "pelvis"
        c = imu_only_calib[source]
        node = nodes[mapping[source]]
        t = node.time_s
        R_ws, bias_hist = mahony(t, node.gyro, node.accel, kp=kp, ki=ki, bias0=biases[mapping[source]])
        fs = 1.0 / np.median(np.diff(t))
        acc_f = lowpass(node.accel, fs, lpf_hz)
        gyr_f = lowpass(node.gyro - bias_hist, fs, lpf_hz)
        R_sb = c.R_sb
        if sensor in SENSOR_AXES:
            (pj, cj), (ka, kb) = SENSOR_AXES[sensor]
            e_b = unit(rest[cj] - rest[pj])
            ok = fit_mask_label & label_valid[:, ka] & label_valid[:, kb]
            d_w = unit(label_points[ok, kb] - label_points[ok, ka])
            R_fit = resample_rotations(t, R_ws, label_time[ok])
            psi, a_s, resid = fit_axis_yaw(R_fit, d_w)
            a_old = R_sb @ e_b
            R_sb = minimal_rotation(a_old, a_s) @ R_sb
            R_t = resample_rotations(t, R_ws, t_out)
            R_wb = np.einsum("ij,tjk,kl->til", rz(psi), R_t, R_sb)
            info[sensor] = {"node": mapping[source], "yaw_deg": float(np.degrees(psi)), "fit_resid_deg": resid,
                            "axis_change_deg": float(np.degrees(np.arccos(np.clip(a_old @ a_s, -1, 1))))}
        else:
            # pelvis / chest proxy: IMU-only N-pose calibration (upright, facing +x at t0)
            R0 = resample_rotations(t, R_ws, np.array([static_t0]))[0]
            R_t = resample_rotations(t, R_ws, t_out)
            rel = np.einsum("ji,tjk->tik", R0, R_t)
            R_wb = (R_wbody @ npose_bone_in_body("pelvis")) @ (R_sb.T @ rel @ R_sb)
            info[sensor] = {"node": mapping[source], "imu_only": True}
        imu[:, index, :3] = resample_vectors(t, acc_f, t_out) @ R_sb
        imu[:, index, 3:] = resample_vectors(t, gyr_f, t_out) @ R_sb
        ori[:, index] = R_wb
    return imu.astype(np.float32), ori.astype(np.float32), info
