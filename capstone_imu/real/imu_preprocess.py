"""Real IMU streams -> the 96-feature input contract of the AMASS-trained model.

Virtual-IMU contract (capstone_imu/data/amass/build_dataset.py):
  * world frame: Z-up, gravity (0, 0, -9.80665)
  * sensor frame == SMPL bone frame of joints (16, 18, 20, 17, 19, 21, 0, 9)
  * accel = R_wb^T (a_world - g_world)   (specific force in the bone frame, m/s^2)
  * gyro  = body-frame angular velocity (rad/s)
  * orientation = R_wb (6D = first two columns)
  * 50 Hz, accel/gyro low-passed with a 4th-order 6 Hz zero-phase Butterworth

Real sensors are 6-axis (LSM6DSV16X, no magnetometer), so each sensor's yaw is
arbitrary. The IMU-only calibration below therefore uses only *relative*
rotations since a calibration instant t0 together with two assumptions:
  1. at t0 the subject stands upright in an N-pose (arms hanging, palms in),
  2. the first arm raise is a sagittal flexion, i.e. the arm sensors' dominant
     rotation axis is the body's medio-lateral axis (functional calibration).
Neither assumption uses camera labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from .session import GRAVITY, NodeStream

MODEL_SENSORS = ("left_upper_arm", "left_forearm", "left_hand", "right_upper_arm",
                 "right_forearm", "right_hand", "pelvis", "chest")
LEFT_ARM = {"left_upper_arm", "left_forearm", "left_hand"}
RIGHT_ARM = {"right_upper_arm", "right_forearm", "right_hand"}


def mahony(time_s: np.ndarray, gyro: np.ndarray, accel: np.ndarray, kp: float = 1.0, ki: float = 0.02,
           bias0: np.ndarray | None = None, gate: float = 0.15, init_seconds: float = 0.5):
    """6-axis Mahony filter. Returns (R_ws [N,3,3] with arbitrary yaw, bias history [N,3])."""
    n = len(time_s)
    bias = np.zeros(3) if bias0 is None else np.asarray(bias0, dtype=np.float64).copy()
    init = time_s <= time_s[0] + init_seconds
    up0 = accel[init].mean(axis=0)
    up0 /= np.linalg.norm(up0)
    # Rotation whose transpose maps world up (0,0,1) to the measured up in the sensor frame.
    rot = Rotation.align_vectors([[0, 0, 1]], [up0])[0]  # R_ws: sensor -> world
    out = np.empty((n, 3, 3))
    bias_hist = np.empty((n, 3))
    out[0] = rot.as_matrix()
    bias_hist[0] = bias
    norms = np.linalg.norm(accel, axis=1)
    use_gravity = np.abs(norms - GRAVITY) < gate * GRAVITY
    up_sensor = np.zeros_like(accel, dtype=np.float64)
    up_sensor[use_gravity] = accel[use_gravity] / norms[use_gravity, None]
    steps = np.diff(time_s)
    steps = np.where((steps <= 0) | (steps > .2), np.clip(steps, 1e-4, .2), steps)
    for i in range(1, n):
        dt = steps[i - 1]
        w = gyro[i - 1] - bias
        if use_gravity[i]:
            ux, uy, uz = up_sensor[i]
            # The third row already maps world up into the previous sensor frame.
            vx, vy, vz = out[i - 1, 2]
            e = np.array((uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx))
            w = w + kp * e
            bias = bias - ki * e * dt
        rot = rot * Rotation.from_rotvec(w * dt)
        out[i] = rot.as_matrix()
        bias_hist[i] = bias
    return out, bias_hist


def lowpass(values: np.ndarray, fs: float, cutoff: float = 6.0) -> np.ndarray:
    sos = butter(4, cutoff, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, values, axis=0)


def resample_vectors(time_s: np.ndarray, values: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t_out, time_s, values[:, j]) for j in range(values.shape[1])], axis=1)


def resample_rotations(time_s: np.ndarray, rotations: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Slerp

    t_clip = np.clip(t_out, time_s[0], time_s[-1])
    return Slerp(time_s, Rotation.from_matrix(rotations))(t_clip).as_matrix()


def npose_bone_in_body(sensor: str) -> np.ndarray:
    """SMPL bone frame orientation (R_body_bone) in an N-pose with palms facing the thighs."""
    if sensor in LEFT_ARM:
        return Rotation.from_euler("z", -90, degrees=True).as_matrix()
    if sensor in RIGHT_ARM:
        return Rotation.from_euler("z", 90, degrees=True).as_matrix()
    return np.eye(3)


def body_in_world(heading_deg: float) -> np.ndarray:
    """Upright SMPL body (x left, y up, z forward) in a Z-up world facing +X rotated by heading."""
    # Rx(90) maps body up (y) -> world z and body forward (z) -> world -y; Rz(90) then turns it to +x.
    return Rotation.from_euler("z", 90 + heading_deg, degrees=True).as_matrix() @ \
        Rotation.from_euler("x", 90, degrees=True).as_matrix()


def triad(a_sensor: np.ndarray, a_bone: np.ndarray, b_sensor: np.ndarray, b_bone: np.ndarray) -> np.ndarray:
    """R_sb (bone -> sensor) matching vector a exactly and b as well as possible."""
    def frame(a, b):
        x = a / np.linalg.norm(a)
        z = np.cross(x, b)
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        return np.stack((x, y, z), axis=1)
    return frame(a_sensor, b_sensor) @ frame(a_bone, b_bone).T


@dataclass
class SensorCalibration:
    sensor: str
    node_id: int
    R_sb: np.ndarray            # bone -> sensor
    t0_index: int
    up_sensor: np.ndarray
    axis_sensor: np.ndarray | None
    axis_energy_fraction: float | None


def functional_axis(time_s, gyro_unbiased, window: tuple[float, float]):
    """Dominant rotation axis (sensor frame) during the first raise, signed so the raise is positive."""
    sel = (time_s >= window[0]) & (time_s <= window[1])
    g = gyro_unbiased[sel]
    w, v = np.linalg.eigh(g.T @ g)
    axis = v[:, -1]
    proj = g @ axis
    # The first large excursion is the raise; make its mean angular rate positive.
    big = np.abs(proj) > 0.3 * np.abs(proj).max()
    first = np.argmax(big)
    run = proj[first:first + int(1.0 * len(proj) / max(1e-9, (window[1] - window[0])))]
    if run.mean() < 0:
        axis = -axis
    return axis, float(w[-1] / w.sum())


ARM_AXIS_BODY = {
    # angular-velocity direction (body frame) of the *first* movement out of the N-pose
    "flexion": {"left": (-1.0, 0.0, 0.0), "right": (-1.0, 0.0, 0.0)},   # arms raised forward
    "abduction": {"left": (0.0, 0.0, 1.0), "right": (0.0, 0.0, -1.0)},  # arms raised sideways (T-pose)
}


def calibrate(nodes: dict[int, NodeStream], mapping: dict[str, int], static: tuple[float, float],
              raise_window: tuple[float, float], biases: dict[int, np.ndarray],
              arm_motion: str = "flexion") -> dict[str, SensorCalibration]:
    """IMU-only N-pose + functional-axis calibration (no camera data).

    arm_motion: 'flexion' (first movement = forward raise, as in the 2026-11-05 session)
    or 'abduction' (first movement = sideways raise into a T-pose; recommended protocol).
    """
    result = {}
    for sensor, node_id in mapping.items():
        node = nodes[node_id]
        t = node.time_s
        st = (t >= static[0]) & (t <= static[1])
        up_s = node.accel[st].mean(axis=0)
        up_s /= np.linalg.norm(up_s)
        R_body_bone = npose_bone_in_body(sensor)
        up_bone = R_body_bone.T @ np.array((0.0, 1.0, 0.0))
        if sensor == "pelvis":
            # Trunk motion is small; use the arm-raise-induced trunk tilt axis (medio-lateral) when available.
            axis_s, frac = functional_axis(t, node.gyro - biases[node_id], raise_window)
            # Medio-lateral axis of the body is bone x; sign is ambiguous for the trunk -> pick the one
            # that keeps the sensor's x-like orientation closest to the arm convention later (resolved by caller).
            axis_bone = np.array((1.0, 0.0, 0.0))
        else:
            axis_s, frac = functional_axis(t, node.gyro - biases[node_id], raise_window)
            # Forward flexion: angular velocity along body -x (right-hand rule moves the hanging arm forward);
            # abduction: +z for the left arm, -z for the right arm.
            side = "left" if sensor in LEFT_ARM else "right"
            axis_bone = R_body_bone.T @ np.array(ARM_AXIS_BODY[arm_motion][side])
        R_sb = triad(up_s, up_bone, axis_s, axis_bone)
        result[sensor] = SensorCalibration(sensor, node_id, R_sb, int(np.argmax(t >= static[0])), up_s, axis_s, frac)
    return result


def build_inputs(nodes: dict[int, NodeStream], calib: dict[str, SensorCalibration], t_out: np.ndarray,
                 t0: float, heading_deg: float = 0.0, kp: float = 1.0, ki: float = 0.02,
                 biases: dict[int, np.ndarray] | None = None, chest_from: str = "pelvis",
                 lpf_hz: float = 6.0):
    """Return dict with imu_data [T,8,6], sensor_orientations [T,8,3,3] in the model contract."""
    R_wbody = body_in_world(heading_deg)
    imu = np.zeros((len(t_out), 8, 6))
    ori = np.zeros((len(t_out), 8, 3, 3))
    extras = {}
    for index, sensor in enumerate(MODEL_SENSORS):
        source = sensor
        if sensor not in calib:
            if sensor == "chest" and chest_from in calib:
                source = chest_from
            else:
                raise KeyError(f"No calibration for {sensor}")
        c = calib[source]
        node = nodes[c.node_id]
        t = node.time_s
        bias = np.zeros(3) if biases is None else biases[c.node_id]
        R_ws, bias_hist = mahony(t, node.gyro, node.accel, kp=kp, ki=ki, bias0=bias)
        gyro_unb = node.gyro - bias_hist
        fs = 1.0 / np.median(np.diff(t))
        acc_f = lowpass(node.accel, fs, lpf_hz)
        gyr_f = lowpass(gyro_unb, fs, lpf_hz)
        # relative rotation since t0 in sensor frame, then into the bone frame
        R0 = resample_rotations(t, R_ws, np.array([t0]))[0]
        R_t = resample_rotations(t, R_ws, t_out)
        rel = np.einsum("ji,tjk->tik", R0, R_t)  # R0^T R_t
        R_sb = c.R_sb
        R_wb0 = R_wbody @ npose_bone_in_body(sensor if sensor != "chest" else "pelvis")
        R_wb = R_wb0 @ (R_sb.T @ rel @ R_sb)
        acc_b = resample_vectors(t, acc_f, t_out) @ R_sb      # (R_sb^T a)^T = a^T R_sb
        gyr_b = resample_vectors(t, gyr_f, t_out) @ R_sb
        imu[:, index, :3] = acc_b
        imu[:, index, 3:] = gyr_b
        ori[:, index] = R_wb
        extras[sensor] = {"node_id": c.node_id, "source": source, "final_bias": bias_hist[-1]}
    return imu.astype(np.float32), ori.astype(np.float32), extras
