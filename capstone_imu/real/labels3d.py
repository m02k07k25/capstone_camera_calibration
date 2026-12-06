"""Triangulate COCO-17 keypoints with the self-calibrated rig and express them in a
gravity-aligned, subject-facing world frame shared with the IMU pipeline.

World frame (both for labels and IMU inputs):
  z = up (gravity from the screen's vertical vanishing point),
  x = subject's facing direction during the initial static N-pose,
  y = z cross x (subject's left at t0).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .stereo_selfcal import load_pairs, normalize, project, triangulate, unpack

COCO_INDEX = {name: i for i, name in enumerate((
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"))}


def vanishing_up(lines_px: list[tuple[tuple[float, float], tuple[float, float]]], f: float, c: np.ndarray) -> np.ndarray:
    rows = []
    for p, q in lines_px:
        line = np.cross((p[0], p[1], 1.0), (q[0], q[1], 1.0))
        rows.append(line / np.linalg.norm(line[:2]))
    _, _, vt = np.linalg.svd(np.asarray(rows))
    vp = vt[-1]
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
    d = np.linalg.solve(K, vp)
    d /= np.linalg.norm(d)
    if d[1] > 0:  # image y points down; up must have negative y
        d = -d
    return d


def triangulate_session(pose_a, pose_b, params, duration=60.0, conf_threshold=0.3):
    fa, fb, k1a, k1b, R, t = unpack(np.asarray(params))
    ka, kb, ta, inside, size_a, size_b = load_pairs(pose_a, pose_b, duration)
    ca = np.array((size_a[0] / 2, size_a[1] / 2))
    cb = np.array((size_b[0] / 2, size_b[1] / 2))
    n, j = ka.shape[:2]
    xa = normalize(ka[:, :, :2].reshape(-1, 2), fa, ca, k1a)
    xb = normalize(kb[:, :, :2].reshape(-1, 2), fb, cb, k1b)
    X = triangulate(xa, xb, R, t).reshape(n, j, 3)
    conf = np.minimum(ka[:, :, 2], kb[:, :, 2])
    ea = np.linalg.norm(project(X.reshape(-1, 3), np.eye(3), np.zeros(3), fa, ca, k1a) - ka[:, :, :2].reshape(-1, 2), axis=1).reshape(n, j)
    eb = np.linalg.norm(project(X.reshape(-1, 3), R, t, fb, cb, k1b) - kb[:, :, :2].reshape(-1, 2), axis=1).reshape(n, j)
    valid = (conf >= conf_threshold) & inside[:, None] & np.isfinite(X).all(-1)
    return {"time_s": ta, "points_cam_a": X, "conf": conf, "reproj_a": ea, "reproj_b": eb, "valid": valid}


def world_frame(points_cam, valid, time_s, up_cam, static=(0.0, 1.5)):
    """Rotation W<-A and origin so that z=up, x=facing at t0 (from shoulders+hips)."""
    sel = (time_s >= static[0]) & (time_s <= static[1])
    li = [COCO_INDEX["left_shoulder"], COCO_INDEX["left_hip"]]
    ri = [COCO_INDEX["right_shoulder"], COCO_INDEX["right_hip"]]
    lefts = []
    for a, b in zip(li, ri):
        ok = sel & valid[:, a] & valid[:, b]
        lefts.append(np.median(points_cam[ok, a] - points_cam[ok, b], axis=0))
    left = np.mean([v / np.linalg.norm(v) for v in lefts], axis=0)
    z = up_cam / np.linalg.norm(up_cam)
    left_h = left - (left @ z) * z
    y = left_h / np.linalg.norm(left_h)
    x = np.cross(y, z)  # forward = left x up
    R_wa = np.stack((x, y, z), axis=0)  # rows: world axes in camera-A coords
    hips = [COCO_INDEX["left_hip"], COCO_INDEX["right_hip"]]
    ok = sel & valid[:, hips[0]] & valid[:, hips[1]]
    origin = np.median(points_cam[ok][:, hips].mean(axis=1), axis=0)
    return R_wa, origin


def build_labels(pose_a, pose_b, calibration_json, output, duration=60.0, conf=0.5, max_reproj_px=40.0,
                 cutoff=4.0, arm_length_m=(0.2527, 0.2635)):
    """Self-calibrated stereo -> smoothed COCO-17 in the shared world frame (metres).

    Scale is unobservable without a calibration target; it is fixed by matching the subject's
    median upper-arm + forearm length to the SMPL neutral template (directions are unaffected).
    """
    import json
    from pathlib import Path

    from .stereo_joint import JointCalibration

    cal = json.loads(Path(calibration_json).read_text())
    fa, fb, R, t = JointCalibration.unpack(np.asarray(cal["params"]))
    ka, kb, ta, inside, size_a, size_b = load_pairs(pose_a, pose_b, duration)
    ca = np.array((size_a[0] / 2, size_a[1] / 2))
    cb = np.array((size_b[0] / 2, size_b[1] / 2))
    n = len(ka)
    X = triangulate(normalize(ka[:, :, :2].reshape(-1, 2), fa, ca, 0), normalize(kb[:, :, :2].reshape(-1, 2), fb, cb, 0),
                    R, t).reshape(n, 17, 3)
    c = np.minimum(ka[:, :, 2], kb[:, :, 2])
    ea = np.linalg.norm(project(X.reshape(-1, 3), np.eye(3), np.zeros(3), fa, ca, 0) - ka[:, :, :2].reshape(-1, 2), axis=1).reshape(n, 17)
    eb = np.linalg.norm(project(X.reshape(-1, 3), R, t, fb, cb, 0) - kb[:, :, :2].reshape(-1, 2), axis=1).reshape(n, 17)
    valid = (c >= conf) & inside[:, None] & (np.maximum(ea, eb) < max_reproj_px)
    valid[:, 13:] = False  # knees/ankles out of frame in this setup
    R_wa, origin = world_frame(X, valid, ta, np.asarray(cal["up_a"]))
    W = (X - origin) @ R_wa.T
    Ws = smooth(W, valid, ta, cutoff=cutoff)
    I = COCO_INDEX
    upper = np.median(np.r_[np.linalg.norm(Ws[:, I["left_elbow"]] - Ws[:, I["left_shoulder"]], axis=1),
                            np.linalg.norm(Ws[:, I["right_elbow"]] - Ws[:, I["right_shoulder"]], axis=1)])
    fore = np.median(np.r_[np.linalg.norm(Ws[:, I["left_wrist"]] - Ws[:, I["left_elbow"]], axis=1),
                           np.linalg.norm(Ws[:, I["right_wrist"]] - Ws[:, I["right_elbow"]], axis=1)])
    scale = sum(arm_length_m) / (upper + fore)
    np.savez_compressed(output, time_s=ta, points_world=(Ws * scale).astype(np.float32),
                        points_world_raw=(W * scale).astype(np.float32), valid=valid, conf=c.astype(np.float32),
                        reproj_a=ea.astype(np.float32), reproj_b=eb.astype(np.float32), R_world_from_cam_a=R_wa,
                        origin_cam_a=origin, scale_m_per_unit=scale, f_a=fa, f_b=fb)
    return output


def main() -> int:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Build world-frame COCO-17 labels from self-calibrated stereo")
    parser.add_argument("--pose-a", type=Path, required=True)
    parser.add_argument("--pose-b", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True, help="stereo_joint.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=60.0)
    args = parser.parse_args()
    print("saved", build_labels(args.pose_a, args.pose_b, args.calibration, args.output, args.duration))
    return 0


def smooth(values, valid, time_s, cutoff=6.0):
    """Zero-phase low-pass per joint after filling short invalid gaps by interpolation."""
    out = values.copy()
    fs = 1.0 / np.median(np.diff(time_s))
    sos = butter(2, cutoff, fs=fs, output="sos")
    for j in range(values.shape[1]):
        ok = valid[:, j]
        if ok.sum() < 10:
            continue
        for c in range(3):
            filled = np.interp(time_s, time_s[ok], values[ok, j, c])
            out[:, j, c] = sosfiltfilt(sos, filled)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
