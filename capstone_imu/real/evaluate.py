"""Compare model predictions (SMPL24 local rotations) with stereo COCO-17 labels.

All metrics are direction based, so they do not depend on the subject's bone
lengths or on the (approximate) SMPL template scale:
  * bone direction error: angle between predicted and labelled unit vectors,
  * elevation error: |angle-to-vertical(pred) - angle-to-vertical(label)| (heading-free),
  * elbow angle error: |elbow flexion(pred) - elbow flexion(label)|,
  * arm position error: elbow/wrist relative to the shoulder rebuilt with the
    subject's measured bone lengths (mm), i.e. the position error the direction
    errors imply on this subject's arm.
"""
from __future__ import annotations

import numpy as np
import torch

from capstone_imu.core.imu_smpl24 import forward_kinematics, rest_joints_to_offsets

from .smpl_template import SMPL_NEUTRAL_REST_JOINTS

# (name, SMPL joint pair or None, COCO keypoint pair)
BONES = (
    ("left_upper_arm", (16, 18), (5, 7)),
    ("left_forearm", (18, 20), (7, 9)),
    ("right_upper_arm", (17, 19), (6, 8)),
    ("right_forearm", (19, 21), (8, 10)),
    ("shoulder_line", (17, 16), (6, 5)),
    ("hip_line", (2, 1), (12, 11)),
)
ARM_BONES = ("left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm")
TEMPLATE_OFFSETS = rest_joints_to_offsets(torch.from_numpy(SMPL_NEUTRAL_REST_JOINTS))


def fk_numpy(local_rotations: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        joints = forward_kinematics(torch.from_numpy(np.asarray(local_rotations, dtype=np.float32)), TEMPLATE_OFFSETS)
    return joints.numpy()


def unit(v):
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9, None)


def predicted_bones(joints: np.ndarray) -> dict[str, np.ndarray]:
    out = {}
    for name, (a, b), _ in BONES:
        out[name] = unit(joints[:, b] - joints[:, a])
    out["torso"] = unit((joints[:, 16] + joints[:, 17]) / 2 - (joints[:, 1] + joints[:, 2]) / 2)
    return out


def label_bones(points: np.ndarray, valid: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    vec, ok = {}, {}
    for name, _, (a, b) in BONES:
        vec[name] = unit(points[:, b] - points[:, a])
        ok[name] = valid[:, a] & valid[:, b]
    vec["torso"] = unit((points[:, 5] + points[:, 6]) / 2 - (points[:, 11] + points[:, 12]) / 2)
    ok["torso"] = valid[:, 5] & valid[:, 6] & valid[:, 11] & valid[:, 12]
    return vec, ok


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)))


def elevation_deg(v):
    return np.degrees(np.arccos(np.clip(-v[..., 2], -1.0, 1.0)))


def metrics(pred_joints: np.ndarray, label_points: np.ndarray, label_valid: np.ndarray,
            frames: np.ndarray | None = None, bone_lengths: dict[str, float] | None = None) -> dict:
    """pred_joints and label_points must share the time base; frames selects evaluated frames."""
    P = predicted_bones(pred_joints)
    L, ok = label_bones(label_points, label_valid)
    sel = np.ones(len(pred_joints), bool) if frames is None else frames
    result = {}
    for name in list(P):
        m = sel & ok[name]
        if m.sum() == 0:
            continue
        e = angle_deg(P[name][m], L[name][m])
        result[f"{name}_dir_deg"] = float(e.mean())
        if name in ARM_BONES or name == "torso":
            result[f"{name}_elev_deg"] = float(np.abs(elevation_deg(P[name][m]) - elevation_deg(L[name][m])).mean())
    result["arm_dir_deg"] = float(np.mean([result[f"{n}_dir_deg"] for n in ARM_BONES]))
    result["arm_elev_deg"] = float(np.mean([result[f"{n}_elev_deg"] for n in ARM_BONES]))
    for side in ("left", "right"):
        m = sel & ok[f"{side}_upper_arm"] & ok[f"{side}_forearm"]
        pe = angle_deg(P[f"{side}_upper_arm"][m], P[f"{side}_forearm"][m])
        le = angle_deg(L[f"{side}_upper_arm"][m], L[f"{side}_forearm"][m])
        result[f"{side}_elbow_angle_deg"] = float(np.abs(pe - le).mean())
    result["elbow_angle_deg"] = float((result["left_elbow_angle_deg"] + result["right_elbow_angle_deg"]) / 2)
    if bone_lengths is not None:
        errs = []
        for side in ("left", "right"):
            m = sel & ok[f"{side}_upper_arm"] & ok[f"{side}_forearm"]
            lu, lf = bone_lengths[f"{side}_upper_arm"], bone_lengths[f"{side}_forearm"]
            pe = lu * P[f"{side}_upper_arm"][m]
            pw = pe + lf * P[f"{side}_forearm"][m]
            le = lu * L[f"{side}_upper_arm"][m]
            lw = le + lf * L[f"{side}_forearm"][m]
            errs.append(np.linalg.norm(pe - le, axis=-1))
            errs.append(np.linalg.norm(pw - lw, axis=-1))
        result["arm_joint_err_mm"] = float(np.mean(np.concatenate(errs)) * 1000)
        result["wrist_err_mm"] = float(np.mean(np.concatenate(errs[1::2])) * 1000)
    return result


def resample_labels(label_time: np.ndarray, points: np.ndarray, valid: np.ndarray, t_out: np.ndarray, shift: float = 0.0):
    """Linear interpolation of label points to the 50 Hz model timeline."""
    tt = label_time + shift
    out = np.empty((len(t_out),) + points.shape[1:], dtype=np.float32)
    for j in range(points.shape[1]):
        for c in range(3):
            out[:, j, c] = np.interp(t_out, tt, points[:, j, c])
    idx = np.clip(np.searchsorted(tt, t_out), 1, len(tt) - 1)
    v = valid[idx] & valid[idx - 1] & (t_out >= tt[0])[:, None] & (t_out <= tt[-1])[:, None]
    return out, v
