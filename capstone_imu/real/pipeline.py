"""Build model inputs for a real session and evaluate pretrained checkpoints zero-shot.

    python -m capstone_imu.real.pipeline build --session-csv .../imu_raw.csv --output outputs/real_20261105/inputs_imuonly.npz
    python -m capstone_imu.real.pipeline zeroshot --inputs ... --labels outputs/real_20261105/labels3d.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from capstone_imu.core.imu_smpl24 import SENSOR_NAMES, load_model_checkpoint, matrix_to_rotation_6d
from capstone_imu.inference.predictor import predict_sequence

from .evaluate import ARM_BONES, BONES, fk_numpy, metrics, resample_labels, unit
from .imu_preprocess import build_inputs, calibrate
from .session import load_session
from .smpl_template import SMPL_NEUTRAL_REST_JOINTS

# Inferred from data on 2026-11-06 (see report): NOT the model order the IDs suggest.
DEFAULT_MAPPING = {"left_upper_arm": 7, "left_forearm": 5, "left_hand": 4,
                   "right_upper_arm": 1, "right_forearm": 2, "right_hand": 3, "pelvis": 6}
FRAME_RATE = 50.0


def features_from(imu: np.ndarray, ori: np.ndarray) -> np.ndarray:
    return np.concatenate((imu, matrix_to_rotation_6d(ori)), axis=2).reshape(len(imu), -1).astype(np.float32)


def build(session_csv, mapping=None, static=(0.0, 1.2), bias_window=(-2.0, 1.2), raise_window=(1.5, 10.0),
          duration=60.0, heading_deg=0.0, kp=1.0, ki=0.02, chest_from="pelvis"):
    mapping = dict(DEFAULT_MAPPING if mapping is None else mapping)
    session = load_session(session_csv)
    biases = {}
    for node_id, node in session.nodes.items():
        sel = (node.time_s >= bias_window[0]) & (node.time_s <= bias_window[1])
        biases[node_id] = np.median(node.gyro[sel], axis=0)
    calib = calibrate(session.nodes, mapping, static, raise_window, biases)
    t_out = np.arange(0.0, duration, 1.0 / FRAME_RATE)
    imu, ori, extras = build_inputs(session.nodes, calib, t_out, t0=float(np.mean(static)), heading_deg=heading_deg,
                                    kp=kp, ki=ki, biases=biases, chest_from=chest_from)
    return {"imu_data": imu, "sensor_orientations": ori, "timestamps": t_out, "calibration": calib,
            "biases": biases, "extras": extras, "mapping": mapping}


def save_inputs(path: Path, built: dict, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, imu_data=built["imu_data"], sensor_orientations=built["sensor_orientations"],
                        sensor_names=np.array(SENSOR_NAMES), timestamps=built["timestamps"].astype(np.float32),
                        frame_rate=np.array(FRAME_RATE),
                        R_sb=np.stack([built["calibration"][s].R_sb for s in built["mapping"]]),
                        mapping=np.array(json.dumps(built["mapping"])), meta=np.array(json.dumps(meta)))


def bone_lengths_from_labels(points, valid):
    out = {}
    for name, _, (a, b) in BONES:
        ok = valid[:, a] & valid[:, b]
        out[name] = float(np.median(np.linalg.norm(points[ok, b] - points[ok, a], axis=-1)))
    return out


def imu_direct_joints(ori: np.ndarray) -> np.ndarray:
    """Pseudo-joints so that arm bone vectors equal the calibrated sensors' long axes (no network)."""
    rest = SMPL_NEUTRAL_REST_JOINTS
    T = len(ori)
    joints = np.zeros((T, 24, 3), dtype=np.float32)
    idx = {name: i for i, name in enumerate(SENSOR_NAMES)}
    def axis(sensor, parent, child):
        d = rest[child] - rest[parent]
        return unit(np.einsum("tij,j->ti", ori[:, idx[sensor]], d / np.linalg.norm(d)))
    pelvis = ori[:, idx["pelvis"]]
    for j in (1, 2, 16, 17):  # hips/shoulders follow the pelvis sensor rigidly
        joints[:, j] = np.einsum("tij,j->ti", pelvis, rest[j] - rest[0])
    joints[:, 18] = joints[:, 16] + 0.25 * axis("left_upper_arm", 16, 18)
    joints[:, 20] = joints[:, 18] + 0.25 * axis("left_forearm", 18, 20)
    joints[:, 19] = joints[:, 17] + 0.25 * axis("right_upper_arm", 17, 19)
    joints[:, 21] = joints[:, 19] + 0.25 * axis("right_forearm", 19, 21)
    return joints


def run_model(checkpoint_path, features, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model_checkpoint(checkpoint_path, device)
    local = predict_sequence(model, features, checkpoint, device, stride=0)
    return local


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--session-csv", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--heading", type=float, default=0.0)
    z = sub.add_parser("zeroshot")
    z.add_argument("--inputs", type=Path, required=True)
    z.add_argument("--labels", type=Path, required=True)
    z.add_argument("--models", nargs="+", type=Path,
                   default=[Path("outputs/models/imu_smpl24_rotations.pt"), Path("outputs/models/imu_smpl24_tcn_rotations.pt")])
    z.add_argument("--output", type=Path, required=True)
    z.add_argument("--label-shift", type=float, default=0.0)
    args = parser.parse_args()

    if args.command == "build":
        built = build(args.session_csv, heading_deg=args.heading)
        save_inputs(args.output, built, heading=args.heading, calibration="imu_only_npose_functional")
        for s, c in built["calibration"].items():
            print(f"{s:16s} node {c.node_id}: up_s={np.round(c.up_sensor, 3)} axis_s={np.round(c.axis_sensor, 3)} "
                  f"axis_energy={c.axis_energy_fraction:.2f}")
        print(f"saved {args.output}: imu {built['imu_data'].shape}")
        return 0

    data = np.load(args.inputs)
    imu, ori, t = data["imu_data"], data["sensor_orientations"], data["timestamps"]
    feats = features_from(imu, ori)
    lab = np.load(args.labels)
    points, valid = resample_labels(lab["time_s"], lab["points_world"], lab["valid"], t, args.label_shift)
    lengths = bone_lengths_from_labels(lab["points_world"], lab["valid"])
    report = {"label_bone_lengths_m": lengths}
    report["imu_direct"] = metrics(imu_direct_joints(ori), points, valid, bone_lengths=lengths)
    for path in args.models:
        local = run_model(path, feats)
        joints = fk_numpy(local)
        report[path.stem] = metrics(joints, points, valid, bone_lengths=lengths)
        np.save(args.output.with_name(args.output.stem + f"_{path.stem}_local.npy"), local)
    args.output.write_text(json.dumps(report, indent=2))
    keys = ["arm_dir_deg", "arm_elev_deg", "elbow_angle_deg", "arm_joint_err_mm", "torso_dir_deg", "shoulder_line_dir_deg"]
    for name, r in report.items():
        if name == "label_bone_lengths_m":
            continue
        print(f"{name:28s} " + " ".join(f"{k}={r.get(k, float('nan')):.1f}" for k in keys))
    for name in ARM_BONES:
        print(f"  {name:16s} " + " ".join(f"{m}:{report[m][name + '_dir_deg']:.1f}/{report[m][name + '_elev_deg']:.1f}"
                                          for m in report if m != "label_bone_lengths_m"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
