"""Turn one collected session into a 'prepared' file for fine-tuning / evaluation.

Prepared file (npz):
  features [T,96]        raw (unnormalised) model inputs at 50 Hz, model sensor order
  sensor_orientations [T,8,3,3]
  time_s [T]             seconds since the recording start
  label_points [T,17,3]  COCO-17 in the shared world frame (z up, x = subject facing at t0), metres
  label_valid [T,17]
  segment_id [T]         repetition / trial index (-1 = not used for training, e.g. calibration poses)
  meta                   JSON string (mapping, calibration, label source, ...)

Label sources:
  --poses   derived/pose_*/poses.jsonl from `collect_data.py process` (calibrated stereo, recommended)
  --labels3d outputs/real_20261105/labels3d.npz (self-calibrated stereo for the 2026-11-05 session)

Examples:
  python -m capstone_imu.real.prepare --imu data/sessions/S/imu_raw.csv --session-json data/sessions/S/session.json \
      --poses data/sessions/S/derived/pose_X/poses.jsonl --mapping config --static 0 3 --calib-window 3 8 \
      --calib-motion abduction --output outputs/prepared/S.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from .evaluate import elevation_deg, label_bones, resample_labels
from .imu_preprocess import build_inputs, calibrate
from .labels3d import COCO_INDEX, smooth
from .pipeline import DEFAULT_MAPPING, FRAME_RATE, features_from
from .session import load_session

MOUNT_NAMES = ("left_upper_arm", "left_forearm", "left_hand", "right_upper_arm", "right_forearm",
               "right_hand", "pelvis", "chest")


def mapping_from_session_json(path: Path) -> dict[str, int]:
    """config.nodes.N.mount -> {sensor: node_id}. Mount names must be the model sensor names."""
    config = json.loads(path.read_text(encoding="utf-8"))["config"]
    mapping = {}
    for node_id, entry in config["nodes"].items():
        mount = (entry or {}).get("mount")
        if mount:
            if mount not in MOUNT_NAMES:
                raise ValueError(f"node {node_id}: unknown mount {mount!r}; use one of {MOUNT_NAMES}")
            mapping[mount] = int(node_id)
    if not mapping:
        raise ValueError("session.json has no nodes.N.mount entries; pass --mapping explicitly")
    return mapping


PRE_V4_FULL_SCALE = (125, 2)  # LSM6DSV16X power-on defaults; node firmware up to V3 never set CTRL6/CTRL8


def full_scale_from_session_json(path: Path | None) -> tuple[int, int] | None:
    """(gyro dps, accel g) reported by V4 node firmware in session.json imu_nodes, or None if absent."""
    if path is None:
        return None
    nodes = json.loads(path.read_text(encoding="utf-8")).get("imu_nodes") or {}
    reported = {(info["gyro_fs_dps"], info["accel_fs_g"]) for info in nodes.values()
                if info.get("gyro_fs_dps") and info.get("accel_fs_g")}
    if len(reported) > 1:
        raise SystemExit(f"nodes report different IMU full scales {sorted(reported)}; reflash them to one firmware")
    return reported.pop() if reported else None


def resolve_full_scale(gyro_fs_dps, accel_fs_g, session_json) -> tuple[int, int]:
    """Explicit options win, then the firmware report in session.json, then the pre-V4 chip defaults."""
    reported = full_scale_from_session_json(session_json)
    default = reported or PRE_V4_FULL_SCALE
    if reported is None and (gyro_fs_dps is None or accel_fs_g is None):
        print(f"full scale not in session.json (pre-V4 firmware?): assuming ±{default[0]} dps / ±{default[1]} g")
    return (gyro_fs_dps or default[0], accel_fs_g or default[1])


def parse_mapping(text: str) -> dict[str, int]:
    out = {}
    for item in text.split(","):
        name, node = item.split("=")
        out[name.strip()] = int(node)
    return out


def load_poses_jsonl(path: Path, start_ns: int):
    times, pts, valid = [], [], []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            times.append((item["timestamp_monotonic_ns"] - start_ns) * 1e-9)
            p = np.full((17, 3), np.nan)
            v = np.zeros(17, bool)
            for j, kp in enumerate(item["coco17_3d"]):
                if kp["valid"] and kp["xyz_mm"] is not None:
                    p[j] = np.asarray(kp["xyz_mm"]) / 1000.0
                    v[j] = True
            pts.append(p)
            valid.append(v)
    return np.asarray(times), np.asarray(pts), np.asarray(valid)


def world_from_npose(points_cam, valid, time_s, static):
    """Up from the hanging arms + torso during the N-pose; x = facing direction (left x up)."""
    sel = (time_s >= static[0]) & (time_s <= static[1])
    I = COCO_INDEX
    ups = []
    for a, b in ((I["left_wrist"], I["left_shoulder"]), (I["right_wrist"], I["right_shoulder"]),
                 (I["left_hip"], I["left_shoulder"]), (I["right_hip"], I["right_shoulder"])):
        ok = sel & valid[:, a] & valid[:, b]
        if ok.sum() > 3:
            v = np.median(points_cam[ok, b] - points_cam[ok, a], axis=0)
            ups.append(v / np.linalg.norm(v))
    if not ups:
        raise ValueError("No valid arms/torso in the static window to estimate gravity; pass --up-camera")
    up = np.mean(ups, axis=0)
    up /= np.linalg.norm(up)
    lefts = []
    for a, b in ((I["left_shoulder"], I["right_shoulder"]), (I["left_hip"], I["right_hip"])):
        ok = sel & valid[:, a] & valid[:, b]
        if ok.sum() > 3:
            v = np.median(points_cam[ok, a] - points_cam[ok, b], axis=0)
            lefts.append(v / np.linalg.norm(v))
    left = np.mean(lefts, axis=0)
    left -= (left @ up) * up
    left /= np.linalg.norm(left)
    forward = np.cross(left, up)
    R_wc = np.stack((forward, left, up), axis=0)
    hips = [I["left_hip"], I["right_hip"]]
    ok = sel & valid[:, hips[0]] & valid[:, hips[1]]
    origin = np.median(points_cam[ok][:, hips].mean(axis=1), axis=0) if ok.any() else np.zeros(3)
    return R_wc, origin


def segments_from_elevation(time_s, points, valid, min_prominence=60.0):
    """Split a repetitive arm movement into repetitions at the rest minima of forearm elevation."""
    L, ok = label_bones(points, valid)
    el = np.nanmean(np.stack([np.where(ok[b], elevation_deg(L[b]), np.nan)
                              for b in ("left_forearm", "right_forearm")]), axis=0)
    el = np.interp(time_s, time_s[np.isfinite(el)], el[np.isfinite(el)])
    minima, _ = find_peaks(-el, distance=int(4 * FRAME_RATE), prominence=min_prominence)
    seg = np.searchsorted(time_s[minima], time_s, side="right")
    return seg.astype(np.int16), time_s[minima]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu", type=Path, required=True, help="imu_raw.csv")
    parser.add_argument("--session-json", type=Path, help="session.json (start time, node mounts)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--poses", type=Path, help="poses.jsonl from collect_data.py process")
    src.add_argument("--labels3d", type=Path, help="labels3d.npz already in the world frame")
    parser.add_argument("--mapping", default="default",
                        help="'config' (session.json nodes.N.mount), 'default' (2026-11-05 inference) or 'name=id,...'")
    parser.add_argument("--static", type=float, nargs=2, default=(0.0, 1.2), help="N-pose window (s)")
    parser.add_argument("--calib-window", type=float, nargs=2, default=(1.5, 10.0), help="first arm movement (s)")
    parser.add_argument("--calib-motion", choices=("flexion", "abduction"), default="flexion")
    parser.add_argument("--exclude-before", type=float, default=0.0, help="segment -1 before this time (calibration)")
    parser.add_argument("--gyro-fs-dps", type=int, help="default: session.json imu_nodes, else 125 (pre-V4)")
    parser.add_argument("--accel-fs-g", type=int, help="default: session.json imu_nodes, else 2 (pre-V4)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.mapping == "config":
        mapping = mapping_from_session_json(args.session_json)
    elif args.mapping == "default":
        mapping = dict(DEFAULT_MAPPING)
    else:
        mapping = parse_mapping(args.mapping)
    args.gyro_fs_dps, args.accel_fs_g = resolve_full_scale(args.gyro_fs_dps, args.accel_fs_g, args.session_json)
    session = load_session(args.imu, gyro_fs_dps=args.gyro_fs_dps, accel_fs_g=args.accel_fs_g)
    duration = session.record_end_s
    t = np.arange(0.0, duration, 1.0 / FRAME_RATE)
    biases = {k: np.median(n.gyro[(n.time_s >= args.static[0] - 2.0) & (n.time_s <= args.static[1])], axis=0)
              for k, n in session.nodes.items()}
    calib = calibrate(session.nodes, mapping, tuple(args.static), tuple(args.calib_window), biases,
                      arm_motion=args.calib_motion)
    imu, ori, _ = build_inputs(session.nodes, calib, t, t0=float(np.mean(args.static)), biases=biases)

    if args.labels3d is not None:
        lab = np.load(args.labels3d)
        label_time, points, valid = lab["time_s"], lab["points_world"], lab["valid"]
        label_source = f"labels3d:{args.labels3d}"
    else:
        if args.session_json is None:
            raise SystemExit("--poses needs --session-json for the common start time")
        meta = json.loads(args.session_json.read_text(encoding="utf-8"))
        # IMU times are relative to the first record row; poses to session start. Both are host monotonic.
        label_time, points_cam, valid = load_poses_jsonl(args.poses, session.origin_ns)
        R_wc, origin = world_from_npose(points_cam, valid, label_time, args.static)
        points = (points_cam - origin) @ R_wc.T
        points = smooth(np.nan_to_num(points), valid, label_time, cutoff=6.0)
        label_source = f"poses:{args.poses}; session {meta.get('session_id')}"
    pts50, val50 = resample_labels(label_time, points, valid, t)
    segment, cuts = segments_from_elevation(t, pts50, val50)
    segment[t < args.exclude_before] = -1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, features=features_from(imu, ori), sensor_orientations=ori, time_s=t,
        label_points=pts50.astype(np.float32), label_valid=val50, segment_id=segment,
        meta=np.array(json.dumps({"mapping": mapping, "calibration": f"imu_only_npose_{args.calib_motion}",
                                  "static": args.static, "calib_window": args.calib_window,
                                  "label_source": label_source, "segment_cuts_s": cuts.tolist(),
                                  "gyro_fs_dps": args.gyro_fs_dps, "accel_fs_g": args.accel_fs_g})))
    print(f"saved {args.output}: {len(t)} frames, segments {np.unique(segment).tolist()}, cuts {np.round(cuts, 2).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
