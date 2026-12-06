"""Re-synthesise the virtual IMUs of an existing AMASS dataset with sensors where real ones are worn.

The original build (build_dataset.extract_sensor_positions) puts the arm sensors on the bone axis at
mid-segment, the hand sensor on the SMPL hand joint and the pelvis/chest sensors on the joint centres.
Real sensors sit on the skin: lateral upper arm (from the deltoid down to above the elbow), dorsal
forearm, back of the hand, sacrum and sternum. Moving a sensor on a rigid segment only changes the
accelerometer (lever arm: tangential and centripetal terms); its orientation and gyro are those of the
segment, so orientations, gyro and all labels stay as they are.

Each saved sequence already holds 50 Hz joint positions, global joint rotations and the subject's rest
joints, so neither the AMASS archives nor the SMPL model are needed:

    p_sensor(t) = J_j(t) + R_j(t) @ o,   o = offset of the sensor from joint j in the SMPL body frame at rest
                                          (x = subject's left, y = up, z = forward; T-pose, palms down)

    python -m capstone_imu.data.amass.resynth_sensors --input outputs/amass_dataset_v1 \
        --output outputs/amass_dataset_v2_realpos --placement random --seed 0

--placement original reproduces the stored IMUs (used by --verify).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# (sensor, joint whose global rotation is the sensor orientation, child joint that defines the segment)
SEGMENTS = (
    ("left_upper_arm", 16, 18), ("left_forearm", 18, 20), ("left_hand", 20, 22),
    ("right_upper_arm", 17, 19), ("right_forearm", 19, 21), ("right_hand", 21, 23),
    ("pelvis", 0, None), ("chest", 9, None),
)
# arm segments: (fraction along the segment, skin radius in m, max angle around the bone from the T-pose
# 'up' side in deg). Up is lateral on the upper arm and dorsal on the forearm/hand with palms down.
ARM_RANGES = {
    "upper_arm": ((0.25, 0.75), (0.035, 0.055), 45.0),  # deltoid (2026-11-05) ... above the elbow (checklist)
    "forearm": ((0.30, 0.70), (0.025, 0.040), 45.0),
    "hand": ((0.20, 0.80), (0.015, 0.030), 30.0),      # wrist -> SMPL hand joint, back of the hand
}
# trunk: offset ranges (x, y, z) in m from the joint centre
TRUNK_RANGES = {
    "pelvis": ((-0.03, 0.03), (-0.05, 0.05), (-0.13, -0.08)),  # sacrum, behind the pelvis joint
    "chest": ((-0.03, 0.03), (-0.06, 0.04), (0.07, 0.12)),     # sternum, in front of spine3
}
NOMINAL_ARM = {"upper_arm": (0.5, 0.045, 0.0), "forearm": (0.5, 0.032, 0.0), "hand": (0.5, 0.022, 0.0)}
NOMINAL_TRUNK = {"pelvis": (0.0, 0.0, -0.105), "chest": (0.0, -0.01, 0.095)}
PLACEMENTS = ("random", "nominal", "original")


def segment_kind(sensor: str) -> str:
    return sensor.split("_", 1)[1] if sensor.startswith(("left_", "right_")) else sensor


def arm_offset(bone: np.ndarray, fraction: float, radius: float, angle_deg: float) -> np.ndarray:
    """Point on the skin: `fraction` along the bone, `radius` off its axis, rotated from 'up' around it."""
    axis = bone / np.linalg.norm(bone)
    up = np.array((0.0, 1.0, 0.0))
    u = up - (up @ axis) * axis
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    angle = np.radians(angle_deg)
    return fraction * bone + radius * (np.cos(angle) * u + np.sin(angle) * w)


def sensor_offsets(rest_joints: np.ndarray, placement: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """[8, 3] offsets from each sensor's joint, SMPL body frame at rest."""
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}")
    if placement == "random" and rng is None:
        raise ValueError("random placement needs an rng")
    offsets = np.zeros((len(SEGMENTS), 3))
    for index, (sensor, joint, child) in enumerate(SEGMENTS):
        kind = segment_kind(sensor)
        if child is not None:
            bone = rest_joints[child] - rest_joints[joint]
            if placement == "original":
                offsets[index] = bone if kind == "hand" else 0.5 * bone
            elif placement == "nominal":
                offsets[index] = arm_offset(bone, *NOMINAL_ARM[kind])
            else:
                (f0, f1), (r0, r1), max_angle = ARM_RANGES[kind]
                offsets[index] = arm_offset(bone, rng.uniform(f0, f1), rng.uniform(r0, r1),
                                            rng.uniform(-max_angle, max_angle))
        elif placement == "nominal":
            offsets[index] = NOMINAL_TRUNK[kind]
        elif placement == "random":
            offsets[index] = [rng.uniform(lo, hi) for lo, hi in TRUNK_RANGES[kind]]
    return offsets


def sensor_positions(joints: np.ndarray, global_rotations: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """joints [T,24,3], global_rotations [T,24,3,3] (body -> world), offsets [8,3] -> [T,8,3]."""
    index = [joint for _, joint, _ in SEGMENTS]
    return joints[:, index] + np.einsum("tsij,sj->tsi", global_rotations[:, index], offsets)


def chain_residual_mm(joints: np.ndarray, global_rotations: np.ndarray, rest_joints: np.ndarray) -> tuple[float, float]:
    """Median and 99th percentile of |J_child - J_joint - R_joint (rest_child - rest_joint)| over the limb chains.

    Confirms that positions, rotations and rest joints share one frame before offsets are applied.
    """
    errors = []
    for _, joint, child in SEGMENTS:
        if child is None:
            continue
        predicted = np.einsum("tij,j->ti", global_rotations[:, joint], rest_joints[child] - rest_joints[joint])
        errors.append(np.linalg.norm(joints[:, child] - joints[:, joint] - predicted, axis=1))
    errors = np.concatenate(errors) * 1000.0
    return float(np.median(errors)), float(np.percentile(errors, 99))


def sequence_rng(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed, int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:12], 16)])


def resynthesize(source: Path, destination: Path | None, placement: str, seed: int,
                 max_residual_mm: float = 10.0) -> dict:
    from capstone_imu.data.amass.build_dataset import calculate_virtual_imu

    with np.load(source, allow_pickle=False) as stored:
        data = {key: stored[key] for key in stored.files}
    joints = data["all_joint_positions"].astype(np.float64)
    rotations = data["all_global_rotations"].astype(np.float64)
    rest = np.asarray(data["smpl_rest_joints"], dtype=np.float64).reshape(-1, 3)[:24]
    median_mm, p99_mm = chain_residual_mm(joints, rotations, rest)
    if median_mm > max_residual_mm:
        raise ValueError(f"{source.name}: joints and rotations disagree ({median_mm:.1f} mm median); not re-synthesised")
    offsets = sensor_offsets(rest, placement, sequence_rng(seed, source.name) if placement == "random" else None)
    positions = sensor_positions(joints, rotations, offsets).astype(np.float32)
    frame_rate = int(np.asarray(data["frame_rate"]).reshape(()))
    accelerometer, gyroscope, imu_data = calculate_virtual_imu(positions, data["sensor_orientations"], frame_rate)
    report = {"file": source.name, "residual_median_mm": median_mm, "residual_p99_mm": p99_mm,
              "max_abs_change_acc": float(np.abs(accelerometer - data["accelerometer"]).max())}
    if destination is not None:
        data.update(imu_data=imu_data, accelerometer=accelerometer, gyroscope=gyroscope, sensor_positions=positions,
                    sensor_offsets_body=offsets.astype(np.float32), sensor_placement=np.array(placement),
                    placement_seed=np.array(seed))
        np.savez_compressed(destination, **data)
    return report


def _job(arguments):
    source, destination, placement, seed = arguments
    try:
        return resynthesize(Path(source), None if destination is None else Path(destination), placement, seed)
    except (ValueError, KeyError, OSError) as error:
        return {"file": Path(source).name, "error": str(error)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="dataset folder with *_imu.npz (e.g. amass_dataset_v1)")
    parser.add_argument("--output", type=Path, help="new dataset folder (required unless --verify)")
    parser.add_argument("--placement", choices=PLACEMENTS, default="random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="only the first N sequences (smoke test)")
    parser.add_argument("--verify", type=int, default=0,
                        help="re-synthesise N sequences with the original placement and compare with the stored IMUs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = sorted(args.input.glob("*_imu.npz"))
    if not paths:
        raise SystemExit(f"No *_imu.npz in {args.input}")
    if args.verify:
        reports = [_job((str(path), None, "original", 0)) for path in paths[:args.verify]]
        bad = [r for r in reports if "error" in r]
        worst = max((r["max_abs_change_acc"] for r in reports if "error" not in r), default=float("nan"))
        print(f"verify {len(reports)} sequences: max |acc - stored| = {worst:.2e} m/s2, errors {len(bad)}")
        for report in bad:
            print(" ", report)
        return 0 if not bad and worst < 1e-3 else 1
    if args.output is None:
        raise SystemExit("--output is required")
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("--output must differ from --input")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.limit:
        paths = paths[:args.limit]
    jobs = [(str(path), str(args.output / path.name), args.placement, args.seed) for path in paths]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(_job, jobs, chunksize=8))
    for other in args.input.iterdir():  # keep split lists, summaries, ... next to the sequences
        if other.is_file() and not other.name.endswith("_imu.npz"):
            shutil.copy2(other, args.output / other.name)
    failed = [r for r in reports if "error" in r]
    done = [r for r in reports if "error" not in r]
    manifest = {
        "source": str(args.input), "placement": args.placement, "seed": args.seed,
        "arm_ranges": ARM_RANGES, "trunk_ranges": TRUNK_RANGES, "nominal_arm": NOMINAL_ARM, "nominal_trunk": NOMINAL_TRUNK,
        "sequences": len(done), "failed": failed,
        "chain_residual_mm_median_of_medians": float(np.median([r["residual_median_mm"] for r in done])) if done else None,
    }
    (args.output / "resynth_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"re-synthesised {len(done)} sequences into {args.output} ({len(failed)} failed)")
    return 0 if done and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
