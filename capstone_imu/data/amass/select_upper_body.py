"""Inventory AMASS motions and select upper-body-focused training candidates."""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np


UPPER_BODY_JOINTS = (13, 14, 16, 17, 18, 19, 20, 21)
SHOULDER_JOINTS = (13, 14, 16, 17)
ELBOW_JOINTS = (18, 19)
LOWER_BODY_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)
EXCLUDED_KEYWORDS = (
    "lie", "crawl", "crouch", "run", "running", "walk", "walking", "sprint",
    "kick", "cartwheel", "hop", "leap", "skip", "side step", "sidestep",
    "advance", "retreat", "dodge", "duck", "turn around", "punch", "uppercut",
    "hook", "cross", "backfist", "jab", "martialarts",
)


def calculate_joint_motion(local_rotations: np.ndarray, joint_indices: tuple[int, ...], dt: float) -> float:
    from scipy.spatial.transform import Rotation

    scores = []
    for joint_index in joint_indices:
        rotations = Rotation.from_matrix(local_rotations[:, joint_index])
        relative = rotations[:-1].inv() * rotations[1:]
        scores.append(np.linalg.norm(relative.as_rotvec() / dt, axis=1).mean())
    return float(np.mean(scores))


def source_group_for(relative_path: Path) -> str:
    parts = relative_path.parts
    # AMASS is normally arranged as dataset/subject/motion. Keep all motions from
    # one subject together; where no subject folder exists, isolate each source file.
    if len(parts) >= 3:
        subject_component = parts[1]
        match = re.match(r"^([A-Za-z]+\d+)", subject_component)
        subject = match.group(1) if match else subject_component
        return Path(parts[0], subject).as_posix()
    return relative_path.with_suffix("").as_posix()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amass-root", type=Path, default=Path("data/raw/AMASS"))
    parser.add_argument("--output", type=Path, default=Path("outputs/amass_upper_body_candidates.csv"))
    parser.add_argument("--min-duration", type=float, default=5.0)
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--target-rate", type=float, default=50.0)
    parser.add_argument("--boundary-trim", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.amass_root.exists():
        raise SystemExit(
            f"AMASS folder not found: {args.amass_root}. Place licensed *_poses.npz files under this folder."
        )
    if args.window_seconds <= 0 or args.target_rate <= 0 or args.min_duration <= 0:
        raise SystemExit("window-seconds, target-rate, and min-duration must be positive")

    from scipy.spatial.transform import Rotation

    motion_paths = sorted(set(args.amass_root.rglob("*_poses.npz")) | set(args.amass_root.rglob("*_stageii.npz")))
    if not motion_paths:
        raise SystemExit(f"No *_poses.npz files found under {args.amass_root}")

    results = []
    total_duration = 0.0
    estimated_windows = 0
    errors = 0
    window_size = int(round(args.window_seconds * args.target_rate))
    for motion_path in motion_paths:
        relative_path = motion_path.relative_to(args.amass_root)
        try:
            with np.load(motion_path, allow_pickle=False) as motion:
                if "poses" not in motion:
                    continue
                if "surface_model_type" in motion and str(motion["surface_model_type"]).lower() not in ("smplh", "smpl+h"):
                    raise ValueError(f"Expected SMPL+H, got {motion['surface_model_type']}")
                poses = np.asarray(motion["poses"])
                if poses.ndim != 2 or poses.shape[1] < 66 or len(poses) < 2:
                    continue
                rate_key = "mocap_framerate" if "mocap_framerate" in motion else "mocap_frame_rate"
                frame_rate = float(np.asarray(motion[rate_key]).reshape(()))
                if not np.isfinite(frame_rate) or frame_rate <= 0:
                    continue
                frame_count = len(poses)
                duration = frame_count / frame_rate
                if duration < args.min_duration:
                    continue

                body_rotvecs = poses[:, :66].reshape(frame_count, 22, 3)
                local_rotations = Rotation.from_rotvec(body_rotvecs.reshape(-1, 3)).as_matrix()
                local_rotations = local_rotations.reshape(frame_count, 22, 3, 3)
                dt = 1.0 / frame_rate
                shoulder_score = calculate_joint_motion(local_rotations, SHOULDER_JOINTS, dt)
                elbow_score = calculate_joint_motion(local_rotations, ELBOW_JOINTS, dt)
                upper_score = calculate_joint_motion(local_rotations, UPPER_BODY_JOINTS, dt)
                lower_score = calculate_joint_motion(local_rotations, LOWER_BODY_JOINTS, dt)
                path_lower = relative_path.as_posix().lower()
                excluded_by_name = any(keyword in path_lower for keyword in EXCLUDED_KEYWORDS)
                recommended = (
                    0.10 <= shoulder_score <= 1.50
                    and upper_score >= lower_score
                    and not excluded_by_name
                )
                estimated_frames = int(round(duration * args.target_rate))
                usable = max(0, estimated_frames - 2 * args.boundary_trim)
                windows = max(0, (usable - window_size) // window_size + 1)
                total_duration += duration
                if recommended:
                    estimated_windows += windows

                results.append({
                    "file": relative_path.as_posix(),
                    "source_group": source_group_for(relative_path),
                    "duration_sec": round(duration, 3),
                    "frame_rate": frame_rate,
                    "estimated_nonoverlap_windows": windows,
                    "shoulder_score": round(shoulder_score, 5),
                    "elbow_score": round(elbow_score, 5),
                    "upper_body_score": round(upper_score, 5),
                    "lower_body_score": round(lower_score, 5),
                    "excluded_by_name": excluded_by_name,
                    "recommended": recommended,
                })
        except Exception as error:
            errors += 1
            print(f"Could not inspect {relative_path}: {error}")

    if not results:
        raise SystemExit("No valid AMASS motions meet the minimum duration and pose requirements")
    results.sort(key=lambda item: item["shoulder_score"], reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0])
    with args.output.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    recommended = [row for row in results if row["recommended"]]
    recommended_duration = sum(row["duration_sec"] for row in recommended)
    unique_groups = len({row["source_group"] for row in recommended})
    print(f"AMASS files found: {len(motion_paths):,}")
    print(f"Valid motions >= {args.min_duration:g}s: {len(results):,}")
    print(f"Total valid motion duration: {total_duration / 3600:.2f} hours")
    print(f"Recommended upper-body motions: {len(recommended):,} across {unique_groups:,} source groups")
    print(f"Recommended duration: {recommended_duration / 3600:.2f} hours")
    print(f"Estimated unique non-overlap {args.window_seconds:g}s windows: {estimated_windows:,} / 10,000 target")
    if estimated_windows < 10000:
        print(f"Estimated shortfall: {10000 - estimated_windows:,} windows")
    print(f"Files skipped after read/format errors: {errors:,}")
    print(f"Candidate index: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
