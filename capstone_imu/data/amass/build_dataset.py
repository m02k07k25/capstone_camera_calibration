"""Create 50 Hz virtual IMUs and SMPL24 rotation labels from AMASS motions."""
from __future__ import annotations

import argparse
import csv
import inspect
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp


# Compatibility for older smplx releases used by the existing project.
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec

# Keep older smplx model loaders working with recent NumPy releases.
np.bool = np.bool_
np.int = int
np.float = float
np.complex = complex
np.object = object
np.unicode = str
np.str = str

TARGET_RATE = 50
SMPL_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMPL_BATCH_SIZE = 128 if SMPL_DEVICE.type == "cuda" else 1024
GRAVITY_WORLD = np.array([0.0, 0.0, -9.80665], dtype=np.float32)
JOINT_NAMES = np.array([
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
])
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21])
SENSOR_NAMES = np.array([
    "left_upper_arm", "left_forearm", "left_hand", "right_upper_arm",
    "right_forearm", "right_hand", "pelvis", "chest",
])
SENSOR_JOINT_INDICES = np.array([16, 18, 20, 17, 19, 21, 0, 9])
TARGET_JOINT_NAMES = np.array([
    "pelvis", "spine3", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist",
])
TARGET_JOINT_INDICES = np.array([0, 9, 16, 17, 18, 19, 20, 21])


def resample_vectors(data: np.ndarray, original_rate: float, target_rate: int) -> np.ndarray:
    if np.isclose(original_rate, target_rate):
        return np.asarray(data, dtype=np.float32).copy()
    ratio = Fraction(target_rate / float(original_rate)).limit_denominator(10000)
    result = resample_poly(
        data,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=0,
        padtype="line",
    )
    return result.astype(np.float32, copy=False)


def resample_rotations(
    rotation_matrices: np.ndarray,
    original_rate: float,
    target_rate: int,
    target_frame_count: int,
) -> np.ndarray:
    original_frame_count = len(rotation_matrices)
    original_times = np.arange(original_frame_count) / original_rate
    target_times = np.arange(target_frame_count) / target_rate
    target_times = np.clip(target_times, original_times[0], original_times[-1])
    result = np.zeros((target_frame_count, *rotation_matrices.shape[1:]), dtype=np.float32)
    for object_index in np.ndindex(rotation_matrices.shape[1:-2]):
        selector = (slice(None),) + object_index
        rotations = Rotation.from_matrix(rotation_matrices[selector])
        result[selector] = Slerp(original_times, rotations)(target_times).as_matrix()
    return result


def calculate_global_rotations(pose72: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frame_count = len(pose72)
    local_rotations = Rotation.from_rotvec(pose72.reshape(frame_count, 24, 3).reshape(-1, 3))
    local_rotations = local_rotations.as_matrix().reshape(frame_count, 24, 3, 3)
    global_rotations = np.zeros_like(local_rotations)
    for joint_index, parent_index in enumerate(PARENTS):
        if parent_index < 0:
            global_rotations[:, joint_index] = local_rotations[:, joint_index]
        else:
            global_rotations[:, joint_index] = global_rotations[:, parent_index] @ local_rotations[:, joint_index]
    return local_rotations, global_rotations


def extract_sensor_positions(joints: np.ndarray) -> np.ndarray:
    return np.stack([
        (joints[:, 16] + joints[:, 18]) / 2,
        (joints[:, 18] + joints[:, 20]) / 2,
        joints[:, 22],
        (joints[:, 17] + joints[:, 19]) / 2,
        (joints[:, 19] + joints[:, 21]) / 2,
        joints[:, 23],
        joints[:, 0],
        joints[:, 9],
    ], axis=1).astype(np.float32, copy=False)


def calculate_virtual_imu(
    sensor_positions: np.ndarray,
    sensor_orientations: np.ndarray,
    frame_rate: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dt = 1.0 / frame_rate
    filter_sos = butter(4, 6.0, btype="lowpass", fs=frame_rate, output="sos")
    filtered_positions = sosfiltfilt(filter_sos, sensor_positions, axis=0)
    velocity = np.gradient(filtered_positions, dt, axis=0, edge_order=2)
    linear_acceleration_world = np.gradient(velocity, dt, axis=0, edge_order=2)

    frame_count, sensor_count = sensor_positions.shape[:2]
    accelerometer = np.zeros((frame_count, sensor_count, 3), dtype=np.float32)
    gyroscope = np.zeros_like(accelerometer)
    world_specific_force = linear_acceleration_world - GRAVITY_WORLD
    for sensor_index in range(sensor_count):
        rotations = sensor_orientations[:, sensor_index]
        accelerometer[:, sensor_index] = np.einsum(
            "tji,tj->ti", rotations, world_specific_force[:, sensor_index]
        )
        relative_rotations = np.transpose(rotations[:-1], (0, 2, 1)) @ rotations[1:]
        angular_velocity = Rotation.from_matrix(relative_rotations).as_rotvec() / dt
        gyroscope[:-1, sensor_index] = angular_velocity
        gyroscope[-1, sensor_index] = angular_velocity[-1]
    accelerometer = sosfiltfilt(filter_sos, accelerometer, axis=0).astype(np.float32)
    gyroscope = sosfiltfilt(filter_sos, gyroscope, axis=0).astype(np.float32)
    imu_data = np.concatenate((accelerometer, gyroscope), axis=2)
    return accelerometer, gyroscope, imu_data


def load_smpl_model(model_cache: dict, gender: str):
    if gender not in model_cache:
        import smplx

        model_cache[gender] = smplx.create(
            model_path="models",
            model_type="smpl",
            gender=gender,
            ext="pkl",
            num_betas=10,
        ).to(SMPL_DEVICE)
    return model_cache[gender]


def _scalar_text(data, key: str, default: str = "") -> str:
    value = np.asarray(data[key]).reshape(()).item() if key in data else default
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _smpl_rest_joints(model, betas: torch.Tensor) -> np.ndarray:
    device = next(model.parameters()).device
    zero_pose = torch.zeros((1, 3), dtype=torch.float32, device=device)
    zero_body = torch.zeros((1, 69), dtype=torch.float32, device=device)
    with torch.no_grad():
        output = model(
            global_orient=zero_pose,
            body_pose=zero_body,
            betas=betas[:1].to(device),
            return_verts=False,
        )
    rest = output.joints[0, :24].cpu().numpy().astype(np.float32)
    if rest.shape != (24, 3) or not np.isfinite(rest).all():
        raise ValueError(f"SMPL returned invalid rest joints: {rest.shape}")
    return rest


def process_motion(
    motion_path: Path,
    output_path: Path,
    model_cache: dict,
    source_group: str | None = None,
    placement: str = "original",
) -> int:
    with np.load(motion_path, allow_pickle=False) as motion:
        if "surface_model_type" in motion and str(motion["surface_model_type"]).lower() not in ("smplh", "smpl+h"):
            raise ValueError(f"Expected SMPL+H, got {motion['surface_model_type']}")
        poses = np.asarray(motion["poses"], dtype=np.float32)
        translations = np.asarray(motion["trans"], dtype=np.float32)
        rate_key = "mocap_framerate" if "mocap_framerate" in motion else "mocap_frame_rate"
        original_rate = float(np.asarray(motion[rate_key]).reshape(()))
        gender = _scalar_text(motion, "gender", "neutral").lower()
        source_betas = np.asarray(motion["betas"], dtype=np.float32).reshape(-1) if "betas" in motion else np.zeros(10, dtype=np.float32)
        rehab_values = {
            key: np.asarray(motion[key]).reshape(()).item()
            for key in ("motion_type", "side", "target_angle", "duration", "trunk_compensation")
            if key in motion
        }

    if poses.ndim != 2 or poses.shape[1] < 66:
        raise ValueError(f"Expected poses [T, >=66], got {poses.shape}")
    if translations.shape != (len(poses), 3):
        raise ValueError(f"Expected trans [T, 3], got {translations.shape}")
    if len(poses) < 3 or original_rate <= 0:
        raise ValueError("Motion must have at least three frames and a positive frame rate")
    if gender not in ("male", "female", "neutral"):
        gender = "neutral"

    pose72 = np.zeros((len(poses), 72), dtype=np.float32)
    pose72[:, :66] = poses[:, :66]
    # AMASS body pose provides 22 rotations here; missing hand rotations stay neutral.
    betas = np.zeros(10, dtype=np.float32)
    count = min(10, len(source_betas))
    betas[:count] = source_betas[:count]

    model = load_smpl_model(model_cache, gender)
    pose_tensor = torch.from_numpy(pose72)
    translations_tensor = torch.from_numpy(translations)
    device = next(model.parameters()).device
    betas_tensor = torch.from_numpy(betas).to(device)
    joint_chunks = []
    with torch.inference_mode():
        for start in range(0, len(poses), SMPL_BATCH_SIZE):
            end = min(start + SMPL_BATCH_SIZE, len(poses))
            pose_batch = pose_tensor[start:end].to(device)
            translation_batch = translations_tensor[start:end].to(device)
            beta_batch = betas_tensor.unsqueeze(0).expand(end - start, -1)
            output = model(
                global_orient=pose_batch[:, :3],
                body_pose=pose_batch[:, 3:],
                betas=beta_batch,
                transl=translation_batch,
                return_verts=False,
            )
            joint_chunks.append(output.joints[:, :24].cpu())
    joints = torch.cat(joint_chunks, dim=0).numpy().astype(np.float32)
    local_rotations, global_rotations = calculate_global_rotations(pose72)
    rest_joints = _smpl_rest_joints(model, torch.from_numpy(betas).unsqueeze(0))

    sensor_positions = extract_sensor_positions(joints)
    sensor_orientations = global_rotations[:, SENSOR_JOINT_INDICES]
    target_positions = joints[:, TARGET_JOINT_INDICES]
    target_local_rotations = local_rotations[:, TARGET_JOINT_INDICES]

    sensor_positions_50hz = resample_vectors(sensor_positions, original_rate, TARGET_RATE)
    target_positions_50hz = resample_vectors(target_positions, original_rate, TARGET_RATE)
    all_joint_positions_50hz = resample_vectors(joints, original_rate, TARGET_RATE)
    target_frame_count = len(sensor_positions_50hz)
    sensor_orientations_50hz = resample_rotations(
        sensor_orientations, original_rate, TARGET_RATE, target_frame_count
    )
    target_rotations_50hz = resample_rotations(
        target_local_rotations, original_rate, TARGET_RATE, target_frame_count
    )
    all_local_rotations_50hz = resample_rotations(
        local_rotations, original_rate, TARGET_RATE, target_frame_count
    )
    all_global_rotations_50hz = resample_rotations(
        global_rotations, original_rate, TARGET_RATE, target_frame_count
    )

    if placement == "project":
        from capstone_imu.data.amass.resynth_sensors import sensor_offsets, sensor_positions as placed_positions
        offsets = sensor_offsets(rest_joints, placement)
        sensor_positions_50hz = placed_positions(all_joint_positions_50hz, all_global_rotations_50hz, offsets).astype(np.float32)
        placement_metadata = {
            "sensor_offsets_body": offsets.astype(np.float32),
            "sensor_locations": np.array(["left_upper_arm_outer", "left_forearm_outer", "left_wrist_outer",
                                          "right_upper_arm_outer", "right_forearm_outer", "right_wrist_outer",
                                          "front_abdomen", "front_chest"]),
        }
    elif placement != "original":
        raise ValueError(f"Unsupported placement: {placement}")
    else:
        placement_metadata = {}

    accelerometer, gyroscope, imu_data = calculate_virtual_imu(
        sensor_positions_50hz, sensor_orientations_50hz, TARGET_RATE
    )
    timestamps = np.arange(target_frame_count, dtype=np.float32) / TARGET_RATE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        imu_data=imu_data,
        accelerometer=accelerometer,
        gyroscope=gyroscope,
        sensor_orientations=sensor_orientations_50hz,
        sensor_positions=sensor_positions_50hz,
        target_joint_positions=target_positions_50hz,
        target_joint_rotations=target_rotations_50hz,
        all_joint_positions=all_joint_positions_50hz,
        all_local_rotations=all_local_rotations_50hz,
        all_global_rotations=all_global_rotations_50hz,
        smpl_rest_joints=rest_joints,
        betas=betas,
        timestamps=timestamps,
        sensor_names=SENSOR_NAMES,
        target_joint_names=TARGET_JOINT_NAMES,
        all_joint_names=JOINT_NAMES,
        rotation_joint_names=JOINT_NAMES,
        frame_rate=np.array(TARGET_RATE),
        source_file=np.array(str(motion_path)),
        source_group=np.array(source_group or motion_path.parent.name),
        gender=np.array(gender),
        sensor_placement=np.array(placement),
        **placement_metadata,
        **rehab_values,
    )
    return target_frame_count


class AMASSVirtualDatasetBuilder:
    """Convert AMASS motions while reusing loaded SMPL models by gender."""

    def __init__(self, output_dir: Path, placement: str = "original") -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._model_cache: dict = {}
        self.placement = placement

    def build_motion(self, motion_path: Path, output_name: str, source_group: str) -> tuple[Path, int]:
        output_path = self.output_dir / output_name
        frame_count = process_motion(motion_path, output_path, self._model_cache, source_group, self.placement)
        return output_path, frame_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amass-root", type=Path, default=Path("data/raw/AMASS"))
    parser.add_argument("--candidate-csv", type=Path, default=Path("outputs/amass_upper_body_candidates.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/amass_dataset_v1"))
    parser.add_argument("--limit", type=int, default=None, help="Optional motion-file limit for a small run")
    parser.add_argument("--placement", choices=("original", "project"), default="original")
    parser.add_argument("--include-all", action="store_true", help="Use all valid candidates, not only recommended ones")
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--boundary-trim", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.amass_root.exists():
        raise SystemExit(f"AMASS folder not found: {args.amass_root}. Place licensed *_poses.npz files under this folder.")
    if not args.candidate_csv.exists():
        raise SystemExit(
            f"Candidate list not found: {args.candidate_csv}. Run "
            "python -m capstone_imu.data.amass.select_upper_body first."
        )
    if args.window_seconds <= 0 or args.boundary_trim < 0:
        raise SystemExit("window-seconds must be positive and boundary-trim must be non-negative")

    with args.candidate_csv.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    candidates = [
        row for row in rows
        if row.get("recommended", "").strip().lower() == "true" or args.include_all
    ]
    if args.limit is not None:
        candidates = candidates[:args.limit]
    if not candidates:
        raise SystemExit("No eligible AMASS candidates; inspect the root, filters, and candidate CSV.")

    print(f"SMPL forward kinematics device: {SMPL_DEVICE}; batch size: {SMPL_BATCH_SIZE}")
    builder = AMASSVirtualDatasetBuilder(args.output_dir, args.placement)
    index_rows = []
    total_frames = 0
    total_windows = 0
    window_size = int(round(args.window_seconds * TARGET_RATE))
    for index, row in enumerate(candidates, start=1):
        relative = Path(row["file"])
        motion_path = args.amass_root / relative
        output_name = f"amass_{index:05d}_imu.npz"
        output_path = args.output_dir / output_name
        status, error_message, frame_count = "success", "", 0
        try:
            source_group = row.get("source_group", "").strip() or relative.parent.as_posix()
            output_path, frame_count = builder.build_motion(motion_path, output_name, source_group)
            usable_frames = max(0, frame_count - 2 * args.boundary_trim)
            windows = max(0, (usable_frames - window_size) // window_size + 1)
            total_frames += frame_count
            total_windows += windows
            print(f"[{index}/{len(candidates)}] {relative} -> {output_path.name}: {frame_count} frames, {windows} unique windows")
        except Exception as error:  # continue while recording invalid or incompatible source files
            status, error_message = "failed", str(error)
            if output_path.exists():
                output_path.unlink()
            print(f"[{index}/{len(candidates)}] failed: {relative}: {error}")
        index_rows.append({
            "dataset_file": output_name,
            "source_file": str(relative),
            "source_group": row.get("source_group", "").strip() or relative.parent.as_posix(),
            "frame_count": frame_count,
            "frame_rate": TARGET_RATE,
            "duration_sec": round(frame_count / TARGET_RATE, 3),
            "unique_nonoverlap_windows": windows if status == "success" else 0,
            "status": status,
            "error": error_message,
        })

    index_path = args.output_dir / "dataset_index.csv"
    with index_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(index_rows[0]))
        writer.writeheader()
        writer.writerows(index_rows)
    success_count = sum(row["status"] == "success" for row in index_rows)
    print(f"\nSuccess: {success_count}/{len(index_rows)}")
    print(f"Motion duration: {total_frames / TARGET_RATE / 3600:.2f} hours")
    print(f"Unique non-overlap {args.window_seconds:g}s windows: {total_windows:,} / 10,000 target")
    if total_windows < 10000:
        print(f"Shortfall: {10000 - total_windows:,} windows ({(10000 - total_windows) * args.window_seconds / 3600:.2f} motion hours)")
    print(f"Output: {args.output_dir}; index: {index_path}")
    return 0 if success_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
