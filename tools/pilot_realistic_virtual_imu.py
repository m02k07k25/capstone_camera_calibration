"""Replay AMASS through a measured training-session IMU sampling profile."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from capstone_imu.core.imu_smpl24 import JOINT_NAMES, JOINT_PARENTS
from capstone_imu.data.amass.build_dataset import calculate_virtual_imu
from capstone_imu.data.amass.resynth_sensors import sensor_positions
from capstone_imu.data.amass.select_upper_body import LOWER_BODY_JOINTS
from capstone_imu.real.imu_preprocess import MODEL_SENSORS, mahony
from capstone_imu.real.multisession_prepare import MAX_GAP, initial_bone_world, unit
from capstone_imu.real.pipeline import features_from
from capstone_imu.real.quality import (
    filter_valid_runs, find_initial_static, interpolation_coverage,
    latch_invalid_after_failure, relative_rotation_valid,
)
from capstone_imu.real.session import ACCEL_MG_PER_LSB, GRAVITY, GYRO_MDPS_PER_LSB, RAW_LIMIT
from capstone_imu.real.windowing import fragment_windows

VIRTUAL = WORK / 'outputs/virtual_robust_20261118'
REAL = WORK / 'outputs/real_multisession_20261117'
MOTIONS = WORK / 'outputs/amass_project_backpelvis_forearm_all'
RATE = 50
STATIC_FRAMES = 2 * RATE
PREFIX_FRAMES = 3 * RATE
REFERENCE_SENSORS = tuple(name.replace('_hand', '_forearm') for name in MODEL_SENSORS)
FIXED_LOCAL_JOINTS = LOWER_BODY_JOINTS + tuple(
    JOINT_NAMES.index(name) for name in ('left_wrist', 'right_wrist', 'left_hand', 'right_hand')
)


def align_initial_heading(local, root):
    """Rotate the source sequence into the initial N-pose heading about world up."""
    forward = local[0, 0, :2, 2]
    if np.linalg.norm(forward) > 1e-6:
        heading = np.arctan2(forward[1], forward[0])
    else:
        # A vertical forward vector leaves heading undefined; the horizontal
        # projection of the pelvis's left axis provides a consistent fallback.
        left = local[0, 0, :2, 0]
        heading = np.arctan2(left[1], left[0]) - np.pi/2
    # The known still pose in imu_preprocess.body_in_world faces +world X.
    rotation = Rotation.from_euler('z', -heading).as_matrix()
    aligned = local.copy()
    aligned[:, 0] = rotation @ local[:, 0]
    translation = root[0] + (root-root[0]) @ rotation.T
    return aligned, translation


def fix_demo_pose(local, root):
    """Keep the pelvis upright and stationary, and wrists neutral on their forearms."""
    fixed = local.copy()
    fixed[:, 0] = initial_bone_world('pelvis')
    fixed[:, FIXED_LOCAL_JOINTS] = np.eye(3)
    return fixed, np.broadcast_to(root[0], root.shape)


def prepend_attention_pose(local, root, rest, rate=RATE):
    prefix, static = 3 * rate, 2 * rate
    references = dict(zip((16, 18, 17, 19, 0, 9), (
        initial_bone_world(name) for name in ('left_upper_arm', 'left_forearm',
            'right_upper_arm', 'right_forearm', 'pelvis', 'chest'))))
    static_global, static_local = [], []
    for joint, parent in enumerate(JOINT_PARENTS):
        parent_rotation = np.eye(3) if parent < 0 else static_global[parent]
        rotation = references.get(joint, parent_rotation)
        static_global.append(rotation)
        static_local.append(parent_rotation.T @ rotation)

    blend = np.arange(prefix - static) / (prefix - static)
    blend = blend**2 * (3 - 2 * blend)
    delta = np.asarray(static_local).transpose(0, 2, 1) @ local[0]
    rotation_vectors = Rotation.from_matrix(delta).as_rotvec()
    transition = Rotation.from_rotvec((blend[:, None, None] * rotation_vectors).reshape(-1, 3)).as_matrix()
    transition = np.asarray(static_local) @ transition.reshape(-1, 24, 3, 3)
    still = np.repeat(np.asarray(static_local)[None], static, axis=0)
    local = np.concatenate((still, transition, local))
    positions = np.empty((len(local), 24, 3))
    rotations = np.empty_like(local)
    positions[:, 0] = np.concatenate((np.repeat(root[:1], prefix, axis=0), root))
    rotations[:, 0] = local[:, 0]
    for joint, parent in enumerate(JOINT_PARENTS[1:], start=1):
        rotations[:, joint] = rotations[:, parent] @ local[:, joint]
        positions[:, joint] = positions[:, parent] + rotations[:, parent] @ (rest[joint] - rest[parent])
    return local, positions, rotations


def observed_counts(signal, step):
    return np.clip(np.rint(signal / step), -32768, RAW_LIMIT).astype(np.int16)


def simulate_sensor(q, acc, gyro, mount, reference, prefix, rng, replay_period=None):
    reference_time = reference[prefix+'time']
    static_start, static_end = reference['static_window']
    still = (reference_time >= static_start) & (reference_time <= static_end)
    residual_acc = reference[prefix+'acc'][still].copy()
    residual_gyro = reference[prefix+'gyro'][still].copy()
    residual_acc -= np.median(residual_acc, axis=0)
    residual_gyro -= np.median(residual_gyro, axis=0)
    if replay_period is not None:
        reference_time = reference_time[(reference_time >= 0) & (reference_time < replay_period)]
        reference_time = (reference_time[None] + replay_period*np.arange(
            int(q[-1]//replay_period)+1)[:, None]).reshape(-1)
    t = reference_time[(reference_time >= q[0]) & (reference_time <= q[-1])]
    # Sample short blocks from observed quiet residuals to retain some temporal
    # correlation. Reuse the recorded time grid, including its packet gaps.
    block = min(16, len(residual_acc))
    starts = rng.integers(0, len(residual_acc)-block+1, size=(len(t)+block-1)//block)
    noise_indices = (starts[:, None]+np.arange(block)).reshape(-1)[:len(t)]
    a = np.stack([np.interp(t, q, axis) for axis in acc.T], axis=1) @ mount.T
    g = np.stack([np.interp(t, q, axis) for axis in gyro.T], axis=1) @ mount.T
    a += residual_acc[noise_indices]
    g += residual_gyro[noise_indices] + reference[prefix+'bias']
    acc_step = ACCEL_MG_PER_LSB[8] * 1e-3 * GRAVITY
    gyro_step = GYRO_MDPS_PER_LSB[1000] * 1e-3 * np.pi / 180
    a_raw, g_raw = observed_counts(a, acc_step), observed_counts(g, gyro_step)
    return t, a_raw, g_raw, a_raw*acc_step, g_raw*gyro_step


def recover_sensor(q, stream, interval, mounting, name, rate=RATE):
    t, a_raw, g_raw, acc, gyro = stream
    still = (t >= interval[0]) & (t <= interval[1])
    bias = np.median(gyro[still], axis=0)
    orientation, bias_history = mahony(t, gyro, acc, bias0=bias,
        init_seconds=min(.5, (interval[1]-interval[0])*.8))
    initial = Rotation.from_matrix(orientation[still]).mean().as_matrix()
    mount = np.asarray(mounting['R_bone_to_sensor'])
    up = unit(acc[still].mean(axis=0))
    tilt = Rotation.align_vectors([up], [mounting['reference_up_sensor']])[0].as_matrix()
    mount = tilt @ mount
    valid = interpolation_coverage(t, q, MAX_GAP)
    saturation = (np.abs(a_raw.astype(np.int32)) >= RAW_LIMIT).any(axis=1)
    saturation |= (np.abs(g_raw.astype(np.int32)) >= RAW_LIMIT).any(axis=1)
    for bad_time in t[saturation]:
        valid &= np.abs(q-bad_time) > .04
    physical = []
    for signal in (acc, gyro-bias_history):
        interpolated = np.stack([np.interp(q, t, axis) for axis in signal.T], axis=1)
        physical.append(filter_valid_runs(interpolated @ mount, valid, fs=rate))
    relative = Slerp(t, Rotation.from_matrix(initial.T @ orientation))(np.clip(q, t[0], t[-1])).as_matrix()
    recovered = initial_bone_world(name) @ mount.T @ relative @ mount
    return np.concatenate(physical, axis=1), recovered, valid


def replay_motion(path, calibration, reference, rng, frame_count=None, *, repeat_timing=False,
                  mount_jitter_deg=0., match_initial_heading=True, fixed_demo_pose=False, rate=RATE):
    indices = calibration['sensor_joint_indices']
    with np.load(path, allow_pickle=False) as motion:
        if int(motion['frame_rate']) != rate or list(motion['sensor_joint_indices']) != indices:
            raise ValueError(f'{path}: unexpected virtual sensor layout or frame rate')
        rest = motion['smpl_rest_joints'].reshape(24, 3)
        local = motion['all_local_rotations'][:frame_count]
        root = motion['all_joint_positions'][:frame_count, 0]
        if fixed_demo_pose:
            local, root = fix_demo_pose(local, root)
        elif match_initial_heading:
            local, root = align_initial_heading(local, root)
        local, positions, rotations = prepend_attention_pose(local, root, rest, rate)
        sensor_pos = sensor_positions(positions, rotations, motion['sensor_offsets_body'], indices)
    clean_rotation = rotations[:, indices]
    clean_acc, clean_gyro, clean_imu = calculate_virtual_imu(sensor_pos, clean_rotation, rate)
    q = np.arange(len(local)) / rate
    capture_period = float(reference['duration_s']) if repeat_timing else None
    streams = []
    for index, name in enumerate(MODEL_SENSORS):
        sensor = calibration['sensors'][name]
        mount = np.asarray(sensor['R_bone_to_sensor'])
        if mount_jitter_deg:
            axis = unit(rng.normal(size=3))
            mount = Rotation.from_rotvec(axis*np.radians(rng.uniform(0, mount_jitter_deg))).as_matrix() @ mount
        streams.append(simulate_sensor(q, clean_acc[:, index], clean_gyro[:, index], mount,
            reference, f"n{sensor['node']}_", rng, capture_period))
    interval = find_initial_static([(t, gyro) for t, _, _, _, gyro in streams])
    recovered = [recover_sensor(q, stream, interval, calibration['sensors'][name], reference_sensor, rate)
                 for stream, name, reference_sensor in zip(streams, MODEL_SENSORS, REFERENCE_SENSORS)]
    imu, orientation, coverage = (np.stack(values, axis=1) for values in zip(*recovered))
    torso_valid, _ = relative_rotation_valid(orientation[:, 6], orientation[:, 7], 120.)
    coverage[:, 6] &= ~latch_invalid_after_failure(torso_valid, round(.3*rate))
    valid = coverage.all(axis=1) & (q >= 3.)
    features = features_from(imu, orientation)
    if not np.isfinite(features).all():
        raise ValueError(f'{path}: recovered features are not finite')
    return features, valid, local, positions, rest, (q, coverage, interval, streams, clean_imu, clean_rotation, orientation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=15, choices=range(6, 51), metavar='6-50')
    pose = parser.add_mutually_exclusive_group()
    pose.add_argument('--fixed-demo-pose', action='store_true',
                      help='Fix the pelvis, legs, wrists and hands in the demo pose')
    pose.add_argument('--keep-original-heading', action='store_true',
                        help='Reproduce the original AMASS heading in the synthetic capture')
    args = parser.parse_args()
    source_split = json.loads((VIRTUAL/'frozen_split.json').read_text())['sequence_splits']['train']
    real_split = json.loads((REAL/'split.json').read_text())['train']
    calibration = json.loads((REAL/'common_mount_calibration.json').read_text())
    if not set(calibration['fitted_on']) <= set(real_split):
        raise ValueError('Calibration must come from training recordings')
    frame_count = args.seconds * RATE
    fingerprints = json.loads((VIRTUAL/'sequence_fingerprints.json').read_text())
    candidates = {row['file'] for row in fingerprints if row['frames'] >= frame_count}
    source = next(name for name in source_split if name in candidates)
    reference_name = real_split[0]
    with np.load(REAL/'streams'/f'{reference_name}.npz', allow_pickle=False) as reference:
        features, valid, local, positions, _, details = replay_motion(
            MOTIONS/source, calibration, reference, np.random.default_rng(42), frame_count,
            match_initial_heading=not args.keep_original_heading, fixed_demo_pose=args.fixed_demo_pose)
    q, coverage, interval, streams, clean_imu, clean_rotation, orientation = details
    windows = np.asarray(fragment_windows(valid, 250, 125, 50), dtype=int).reshape(-1, 2)
    if not len(windows):
        raise ValueError('No valid training fragments in this pilot')
    sensor_errors = Rotation.from_matrix((clean_rotation[valid].transpose(0, 1, 3, 2) @ orientation[valid]).reshape(-1, 3, 3))
    metadata = dict(amass_training_motion=source, real_training_timing_and_noise_session=reference_name,
        initial_heading='source' if args.keep_original_heading else 'aligned_to_initial_attention_pose',
        fixed_demo_pose=args.fixed_demo_pose,
        generated_motion_seconds=args.seconds, detected_static_s=interval, valid_motion_frames=int(valid.sum()),
        total_motion_frames=frame_count, high_gap_intervals=[int((np.diff(s[0])>MAX_GAP).sum()) for s in streams],
        mean_sensor_orientation_reconstruction_error_deg=np.degrees(sensor_errors.magnitude()).reshape(-1, 8).mean(0).tolist(),
        windows=len(windows), sensor_names=list(MODEL_SENSORS), sensor_joint_indices=calibration['sensor_joint_indices'],
        notes='Pilot uses measured timestamps, static noise and biases from one training recording. Mount offsets are nominal and movement-dependent strap slip is not modeled. Both input versions share the same AMASS targets.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = {f'sensor_{i}_{key}': value for i, (t, a, g, _, _) in enumerate(streams)
           for key, value in [('time_s', t), ('accel_counts', a), ('gyro_counts', g)]}
    np.savez_compressed(args.output, time_s=q, features=features, input_valid=coverage,
        valid_motion_frames=valid, windows=windows, all_local_rotations=local.astype(np.float32),
        all_joint_positions=positions.astype(np.float32), ideal_features=features_from(clean_imu,clean_rotation),
        meta=json.dumps(metadata), **raw)
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
