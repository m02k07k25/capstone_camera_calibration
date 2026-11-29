"""Rebuild fixed-demo virtual and real inputs at 60 Hz using the frozen splits."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from cache_realistic_virtual_imu import fit_normalizer, write_cache
from pilot_realistic_virtual_imu import replay_motion
from capstone_imu.core.imu_smpl24 import JOINT_PARENTS, matrix_to_rotation_6d
from capstone_imu.data.amass.build_dataset import resample_rotations
from capstone_imu.real import multisession_prepare as real
from capstone_imu.real.windowing import fragment_windows


RATE = 60


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def initialize(raw, templates, output, profiles, calibration):
    global RAW, TEMPLATES, OUTPUT, PROFILES, CALIBRATION
    RAW, TEMPLATES, OUTPUT = raw, templates, output
    PROFILES, CALIBRATION = profiles, calibration


def build_virtual(row):
    name = row['dataset_file']
    out = OUTPUT / name
    if out.exists():
        with np.load(out) as data:
            return json.loads(str(data['metadata']))
    with np.load(RAW / row['source_file']) as original:
        source_rate = float(original['mocap_framerate' if 'mocap_framerate' in original else 'mocap_frame_rate'])
        poses = original['poses'][:, :66].reshape(-1, 22, 3)
    count = int(np.floor((len(poses)-1) * RATE / source_rate)) + 1
    ratio = source_rate / RATE
    if ratio.is_integer():
        poses = poses[::int(ratio)]
    rotations = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    if not ratio.is_integer():
        rotations = resample_rotations(rotations, source_rate, RATE, count)
    local = np.broadcast_to(np.eye(3), (count, 24, 3, 3)).copy()
    local[:, :22] = rotations
    # Only static body geometry comes from the previous run. fix_demo_pose
    # holds the pelvis at one position, and supervision is pelvis-relative.
    with np.load(TEMPLATES / name) as data:
        geometry = {k:data[k] for k in ('smpl_rest_joints','sensor_offsets_body','sensor_joint_indices')}
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')
    rng = np.random.default_rng([42, seed])
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        motion = Path(scratch) / name
        np.savez(motion, **geometry, frame_rate=RATE, all_local_rotations=local,
                 all_joint_positions=np.zeros((count, 1, 3)))
        names = tuple(PROFILES)
        for idx in rng.permutation(len(names)):
            profile = names[idx]
            try:
                features, valid, local, positions, rest, _ = replay_motion(
                    motion, CALIBRATION, PROFILES[profile], rng, repeat_timing=True,
                    mount_jitter_deg=3., fixed_demo_pose=True, rate=RATE)
                break
            except ValueError as exc:
                if not str(exc).startswith('No sufficiently long quiet interval'):
                    raise
        else:
            raise RuntimeError(f'No suitable training timing profile for {name}')
        offsets = np.zeros_like(rest)
        offsets[1:] = rest[1:] - rest[list(JOINT_PARENTS[1:])]
        metadata = dict(file=name, source=row['source_file'], source_rate=source_rate,
                        group=row['source_group'], profile=profile, frame_rate=RATE, frames=count)
        temp = Path(scratch) / 'sequence.npz'
        np.savez(temp, features=features, valid=valid, rotations=matrix_to_rotation_6d(local).astype('f4'),
                 positions=(positions-positions[:, :1]).astype('f4'), offsets=offsets.astype('f4'),
                 frame_rate=RATE, metadata=json.dumps(metadata))
        temp.replace(out)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', required=True, type=Path)
    parser.add_argument('--amass', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=8, type=int)
    args = parser.parse_args()
    previous = args.previous.resolve()
    source_real = previous/'real_multisession_20261117'
    real.OUT = args.output.resolve()/'real'
    (real.OUT/'prepared').mkdir(parents=True, exist_ok=True)
    for name in ('streams','labels_camera','common_mount_calibration.json','split.json'):
        link = real.OUT/name
        if not link.exists():
            link.symlink_to(source_real/name)
    split = read_json(real.OUT/'split.json')
    cal = read_json(real.OUT/'common_mount_calibration.json')
    assert set(cal['fitted_on']) == set(split['train']) and not cal['heldout_camera_frames_used']
    sensors = cal['sensors']
    mounts = {k:np.array(v['R_bone_to_sensor']) for k,v in sensors.items()}
    ups = {k:np.array(v['reference_up_sensor']) for k,v in sensors.items()}
    real.SMPL_AXES.update(left_hand=(18,20), right_hand=(19,21))
    rows = [real.prepare_session(name, mounts, np.array(cal['R_world_from_camera']), ups, rate=RATE)
            for name in split['eligible']]
    write_json(real.OUT/'prepare_summary.json', dict(frame_rate=RATE, sessions=rows))
    print(f'Real: {len(rows)} sessions', flush=True)
    profiles = {}
    for name in split['train']:
        with np.load(real.OUT/'streams'/(name+'.npz')) as data:
            profiles[name] = {k:data[k] for k in data.files if k in ('duration_s','static_window')
                              or k.endswith(('_time','_acc','_gyro','_bias'))}
    templates = previous/'amass_project_backpelvis_forearm_all'
    with (previous/'amass_project_all'/'dataset_index.csv').open(encoding='utf-8-sig') as handle:
        motions = [r for r in csv.DictReader(handle) if r['status']=='success']
    virtual = args.output.resolve()/'virtual'
    sequences = virtual/'sequences'
    sequences.mkdir(parents=True,exist_ok=True)
    folds = read_json(previous/'virtual_fixed_demo_transfer_20261118'/'generation_config.json')['splits']
    write_json(virtual/'splits.json', folds)
    stats = {}
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(args.amass.resolve(),templates,sequences,profiles,cal)) as pool:
        for i, meta in enumerate(pool.map(build_virtual, motions),1):
            stats[meta['file']] = meta
            if i % 100 == 0 or i == len(motions):
                print(f'Virtual: {i}/{len(motions)}',flush=True)
    mean, std = fit_normalizer(sequences,folds['train'])
    counts = {}
    for fold, names in folds.items():
        records = []
        for name in names:
            with np.load(sequences/name) as data:
                valid = data['valid']
            valid[180:186] = False
            valid[-6:] = False
            for start,n in fragment_windows(valid,300,150 if fold=='train' else 300,60):
                records.append(dict(sequence_file=name, source_group=stats[name]['group'],
                                    start_frame=start, observed_frames=n))
        write_cache(virtual,fold,sequences,records,mean,std,window_size=300)
        write_json(virtual/(fold+'_windows.json'),records)
        counts[fold] = len(records)
        print(f'{fold}: {len(records)} windows',flush=True)
    write_json(virtual/'summary.json', dict(frame_rate=RATE, sequences=len(stats), windows=counts))


if __name__ == '__main__':
    main()
