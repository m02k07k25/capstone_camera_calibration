"""Build disjoint AMASS caches using measured IMU profiles from real training sessions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from pilot_realistic_virtual_imu import MOTIONS, PREFIX_FRAMES, REAL, VIRTUAL, replay_motion
from capstone_imu.core.imu_smpl24 import JOINT_PARENTS, matrix_to_rotation_6d
from capstone_imu.real.windowing import fragment_windows


CALIBRATION = None
PROFILES = None


def init_worker(calibration, profiles):
    global CALIBRATION, PROFILES
    CALIBRATION, PROFILES = calibration, profiles


def stage_motion(task):
    name, output, match_initial_heading, fixed_demo_pose = task
    path = output/name
    if path.exists():
        with np.load(path, allow_pickle=False) as staged:
            return json.loads(str(staged['metadata']))
    sequence_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'little')
    rng = np.random.default_rng([42, sequence_seed])
    # The actual quiet detector can reject a timing profile with little common
    # coverage at onset. Try another training profile for this simulation.
    profile_ids = tuple(PROFILES)
    for index in rng.permutation(len(profile_ids)):
        profile = profile_ids[index]
        try:
            x, valid, local, positions, rest, _ = replay_motion(
                MOTIONS/name, CALIBRATION, PROFILES[profile], rng,
                repeat_timing=True, mount_jitter_deg=3.,
                match_initial_heading=match_initial_heading, fixed_demo_pose=fixed_demo_pose,
            )
            break
        except ValueError as error:
            if not str(error).startswith('No sufficiently long quiet interval'):
                raise
    else:
        raise RuntimeError(f'{name}: every training sampling profile failed initial static detection')
    indices = [i for i, parent in enumerate(JOINT_PARENTS) if parent >= 0]
    offsets = np.zeros_like(rest)
    offsets[indices] = rest[indices] - rest[[JOINT_PARENTS[i] for i in indices]]
    metadata = dict(file=name, profile=profile, usable_frames=int(valid.sum()), frames=len(valid)-PREFIX_FRAMES)
    temp = path.with_suffix('.tmp.npz')
    np.savez(temp, features=x, valid=valid, rotations=matrix_to_rotation_6d(local).astype(np.float32),
             positions=(positions-positions[:, :1]).astype(np.float32), offsets=offsets.astype(np.float32),
             metadata=json.dumps(metadata))
    temp.replace(path)
    return metadata


def window_records(staging, names, fingerprints, stride):
    rows = []
    for name in names:
        with np.load(staging/name, allow_pickle=False) as motion:
            valid = motion['valid']
        # Discard a tiny boundary region as in the ideal IMU dataset.
        valid[PREFIX_FRAMES:PREFIX_FRAMES+5] = False
        valid[-5:] = False
        rows.extend(dict(sequence_file=name, source_group=fingerprints[name]['group'], start_frame=start,
                         observed_frames=count) for start, count in fragment_windows(valid, 250, stride, 50))
    return rows


def fit_normalizer(staging, names):
    total = 0
    sums = np.zeros(96)
    squares = np.zeros(96)
    for name in names:
        with np.load(staging/name, allow_pickle=False) as data:
            x = data['features'][data['valid']].astype(np.float64)
        total += len(x)
        sums += x.sum(axis=0)
        squares += np.square(x).sum(axis=0)
    if not total:
        raise ValueError('No valid AMASS training frames')
    mean = sums / total
    std = np.sqrt(np.maximum(squares/total - mean**2, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def write_cache(output, fold, staging, records, mean, std, window_size=250):
    if not records:
        raise ValueError(f'No intact input fragments in {fold}')
    path = output/(fold+'.pt')
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        n = len(records)
        shapes = [(n, window_size, 96), (n, window_size, 24, 6), (n, window_size, 24, 3), (n, 24, 3), (n, window_size)]
        arrays = [np.memmap(Path(temporary)/str(i), mode='w+', dtype=np.bool_ if i==4 else np.float32,
                            shape=shape) for i, shape in enumerate(shapes)]
        x, rotations, positions, offsets, mask = arrays
        current = None
        for i, record in enumerate(records):
            if record['sequence_file'] != current:
                current = record['sequence_file']
                with np.load(staging/current, allow_pickle=False) as motion:
                    f, r, p, o = (motion[key] for key in ('features','rotations','positions','offsets'))
            start, count = record['start_frame'], record['observed_frames']
            stop = start+count
            x[i, :count] = (f[start:stop]-mean)/std
            x[i, count:] = x[i, count-1]
            rotations[i, :count], positions[i, :count] = r[start:stop], p[start:stop]
            rotations[i, count:], positions[i, count:] = r[stop-1], p[stop-1]
            offsets[i] = o
            mask[i, :count], mask[i, count:] = True, False
        temp = path.with_suffix('.tmp')
        torch.save(dict(tensors=tuple(torch.from_numpy(array) for array in arrays), records=records,
                        input_mean=torch.from_numpy(mean), input_std=torch.from_numpy(std)), temp)
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--smoke-sequences', type=int)
    parser.add_argument('--include-test', action='store_true', help='Build a held-out test cache')
    pose = parser.add_mutually_exclusive_group()
    pose.add_argument('--fixed-demo-pose', action='store_true',
                      help='Fix the pelvis, legs, wrists and hands in the demo pose')
    pose.add_argument('--keep-original-heading', action='store_true',
                        help='Reproduce the original AMASS heading in the synthetic capture')
    args = parser.parse_args()
    output = args.output.resolve()
    staging = output/'sequences'
    staging.mkdir(parents=True, exist_ok=True)
    plan = json.loads((VIRTUAL/'frozen_split.json').read_text())['sequence_splits']
    fingerprints = {row['file']:row for row in json.loads((VIRTUAL/'sequence_fingerprints.json').read_text())}
    folds = ('train', 'validation', 'test') if args.include_test else ('train', 'validation')
    splits = {fold:plan[fold][:args.smoke_sequences] for fold in folds}
    seen_groups = set()
    for fold, names in splits.items():
        groups = {fingerprints[name]['group'] for name in names}
        if groups & seen_groups:
            raise ValueError(f'AMASS {fold} groups overlap another split')
        seen_groups.update(groups)
    real_train = json.loads((REAL/'split.json').read_text())['train']
    calibration_path = REAL/'common_mount_calibration.json'
    calibration = json.loads(calibration_path.read_text())
    if set(calibration['fitted_on']) != set(real_train) or calibration['heldout_camera_frames_used']:
        raise ValueError('Expected mount parameters fitted on real training sessions only')
    profiles = {}
    profile_hashes = {}
    for name in real_train:
        path = REAL/'streams'/f'{name}.npz'
        with np.load(path, allow_pickle=False) as data:
            profiles[name] = {k:data[k] for k in data.files if k in ('duration_s','static_window') or
                k.endswith(('_time','_acc','_gyro','_bias'))}
        profile_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = dict(splits=splits, training_profile_sha256=profile_hashes, seed=42, mount_jitter_max_deg=3.,
        initial_heading='source' if args.keep_original_heading else 'aligned_to_initial_attention_pose',
        fixed_demo_pose=args.fixed_demo_pose,
        calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        simulator_sha256=hashlib.sha256(Path(__file__).with_name('pilot_realistic_virtual_imu.py').read_bytes()).hexdigest(),
        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    provenance = output/'generation_config.json'
    if provenance.exists() and json.loads(provenance.read_text()) != config:
        raise ValueError('Generation settings changed; use a separate cache directory')
    provenance.write_text(json.dumps(config,indent=2)+'\n')
    tasks = [(name, staging, not args.keep_original_heading, args.fixed_demo_pose)
             for names in splits.values() for name in names]
    stats = {}
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(calibration, profiles)) as pool:
        for i, metadata in enumerate(pool.map(stage_motion,tasks,chunksize=2),1):
            stats[metadata['file']] = metadata
            if i <= 2 or i % 50 == 0 or i == len(tasks):
                print(f'Replayed {i}/{len(tasks)} motions',flush=True)
    mean,std = fit_normalizer(staging,splits['train'])
    summary = {}
    for fold,names in splits.items():
        records = window_records(staging,names,fingerprints,125 if fold=='train' else 250)
        write_cache(output,fold,staging,records,mean,std)
        kept = {r['sequence_file'] for r in records}
        summary[fold] = dict(available_sequences=len(names), sequences_with_windows=len(kept),
            groups_with_windows=len({r['source_group'] for r in records}), windows=len(records),
            usable_frames=sum(stats[name]['usable_frames'] for name in names),
            motion_frames=sum(stats[name]['frames'] for name in names),
            padded_windows=sum(r['observed_frames']<250 for r in records))
        print(f'{fold}: {summary[fold]}',flush=True)
    (output/'summary.json').write_text(json.dumps(dict(folds=summary, per_motion=list(stats.values()),
        train_only_normalization=True, synthetic_test_generated=args.include_test,
        policy='Only continuous observed spans of at least 1 s. Within a span, training windows start every 2.5 s; repeat-pad tail inputs and mask padding.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
