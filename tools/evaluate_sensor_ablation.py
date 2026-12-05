"""Measure dependence of the released 60 Hz model on each IMU group."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from tools.train_real_sessions_20261118 import read_windows, evaluate_windows
from capstone_imu.core.imu_smpl24 import load_model_checkpoint
from capstone_imu.real.multisession_prepare import MAPPING

GROUPS = {
    'all': (), 'no_chest': (8,), 'no_pelvis': (7,), 'no_trunk': (7, 8),
    'no_wrists': (1, 4), 'no_elbows': (2, 5), 'no_upper_arms': (3, 6),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('outputs/dataset_60hz/real'))
    parser.add_argument('--model', type=Path, default=Path('outputs/models/imu_fixed_demo_real42_60hz.pt'))
    parser.add_argument('--out', type=Path, default=Path('reports/imu_ablation_60hz'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cpu')
    model, ckpt = load_model_checkpoint(args.model, device)
    sessions = json.loads((args.data/'split.json').read_text())['test']
    tensors, records = read_windows(sessions, False, args.data, ckpt['frame_rate_hz'])
    raw, target, mask = tensors
    nodes = [MAPPING[name] for name in ckpt['sensor_names']]
    result = {}
    rows = []
    for name, omitted in GROUPS.items():
        features = raw.clone()
        for node in omitted:
            idx = nodes.index(node)
            channels = slice(12*idx, 12*(idx+1))
            features[..., channels] = ckpt['input_mean'][channels]
        batch = (features, target, mask)
        result[name] = evaluate_windows(model, ckpt, batch, device)
        for session in sessions:
            select = [i for i, record in enumerate(records) if record['session'] == session]
            scores = evaluate_windows(model, ckpt, tuple(t[select] for t in batch), device)
            rows.append(dict(condition=name, session=session, windows=len(select),
                             arm_direction=scores['arm_dir_deg'], elevation=scores['arm_elev_deg'],
                             elbow=scores['elbow_angle_deg']))
    args.out.mkdir(parents=True, exist_ok=True)
    payload = dict(model=str(args.model), sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                   sample_rate=ckpt['frame_rate_hz'], test_sessions=sessions, windows=len(records),
                   removed_node_ids=GROUPS, results=result)
    (args.out/'metrics.json').write_text(json.dumps(payload, indent=2)+'\n')
    with (args.out/'sessions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
