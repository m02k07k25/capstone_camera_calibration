"""Matched-budget real-data adaptation with fixed sensor masks applied to all splits."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from capstone_imu.core.imu_smpl24 import forward_kinematics, load_model_checkpoint, rotation_6d_to_matrix
from capstone_imu.real.evaluate import TEMPLATE_OFFSETS
from capstone_imu.real.finetune import BONE_WEIGHTS, predicted_bone_vectors
from capstone_imu.real.multisession_prepare import MAPPING
from tools.evaluate_sensor_ablation import GROUPS
from tools.train_real_sessions_20261118 import evaluate_windows, read_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('outputs/train_60hz_20261129/virtual.pt'))
    parser.add_argument('--data', type=Path, default=Path('outputs/dataset_60hz/real'))
    parser.add_argument('--output', type=Path, default=Path('reports/imu_ablation_60hz/adapted.json'))
    parser.add_argument('--epochs', type=int, default=80)
    args = parser.parse_args()
    device = torch.device('cuda')
    base, checkpoint = load_model_checkpoint(args.base, device)
    split = json.loads((args.data/'split.json').read_text())
    folds = {}
    for fold in ('train', 'validation', 'test'):
        tensors, _ = read_windows(split[fold], fold=='train', args.data, 60)
        folds[fold] = tensors
    mean, std = (checkpoint[key].to(device) for key in ('input_mean', 'input_std'))
    offsets, weights = TEMPLATE_OFFSETS.to(device), BONE_WEIGHTS.to(device)
    nodes = [MAPPING[name] for name in checkpoint['sensor_names']]
    results = {}
    for name, omitted in GROUPS.items():
        torch.manual_seed(42)
        model = deepcopy(base)
        keep = torch.tensor([node not in omitted for node in nodes], device=device).repeat_interleave(12)
        # Zero normalized channels before both the temporal and geometry branches.
        model.register_forward_pre_hook(lambda module, inputs: (inputs[0] * keep,))
        optimizer = torch.optim.SGD(model.parameters(), lr=.001, momentum=.9, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(*(t.to(device) for t in folds['train'])), batch_size=32,
                            generator=torch.Generator().manual_seed(42), shuffle=True)
        best = evaluate_windows(model, checkpoint, folds['validation'], device)['arm_dir_deg']
        state, selected = deepcopy(model.state_dict()), 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for raw, target, mask in loader:
                optimizer.zero_grad(set_to_none=True)
                rotations = rotation_6d_to_matrix(model((raw-mean)/std))
                pred = predicted_bone_vectors(forward_kinematics(rotations, offsets))
                loss = ((1-(pred*target).sum(-1))*mask*weights).sum()/(mask*weights).sum().clamp_min(1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            score = evaluate_windows(model, checkpoint, folds['validation'], device)['arm_dir_deg']
            if score < best:
                state, selected, best = deepcopy(model.state_dict()), epoch, score
        model.load_state_dict(state)
        results[name] = dict(best_epoch=selected, validation_deg=best,
                             test=evaluate_windows(model, checkpoint, folds['test'], device))
        print(name, selected, results[name]['test']['arm_dir_deg'], flush=True)
    payload = dict(base=str(args.base), base_sha256=hashlib.sha256(args.base.read_bytes()).hexdigest(),
                   epochs=args.epochs, seed=42, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2)+'\n')


if __name__ == '__main__':
    main()
