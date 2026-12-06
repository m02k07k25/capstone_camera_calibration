"""Compare the two virtual-to-real pipelines on identical real test windows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from plot_real_training_20261118 import plot_real_training
from train_real_sessions_20261118 import read_windows

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from capstone_imu.core.imu_smpl24 import load_model_checkpoint, rotation_6d_to_matrix
from capstone_imu.training.robust_tcn import RescaledModel, load_cache, make_eval_loader
from capstone_imu.training.trainer import evaluate

PREVIOUS = WORK/'outputs/real_multisession_20261117'
METRICS = ('arm_dir_deg','arm_elev_deg','elbow_angle_deg')


def read(path):
    return json.loads(path.read_text())


def compare_virtual_test(run, checkpoints, device):
    dataset, payload = load_cache(run, 'test')
    loader = make_eval_loader(dataset)
    comparisons = {}
    for name, path in checkpoints.items():
        model, checkpoint = load_model_checkpoint(path, device)
        if not checkpoint['training_complete']:
            raise ValueError(f'Incomplete virtual model: {path}')
        model = RescaledModel(model, payload['input_mean'], payload['input_std'],
                              checkpoint['input_mean'], checkpoint['input_std'], device)
        metrics = evaluate(model, loader, device, arm_direction=True, per_joint_rotation=True)
        per_joint = metrics['per_joint_rotation_deg']
        for joint in ('shoulder', 'elbow', 'wrist'):
            metrics[f'{joint}_rotation_deg'] = sum(per_joint[f'{side}_{joint}'] for side in ('left', 'right')) / 2
        metrics['shoulder_elbow_rotation_deg'] = (metrics['shoulder_rotation_deg'] + metrics['elbow_rotation_deg']) / 2
        comparisons[name] = metrics
    return dict(windows=len(dataset), valid_frames=int(dataset.tensors[-1].sum()),
                fixed_demo_pose=read(run/'generation_config.json')['fixed_demo_pose'],
                metrics=comparisons)


@torch.no_grad()
def compare_real_wrist_predictions(run, test_sessions, checkpoints, device):
    (inputs, _, _), records = read_windows(test_sessions, False)
    if records != read(run/'test_windows.json'):
        raise ValueError('Wrist diagnostics must use the original real test windows')
    valid = torch.arange(inputs.shape[1])[None] < torch.tensor([r['observed_frames'] for r in records])[:, None]
    results = {}
    for name, path in checkpoints.items():
        model, checkpoint = load_model_checkpoint(path, device)
        model.eval()
        mean, std = (checkpoint[key].to(device) for key in ('input_mean', 'input_std'))
        pieces = []
        for x, mask in zip(inputs.split(32), valid.split(32)):
            rotations = rotation_6d_to_matrix(model((x.to(device)-mean)/std)[..., 20:22, :])
            cosine = ((rotations.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
            pieces.append(torch.rad2deg(cosine.acos())[mask.to(device)].cpu().flatten())
        angles = torch.cat(pieces)
        results[name] = dict(mean_deg=angles.mean().item(), p95_deg=angles.quantile(.95).item())
    return dict(metric='Predicted wrist rotation relative to neutral, not an error against measured wrists.',
                test_frames=int(valid.sum()), metrics=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--previous-dir', type=Path, default=PREVIOUS)
    parser.add_argument('--virtual-test-device', help='Compare frozen synthetic models on the held-out replay cache')
    args = parser.parse_args()
    run = args.experiment.resolve()
    previous = read(args.previous_dir/'real_training_results.json')
    current = read(run/'real_training_results.json')
    if read(args.previous_dir/'test_windows.json') != read(run/'test_windows.json'):
        raise ValueError('The two runs did not evaluate identical real test windows')
    comparisons = {}
    for stage in ('zero_shot_test','fine_tuned_test'):
        old, new = previous[stage], current[stage]
        if old['valid_arm_frame_counts'] != new['valid_arm_frame_counts']:
            raise ValueError(f'{stage}: test labels or masks changed')
        comparisons[stage] = {key:dict(previous=old[key], replay=new[key], change=new[key]-old[key]) for key in METRICS}
    synthetic = (WORK/current['base']).resolve()
    real_model = (WORK/current['model']).resolve()
    virtual_cp = torch.load(synthetic,map_location='cpu',weights_only=True)
    real_cp = torch.load(real_model,map_location='cpu',weights_only=True)
    split = read(PREVIOUS/'split.json')
    if not virtual_cp['training_complete'] or not real_cp['training_complete']:
        raise ValueError('Expected completed training stages')
    assert all(real_cp['real_finetune'][f'{fold}_sessions']==split[fold] for fold in ('train','validation','test'))
    assert (WORK/real_cp['real_finetune']['base']).resolve()==synthetic
    assert current['best_epoch']==real_cp['best_epoch']
    for name,digest in real_cp['preprocessing_sha256'].items():
        assert hashlib.sha256((PREVIOUS/name).read_bytes()).hexdigest()==digest
    report = dict(real_test_windows=current['test_windows'],real_test_sessions=len(split['test']),
        paired_real_metrics=comparisons, previous_fine_tune_epochs=previous['epochs'], fine_tune_epochs=current['epochs'],
        best_fine_tune_epoch=current['best_epoch'], virtual_epochs=virtual_cp['completed_epochs'],
        best_virtual_epoch=virtual_cp['best_epoch'], models={'virtual':str(synthetic),'real':str(real_model)},
        model_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in [('virtual',synthetic),('real',real_model)]},
        virtual_data=read(run/'summary.json')['folds'],
        previous_results_dir=str(args.previous_dir.resolve()),
        note='Paired comparison of completed pipelines on the reused test split. It does not attribute the difference to a single change.')
    if args.virtual_test_device:
        device = torch.device(args.virtual_test_device)
        report['paired_virtual_test'] = compare_virtual_test(
            run, {'previous': (WORK/previous['base']).resolve(), 'current': synthetic}, device,
        )
        report['real_wrist_predictions'] = compare_real_wrist_predictions(
            run, split['test'], {'previous': (WORK/previous['model']).resolve(), 'current': real_model}, device,
        )
    (run/'transfer_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    rows = virtual_cp['training_history']
    epochs = [row['epoch'] for row in rows]
    fig, axes = plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    axes[0].plot(epochs,[row['train_loss'] for row in rows]); axes[0].set_ylabel('Training loss')
    for condition,label in [('clean','Replayed IMUs'),('perturbed','Replay + perturbation')]:
        axes[1].plot(epochs,[row[condition]['arm_direction_deg'] for row in rows],label=label)
    axes[1].axvline(virtual_cp['best_epoch'],color='gray',ls=':',label='Selected epoch')
    axes[1].set_ylabel('Validation arm direction error (deg)'); axes[1].legend()
    for ax in axes:
        ax.set_xlabel('Virtual pretraining epoch'); ax.grid(alpha=.25)
    fig.savefig(run/'virtual_learning_curves.png',dpi=165)
    plt.close(fig)
    plot_real_training(real_model,output_dir=run)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
