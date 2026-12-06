"""Freeze validation-only choices, then evaluate matched clean/perturbed held-out data."""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse
import hashlib
import json
import sys

import numpy as np
import torch

WORK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(WORK))
from capstone_imu.core.imu_smpl24 import (JOINT_NAMES,forward_kinematics,load_model_checkpoint,rotation_6d_to_matrix)
from capstone_imu.training.augment import RealismAugment
from capstone_imu.training.robust_tcn import load_cache,make_eval_loader,RescaledModel
from capstone_imu.training.trainer import rotation_angles

OUT=WORK/'outputs/virtual_robust_20261118'
BASE=WORK/'outputs/models/imu_smpl24_tcn_project_20261116_sgd_c128_overlap50_all_400ep.pt'
UPPER=(16,17,18,19,20,21)
SCENARIOS={'clean':{},'mount10':dict(rot_max_deg=10.),'wobble3':dict(wobble_max_deg=3.),
           'combined':dict(rot_max_deg=10.,wobble_max_deg=3.,noise_frac=.02,noise_lowpass=True),
           'motion_slip':dict(rot_max_deg=10.,wobble_max_deg=3.,tissue_gain=.1,noise_frac=.02,noise_lowpass=True)}


def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def faster_upper_rotation_frames(target):
    """Upper6 LOCAL target speed >0.5rad/s at50Hz; remaining is not called rest.

    Each window's first frame uses its next step's speed. This is a diagnostic
    stratum only: neither primary metrics nor model selection change.
    """
    if target.shape[1]<2:return torch.zeros(target.shape[:2],dtype=torch.bool,device=target.device)
    speed=rotation_angles(target[:,:-1,list(UPPER)],target[:,1:,list(UPPER)])*50.
    fast=speed.amax(-1)>.5
    return torch.cat((fast[:,:1],fast),dim=1)


def freeze_choices():
    path=OUT/'final_selection.json'
    if path.exists():return json.loads(path.read_text())
    conditions={}
    specifications=[('hand_assumption','cache','*_virtual_*_20261118.pt','baseline_validation.json'),
                    ('forearm_assumption','cache_forearm','*_virtual_*_20261118.pt','baseline_validation_forearm.json')]
    for name,cache_name,pattern,baseline_name in specifications:
        if not (OUT/cache_name/'test.pt').exists():continue
        baseline=json.loads((OUT/baseline_name).read_text())
        candidates=[dict(path=str(BASE),source_sha256=sha(BASE),state_key='model_state_dict',
            clean=baseline['clean']['upper_rotation_deg'],score=baseline['selection_score'],
            epoch=399,variant='original_400_epoch_baseline')]
        for source in sorted((WORK/'outputs/models').glob(pattern)):
            c=torch.load(source,map_location='cpu',weights_only=True)
            if Path(c.get('robust_training_config',{}).get('cache','')).name!=cache_name:continue
            if not c.get('completed_epochs'):continue
            common=dict(path=str(source),source_sha256=sha(source),completed_epochs=c['completed_epochs'],
                        training_complete=bool(c.get('training_complete')),variant=source.stem)
            best=c['training_history'][c['best_epoch']-1]
            candidates.append({**common,'state_key':'model_state_dict','clean':best['clean']['upper_rotation_deg'],
                               'score':c['best_selection_score'],'epoch':c['best_epoch']})
            clean=c['training_history'][c['best_clean_epoch']-1]
            candidates.append({**common,'state_key':'best_clean_model_state_dict','clean':c['best_clean_validation_deg'],
                               'score':clean['selection_score'],'epoch':c['best_clean_epoch']})
        conditions[name]=dict(cache_name=cache_name,candidates=candidates,
            best_clean=min(candidates,key=lambda x:x['clean']),best_robust=min(candidates,key=lambda x:x['score']),
            baseline=candidates[0])
    result=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),conditions=conditions,
        selection_uses='validation only, clean local upper6 angle or equal mean of clean and fixed combined stress',
        scenarios=SCENARIOS,test_peek_during_new_runs=False,
        caveat='The legacy test split was examined in earlier experiments; these runs keep it fixed but do not claim a new pristine benchmark.')
    save(path,result);return result


@torch.no_grad()
def evaluate_details(model,loader,records,mean,std,device,scenario):
    augmentation=RealismAugment(mean,std,seed=20261118,**SCENARIOS[scenario])
    rotation_sum=np.zeros(24);position_sum=np.zeros(24);frames=0;index=0;groups=defaultdict(lambda:[0.,0])
    strata={'faster_target_rotation':[0.,0],'remaining_frames':[0.,0]}
    model.eval()
    for x,r,p,o in loader:
        x,r,p,o=[v.to(device) for v in (x,r,p,o)]
        if augmentation.enabled:x,r,p=augmentation(x,r,p)
        predicted=rotation_6d_to_matrix(model(x));target=rotation_6d_to_matrix(r)
        err=torch.rad2deg(rotation_angles(predicted,target))
        pe=torch.linalg.vector_norm(forward_kinematics(predicted,o)-p,dim=-1)
        rotation_sum+=err.sum((0,1)).cpu().numpy();position_sum+=pe.sum((0,1)).cpu().numpy()
        frames+=err.shape[0]*err.shape[1]
        fast=faster_upper_rotation_frames(target);per_frame=err[...,list(UPPER)].mean(-1)
        for name,mask in (('faster_target_rotation',fast),('remaining_frames',~fast)):
            strata[name][0]+=float(per_frame[mask].sum());strata[name][1]+=int(mask.sum())
        window=err[...,list(UPPER)].mean((1,2)).cpu().numpy()
        for value in window:
            group=records[index]['source_group'];groups[group][0]+=float(value);groups[group][1]+=1;index+=1
    rotations=rotation_sum/frames;positions=position_sum/frames
    values=np.array(list(groups.values()),float);rng=np.random.default_rng(20261118)
    boot=values[rng.integers(0,len(values),size=(2000,len(values)))]
    ratio=boot[:,:,0].sum(1)/boot[:,:,1].sum(1)
    return dict(upper_rotation_deg=float(rotations[list(UPPER)].mean()),
        shoulder_elbow4_rotation_deg=float(rotations[[16,17,18,19]].mean()),
        wrist2_rotation_deg=float(rotations[[20,21]].mean()),
        upper_mpjpe_mm=float(positions[list(UPPER)].mean()*1000),all_rotation_deg=float(rotations.mean()),
        upper_cluster_bootstrap_95ci_deg=np.percentile(ratio,[2.5,97.5]).tolist(),
        per_joint_rotation_deg={name:float(value) for name,value in zip(JOINT_NAMES,rotations)},
        rotation_speed_strata=dict(definition='max local angular speed across upper6 targets >0.5rad/s at50Hz; first frame copies next-step class; diagnostic only',
            **{key:dict(frames=count,fraction=count/frames,upper_rotation_deg=total/count if count else None)
               for key,(total,count) in strata.items()}),
        frames=frames,source_groups=len(groups),group_window_error_sums=dict(groups))


def export_choice(choice,condition,criterion):
    source=Path(choice['path'])
    if sha(source)!=choice['source_sha256']:raise RuntimeError('Source changed after validation selection was frozen')
    c=torch.load(source,map_location='cpu',weights_only=True)
    keep=('input_mean','input_std','model_config','sensor_names','joint_names','window_size','frame_rate_hz',
          'source_group_splits','sequence_splits','boundary_trim','evaluation_window_stride')
    exported={k:c[k] for k in keep if k in c}
    exported.update(model_state_dict=c[choice['state_key']],selected_checkpoint=choice,
        selection_criterion=criterion,sensor_attachment_condition=condition,inference_only=True,
        neural_predictions_only=True,notes='No measured sensor orientation replaces an output rotation. Geometry-model relative rotations are derived from inputs only.')
    path=WORK/'outputs/models'/f'imu_smpl24_{condition}_{criterion}_20261118.pt'
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=True)
        if old['selected_checkpoint']!=choice:raise RuntimeError('Existing selected export differs')
    else:torch.save(exported,path)
    return path


def plots(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    for path in sorted((WORK/'outputs/models').glob('*_virtual_*_20261118.history.json')):
        rows=json.loads(path.read_text());label=path.name.split('_20261118')[0]
        if not rows:continue
        # A changed-objective/curriculum phase starts from an already trained
        # robust model. Native extensions already include their source history.
        offset=0
        checkpoint=path.with_name(path.name.replace('.history.json','.pt'))
        if checkpoint.exists():
            config=torch.load(checkpoint,map_location='cpu',weights_only=True).get('robust_training_config',{})
            base=Path(config.get('base',''))
            if not base.is_absolute():base=WORK/base
            if base.is_file():
                source=torch.load(base,map_location='cpu',weights_only=True)
                if source.get('robust_training_config'):
                    offset=int(source['completed_epochs'])
                    label+=' (after '+base.stem.split('_20261118')[0]+')'
        row=1 if '_forearm_' in path.name else 0
        for ax,scenario in zip(axes[row],('clean','perturbed')):
            ax.plot([offset+r['epoch'] for r in rows],[r[scenario]['upper_rotation_deg'] for r in rows],label=label)
    for row,condition,baseline_file in zip(axes,('손목 센서가 손과 함께 회전하는 가정','손목 센서가 전완과 함께 회전하는 가정'),('baseline_validation.json','baseline_validation_forearm.json')):
        baseline=json.loads((OUT/baseline_file).read_text())
        for ax,title,scenario in zip(row,('이상적인 센서 입력','부착 10° + 흔들림 3°'),('clean','perturbed')):
            ax.set_title(condition+'\n'+title,fontproperties=font);ax.set_xlabel('Additional training epoch');ax.set_ylabel('Upper6 mean local rotation error (deg)');ax.grid(alpha=.25)
            if ax.lines:
                ax.axhline(baseline[scenario]['upper_rotation_deg'],color='black',ls='--',lw=1,label='original 400-epoch model')
                ax.axhline(5.,color='green',ls=':',lw=1,label='5 deg target')
                ax.legend(fontsize=7)
            else:
                ax.text(.5,.5,'아직 학습 결과 없음',ha='center',va='center',transform=ax.transAxes,fontproperties=font)
                ax.set_axis_off()
    fig.savefig(OUT/'learning_curves.png',dpi=180);fig.savefig(OUT/'learning_curves.pdf');plt.close(fig)
    if report is None:return  # Validation-only progress preview; never opens held-out data.
    conditions=list(report['conditions']);fig,axes=plt.subplots(1,len(conditions),figsize=(7*len(conditions),4.5),squeeze=False,constrained_layout=True)
    for ax,name in zip(axes[0],conditions):
        data=report['conditions'][name]['models'];labels=list(data);x=np.arange(len(labels));w=.35
        ax.bar(x-w/2,[data[k]['clean']['upper_rotation_deg'] for k in labels],w,label='clean')
        ax.bar(x+w/2,[data[k]['combined']['upper_rotation_deg'] for k in labels],w,label='mount10+wobble3+noise')
        ax.set_xticks(x,labels);ax.set_title(name);ax.set_ylabel('Held-out upper6 local rotation MAE (deg)');ax.grid(axis='y',alpha=.25);ax.legend()
    fig.savefig(OUT/'test_comparison.png',dpi=180);fig.savefig(OUT/'test_comparison.pdf');plt.close(fig)


def finish_real_test(device):
    real=WORK/'outputs/real_multisession_20261117'
    pending_path=real/'real_training_results_pending_test.json'
    if not pending_path.exists():return None
    final_path=real/'real_training_results.json'
    if final_path.exists():return json.loads(final_path.read_text())
    pending=json.loads(pending_path.read_text());split=json.loads((real/'split.json').read_text())
    for filename,key in (('prepare_summary.json','prepared_summary_sha256'),
                         ('common_mount_calibration.json','mount_calibration_sha256'),('split.json','split_sha256')):
        if sha(real/filename)!=pending[key]:raise RuntimeError('Real preprocessing/split changed after fitting; do not evaluate mismatched inputs')
    model_path=Path(pending['model']);base_path=Path(pending['base'])
    save(real/'real_final_selection.json',dict(model=str(model_path),model_sha256=sha(model_path),
        base=str(base_path),selected_epoch=pending['best_epoch'],criterion='held-out validation arm direction only',
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),test_loaded_after_selection=True))
    sys.path.insert(0,str(WORK/'tools'))
    from train_real_sessions_20261118 import read_windows,evaluate_windows
    tensors,records=read_windows(split['test'],False)
    model,c=load_model_checkpoint(model_path,device);baseline,_=load_model_checkpoint(base_path,device)
    fine=evaluate_windows(model,c,tensors,device);zero=evaluate_windows(baseline,c,tensors,device)
    result={**pending,'test_evaluation_deferred':False,'test_windows':len(records),
            'zero_shot_test':zero,'fine_tuned_test':fine,
            'caveat':'Same wearer/mounts, disjoint sessions. COCO bone directions and elbow angles are not full SMPL local-rotation geodesic metrics.'}
    save(final_path,result);save(real/'test_windows.json',records)
    print(json.dumps(dict(real_zero_shot_test=zero,real_fine_tuned_test=fine)),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cuda');args=parser.parse_args()
    device=torch.device(args.device);selection=freeze_choices()
    report=dict(selection=selection,conditions={},leakage_audit=str(OUT/'leakage_audit.json'))
    for name,condition in selection['conditions'].items():
        dataset,payload=load_cache(OUT/condition['cache_name'],'test')
        loader=make_eval_loader(dataset);mean,std=payload['input_mean'],payload['input_std']
        choices={'baseline':condition['baseline'],'best_clean':condition['best_clean'],'best_robust':condition['best_robust']}
        data={};exports={};parameters={}
        for label,choice in choices.items():
            path=Path(choice['path']) if label=='baseline' else export_choice(choice,name,label)
            model,c=load_model_checkpoint(path,device);parameters[label]=sum(p.numel() for p in model.parameters())
            adapter=RescaledModel(model,mean,std,c['input_mean'],c['input_std'],device)
            data[label]={}
            for scenario in SCENARIOS:
                data[label][scenario]=evaluate_details(adapter,loader,payload['records'],mean,std,device,scenario)
                print(json.dumps(dict(condition=name,model=label,scenario=scenario,
                    upper_rotation_deg=data[label][scenario]['upper_rotation_deg'])),flush=True)
            exports[label]=str(path)
        report['conditions'][name]=dict(models=data,exports=exports,parameters=parameters,
            test_windows=len(dataset),sensor_input_condition=name)
        save(OUT/'final_test_results.json',report)
    report['real_finetune']=finish_real_test(device)
    if report['real_finetune']:
        from plot_real_training_20261118 import plot_real_training
        plot_real_training(Path(report['real_finetune']['model']))
    plots(report)
    save(OUT/'final_test_results.json',report)
    print('Frozen final comparisons and figures saved',flush=True)


if __name__=='__main__':main()
