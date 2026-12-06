"""Fine-tune a neural TCN on the session-disjoint, gap-masked 42-recording dataset."""
from pathlib import Path
from copy import deepcopy
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset

WORK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(WORK))
from capstone_imu.core.imu_smpl24 import (forward_kinematics,load_model_checkpoint,rotation_6d_to_matrix)
from capstone_imu.real.evaluate import TEMPLATE_OFFSETS
from capstone_imu.real.finetune import (BONE_WEIGHTS,UNLABELLED_JOINTS,make_targets,predicted_bone_vectors,
                                       rotate_features,yaw_matrix)
from capstone_imu.real.quality import valid_window_starts
from capstone_imu.real.windowing import fragment_windows,pad_fragment
from capstone_imu.training.augment import RealismAugment
from capstone_imu.training.trainer import MixedBatchSampler,_atomic_save_checkpoint,_cpu_state_dict

OUT=WORK/'outputs/real_multisession_20261117'


def read_windows(names,overlap,data_dir=None,frame_rate=50):
    if data_dir is None:data_dir=OUT
    window=5*frame_rate
    xs,ys,ms,records=[],[],[],[]
    for name in names:
        with np.load(data_dir/'prepared'/f'{name}.npz') as d:
            if 'time_s' in d and not np.isclose(np.median(np.diff(d['time_s'])),1/frame_rate,rtol=.01):
                raise ValueError(f'{name} sample rate differs from model input')
            targets,masks=make_targets(d['label_points'],d['label_valid'])
            fragments=fragment_windows(d['segment_id']>=0,window,window//2 if overlap else window,frame_rate)
            for start,length in fragments:
                sl=slice(start,start+length)
                if masks[sl,:4].mean()<.5:continue
                x,y,m=pad_fragment(d['features'][sl],targets[sl],masks[sl],window)
                xs.append(x);ys.append(y);ms.append(m)
                records.append(dict(session=name,start_frame=int(start),observed_frames=int(length)))
    if not xs:raise RuntimeError('No usable 5s windows after input/label quality masks')
    return tuple(torch.from_numpy(np.stack(a).astype(np.float32)) for a in (xs,ys,ms)),records


@torch.no_grad()
def evaluate_windows(model,checkpoint,tensors,device):
    loader=DataLoader(TensorDataset(*tensors),batch_size=32,shuffle=False)
    sums=np.zeros(7);counts=np.zeros(7);elev_sums=np.zeros(4);elbow_sums=np.zeros(2);elbow_counts=np.zeros(2)
    mean,std=checkpoint['input_mean'].to(device),checkpoint['input_std'].to(device)
    model.eval()
    for raw,target,mask in loader:
        raw,target,mask=[x.to(device) for x in (raw,target,mask)]
        local=rotation_6d_to_matrix(model((raw-mean)/std))
        pred=predicted_bone_vectors(forward_kinematics(local,TEMPLATE_OFFSETS.to(device)))
        error=torch.rad2deg(torch.acos((pred*target).sum(-1).clamp(-1,1)))
        sums+=(error*mask).sum((0,1)).cpu().numpy();counts+=mask.sum((0,1)).cpu().numpy()
        pe=torch.acos((-pred[...,:4,2]).clamp(-1,1));te=torch.acos((-target[...,:4,2]).clamp(-1,1))
        elev_sums+=(torch.rad2deg((pe-te).abs())*mask[...,:4]).sum((0,1)).cpu().numpy()
        for side,(a,b) in enumerate(((0,1),(2,3))):
            good=mask[...,a]*mask[...,b]
            p=torch.acos((pred[...,a,:]*pred[...,b,:]).sum(-1).clamp(-1,1))
            t=torch.acos((target[...,a,:]*target[...,b,:]).sum(-1).clamp(-1,1))
            elbow_sums[side]+=(torch.rad2deg((p-t).abs())*good).sum().item();elbow_counts[side]+=good.sum().item()
    if np.any(counts[:4]==0):raise RuntimeError('An arm segment has no valid evaluation labels')
    directions=sums/np.maximum(counts,1)
    return dict(arm_dir_deg=float(directions[:4].mean()),arm_elev_deg=float((elev_sums/np.maximum(counts[:4],1)).mean()),
        elbow_angle_deg=float((elbow_sums/np.maximum(elbow_counts,1)).mean()),
        per_bone_direction_deg={name:float(value) for name,value in zip(
            ('left_upper_arm','left_forearm','right_upper_arm','right_forearm','shoulder_line','hip_line','torso'),directions)},
        valid_arm_frame_counts=counts[:4].astype(int).tolist())


def choose_virtual_base():
    candidates=[]
    for path in sorted((WORK/'outputs/models').glob('0[1-5]_virtual_*_20261118.pt')):
        c=torch.load(path,map_location='cpu',weights_only=True)
        if c.get('training_complete'):candidates.append((float(c['best_selection_score']),path))
    if not candidates:raise RuntimeError('No completed validation-selected virtual model')
    return min(candidates,key=lambda x:x[0])[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path);p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--defer-test',action='store_true',help='Leave held-out tests for the frozen final comparison')
    p.add_argument('--output',type=Path,default=WORK/'outputs/models/imu_smpl24_real42_20261118.pt')
    p.add_argument('--results-dir',type=Path,default=OUT,
        help='Store history and evaluation files separately from the shared prepared sessions')
    p.add_argument('--extend-from',type=Path,help='Retain completed run history, latest weights and optimizer in a new output')
    p.add_argument('--device',default='cuda')
    p.add_argument('--data-dir',type=Path,default=OUT)
    args=p.parse_args()
    if args.output.exists():raise RuntimeError('Refusing to overwrite a trained model')
    results_dir=args.results_dir
    results_dir.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('Run in the authorized GPU slot')
    torch.manual_seed(42)
    if device.type=='cuda':torch.cuda.manual_seed_all(42)
    rng=torch.Generator(device=device);rng.manual_seed(42)
    saved=None
    if args.extend_from:
        if args.extend_from.resolve()==args.output.resolve():raise RuntimeError('Extension must preserve the source checkpoint')
        saved=torch.load(args.extend_from,map_location=device,weights_only=True)
        if not saved.get('training_complete'):raise RuntimeError('Extension source must be complete')
        if args.epochs<=saved['real_completed_epochs']:raise RuntimeError('Extension epochs must exceed completed epochs')
    split=json.loads((args.data_dir/'split.json').read_text())
    base=args.base or (Path(saved['real_finetune']['base']) if saved else choose_virtual_base())
    fingerprints={name:hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest()
                  for name in ('prepare_summary.json','common_mount_calibration.json','split.json')}
    if saved:
        if Path(saved['real_finetune']['base']).resolve()!=base.resolve():raise RuntimeError('Extension changes the original virtual teacher')
        if any(saved['real_finetune'][key+'_sessions']!=split[key] for key in ('train','validation','test')):
            raise RuntimeError('Extension changes the session split')
        previous=saved.get('preprocessing_sha256')
        if previous is None:
            pending=json.loads((results_dir/'real_training_results_pending_test.json').read_text())
            if Path(pending['model']).resolve()!=args.extend_from.resolve():raise RuntimeError('Legacy source preprocessing provenance is unavailable')
            previous={name:pending[key] for name,key in (('prepare_summary.json','prepared_summary_sha256'),
                ('common_mount_calibration.json','mount_calibration_sha256'),('split.json','split_sha256'))}
        if previous!=fingerprints:raise RuntimeError('Extension changes preprocessing; preserve the original input contract')
    model,checkpoint=load_model_checkpoint(base,device)
    mean,std=checkpoint['input_mean'].to(device),checkpoint['input_std'].to(device)
    frame_rate=int(checkpoint['frame_rate_hz'])
    train_tensors,train_records=read_windows(split['train'],True,args.data_dir,frame_rate)
    val_tensors,val_records=read_windows(split['validation'],False,args.data_dir,frame_rate)
    train_raw,train_target,train_mask=train_tensors
    # Teacher sees training inputs only. Distillation does not introduce held-out labels.
    teacher=[];model.eval()
    with torch.no_grad():
        for raw in DataLoader(TensorDataset(train_raw),batch_size=32):
            teacher.append(rotation_6d_to_matrix(model((raw[0].to(device)-mean)/std)).cpu())
    teacher=torch.cat(teacher)
    loader=DataLoader(TensorDataset(*train_tensors,teacher),batch_sampler=MixedBatchSampler(len(train_raw),32,True,42),
                      num_workers=0,pin_memory=True)
    optimizer=torch.optim.SGD(model.parameters(),lr=.001,momentum=.9,weight_decay=1e-4)
    augmentation=RealismAugment(checkpoint['input_mean'],checkpoint['input_std'],rot_max_deg=3.,wobble_max_deg=1.,noise=True,seed=42,frame_rate=frame_rate)
    weights=BONE_WEIGHTS.to(device);unlabelled=torch.tensor(UNLABELLED_JOINTS,device=device)
    baseline_validation=evaluate_windows(model,checkpoint,val_tensors,device)
    best=baseline_validation['arm_dir_deg'];best_state=_cpu_state_dict(model);best_epoch=0;history=[];start=1;continuation=[]
    if saved:
        model.load_state_dict(saved['latest_model_state_dict']);optimizer.load_state_dict(saved['optimizer_state_dict'])
        augmentation.load_state_dict(saved['augment_state'],device)
        if any(group['lr']!=.001 or group['momentum']!=.9 or group['weight_decay']!=1e-4 for group in optimizer.param_groups):
            raise RuntimeError('Extension changes optimizer settings')
        history=list(saved['real_training_history']);best=saved['best_validation_arm_direction_deg']
        best_state={key:value.detach().cpu().clone() for key,value in saved['model_state_dict'].items()}
        best_epoch=saved['best_epoch'];start=saved['real_completed_epochs']+1;loader.batch_sampler.epoch=start-1
        baseline_validation=saved.get('baseline_validation',baseline_validation)
        if all(key in saved for key in ('torch_rng_state','cuda_rng_state_all','yaw_rng_state')):
            torch.set_rng_state(saved['torch_rng_state'].cpu());rng.set_state(saved['yaw_rng_state'].cpu())
            if device.type=='cuda':torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng_state_all']])
            rng_policy='restored dropout, yaw and augmentation RNG states'
        else:
            # The first legacy real run saved augmentation state, but not dropout
            # or yaw state. Its weights/momentum are continuous; do not claim an
            # identical uninterrupted random trajectory for this one transition.
            torch.manual_seed(42);rng.manual_seed(42)
            if device.type=='cuda':torch.cuda.manual_seed_all(42)
            rng_policy='legacy source: augmentation RNG restored; dropout and yaw reseeded42'
        continuation=list(saved.get('real_continuation',[]))+[dict(source=str(args.extend_from.resolve()),
            source_sha256=hashlib.sha256(args.extend_from.read_bytes()).hexdigest(),start_epoch=start,
            target_epoch=args.epochs,optimizer_reset=False,rng_policy=rng_policy)]
        print(f'Extending real run at epoch {start}/{args.epochs}; {rng_policy}',flush=True)
    print(json.dumps(dict(base=str(base),training_windows=len(train_raw),validation_windows=len(val_records),
        baseline_validation=baseline_validation,optimizer='SGD',learning_rate=.001,train_sessions=split['train'],
        validation_sessions=split['validation'])),flush=True)
    for epoch in range(start,args.epochs+1):
        started=time.monotonic();model.train();loss_sum=0.;batches=0
        for raw,target,mask,tr in loader:
            raw,target,mask,tr=[v.to(device,non_blocking=True) for v in (raw,target,mask,tr)]
            x=(raw-mean)/std
            dummy_r=torch.zeros(*raw.shape[:2],24,6,device=device);dummy_p=torch.zeros(*raw.shape[:2],24,3,device=device)
            x,_,_=augmentation(x,dummy_r,dummy_p)
            raw=x*std+mean
            R_yaw=yaw_matrix(torch.rand(len(raw),device=device,generator=rng)*2*np.pi)
            raw=rotate_features(raw,R_yaw);target=torch.einsum('bij,btnj->btni',R_yaw,target)
            optimizer.zero_grad(set_to_none=True)
            rotations=rotation_6d_to_matrix(model((raw-mean)/std))
            pred=predicted_bone_vectors(forward_kinematics(rotations,TEMPLATE_OFFSETS.to(device)))
            direction=((1-(pred*target).sum(-1))*mask*weights).sum()/(mask*weights).sum().clamp_min(1)
            relative=rotations[:,:,unlabelled].transpose(-1,-2)@tr[:,:,unlabelled]
            prior_error=(1-((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)).mean(-1)
            observed=mask[...,:4].amax(-1)
            distill=(prior_error*observed).sum()/observed.sum().clamp_min(1)
            loss=direction+.5*distill
            if not torch.isfinite(loss):raise RuntimeError('Non-finite real-data loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            loss_sum+=loss.item();batches+=1
        validation=evaluate_windows(model,checkpoint,val_tensors,device)
        row=dict(epoch=epoch,loss=loss_sum/max(1,batches),seconds=time.monotonic()-started,validation=validation)
        history.append(row)
        if validation['arm_dir_deg']<best:best=validation['arm_dir_deg'];best_state=_cpu_state_dict(model);best_epoch=epoch
        print(json.dumps(row),flush=True)
        progress=dict(model_state_dict=best_state,latest_model_state_dict=_cpu_state_dict(model),
            input_mean=checkpoint['input_mean'].cpu(),input_std=checkpoint['input_std'].cpu(),model_config=checkpoint['model_config'],
            sensor_names=checkpoint['sensor_names'],joint_names=checkpoint['joint_names'],window_size=5*frame_rate,frame_rate_hz=frame_rate,
            real_training_history=history,real_completed_epochs=epoch,best_epoch=best_epoch,
            best_validation_arm_direction_deg=best,training_complete=False,
            preprocessing_sha256=fingerprints,real_continuation=continuation,
            torch_rng_state=torch.get_rng_state(),yaw_rng_state=rng.get_state(),
            cuda_rng_state_all=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            real_finetune=dict(base=str(base),optimizer='SGD',learning_rate=.001,momentum=.9,
                train_sessions=split['train'],validation_sessions=split['validation'],test_sessions=split['test'],
                calibration='training-camera common mounts; per-recording initial N-pose; no test camera fitting',
                label='stereo COCO-17 directions, not full SMPL local rotations',input_gap_limit_seconds=.06),
            optimizer_state_dict=optimizer.state_dict(),augment_state=augmentation.state_dict())
        _atomic_save_checkpoint(progress,args.output)
    model.load_state_dict(best_state)
    if args.defer_test:
        progress.update(training_complete=True,test_evaluation_deferred=True,baseline_validation=baseline_validation)
        _atomic_save_checkpoint(progress,args.output)
        pending=dict(base=str(base),model=str(args.output),parameters=sum(p.numel() for p in model.parameters()),
            train_windows=len(train_records),validation_windows=len(val_records),best_epoch=best_epoch,
            epochs=args.epochs,baseline_validation=baseline_validation,best_validation_arm_direction_deg=best,
            test_evaluation_deferred=True,continuation=continuation,
            prepared_summary_sha256=hashlib.sha256((args.data_dir/'prepare_summary.json').read_bytes()).hexdigest(),
            mount_calibration_sha256=hashlib.sha256((args.data_dir/'common_mount_calibration.json').read_bytes()).hexdigest(),
            split_sha256=hashlib.sha256((args.data_dir/'split.json').read_bytes()).hexdigest())
        (results_dir/'real_training_results_pending_test.json').write_text(json.dumps(pending,ensure_ascii=False,indent=2)+'\n')
        for name,records in (('train',train_records),('validation',val_records)):
            (results_dir/f'{name}_windows.json').write_text(json.dumps(records,indent=2)+'\n')
        print('Real model selected using validation only. Test deferred to frozen final evaluation.',flush=True)
        return
    # Only after validation selection is frozen do we load test windows and compute metrics.
    test_tensors,test_records=read_windows(split['test'],False,args.data_dir,frame_rate)
    fine_test=evaluate_windows(model,checkpoint,test_tensors,device)
    baseline,_=load_model_checkpoint(base,device)
    zero_test=evaluate_windows(baseline,checkpoint,test_tensors,device)
    progress.update(training_complete=True,test_metrics=fine_test,zero_shot_test_metrics=zero_test,
                    baseline_validation=baseline_validation)
    _atomic_save_checkpoint(progress,args.output)
    result=dict(base=str(base),model=str(args.output),parameters=sum(p.numel() for p in model.parameters()),
        train_windows=len(train_records),validation_windows=len(val_records),test_windows=len(test_records),
        best_epoch=best_epoch,epochs=args.epochs,baseline_validation=baseline_validation,
        zero_shot_test=zero_test,fine_tuned_test=fine_test,
        caveat='Same wearer and mounts, held-out sessions. Camera directions do not label full 3D wrist twist or SMPL collar/shoulder local rotations; metrics differ from AMASS local-geodesic error.')
    save=results_dir/'real_training_results.json';save.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for name,records in (('train',train_records),('validation',val_records),('test',test_records)):
        (results_dir/f'{name}_windows.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
