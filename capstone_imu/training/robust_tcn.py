"""Audited fixed-split experiments for neural TCN accuracy and mounting robustness."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset

from capstone_imu.core.imu_smpl24 import (INPUT_SIZE,JOINT_NAMES,SENSOR_NAMES,JOINT_PARENTS,
    forward_kinematics,load_model_checkpoint,rotation_6d_to_matrix)
from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN,IMUSMPL24GeometryTCN
from capstone_imu.training.augment import RealismAugment
from capstone_imu.training.trainer import MixedBatchSampler,evaluate,_atomic_save_checkpoint,_cpu_state_dict

UPPER=(16,17,18,19,20,21)
GLOBAL_AUX_JOINTS=(0,9,16,17,18,19,20,21)


def globals_from_local(local):
    rotations=[]
    for j,p in enumerate(JOINT_PARENTS):
        rotations.append(local[...,j,:,:] if p<0 else rotations[p]@local[...,j,:,:])
    return torch.stack(rotations,dim=-3)


def cosine_rotation_error(a,b):
    rel=a.transpose(-1,-2)@b
    return 1.-((rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1.)/2.).clamp(-1.,1.)


def supervised_pose_loss(predicted,target,positions,offsets,upper_weight=4.,global_weight=.5,fk_weight=10.,
                         wrist_rotation_weight=None,global_joints=None,valid=None):
    """Only training targets enter this loss; inference takes the same 96 IMU features."""
    weights=torch.ones(24,device=predicted.device,dtype=predicted.dtype)
    weights[list(UPPER)]=upper_weight;weights[[13,14]]=max(1.,upper_weight/2.)
    local_weights=weights.clone()
    if wrist_rotation_weight is not None:local_weights[[20,21]]=wrist_rotation_weight
    local=cosine_rotation_error(predicted,target)
    # Wrist position remains observable from the arm chain even when a forearm
    # bracelet does not observe the hand's rotation. Retain its FK supervision.
    pred_positions=forward_kinematics(predicted,offsets)
    position_errors=(pred_positions-positions).square().mean(-1)
    joints=GLOBAL_AUX_JOINTS if global_joints is None else global_joints
    world_errors=cosine_rotation_error(globals_from_local(predicted)[...,list(joints),:,:],
                                       globals_from_local(target)[...,list(joints),:,:])
    if valid is None:
        rotation=(local*local_weights).sum(-1).mean()/local_weights.sum()
        position=(position_errors*weights).sum(-1).mean()/weights.sum()
        return rotation+fk_weight*position+global_weight*world_errors.mean()
    rotation=(local*local_weights).sum(-1)/local_weights.sum()
    position=(position_errors*weights).sum(-1)/weights.sum()
    per_frame=rotation+fk_weight*position+global_weight*world_errors.mean(-1)
    return (per_frame*valid).sum()/valid.sum().clamp_min(1)


def load_cache(folder,name):
    payload=torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True,mmap=True)
    return TensorDataset(*payload['tensors']),payload


@torch.no_grad()
def initialize_relative_rotation_basis(model):
    """Expose relative rotations through paired GELU units in a fresh learned branch.

    GELU(x)-GELU(-x)=x. Only input features determine this basis; output weights
    remain zero initially and every weight stays trainable. The pretrained
    temporal prediction and parameter count are unchanged at initialization.
    """
    if not isinstance(model,IMUSMPL24GeometryTCN):raise ValueError('A geometry branch is required')
    first,last=model.geometry_projection[0],model.geometry_projection[-1]
    count=6*(len(model.PAIRS)+1)
    if first.out_features<2*count:raise ValueError(f'Relative basis needs at least {2*count} hidden channels')
    if torch.count_nonzero(last.weight).item() or torch.count_nonzero(last.bias).item():
        raise ValueError('Initialize only a fresh zero-output geometry branch')
    first.weight[:2*count].zero_();first.bias[:2*count].zero_()
    index=torch.arange(count,device=first.weight.device)
    first.weight[index,48+index]=1.;first.weight[count+index,48+index]=-1.


@torch.no_grad()
def adapt_input_normalization(model,old_mean,old_std,new_mean,new_std):
    """Preserve the warm-start function when train-only input scaling is recomputed."""
    device=next(model.parameters()).device
    old_mean=torch.as_tensor(old_mean,device=device);old_std=torch.as_tensor(old_std,device=device).clamp_min(1e-3)
    new_mean=torch.as_tensor(new_mean,device=device);new_std=torch.as_tensor(new_std,device=device).clamp_min(1e-3)
    ratio=new_std/old_std;offset=(new_mean-old_mean)/old_std
    weight=model.input_projection.weight.detach().clone()
    model.input_projection.weight.mul_(ratio.reshape(1,-1,1))
    model.input_projection.bias.add_(weight[:,:,0]@offset)
    if isinstance(model,IMUSMPL24GeometryTCN):
        indices=torch.tensor([s*12+c for s in range(8) for c in range(6)],device=device)
        first=model.geometry_projection[0]
        weight=first.weight[:,:48].detach().clone()
        first.weight[:,:48].mul_(ratio[indices].reshape(1,-1))
        first.bias.add_(weight@offset[indices])
        model.geometry_input_mean.copy_(new_mean.reshape(1,1,8,12))
        model.geometry_input_std.copy_(new_std.reshape(1,1,8,12))


def make_eval_loader(dataset):
    return DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0,pin_memory=True)


class PerturbedLoader:
    def __init__(self,loader,mean,std,device,seed=20261118,frame_rate=50):
        self.loader,self.device=loader,device
        self.augment=RealismAugment(mean,std,rot_max_deg=10.,wobble_max_deg=3.,noise_frac=.02,
                                   noise_lowpass=True,seed=seed,frame_rate=frame_rate)
    def __iter__(self):
        for x,r,p,o,*validity in self.loader:
            x,r,p=self.augment(x.to(self.device),r.to(self.device),p.to(self.device))
            yield x,r,p,o.to(self.device),*validity


class RescaledModel(torch.nn.Module):
    """Evaluate an older model on the new cache using its own saved normalization."""
    def __init__(self,model,new_mean,new_std,old_mean,old_std,device):
        super().__init__();self.model=model
        self.register_buffer('new_mean',new_mean.to(device));self.register_buffer('new_std',new_std.to(device))
        self.register_buffer('old_mean',old_mean.to(device));self.register_buffer('old_std',old_std.to(device))
    def forward(self,x):return self.model((x*self.new_std+self.new_mean-self.old_mean)/self.old_std)


def metrics_pair(model,loader,mean,std,device,*,arm_direction=False,frame_rate=50):
    clean=evaluate(model,loader,device,arm_direction=arm_direction)
    perturbed=evaluate(model,PerturbedLoader(loader,mean,std,device,frame_rate=frame_rate),device,arm_direction=arm_direction)
    metric='arm_direction_deg' if arm_direction else 'upper_rotation_deg'
    return dict(clean=clean,perturbed=perturbed,
                selection_score=.5*(clean[metric]+perturbed[metric]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--geometry',action='store_true')
    p.add_argument('--geometry-init',choices=('paired_rotations',),
        help='Optional relative-rotation basis for a newly added geometry branch; outputs remain learned')
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--upper-weight',type=float,default=4.);p.add_argument('--global-weight',type=float,default=.5)
    p.add_argument('--wrist-rotation-weight',type=float,
        help='Optional local wrist loss weight; FK wrist-position weight and upper6 evaluation stay unchanged')
    p.add_argument('--global-joints',type=int,nargs='+',
        help='Optional joints for auxiliary global rotation supervision; all 24 local targets remain supervised')
    p.add_argument('--rot-max-deg',type=float,default=0.);p.add_argument('--wobble-max-deg',type=float,default=0.)
    p.add_argument('--noise-frac',type=float,default=0.);p.add_argument('--yaw',action='store_true')
    p.add_argument('--tissue-gain',type=float,default=0.)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--arm-direction-selection',action='store_const',const=True,
        help='Select the checkpoint by clean and perturbed arm-bone direction on validation')
    continuation=p.add_mutually_exclusive_group()
    continuation.add_argument('--resume',action='store_true')
    continuation.add_argument('--extend-from',type=Path,
        help='Continue a completed run into a new output, retaining optimizer, RNG and epoch history')
    p.add_argument('--device',default='cuda')
    p.add_argument('--frame-rate',type=int,default=50)
    args=p.parse_args()
    if args.wrist_rotation_weight is not None and (not np.isfinite(args.wrist_rotation_weight) or args.wrist_rotation_weight<=0):
        raise ValueError('Wrist rotation weight must be finite and positive')
    if args.global_joints is not None and (len(set(args.global_joints))!=len(args.global_joints) or
                                          any(j<0 or j>=24 for j in args.global_joints)):
        raise ValueError('Global joints must be unique SMPL indices in [0,23]')
    if args.output.exists() and not args.resume:raise RuntimeError('Refusing to overwrite existing experiment; use --resume')
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable for the GPU job')
    device=torch.device(args.device);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed);np.random.seed(args.seed)
    train_data,train_payload=load_cache(args.cache,'train')
    val_data,_=load_cache(args.cache,'validation')
    window=train_data.tensors[0].shape[1]
    if val_data.tensors[0].shape[1]!=window:
        raise ValueError('Training and validation window lengths differ')
    summary_path=args.cache/'summary.json'
    if summary_path.exists() and json.loads(summary_path.read_text()).get('frame_rate',args.frame_rate)!=args.frame_rate:
        raise ValueError('Cached sample rate differs from the requested sample rate')
    mean,std=train_payload['input_mean'],train_payload['input_std']
    train_loader=DataLoader(train_data,batch_sampler=MixedBatchSampler(len(train_data),32,True,args.seed),
                            num_workers=0,pin_memory=True)
    val_loader=make_eval_loader(val_data)
    base_model,base_checkpoint=load_model_checkpoint(args.base,device)
    base_config=base_checkpoint['model_config']
    model_cls=IMUSMPL24GeometryTCN if args.geometry else IMUSMPL24TCN
    constructor=dict(input_size=96,channels=int(base_config['channels']),dropout=float(base_config['dropout']),
                     dilations=tuple(int(v) for v in base_config['dilations']))
    if base_config['architecture']=='imu_smpl24_geometry_tcn_6d' and not args.geometry:
        raise RuntimeError('A geometry warm-start requires --geometry to retain the trained branch')
    if args.geometry_init and (not args.geometry or base_config['architecture']=='imu_smpl24_geometry_tcn_6d'):
        raise RuntimeError('Relative-basis initialization requires a fresh geometry branch on a temporal base')
    model=model_cls(mean,std,**constructor).to(device) if args.geometry else model_cls(**constructor).to(device)
    if args.geometry_init:initialize_relative_rotation_basis(model)
    incompatible=model.load_state_dict(base_model.state_dict(),strict=False)
    allowed=('geometry_',)
    if any(not key.startswith(allowed) for key in incompatible.missing_keys+incompatible.unexpected_keys):
        raise RuntimeError(f'Incompatible warm-start: {incompatible}')
    # The first affine layer compensates for new train-only scaling. Changing
    # normalization alone must not silently change the pretrained function.
    adapt_input_normalization(model,base_checkpoint['input_mean'],base_checkpoint['input_std'],mean,std)
    del base_model
    optimizer=torch.optim.SGD(model.parameters(),lr=args.learning_rate,momentum=.9,weight_decay=1e-4)
    augmentation=RealismAugment(mean,std,yaw=args.yaw,rot_max_deg=args.rot_max_deg,
        wobble_max_deg=args.wobble_max_deg,noise_frac=args.noise_frac,noise_lowpass=True,
        tissue_gain=args.tissue_gain,seed=args.seed,frame_rate=args.frame_rate)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
            if k not in ('resume','extend_from') and v is not None}
    model_config=dict(base_config,architecture=model.architecture)
    if args.geometry:model_config['geometry_branch']=f'96->{constructor["channels"]}->144, learned additive 6D output; no hard sensor output replacement'
    if args.geometry_init:model_config['geometry_initialization']=args.geometry_init
    history=[];best_score=float('inf');best_clean=float('inf');best_state=None;best_epoch=0;start=1
    best_clean_state=None;best_clean_epoch=0
    continuation_chain=[]
    if args.resume or args.extend_from:
        source=args.extend_from or args.output
        saved=torch.load(source,map_location=device,weights_only=True)
        if args.extend_from:
            if source.resolve()==args.output.resolve():raise RuntimeError('Extension must preserve the source checkpoint')
            comparable=lambda c:{k:v for k,v in c.items() if k not in ('epochs','output')}
            if comparable(saved['robust_training_config'])!=comparable(config):
                raise RuntimeError('Extension may change only epochs and output; retain data, model, augmentation and optimizer settings')
            if not saved.get('training_complete'):raise RuntimeError('Extension source is not a completed run; resume it first')
            if args.epochs<=saved['completed_epochs']:raise RuntimeError('Extension epochs must exceed completed epochs')
        elif saved['robust_training_config']!=config:raise RuntimeError('Resume config differs')
        elif saved.get('training_complete'):return
        continuation_chain=list(saved.get('continuation_chain',[]))
        if args.extend_from:
            continuation_chain.append(dict(source=str(source.resolve()),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                start_epoch=saved['completed_epochs']+1,target_epoch=args.epochs,optimizer_reset=False))
        model.load_state_dict(saved['latest_model_state_dict']);optimizer.load_state_dict(saved['optimizer_state_dict'])
        history=saved['training_history'];best_score=saved['best_selection_score'];best_clean=saved['best_clean_validation_deg']
        best_state=saved['model_state_dict'];best_epoch=saved['best_epoch'];start=saved['completed_epochs']+1
        best_clean_state=saved['best_clean_model_state_dict'];best_clean_epoch=saved['best_clean_epoch']
        train_loader.batch_sampler.epoch=start-1
        torch.set_rng_state(saved['torch_rng_state'].cpu())
        if torch.cuda.is_available():torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng_state_all']])
        augmentation.load_state_dict(saved['augment_state'],device)
        print(f'{"Extending" if args.extend_from else "Resuming"} at epoch {start}/{args.epochs} from {source}',flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    print(json.dumps(dict(run=args.output.stem,train_windows=len(train_data),validation_windows=len(val_data),
        train_batches=len(train_loader),parameters=sum(p.numel() for p in model.parameters()),config=config),ensure_ascii=False),flush=True)
    for epoch in range(start,args.epochs+1):
        clock=time.monotonic();model.train();total=0.;count=0
        for x,r,p_target,offsets,*validity in train_loader:
            x,r,p_target,offsets=[v.to(device,non_blocking=True) for v in (x,r,p_target,offsets)]
            valid=validity[0].to(device,non_blocking=True) if validity else None
            if augmentation.enabled:x,r,p_target=augmentation(x,r,p_target)
            optimizer.zero_grad(set_to_none=True)
            pred=rotation_6d_to_matrix(model(x));truth=rotation_6d_to_matrix(r)
            loss=supervised_pose_loss(pred,truth,p_target,offsets,args.upper_weight,args.global_weight,
                wrist_rotation_weight=args.wrist_rotation_weight,global_joints=args.global_joints,valid=valid)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=loss.item();count+=1
        validation=metrics_pair(model,val_loader,mean,std,device,arm_direction=bool(args.arm_direction_selection),frame_rate=args.frame_rate)
        row=dict(epoch=epoch,train_loss=total/max(count,1),learning_rate=args.learning_rate,
                 seconds=time.monotonic()-clock,**validation)
        history.append(row)
        if validation['selection_score']<best_score:
            best_score=validation['selection_score'];best_epoch=epoch;best_state=_cpu_state_dict(model)
        if validation['clean']['upper_rotation_deg']<best_clean:
            best_clean=validation['clean']['upper_rotation_deg'];best_clean_state=_cpu_state_dict(model);best_clean_epoch=epoch
        print(json.dumps(row,ensure_ascii=False),flush=True)
        checkpoint=dict(model_state_dict=best_state,latest_model_state_dict=_cpu_state_dict(model),
            optimizer_state_dict=optimizer.state_dict(),input_mean=mean,input_std=std,model_config=model_config,
            sensor_names=list(SENSOR_NAMES),joint_names=list(JOINT_NAMES),window_size=window,window_stride=window//2,
            evaluation_window_stride=window,boundary_trim=5,target_windows=0,frame_rate_hz=args.frame_rate,
            source_group_splits=base_checkpoint['source_group_splits'],sequence_splits=base_checkpoint['sequence_splits'],
            best_selection_score=best_score,best_clean_validation_deg=best_clean,best_epoch=best_epoch,
            best_clean_model_state_dict=best_clean_state,best_clean_epoch=best_clean_epoch,
            completed_epochs=epoch,training_complete=epoch==args.epochs,training_history=history,
            robust_training_config=config,torch_rng_state=torch.get_rng_state(),
            cuda_rng_state_all=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],augment_state=augmentation.state_dict(),
            continuation_chain=continuation_chain,
            provenance=dict(base=str(args.base.resolve()),base_completed_epochs=base_checkpoint.get('completed_epochs'),
                optimizer_reset=not (args.resume or bool(args.extend_from)),neural_outputs_only=True,normalizer_warm_start_adjusted=True,
                test_used_during_training_or_selection=False,
                selection_metric='arm_direction_deg' if args.arm_direction_selection else 'upper_rotation_deg',
                note='All new run selection uses validation clean+fixed perturbed mean; prior test was examined in older experiments.'))
        _atomic_save_checkpoint(checkpoint,args.output)
        history_path=args.output.with_suffix('.history.json');temporary=history_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n');temporary.replace(history_path)
    print('Completed. Test deliberately deferred to the frozen final comparison.',flush=True)


if __name__=='__main__':main()
