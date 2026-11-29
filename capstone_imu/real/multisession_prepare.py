"""Shared mounting calibration from training recordings, then IMU-only held-out inputs.

No held-out camera frame is used to fit sensor mounting rotations or the common
camera/world frame. Each recording may use its known initial N-pose to estimate
gyro bias and define its orientation reference. Long input holes stay masked.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation,Slerp

from .imu_preprocess import MODEL_SENSORS,body_in_world,mahony,npose_bone_in_body
from .pipeline import features_from
from .prepare import world_from_npose
from .quality import (contiguous_ranges,filter_valid_runs,interpolation_coverage,valid_window_starts,
                      find_initial_static,relative_rotation_valid)
from .quality import InitialStaticError, find_preamble_static, latch_invalid_after_failure
from .session import index_session_folders, load_session
from .windowing import fragment_windows
from .smpl_template import SMPL_NEUTRAL_REST_JOINTS as REST

WORK=Path(__file__).resolve().parents[2]
ROOT=WORK
OUT=WORK/'outputs/real_multisession_20261117'
MAPPING={'left_upper_arm':3,'left_forearm':2,'left_hand':1,
         'right_upper_arm':6,'right_forearm':5,'right_hand':4,'pelvis':7,'chest':8}
STATIC=(.2,1.5)
MAX_GAP=.06
PAIRS={'left_upper_arm':(5,7),'left_forearm':(7,9),'left_hand':(7,9),
       'right_upper_arm':(6,8),'right_forearm':(8,10),'right_hand':(8,10)}
SMPL_AXES={'left_upper_arm':(16,18),'left_forearm':(18,20),'left_hand':(20,22),
           'right_upper_arm':(17,19),'right_forearm':(19,21),'right_hand':(21,23)}


def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)


def save_json(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def sensor_joint_indices():
    return [16,18,SMPL_AXES['left_hand'][0],17,19,SMPL_AXES['right_hand'][0],0,9]


def initial_bone_world(sensor, axes=None):
    """Known hanging-arm direction using the actual SMPL template's long axis.

    The neutral SMPL arm segments are not perfectly parallel to +X/-X. Correct
    that small rest-template tilt instead of assuming a bare +/-90deg Z rotation
    makes every segment point vertically down.
    """
    initial=body_in_world(0.)@npose_bone_in_body(sensor)
    axes = SMPL_AXES if axes is None else axes
    if sensor in axes:
        a,b=axes[sensor];axis=unit(REST[b]-REST[a])
        correction=Rotation.align_vectors([[0.,0.,-1.]],[initial@axis])[0].as_matrix()
        initial=correction@initial
    return initial


def cache_stream(folder_text):
    folder=Path(folder_text);output=OUT/'streams'/f'{folder.name}.npz'
    if output.exists():
        with np.load(output) as old:
            if 'stream_schema_version' not in old.files or int(old['stream_schema_version'])!=3:
                raise ValueError('Old cache; preserve it separately before rebuilding')
        return folder.name
    payload=load_imu_streams(folder)
    temp=output.with_suffix('.tmp.npz');np.savez_compressed(temp,**payload);temp.replace(output)
    return folder.name


def load_imu_streams(folder, *, preamble_s=None, reference_ups=None):
    """Read an original synchronized recording and recover sensor-relative rotations."""
    meta=json.loads((folder/'session.json').read_text())
    if any(v.get('gyro_fs_dps')!=1000 or v.get('accel_fs_g')!=8 for v in meta['imu_nodes'].values()):
        raise ValueError('Unexpected full scale; do not silently interpret raw counts')
    session=load_session(folder/'imu_raw.csv',gyro_fs_dps=1000,accel_fs_g=8)
    if set(session.nodes) != set(MAPPING.values()):
        raise ValueError('IMU 1~8번의 동기화된 기록이 필요합니다.')
    # The common clock origin is the collector's recording start, not the time
    # the first IMU row happened to arrive at the PC.
    shift=(session.origin_ns-meta['start_monotonic_ns'])*1e-9
    for node in session.nodes.values():node.time_s=node.time_s+shift
    session.origin_ns=meta['start_monotonic_ns']
    try:
        static = find_initial_static([(node.time_s, node.gyro) for node in session.nodes.values()])
    except InitialStaticError:
        if preamble_s is None or reference_ups is None:
            raise
        guided_streams = []
        for name, node_id in MAPPING.items():
            node = session.nodes[node_id]
            guided_streams.append((node.time_s, node.gyro, node.accel, reference_ups[name]))
        static = find_preamble_static(guided_streams, preamble_s)
        if static is None:
            raise
    payload={'origin_ns':np.array(session.origin_ns,dtype=np.int64),
             'duration_s':np.array((meta['stop_monotonic_ns']-session.origin_ns)*1e-9),
             'static_window':np.array(static),'stream_schema_version':np.array(3)}
    info={}
    for node_id,node in session.nodes.items():
        sel=node.time_s>=static[0]-.05
        t=node.time_s[sel];g=node.gyro[sel];a=node.accel[sel]
        if np.any(np.diff(t)<=0):raise ValueError(f'{folder.name}/{node_id}: non-increasing sensor time')
        st=(t>=static[0])&(t<=static[1])
        if st.sum()<15:raise ValueError(f'Insufficient initial static samples: {folder.name}/{node_id}')
        bias=np.median(g[st],axis=0)
        rotation,bias_history=mahony(t,g,a,bias0=bias,init_seconds=min(.5,(static[1]-static[0])*.8))
        R0=Rotation.from_matrix(rotation[st]).mean().as_matrix()
        relative=np.einsum('ji,tjk->tik',R0,rotation)
        prefix=f'n{node_id}_'
        for key,value in dict(time=t,acc=a,gyro=g-bias_history,relative=relative,up=unit(a[st].mean(0)),bias=bias).items():
            payload[prefix+key]=value.astype(np.float64)
        payload[prefix+'saturated']=node.gyro_saturated[sel]|node.accel_saturated[sel]
        info[str(node_id)]={**node.stats,'static_gyro_p90_rad_s':float(np.percentile(np.linalg.norm(g[st]-bias,axis=1),90)),
                           'static_accel_norm':float(np.linalg.norm(a[st],axis=1).mean()),
                           'bias_rad_s':bias.tolist(),'static_window':list(static),
                           'long_gap_count':int((np.diff(t)>MAX_GAP).sum())}
    payload['meta']=np.array(json.dumps(info))
    return payload


def fit_mount(relative,directions,initial_rotation,bone_axes,up_sensor,up_bone):
    """Fit one constant bone->sensor rotation, with an initial-gravity constraint.

    Directions can contain one arm long axis or two trunk axes. All samples passed
    to this routine must belong to training recordings. No approximate '90 deg'
    user mounting description is used as an exact numeric constraint.
    """
    axes=np.asarray(bone_axes,dtype=float).reshape(-1,3)
    target=np.asarray(directions,dtype=float).reshape(len(relative),len(axes),3)
    up_sensor=unit(np.asarray(up_sensor));up_bone=unit(np.asarray(up_bone))
    align=Rotation.align_vectors([up_sensor],[up_bone])[0].as_matrix()
    def cost(x):
        mount=Rotation.from_rotvec(x).as_matrix()
        rotation=initial_rotation@mount.T@relative@mount
        predicted=np.einsum('tij,kj->tki',rotation,axes)
        r2=np.square(predicted-target).sum(-1)
        robust=np.mean(.02*(np.sqrt(1+r2/.01)-1))
        gravity=np.square(mount@up_bone-up_sensor).sum()
        return float(robust+2.*gravity)
    candidates=[]
    for angle in np.linspace(-np.pi,np.pi,36,endpoint=False):
        mount=align@Rotation.from_rotvec(up_bone*angle).as_matrix()
        x=Rotation.from_matrix(mount).as_rotvec();candidates.append((cost(x),x))
    _,start=min(candidates,key=lambda item:item[0])
    result=minimize(cost,start,method='BFGS',options={'gtol':1e-7,'maxiter':250})
    mount=Rotation.from_rotvec(result.x).as_matrix()
    prediction=np.einsum('tij,kj->tki',initial_rotation@mount.T@relative@mount,axes)
    error=np.degrees(np.arccos(np.clip((prediction*target).sum(-1),-1,1)))
    return mount,dict(samples=len(relative),fit_mean_direction_deg=float(error.mean()),
        fit_median_direction_deg=float(np.median(error)),objective=float(result.fun),optimizer_success=bool(result.success),
        gravity_alignment_deg=float(np.degrees(np.arccos(np.clip((mount@up_bone)@up_sensor,-1,1)))))


def common_camera_frame(split):
    rotations=[];used=[];skipped=[]
    for name in split['train']:
        with np.load(OUT/'labels_camera'/f'{name}.npz') as z:
            with np.load(OUT/'streams'/f'{name}.npz') as stream:
                start,end=stream['static_window']
                shift=(int(stream['origin_ns'])-int(z['origin_ns']))*1e-9
            static=(max(float(z['time_s'][0]),start+shift),end+shift)
            if static[1]-static[0]<.15:
                skipped.append(dict(session=name,reason='No sufficiently long camera overlap with detected initial still interval'));continue
            try:R,_=world_from_npose(z['points_camera'],z['valid'],z['time_s'],static)
            except ValueError as exc:
                skipped.append(dict(session=name,reason=str(exc)));continue
        if not np.isfinite(R).all():
            skipped.append(dict(session=name,reason='Non-finite initial camera frame'));continue
        rotations.append(R);used.append(name)
    if not rotations:raise ValueError('No training camera frames overlap the actual initial N-pose')
    save_json(OUT/'camera_frame_fit_sources.json',dict(used=used,skipped=skipped,heldout_sources_used=False))
    return Rotation.from_matrix(np.stack(rotations)).mean().as_matrix()


def load_world_labels(name,R):
    with np.load(OUT/'labels_camera'/f'{name}.npz') as z:
        return z['time_s'].copy(),z['points_camera']@R.T,z['valid'].copy(),int(z['origin_ns'])


def fit_common_mounts(split,R_world_camera):
    result={};info={};body=body_in_world(0.)
    for sensor,node_id in MAPPING.items():
        relatives=[];targets=[];ups=[]
        for name in split['train']:
            with np.load(OUT/'streams'/f'{name}.npz') as stream:ups.append(stream[f'n{node_id}_up'])
        reference_up=unit(np.median(np.asarray(ups),axis=0))
        ups=[]
        for name in split['train']:
            streams=np.load(OUT/'streams'/f'{name}.npz')
            lt,points,valid,origin=load_world_labels(name,R_world_camera)
            lt=lt+(origin-int(streams['origin_ns']))*1e-9
            t=streams[f'n{node_id}_time'];rel=streams[f'n{node_id}_relative'];up=streams[f'n{node_id}_up'];ups.append(up)
            tilt=Rotation.align_vectors([up],[reference_up])[0].as_matrix()
            rel=tilt.T@rel@tilt
            good=(lt>3)&(lt<57)&interpolation_coverage(t,lt,MAX_GAP)
            if sensor in PAIRS:
                a,b=PAIRS[sensor];good&=valid[:,a]&valid[:,b]
                target=unit(points[:,b]-points[:,a])[:,None,:]
            else:
                good&=valid[:,5]&valid[:,6]&valid[:,11]&valid[:,12]
                left=unit(points[:,5]-points[:,6] if sensor=='chest' else points[:,11]-points[:,12])
                up=unit((points[:,5]+points[:,6]-points[:,11]-points[:,12])/2)
                left=unit(left-(left*up).sum(-1,keepdims=True)*up)
                target=np.stack((left,up),axis=1) if sensor=='chest' else left[:,None,:]
            selected=np.flatnonzero(good)[::4]
            if len(selected):
                relatives.append(Slerp(t,Rotation.from_matrix(rel))(lt[selected]).as_matrix())
                targets.append(target[selected])
            streams.close()
        if not relatives:raise ValueError(f'No training-camera calibration samples for {sensor}')
        relative=np.concatenate(relatives);target=np.concatenate(targets)
        initial=initial_bone_world(sensor)
        if sensor in SMPL_AXES:
            a,b=SMPL_AXES[sensor];axes=unit(REST[b]-REST[a])[None,:]
        else:axes=np.array([[1.,0,0],[0,1.,0]]) if sensor=='chest' else np.array([[1.,0,0]])
        up_bone=initial.T@np.array((0.,0,1.))
        mount,stats=fit_mount(relative,target,initial,axes,reference_up,up_bone)
        result[sensor]=mount;info[sensor]={'node':node_id,**stats,'R_bone_to_sensor':mount.tolist(),
            'reference_up_sensor':reference_up.tolist(),
            'initial_static_up_spread_deg':float(np.degrees(np.arccos(np.clip(np.asarray(ups)@reference_up,-1,1))).mean())}
        if sensor in ('left_hand','right_hand'):info[sensor]['camera_target']='forearm-axis proxy; camera has no hand/finger orientation labels'
        if sensor=='pelvis':info[sensor]['camera_target']='hip left-right direction only; pelvis tilt/twist remains partially constrained'
    save_json(OUT/'common_mount_calibration.json',dict(fitted_on=split['train'],mapping=MAPPING,sensors=info,
        sensor_joint_indices=sensor_joint_indices(),
        R_world_from_camera=R_world_camera.tolist(),heldout_camera_frames_used=False,
        initial_reference='IMU-detected still interval at onset; reference tilt corrected per recording from its own gravity; no held-out camera fitting; six-axis yaw can drift',
        notes='Mount rotations estimated from training cameras only. Real hand twist, SMPL collar/shoulder decomposition and pelvis full orientation are not camera ground truth.'))
    return result,{sensor:np.asarray(info[sensor]['reference_up_sensor']) for sensor in result}


def prepare_imu_inputs(streams, mounts, reference_ups, axes=None, *, rate=50):
    """Build model inputs and masks from IMU streams, independently of camera labels."""
    q=np.arange(0,float(streams['duration_s']),1/rate)
    imu=np.zeros((len(q),8,6));orientation=np.zeros((len(q),8,3,3));coverage=np.ones((len(q),8),bool)
    tilt_corrections={}
    for index,sensor in enumerate(MODEL_SENSORS):
        node=MAPPING[sensor];prefix=f'n{node}_';t=streams[prefix+'time']
        tilt=Rotation.align_vectors([streams[prefix+'up']],[reference_ups[sensor]])[0].as_matrix()
        tilt_corrections[sensor]=float(np.degrees(Rotation.from_matrix(tilt).magnitude()))
        mount=tilt@mounts[sensor]
        cov=interpolation_coverage(t,q,MAX_GAP)
        saturated=streams[prefix+'saturated'];bad_times=t[saturated]
        for bad in bad_times:cov&=np.abs(q-bad)>.04
        coverage[:,index]=cov
        acc=np.stack([np.interp(q,t,streams[prefix+'acc'][:,j]) for j in range(3)],axis=1)@mount
        gyro=np.stack([np.interp(q,t,streams[prefix+'gyro'][:,j]) for j in range(3)],axis=1)@mount
        imu[:,index,:3]=filter_valid_runs(acc,cov,fs=rate)
        imu[:,index,3:]=filter_valid_runs(gyro,cov,fs=rate)
        rel=Slerp(t,Rotation.from_matrix(streams[prefix+'relative']))(np.clip(q,t[0],t[-1])).as_matrix()
        orientation[:,index]=initial_bone_world(sensor, axes)@mount.T@rel@mount
    torso_good,torso_relative_deg=relative_rotation_valid(orientation[:,6],orientation[:,7],120.)
    torso_bad=latch_invalid_after_failure(torso_good,round(.3*rate))  # .3s guard; no new known reference before next recording
    coverage[:,6]&=~torso_bad
    features=features_from(imu.astype(np.float32),orientation.astype(np.float32))
    return q, features, orientation, coverage, tilt_corrections, torso_relative_deg, torso_bad


def prepare_session(name,mounts,R_world_camera,reference_ups, *, rate=50):
    output=OUT/'prepared'/f'{name}.npz'
    with np.load(OUT/'streams'/f'{name}.npz') as streams:
        q,features,orientation,coverage,tilt_corrections,torso_relative_deg,torso_bad = prepare_imu_inputs(
            streams,mounts,reference_ups,rate=rate)
        origin=int(streams['origin_ns'])
        initial_static=streams['static_window'].tolist()
    lt,points,valid,label_origin=load_world_labels(name,R_world_camera)
    lt=lt+(label_origin-origin)*1e-9
    # Keep all tensor placeholders finite; a mask, rather than NaN*0, removes invalid labels.
    label=np.zeros((len(q),17,3));label_valid=np.zeros((len(q),17),bool)
    bracket=np.clip(np.searchsorted(lt,q),1,len(lt)-1)
    for j in range(17):
        good=valid[:,j]&np.isfinite(points[:,j]).all(-1)
        if good.sum()<3:continue
        smooth=points[:,j].copy()
        # Smooth only runs of observed labels, never fill an occluded long interval first.
        smooth=filter_valid_runs(np.nan_to_num(smooth),good,fs=1/np.median(np.diff(lt)),cutoff=6.)
        for c in range(3):label[:,j,c]=np.interp(q,lt,np.nan_to_num(smooth[:,c]))
        label_valid[:,j]=good[bracket]&good[bracket-1]&interpolation_coverage(lt,q,.075)
    usable=coverage.all(axis=1)&(q>=3.)
    ranges=contiguous_ranges(usable)
    segment=np.full(len(q),-1,np.int16)
    for k,(a,b) in enumerate(ranges):
        if b-a>=rate:segment[a:b]=k
    fragments=fragment_windows(segment>=0,5*rate,round(2.5*rate),rate)
    starts=np.array([start for start,length in fragments],dtype=np.int64)
    if not np.isfinite(features).all() or not np.isfinite(label).all():raise ValueError(f'Non-finite prepared data: {name}')
    np.savez_compressed(output,features=features,sensor_orientations=orientation.astype(np.float32),time_s=q,
        sensor_joint_indices=np.array(sensor_joint_indices(),dtype=np.int64),
        label_points=label.astype(np.float32),label_valid=label_valid,segment_id=segment,
        input_valid=coverage,window_starts=starts,meta=np.array(json.dumps(dict(mapping=MAPPING,
            window_valid_lengths=[length for start,length in fragments],minimum_intact_fragment_seconds=1.,
            tail_padding='repeat last input; no target/evaluation supervision on padded frames',
            calibration='shared training-camera mount fit + per-recording known initial N-pose',max_interpolation_gap_s=MAX_GAP,
            calibration_frames_excluded_before_s=3.,training_stride_frames=round(2.5*rate),frame_rate_hz=rate,
            gross_pelvis_chest_rotation_limit_deg=120.,gross_rotation_guard_seconds=.3,
            gross_mount_failure_policy='exclude rest of recording until next known initial calibration',
            note='Long holes masked; orientation after missing angular velocity retains uncertainty, not an exact reconstruction.'))))
    return dict(session=name,frames=len(q),usable_input_fraction=float(usable.mean()),
        training_windows=len(starts),arm_label_fraction=float(label_valid[:,[5,6,7,8,9,10]].mean()),
        initial_static_window=initial_static,mount_tilt_correction_deg=tilt_corrections,
        torso_consistency_rejected_frames=int(torso_bad.sum()),max_chest_pelvis_relative_deg=float(torso_relative_deg.max()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--streams-only',action='store_true')
    p.add_argument('--wrist-on-forearm',action='store_true');args=p.parse_args()
    if args.wrist_on_forearm:
        SMPL_AXES['left_hand']=(18,20);SMPL_AXES['right_hand']=(19,21)
    for sub in ('streams','prepared'):(OUT/sub).mkdir(parents=True,exist_ok=True)
    split=json.loads((OUT/'split.json').read_text())
    sessions = index_session_folders(ROOT/'data/sessions')
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(cache_stream,str(sessions[name])) for name in split['eligible']]
        for i,future in enumerate(as_completed(futures),1):print(f'Sensor streams {i}/{len(futures)}: {future.result()}',flush=True)
    if args.streams_only:return
    missing=[name for name in split['eligible'] if not (OUT/'labels_camera'/f'{name}.npz').exists()]
    if missing:raise RuntimeError(f'Camera labeling incomplete: {len(missing)} sessions')
    R=common_camera_frame(split);mounts,reference_ups=fit_common_mounts(split,R)
    rows=[]
    for name in split['eligible']:
        row=prepare_session(name,mounts,R,reference_ups);rows.append(row);print(json.dumps(row),flush=True)
    save_json(OUT/'prepare_summary.json',dict(sessions=rows,split_counts={k:len(split[k]) for k in ('train','validation','test')},
        source=split['source_directory'],mapping=MAPPING,max_interpolation_gap_s=MAX_GAP,
        common_mounts_fitted_on_training_only=True,camera_world_frame_fitted_on_training_only=True,
        wrist_sensor_motion_assumption='forearm' if args.wrist_on_forearm else 'hand'))


if __name__=='__main__':main()
