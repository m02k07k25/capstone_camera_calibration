"""Check prepared input coverage and TRAIN-only calibration before real fitting.

No model is scored, and held-out camera coordinates never enter calibration.
Held-out input/label availability masks are counted to disclose evaluation coverage.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

WORK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(WORK))
from capstone_imu.real.prepare import world_from_npose
from capstone_imu.real.windowing import fragment_windows

OUT=WORK/'outputs/real_multisession_20261117'


def main():
    split=json.loads((OUT/'split.json').read_text())
    calibration=json.loads((OUT/'common_mount_calibration.json').read_text())
    groups=[set(split[k]) for k in ('train','validation','test')]
    if any(groups[a]&groups[b] for a,b in ((0,1),(0,2),(1,2))):raise ValueError('Session split intersection')
    if set.union(*groups)!=set(split['eligible']):raise ValueError('Incomplete session split')
    if set(calibration['fitted_on'])!=groups[0] or calibration['heldout_camera_frames_used']:
        raise ValueError('Mount calibration sources must be training sessions only')
    expected=np.asarray(calibration['sensor_joint_indices'])
    for sensor,stats in calibration['sensors'].items():
        r=np.asarray(stats['R_bone_to_sensor'])
        if not np.isfinite(r).all() or not np.allclose(r.T@r,np.eye(3),atol=1e-5) or np.linalg.det(r)<.999:
            raise ValueError(f'Invalid mounting rotation: {sensor}')
    rows=[];summary={}
    for group in ('train','validation','test'):
        frames=usable=potential_windows=observed_window_frames=0
        for name in split[group]:
            with np.load(OUT/'prepared'/f'{name}.npz') as z:
                if not np.array_equal(z['sensor_joint_indices'],expected):raise ValueError('Prepared sensor assignment differs from calibration')
                if not np.isfinite(z['features']).all():raise ValueError(f'Nonfinite features: {name}')
                valid=z['segment_id']>=0
                windows=fragment_windows(valid,250,125 if group=='train' else 250,50)
                masks=z['label_valid'];bone_masks=np.stack([masks[:,a]&masks[:,b] for a,b in ((5,7),(7,9),(6,8),(8,10))],axis=1)
                row=dict(session=name,split=group,frames=len(valid),usable_input_frames=int(valid.sum()),
                    input_only_potential_windows=len(windows),observed_window_frames=sum(n for _,n in windows),
                    arm_bone_label_fraction_on_usable_inputs=float(bone_masks[valid].mean()) if valid.any() else 0.)
                rows.append(row);frames+=len(valid);usable+=row['usable_input_frames']
                potential_windows+=len(windows);observed_window_frames+=row['observed_window_frames']
        if not potential_windows:raise ValueError(f'No usable input windows: {group}')
        summary[group]=dict(sessions=len(split[group]),total_frames=frames,usable_input_frames=usable,
            unique_usable_input_minutes=usable/50/60,input_only_potential_windows=potential_windows,
            observed_window_frames=observed_window_frames,usable_input_fraction=usable/frames)
    rotations=[];used=[];skipped=[]
    for name in split['train']:
        with np.load(OUT/'labels_camera'/f'{name}.npz') as z,np.load(OUT/'streams'/f'{name}.npz') as stream:
            start,end=stream['static_window'];shift=(int(stream['origin_ns'])-int(z['origin_ns']))*1e-9
            static=(max(float(z['time_s'][0]),start+shift),end+shift)
            if static[1]-static[0]<.15:skipped.append(name);continue
            try:r,_=world_from_npose(z['points_camera'],z['valid'],z['time_s'],static)
            except ValueError:skipped.append(name);continue
            if not np.isfinite(r).all():skipped.append(name);continue
            rotations.append(r);used.append(name)
    if not rotations:raise ValueError('No valid TRAIN initial camera reference')
    r=Rotation.from_matrix(np.stack(rotations));mean=r.mean();angles=np.degrees((mean.inv()*r).magnitude())
    warnings=[]
    if angles.max()>15:warnings.append('TRAIN initial camera-frame spread exceeds15deg; inspect initial-facing assumption before fitting')
    report=dict(split_summary=summary,sessions=rows,model_test_scored=False,
        training_camera_frame=dict(used=used,skipped=skipped,heldout_sources_used=False,
            median_deviation_deg=float(np.median(angles)),p90_deviation_deg=float(np.percentile(angles,90)),
            maximum_deviation_deg=float(angles.max()),per_session_deviation_deg=dict(zip(used,angles.tolist()))),
        mount_fit_statistics={k:{key:value for key,value in v.items() if key not in ('R_bone_to_sensor','reference_up_sensor')}
                              for k,v in calibration['sensors'].items()},warnings=warnings,
        preprocessing_sha256={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest()
            for name in ('split.json','prepare_summary.json','common_mount_calibration.json')},
        note='Input-only window counts precede camera-mask quality selection by the trainer. Training overlap repeats observed frames; unique minutes do not. No held-out pose error or mounting fit is computed here.')
    (OUT/'preparation_quality_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(split_summary=summary,training_camera_frame=report['training_camera_frame'],warnings=warnings)),flush=True)


if __name__=='__main__':main()
