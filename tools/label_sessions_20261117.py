"""Generate full-frame camera labels and a fixed session-disjoint experiment split."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time

import cv2
import numpy as np

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parents[1]
sys.path.insert(0, str(WORK))
from capstone_imu.real.video_pose2d import select_main_person
from capstone_imu.real.session import index_session_folders

OUT = WORK / 'outputs/real_multisession_20261117'
SESSIONS = ROOT / 'data/sessions'
MODEL = WORK / 'outputs/weights/yolo26x-pose.pt'


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def make_split(sessions):
    path = OUT / 'split.json'
    if path.exists():
        return json.loads(path.read_text())
    all_sessions = [sessions[name] for name in sorted(sessions)]
    required = ('imu_raw.csv','camera_a.avi','camera_b.avi','camera_a_frames.csv','camera_b_frames.csv','session.json')
    eligible = [s.name for s in all_sessions if all((s/f).is_file() for f in required)]
    rng = np.random.default_rng(20261117)
    split = dict(train=[], validation=[], test=[])
    blocks = []
    # Six consecutive recordings form a collection block, not a claimed action class.
    # Keep held-out sessions in every block; all frame windows inherit this assignment.
    for i in range(0, len(all_sessions), 6):
        block = [s.name for s in all_sessions[i:i+6] if s.name in eligible]
        if len(block) < 3:
            raise ValueError('Too few complete sessions in a collection block')
        rng.shuffle(block)
        split['validation'].append(block[0]); split['test'].append(block[1]);split['train'].extend(block[2:])
        blocks.append(block)
    split.update(seed=20261117, source_directory=str(SESSIONS), eligible=eligible,
        excluded=[dict(session=s.name,missing=[f for f in required if not (s/f).exists()])
                  for s in all_sessions if s.name not in eligible],
        collection_blocks=blocks,
        notes='Same wearer and unchanged mounts confirmed by user. Collection blocks are chronological groups of six, not verified motion classes. All metadata actions are shoulder_flexion. No session crosses splits. Mount calibration uses training sessions only; each recording begins with a known N-pose.')
    save_json(path, split)
    return split


def pose_video(model, folder, camera):
    output = OUT / 'pose2d' / f'{folder.name}_{camera}.npz'
    video = folder / f'camera_{camera}.avi'
    with (folder/f'camera_{camera}_frames.csv').open(newline='') as f:
        expected = sum(1 for _ in csv.DictReader(f))
    if output.exists():
        with np.load(output) as old:
            if len(old['keypoints']) == expected and int(old['source_bytes']) == video.stat().st_size:
                return
        raise RuntimeError(f'Existing label cache does not match source: {output}')
    capture=cv2.VideoCapture(str(video)); cv2.setNumThreads(2)
    if not capture.isOpened(): raise RuntimeError(f'Cannot open {video}')
    keypoints=np.full((expected,17,3),np.nan,np.float32)
    boxes=np.full((expected,5),np.nan,np.float32)
    counts=np.zeros(expected,np.int16);previous=None;index=0;started=time.monotonic()
    while True:
        frames=[]
        for _ in range(8):
            ok, frame=capture.read()
            if not ok: break
            frames.append(frame)
        if not frames: break
        results=model.predict(frames,imgsz=960,conf=.35,device='0',quantize=16,verbose=False,max_det=4)
        for result in results:
            if index >= expected:raise RuntimeError(f'Video longer than CSV: {video}')
            if result.boxes is not None and len(result.boxes) and result.keypoints is not None:
                b=result.boxes.xyxy.cpu().numpy();s=result.boxes.conf.cpu().numpy();k=result.keypoints.data.cpu().numpy()
                chosen=select_main_person(b,s,previous)
                keypoints[index]=k[chosen];boxes[index,:4]=b[chosen];boxes[index,4]=s[chosen]
                counts[index]=len(b);previous=(b[chosen,:2]+b[chosen,2:])/2
            index+=1
    capture.release()
    if index!=expected:raise RuntimeError(f'Video/CSV frame mismatch: {video}: {index} != {expected}')
    temporary=output.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,keypoints=keypoints,boxes=boxes,person_count=counts,
        source_bytes=np.array(video.stat().st_size),model=np.array(str(MODEL)),imgsz=np.array(960),
        image_size=np.array((1920,1080)))
    temporary.replace(output)
    print(json.dumps(dict(stage='pose2d',session=folder.name,camera=camera,frames=index,
        seconds=round(time.monotonic()-started,1),detected_fraction=float(np.isfinite(keypoints[:,0,0]).mean()))),flush=True)


def camera_times(folder,camera,origin):
    with (folder/f'camera_{camera}_frames.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    return (np.array([int(r['grab_end_ns']) for r in rows],np.int64)-origin)*1e-9


def triangulate(folder):
    output=OUT/'labels_camera'/f'{folder.name}.npz'
    if output.exists():return
    metadata=json.loads((folder/'session.json').read_text());origin=metadata['start_monotonic_ns']
    ta=camera_times(folder,'a',origin);tb=camera_times(folder,'b',origin)
    ka=np.load(OUT/'pose2d'/f'{folder.name}_a.npz')['keypoints']
    kb=np.load(OUT/'pose2d'/f'{folder.name}_b.npz')['keypoints']
    # Interpolate camera B detections to A's actual timestamps, never AVI playback time.
    idx=np.clip(np.searchsorted(tb,ta),1,len(tb)-1)
    alpha=(ta-tb[idx-1])/np.maximum(tb[idx]-tb[idx-1],1e-9)
    interp=kb[idx-1,:,:2]*(1-alpha[:,None,None])+kb[idx,:,:2]*alpha[:,None,None]
    conf=np.minimum(ka[:,:,2],np.minimum(kb[idx-1,:,2],kb[idx,:,2]))
    inside=(ta>=tb[0])&(ta<=tb[-1])&((tb[idx]-tb[idx-1])<.075)
    with np.load(folder/'calibration_stereo.npz') as c:
        pa,pb=c['projection_a'],c['projection_b']
        xa=cv2.undistortPoints(ka[:,:,:2].reshape(-1,1,2).astype(np.float64),c['camera_matrix_a'],c['dist_coeffs_a'],R=c['rectification_a'],P=pa[:,:3]).reshape(-1,2)
        xb=cv2.undistortPoints(interp.reshape(-1,1,2).astype(np.float64),c['camera_matrix_b'],c['dist_coeffs_b'],R=c['rectification_b'],P=pb[:,:3]).reshape(-1,2)
    homogeneous=cv2.triangulatePoints(pa,pb,xa.T,xb.T).T
    xyz=homogeneous[:,:3]/homogeneous[:,3:4]
    h=np.concatenate([xyz,np.ones((len(xyz),1))],axis=1)
    qa=h@pa.T;qb=h@pb.T
    err=np.maximum(np.linalg.norm(qa[:,:2]/qa[:,2:3]-xa,axis=1),np.linalg.norm(qb[:,:2]/qb[:,2:3]-xb,axis=1)).reshape(len(ta),17)
    points=(xyz.reshape(len(ta),17,3)/1000).astype(np.float32)
    valid=(conf>=.5)&inside[:,None]&(err<8)&np.isfinite(points).all(-1)&(points[:,:,2]>.3)&(points[:,:,2]<10)
    # Reject gross arm-length outliers without forcing a fixed subject skeleton.
    for a,b in ((5,7),(7,9),(6,8),(8,10)):
        length=np.linalg.norm(points[:,a]-points[:,b],axis=1)
        pair=valid[:,a]&valid[:,b]
        median=np.median(length[pair]) if pair.any() else np.nan
        good=(length>.12)&(length<.6)&(np.abs(length-median)<.12)
        valid[:,a]&=good;valid[:,b]&=good
    np.savez_compressed(output,time_s=ta,points_camera=points,valid=valid,
        confidence=conf,reprojection_error_px=err,origin_ns=np.array(origin,dtype=np.int64))
    print(json.dumps(dict(stage='triangulate',session=folder.name,frames=len(ta),
        arm_valid_fraction=float(valid[:,[5,6,7,8,9,10]].mean()))),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for sub in ('pose2d','labels_camera'): (OUT/sub).mkdir(exist_ok=True)
    sessions = index_session_folders(SESSIONS)
    split=make_split(sessions);save_json(OUT/'label_config.json',dict(model=str(MODEL),imgsz=960,batch=8,
        frame_stride=1,confidence=.5,max_reprojection_px=8,max_b_bracket_gap_s=.075,
        camera_timing='grab_end_ns, B interpolated to A timestamps',model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest()))
    from ultralytics import YOLO
    model=YOLO(str(MODEL))
    for index,session in enumerate(split['eligible']):
        folder=sessions[session]
        for camera in ('a','b'):pose_video(model,folder,camera)
        triangulate(folder)
        save_json(OUT/'label_progress.json',dict(completed=index+1,total=len(split['eligible']),last=session))
    save_json(OUT/'label_complete.json',dict(sessions=len(split['eligible']),videos=2*len(split['eligible'])))


if __name__=='__main__':main()
