"""Audit the frozen AMASS split by source, full motion content, and dynamic windows."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import defaultdict,Counter
import hashlib
import json
import sys

import numpy as np
import torch

WORK=Path(__file__).resolve().parents[1]
OUT=WORK/'outputs/virtual_robust_20261118'
DATA=WORK/'outputs/amass_project_all'
BASE=WORK/'outputs/models/imu_smpl24_tcn_project_20261116_sgd_c128_overlap50_all_400ep.pt'


def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def inspect(path,split):
    with np.load(path) as z:
        rotations=z['all_local_rotations']
        body=rotations[:,1:]
        dynamic=bool(np.max(np.std(body,axis=0))>1e-3)
        row=dict(file=path.name,split=split,source=str(z['source_file'].item()),
                 group=str(z['source_group'].item()),frames=len(rotations),
                 exact_rotation_sha256=digest(rotations),
                 body_rotation_rounded_sha256=digest(np.round(body*1e5).astype(np.int32)),
                 dynamic=dynamic)
        windows=[]
        for start in range(5,len(rotations)-5-250+1,250):
            clip=rotations[start:start+250]
            if np.max(np.std(clip[:,1:],axis=0))<=1e-3:continue
            windows.append((digest(np.round(clip*1e5).astype(np.int32)),start))
    return row,windows


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    checkpoint=torch.load(BASE,map_location='cpu',weights_only=True)
    groups=checkpoint['source_group_splits'];files=checkpoint['sequence_splits']
    group_overlap={f'{a}/{b}':sorted(set(groups[a])&set(groups[b]))
                   for a,b in (('train','validation'),('train','test'),('validation','test'))}
    file_overlap={f'{a}/{b}':sorted(set(files[a])&set(files[b]))
                  for a,b in (('train','validation'),('train','test'),('validation','test'))}
    assignment={name:split for split,names in files.items() for name in names}
    rows=[];window_index=defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(inspect,DATA/name,split) for name,split in assignment.items()]
        for future in as_completed(futures):
            row,windows=future.result();rows.append(row)
            for h,start in windows:window_index[h].append(dict(file=row['file'],split=row['split'],start=start))
            if len(rows)%200==0:print(f'Audited {len(rows)}/{len(assignment)} sequences',flush=True)
    collisions={}
    for key in ('source','exact_rotation_sha256','body_rotation_rounded_sha256'):
        index=defaultdict(list)
        for row in rows:
            if key=='body_rotation_rounded_sha256' and not row['dynamic']:continue
            index[row[key]].append({k:row[k] for k in ('file','split','source','group','dynamic')})
        collisions[key]=[v for v in index.values() if len({x['split'] for x in v})>1]
    window_collisions=[v for v in window_index.values() if len({x['split'] for x in v})>1]
    confirmed=collisions['source']+collisions['exact_rotation_sha256']
    exclude_train=sorted({x['file'] for group in confirmed for x in group if x['split']=='train'})
    report=dict(base_checkpoint=str(BASE),group_overlap=group_overlap,file_overlap=file_overlap,
        source_or_content_cross_split_collisions=collisions,
        dynamic_window_cross_split_collisions=window_collisions,
        confirmed_training_files_requiring_exclusion=exclude_train,
        prior_weights_must_be_discarded_if_confirmed_leak=bool(exclude_train),
        normalization='Existing fit_input_normalization receives only training sequences; verified in source. Recompute and compare before new runs.',
        counts={split:dict(sequences=sum(r['split']==split for r in rows),groups=len(groups[split]),
                          frames=sum(r['frames'] for r in rows if r['split']==split)) for split in files},
        interpretation='Ideal SMPL-derived sensor orientation is a simulation assumption, not a cross-split duplicate. Report clean and physically perturbed sensor-input accuracy separately. Prior test has been viewed in earlier experiments; it is not a pristine first-use benchmark. Hash audit cannot certify identity aliases or approximate/time-warped duplicates across datasets.')
    (OUT/'leakage_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (OUT/'sequence_fingerprints.json').write_text(json.dumps(sorted(rows,key=lambda r:r['file']),ensure_ascii=False,indent=2)+'\n')
    (OUT/'frozen_split.json').write_text(json.dumps(dict(source_group_splits=groups,sequence_splits=files),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(group_overlap=group_overlap,file_overlap=file_overlap,
        collisions={k:len(v) for k,v in collisions.items()},dynamic_window_collisions=len(window_collisions),
        exclude_train=exclude_train,counts=report['counts']),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
