"""CPU-only cache build, using the audited frozen split and training-only scaling."""
from pathlib import Path
import json
import sys
import argparse

import numpy as np
import torch

WORK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(WORK))
from capstone_imu.training.trainer import (SequenceInfo,SequenceWindowDataset,CachedWindowDataset,
                                          make_windows,fit_input_normalization)

OUT=WORK/'outputs/virtual_robust_20261118'
DATA=WORK/'outputs/amass_project_backpelvis_all'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,default=DATA)
    parser.add_argument('--cache-name',default='cache');args=parser.parse_args()
    data_dir=args.data_dir
    audit=json.loads((OUT/'leakage_audit.json').read_text())
    if audit['confirmed_training_files_requiring_exclusion']:
        raise RuntimeError('Confirmed duplicate exposure requires a fresh split/from-scratch run; do not warm-start')
    manifest=json.loads((data_dir/'resynth_manifest.json').read_text())
    if manifest['failed'] or manifest['sequences']!=4311:raise RuntimeError('Incomplete regenerated dataset')
    frozen=json.loads((OUT/'frozen_split.json').read_text())
    fingerprint={r['file']:r for r in json.loads((OUT/'sequence_fingerprints.json').read_text())}
    splits={name:[SequenceInfo(data_dir/file,fingerprint[file]['group'],fingerprint[file]['frames'])
                  for file in files] for name,files in frozen['sequence_splits'].items()}
    cache=OUT/args.cache_name;cache.mkdir(exist_ok=True)
    normalizer=cache/'normalization.pt'
    if normalizer.exists():
        saved=torch.load(normalizer,map_location='cpu',weights_only=True)
        mean,std=saved['mean'].numpy(),saved['std'].numpy()
    else:
        mean,std=fit_input_normalization(splits['train'])
        torch.save(dict(mean=torch.from_numpy(mean),std=torch.from_numpy(std),
            fitted_on='train only',source_sequences=[s.path.name for s in splits['train']]),normalizer)
    config=dict(data_dir=str(data_dir),sensor_placement=manifest['placement'],window_size=250,boundary_trim=5,train_stride=125,evaluation_stride=250,
                target_windows=0,normalization='all training-source frames, no validation/test frames',splits={})
    for name,rows in splits.items():
        records=make_windows(rows,250,5,125 if name=='train' else 250)
        path=cache/(name+'.pt')
        if not path.exists():
            source=SequenceWindowDataset(rows,records,250,5,mean,std)
            values=CachedWindowDataset(source)
            payload=dict(tensors=values.tensors,records=[dict(sequence_file=rows[r.sequence_index].path.name,
                source_group=rows[r.sequence_index].group,start_frame=r.start) for r in records],
                input_mean=torch.from_numpy(mean),input_std=torch.from_numpy(std))
            temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)
            del values,source,payload
        config['splits'][name]=dict(sequences=len(rows),groups=len({s.group for s in rows}),windows=len(records),cache=str(path))
        print(name,config['splits'][name],flush=True)
    (OUT/(args.cache_name+'_config.json')).write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    print('All uncapped frozen-split windows cached',flush=True)


if __name__=='__main__':main()
