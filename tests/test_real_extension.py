"""Real-data continuation keeps the original teacher and never opens test data."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from capstone_imu.core.imu_smpl24 import JOINT_NAMES,SENSOR_NAMES,forward_kinematics
from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24GeometryTCN
from capstone_imu.real.evaluate import TEMPLATE_OFFSETS


class RealExtensionTests(unittest.TestCase):
    def test_continuation_preserves_teacher_optimizer_source_and_full_rng_trajectory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data';(data/'prepared').mkdir(parents=True)
            split=dict(train=['train'],validation=['val'],test=['unopened_test'])
            (data/'split.json').write_text(json.dumps(split))
            for name in ('prepare_summary.json','common_mount_calibration.json'):(data/name).write_text('{}')
            torch.manual_seed(8);mean,std=torch.zeros(96),torch.ones(96)
            model=IMUSMPL24GeometryTCN(mean,std,channels=8,dropout=.2,dilations=(1,))
            base=root/'virtual.pt'
            torch.save(dict(model_state_dict=model.state_dict(),input_mean=mean,input_std=std,
                model_config=dict(architecture=model.architecture,input_size=96,channels=8,dropout=.2,dilations=[1]),
                sensor_names=list(SENSOR_NAMES),joint_names=list(JOINT_NAMES)),base)
            T=300
            with torch.no_grad():joints=forward_kinematics(torch.eye(3).expand(T,24,3,3).clone(),TEMPLATE_OFFSETS).numpy()
            points=np.zeros((T,17,3),np.float32)
            for coco,smpl in ((5,16),(6,17),(7,18),(8,19),(9,20),(10,21),(11,1),(12,2)):points[:,coco]=joints[:,smpl]
            features=.05*np.random.default_rng(8).normal(size=(T,8,12)).astype(np.float32)
            features[...,6:12]=[1,0,0,0,1,0]
            for name in ('train','val'):
                np.savez_compressed(data/'prepared'/f'{name}.npz',features=features.reshape(T,96),
                    label_points=points,label_valid=np.ones((T,17),bool),segment_id=np.zeros(T,np.int16))
            # There is deliberately no test prepared file.
            program="import sys; from pathlib import Path; from tools import train_real_sessions_20261118 as r; r.OUT=Path(sys.argv.pop(1)); r.main()"
            def run(output,epochs,*extra):
                return subprocess.run([sys.executable,'-c',program,str(data),'--base',str(base),
                    '--output',str(output),'--epochs',str(epochs),'--device','cpu','--defer-test',*extra],
                    cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
            full,initial,extended=(root/name for name in ('full.pt','initial.pt','extended.pt'))
            for path,epochs in ((full,4),(initial,2)):
                result=run(path,epochs);self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            initial_pending=json.loads((data/'real_training_results_pending_test.json').read_text())
            digest=hashlib.sha256(initial.read_bytes()).hexdigest()
            result=run(extended,4,'--extend-from',str(initial))
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            expected=torch.load(full,map_location='cpu',weights_only=True)
            actual=torch.load(extended,map_location='cpu',weights_only=True)
            old=torch.load(initial,map_location='cpu',weights_only=True)
            self.assertEqual(actual['real_training_history'][:2],old['real_training_history'])
            self.assertEqual(actual['real_completed_epochs'],4)
            self.assertEqual(actual['real_finetune']['base'],str(base))
            self.assertEqual(hashlib.sha256(initial.read_bytes()).hexdigest(),digest)
            self.assertFalse(actual['real_continuation'][-1]['optimizer_reset'])
            self.assertTrue(actual['real_continuation'][-1]['rng_policy'].startswith('restored'))
            for key,value in expected['latest_model_state_dict'].items():
                torch.testing.assert_close(actual['latest_model_state_dict'][key],value,rtol=0,atol=0)
            for key,value in expected['optimizer_state_dict']['state'].items():
                torch.testing.assert_close(actual['optimizer_state_dict']['state'][key]['momentum_buffer'],
                                           value['momentum_buffer'],rtol=0,atol=0)
            torch.testing.assert_close(actual['yaw_rng_state'],expected['yaw_rng_state'],rtol=0,atol=0)
            # Legacy checkpoints restore the available augmentation state but
            # explicitly report reseeding of missing dropout/yaw RNG states.
            legacy=root/'legacy.pt';legacy_payload=dict(old)
            for key in ('torch_rng_state','cuda_rng_state_all','yaw_rng_state','preprocessing_sha256'):legacy_payload.pop(key)
            torch.save(legacy_payload,legacy);initial_pending['model']=str(legacy)
            (data/'real_training_results_pending_test.json').write_text(json.dumps(initial_pending))
            result=run(root/'legacy_extended.pt',3,'--extend-from',str(legacy))
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            resumed=torch.load(root/'legacy_extended.pt',map_location='cpu',weights_only=True)
            self.assertTrue(resumed['real_continuation'][-1]['rng_policy'].startswith('legacy source'))
            self.assertEqual(resumed['real_completed_epochs'],3)
            # A different preprocessing fingerprint must be rejected before any fit.
            (data/'prepare_summary.json').write_text('{"changed":true}')
            result=run(root/'changed.pt',4,'--extend-from',str(initial))
            self.assertNotEqual(result.returncode,0)
            self.assertIn('changes preprocessing',result.stderr)


if __name__=='__main__':unittest.main()
