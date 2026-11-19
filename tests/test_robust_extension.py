"""A split run must follow the same SGD, dropout and augmentation trajectory."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from capstone_imu.core.imu_smpl24 import forward_kinematics,matrix_to_rotation_6d,rest_joints_to_offsets
from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS


class RobustExtensionTests(unittest.TestCase):
    def test_extension_matches_uninterrupted_training_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=root/'cache';cache.mkdir()
            torch.manual_seed(71)
            mean,std=torch.zeros(96),torch.ones(96)
            features=.1*torch.randn(3,20,8,12)
            features[...,6:12]=torch.tensor((1.,0,0,0,1.,0))
            local=torch.eye(3).expand(3,20,24,3,3).clone()
            offsets=rest_joints_to_offsets(torch.tensor(SMPL_NEUTRAL_REST_JOINTS)).expand(3,24,3).clone()
            payload=dict(input_mean=mean,input_std=std,tensors=(features.flatten(-2),matrix_to_rotation_6d(local),
                forward_kinematics(local,offsets),offsets))
            for name in ('train','validation'):torch.save(payload,cache/(name+'.pt'))
            model=IMUSMPL24TCN(channels=8,dropout=.2,dilations=(1,));base=root/'base.pt'
            torch.save(dict(model_state_dict=model.state_dict(),input_mean=mean,input_std=std,
                model_config=dict(architecture=model.architecture,input_size=96,channels=8,dropout=.2,dilations=[1]),
                source_group_splits={'train':['a'],'validation':['b'],'test':['c']},
                sequence_splits={'train':['a.npz'],'validation':['b.npz'],'test':['c.npz']}),base)
            common=[sys.executable,'-m','capstone_imu.training.robust_tcn','--cache',str(cache),
                '--base',str(base),'--geometry','--device','cpu','--rot-max-deg','10',
                '--wobble-max-deg','3','--noise-frac','.02','--yaw']
            def run(output,epochs,*extra):
                return subprocess.run([*common,'--output',str(output),'--epochs',str(epochs),*extra],
                    cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
            uninterrupted,initial,extended=(root/name for name in ('full.pt','initial.pt','extended.pt'))
            for output,epochs in ((uninterrupted,4),(initial,2)):
                result=run(output,epochs)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            source_digest=hashlib.sha256(initial.read_bytes()).hexdigest()
            result=run(extended,4,'--extend-from',str(initial))
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('Extending at epoch 3/4',result.stdout)
            expected=torch.load(uninterrupted,map_location='cpu',weights_only=True)
            actual=torch.load(extended,map_location='cpu',weights_only=True)
            original=torch.load(initial,map_location='cpu',weights_only=True)
            self.assertEqual(actual['training_history'][:2],original['training_history'])
            self.assertEqual(actual['completed_epochs'],4)
            self.assertTrue(actual['training_complete'])
            self.assertFalse(actual['provenance']['optimizer_reset'])
            self.assertEqual(actual['continuation_chain'][-1]['source_sha256'],source_digest)
            self.assertEqual(hashlib.sha256(initial.read_bytes()).hexdigest(),source_digest)
            for key,value in expected['latest_model_state_dict'].items():
                torch.testing.assert_close(actual['latest_model_state_dict'][key],value,rtol=0,atol=0)
            for key,value in expected['optimizer_state_dict']['state'].items():
                torch.testing.assert_close(actual['optimizer_state_dict']['state'][key]['momentum_buffer'],
                                           value['momentum_buffer'],rtol=0,atol=0)
            torch.testing.assert_close(actual['augment_state']['generator_state'],expected['augment_state']['generator_state'],rtol=0,atol=0)
            result=run(root/'changed.pt',4,'--extend-from',str(initial),'--learning-rate','.002')
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Extension may change only',result.stderr)


if __name__=='__main__':unittest.main()
