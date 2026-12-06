from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

import torch

from capstone_imu.core.imu_smpl24 import (forward_kinematics,load_model_checkpoint,matrix_to_rotation_6d,
    rest_joints_to_offsets)
from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS


class RobustTrainingTests(unittest.TestCase):
    def test_train_uses_only_training_and_validation_cache_and_exports_neural_geometry_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';cache.mkdir()
            mean,std=torch.zeros(96),torch.ones(96)
            features=torch.zeros(2,20,8,12)
            features[...,6:12]=torch.tensor((1.,0,0,0,1.,0))
            local=torch.eye(3).expand(2,20,24,3,3).clone()
            offsets=rest_joints_to_offsets(torch.tensor(SMPL_NEUTRAL_REST_JOINTS)).expand(2,24,3).clone()
            payload=dict(input_mean=mean,input_std=std,tensors=(features.flatten(-2),matrix_to_rotation_6d(local),
                forward_kinematics(local,offsets),offsets))
            for name in ('train','validation'):torch.save(payload,cache/(name+'.pt'))
            # There deliberately is no test.pt: fitting must not open test data.
            model=IMUSMPL24TCN(channels=8,dropout=0,dilations=(1,))
            base=root/'base.pt'
            torch.save(dict(model_state_dict=model.state_dict(),input_mean=mean,input_std=std,
                model_config=dict(architecture=model.architecture,input_size=96,channels=8,dropout=0,dilations=[1]),
                source_group_splits={'train':['a'],'validation':['b'],'test':['c']},
                sequence_splits={'train':['a.npz'],'validation':['b.npz'],'test':['c.npz']}),base)
            output=root/'trained.pt'
            result=subprocess.run([sys.executable,'-m','capstone_imu.training.robust_tcn','--cache',str(cache),
                '--base',str(base),'--output',str(output),'--epochs','2','--geometry','--device','cpu',
                '--rot-max-deg','10','--wobble-max-deg','3'],
                cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            loaded,checkpoint=load_model_checkpoint(output,torch.device('cpu'))
            self.assertTrue(checkpoint['training_complete'])
            self.assertEqual(checkpoint['completed_epochs'],2)
            self.assertFalse(checkpoint['provenance']['test_used_during_training_or_selection'])
            self.assertTrue(checkpoint['provenance']['neural_outputs_only'])
            self.assertIn('best_clean_model_state_dict',checkpoint)
            with torch.no_grad():self.assertTrue(torch.isfinite(loaded(features.flatten(-2))).all())
            # A forearm-specific objective must still train all local outputs and
            # export a normal inference checkpoint without opening test.pt.
            command=list(result.args);weighted=root/'forearm_objective.pt'
            command[command.index('--output')+1]=str(weighted)
            command+=['--wrist-rotation-weight','1','--global-joints','0','9','16','17','18','19']
            result=subprocess.run(command,cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            _,configured=load_model_checkpoint(weighted,torch.device('cpu'))
            self.assertEqual(configured['robust_training_config']['wrist_rotation_weight'],1.)
            self.assertEqual(configured['robust_training_config']['global_joints'],[0,9,16,17,18,19])
            self.assertEqual(configured['model_config'],checkpoint['model_config'])


if __name__=='__main__':unittest.main()
