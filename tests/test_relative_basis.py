import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from capstone_imu.core.imu_smpl24 import (forward_kinematics,load_model_checkpoint,matrix_to_rotation_6d,
    rest_joints_to_offsets)
from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN,IMUSMPL24GeometryTCN
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS
from capstone_imu.training.augment import axis_angle_to_matrix
from capstone_imu.training.robust_tcn import initialize_relative_rotation_basis


class RelativeBasisTests(unittest.TestCase):
    def test_basis_exposes_relative_rotations_but_preserves_pretrained_output_and_trainable_parameters(self):
        torch.manual_seed(19);mean,std=torch.zeros(96),torch.ones(96)
        base=IMUSMPL24TCN(channels=128,dropout=0,dilations=(1,)).eval()
        model=IMUSMPL24GeometryTCN(mean,std,channels=128,dropout=0,dilations=(1,)).eval()
        model.load_state_dict(base.state_dict(),strict=False)
        count=sum(p.numel() for p in model.parameters());initialize_relative_rotation_basis(model)
        raw=torch.randn(2,20,8,12)
        raw[...,6:12]=matrix_to_rotation_6d(axis_angle_to_matrix(torch.randn(2,20,8,3)*.4))
        x=raw.flatten(-2);features=model.geometry_features(x)
        hidden=model.geometry_projection[1](model.geometry_projection[0](features))
        torch.testing.assert_close(hidden[...,:48]-hidden[...,48:96],features[...,48:],atol=2e-7,rtol=2e-6)
        torch.testing.assert_close(model(x),base(x),rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()),count)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        model(x).square().mean().backward()
        self.assertTrue(torch.isfinite(model.geometry_projection[-1].weight.grad).all())
        self.assertGreater(float(model.geometry_projection[-1].weight.grad.abs().sum()),0.)
        with torch.no_grad():model.geometry_projection[-1].bias[0]=.01
        with self.assertRaisesRegex(ValueError,'fresh'):initialize_relative_rotation_basis(model)

    def test_paired_initialization_trains_and_public_loader_roundtrips_without_test_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=root/'cache';cache.mkdir();mean,std=torch.zeros(96),torch.ones(96)
            features=torch.zeros(2,20,8,12);features[...,6:12]=torch.tensor((1.,0,0,0,1.,0))
            local=torch.eye(3).expand(2,20,24,3,3).clone()
            offsets=rest_joints_to_offsets(torch.tensor(SMPL_NEUTRAL_REST_JOINTS)).expand(2,24,3).clone()
            payload=dict(input_mean=mean,input_std=std,tensors=(features.flatten(-2),matrix_to_rotation_6d(local),
                forward_kinematics(local,offsets),offsets))
            for name in ('train','validation'):torch.save(payload,cache/(name+'.pt'))
            model=IMUSMPL24TCN(channels=96,dropout=0,dilations=(1,));base=root/'base.pt';output=root/'trained.pt'
            torch.save(dict(model_state_dict=model.state_dict(),input_mean=mean,input_std=std,
                model_config=dict(architecture=model.architecture,input_size=96,channels=96,dropout=0,dilations=[1]),
                source_group_splits={'train':['a'],'validation':['b'],'test':['c']},
                sequence_splits={'train':['a.npz'],'validation':['b.npz'],'test':['c.npz']}),base)
            result=subprocess.run([sys.executable,'-m','capstone_imu.training.robust_tcn',
                '--cache',str(cache),'--base',str(base),'--output',str(output),'--epochs','1',
                '--geometry','--geometry-init','paired_rotations','--device','cpu'],
                cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            loaded,checkpoint=load_model_checkpoint(output,torch.device('cpu'))
            self.assertEqual(checkpoint['model_config']['geometry_initialization'],'paired_rotations')
            self.assertFalse(checkpoint['provenance']['test_used_during_training_or_selection'])
            with torch.no_grad():self.assertTrue(torch.isfinite(loaded(features.flatten(-2))).all())


if __name__=='__main__':unittest.main()
