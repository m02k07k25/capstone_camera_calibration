from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from capstone_imu.core.imu_smpl24 import forward_kinematics
from capstone_imu.real.evaluate import TEMPLATE_OFFSETS
from capstone_imu.real.finetune import make_targets
from tools import train_real_sessions_20261118 as runner


def labelled_template(T):
    with torch.no_grad():j=forward_kinematics(torch.eye(3).expand(T,24,3,3).clone(),TEMPLATE_OFFSETS).numpy()
    p=np.zeros((T,17,3),np.float32)
    for coco,smpl in ((5,16),(6,17),(7,18),(8,19),(9,20),(10,21),(11,1),(12,2)):p[:,coco]=j[:,smpl]
    return p


class RealWindowTests(unittest.TestCase):
    def test_overlapping_training_windows_preserve_session_and_hole_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            original=runner.OUT;runner.OUT=Path(tmp);(runner.OUT/'prepared').mkdir()
            T=900;segment=np.full(T,-1,np.int16);segment[150:450]=0;segment[500:]=1
            np.savez_compressed(runner.OUT/'prepared'/'S.npz',features=np.zeros((T,96),np.float32),
                label_points=labelled_template(T),label_valid=np.ones((T,17),bool),segment_id=segment)
            try:
                tensors,records=runner.read_windows(['S'],True)
                self.assertEqual([r['start_frame'] for r in records],[150,275,400,500,625,750])
                self.assertEqual(tuple(tensors[0].shape),(6,250,96))
                for i,r in enumerate(records):
                    length=r['observed_frames']
                    self.assertTrue((segment[r['start_frame']:r['start_frame']+length]>=0).all())
                    self.assertFalse(tensors[2][i,length:].any())
                _,evaluation=runner.read_windows(['S'],False)
                self.assertEqual([r['start_frame'] for r in evaluation],[150,400,500,750])
                self.assertEqual(sum(r['observed_frames'] for r in evaluation),700)
            finally:runner.OUT=original

    def test_direction_and_elbow_metrics_are_zero_for_exact_skeleton(self):
        class IdentityModel(torch.nn.Module):
            def forward(self,x):
                return torch.tensor([1.,0,0,0,1.,0]).expand(*x.shape[:2],24,6)
        T=20;points=labelled_template(T);targets,masks=make_targets(points,np.ones((T,17),bool))
        tensors=(torch.zeros(1,T,96),torch.tensor(targets[None]),torch.tensor(masks[None],dtype=torch.float32))
        checkpoint=dict(input_mean=torch.zeros(96),input_std=torch.ones(96))
        result=runner.evaluate_windows(IdentityModel(),checkpoint,tensors,torch.device('cpu'))
        self.assertLess(result['arm_dir_deg'],.05)
        self.assertLess(result['elbow_angle_deg'],.05)


if __name__=='__main__':unittest.main()
