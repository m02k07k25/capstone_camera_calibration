from pathlib import Path
import tempfile
import unittest

import torch
from scipy.spatial.transform import Rotation

from capstone_imu.core.imu_smpl24 import load_model_checkpoint,matrix_to_rotation_6d
from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN,IMUSMPL24GeometryTCN


class GeometryTCNTests(unittest.TestCase):
    def test_zero_branch_preserves_pretrained_prediction_and_roundtrips(self):
        torch.manual_seed(3)
        mean,std=torch.randn(96),torch.rand(96)+.5
        baseline=IMUSMPL24TCN(channels=8,dropout=0,dilations=(1,)).eval()
        model=IMUSMPL24GeometryTCN(mean,std,channels=8,dropout=0,dilations=(1,)).eval()
        incompatible=model.load_state_dict(baseline.state_dict(),strict=False)
        self.assertFalse(incompatible.unexpected_keys)
        x=torch.randn(2,20,96)
        with torch.no_grad():torch.testing.assert_close(model(x),baseline(x),atol=0,rtol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt'
            torch.save(dict(input_mean=mean,input_std=std,model_state_dict=model.state_dict(),
                model_config=dict(architecture=model.architecture,input_size=96,channels=8,dropout=0,dilations=[1])),path)
            loaded,_=load_model_checkpoint(path,torch.device('cpu'))
            with torch.no_grad():torch.testing.assert_close(loaded(x),model(x))

    def test_relative_geometry_is_invariant_to_a_common_world_rotation(self):
        model=IMUSMPL24GeometryTCN(torch.zeros(96),torch.ones(96),channels=8,dropout=0,dilations=(1,))
        R=torch.tensor(Rotation.random(2*12*8,random_state=5).as_matrix(),dtype=torch.float32).reshape(2,12,8,3,3)
        Q=torch.tensor(Rotation.from_euler('z',73,degrees=True).as_matrix(),dtype=torch.float32)
        inertial=torch.randn(2,12,8,6)
        x=torch.cat((inertial,matrix_to_rotation_6d(R)),dim=-1).reshape(2,12,96)
        y=torch.cat((inertial,matrix_to_rotation_6d(Q@R)),dim=-1).reshape(2,12,96)
        a,b=model.geometry_features(x),model.geometry_features(y)
        # First 48 are local accel/gyro, next 6 are the intentionally global root.
        torch.testing.assert_close(a[...,:48],b[...,:48])
        torch.testing.assert_close(a[...,54:],b[...,54:],atol=8e-7,rtol=1e-5)


if __name__=='__main__':unittest.main()
