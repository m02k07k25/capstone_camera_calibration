from pathlib import Path
import tempfile
import unittest

import torch
from scipy.spatial.transform import Rotation

from capstone_imu.core.imu_orientation_fusion import OrientationFusedTCN
from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN
from capstone_imu.core.imu_smpl24 import JOINT_PARENTS, load_model_checkpoint, matrix_to_rotation_6d, rotation_6d_to_matrix


def world_rotations(local):
    out = []
    for joint, parent in enumerate(JOINT_PARENTS):
        out.append(local[:, :, joint] if parent < 0 else out[parent] @ local[:, :, joint])
    return out


class FusionTests(unittest.TestCase):
    def test_observed_global_rotations_and_unobserved_learned_rotations_are_preserved(self):
        torch.manual_seed(7)
        mean, std = torch.randn(96), torch.rand(96) + 0.5
        backbone = IMUSMPL24TCN(channels=8, dropout=0., dilations=(1,)).eval()
        fusion = OrientationFusedTCN(backbone, mean, std).eval()
        sensor = torch.tensor(Rotation.random(2*7*8, random_state=7).as_matrix(), dtype=torch.float32).reshape(2,7,8,3,3)
        raw = torch.cat((torch.randn(2,7,8,6), matrix_to_rotation_6d(sensor)), dim=-1).reshape(2,7,96)
        x = (raw-mean)/std
        with torch.no_grad():
            baseline = world_rotations(rotation_6d_to_matrix(backbone(x)))
            result = world_rotations(rotation_6d_to_matrix(fusion(x)))
        observed = dict(fusion.OBSERVED)
        for joint in range(24):
            expected = sensor[:,:,observed[joint]] if joint in observed else baseline[joint]
            torch.testing.assert_close(result[joint], expected, atol=3e-6, rtol=3e-6)

    def test_checkpoint_roundtrip_uses_the_public_loader(self):
        backbone = IMUSMPL24TCN(channels=8, dropout=0., dilations=(1,)).eval()
        mean, std = torch.zeros(96), torch.ones(96)
        model = OrientationFusedTCN(backbone, mean, std).eval()
        x = torch.randn(1,7,96)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'fusion.pt'
            torch.save({'model_config':{'architecture':model.architecture,'input_size':96,'channels':8,
                                       'dropout':0.,'dilations':[1]},
                        'input_mean':mean,'input_std':std,'model_state_dict':model.state_dict()}, path)
            loaded, _ = load_model_checkpoint(path, torch.device('cpu'))
            with torch.no_grad():
                torch.testing.assert_close(loaded(x), model(x))


if __name__ == '__main__':
    unittest.main()
