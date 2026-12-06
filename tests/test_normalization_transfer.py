import unittest
import torch

from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN,IMUSMPL24GeometryTCN
from capstone_imu.training.robust_tcn import adapt_input_normalization


class NormalizationTransferTests(unittest.TestCase):
    def test_both_temporal_and_active_geometry_paths_preserve_raw_input_predictions(self):
        torch.manual_seed(8)
        old_mean,old_std=torch.randn(96),torch.rand(96)+.3
        new_mean,new_std=torch.randn(96),torch.rand(96)+.4
        raw=torch.randn(2,20,96)
        for geometry in (False,True):
            if geometry:
                model=IMUSMPL24GeometryTCN(old_mean,old_std,channels=8,dropout=0,dilations=(1,)).eval()
                with torch.no_grad():model.geometry_projection[-1].weight.normal_(std=.01)
            else:model=IMUSMPL24TCN(channels=8,dropout=0,dilations=(1,)).eval()
            with torch.no_grad():before=model((raw-old_mean)/old_std)
            adapt_input_normalization(model,old_mean,old_std,new_mean,new_std)
            with torch.no_grad():after=model((raw-new_mean)/new_std)
            torch.testing.assert_close(after,before,atol=5e-5,rtol=2e-5)


if __name__=='__main__':unittest.main()
