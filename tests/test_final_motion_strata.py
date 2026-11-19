import unittest

import torch

from capstone_imu.core.imu_smpl24 import forward_kinematics,matrix_to_rotation_6d,rest_joints_to_offsets
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS
from capstone_imu.training.augment import axis_angle_to_matrix
from tools.final_virtual_eval_20261118 import evaluate_details,faster_upper_rotation_frames


class FinalMotionStrataTests(unittest.TestCase):
    def test_constant_pose_and_global_body_turn_do_not_change_upper_local_target_class(self):
        target=torch.eye(3).expand(1,10,24,3,3).clone()
        self.assertFalse(faster_upper_rotation_frames(target).any())
        v=torch.zeros(10,3);v[:,2]=torch.arange(10)*.02
        target[0,:,0]=axis_angle_to_matrix(v)
        self.assertFalse(faster_upper_rotation_frames(target).any())
        self.assertFalse(faster_upper_rotation_frames(target[:,:1]).any())

    def test_wrist_only_rotation_is_included_even_for_an_unobserved_hand_sensor_assumption(self):
        target=torch.eye(3).expand(1,10,24,3,3).clone()
        v=torch.zeros(10,3);v[:,2]=torch.arange(10)*.02
        target[0,:,20]=axis_angle_to_matrix(v)
        self.assertTrue(faster_upper_rotation_frames(target).all())
        target[0,:,20]=axis_angle_to_matrix(v*.1)
        self.assertFalse(faster_upper_rotation_frames(target).any())

    def test_strata_partition_all_evaluated_frames_without_changing_primary_mean(self):
        class IdentityModel(torch.nn.Module):
            def forward(self,x):return torch.tensor([1.,0,0,0,1.,0]).expand(*x.shape[:2],24,6)
        target=torch.eye(3).expand(2,10,24,3,3).clone()
        v=torch.zeros(10,3);v[:,2]=torch.arange(10)*.02
        target[0,:,20]=axis_angle_to_matrix(v)
        offsets=rest_joints_to_offsets(torch.tensor(SMPL_NEUTRAL_REST_JOINTS)).expand(2,24,3).clone()
        loader=[(torch.zeros(2,10,96),matrix_to_rotation_6d(target),forward_kinematics(target,offsets),offsets)]
        result=evaluate_details(IdentityModel(),loader,[{'source_group':'a'},{'source_group':'b'}],torch.zeros(96),torch.ones(96),torch.device('cpu'),'clean')
        fast=result['rotation_speed_strata']['faster_target_rotation'];remaining=result['rotation_speed_strata']['remaining_frames']
        self.assertEqual(fast['frames']+remaining['frames'],result['frames'])
        self.assertEqual(fast['frames'],10)
        self.assertEqual(remaining['frames'],10)
        weighted=(fast['upper_rotation_deg']*fast['frames']+remaining['upper_rotation_deg']*remaining['frames'])/result['frames']
        self.assertAlmostEqual(weighted,result['upper_rotation_deg'],places=5)


if __name__=='__main__':unittest.main()
