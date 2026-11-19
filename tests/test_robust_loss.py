import unittest
import torch

from capstone_imu.core.imu_smpl24 import forward_kinematics,rest_joints_to_offsets,rotation_6d_to_matrix
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS
from capstone_imu.training.augment import axis_angle_to_matrix
from capstone_imu.training.robust_tcn import supervised_pose_loss
from capstone_imu.training.trainer import evaluate
from capstone_imu.core.imu_smpl24 import matrix_to_rotation_6d


class RobustLossTests(unittest.TestCase):
    def setUp(self):
        self.identity=torch.eye(3).expand(1,4,24,3,3).clone()
        self.offsets=rest_joints_to_offsets(torch.from_numpy(SMPL_NEUTRAL_REST_JOINTS))
        self.positions=forward_kinematics(self.identity,self.offsets)

    def test_exact_pose_has_zero_loss(self):
        value=supervised_pose_loss(self.identity,self.identity,self.positions,self.offsets)
        self.assertAlmostEqual(float(value),0.,places=6)

    def test_arm_rotation_has_four_times_the_weight_of_a_lower_joint(self):
        arm=self.identity.clone();lower=self.identity.clone()
        rotation=axis_angle_to_matrix(torch.tensor([0.,0.,.3]))
        arm[:,:,18]=rotation;lower[:,:,4]=rotation
        a=supervised_pose_loss(arm,self.identity,self.positions,self.offsets,4.,0.,0.)
        b=supervised_pose_loss(lower,self.identity,self.positions,self.offsets,4.,0.,0.)
        self.assertAlmostEqual(float(a/b),4.,places=5)

    def test_gradients_through_rotation_and_fk_are_finite(self):
        x=torch.randn(1,4,24,6,requires_grad=True)
        loss=supervised_pose_loss(rotation_6d_to_matrix(x),self.identity,self.positions,self.offsets)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()),0.)

    def test_reducing_unobserved_wrist_rotation_weight_preserves_fk_position_supervision(self):
        pred=self.identity.clone();pred[:,:,18]=axis_angle_to_matrix(torch.tensor([0.,0.,.3]))
        pred[:,:,20]=axis_angle_to_matrix(torch.tensor([.4,0.,0.]))
        fk_terms=[]
        for weight in (None,1.):
            full=supervised_pose_loss(pred,self.identity,self.positions,self.offsets,4.,0.,10.,wrist_rotation_weight=weight)
            local=supervised_pose_loss(pred,self.identity,self.positions,self.offsets,4.,0.,0.,wrist_rotation_weight=weight)
            fk_terms.append(full-local)
        self.assertGreater(float(fk_terms[0]),0.)
        torch.testing.assert_close(fk_terms[0],fk_terms[1])

    def test_forearm_auxiliary_retains_local_hand_supervision_without_unobserved_global_hand_term(self):
        pred=self.identity.clone();pred[:,:,20]=axis_angle_to_matrix(torch.tensor([.4,0.,0.]))
        local=supervised_pose_loss(pred,self.identity,self.positions,self.offsets,4.,0.,0.,wrist_rotation_weight=1.)
        observed=supervised_pose_loss(pred,self.identity,self.positions,self.offsets,4.,.5,0.,
            wrist_rotation_weight=1.,global_joints=(0,9,16,17,18,19))
        default=supervised_pose_loss(pred,self.identity,self.positions,self.offsets,4.,.5,0.,wrist_rotation_weight=1.)
        self.assertGreater(float(local),0.)
        torch.testing.assert_close(local,observed)
        self.assertGreater(float(default),float(observed))

    def test_padded_tail_does_not_contribute_to_pose_loss_or_metrics(self):
        pred=self.identity.clone()
        pred[:,2:,16]=axis_angle_to_matrix(torch.tensor([0.,0.,.8]))
        valid=torch.tensor([[True,True,False,False]])
        without_padding=supervised_pose_loss(pred[:,:2],self.identity[:,:2],self.positions[:,:2],self.offsets)
        with_padding=supervised_pose_loss(pred,self.identity,self.positions,self.offsets,valid=valid)
        torch.testing.assert_close(with_padding,without_padding)
        model=torch.nn.Identity()
        sample=(matrix_to_rotation_6d(pred),matrix_to_rotation_6d(self.identity),self.positions,self.offsets)
        masked=evaluate(model,[(*sample,valid)],torch.device('cpu'),arm_direction=True)
        reference=evaluate(model,[(sample[0][:,:2],sample[1][:,:2],sample[2][:,:2],sample[3])],
                           torch.device('cpu'),arm_direction=True)
        self.assertEqual(masked,reference)
        self.assertGreater(evaluate(model,[sample],torch.device('cpu'))['upper_rotation_deg'],masked['upper_rotation_deg'])


if __name__=='__main__':unittest.main()
