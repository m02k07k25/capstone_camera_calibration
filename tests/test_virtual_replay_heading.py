import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from capstone_imu.real.imu_preprocess import body_in_world
from capstone_imu.real.multisession_prepare import REST
from tools.pilot_realistic_virtual_imu import (
    FIXED_LOCAL_JOINTS, PREFIX_FRAMES, align_initial_heading, fix_demo_pose, prepend_attention_pose,
)


class VirtualReplayHeadingTests(unittest.TestCase):
    def test_world_heading_shift_preserves_local_pose_and_motion(self):
        neutral = body_in_world(0.)
        tilted = Rotation.from_euler('y', [8., 12.], degrees=True).as_matrix() @ neutral
        yaw = Rotation.from_euler('z', 137., degrees=True).as_matrix()
        local = np.broadcast_to(np.eye(3), (2,24,3,3)).copy()
        local[:,0] = yaw @ tilted
        local[1,16] = Rotation.from_euler('x',35.,degrees=True).as_matrix()
        root = np.array([[1.,2.,.8],[1.,2.,.8]+np.array([.5,0.,.1]) @ yaw.T])
        aligned, translated = align_initial_heading(local,root)
        np.testing.assert_allclose(aligned[:,0],tilted,atol=1e-10)
        np.testing.assert_array_equal(aligned[:,1:],local[:,1:])
        np.testing.assert_allclose(translated[1]-translated[0],[.5,0.,.1],atol=1e-10)
        np.testing.assert_array_equal(translated[0],root[0])
        np.testing.assert_allclose(local[:,0],yaw@tilted,atol=1e-10)

    def test_vertical_facing_direction_uses_left_axis(self):
        local=np.broadcast_to(np.eye(3),(1,24,3,3)).copy()
        local[:,0] = Rotation.from_euler('z',43.,degrees=True).as_matrix()
        aligned,_ = align_initial_heading(local,np.zeros((1,3)))
        np.testing.assert_allclose(aligned[0,0,:,0],[0.,1.,0.],atol=1e-10)
        np.testing.assert_allclose(aligned[0,0,:,2],[0.,0.,1.],atol=1e-10)

    def test_fixed_demo_wrists_follow_forearms_through_replay(self):
        source = Rotation.from_euler('x', np.arange(72), degrees=True).as_matrix().reshape(3, 24, 3, 3)
        root = np.array([[1., 2., .8], [1.3, 2., .8], [1.5, 2., 1.]])
        local, translation = fix_demo_pose(source, root)
        rotations, positions, global_rotations = prepend_attention_pose(local, translation, REST)
        np.testing.assert_allclose(rotations[:, FIXED_LOCAL_JOINTS],
                                   np.broadcast_to(np.eye(3), (len(rotations), len(FIXED_LOCAL_JOINTS), 3, 3)),
                                   atol=1e-7)
        np.testing.assert_allclose(rotations[:, 0], np.repeat(body_in_world(0.)[None], len(rotations), 0), atol=1e-7)
        np.testing.assert_array_equal(positions[:, 0], np.broadcast_to(root[0], (len(rotations), 3)))
        np.testing.assert_array_equal(rotations[PREFIX_FRAMES:, 16:20], source[:, 16:20])
        np.testing.assert_allclose(global_rotations[:, 20:22], global_rotations[:, 18:20], atol=1e-7)
        np.testing.assert_allclose(global_rotations[:, 22:24], global_rotations[:, 18:20], atol=1e-7)


if __name__=='__main__':
    unittest.main()
