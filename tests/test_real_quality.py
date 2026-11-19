import unittest
import numpy as np

from capstone_imu.real.quality import (interpolation_coverage,valid_window_starts,filter_valid_runs,
                                     find_initial_static,relative_rotation_valid)
from capstone_imu.real.quality import find_preamble_static, latch_invalid_after_failure
from scipy.spatial.transform import Rotation


class RealQualityTest(unittest.TestCase):
    def test_gross_failure_does_not_reenable_without_a_new_reference(self):
        valid=np.array([True,True,True,False,True,True])
        np.testing.assert_array_equal(latch_invalid_after_failure(valid,1),[False,False,True,True,True,True])

    def test_gross_relative_rotation_mask_is_world_frame_invariant(self):
        first=np.broadcast_to(np.eye(3),(3,3,3)).copy()
        second=Rotation.from_euler('x',[[0],[80],[170]],degrees=True).as_matrix()
        good,_=relative_rotation_valid(first,second)
        np.testing.assert_array_equal(good,[True,True,False])
        world=Rotation.from_euler('xyz',[50,-30,90],degrees=True).as_matrix()
        shifted,_=relative_rotation_valid(world@first,world@second)
        np.testing.assert_array_equal(good,shifted)

    def test_small_initial_adjustment_then_still_is_allowed(self):
        t=np.arange(-2,4,.02);gyro=np.zeros((len(t),3))+.01
        gyro[t<.12,0]=.3
        start,end=find_initial_static([(t,gyro)])
        self.assertGreater(start,0.)
        self.assertLess(start,.6)
        self.assertGreater(end,.8)

    def test_initial_static_detector_avoids_early_motion_and_uses_still_warmup(self):
        t=np.arange(-2,4,.02);gyro=np.zeros((len(t),3))+.01
        gyro[(t>.6)&(t<2),0]=1.
        start,end=find_initial_static([(t,gyro)])
        self.assertLess(start,-1.)
        self.assertLess(end,.6)
        self.assertGreater(end,.3)

    def test_later_raised_arm_plateau_cannot_be_used_as_initial_npose(self):
        t=np.arange(-2,4,.02);gyro=np.ones((len(t),3))*.5;gyro[t>1]=0
        with self.assertRaises(ValueError):find_initial_static([(t,gyro)])

    def test_guided_preamble_allows_late_neutral_pose_but_rejects_raised_arm(self):
        t = np.arange(0, 5, .02)
        gyro = np.zeros((len(t), 3))
        gyro[t < 1.3, 0] = .5
        reference = np.array([0., 0., 1.])
        accel = np.tile(reference, (len(t), 1))
        late_neutral = (t, gyro, accel, reference)
        start, end = find_preamble_static([late_neutral] * 8, 3.)
        self.assertGreater(start, 1.3)
        self.assertLess(end, 3.)
        raised_arm = (t, gyro, np.tile([1., 0., 0.], (len(t), 1)), reference)
        self.assertIsNone(find_preamble_static([late_neutral] * 7 + [raised_arm], 3.))
        self.assertIsNone(find_preamble_static([late_neutral] * 8, 1.3))

    def test_only_short_bracketed_holes_are_usable(self):
        source=np.array([0.,.02,.06,1.,1.02])
        query=np.array([-.01,0.,.01,.04,.06,.5,1.,1.01,1.03])
        expected=[False,True,True,True,True,False,True,True,False]
        np.testing.assert_array_equal(interpolation_coverage(source,query,.06),expected)

    def test_windows_never_cross_a_long_gap(self):
        valid=np.ones(1000,bool);valid[400:450]=False
        starts=valid_window_starts(valid,window=250,stride=125)
        self.assertEqual(starts.tolist(),[0,125,450,575,700])
        for s in starts:self.assertTrue(valid[s:s+250].all())

    def test_filter_cannot_spread_placeholder_across_a_hole(self):
        x=np.zeros((200,3));x[80:120]=10000
        valid=np.ones(200,bool);valid[80:120]=False
        filtered=filter_valid_runs(x,valid)
        np.testing.assert_allclose(filtered[valid],0,atol=1e-12)

    def test_duplicate_timestamps_are_rejected(self):
        with self.assertRaises(ValueError):interpolation_coverage([0,0,.02],[0])


if __name__=='__main__':unittest.main()
