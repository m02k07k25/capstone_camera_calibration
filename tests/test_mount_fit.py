import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from capstone_imu.real.multisession_prepare import fit_mount,initial_bone_world,SMPL_AXES,REST,unit


class MountFitTests(unittest.TestCase):
    def test_actual_template_arm_axes_point_down_in_the_known_npose(self):
        for sensor,(a,b) in SMPL_AXES.items():
            direction=initial_bone_world(sensor)@unit(REST[b]-REST[a])
            np.testing.assert_allclose(direction,[0.,0.,-1.],atol=1e-7)

    def test_recovers_unknown_mount_from_training_motion_without_a_90_degree_constraint(self):
        mount=Rotation.from_euler('xyz',[31,72,-23],degrees=True).as_matrix()
        initial=Rotation.from_euler('xyz',[90,0,90],degrees=True).as_matrix()
        t=np.linspace(0,12,240)
        motion=Rotation.from_rotvec(np.stack((.5*np.sin(t),.7*np.cos(.7*t),.3*np.sin(1.3*t)),axis=1)).as_matrix()
        relative=mount@motion@mount.T
        axes=np.array([[1.,0,0],[0,1.,0]])
        targets=np.einsum('tij,kj->tki',initial@motion,axes)
        up_bone=initial.T@np.array([0.,0,1.]);up_sensor=mount@up_bone
        fitted,info=fit_mount(relative,targets,initial,axes,up_sensor,up_bone)
        error=Rotation.from_matrix(fitted.T@mount).magnitude()
        self.assertLess(np.degrees(error),.2)
        self.assertLess(info['fit_mean_direction_deg'],.2)


if __name__=='__main__':unittest.main()
