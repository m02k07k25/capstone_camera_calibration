"""Exercise the original camera geometry with known metric 3D landmarks."""

import importlib.util
import unittest
from unittest.mock import patch

import cv2
import numpy as np


@unittest.skipUnless(importlib.util.find_spec("ultralytics") and importlib.util.find_spec("torch"),
                     "Optional YOLO dependencies are not installed")
class StereoGeometryTests(unittest.TestCase):
    def test_panel_keeps_head_above_pelvis_and_feet_below(self):
        from camera.stereo_pose import render_smpl_panel

        # Camera +Y points down: a standing person's head has a smaller Y.
        body = {
            "head": {"xyz_mm": [0., -600., 2000.]},
            "pelvis": {"xyz_mm": [0., 0., 2000.]},
            "left_ankle": {"xyz_mm": [0., 700., 2000.]},
            "left_wrist": {"xyz_mm": [-300., 0., 2000.]},
            "right_wrist": {"xyz_mm": [300., 0., 2000.]},
        }
        with patch("camera.stereo_pose.cv2.circle", wraps=cv2.circle) as draw_joint:
            panel = render_smpl_panel(body, 420, 700, 5, 0.5)
        locations = {name: call.args[1]
                     for name, call in zip(body, draw_joint.call_args_list)}
        self.assertEqual(len(draw_joint.call_args_list), len(body))
        self.assertLess(locations["head"][1], locations["pelvis"][1])
        self.assertLess(locations["pelvis"][1], locations["left_ankle"][1])
        self.assertLess(locations["left_wrist"][0], locations["right_wrist"][0])
        self.assertEqual(panel.shape, (700, 420, 3))

    def test_metric_reconstruction_and_confidence_mask(self):
        from camera.pose_estimation import COCO_KEYPOINT_NAMES
        from camera.stereo_pose import StereoCalibration, triangulate_keypoints
        k = np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])
        distortion = np.zeros((5, 1))
        rotation = np.eye(3)
        translation = np.array([[-120.], [0.], [0.]])
        r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(k, distortion, k, distortion, (640, 480), rotation, translation)
        calibration = StereoCalibration(k, distortion, k, distortion, r1, r2, p1, p2, (640, 480))
        points = np.array([[i * 10 - 80., i * 5 - 40., 1000. + 20 * i] for i in range(17)])
        homogeneous = np.column_stack((points, np.ones(17)))

        def payload(projection):
            projected = (projection @ homogeneous.T).T
            pixels = projected[:, :2] / projected[:, 2:]
            return {"keypoints": [{"name": name, "x": float(x), "y": float(y),
                                    "confidence": 0.1 if i == 0 else 0.99}
                                   for i, (name, (x, y)) in enumerate(zip(COCO_KEYPOINT_NAMES, pixels))]}

        result = triangulate_keypoints(payload(p1), payload(p2), calibration, 0.35, 2.0)
        self.assertEqual(result["valid_count"], 16)
        self.assertFalse(result["valid"][0])
        np.testing.assert_allclose(result["points_3d"][1:], points[1:], atol=0.001)


if __name__ == "__main__":
    unittest.main()
