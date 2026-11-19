"""Neutral SMPL rest joints (betas=0), metres, x left / y up / z forward.

Derived locally from the licensed SMPL_NEUTRAL.pkl with smplx, zero body/global
rotations and translation. Replaces the earlier approximate rest skeleton for
real-data FK. These are a template, not this wearer's measured bone lengths.
"""
import numpy as np

SMPL_TEMPLATE_SOURCE_SHA256 = '4924f235e63f7c5d5b690acedf736419c2edb846a2d69fc0956169615fa75688'

SMPL_NEUTRAL_REST_JOINTS = np.array([
    [-0.001795062, -0.223333448, 0.028219128],  # pelvis
    [0.067724675, -0.314739674, 0.021403791],  # left_hip
    [-0.069465540, -0.313855141, 0.023899302],  # right_hip
    [-0.004327928, -0.114370219, 0.001522811],  # spine1
    [0.102001213, -0.689938307, 0.016907986],  # left_knee
    [-0.107755601, -0.696424127, 0.015049276],  # right_knee
    [0.001159108, 0.020810209, 0.002615283],  # spine2
    [0.088405520, -1.087898731, -0.026785344],  # left_ankle
    [-0.091981828, -1.094838738, -0.027262524],  # right_ankle
    [0.002616107, 0.073732436, 0.028039850],  # spine3
    [0.114763662, -1.143689513, 0.092503056],  # left_foot
    [-0.117353573, -1.142982721, 0.096085429],  # right_foot
    [-0.000162285, 0.287602812, -0.014817182],  # neck
    [0.081460841, 0.195481747, -0.006049756],  # left_collar
    [-0.079143085, 0.192565292, -0.010575429],  # right_collar
    [0.004989557, 0.352572381, 0.036531787],  # head
    [0.172437787, 0.225950658, -0.014917906],  # left_shoulder
    [-0.175155461, 0.225116447, -0.019718500],  # right_shoulder
    [0.432050020, 0.213178575, -0.042374339],  # left_elbow
    [-0.428897440, 0.211787224, -0.041119486],  # right_elbow
    [0.681283653, 0.222164601, -0.043545257],  # left_wrist
    [-0.684195518, 0.219559520, -0.046678685],  # right_wrist
    [0.765325844, 0.214003101, -0.058490623],  # left_hand
    [-0.768817425, 0.213442251, -0.056993764],  # right_hand
], dtype=np.float32)
