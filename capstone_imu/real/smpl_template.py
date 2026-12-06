"""Approximate SMPL neutral rest-pose joint locations (betas = 0), metres, SMPL frame
(x = subject left, y = up, z = forward).

The licensed SMPL model files are not available on the analysis machine, and the
AMASS-trained checkpoints do not store the rest skeleton. These values are the
commonly reported J_regressor @ v_template joints of the neutral model, quoted from
memory to ~1-2 cm. They are only used for forward kinematics in the real-data
evaluation (bone *directions* dominate the metrics), and every model variant is
evaluated with the same template, so comparisons between variants stay fair.
"""
import numpy as np

SMPL_NEUTRAL_REST_JOINTS = np.array([
    [-0.0018, -0.2233, 0.0282],   # 0 pelvis
    [0.0695, -0.3142, 0.0234],    # 1 left_hip
    [-0.0677, -0.3147, 0.0214],   # 2 right_hip
    [-0.0025, -0.1090, 0.0012],   # 3 spine1
    [0.1040, -0.6945, 0.0384],    # 4 left_knee
    [-0.1055, -0.6975, 0.0356],   # 5 right_knee
    [0.0059, 0.0244, 0.0016],     # 6 spine2
    [0.0877, -1.1069, -0.0058],   # 7 left_ankle
    [-0.0848, -1.1093, -0.0094],  # 8 right_ankle
    [0.0045, 0.0767, 0.0332],     # 9 spine3
    [0.1222, -1.1567, 0.1092],    # 10 left_foot
    [-0.1149, -1.1597, 0.1146],   # 11 right_foot
    [-0.0089, 0.2915, -0.0151],   # 12 neck
    [0.0812, 0.1946, -0.0083],    # 13 left_collar
    [-0.0767, 0.1920, -0.0116],   # 14 right_collar
    [0.0013, 0.3826, 0.0362],     # 15 head
    [0.1985, 0.2382, -0.0158],    # 16 left_shoulder
    [-0.1914, 0.2376, -0.0198],   # 17 right_shoulder
    [0.4508, 0.2238, -0.0352],    # 18 left_elbow
    [-0.4518, 0.2216, -0.0423],   # 19 right_elbow
    [0.7142, 0.2300, -0.0410],    # 20 left_wrist
    [-0.7203, 0.2331, -0.0475],   # 21 right_wrist
    [0.7975, 0.2192, -0.0532],    # 22 left_hand
    [-0.8045, 0.2210, -0.0605],   # 23 right_hand
], dtype=np.float32)
