import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from capstone_imu.core.imu_smpl24 import JOINT_NAMES, SENSOR_NAMES
from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS


class ExtensionTests(unittest.TestCase):
    def test_completed_run_extends_history_preserves_source_and_rejects_changed_data_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'
            data.mkdir()
            frames = 510
            for i in range(3):
                np.savez_compressed(data / f's{i}_imu.npz',
                    imu_data=np.zeros((frames, 8, 6), np.float32),
                    sensor_orientations=np.broadcast_to(np.eye(3), (frames, 8, 3, 3)).astype(np.float32),
                    all_local_rotations=np.broadcast_to(np.eye(3), (frames, 24, 3, 3)).astype(np.float32),
                    all_joint_positions=np.broadcast_to(SMPL_NEUTRAL_REST_JOINTS, (frames, 24, 3)).copy(),
                    smpl_rest_joints=SMPL_NEUTRAL_REST_JOINTS,
                    sensor_names=np.array(SENSOR_NAMES), all_joint_names=np.array(JOINT_NAMES),
                    source_group=np.array(f'subject{i}'), frame_rate=np.array(50))
            common = [sys.executable, '-m', 'capstone_imu', 'train-tcn', '--data-dir', str(data),
                      '--device', 'cpu', '--optimizer', 'sgd', '--channels', '8', '--dilations', '1',
                      '--batch-size', '2', '--target-windows', '0', '--train-stride-seconds', '2.5',
                      '--shuffle-eval', '--cache-windows']
            env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
            def run(args):
                result = subprocess.run(common + args, cwd=Path(__file__).resolve().parents[1],
                                        env=env, capture_output=True, text=True)
                return result
            source = root / 'initial.pt'
            result = run(['--output', str(source), '--epochs', '2', '--patience', '2',
                          '--learning-rate', '0.01', '--lr-schedule', 'cosine', '--min-learning-rate', '0.001'])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            digest = hashlib.sha256(source.read_bytes()).digest()
            old = torch.load(source, map_location='cpu', weights_only=True)
            output = root / 'extended.pt'
            result = run(['--output', str(output), '--extend-from', str(source), '--epochs', '4',
                          '--patience', '4', '--learning-rate', '0.001'])
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('Extending at epoch 3/4', result.stdout)
            new = torch.load(output, map_location='cpu', weights_only=True)
            self.assertTrue(new['training_complete'])
            self.assertEqual(new['completed_epochs'], 4)
            self.assertEqual(new['training_history'][:2], old['training_history'])
            self.assertEqual([r['learning_rate'] for r in new['training_history'][2:]], [0.001, 0.001])
            self.assertEqual(new['sequence_splits'], old['sequence_splits'])
            self.assertEqual(new['training_phases'][-1]['start_epoch'], 3)
            self.assertLessEqual(new['best_validation_upper_rotation_deg'], old['best_validation_upper_rotation_deg'])
            self.assertTrue(new['optimizer_state_dict']['state'])
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), digest)
            result = run(['--output', str(root / 'invalid.pt'), '--extend-from', str(source),
                          '--epochs', '4', '--learning-rate', '0.001', '--batch-size', '3'])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Extension may change only', result.stderr)


if __name__ == '__main__':
    unittest.main()
