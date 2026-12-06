import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from capstone_imu.training.trainer import (
    CachedWindowDataset, MixedBatchSampler, SequenceInfo, SequenceWindowDataset,
    WindowRecord, make_loader, make_windows, cap_split_windows,
)


class MixedBatchTests(unittest.TestCase):
    def test_overlap_keeps_windows_within_files_and_trimmed_boundaries(self):
        sequences = [SequenceInfo(Path('a'), 'subjectA', 760), SequenceInfo(Path('b'), 'subjectB', 510)]
        windows = make_windows(sequences, 250, 5, stride=125)
        self.assertEqual([w.start for w in windows if w.sequence_index == 0], [5, 130, 255, 380, 505])
        self.assertEqual([w.start for w in windows if w.sequence_index == 1], [5, 130, 255])
        self.assertTrue(all(w.start + 250 <= sequences[w.sequence_index].frame_count - 5 for w in windows))
        self.assertEqual(len({(w.sequence_index, w.start) for w in windows}), 8)
        self.assertEqual(len(make_windows(sequences, 250, 5)), 5)

    def test_zero_cap_preserves_all_windows_in_each_split(self):
        records = {name: [WindowRecord(i, j) for j in range(20)] for i, name in enumerate(('train', 'validation', 'test'))}
        self.assertIs(cap_split_windows(records, 0, 42), records)
        limited = cap_split_windows(records, 10, 42)
        self.assertEqual(sum(map(len, limited.values())), 10)

    def test_full_batches_cover_every_window_once_and_mix_sequences(self):
        batches = list(MixedBatchSampler(9, 4, True, 42))
        self.assertEqual([len(b) for b in batches], [4, 4, 1])
        self.assertEqual(sorted(i for b in batches for i in b), list(range(9)))
        self.assertTrue(all(len({i // 3 for i in b}) > 1 for b in batches[:-1]))

    def test_resume_reproduces_epoch_order(self):
        sampler = MixedBatchSampler(100, 8, True, 42)
        first = list(sampler)
        second = list(sampler)
        resumed = MixedBatchSampler(100, 8, True, 42)
        resumed.epoch = 1
        self.assertEqual(list(resumed), second)
        self.assertNotEqual(first, second)

    def test_cached_mixed_windows_preserve_values_labels_and_temporal_order(self):
        def load(path):
            identity = int(path.name)
            feature = np.arange(12, dtype=np.float32)[:, None] + identity * 100
            return (feature, feature[:, None].copy(), feature[:, None].copy(),
                    np.array([identity], np.float32), None, None, None)

        sequences = [SequenceInfo(Path(str(i)), f'subject{i}', 12) for i in range(3)]
        records = [WindowRecord(i, start) for i in range(3) for start in (0, 4, 8)]
        source = SequenceWindowDataset(sequences, records, 4, 0, np.array([0], np.float32), np.array([1], np.float32))
        with patch('capstone_imu.training.trainer.load_training_sequence', side_effect=load):
            cached = CachedWindowDataset(source)
            for i in range(9):
                for expected, actual in zip(source[i], cached[i]):
                    self.assertTrue(torch.equal(expected, actual))
        # Loading cached batches must not open source NPZs again.
        with patch('capstone_imu.training.trainer.load_training_sequence', side_effect=AssertionError('Unexpected reload')):
            sizes = []
            for features, rotations, positions, offsets in make_loader(cached, 4, True, 42, batching='mixed'):
                sizes.append(len(features))
                self.assertTrue(torch.equal(features[:, 1:] - features[:, :-1], torch.ones_like(features[:, 1:])))
                self.assertTrue(torch.equal(rotations.squeeze(2), features))
                self.assertTrue(torch.equal(positions, rotations))
                self.assertEqual(len(offsets), len(features))
        self.assertEqual(sizes, [4, 4, 1])


if __name__ == '__main__':
    unittest.main()
