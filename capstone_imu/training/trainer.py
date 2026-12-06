"""Train a temporal IMU model to predict SMPL24 local rotations."""
from __future__ import annotations

import argparse
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from capstone_imu.core.imu_smpl24 import (
    DEFAULT_FRAME_RATE,
    DEFAULT_WINDOW_SECONDS,
    INPUT_SIZE,
    JOINT_NAMES,
    SENSOR_NAMES,
    IMUSMPL24Model,
    forward_kinematics,
    load_training_sequence,
    rotation_6d_to_matrix,
)


@dataclass(frozen=True)
class SequenceInfo:
    path: Path
    group: str
    frame_count: int


@dataclass(frozen=True)
class WindowRecord:
    sequence_index: int
    start: int


class SequenceWindowDataset(Dataset):
    def __init__(
        self,
        sequences: list[SequenceInfo],
        records: list[WindowRecord],
        window_size: int,
        boundary_trim: int,
        input_mean: np.ndarray,
        input_std: np.ndarray,
    ) -> None:
        self.sequences = sequences
        self.records = records
        self.window_size = window_size
        self.boundary_trim = boundary_trim
        self.input_mean = input_mean.astype(np.float32)
        self.input_std = input_std.astype(np.float32)
        self.by_sequence: list[list[int]] = [[] for _ in sequences]
        for record_index, record in enumerate(records):
            self.by_sequence[record.sequence_index].append(record_index)
        self.cache_index = -1
        self.cache = None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        if record.sequence_index != self.cache_index:
            self.cache = load_training_sequence(self.sequences[record.sequence_index].path)
            self.cache_index = record.sequence_index
        assert self.cache is not None
        features, rotations_6d, positions, offsets, _, _, _ = self.cache
        stop = record.start + self.window_size
        x = (features[record.start:stop] - self.input_mean) / self.input_std
        r = rotations_6d[record.start:stop]
        p = positions[record.start:stop]
        return (
            torch.from_numpy(x.copy()),
            torch.from_numpy(r.copy()),
            torch.from_numpy(p.copy()),
            torch.from_numpy(offsets.copy()),
        )


class GroupedBatchSampler(Sampler[list[int]]):
    """Keep each batch within one sequence for lazy NPZ loading."""

    def __init__(self, groups: list[list[int]], batch_size: int, shuffle: bool, seed: int = 0) -> None:
        self.groups = [group for group in groups if group]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        group_order = list(range(len(self.groups)))
        if self.shuffle:
            rng.shuffle(group_order)
        for group_index in group_order:
            indices = list(self.groups[group_index])
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                yield indices[start:start + self.batch_size]

    def __len__(self) -> int:
        return sum(math.ceil(len(group) / self.batch_size) for group in self.groups)


class MixedBatchSampler(Sampler[list[int]]):
    """Shuffle complete windows across sequences; retain the final partial batch."""

    def __init__(self, size: int, batch_size: int, shuffle: bool, seed: int = 0) -> None:
        self.size, self.batch_size, self.shuffle, self.seed = size, batch_size, shuffle, seed
        self.epoch = 0

    def __iter__(self):
        indices = list(range(self.size))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(indices)
        self.epoch += 1
        for start in range(0, self.size, self.batch_size):
            yield indices[start:start + self.batch_size]

    def __len__(self) -> int:
        return math.ceil(self.size / self.batch_size)


class CachedWindowDataset(Dataset):
    """Materialize the selected windows once, preserving their order and values."""

    def __init__(self, source: SequenceWindowDataset) -> None:
        self.by_sequence = source.by_sequence
        self.records = source.records
        self.sequences = source.sequences
        self.tensors = None
        for index in range(len(source)):
            sample = source[index]
            if self.tensors is None:
                self.tensors = tuple(torch.empty((len(source), *value.shape), dtype=value.dtype) for value in sample)
            for target, value in zip(self.tensors, sample):
                target[index].copy_(value)
        source.cache = None
        source.cache_index = -1

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        return tuple(value[index] for value in self.tensors)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/final_virtual_dataset/sequences"))
    parser.add_argument("--output", type=Path, default=Path("outputs/models/imu_smpl24_rotations.pt"))
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--boundary-trim", type=int, default=5)
    parser.add_argument("--target-windows", type=int, default=10000, help="Unique non-overlap windows to use at most")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--fk-weight", type=float, default=10.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--resume", action="store_true", help="Resume from the progress checkpoint at --output")
    add_augment_args(parser)
    return parser.parse_args()


def add_augment_args(parser: argparse.ArgumentParser) -> None:
    """Opt-in realism augmentation (see capstone_imu.training.augment). Default: off."""
    parser.add_argument("--aug-yaw", action="store_true", help="Random world yaw per window (labels rotate too)")
    parser.add_argument("--aug-mount-deg", type=float, default=0.0, help="Std of random sensor mounting rotation (deg)")
    parser.add_argument("--aug-noise", action="store_true", help="Accel/gyro white noise + per-window bias")
    parser.add_argument("--aug-chest-dropout", type=float, default=0.0, help="Probability to replace chest by pelvis")
    parser.add_argument("--aug-rot-max-deg", type=float, default=0.0,
                        help="Fixed per-window sensor rotation, random axis, angle uniform in [0, value] (deg)")
    parser.add_argument("--aug-noise-frac", type=float, default=0.0,
                        help="Accel/gyro white noise with std up to this fraction of each channel's training std")
    parser.add_argument("--aug-noise-lowpass", action="store_true", help="Band-limit that noise to ~6 Hz")
    parser.add_argument("--aug-tissue-gain", type=float, default=0.0,
                        help="Soft-tissue slip: sensor turns by up to this fraction of the upper-arm motion")
    parser.add_argument('--aug-wobble-max-deg',type=float,default=0.,
                        help='Bounded smooth sensor wobble (0.4--1.5 Hz); gyro includes the added angular rate')


def make_augment(args, input_mean, input_std):
    from capstone_imu.training.augment import RealismAugment

    augment = RealismAugment(input_mean, input_std, yaw=args.aug_yaw, mount_deg=args.aug_mount_deg,
                             noise=args.aug_noise, chest_dropout=args.aug_chest_dropout, seed=args.seed,
                             rot_max_deg=args.aug_rot_max_deg, noise_frac=args.aug_noise_frac,
                             tissue_gain=args.aug_tissue_gain, noise_lowpass=args.aug_noise_lowpass,
                             wobble_max_deg=getattr(args,'aug_wobble_max_deg',0.))
    return augment if augment.enabled else None


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def _atomic_save_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def discover_sequences(data_dir: Path, minimum_frames: int) -> list[SequenceInfo]:
    paths = sorted(data_dir.glob("*_imu.npz"))
    if not paths:
        raise FileNotFoundError(f"No *_imu.npz sequences found in {data_dir}; generate AMASS virtual IMUs first")
    sequences = []
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as data:
                frame_count = len(data["imu_data"])
                group = str(np.asarray(data["source_group"]).reshape(())) if "source_group" in data else path.stem
                frame_rate = float(np.asarray(data["frame_rate"]).reshape(())) if "frame_rate" in data else DEFAULT_FRAME_RATE
            if not np.isclose(frame_rate, DEFAULT_FRAME_RATE):
                print(f"Skip {path.name}: {frame_rate:g} Hz; expected {DEFAULT_FRAME_RATE:g} Hz")
                continue
            if frame_count < minimum_frames:
                print(f"Skip {path.name}: only {frame_count} frames")
                continue
            # Validate labels and the contract before admitting a sequence.
            load_training_sequence(path)
            sequences.append(SequenceInfo(path=path, group=group, frame_count=frame_count))
        except (ValueError, OSError, KeyError) as error:
            print(f"Skip invalid sequence {path.name}: {error}")
    if not sequences:
        raise ValueError(f"No valid SMPL24 rotation sequences found in {data_dir}; regenerate the dataset")
    return sequences


def split_sequences(
    sequences: list[SequenceInfo],
    seed: int,
    window_size: int = 250,
    boundary_trim: int = 5,
) -> dict[str, list[SequenceInfo]]:
    grouped: dict[str, list[SequenceInfo]] = defaultdict(list)
    for sequence in sequences:
        grouped[sequence.group].append(sequence)
    group_names = sorted(grouped)
    if len(group_names) < 3:
        raise ValueError(
            f"Need at least 3 disjoint source groups for train/validation/test; found {len(group_names)}. "
            "Check source_group metadata or add more AMASS subjects."
        )
    proportions = np.asarray([0.70, 0.15, 0.15], dtype=np.float64)
    group_window_counts = {
        name: sum(
            max(0, (sequence.frame_count - 2 * boundary_trim) // window_size)
            for sequence in rows
        )
        for name, rows in grouped.items()
    }
    target_windows = proportions * sum(group_window_counts.values())
    target_groups = proportions * len(group_names)

    # Randomized greedy assignment balances window counts while retaining enough
    # independent source groups in validation and test. Whole groups stay intact.
    group_count_weight = 0.15
    best_assignment: dict[str, int] | None = None
    best_score = float("inf")
    for attempt in range(128):
        rng = np.random.default_rng(seed + attempt)
        jitter = {name: rng.uniform(0.94, 1.06) for name in group_names}
        order = sorted(group_names, key=lambda name: group_window_counts[name] * jitter[name], reverse=True)
        window_loads = np.zeros(3, dtype=np.float64)
        group_loads = np.zeros(3, dtype=np.float64)
        assignment: dict[str, int] = {}

        for index, name in enumerate(order):
            remaining = len(order) - index
            empty_splits = {split for split in range(3) if group_loads[split] == 0}
            weight = group_window_counts[name]
            choices = []
            for split in range(3):
                if remaining <= len(empty_splits) and split not in empty_splits:
                    continue
                candidate_windows = window_loads.copy()
                candidate_groups = group_loads.copy()
                candidate_windows[split] += weight
                candidate_groups[split] += 1
                score = np.sum(((candidate_windows - target_windows) / np.maximum(target_windows, 1)) ** 2)
                score += group_count_weight * np.sum(
                    ((candidate_groups - target_groups) / np.maximum(target_groups, 1)) ** 2
                )
                choices.append((float(score), split))
            _, selected_split = min(choices)
            assignment[name] = selected_split
            window_loads[selected_split] += weight
            group_loads[selected_split] += 1

        score = np.sum(((window_loads - target_windows) / np.maximum(target_windows, 1)) ** 2)
        score += group_count_weight * np.sum(
            ((group_loads - target_groups) / np.maximum(target_groups, 1)) ** 2
        )
        if score < best_score:
            best_score = float(score)
            best_assignment = assignment

    if best_assignment is None or set(best_assignment.values()) != {0, 1, 2}:
        raise ValueError("Could not assign source groups to non-empty train/validation/test splits")
    split_group_names = {
        "train": {name for name, split in best_assignment.items() if split == 0},
        "validation": {name for name, split in best_assignment.items() if split == 1},
        "test": {name for name, split in best_assignment.items() if split == 2},
    }
    return {
        split: [sequence for sequence in sequences if sequence.group in names]
        for split, names in split_group_names.items()
    }


def make_windows(sequences: list[SequenceInfo], window_size: int, boundary_trim: int,
                 stride: int | None = None) -> list[WindowRecord]:
    stride = window_size if stride is None else stride
    if stride <= 0 or window_size <= 0 or boundary_trim < 0:
        raise ValueError("window size and stride must be positive; boundary trim non-negative")
    records = []
    for sequence_index, sequence in enumerate(sequences):
        stop = sequence.frame_count - boundary_trim - window_size + 1
        for start in range(boundary_trim, stop, stride):
            records.append(WindowRecord(sequence_index, start))
    return records


def _sample_to_limit(records: list[WindowRecord], limit: int, rng: np.random.Generator) -> list[WindowRecord]:
    if len(records) <= limit:
        return records
    selected = rng.choice(len(records), size=limit, replace=False)
    return [records[int(index)] for index in sorted(selected)]


def cap_split_windows(records: dict[str, list[WindowRecord]], target: int, seed: int) -> dict[str, list[WindowRecord]]:
    if target < 0:
        raise ValueError("target windows must be non-negative; 0 means unlimited")
    if target == 0:
        return records
    total = sum(len(value) for value in records.values())
    budget = min(total, target)
    if budget == total:
        return records
    split_names = ("train", "validation", "test")
    proportions = np.asarray([0.70, 0.15, 0.15], dtype=np.float64)
    capacities = np.asarray([len(records[name]) for name in split_names], dtype=np.int64)

    # Proportionally cap each split, redistributing unused quota when one split
    # has fewer groups/windows than its nominal 70/15/15 share.
    low, high = 0.0, budget / float(proportions.min())
    for _ in range(64):
        scale = (low + high) / 2.0
        if np.minimum(capacities, scale * proportions).sum() < budget:
            low = scale
        else:
            high = scale
    ideal = np.minimum(capacities, high * proportions)
    quotas = np.floor(ideal).astype(np.int64)
    remainder = budget - int(quotas.sum())
    while remainder:
        eligible = [i for i in range(3) if quotas[i] < capacities[i]]
        if not eligible:
            break
        selected = max(eligible, key=lambda i: (ideal[i] - quotas[i], proportions[i]))
        quotas[selected] += 1
        remainder -= 1

    rng = np.random.default_rng(seed)
    return {
        split: _sample_to_limit(records[split], int(quotas[index]), rng)
        for index, split in enumerate(split_names)
    }


def fit_input_normalization(sequences: list[SequenceInfo]) -> tuple[np.ndarray, np.ndarray]:
    feature_sum = np.zeros(INPUT_SIZE, dtype=np.float64)
    feature_square_sum = np.zeros(INPUT_SIZE, dtype=np.float64)
    frame_count = 0
    for sequence in sequences:
        features, _, _, _, _, _, _ = load_training_sequence(sequence.path)
        values = features.astype(np.float64)
        feature_sum += values.sum(axis=0)
        feature_square_sum += np.square(values).sum(axis=0)
        frame_count += len(values)
    if frame_count == 0:
        raise ValueError("Training split has no frames")
    mean = feature_sum / frame_count
    variance = np.maximum(feature_square_sum / frame_count - np.square(mean), 1e-6)
    return mean.astype(np.float32), np.maximum(np.sqrt(variance), 1e-3).astype(np.float32)


def make_loader(dataset: SequenceWindowDataset, batch_size: int, shuffle: bool, seed: int,
                batching: str = "grouped", pin_memory: bool = False) -> DataLoader:
    if batching == "mixed":
        sampler = MixedBatchSampler(len(dataset), batch_size, shuffle, seed)
    elif batching == "grouped":
        sampler = GroupedBatchSampler(dataset.by_sequence, batch_size, shuffle=shuffle, seed=seed)
    else:
        raise ValueError(f"Unknown batching mode: {batching}")
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=pin_memory)


def rotation_angles(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    relative = predicted.transpose(-1, -2) @ target
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cosine)


@torch.no_grad()
def evaluate(model, loader, device: torch.device, *, arm_direction: bool = False,
             per_joint_rotation: bool = False) -> dict[str, float | dict[str, float]]:
    model.eval()
    sums = defaultdict(float)
    frame_joint_count = defaultdict(int)
    upper_indices = torch.tensor([16, 17, 18, 19, 20, 21], device=device)
    lower_indices = torch.tensor([1, 2, 4, 5, 7, 8, 10, 11], device=device)
    arm_starts, arm_ends = [16, 18, 17, 19], [18, 20, 19, 21]
    if per_joint_rotation:
        joint_sums = torch.zeros(len(JOINT_NAMES), device=device, dtype=torch.float64)
        total_frames = 0
    for features, target_6d, target_positions, rest_offsets, *validity in loader:
        features = features.to(device)
        target_6d = target_6d.to(device)
        target_positions = target_positions.to(device)
        rest_offsets = rest_offsets.to(device)
        predicted_rotations = rotation_6d_to_matrix(model(features))
        target_rotations = rotation_6d_to_matrix(target_6d)
        predicted_positions = forward_kinematics(predicted_rotations, rest_offsets)
        errors_deg = torch.rad2deg(rotation_angles(predicted_rotations, target_rotations))
        position_errors = torch.linalg.vector_norm(predicted_positions - target_positions, dim=-1)
        valid = validity[0].to(device) if validity else None
        if valid is not None:
            errors_deg = errors_deg[valid]
            position_errors = position_errors[valid]
        frames = errors_deg.numel() // errors_deg.shape[-1]
        if per_joint_rotation:
            joint_sums += errors_deg.reshape(-1, len(JOINT_NAMES)).sum(dim=0)
            total_frames += frames
        if arm_direction:
            pred_bones = F.normalize(predicted_positions[..., arm_ends, :] - predicted_positions[..., arm_starts, :], dim=-1)
            true_bones = F.normalize(target_positions[..., arm_ends, :] - target_positions[..., arm_starts, :], dim=-1)
            angles = torch.rad2deg(torch.acos((pred_bones * true_bones).sum(-1).clamp(-1, 1)))
            sums['arm_direction_deg'] += (angles if valid is None else angles[valid]).sum().item()
            frame_joint_count['arm_direction_deg'] += frames * len(arm_starts)
        for name, indices in (("all", torch.arange(24, device=device)), ("upper", upper_indices), ("lower", lower_indices)):
            sums[f"{name}_rotation_deg"] += errors_deg.index_select(-1, indices).sum().item()
            sums[f"{name}_mpjpe_m"] += position_errors.index_select(-1, indices).sum().item()
            frame_joint_count[name] += frames * len(indices)
    result = {}
    for name in ("all", "upper", "lower"):
        count = max(frame_joint_count[name], 1)
        result[f"{name}_rotation_deg"] = sums[f"{name}_rotation_deg"] / count
        result[f"{name}_mpjpe_m"] = sums[f"{name}_mpjpe_m"] / count
    if arm_direction:
        result['arm_direction_deg'] = sums['arm_direction_deg'] / frame_joint_count['arm_direction_deg']
    if per_joint_rotation:
        result['per_joint_rotation_deg'] = dict(zip(JOINT_NAMES, (joint_sums / max(total_frames, 1)).tolist()))
    return result


class IMUSMPL24Trainer:
    """Own the model, optimizer, and per-epoch training/evaluation behavior."""

    def __init__(self, model: nn.Module, optimizer, device: torch.device, fk_weight: float, augment=None) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.fk_weight = fk_weight
        # Optional callable (features, target_6d, target_positions) -> same; training batches only.
        self.augment = augment

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        batches = 0
        for features, target_6d, target_positions, rest_offsets in loader:
            features = features.to(self.device)
            target_6d = target_6d.to(self.device)
            target_positions = target_positions.to(self.device)
            rest_offsets = rest_offsets.to(self.device)
            if self.augment is not None:
                features, target_6d, target_positions = self.augment(features, target_6d, target_positions)
            self.optimizer.zero_grad(set_to_none=True)
            predicted_6d = self.model(features)
            predicted_rotations = rotation_6d_to_matrix(predicted_6d)
            target_rotations = rotation_6d_to_matrix(target_6d)
            relative = predicted_rotations.transpose(-1, -2) @ target_rotations
            cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
            rotation_loss = (1.0 - cosine).mean()
            predicted_positions = forward_kinematics(predicted_rotations, rest_offsets)
            fk_loss = F.mse_loss(predicted_positions, target_positions)
            loss = rotation_loss + self.fk_weight * fk_loss
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        return total_loss / max(batches, 1)

    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        return evaluate(self.model, loader, self.device)


def main() -> int:
    args = parse_args()
    if min(args.window_seconds, args.target_windows, args.epochs, args.batch_size, args.hidden_size, args.patience) <= 0:
        raise SystemExit("window, target windows, epochs, batch size, hidden size, and patience must be positive")
    if args.boundary_trim < 0 or args.fk_weight < 0 or not 0 <= args.dropout < 1:
        raise SystemExit("boundary trim/fk weight must be non-negative and dropout must be in [0, 1)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    window_size = int(round(args.window_seconds * DEFAULT_FRAME_RATE))
    minimum_frames = window_size + 2 * args.boundary_trim
    sequences = discover_sequences(args.data_dir, minimum_frames)
    splits = split_sequences(sequences, args.seed, window_size, args.boundary_trim)
    split_records = {
        name: make_windows(split_sequences, window_size, args.boundary_trim)
        for name, split_sequences in splits.items()
    }
    available_count = sum(len(value) for value in split_records.values())
    split_records = cap_split_windows(split_records, args.target_windows, args.seed)
    actual_count = sum(len(value) for value in split_records.values())
    for name, value in split_records.items():
        if not value:
            raise ValueError(f"{name} split has no complete non-overlap {args.window_seconds:g}s windows")

    print(f"Valid sequences: {len(sequences)} across {len({sequence.group for sequence in sequences})} disjoint source groups")
    print(f"Available unique non-overlap {args.window_seconds:g}s windows: {available_count:,}")
    print(f"Using {actual_count:,} windows (target {args.target_windows:,}; no duplicated windows)")
    if available_count < args.target_windows:
        print(f"Data shortfall: {args.target_windows - available_count:,} windows / {(args.target_windows - available_count) * args.window_seconds / 3600:.2f} hours")
    for name, value in split_records.items():
        print(f"{name}: {len(value):,} windows from {len(splits[name])} source sequences")

    input_mean, input_std = fit_input_normalization(splits["train"])
    datasets = {
        name: SequenceWindowDataset(splits[name], split_records[name], window_size, args.boundary_trim, input_mean, input_std)
        for name in ("train", "validation", "test")
    }
    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, True, args.seed),
        "validation": make_loader(datasets["validation"], args.batch_size, False, args.seed),
        "test": make_loader(datasets["test"], args.batch_size, False, args.seed),
    }

    device = resolve_device(args.device)
    model_config = {
        "architecture": "imu_poser_style_bilstm_6d",
        "input_size": INPUT_SIZE,
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
        "layers": 2,
        "output_joints": 24,
        "rotation_representation": "6d_continuous_columns",
    }
    training_config = {
        "data_dir": str(args.data_dir.resolve()),
        "window_seconds": args.window_seconds,
        "window_size": window_size,
        "boundary_trim": args.boundary_trim,
        "target_windows": args.target_windows,
        "batch_size": args.batch_size,
        "hidden_size": args.hidden_size,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "fk_weight": args.fk_weight,
        "patience": args.patience,
        "seed": args.seed,
    }
    augment = make_augment(args, input_mean, input_std)
    if augment is not None:  # only recorded when used, so older checkpoints still resume
        training_config["augment"] = augment.config()
    source_group_splits = {
        name: sorted({sequence.group for sequence in split}) for name, split in splits.items()
    }
    sequence_splits = {
        name: [sequence.path.name for sequence in split] for name, split in splits.items()
    }
    model = IMUSMPL24Model(hidden_size=args.hidden_size, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    trainer = IMUSMPL24Trainer(model, optimizer, device, args.fk_weight, augment=augment)
    best_validation_score = float("inf")
    best_validation_metrics = None
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    completed_epochs = 0

    if args.resume:
        if not args.output.is_file():
            raise FileNotFoundError(f"No progress checkpoint to resume: {args.output}")
        try:
            saved = torch.load(args.output, map_location=device, weights_only=True)
        except TypeError:
            saved = torch.load(args.output, map_location=device)
        if saved.get("training_complete"):
            raise ValueError(f"Training is already complete in {args.output}; use it for inference")
        if saved.get("training_config") != training_config:
            raise ValueError("Resume options/data do not match the saved training checkpoint")
        if saved.get("sequence_splits") != sequence_splits:
            raise ValueError("The discovered sequence split differs from the saved checkpoint")
        if not np.array_equal(saved["input_mean"].detach().cpu().numpy(), input_mean):
            raise ValueError("Input normalization differs from the saved checkpoint")
        if not np.array_equal(saved["input_std"].detach().cpu().numpy(), input_std):
            raise ValueError("Input normalization differs from the saved checkpoint")
        if "latest_model_state_dict" not in saved or "optimizer_state_dict" not in saved:
            raise ValueError("This checkpoint has model weights but no resumable optimizer state")

        model.load_state_dict(saved["latest_model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in saved["model_state_dict"].items()
        }
        best_validation_score = float(saved["best_validation_upper_rotation_deg"])
        best_validation_metrics = saved["best_validation_metrics"]
        best_epoch = int(saved["best_epoch"])
        stale_epochs = int(saved["stale_epochs"])
        completed_epochs = int(saved["completed_epochs"])
        start_epoch = completed_epochs + 1
        loaders["train"].batch_sampler.epoch = completed_epochs
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"].detach().cpu())
        if torch.cuda.is_available() and "cuda_rng_state_all" in saved:
            torch.cuda.set_rng_state_all([state.detach().cpu() for state in saved["cuda_rng_state_all"]])
        print(f"Resuming at epoch {start_epoch}/{args.epochs} from {args.output}")

    if stale_epochs >= args.patience:
        print("Saved checkpoint already satisfies the early-stopping patience")
    else:
        for epoch in range(start_epoch, args.epochs + 1):
            train_loss = trainer.train_epoch(loaders["train"])
            validation_metrics = trainer.evaluate(loaders["validation"])
            validation_score = validation_metrics["upper_rotation_deg"]
            print(
                f"epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.5f} "
                f"val_upper_rot={validation_score:.2f}deg "
                f"val_upper_MPJPE={validation_metrics['upper_mpjpe_m'] * 1000:.1f}mm "
                f"val_lower_rot={validation_metrics['lower_rotation_deg']:.2f}deg"
            )
            if validation_score < best_validation_score:
                best_validation_score = validation_score
                best_validation_metrics = {
                    name: float(value) for name, value in validation_metrics.items()
                }
                best_state = _cpu_state_dict(model)
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
            completed_epochs = epoch

            progress_checkpoint = {
                "model_state_dict": best_state,
                "latest_model_state_dict": _cpu_state_dict(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "input_mean": torch.from_numpy(input_mean),
                "input_std": torch.from_numpy(input_std),
                "model_config": model_config,
                "sensor_names": list(SENSOR_NAMES),
                "joint_names": list(JOINT_NAMES),
                "target_representation": "SMPL local rotations; root rotation is global_orient",
                "frame_rate_hz": DEFAULT_FRAME_RATE,
                "window_size": window_size,
                "window_stride": window_size,
                "boundary_trim": args.boundary_trim,
                "target_windows": args.target_windows,
                "available_windows": available_count,
                "used_windows": actual_count,
                "best_validation_upper_rotation_deg": best_validation_score,
                "best_validation_metrics": best_validation_metrics,
                "best_epoch": best_epoch,
                "completed_epochs": completed_epochs,
                "stale_epochs": stale_epochs,
                "training_complete": False,
                "training_config": training_config,
                "source_group_splits": source_group_splits,
                "sequence_splits": sequence_splits,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
            _atomic_save_checkpoint(progress_checkpoint, args.output)
            if stale_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without upper-body rotation improvement")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    test_metrics = trainer.evaluate(loaders["test"])
    checkpoint = {
        "model_state_dict": best_state,
        "input_mean": torch.from_numpy(input_mean),
        "input_std": torch.from_numpy(input_std),
        "model_config": model_config,
        "sensor_names": list(SENSOR_NAMES),
        "joint_names": list(JOINT_NAMES),
        "target_representation": "SMPL local rotations; root rotation is global_orient",
        "frame_rate_hz": DEFAULT_FRAME_RATE,
        "window_size": window_size,
        "window_stride": window_size,
        "boundary_trim": args.boundary_trim,
        "target_windows": args.target_windows,
        "available_windows": available_count,
        "used_windows": actual_count,
        "best_validation_upper_rotation_deg": best_validation_score,
        "best_validation_metrics": best_validation_metrics,
        "best_epoch": best_epoch,
        "completed_epochs": completed_epochs,
        "training_complete": True,
        "training_config": training_config,
        "test_metrics": test_metrics,
        "source_group_splits": source_group_splits,
        "sequence_splits": sequence_splits,
    }
    _atomic_save_checkpoint(checkpoint, args.output)
    print(f"Saved model: {args.output}")
    print(
        "Test metrics: "
        f"upper rotation {test_metrics['upper_rotation_deg']:.2f} deg, "
        f"upper MPJPE {test_metrics['upper_mpjpe_m'] * 1000:.1f} mm, "
        f"lower rotation {test_metrics['lower_rotation_deg']:.2f} deg (reference)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
