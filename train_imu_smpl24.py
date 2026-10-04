"""Train a temporal IMU model to predict pelvis-frame SMPL24 joint positions."""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from imu_smpl24 import (
    DEFAULT_DILATIONS,
    INPUT_SIZE,
    JOINT_NAMES,
    SENSOR_NAMES,
    IMUSMPL24Model,
    load_training_sequence,
)


class SequenceWindowDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        window_size: int,
        stride: int,
        boundary_trim: int,
        input_mean: np.ndarray,
        input_std: np.ndarray,
        target_mean: np.ndarray,
        target_std: np.ndarray,
    ) -> None:
        self.paths = paths
        self.window_size = window_size
        self.input_mean = input_mean.astype(np.float32)
        self.input_std = input_std.astype(np.float32)
        self.target_mean = target_mean.astype(np.float32)
        self.target_std = target_std.astype(np.float32)
        self.records: list[tuple[int, int]] = []
        self.groups: list[list[int]] = [[] for _ in paths]
        self.cache_index = -1
        self.cache: tuple[np.ndarray, np.ndarray] | None = None

        for sequence_index, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as data:
                frame_count = len(data["imu_data"])
            for start in range(boundary_trim, frame_count - boundary_trim - window_size + 1, stride):
                record_index = len(self.records)
                self.records.append((sequence_index, start))
                self.groups[sequence_index].append(record_index)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        sequence_index, start = self.records[index]
        if self.cache_index != sequence_index:
            features, targets, _, _ = load_training_sequence(self.paths[sequence_index])
            self.cache = (features, targets)
            self.cache_index = sequence_index
        assert self.cache is not None
        features, targets = self.cache
        end = start + self.window_size
        x = (features[start:end] - self.input_mean) / self.input_std
        y = (targets[start:end] - self.target_mean) / self.target_std
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())

class GroupedBatchSampler(Sampler[list[int]]):
    """Keep batches within a single source sequence so lazy NPZ loading stays efficient."""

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
                yield indices[start : start + self.batch_size]

    def __len__(self) -> int:
        return sum(math.ceil(len(group) / self.batch_size) for group in self.groups)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/final_virtual_dataset/sequences"))
    parser.add_argument("--output", type=Path, default=Path("outputs/models/imu_smpl24.pt"))
    parser.add_argument("--window-size", type=int, default=100, help="Frames per sequence window; 100 is 2 seconds at 50 Hz")
    parser.add_argument("--stride", type=int, default=25, help="Frame step between training windows")
    parser.add_argument("--boundary-trim", type=int, default=5, help="Ignore filter-edge frames at sequence boundaries")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def valid_sequences(data_dir: Path, window_size: int, boundary_trim: int) -> list[Path]:
    paths = sorted(data_dir.glob("*_imu.npz"))
    if not paths:
        raise FileNotFoundError(f"No *_imu.npz sequences found in {data_dir}")
    valid = []
    minimum_frames = window_size + 2 * boundary_trim
    for path in paths:
        try:
            features, _, _, frame_rate = load_training_sequence(path)
            if not np.isclose(frame_rate, 50.0):
                print(f"Skip sequence sampled at {frame_rate:g} Hz; expected 50 Hz: {path.name}")
                continue
            if len(features) < minimum_frames:
                print(f"Skip short sequence ({len(features)} frames): {path.name}")
                continue
            valid.append(path)
        except (ValueError, OSError, KeyError) as error:
            print(f"Skip invalid sequence {path.name}: {error}")
    if len(valid) < 3:
        raise ValueError("At least 3 valid sequences are required for file-level train/validation/test splits")
    return valid


def split_sequences(paths: list[Path], seed: int) -> tuple[list[Path], list[Path], list[Path]]:
    order = np.random.default_rng(seed).permutation(len(paths)).tolist()
    test_count = max(1, int(len(paths) * 0.15))
    validation_count = max(1, int(len(paths) * 0.15))
    train_count = len(paths) - validation_count - test_count
    if train_count < 1:
        raise ValueError("Not enough valid sequences to create non-empty train, validation, and test splits")
    train = [paths[index] for index in order[:train_count]]
    validation = [paths[index] for index in order[train_count : train_count + validation_count]]
    test = [paths[index] for index in order[train_count + validation_count :]]
    return train, validation, test


def fit_normalization(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_sum = np.zeros(INPUT_SIZE, dtype=np.float64)
    x_square_sum = np.zeros(INPUT_SIZE, dtype=np.float64)
    y_sum = np.zeros((len(JOINT_NAMES), 3), dtype=np.float64)
    y_square_sum = np.zeros_like(y_sum)
    frame_count = 0
    for path in paths:
        features, targets, _, _ = load_training_sequence(path)
        x = features.astype(np.float64)
        y = targets.astype(np.float64)
        x_sum += x.sum(axis=0)
        x_square_sum += np.square(x).sum(axis=0)
        y_sum += y.sum(axis=0)
        y_square_sum += np.square(y).sum(axis=0)
        frame_count += len(x)
    input_mean = x_sum / frame_count
    input_var = np.maximum(x_square_sum / frame_count - np.square(input_mean), 1e-6)
    target_mean = y_sum / frame_count
    target_var = np.maximum(y_square_sum / frame_count - np.square(target_mean), 1e-6)
    return (
        input_mean.astype(np.float32),
        np.sqrt(input_var).astype(np.float32),
        target_mean.astype(np.float32),
        np.sqrt(target_var).astype(np.float32),
    )


@torch.no_grad()
def evaluate(model, loader, device: torch.device, target_mean: torch.Tensor, target_std: torch.Tensor) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    loss_batches = 0
    error_sum = 0.0
    joint_count = 0
    for features, normalized_targets in loader:
        features = features.to(device)
        normalized_targets = normalized_targets.to(device)
        normalized_predictions = model(features)
        loss_sum += nn.functional.smooth_l1_loss(normalized_predictions, normalized_targets).item()
        loss_batches += 1
        predictions_m = normalized_predictions * target_std + target_mean
        targets_m = normalized_targets * target_std + target_mean
        error_sum += torch.linalg.vector_norm(predictions_m - targets_m, dim=-1).sum().item()
        joint_count += targets_m.shape[0] * targets_m.shape[1] * targets_m.shape[2]
    return loss_sum / max(loss_batches, 1), error_sum / max(joint_count, 1)


def make_loader(dataset: SequenceWindowDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    sampler = GroupedBatchSampler(dataset.groups, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=0)


def main() -> int:
    args = parse_args()
    if min(args.window_size, args.stride, args.epochs, args.batch_size, args.hidden_size, args.patience) <= 0:
        raise SystemExit("window size, stride, epochs, batch size, hidden size, and patience must be positive")
    if args.boundary_trim < 0 or not 0.0 <= args.dropout < 1.0:
        raise SystemExit("boundary trim must be non-negative and dropout must be in [0, 1)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    paths = valid_sequences(args.data_dir, args.window_size, args.boundary_trim)
    train_paths, validation_paths, test_paths = split_sequences(paths, args.seed)
    input_mean, input_std, target_mean, target_std = fit_normalization(train_paths)
    input_std = np.maximum(input_std, 1e-3)
    target_std = np.maximum(target_std, 1e-3)

    def dataset_for(split_paths: list[Path]) -> SequenceWindowDataset:
        return SequenceWindowDataset(
            split_paths,
            args.window_size,
            args.stride,
            args.boundary_trim,
            input_mean,
            input_std,
            target_mean,
            target_std,
        )

    train_data = dataset_for(train_paths)
    validation_data = dataset_for(validation_paths)
    test_data = dataset_for(test_paths)
    if not len(train_data) or not len(validation_data) or not len(test_data):
        raise ValueError("A train, validation, or test split has no usable windows; add longer sequences or reduce --window-size")

    device = resolve_device(args.device)
    model = IMUSMPL24Model(hidden_size=args.hidden_size, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    input_mean_t = torch.from_numpy(input_mean).to(device).view(1, 1, INPUT_SIZE)
    input_std_t = torch.from_numpy(input_std).to(device).view(1, 1, INPUT_SIZE)
    target_mean_t = torch.from_numpy(target_mean).to(device).view(1, 1, len(JOINT_NAMES), 3)
    target_std_t = torch.from_numpy(target_std).to(device).view(1, 1, len(JOINT_NAMES), 3)
    train_loader = make_loader(train_data, args.batch_size, shuffle=True, seed=args.seed)
    validation_loader = make_loader(validation_data, args.batch_size, shuffle=False, seed=args.seed)
    test_loader = make_loader(test_data, args.batch_size, shuffle=False, seed=args.seed)

    best_validation_mpjpe = float("inf")
    best_state = None
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(features)
            loss = nn.functional.smooth_l1_loss(predictions, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            batches += 1

        validation_loss, validation_mpjpe = evaluate(
            model, validation_loader, device, target_mean_t, target_std_t
        )
        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train_loss={total_loss / max(batches, 1):.5f} "
            f"val_loss={validation_loss:.5f} "
            f"val_MPJPE={validation_mpjpe * 1000:.1f} mm"
        )
        if validation_mpjpe < best_validation_mpjpe:
            best_validation_mpjpe = validation_mpjpe
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early stopping after {args.patience} epochs without validation improvement")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    test_loss, test_mpjpe = evaluate(model, test_loader, device, target_mean_t, target_std_t)

    checkpoint = {
        "model_state_dict": best_state,
        "input_mean": torch.from_numpy(input_mean),
        "input_std": torch.from_numpy(input_std),
        "target_mean": torch.from_numpy(target_mean),
        "target_std": torch.from_numpy(target_std),
        "model_config": {
            "input_size": INPUT_SIZE,
            "hidden_size": args.hidden_size,
            "dropout": args.dropout,
            "dilations": list(DEFAULT_DILATIONS),
        },
        "sensor_names": list(SENSOR_NAMES),
        "joint_names": list(JOINT_NAMES),
        "target_frame": "pelvis IMU frame; pelvis-centered",
        "target_units": "meters",
        "target_shape": [len(JOINT_NAMES), 3],
        "frame_rate_hz": 50.0,
        "window_size": args.window_size,
        "window_stride": args.stride,
        "validation_mpjpe_m": best_validation_mpjpe,
        "test_mpjpe_m": test_mpjpe,
        "test_loss": test_loss,
        "split_files": {
            "train": [path.name for path in train_paths],
            "validation": [path.name for path in validation_paths],
            "test": [path.name for path in test_paths],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    print(f"Saved model: {args.output}")
    print(f"Test MPJPE: {test_mpjpe * 1000:.1f} mm; test loss: {test_loss:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
