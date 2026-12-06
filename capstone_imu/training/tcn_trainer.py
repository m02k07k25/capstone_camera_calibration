"""Train a dilated TCN to predict SMPL24 rotations from virtual IMUs."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from capstone_imu.core.imu_smpl24 import DEFAULT_FRAME_RATE, DEFAULT_WINDOW_SECONDS, INPUT_SIZE, JOINT_NAMES, SENSOR_NAMES
from capstone_imu.core.imu_smpl24_tcn import DEFAULT_DILATIONS, IMUSMPL24TCN
from capstone_imu.training.trainer import (
    IMUSMPL24Trainer,
    SequenceWindowDataset,
    _atomic_save_checkpoint,
    _cpu_state_dict,
    add_augment_args,
    cap_split_windows,
    discover_sequences,
    fit_input_normalization,
    make_augment,
    make_loader,
    make_windows,
    resolve_device,
    split_sequences,
)


def _parse_dilations(value: str) -> tuple[int, ...]:
    try:
        dilations = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("dilations must be comma-separated positive integers") from error
    if not dilations or any(dilation <= 0 for dilation in dilations):
        raise argparse.ArgumentTypeError("dilations must be comma-separated positive integers")
    return dilations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/amass_dataset_v1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/models/imu_smpl24_tcn_rotations.pt"))
    parser.add_argument("--window-seconds", type=float, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--boundary-trim", type=int, default=5)
    parser.add_argument("--target-windows", type=int, default=10000, help="Unique non-overlap windows to use at most")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--dilations", type=_parse_dilations, default=DEFAULT_DILATIONS)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--fk-weight", type=float, default=10.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--resume", action="store_true", help="Resume from the progress checkpoint at --output")
    add_augment_args(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(args.window_seconds, args.target_windows, args.epochs, args.batch_size, args.channels, args.patience) <= 0:
        raise SystemExit("window, target windows, epochs, batch size, channels, and patience must be positive")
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
        name: make_windows(rows, window_size, args.boundary_trim)
        for name, rows in splits.items()
    }
    available_count = sum(len(records) for records in split_records.values())
    split_records = cap_split_windows(split_records, args.target_windows, args.seed)
    actual_count = sum(len(records) for records in split_records.values())
    for name, records in split_records.items():
        if not records:
            raise ValueError(f"{name} split has no complete non-overlap {args.window_seconds:g}s windows")

    print(f"Valid sequences: {len(sequences)} across {len({sequence.group for sequence in sequences})} disjoint source groups")
    print(f"Available unique non-overlap {args.window_seconds:g}s windows: {available_count:,}")
    print(f"Using {actual_count:,} windows (target {args.target_windows:,}; no duplicated windows)")
    if available_count < args.target_windows:
        print(
            f"Data shortfall: {args.target_windows - available_count:,} windows / "
            f"{(args.target_windows - available_count) * args.window_seconds / 3600:.2f} hours"
        )
    for name, records in split_records.items():
        print(f"{name}: {len(records):,} windows from {len(splits[name])} source sequences")

    input_mean, input_std = fit_input_normalization(splits["train"])
    datasets = {
        name: SequenceWindowDataset(
            splits[name], split_records[name], window_size, args.boundary_trim, input_mean, input_std
        )
        for name in ("train", "validation", "test")
    }
    loaders = {
        "train": make_loader(datasets["train"], args.batch_size, True, args.seed),
        "validation": make_loader(datasets["validation"], args.batch_size, False, args.seed),
        "test": make_loader(datasets["test"], args.batch_size, False, args.seed),
    }

    device = resolve_device(args.device)
    model_config = {
        "architecture": IMUSMPL24TCN.architecture,
        "input_size": INPUT_SIZE,
        "channels": args.channels,
        "dilations": list(args.dilations),
        "dropout": args.dropout,
        "kernel_size": 3,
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
        "channels": args.channels,
        "dilations": list(args.dilations),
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
        name: sorted({sequence.group for sequence in rows}) for name, rows in splits.items()
    }
    sequence_splits = {
        name: [sequence.path.name for sequence in rows] for name, rows in splits.items()
    }
    model = IMUSMPL24TCN(
        input_size=INPUT_SIZE,
        channels=args.channels,
        dropout=args.dropout,
        dilations=args.dilations,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"TCN trainable parameters: {parameter_count:,}; device: {device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    trainer = IMUSMPL24Trainer(model, optimizer, device, args.fk_weight, augment=augment)
    best_validation_score = float("inf")
    best_validation_metrics = None
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    completed_epochs = 0
    training_history = []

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
        best_state = {key: value.detach().cpu().clone() for key, value in saved["model_state_dict"].items()}
        best_validation_score = float(saved["best_validation_upper_rotation_deg"])
        best_validation_metrics = saved["best_validation_metrics"]
        best_epoch = int(saved["best_epoch"])
        stale_epochs = int(saved["stale_epochs"])
        completed_epochs = int(saved["completed_epochs"])
        training_history = list(saved.get("training_history", []))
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
            training_history.append({
                "epoch": epoch,
                "train_loss": float(train_loss),
                **{f"validation_{name}": float(value) for name, value in validation_metrics.items()},
            })
            print(
                f"epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.5f} "
                f"val_upper_rot={validation_score:.2f}deg "
                f"val_upper_MPJPE={validation_metrics['upper_mpjpe_m'] * 1000:.1f}mm "
                f"val_lower_rot={validation_metrics['lower_rotation_deg']:.2f}deg"
            )
            if validation_score < best_validation_score:
                best_validation_score = validation_score
                best_validation_metrics = {name: float(value) for name, value in validation_metrics.items()}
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
                "training_history": training_history,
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
        "training_history": training_history,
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
