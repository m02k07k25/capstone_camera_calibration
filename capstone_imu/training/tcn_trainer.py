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
    CachedWindowDataset,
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
    parser.add_argument("--target-windows", type=int, default=0, help="Maximum total windows; 0 uses all windows")
    parser.add_argument("--train-stride-seconds", type=float, default=None,
                        help="Training stride; 2.5 gives 50%% overlap for 5s windows. Evaluation stays non-overlapping.")
    parser.add_argument("--shuffle-eval", action="store_true", help="Mix evaluation windows in a fixed random order within each split")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batching", choices=("mixed", "grouped"), default="mixed",
                        help="Mix windows across motion files; grouped reproduces earlier experiments")
    parser.add_argument("--cache-windows", action="store_true", help="Preload selected windows into RAM (about 3 GB for 10,000 windows)")
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--dilations", type=_parse_dilations, default=DEFAULT_DILATIONS)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("none", "cosine"), default="none")
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--fk-weight", type=float, default=10.0)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", action="store_true", help="Resume from the progress checkpoint at --output")
    continuation.add_argument("--extend-from", type=Path,
                              help="Extend a completed checkpoint into a new output with a constant learning rate")
    add_augment_args(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(args.window_seconds, args.epochs, args.batch_size, args.channels, args.patience) <= 0 or args.target_windows < 0:
        raise SystemExit("window, epochs, batch size, channels, and patience must be positive; target windows >= 0")
    if args.boundary_trim < 0 or args.fk_weight < 0 or not 0 <= args.dropout < 1:
        raise SystemExit("boundary trim/fk weight must be non-negative and dropout must be in [0, 1)")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or not 0 <= args.momentum < 1 or args.weight_decay < 0:
        raise SystemExit("learning-rate must be positive, momentum in [0,1), weight-decay non-negative")
    if args.lr_schedule == "cosine" and not 0 <= args.min_learning_rate <= args.learning_rate:
        raise SystemExit("min-learning-rate must lie between 0 and learning-rate")
    if args.extend_from:
        if args.lr_schedule != "none":
            raise SystemExit("--extend-from starts a constant-LR segment; use --lr-schedule none")
        if args.output.exists() or args.output.resolve() == args.extend_from.resolve():
            raise SystemExit("--extend-from requires a new output path; preserve the source checkpoint")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    window_size = int(round(args.window_seconds * DEFAULT_FRAME_RATE))
    stride_seconds = args.window_seconds if args.train_stride_seconds is None else args.train_stride_seconds
    if not np.isfinite(stride_seconds) or not 0 < stride_seconds <= args.window_seconds:
        raise SystemExit("train-stride-seconds must be positive and no greater than window-seconds")
    train_stride = int(round(stride_seconds * DEFAULT_FRAME_RATE))
    if train_stride < 1:
        raise SystemExit("Training stride must be at least one frame")
    minimum_frames = window_size + 2 * args.boundary_trim
    sequences = discover_sequences(args.data_dir, minimum_frames)
    splits = split_sequences(sequences, args.seed, window_size, args.boundary_trim)
    split_records = {
        name: make_windows(rows, window_size, args.boundary_trim, train_stride if name == "train" else window_size)
        for name, rows in splits.items()
    }
    available_count = sum(len(records) for records in split_records.values())
    split_records = cap_split_windows(split_records, args.target_windows, args.seed)
    actual_count = sum(len(records) for records in split_records.values())
    for name, records in split_records.items():
        if not records:
            raise ValueError(f"{name} split has no complete {args.window_seconds:g}s windows")

    print(f"Valid sequences: {len(sequences)} across {len({sequence.group for sequence in sequences})} disjoint source groups")
    print(f"Available distinct {args.window_seconds:g}s windows: {available_count:,}")
    print(f"Using {actual_count:,} windows (cap {'unlimited' if args.target_windows == 0 else args.target_windows}; no repeated window indices)")
    print(f"Training stride: {train_stride} frames ({100 * (1 - train_stride / window_size):.1f}% overlap); evaluation stride: {window_size} frames")
    if args.target_windows and available_count < args.target_windows:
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
    device = resolve_device(args.device)
    if args.cache_windows:
        for name in datasets:
            print(f"Caching {name}: {len(datasets[name])} windows", flush=True)
            datasets[name] = CachedWindowDataset(datasets[name])
    loaders = {name: make_loader(dataset, args.batch_size, name == "train" or args.shuffle_eval, args.seed,
                                batching=args.batching, pin_memory=device.type == "cuda")
               for name, dataset in datasets.items()}
    print(f"Batching: {args.batching}; train batches={len(loaders['train'])}; "
          f"mean batch={len(datasets['train']) / len(loaders['train']):.2f}; cached={args.cache_windows}", flush=True)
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
    if args.batching != "grouped":
        training_config["batching"] = args.batching
    if train_stride != window_size:
        training_config["train_stride_frames"] = train_stride
    if args.shuffle_eval:
        training_config["shuffle_eval"] = True
    if args.optimizer != "adamw" or args.weight_decay != 1e-4:
        training_config.update(optimizer=args.optimizer, weight_decay=args.weight_decay)
        if args.optimizer == "sgd":
            training_config["momentum"] = args.momentum
    if args.lr_schedule != "none":
        training_config.update(lr_schedule=args.lr_schedule, min_learning_rate=args.min_learning_rate,
                               schedule_epochs=args.epochs)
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
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate,
                                    momentum=args.momentum, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                 eta_min=args.min_learning_rate) if args.lr_schedule == "cosine" else None)
    print(f"Optimizer: {args.optimizer}; lr={args.learning_rate}; schedule={args.lr_schedule}")
    trainer = IMUSMPL24Trainer(model, optimizer, device, args.fk_weight, augment=augment)
    best_validation_score = float("inf")
    best_validation_metrics = None
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    start_epoch = 1
    completed_epochs = 0
    training_history = []
    training_phases = []

    if args.resume or args.extend_from:
        source_checkpoint = args.extend_from or args.output
        if not source_checkpoint.is_file():
            raise FileNotFoundError(f"No checkpoint to continue: {source_checkpoint}")
        try:
            saved = torch.load(source_checkpoint, map_location=device, weights_only=True)
        except TypeError:
            saved = torch.load(source_checkpoint, map_location=device)
        if args.resume and saved.get("training_complete"):
            raise ValueError(f"Training is already complete in {args.output}; use it for inference")
        if args.extend_from:
            if not saved.get("training_complete") or args.epochs <= saved["completed_epochs"]:
                raise ValueError("Extension requires a completed checkpoint and a larger total epoch count")
            allowed = {"learning_rate", "lr_schedule", "min_learning_rate", "schedule_epochs", "patience"}
            previous_config = {k: v for k, v in saved["training_config"].items() if k not in allowed}
            next_config = {k: v for k, v in training_config.items() if k not in allowed}
            if previous_config != next_config:
                raise ValueError("Extension may change only learning-rate schedule and patience, not model/data/optimizer settings")
        elif saved.get("training_config") != training_config:
            raise ValueError("Resume options/data do not match the saved training checkpoint")
        if saved.get("model_config") != model_config:
            raise ValueError("Model architecture differs from the saved checkpoint")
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
        if args.extend_from:
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate
                group["initial_lr"] = args.learning_rate
        if scheduler is not None:
            if "scheduler_state_dict" not in saved:
                raise ValueError("Resume checkpoint has no learning-rate scheduler state")
            scheduler.load_state_dict(saved["scheduler_state_dict"])
        best_state = {key: value.detach().cpu().clone() for key, value in saved["model_state_dict"].items()}
        best_validation_score = float(saved["best_validation_upper_rotation_deg"])
        best_validation_metrics = saved["best_validation_metrics"]
        best_epoch = int(saved["best_epoch"])
        stale_epochs = int(saved["stale_epochs"])
        completed_epochs = int(saved["completed_epochs"])
        training_history = list(saved.get("training_history", []))
        training_phases = list(saved.get("training_phases", []))
        if args.extend_from:
            if not training_phases:
                training_phases.append({"start_epoch": 1, "end_epoch_target": completed_epochs,
                                        "training_config": saved["training_config"]})
            training_phases.append({"start_epoch": completed_epochs + 1, "end_epoch_target": args.epochs,
                                    "source_checkpoint": str(source_checkpoint.resolve()), "training_config": training_config})
            stale_epochs = 0
        start_epoch = completed_epochs + 1
        loaders["train"].batch_sampler.epoch = completed_epochs
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"].detach().cpu())
        if torch.cuda.is_available() and "cuda_rng_state_all" in saved:
            torch.cuda.set_rng_state_all([state.detach().cpu() for state in saved["cuda_rng_state_all"]])
        if augment is not None and 'augment_state' in saved:
            augment.load_state_dict(saved['augment_state'],device)
        print(f"{'Extending' if args.extend_from else 'Resuming'} at epoch {start_epoch}/{args.epochs} from {source_checkpoint}")

    if stale_epochs >= args.patience:
        print("Saved checkpoint already satisfies the early-stopping patience")
    else:
        for epoch in range(start_epoch, args.epochs + 1):
            learning_rate = float(optimizer.param_groups[0]["lr"])
            train_loss = trainer.train_epoch(loaders["train"])
            if args.shuffle_eval:
                loaders["validation"].batch_sampler.epoch = 0
            validation_metrics = trainer.evaluate(loaders["validation"])
            validation_score = validation_metrics["upper_rotation_deg"]
            training_history.append({
                "epoch": epoch,
                "train_loss": float(train_loss),
                "learning_rate": learning_rate,
                **{f"validation_{name}": float(value) for name, value in validation_metrics.items()},
            })
            print(
                f"epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.5f} "
                f"val_upper_rot={validation_score:.2f}deg "
                f"val_upper_MPJPE={validation_metrics['upper_mpjpe_m'] * 1000:.1f}mm "
                f"val_lower_rot={validation_metrics['lower_rotation_deg']:.2f}deg lr={learning_rate:.6g}"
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
            if scheduler is not None:
                scheduler.step()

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
                "window_stride": train_stride,
                "evaluation_window_stride": window_size,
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
                "training_phases": training_phases,
                "training_config": training_config,
                "source_group_splits": source_group_splits,
                "sequence_splits": sequence_splits,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }
            if scheduler is not None:
                progress_checkpoint["scheduler_state_dict"] = scheduler.state_dict()
            if augment is not None:
                progress_checkpoint['augment_state']=augment.state_dict()
            _atomic_save_checkpoint(progress_checkpoint, args.output)
            if stale_epochs >= args.patience:
                print(f"Early stopping after {args.patience} epochs without upper-body rotation improvement")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")
    latest_state = _cpu_state_dict(model)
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
        "window_stride": train_stride,
        "evaluation_window_stride": window_size,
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
        "training_phases": training_phases,
        "training_config": training_config,
        "test_metrics": test_metrics,
        "source_group_splits": source_group_splits,
        "sequence_splits": sequence_splits,
        "latest_model_state_dict": latest_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "stale_epochs": stale_epochs,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if augment is not None:
        checkpoint['augment_state']=augment.state_dict()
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
