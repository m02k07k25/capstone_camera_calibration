"""Write auditable manifests for the same subject-disjoint windows used in training."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from capstone_imu.training.trainer import (
    cap_split_windows,
    discover_sequences,
    make_windows,
    split_sequences,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/final_virtual_dataset/sequences"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/training_windows_v2"))
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--boundary-trim", type=int, default=5)
    parser.add_argument("--target-windows", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.window_seconds <= 0 or args.target_windows <= 0 or args.boundary_trim < 0:
        raise SystemExit("window-seconds and target-windows must be positive; boundary-trim cannot be negative")

    window_size = int(round(args.window_seconds * 50))
    sequences = discover_sequences(args.data_dir, window_size + 2 * args.boundary_trim)
    splits = split_sequences(sequences, args.seed, window_size, args.boundary_trim)
    records = {
        name: make_windows(group, window_size, args.boundary_trim)
        for name, group in splits.items()
    }
    available = sum(len(value) for value in records.values())
    records = cap_split_windows(records, args.target_windows, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_records in records.items():
        index_path = args.output_dir / f"{name}.csv"
        with index_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=["sequence_file", "source_group", "start_frame", "window_size", "frame_rate"])
            writer.writeheader()
            for record in split_records:
                sequence = splits[name][record.sequence_index]
                writer.writerow({
                    "sequence_file": sequence.path.name,
                    "source_group": sequence.group,
                    "start_frame": record.start,
                    "window_size": window_size,
                    "frame_rate": 50,
                })
        print(f"{name}: {len(split_records):,} windows -> {index_path}")
    actual = sum(len(value) for value in records.values())
    print(f"Available unique non-overlap windows: {available:,}; selected: {actual:,} / {args.target_windows:,}")
    if available < args.target_windows:
        print(f"Shortfall: {args.target_windows - available:,} windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
