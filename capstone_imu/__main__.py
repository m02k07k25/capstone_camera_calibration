"""Command-line entry point for the main dataset and pose workflows."""
from __future__ import annotations

import argparse
import runpy
import sys


COMMANDS = {
    "amass-select": "capstone_imu.data.amass.select_upper_body",
    "amass-build": "capstone_imu.data.amass.build_dataset",
    "amass-validate": "capstone_imu.validation.amass_dataset",
    "windows": "capstone_imu.training.create_windows",
    "train": "capstone_imu.training.trainer",
    "train-tcn": "capstone_imu.training.tcn_trainer",
    "predict": "capstone_imu.inference.predictor",
    "feedback": "capstone_imu.demo.app",
    "rehab-templates": "capstone_imu.data.rehab.create_shoulder_rehab_dataset",
    "rehab-build": "capstone_imu.data.rehab.build_dataset",
    "rehab-combine": "capstone_imu.data.rehab.combine_datasets",
    "real-prepare": "capstone_imu.real.prepare",
    "real-train": "capstone_imu.real.train_real",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m capstone_imu",
        description="Build AMASS virtual IMUs and prepare/train an IMU-to-SMPL24 model.",
    )
    parser.add_argument("command", choices=COMMANDS, help="workflow to run")
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        parser.print_help()
        return
    command = sys.argv[1]
    if command not in COMMANDS:
        parser.error(f"unknown command: {command}")
    module = COMMANDS[command]
    sys.argv = [f"python -m capstone_imu {command}", *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
