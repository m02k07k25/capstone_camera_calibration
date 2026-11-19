"""Load a collect_data ``imu_raw.csv`` and convert LSM6DSV16X raw counts to SI units.

The collector stores signed int16 FIFO words exactly as the sensor produced them.
Node firmware before V4 (boards/esp32/main/espnow_node.c on collect_data) never
wrote CTRL6 (gyro full scale) or CTRL8 (accel full scale), so the chip power-on
defaults applied: gyro +-125 dps (4.375 mdps/LSB) and accel +-2 g (0.061 mg/LSB).
V4 sets +-1000 dps / +-8 g and reports it in session.json "imu_nodes"; prepare.py
reads it from there. Both scales are arguments here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

GRAVITY = 9.80665
# LSM6DSV16X sensitivities (datasheet Table 2), keyed by full scale.
GYRO_MDPS_PER_LSB = {125: 4.375, 250: 8.75, 500: 17.5, 1000: 35.0, 2000: 70.0, 4000: 140.0}
ACCEL_MG_PER_LSB = {2: 0.061, 4: 0.122, 8: 0.244, 16: 0.488}
RAW_LIMIT = 32767


def index_session_folders(root: Path) -> dict[str, Path]:
    """Find raw collection sessions by the names used by split and label files."""
    sessions = {}
    for folder in root.rglob('session_*'):
        if not folder.is_dir():
            continue
        if folder.name in sessions:
            raise ValueError(f'Duplicate session ID {folder.name}: {sessions[folder.name]} and {folder}')
        sessions[folder.name] = folder
    return sessions


@dataclass
class NodeStream:
    node_id: int
    time_s: np.ndarray            # host-clock sample time (s), session-relative
    gyro_raw: np.ndarray          # [N,3] int
    accel_raw: np.ndarray         # [N,3] int
    gyro: np.ndarray              # [N,3] rad/s, sensor frame
    accel: np.ndarray             # [N,3] m/s^2 specific force, sensor frame
    phase: np.ndarray             # [N] str
    sensor_ticks: np.ndarray      # [N] uint32 raw sensor timestamp
    packet_seq: np.ndarray        # [N]
    gyro_saturated: np.ndarray    # [N] bool, any axis at the int16 limit
    accel_saturated: np.ndarray   # [N] bool
    stats: dict = field(default_factory=dict)


@dataclass
class RealSession:
    path: Path
    frame: pd.DataFrame
    nodes: dict[int, NodeStream]
    record_start_s: float         # first record-phase host_receive (session-relative)
    record_end_s: float           # first drain-phase host_receive (session-relative)
    origin_ns: int                # host ns that maps to t=0
    gyro_fs_dps: int
    accel_fs_g: int


def _unwrap_u32(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.int64)
    steps = np.diff(values)
    wraps = np.cumsum(np.where(steps < -(1 << 31), 1 << 32, 0))
    out = values.copy()
    out[1:] += wraps
    return out


def load_session(csv_path: str | Path, gyro_fs_dps: int = 125, accel_fs_g: int = 2) -> RealSession:
    csv_path = Path(csv_path)
    frame = pd.read_csv(csv_path)
    required = {"phase", "host_receive_ns", "sample_host_estimate_ns", "sample_time_valid", "node_id",
                "packet_seq", "sensor_timestamp_ticks", "sensor_gateway_us", "gyro_x", "gyro_y", "gyro_z",
                "accel_x", "accel_y", "accel_z"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    gyro_scale = GYRO_MDPS_PER_LSB[gyro_fs_dps] * 1e-3 * np.pi / 180.0
    accel_scale = ACCEL_MG_PER_LSB[accel_fs_g] * 1e-3 * GRAVITY

    record_rows = frame[frame["phase"] == "record"]
    if record_rows.empty:
        raise ValueError("No record-phase rows in the IMU log")
    origin_ns = int(record_rows["host_receive_ns"].iloc[0])
    drain_rows = frame[frame["phase"] == "drain"]
    record_end_ns = int(drain_rows["host_receive_ns"].iloc[0]) if not drain_rows.empty else int(record_rows["host_receive_ns"].iloc[-1])

    nodes: dict[int, NodeStream] = {}
    for node_id, rows in frame.groupby("node_id"):
        rows = rows.copy()
        valid = rows["sample_time_valid"].to_numpy() == 1
        estimate = pd.to_numeric(rows["sample_host_estimate_ns"], errors="coerce").to_numpy()
        # Sort by the sensor's own clock (robust to transport reordering).
        ticks = _unwrap_u32(rows["sensor_timestamp_ticks"].to_numpy())
        order = np.argsort(ticks, kind="stable")
        rows = rows.iloc[order]
        ticks = ticks[order]
        valid = valid[order]
        estimate = estimate[order]

        # Map sensor ticks -> host seconds with a robust linear fit on valid samples.
        if valid.sum() >= 10:
            x = ticks[valid].astype(np.float64)
            y = (estimate[valid] - origin_ns) * 1e-9
            slope, intercept = np.polyfit(x - x[0], y, 1)
            residual = y - (intercept + slope * (x - x[0]))
            keep = np.abs(residual - np.median(residual)) < 5 * np.median(np.abs(residual - np.median(residual))) + 1e-4
            slope, intercept = np.polyfit(x[keep] - x[0], y[keep], 1)
            time_s = intercept + slope * (ticks.astype(np.float64) - x[0])
            tick_us = slope * 1e6
            fit_residual_ms = float(np.std((y - (intercept + slope * (x - x[0])))[keep]) * 1e3)
        else:
            time_s = (rows["host_receive_ns"].to_numpy() - origin_ns) * 1e-9
            tick_us = float("nan")
            fit_residual_ms = float("nan")

        gyro_raw = rows[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(dtype=np.int64)
        accel_raw = rows[["accel_x", "accel_y", "accel_z"]].to_numpy(dtype=np.int64)
        gyro_sat = (np.abs(gyro_raw) >= RAW_LIMIT).any(axis=1)
        accel_sat = (np.abs(accel_raw) >= RAW_LIMIT).any(axis=1)

        dt = np.diff(time_s)
        nominal = np.median(dt) if len(dt) else float("nan")
        phases = rows["phase"].to_numpy()
        rec = phases == "record"
        stats = {
            "samples_total": int(len(rows)),
            "samples_record": int(rec.sum()),
            "valid_time_fraction": float(valid.mean()),
            "median_dt_ms": float(nominal * 1e3),
            "rate_hz": float(1.0 / nominal) if nominal > 0 else float("nan"),
            "tick_us": float(tick_us),
            "tick_fit_residual_ms": fit_residual_ms,
            "gaps_over_1p5dt": int((dt > 1.5 * nominal).sum()),
            "missing_samples_est": int(np.round(np.clip(dt / nominal - 1, 0, None)[dt > 1.5 * nominal]).sum()),
            "max_gap_ms": float(dt.max() * 1e3) if len(dt) else float("nan"),
            "duplicate_ticks": int((np.diff(ticks) == 0).sum()),
            "gyro_saturated_samples": int(gyro_sat.sum()),
            "gyro_saturated_record": int(gyro_sat[rec].sum()),
            "accel_saturated_samples": int(accel_sat.sum()),
            "accel_saturated_record": int(accel_sat[rec].sum()),
            "gyro_raw_min": gyro_raw.min(axis=0).tolist(),
            "gyro_raw_max": gyro_raw.max(axis=0).tolist(),
            "accel_raw_min": accel_raw.min(axis=0).tolist(),
            "accel_raw_max": accel_raw.max(axis=0).tolist(),
        }
        nodes[int(node_id)] = NodeStream(
            node_id=int(node_id),
            time_s=time_s,
            gyro_raw=gyro_raw,
            accel_raw=accel_raw,
            gyro=gyro_raw * gyro_scale,
            accel=accel_raw * accel_scale,
            phase=phases,
            sensor_ticks=ticks,
            packet_seq=rows["packet_seq"].to_numpy(),
            gyro_saturated=gyro_sat,
            accel_saturated=accel_sat,
            stats=stats,
        )
    return RealSession(
        path=csv_path,
        frame=frame,
        nodes=nodes,
        record_start_s=0.0,
        record_end_s=(record_end_ns - origin_ns) * 1e-9,
        origin_ns=origin_ns,
        gyro_fs_dps=gyro_fs_dps,
        accel_fs_g=accel_fs_g,
    )
