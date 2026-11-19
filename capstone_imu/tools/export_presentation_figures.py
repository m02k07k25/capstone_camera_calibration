"""Export presentation-ready figures for the IMU-to-SMPL24 experiments."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from capstone_imu.core.imu_smpl24 import (
    JOINT_PARENTS,
    forward_kinematics,
    load_model_checkpoint,
    load_training_sequence,
    rotation_6d_to_matrix,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "outputs" / "amass_dataset_v1"
MODEL_DIR = ROOT / "outputs" / "models"
FIGURE_DIR = ROOT / "docs" / "figures"
LSTM_PATH = MODEL_DIR / "imu_smpl24_rotations.pt"
TCN_PATH = MODEL_DIR / "imu_smpl24_tcn_rotations.pt"

SENSOR_LABELS = (
    "왼쪽 위팔",
    "왼쪽 아래팔",
    "왼손",
    "오른쪽 위팔",
    "오른쪽 아래팔",
    "오른손",
    "골반",
    "가슴",
)
SENSOR_COLORS = (
    "#E76F51",
    "#F4A261",
    "#E9C46A",
    "#2A9D8F",
    "#457B9D",
    "#6C63A8",
    "#D1495B",
    "#264653",
)
LSTM_COLOR = "#4169A1"
TCN_COLOR = "#E07A43"
PREDICTION_COLOR = "#E07A43"
GROUND_TRUTH_COLOR = "#4C566A"


def configure_style() -> None:
    font_file = Path("C:/Windows/Fonts/malgun.ttf")
    if font_file.is_file():
        font_manager.fontManager.addfont(str(font_file))
        family = font_manager.FontProperties(fname=str(font_file)).get_name()
        plt.rcParams["font.family"] = family
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 12,
            "axes.titlesize": 17,
            "axes.labelsize": 12,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    svg_path = FIGURE_DIR / f"{name}.svg"
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    svg_lines = svg_path.read_text(encoding="utf-8").splitlines()
    svg_path.write_text("\n".join(line.rstrip() for line in svg_lines) + "\n", encoding="utf-8")
    plt.close(fig)


def load_checkpoints() -> tuple[dict, dict, str]:
    for path in (LSTM_PATH, TCN_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required trained checkpoint is missing: {path}")

    lstm = torch.load(LSTM_PATH, map_location="cpu", weights_only=True)
    tcn = torch.load(TCN_PATH, map_location="cpu", weights_only=True)
    if lstm["sequence_splits"] != tcn["sequence_splits"]:
        raise ValueError("BiLSTM and TCN checkpoints do not share the same sequence split")
    if lstm["source_group_splits"] != tcn["source_group_splits"]:
        raise ValueError("BiLSTM and TCN checkpoints do not share the same source-group split")
    if not lstm.get("training_complete") or not tcn.get("training_complete"):
        raise ValueError("Both checkpoints must contain completed experiments")

    test_sequences = tcn["sequence_splits"]["test"]
    if not test_sequences:
        raise ValueError("The saved test split contains no sequences")
    sequence_name = test_sequences[0]
    if sequence_name in tcn["sequence_splits"]["train"] or sequence_name in tcn["sequence_splits"]["validation"]:
        raise ValueError("Selected visualization sequence is not held out")
    return lstm, tcn, sequence_name


def make_sensor_layout(sequence_name: str) -> None:
    path = DATA_DIR / sequence_name
    with np.load(path, allow_pickle=False) as data:
        positions = np.asarray(data["all_joint_positions"], dtype=np.float32)
        sensor_positions = np.asarray(data["sensor_positions"], dtype=np.float32)
        frame_rate = float(np.asarray(data["frame_rate"]).reshape(()))

    frame_index = min(len(positions) - 1, int(round(2.5 * frame_rate)))
    joints = positions[frame_index].copy()
    sensors = sensor_positions[frame_index].copy()
    origin = joints[0].copy()
    joints -= origin
    sensors -= origin

    fig = plt.figure(figsize=(13.5, 8.0), constrained_layout=True)
    fig.suptitle("가상 데이터셋의 8개 IMU 배치", x=0.5, y=1.04, fontsize=23, fontweight="bold")
    fig.text(
        0.5,
        0.93,
        f"AMASS 동작의 SMPL 인체 위에 가상 센서 위치 표시 · {frame_rate:.0f} Hz",
        ha="center",
        color="#596273",
        fontsize=13,
    )
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=12, azim=38)
    ax.set_proj_type("ortho")

    for child, parent in enumerate(JOINT_PARENTS):
        if parent < 0:
            continue
        segment = joints[[parent, child]]
        is_upper = child in {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
        ax.plot(
            segment[:, 0], segment[:, 1], segment[:, 2],
            color="#384252" if is_upper else "#A7AFBA",
            linewidth=3.2 if is_upper else 2.2,
            solid_capstyle="round",
            zorder=2,
        )
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], s=13, color="#566273", depthshade=False)

    for index, (point, color) in enumerate(zip(sensors, SENSOR_COLORS), start=1):
        ax.scatter(*point, s=95, color=color, edgecolor="white", linewidth=1.5, depthshade=False, zorder=5)
        ax.text(
            point[0], point[1], point[2] + 0.045, str(index),
            color="white", fontsize=9, fontweight="bold", ha="center", va="center",
            bbox={"boxstyle": "circle,pad=0.22", "facecolor": color, "edgecolor": "white", "linewidth": 0.8},
        )

    all_points = np.concatenate((joints, sensors), axis=0)
    mins = all_points.min(axis=0) - np.array([0.12, 0.12, 0.10])
    maxs = all_points.max(axis=0) + np.array([0.12, 0.12, 0.10])
    centers = (mins + maxs) / 2
    span = max(float((maxs - mins).max()), 0.5)
    ax.set_xlim(centers[0] - span / 2, centers[0] + span / 2)
    ax.set_ylim(centers[1] - span / 2, centers[1] + span / 2)
    ax.set_zlim(centers[2] - span / 2, centers[2] + span / 2)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)", labelpad=8)
    ax.set_ylabel("Y (m)", labelpad=8)
    ax.set_zlabel("Z (m)", labelpad=8)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.96, 0.97, 0.98, 1.0))
        axis.pane.set_edgecolor((0.88, 0.90, 0.93, 1.0))

    legend_handles = [
        plt.Line2D(
            [0], [0], marker="o", linestyle="", markersize=8,
            markerfacecolor=color, markeredgecolor="white", label=f"{index}. {label}",
        )
        for index, (label, color) in enumerate(zip(SENSOR_LABELS, SENSOR_COLORS), start=1)
    ]
    ax.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(1.0, 0.54),
        frameon=False,
        fontsize=12,
        labelspacing=1.15,
        title="센서 위치",
        title_fontsize=13,
    )
    fig.text(
        0.5,
        0.015,
        "실측 IMU가 아닌 SMPL 동작에서 계산한 가상 센서 위치입니다.",
        ha="center",
        fontsize=11,
        color="#596273",
    )
    save_figure(fig, "imu_sensor_layout")


def make_metric_comparison(lstm: dict, tcn: dict) -> None:
    metrics = {"BiLSTM": lstm["test_metrics"], "TCN": tcn["test_metrics"]}
    names = ("상체\n6관절", "전체\n24관절", "하체*\n8관절")
    keys = ("upper", "all", "lower")
    x = np.arange(len(names))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), constrained_layout=True)
    fig.suptitle("홀드아웃 테스트 결과", fontsize=24, fontweight="bold", y=1.04)
    fig.text(
        0.5,
        0.925,
        "BiLSTM과 TCN은 같은 원본 동작 분할과 같은 10,000개 학습 구간으로 평가",
        ha="center",
        color="#596273",
        fontsize=13,
    )

    panels = (
        ("관절 회전 오차", "도 (°)", "rotation_deg", 9.0, 1),
        ("FK 관절 위치 오차 (MPJPE)", "밀리미터 (mm)", "mpjpe_m", 68.0, 1000),
    )
    for ax, (title, ylabel, metric_suffix, upper_limit, scale) in zip(axes, panels):
        bars_lstm = []
        bars_tcn = []
        for key in keys:
            value_key = f"{key}_{metric_suffix}"
            bars_lstm.append(float(metrics["BiLSTM"][value_key]) * scale)
            bars_tcn.append(float(metrics["TCN"][value_key]) * scale)
        bars1 = ax.bar(x - width / 2, bars_lstm, width, color=LSTM_COLOR, label="BiLSTM", zorder=3)
        bars2 = ax.bar(x + width / 2, bars_tcn, width, color=TCN_COLOR, label="TCN", zorder=3)
        decimals = 2 if scale == 1 else 1
        ax.bar_label(bars1, fmt=f"%.{decimals}f", padding=4, fontsize=10, color="#273142")
        ax.bar_label(bars2, fmt=f"%.{decimals}f", padding=4, fontsize=10, color="#273142")
        ax.set_title(title, pad=17, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, names)
        ax.set_ylim(0, upper_limit)
        ax.grid(axis="y", color="#E3E7ED", linewidth=0.9, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CBD1D9")
        ax.tick_params(axis="y", length=0, colors="#596273")
        ax.tick_params(axis="x", length=0, pad=9)
        ax.legend(frameon=False, ncols=2, loc="upper left")

    fig.text(
        0.5,
        -0.04,
        "* 하체에는 IMU가 없어 참고 지표입니다. 위치 오차는 예측 회전으로 계산한 순전 운동학(FK) 결과와 정답 관절 위치의 평균 거리입니다.",
        ha="center",
        fontsize=10.5,
        color="#596273",
    )
    save_figure(fig, "test_metrics_comparison")


def draw_skeleton(ax, points: np.ndarray, color: str, alpha: float, linestyle: str, linewidth: float) -> None:
    for child, parent in enumerate(JOINT_PARENTS):
        if parent < 0:
            continue
        segment = points[[parent, child]]
        ax.plot(
            segment[:, 0], segment[:, 1], segment[:, 2],
            color=color, alpha=alpha, linestyle=linestyle, linewidth=linewidth,
            solid_capstyle="round",
        )
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=11, color=color, alpha=alpha, depthshade=False)


def make_tcn_inference() -> dict:
    device = torch.device("cpu")
    model, checkpoint = load_model_checkpoint(TCN_PATH, device)
    windows_csv = ROOT / "outputs" / "training_windows_v1" / "test.csv"
    if not windows_csv.is_file():
        raise FileNotFoundError(
            f"Missing {windows_csv}; recreate the held-out windows with the project's windows command before exporting figures"
        )
    allowed_sequences = set(checkpoint["sequence_splits"]["test"])
    rows_by_sequence: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with windows_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            name = row["sequence_file"]
            if name not in allowed_sequences:
                raise ValueError(f"Test window {name} does not belong to the checkpoint's test split")
            if int(row["frame_rate"]) != int(checkpoint["frame_rate_hz"]):
                raise ValueError(f"Test window {name} has a frame rate different from the checkpoint")
            rows_by_sequence[name].append((int(row["start_frame"]), int(row["window_size"])))
    if not rows_by_sequence:
        raise ValueError("The held-out test window file contains no rows")

    mean = checkpoint["input_mean"].to(device).view(1, 1, -1)
    std = checkpoint["input_std"].to(device).view(1, 1, -1).clamp_min(1e-3)
    target_test_mpjpe_mm = float(checkpoint["test_metrics"]["all_mpjpe_m"]) * 1000
    closest_window = None
    closest_distance = float("inf")
    scored_windows = []
    model.eval()

    # Score the saved test split with the same independent five-second windows used during evaluation.
    with torch.inference_mode():
        for name, windows in rows_by_sequence.items():
            features, _, target_joints, offsets, _, frame_rate, _ = load_training_sequence(DATA_DIR / name)
            if not np.isclose(frame_rate, checkpoint["frame_rate_hz"]):
                raise ValueError(f"The trained model expects 50 Hz data, got {frame_rate:g} Hz in {name}")
            for offset in range(0, len(windows), 24):
                batch_windows = windows[offset : offset + 24]
                if any(size != int(checkpoint["window_size"]) for _, size in batch_windows):
                    raise ValueError("The held-out test windows do not match the checkpoint window size")
                batch_features = np.stack([features[start : start + size] for start, size in batch_windows])
                batch_targets = np.stack([target_joints[start : start + size] for start, size in batch_windows])
                batch_offsets = np.repeat(offsets[None], len(batch_windows), axis=0)
                x = torch.from_numpy(batch_features)
                normalized = (x - mean) / std
                predicted_rotations = rotation_6d_to_matrix(model(normalized))
                predicted_positions = forward_kinematics(predicted_rotations, torch.from_numpy(batch_offsets))
                target_tensor = torch.from_numpy(batch_targets)
                errors = torch.linalg.vector_norm(predicted_positions - target_tensor, dim=-1).mean(dim=(1, 2))
                errors_mm = errors.cpu().numpy() * 1000
                for local_index, error_mm in enumerate(errors_mm):
                    scored_windows.append(float(error_mm))
                    distance = abs(float(error_mm) - target_test_mpjpe_mm)
                    if distance < closest_distance:
                        closest_distance = distance
                        closest_window = (name, batch_windows[local_index], float(error_mm))

    measured_test_mpjpe_mm = float(np.mean(scored_windows))
    if not np.isclose(measured_test_mpjpe_mm, target_test_mpjpe_mm, atol=0.05):
        raise ValueError(
            "The saved test windows do not reproduce the TCN checkpoint's test MPJPE "
            f"({measured_test_mpjpe_mm:.3f} vs {target_test_mpjpe_mm:.3f} mm)."
        )
    if closest_window is None:
        raise ValueError("Could not select a representative held-out window")

    selected_name, (start, window_size), window_mean_mpjpe_mm = closest_window
    features, _, target_joints, offsets, timestamps, frame_rate, _ = load_training_sequence(
        DATA_DIR / selected_name
    )
    selected_features = torch.from_numpy(features[start : start + window_size].copy()).unsqueeze(0)
    with torch.inference_mode():
        predicted_rotations = rotation_6d_to_matrix(model((selected_features - mean) / std))
        predicted_joints = forward_kinematics(
            predicted_rotations, torch.from_numpy(offsets[None])
        ).numpy()[0]

    # Three snapshots across the same five-second input window.
    frame_indices = np.rint(np.asarray((0.25, 0.50, 0.75)) * (window_size - 1)).astype(int)
    selected_target_joints = target_joints[start : start + window_size]
    per_frame_mpjpe = np.linalg.norm(predicted_joints - selected_target_joints, axis=-1).mean(axis=-1) * 1000

    fig = plt.figure(figsize=(16, 8.2), constrained_layout=True)
    fig.suptitle("TCN의 SMPL 24관절 추론 예시", fontsize=24, fontweight="bold", y=1.015)
    fig.text(
        0.5,
        0.915,
        f"학습에 포함되지 않은 5초 테스트 구간 · 회색 실선: 정답 · 주황색 점선: TCN 예측 · 50 Hz · 구간 MPJPE {window_mean_mpjpe_mm:.1f} mm",
        ha="center",
        color="#596273",
        fontsize=12.5,
    )

    points_for_limits = np.concatenate(
        [selected_target_joints[frame_indices].reshape(-1, 3), predicted_joints[frame_indices].reshape(-1, 3)],
        axis=0,
    )
    mins = points_for_limits.min(axis=0)
    maxs = points_for_limits.max(axis=0)
    center = (mins + maxs) / 2
    span = max(float((maxs - mins).max()) * 1.12, 0.8)

    for plot_index, frame_index in enumerate(frame_indices):
        ax = fig.add_subplot(1, 3, plot_index + 1, projection="3d")
        ax.view_init(elev=12, azim=38)
        ax.set_proj_type("ortho")
        draw_skeleton(ax, selected_target_joints[frame_index], GROUND_TRUTH_COLOR, 0.65, "-", 3.0)
        draw_skeleton(ax, predicted_joints[frame_index], PREDICTION_COLOR, 0.9, "--", 2.0)
        ax.set_title(
            f"t = {timestamps[start + frame_index]:.1f}초\n24관절 MPJPE {per_frame_mpjpe[frame_index]:.1f} mm",
            pad=2,
            fontsize=13,
            fontweight="bold",
        )
        ax.set_xlim(center[0] - span / 2, center[0] + span / 2)
        ax.set_ylim(center[1] - span / 2, center[1] + span / 2)
        ax.set_zlim(center[2] - span / 2, center[2] + span / 2)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("X (m)", labelpad=1, fontsize=9)
        ax.set_ylabel("Y (m)", labelpad=1, fontsize=9)
        ax.set_zlabel("Z (m)", labelpad=1, fontsize=9)
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((0.97, 0.98, 0.99, 1.0))
            axis.pane.set_edgecolor((0.90, 0.92, 0.95, 1.0))

    handles = [
        plt.Line2D([0], [0], color=GROUND_TRUTH_COLOR, linewidth=3, label="정답 관절 위치"),
        plt.Line2D([0], [0], color=PREDICTION_COLOR, linewidth=2, linestyle="--", label="TCN 예측"),
    ]
    fig.legend(handles=handles, loc="lower center", ncols=2, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.text(
        0.5,
        -0.035,
        "세 패널은 같은 5초 입력 구간에서 선택한 시점입니다. 구간 평균 오차가 전체 테스트 평균에 가장 가까운 테스트 창을 사용했습니다.",
        ha="center",
        fontsize=10.5,
        color="#596273",
    )
    save_figure(fig, "tcn_test_pose_overlay")

    return {
        "sequence": selected_name,
        "start_frame": start,
        "window_size": window_size,
        "window_mean_mpjpe_mm": window_mean_mpjpe_mm,
        "test_set_mean_mpjpe_mm": target_test_mpjpe_mm,
        "recomputed_test_set_mean_mpjpe_mm": measured_test_mpjpe_mm,
        "sample_times_seconds": [float(timestamps[start + index]) for index in frame_indices],
        "sample_mpjpe_mm": [float(per_frame_mpjpe[index]) for index in frame_indices],
        "frame_rate_hz": float(frame_rate),
    }


def make_pipeline(tcn: dict) -> None:
    config = tcn["model_config"]
    parameter_count = sum(int(value.numel()) for value in tcn["model_state_dict"].values())
    channels = int(config["channels"])

    fig, ax = plt.subplots(figsize=(16, 6.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    fig.suptitle("IMU에서 SMPL 24관절 회전값까지", fontsize=24, fontweight="bold", y=0.98)

    boxes = (
        (0.35, "AMASS 동작", "SMPL 24관절 위치·회전\n사람/동작 그룹별 분할", "#EAF0F8", "#4169A1"),
        (4.25, "가상 IMU 생성", "8개 센서 × 12특징\n50 Hz · 프레임당 96값", "#EAF5F1", "#2A8C73"),
        (8.15, "시간 모델", f"TCN · {channels} 채널\n약 {parameter_count / 1e6:.2f}M 파라미터", "#FFF2E9", TCN_COLOR),
        (12.05, "SMPL 출력", "24개 로컬 회전\n72차원 축각 포즈", "#F2ECF8", "#7655A5"),
    )
    for x, title, body, face, edge in boxes:
        patch = FancyBboxPatch(
            (x, 1.9), 3.35, 2.65,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=face,
            edgecolor=edge,
            linewidth=2,
        )
        ax.add_patch(patch)
        ax.text(x + 1.675, 3.85, title, ha="center", va="center", fontsize=17, fontweight="bold", color=edge)
        ax.text(x + 1.675, 2.85, body, ha="center", va="center", fontsize=12.5, linespacing=1.65, color="#303846")

    for x in (3.78, 7.68, 11.58):
        ax.annotate(
            "",
            xy=(x + 0.32, 3.23),
            xytext=(x, 3.23),
            arrowprops={"arrowstyle": "-|>", "lw": 2.2, "color": "#7B8492", "mutation_scale": 18},
        )

    ax.text(
        8,
        1.05,
        "학습 데이터: 5초 비중첩 구간 10,000개 · train / validation / test는 원본 동작 그룹 단위로 분리",
        ha="center",
        fontsize=12,
        color="#596273",
    )
    ax.text(
        8,
        0.48,
        "모델은 관절 회전을 예측하고, FK(순전 운동학)로 관절 위치 오차도 함께 평가합니다.",
        ha="center",
        fontsize=11.5,
        color="#596273",
    )
    save_figure(fig, "imu_to_smpl_pipeline")


def main() -> int:
    configure_style()
    lstm, tcn, sequence_name = load_checkpoints()
    make_sensor_layout(sequence_name)
    make_metric_comparison(lstm, tcn)
    inference_summary = make_tcn_inference()
    make_pipeline(tcn)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    (FIGURE_DIR / "inference_example_metrics.json").write_text(
        json.dumps(inference_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Exported presentation figures to {FIGURE_DIR}")
    print(json.dumps(inference_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
