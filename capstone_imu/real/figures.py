"""Report figures for the real-session fine-tuning study (static PNG, light surface).

Palette: reference categorical slots in fixed order (blue = fine-tuned, orange =
pretrained zero-shot); camera label in primary ink; IMU-direct context in muted gray.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluate import elevation_deg, fk_numpy, label_bones, predicted_bones  # noqa: E402
from .pipeline import imu_direct_joints  # noqa: E402
from .run_cv import OUT, Context  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def out_of_fold(setting, model, mode, seed=0):
    ctx = Context()
    local = np.zeros((len(ctx.t), 24, 3, 3), dtype=np.float32)
    for rep in range(4):
        part = np.load(OUT / "cv" / f"{setting}_{model}_{mode}_rep{rep + 1}_seed{seed}_local.npy").astype(np.float32)
        sel = ctx.rep == rep
        local[sel] = part[sel]
    return ctx, local


def fig_timeseries(setting, model, path):
    ctx, ft = out_of_fold(setting, model, "full")
    feats, ori = ctx.imu_only_features() if setting == "imu_only" else (None, None)
    zs = np.load(OUT / f"zeroshot_imuonly_{'imu_smpl24_rotations' if model == 'bilstm' else 'imu_smpl24_tcn_rotations'}_local.npy")
    L, ok = label_bones(ctx.points, ctx.valid)
    P_ft = predicted_bones(fk_numpy(ft))
    P_zs = predicted_bones(fk_numpy(zs))
    P_id = predicted_bones(imu_direct_joints(ori)) if ori is not None else None
    fig, axes = plt.subplots(4, 1, figsize=(11, 9.5), sharex=True, facecolor=SURFACE)
    names = {"left_upper_arm": "Left upper arm", "left_forearm": "Left forearm",
             "right_upper_arm": "Right upper arm", "right_forearm": "Right forearm"}
    for ax, (bone, title) in zip(axes, names.items()):
        style(ax)
        lab = np.where(ok[bone], elevation_deg(L[bone]), np.nan)
        if P_id is not None:
            ax.plot(ctx.t, elevation_deg(P_id[bone]), color=MUTED, lw=1.0, label="IMU-direct (no network)")
        ax.plot(ctx.t, elevation_deg(P_zs[bone]), color=ORANGE, lw=2.0, label="Pretrained (AMASS), zero-shot")
        ax.plot(ctx.t, elevation_deg(P_ft[bone]), color=BLUE, lw=2.0, label="Fine-tuned (held-out rep)")
        ax.plot(ctx.t, lab, color=INK, lw=1.2, label="Camera label (stereo)")
        for b in ctx.bounds[1:-1]:
            ax.axvline(b, color=AXIS, lw=0.8)
        ax.set_ylim(0, 185)
        ax.set_yticks([0, 45, 90, 135, 180])
        ax.set_title(f"{title}: elevation from hanging (deg)", loc="left", fontsize=10, color=INK)
    axes[-1].set_xlabel("time (s) — vertical rules separate the 4 repetitions; every rep is predicted by a model that never trained on it",
                        color=INK2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def fig_bars(rows, path, title):
    """rows: list of (label, mean, std, kind) with kind in {'zeroshot', 'finetuned', 'context'}."""
    colors = {"zeroshot": ORANGE, "finetuned": BLUE, "scratch": AQUA, "context": MUTED}
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.2), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(rows))[::-1]
    for yi, (label, mean, std, kind) in zip(y, rows):
        ax.barh(yi, mean, height=0.4, color=colors[kind], edgecolor="none")
        if std > 0:
            ax.errorbar(mean, yi, xerr=std, color=INK2, lw=1, capsize=3)
        ax.text(mean + std + 0.4, yi, f"{mean:.1f}°", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9, color=INK2)
    ax.set_xlabel("mean arm-segment direction error on held-out repetitions (deg) — lower is better", fontsize=9, color=INK2)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlim(0, max(r[1] + r[2] for r in rows) * 1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def fig_robustness(rob, path, scratch=None):
    """A: mounting perturbation, B: unseen pose range, C: data amount. `scratch` = same tests, real-only model."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0), facecolor=SURFACE)
    ax = axes[0]
    style(ax)
    sig = sorted(int(s) for s in rob["A_perturb"])
    series = [(rob, "imu_direct", MUTED, "IMU-direct"), (rob, "pretrained", ORANGE, "Pretrained, zero-shot"),
              (rob, "finetuned", BLUE, "Fine-tuned")]
    if scratch is not None:
        series.append((scratch, "finetuned", AQUA, "Real-only from scratch"))
    for src, key, color, label in series:
        m = [src["A_perturb"][str(s)][key][0] for s in sig]
        sd = [src["A_perturb"][str(s)][key][1] for s in sig]
        ax.errorbar(sig, m, yerr=sd, color=color, lw=2, marker="o", ms=5, capsize=3, label=label)
        ax.text(sig[-1] + 0.6, m[-1], f"{m[-1]:.1f}°", va="center", fontsize=9, color=INK)
    ax.set_xlabel("random mounting error per sensor, σ (deg)", fontsize=9, color=INK2)
    ax.set_ylabel("arm direction error (deg)", fontsize=9, color=INK2)
    ax.set_title("A. Perturbed sensor mounting (test rep 4)", loc="left", fontsize=10, color=INK)
    ax.set_xticks(sig)
    ax.set_xlim(-1, sig[-1] + 5)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)

    ax = axes[1]
    style(ax)
    ax.grid(axis="x", visible=False)
    B = rob["B_extrapolate"]
    bars = [("zero-shot\n(no labels)", B["zeroshot"]["high_frames"], 0.0, ORANGE),
            ("fine-tuned\n(labels <100°)", *B["labels_below_100deg"]["high_frames"], BLUE)]
    if scratch is not None:
        bars.append(("from scratch\n(labels <100°)", *scratch["B_extrapolate"]["labels_below_100deg"]["high_frames"], AQUA))
    for i, (label, m, sd, color) in enumerate(bars):
        ax.bar(i, m, width=0.4, color=color, yerr=sd if sd else None, ecolor=INK2, capsize=3)
        ax.text(i, m + sd + 1.0, f"{m:.1f}°", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=9, color=INK2)
    ax.set_ylim(0, max(b[1] for b in bars) * 1.25)
    ax.set_ylabel("error on frames above 100° elevation (deg)", fontsize=9, color=INK2)
    ax.set_title("B. Poses outside the real training labels", loc="left", fontsize=10, color=INK)

    ax = axes[2]
    style(ax)
    ax.grid(axis="x", visible=False)
    C = rob["C_data"]
    keys = list(C)
    xs = np.arange(len(keys))
    groups = [("zeroshot", ORANGE, "Pretrained, zero-shot", [C[k]["zeroshot"] for k in keys], None),
              ("ft", BLUE, "Fine-tuned", [C[k]["finetuned"][0] for k in keys], [C[k]["finetuned"][1] for k in keys])]
    if scratch is not None:
        groups.append(("sc", AQUA, "Real-only from scratch", [scratch["C_data"][k]["finetuned"][0] for k in keys],
                       [scratch["C_data"][k]["finetuned"][1] for k in keys]))
    width = 0.8 / (len(groups) + 1)
    for g, (_, color, label, vals, sds) in enumerate(groups):
        offset = (g - (len(groups) - 1) / 2) * (width + 0.03)
        ax.bar(xs + offset, vals, width=width, color=color, yerr=sds, ecolor=INK2, capsize=2, label=label)
        if g > 0:
            for x, v in zip(xs, vals):
                ax.text(x + offset, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, max(groups[0][3]) * 1.3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k.split('_')[0]} rep(s)\n({C[k]['train_seconds']:.0f} s labels)" for k in keys], fontsize=9, color=INK2)
    ax.set_ylabel("arm direction error (deg)", fontsize=9, color=INK2)
    ax.set_title("C. How much labelled real data is needed", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def fig_skeletons(setting, model, path, times=(5.6, 8.0, 10.4, 55.0)):
    """Side view (forward/up) stick figures: arms drawn from predicted *directions* on the subject's
    measured bone lengths, anchored at the label shoulders (only directions are evaluated)."""
    ctx, ft = out_of_fold(setting, model, "full")
    zs = np.load(OUT / f"zeroshot_imuonly_{'imu_smpl24_rotations' if model == 'bilstm' else 'imu_smpl24_tcn_rotations'}_local.npy")
    L, ok = label_bones(ctx.points, ctx.valid)
    preds = {"zs": predicted_bones(fk_numpy(zs)), "ft": predicted_bones(fk_numpy(ft))}
    lengths = ctx.lengths
    fig, axes = plt.subplots(1, len(times), figsize=(3.0 * len(times), 3.8), facecolor=SURFACE)
    for ax, tq in zip(axes, times):
        i = int(round(tq * 50))
        style(ax)
        ax.grid(False)
        P = ctx.points[i]
        for side, sh in (("left", 5), ("right", 6)):
            shoulder = P[sh]
            for key, color, lw in (("zs", ORANGE, 2.0), ("ft", BLUE, 2.0), ("label", INK, 1.4)):
                up_dir = L[f"{side}_upper_arm"][i] if key == "label" else preds[key][f"{side}_upper_arm"][i]
                fo_dir = L[f"{side}_forearm"][i] if key == "label" else preds[key][f"{side}_forearm"][i]
                elbow = shoulder + lengths[f"{side}_upper_arm"] * up_dir
                wrist = elbow + lengths[f"{side}_forearm"] * fo_dir
                xs = [shoulder[0], elbow[0], wrist[0]]
                zs_ = [shoulder[2], elbow[2], wrist[2]]
                ax.plot(xs, zs_, color=color, lw=lw, solid_capstyle="round", zorder=3 if key == "label" else 2)
                ax.plot(xs[1:], zs_[1:], "o", color=color, ms=4, mec=SURFACE, mew=1.5, zorder=4)
        torso = [(P[11] + P[12]) / 2, (P[5] + P[6]) / 2]
        ax.plot([torso[0][0], torso[1][0]], [torso[0][2], torso[1][2]], color=MUTED, lw=3)
        ax.plot(P[0][0], P[0][2], "o", color=MUTED, ms=10)
        ax.set_aspect("equal")
        ax.set_xlim(-0.55, 0.75)
        ax.set_ylim(-0.1, 1.25)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {tq:.1f} s", fontsize=10, color=INK, loc="left")
    axes[0].text(-0.5, -0.07, "side view: forward →", fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], color=INK, lw=1.4, label="Camera label"),
               plt.Line2D([], [], color=ORANGE, lw=2, label="Pretrained zero-shot"),
               plt.Line2D([], [], color=BLUE, lw=2, label="Fine-tuned (held-out rep)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def fig_overlay(setting, model, path, video, times=(5.6, 8.0, 10.4)):
    """Project label / zero-shot / fine-tuned arms (directions on measured bone lengths) into camera B frames."""
    import cv2

    from .stereo_joint import JointCalibration

    ctx, ft = out_of_fold(setting, model, "full")
    zs = np.load(OUT / f"zeroshot_imuonly_{'imu_smpl24_rotations' if model == 'bilstm' else 'imu_smpl24_tcn_rotations'}_local.npy")
    lab = np.load(OUT / "labels3d.npz")
    cal = json.loads((OUT / "stereo_joint.json").read_text())
    _, fb, R, t = JointCalibration.unpack(np.asarray(cal["params"]))
    R_wa, origin, scale = lab["R_world_from_cam_a"], lab["origin_cam_a"], float(lab["scale_m_per_unit"])
    L, ok = label_bones(ctx.points, ctx.valid)
    preds = {"zs": predicted_bones(fk_numpy(zs)), "ft": predicted_bones(fk_numpy(ft))}

    def to_px(Xw):
        Xa = (Xw / scale) @ R_wa + origin
        Xb = Xa @ R.T + t
        return fb * Xb[..., :2] / Xb[..., 2:3] + np.array((960.0, 540.0))

    cap = cv2.VideoCapture(str(video))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    colors = {"label": (255, 255, 255), "zs": (52, 104, 235), "ft": (214, 120, 42)}  # BGR of white / ORANGE / BLUE
    tiles = []
    for tq in times:
        i = int(round(tq * 50))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tq * nframes / 60.0)))
        ok_, img = cap.read()
        if not ok_:
            continue
        P = ctx.points[i]
        for key in ("zs", "ft", "label"):
            for side, sh in (("left", 5), ("right", 6)):
                up = L[f"{side}_upper_arm"][i] if key == "label" else preds[key][f"{side}_upper_arm"][i]
                fo = L[f"{side}_forearm"][i] if key == "label" else preds[key][f"{side}_forearm"][i]
                elbow = P[sh] + ctx.lengths[f"{side}_upper_arm"] * up
                wrist = elbow + ctx.lengths[f"{side}_forearm"] * fo
                pts = to_px(np.stack((P[sh], elbow, wrist))).astype(int)
                thick = 5 if key == "label" else 7
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, colors[key], thick, cv2.LINE_AA)
                for p in pts[1:]:
                    cv2.circle(img, tuple(int(v) for v in p), 9, colors[key], -1, cv2.LINE_AA)
        crop = img[0:1080, 480:1440]
        cv2.putText(crop, f"t = {tq:.1f} s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (11, 11, 11), 3, cv2.LINE_AA)
        tiles.append(crop)
    cap.release()
    canvas = np.hstack(tiles)
    legend = np.full((70, canvas.shape[1], 3), 252, np.uint8)
    x = 20
    for key, label in (("label", "camera label (white)"), ("zs", "pretrained zero-shot"), ("ft", "fine-tuned (held-out rep)")):
        cv2.line(legend, (x, 35), (x + 60, 35), colors[key] if key != "label" else (60, 60, 60), 8, cv2.LINE_AA)
        cv2.putText(legend, label, (x + 75, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (78, 81, 82), 2, cv2.LINE_AA)
        x += 620
    out = np.vstack((legend, canvas))
    out = cv2.resize(out, (out.shape[1] // 2, out.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", nargs="+", default=["timeseries", "bars", "robustness", "skeletons"])
    parser.add_argument("--video-b", type=Path, default=Path("data/real_20261105/camera_b.avi"))
    args = parser.parse_args()
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    if "timeseries" in args.which:
        fig_timeseries("imu_only", "bilstm", figdir / "elevation_timeseries_bilstm_imuonly.png")
    if "skeletons" in args.which:
        fig_skeletons("imu_only", "bilstm", figdir / "skeletons_bilstm_imuonly.png")
    if "overlay" in args.which:
        fig_overlay("imu_only", "bilstm", figdir / "overlay_camera_b_bilstm_imuonly.jpg", args.video_b)
    if "robustness" in args.which:
        for model in ("bilstm", "tcn"):
            rob = json.loads((OUT / f"robustness_imu_only_{model}.json").read_text())
            sc_path = OUT / f"robustness_imu_only_{model}_scratch.json"
            scratch = json.loads(sc_path.read_text()) if sc_path.exists() else None
            fig_robustness(rob, figdir / f"robustness_{model}_imuonly.png", scratch)
    if "bars" in args.which:
        for setting, nice in (("imu_only", "IMU-only calibration (current protocol)"), ("camera", "Camera-assisted calibration (≈ proper calibration pose)")):
            rows = []
            for model, mname in (("bilstm", "BiLSTM"), ("tcn", "TCN")):
                p = OUT / "cv" / f"{setting}_{model}_full.json"
                if not p.exists():
                    continue
                s = json.loads(p.read_text())["summary"]
                rows.append((f"{mname} pretrained, zero-shot", *s["zeroshot"]["arm_dir_deg"], "zeroshot"))
                for mode, label in (("full", "fine-tuned (all layers)"), ("head", "fine-tuned (output layer only)"), ("scratch", "trained from scratch (real only)")):
                    q = OUT / "cv" / f"{setting}_{model}_{mode}.json"
                    if q.exists():
                        sm = json.loads(q.read_text())["summary"]["finetuned"]["arm_dir_deg"]
                        rows.append((f"{mname} {label}", *sm, {"full": "finetuned", "scratch": "scratch"}.get(mode, "context")))
                if model == "bilstm":
                    rows.append(("IMU-direct (calibrated sensors, no network)", *s["imu_direct"]["arm_dir_deg"], "context"))
            if rows:
                fig_bars(rows, figdir / f"errors_{setting}.png", nice)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
