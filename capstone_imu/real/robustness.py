"""Stress tests that separate 'fits this session' from 'generalises'.

A  calibration perturbation: random per-sensor mounting error (as a new session would have)
B  pose-range extrapolation: fine-tune only with labels below an elevation threshold
C  data efficiency: 1 / 2 / 3 training repetitions
D  heading invariance of the pretrained models (zero-shot)

    python -m capstone_imu.real.robustness --model bilstm --setting imu_only
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .evaluate import elevation_deg, fk_numpy, label_bones, metrics
from .finetune import FoldData, FTConfig, predict_full, train
from .pipeline import features_from, imu_direct_joints, run_model
from .run_cv import CHECKPOINTS, DEFAULTS, OUT, Context


def perturb(imu: np.ndarray, ori: np.ndarray, sigma_deg: float, rng: np.random.Generator):
    """Right-multiply each sensor's bone orientation by a constant random rotation (mounting error)."""
    imu = imu.copy()
    ori = ori.copy()
    for s in range(8 if sigma_deg > 0 else 0):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = np.radians(rng.normal(0, sigma_deg))
        D = Rotation.from_rotvec(axis * angle).as_matrix()
        ori[:, s] = ori[:, s] @ D
        imu[:, s, :3] = imu[:, s, :3] @ D   # (D^T a)^T = a^T D
        imu[:, s, 3:] = imu[:, s, 3:] @ D
    return imu, ori


def yaw_inputs(imu, ori, deg):
    R = Rotation.from_euler("z", deg, degrees=True).as_matrix()
    return imu, np.einsum("ij,tsjk->tsik", R, ori)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(CHECKPOINTS), default="bilstm")
    parser.add_argument("--setting", choices=("imu_only", "camera"), default="imu_only")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--mode", choices=("full", "head", "scratch"), default="full")
    args = parser.parse_args()
    ctx = Context()
    ckpt = CHECKPOINTS[args.model]
    report = {"model": args.model, "setting": args.setting, "mode": args.mode}
    test_rep = 3                      # rep 4 held out for A/B; C uses reps 3-4
    train_reps = (0, 1, 2)
    if args.setting == "imu_only":
        feats, ori = ctx.imu_only_features()
    else:
        feats, ori = ctx.camera_features(train_reps)
    imu = feats.reshape(len(feats), 8, 12)[:, :, :6]
    test = ctx.rep == test_rep
    teacher = run_model(ckpt, feats)

    # D: heading invariance (zero-shot)
    report["D_heading"] = {}
    for deg in (0, 90, 180, 270):
        i2, o2 = yaw_inputs(imu, ori, deg)
        local = run_model(ckpt, features_from(i2, o2))
        # rotate labels into the same yawed world for scoring
        R = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        pts = ctx.points @ R.T
        m = metrics(fk_numpy(local), pts, ctx.valid, frames=ctx.rep >= 0, bone_lengths=ctx.lengths)
        report["D_heading"][deg] = {k: m[k] for k in ("arm_dir_deg", "arm_elev_deg", "elbow_angle_deg")}
        print(f"D heading {deg:3d}: zero-shot arm {m['arm_dir_deg']:.1f} elev {m['arm_elev_deg']:.1f}", flush=True)

    # Train one fine-tuned model per seed on reps 1-3 (A, B-full reference)
    models = []
    for seed in args.seeds:
        cfg = FTConfig(mode=args.mode, steps=args.steps, seed=seed, **DEFAULTS[args.mode])
        data = FoldData(feats, ctx.targets, ctx.masks, ctx.segments(train_reps), teacher)
        model, checkpoint, _ = train(ckpt, data, cfg)
        models.append((model, checkpoint))

    # A: calibration perturbation
    report["A_perturb"] = {}
    for sigma in (0, 5, 10, 20):
        rows = {"pretrained": [], "finetuned": [], "imu_direct": []}
        for trial in range(5 if sigma > 0 else 1):
            rng = np.random.default_rng(1000 + trial)
            i2, o2 = perturb(imu, ori, sigma, rng)
            f2 = features_from(i2, o2)
            rows["pretrained"].append(metrics(fk_numpy(run_model(ckpt, f2)), ctx.points, ctx.valid, frames=test, bone_lengths=ctx.lengths)["arm_dir_deg"])
            rows["imu_direct"].append(metrics(imu_direct_joints(o2), ctx.points, ctx.valid, frames=test, bone_lengths=ctx.lengths)["arm_dir_deg"])
            for model, checkpoint in models:
                rows["finetuned"].append(metrics(fk_numpy(predict_full(model, checkpoint, f2)), ctx.points, ctx.valid, frames=test, bone_lengths=ctx.lengths)["arm_dir_deg"])
        report["A_perturb"][sigma] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items()}
        print(f"A sigma {sigma:2d} deg: " + " ".join(f"{k} {np.mean(v):.1f}±{np.std(v):.1f}" for k, v in rows.items()), flush=True)

    # B: pose-range extrapolation (labels only where both forearms are below 100 deg elevation)
    L, ok = label_bones(ctx.points, ctx.valid)
    elev = np.maximum(elevation_deg(L["left_forearm"]), elevation_deg(L["right_forearm"]))
    low = elev < 100
    masks_low = ctx.masks & low[:, None]
    report["B_extrapolate"] = {}
    for name, masks in (("labels_below_100deg", masks_low), ("all_labels", ctx.masks)):
        vals = {"high_frames": [], "low_frames": []}
        for seed in args.seeds:
            cfg = FTConfig(mode=args.mode, steps=args.steps, seed=seed, **DEFAULTS[args.mode])
            data = FoldData(feats, ctx.targets, masks, ctx.segments(train_reps), teacher)
            model, checkpoint, _ = train(ckpt, data, cfg)
            local = predict_full(model, checkpoint, feats)
            vals["high_frames"].append(metrics(fk_numpy(local), ctx.points, ctx.valid, frames=test & ~low, bone_lengths=ctx.lengths)["arm_dir_deg"])
            vals["low_frames"].append(metrics(fk_numpy(local), ctx.points, ctx.valid, frames=test & low, bone_lengths=ctx.lengths)["arm_dir_deg"])
        report["B_extrapolate"][name] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in vals.items()}
        print(f"B {name}: test rep 4 >100deg frames {np.mean(vals['high_frames']):.1f}, <100deg frames {np.mean(vals['low_frames']):.1f}", flush=True)
    zs = fk_numpy(teacher)
    report["B_extrapolate"]["zeroshot"] = {
        "high_frames": metrics(zs, ctx.points, ctx.valid, frames=test & ~low, bone_lengths=ctx.lengths)["arm_dir_deg"],
        "low_frames": metrics(zs, ctx.points, ctx.valid, frames=test & low, bone_lengths=ctx.lengths)["arm_dir_deg"]}
    print(f"B zeroshot: >100deg {report['B_extrapolate']['zeroshot']['high_frames']:.1f}, <100deg {report['B_extrapolate']['zeroshot']['low_frames']:.1f}")

    # C: data efficiency (test on reps 3-4 jointly for 1 and 2 training reps; rep 4 for 3)
    report["C_data"] = {}
    for reps, test_reps in (((0,), (2, 3)), ((0, 1), (2, 3)), ((0, 1, 2), (3,))):
        frames = np.isin(ctx.rep, test_reps)
        vals = []
        for seed in args.seeds:
            cfg = FTConfig(mode=args.mode, steps=args.steps, seed=seed, **DEFAULTS[args.mode])
            data = FoldData(feats, ctx.targets, ctx.masks, ctx.segments(reps), teacher)
            model, checkpoint, _ = train(ckpt, data, cfg)
            vals.append(metrics(fk_numpy(predict_full(model, checkpoint, feats)), ctx.points, ctx.valid, frames=frames, bone_lengths=ctx.lengths)["arm_dir_deg"])
        zs_val = metrics(zs, ctx.points, ctx.valid, frames=frames, bone_lengths=ctx.lengths)["arm_dir_deg"]
        report["C_data"][f"{len(reps)}_reps"] = {"finetuned": (float(np.mean(vals)), float(np.std(vals))), "zeroshot": zs_val,
                                                 "train_seconds": float(np.isin(ctx.rep, reps).sum() / 50.0)}
        print(f"C {len(reps)} rep(s) ({np.isin(ctx.rep, reps).sum() / 50:.0f}s): finetuned {np.mean(vals):.1f}±{np.std(vals):.1f} vs zero-shot {zs_val:.1f}", flush=True)
    suffix = "" if args.mode == "full" else f"_{args.mode}"
    out = OUT / f"robustness_{args.setting}_{args.model}{suffix}.json"
    out.write_text(json.dumps(report, indent=1))
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
