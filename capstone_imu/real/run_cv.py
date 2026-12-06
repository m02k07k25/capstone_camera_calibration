"""Leave-one-repetition-out fine-tuning experiments on the real session.

    python -m capstone_imu.real.run_cv --setting imu_only --model tcn --mode full --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .calib_camera import build_inputs_camera_calibrated
from .evaluate import fk_numpy, metrics, resample_labels
from .finetune import FoldData, FTConfig, make_targets, predict_full, train
from .imu_preprocess import calibrate
from .pipeline import DEFAULT_MAPPING, bone_lengths_from_labels, features_from, imu_direct_joints, run_model
from .session import load_session

OUT = Path("outputs/real_20261105")
SESSION_CSV = Path("data/real_20261105/imu_raw.csv")  # relative to the repo root
CHECKPOINTS = {"bilstm": "outputs/models/imu_smpl24_rotations.pt", "tcn": "outputs/models/imu_smpl24_tcn_rotations.pt"}
DEFAULTS = {"full": dict(lr=1e-4), "head": dict(lr=1e-3), "scratch": dict(lr=1e-3, distill=0.0)}
KEYS = ("arm_dir_deg", "arm_elev_deg", "elbow_angle_deg", "arm_joint_err_mm", "torso_dir_deg",
        "left_upper_arm_dir_deg", "left_forearm_dir_deg", "right_upper_arm_dir_deg", "right_forearm_dir_deg")


class Context:
    def __init__(self, session_csv: Path = SESSION_CSV):
        self.session_csv = session_csv
        self.t = np.arange(0.0, 60.0, 0.02)
        lab = np.load(OUT / "labels3d.npz")
        self.label_time, self.label_points, self.label_valid = lab["time_s"], lab["points_world"], lab["valid"]
        self.points, self.valid = resample_labels(self.label_time, self.label_points, self.label_valid, self.t)
        self.lengths = bone_lengths_from_labels(self.label_points, self.label_valid)
        self.bounds = json.load(open(OUT / "rep_bounds.json"))
        self.rep = np.clip(np.searchsorted(self.bounds, self.t, side="right") - 1, 0, 3)
        self.label_rep = np.clip(np.searchsorted(self.bounds, self.label_time, side="right") - 1, 0, 3)
        self.targets, self.masks = make_targets(self.points, self.valid)
        self.session = None
        self.calib = None
        self.biases = None
        self._cache = {}

    def imu_only_features(self):
        if "imu_only" not in self._cache:
            d = np.load(OUT / "inputs_imuonly.npz")
            self._cache["imu_only"] = features_from(d["imu_data"], d["sensor_orientations"]), d["sensor_orientations"]
        return self._cache["imu_only"]

    def camera_features(self, train_reps: tuple[int, ...]):
        key = ("camera", train_reps)
        if key not in self._cache:
            if self.session is None:
                self.session = load_session(self.session_csv)
                self.biases = {k: np.median(n.gyro[(n.time_s >= -2) & (n.time_s <= 1.2)], 0) for k, n in self.session.nodes.items()}
                self.calib = calibrate(self.session.nodes, DEFAULT_MAPPING, (0.0, 1.2), (1.5, 10.0), self.biases)
            fit = np.isin(self.label_rep, train_reps)
            imu, ori, _ = build_inputs_camera_calibrated(self.session.nodes, self.calib, DEFAULT_MAPPING, self.t,
                                                         self.label_time, self.label_points, self.label_valid, fit,
                                                         self.biases)
            self._cache[key] = features_from(imu, ori), ori
        return self._cache[key]

    def segments(self, reps):
        sel = np.isin(self.rep, reps)
        edges = np.flatnonzero(np.diff(np.r_[0, sel.astype(int), 0]))
        return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]

    def score(self, local, frames):
        return metrics(fk_numpy(local), self.points, self.valid, frames=frames, bone_lengths=self.lengths)


def run_fold(ctx: Context, setting: str, model_key: str, mode: str, test_rep: int, seed: int, steps: int, log_curves: bool):
    train_reps = tuple(r for r in range(4) if r != test_rep)
    inner_val = train_reps[(test_rep + 1) % 3]
    inner_train = tuple(r for r in train_reps if r != inner_val)
    feats, ori = (ctx.imu_only_features() if setting == "imu_only" else ctx.camera_features(train_reps))
    ckpt = CHECKPOINTS[model_key]
    teacher = run_model(ckpt, feats)
    test_frames = ctx.rep == test_rep
    result = {"test_rep": test_rep + 1, "seed": seed,
              "zeroshot": ctx.score(teacher, test_frames),
              "imu_direct": metrics(imu_direct_joints(ori), ctx.points, ctx.valid, frames=test_frames, bone_lengths=ctx.lengths)}
    if mode == "zeroshot":
        return result
    cfg = FTConfig(mode=mode, steps=steps, seed=seed, **DEFAULTS[mode])
    # inner validation to choose the number of steps (test repetition untouched)
    val_frames = ctx.rep == inner_val
    inner = FoldData(feats, ctx.targets, ctx.masks, ctx.segments(inner_train), teacher)
    def eval_val(model, checkpoint):
        return {"val_arm_dir_deg": ctx.score(predict_full(model, checkpoint, feats), val_frames)["arm_dir_deg"]}
    _, _, hist = train(ckpt, inner, cfg, eval_fn=eval_val)
    best = min(hist, key=lambda h: h["val_arm_dir_deg"])
    chosen = int(best["step"])
    result["inner_curve"] = hist
    result["chosen_steps"] = chosen
    # final training on all three training repetitions for the chosen number of steps
    final_cfg = FTConfig(mode=mode, steps=chosen, seed=seed, **DEFAULTS[mode])
    data = FoldData(feats, ctx.targets, ctx.masks, ctx.segments(train_reps), teacher)
    def test_curve(model, checkpoint):  # diagnostic only; never used for selection
        return {"test_arm_dir_deg": ctx.score(predict_full(model, checkpoint, feats), test_frames)["arm_dir_deg"]}
    model, checkpoint, test_hist = train(ckpt, data, final_cfg, eval_fn=test_curve if log_curves else None)
    local = predict_full(model, checkpoint, feats)
    result["finetuned"] = ctx.score(local, test_frames)
    result["test_curve"] = test_hist
    np.save(OUT / "cv" / f"{setting}_{model_key}_{mode}_rep{test_rep + 1}_seed{seed}_local.npy", local.astype(np.float16))
    return result


def summarize(results, key):
    rows = [r[key] for r in results if key in r]
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in KEYS if k in rows[0]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=("imu_only", "camera"), required=True)
    parser.add_argument("--model", choices=tuple(CHECKPOINTS), required=True)
    parser.add_argument("--mode", choices=("zeroshot", "full", "head", "scratch"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--curves", action="store_true", help="Also log test-rep curves (diagnostic only)")
    parser.add_argument("--session-csv", type=Path, default=SESSION_CSV, help="imu_raw.csv (camera setting only)")
    args = parser.parse_args()
    (OUT / "cv").mkdir(parents=True, exist_ok=True)
    ctx = Context(args.session_csv)
    results = []
    t0 = time.time()
    for seed in args.seeds:
        for test_rep in range(4):
            r = run_fold(ctx, args.setting, args.model, args.mode, test_rep, seed, args.steps, args.curves)
            results.append(r)
            line = f"[{time.time() - t0:6.0f}s] {args.setting}/{args.model}/{args.mode} seed {seed} test rep {test_rep + 1}: " \
                   f"zeroshot arm {r['zeroshot']['arm_dir_deg']:.1f} | imu_direct {r['imu_direct']['arm_dir_deg']:.1f}"
            if "finetuned" in r:
                line += f" | finetuned arm {r['finetuned']['arm_dir_deg']:.1f} elev {r['finetuned']['arm_elev_deg']:.1f} " \
                        f"elbow {r['finetuned']['elbow_angle_deg']:.1f} (steps {r['chosen_steps']})"
            print(line, flush=True)
    summary = {k: summarize(results, k) for k in ("zeroshot", "imu_direct", "finetuned") if any(k in r for r in results)}
    name = f"{args.setting}_{args.model}_{args.mode}"
    (OUT / "cv" / f"{name}.json").write_text(json.dumps({"config": vars(args), "summary": summary, "folds": results}, indent=1))
    for k, v in summary.items():
        print(f"{name} {k:10s} " + " ".join(f"{m}={mu:.1f}±{sd:.1f}" for m, (mu, sd) in v.items() if m in KEYS[:5]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
