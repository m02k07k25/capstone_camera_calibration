"""Fine-tune on prepared real sessions and save a checkpoint usable by `python -m capstone_imu predict`.

    # fine-tune on several sessions, evaluate on a held-out one
    python -m capstone_imu.real.train_real --base outputs/models/imu_smpl24_rotations.pt \
        --train outputs/prepared/S1.npz outputs/prepared/S2.npz --test outputs/prepared/S3.npz \
        --steps 600 --output outputs/models/imu_smpl24_rotations_ft.pt

    # within one session: leave-one-segment-out cross-validation (no checkpoint saved)
    python -m capstone_imu.real.train_real --base outputs/models/imu_smpl24_rotations.pt \
        --cv outputs/prepared/real_20261105.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .evaluate import fk_numpy, metrics
from .finetune import FoldData, FTConfig, make_targets, predict_full, train
from .pipeline import run_model

SUMMARY_KEYS = ("arm_dir_deg", "arm_elev_deg", "elbow_angle_deg", "torso_dir_deg")


def load_prepared(path: Path):
    d = np.load(path)
    targets, masks = make_targets(d["label_points"], d["label_valid"])
    return {"path": str(path), "features": d["features"], "segment": d["segment_id"],
            "points": d["label_points"], "valid": d["label_valid"], "targets": targets, "masks": masks}


def bone_lengths(points, valid):
    from .pipeline import bone_lengths_from_labels
    return bone_lengths_from_labels(points, valid)


def concat(sessions, base, segments_of):
    """Concatenate sessions; windows are drawn inside per-session contiguous segments only."""
    feats, targets, masks, teacher, segs = [], [], [], [], []
    offset = 0
    for s in sessions:
        feats.append(s["features"])
        targets.append(s["targets"])
        masks.append(s["masks"])
        teacher.append(run_model(base, s["features"]))
        for a, b in segments_of(s):
            segs.append((a + offset, b + offset))
        offset += len(s["features"])
    return FoldData(np.concatenate(feats), np.concatenate(targets), np.concatenate(masks), segs,
                    np.concatenate(teacher))


def contiguous(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def evaluate_session(model, checkpoint, s, frames=None):
    local = predict_full(model, checkpoint, s["features"])
    sel = (s["segment"] >= 0) if frames is None else frames
    return metrics(fk_numpy(local), s["points"], s["valid"], frames=sel, bone_lengths=bone_lengths(s["points"], s["valid"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="pretrained checkpoint")
    parser.add_argument("--train", type=Path, nargs="*", default=[])
    parser.add_argument("--test", type=Path, nargs="*", default=[])
    parser.add_argument("--cv", type=Path, help="one prepared session: leave-one-segment-out")
    parser.add_argument("--mode", choices=("full", "head", "scratch"), default="full")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--distill", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="save fine-tuned checkpoint here")
    args = parser.parse_args()
    lr = args.lr if args.lr is not None else {"full": 1e-4, "head": 1e-3, "scratch": 1e-3}[args.mode]
    cfg = FTConfig(mode=args.mode, steps=args.steps, lr=lr, seed=args.seed,
                   distill=0.0 if args.mode == "scratch" else args.distill)
    base = str(args.base)

    if args.cv is not None:
        s = load_prepared(args.cv)
        segs = sorted(int(v) for v in np.unique(s["segment"]) if v >= 0)
        rows = []
        for test in segs:
            data = concat([s], base, lambda x: contiguous((x["segment"] >= 0) & (x["segment"] != test)))
            model, checkpoint, _ = train(base, data, cfg)
            m = evaluate_session(model, checkpoint, s, frames=s["segment"] == test)
            zs = metrics(fk_numpy(data.teacher_local), s["points"], s["valid"], frames=s["segment"] == test,
                         bone_lengths=bone_lengths(s["points"], s["valid"]))
            rows.append((m, zs))
            print(f"test segment {test}: fine-tuned arm {m['arm_dir_deg']:.1f} deg (zero-shot {zs['arm_dir_deg']:.1f})", flush=True)
        for key in SUMMARY_KEYS:
            print(f"{key}: fine-tuned {np.mean([r[0][key] for r in rows]):.2f} | zero-shot {np.mean([r[1][key] for r in rows]):.2f}")
        return 0

    if not args.train:
        raise SystemExit("give --train sessions (or --cv)")
    train_sessions = [load_prepared(p) for p in args.train]
    data = concat(train_sessions, base, lambda x: contiguous(x["segment"] >= 0))
    model, checkpoint, _ = train(base, data, cfg)
    for p in args.test:
        s = load_prepared(p)
        m = evaluate_session(model, checkpoint, s)
        zs = metrics(fk_numpy(run_model(base, s["features"])), s["points"], s["valid"], frames=s["segment"] >= 0,
                     bone_lengths=bone_lengths(s["points"], s["valid"]))
        print(f"{p.name}: " + " ".join(f"{k} {m[k]:.1f} (zero-shot {zs[k]:.1f})" for k in SUMMARY_KEYS))
    if args.output is not None:
        out = dict(checkpoint)
        out["model_state_dict"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        out["finetune"] = {"base": base, "train": [str(p) for p in args.train], "config": vars(cfg),
                           "label": "stereo COCO-17 bone directions (camera)", "note": "real-data fine-tune"}
        for key in ("optimizer_state_dict", "latest_model_state_dict"):
            out.pop(key, None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, args.output)
        print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
