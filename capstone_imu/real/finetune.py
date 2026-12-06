"""Fine-tune AMASS-pretrained IMU->SMPL24 models on a real session with stereo labels.

Labels are camera bone directions (unit vectors in the shared world frame), so the
loss is direction based:
    L = sum_b w_b (1 - cos(d_pred_b, d_label_b))  +  lambda * distill(unlabelled joints)
where d_pred comes from forward kinematics of the predicted local rotations with the
SMPL template, and the distillation keeps joints without camera labels (legs, spine,
neck, head, collars, hands) near the pretrained model's predictions.

Evaluation is leave-one-repetition-out: train on 3 repetitions, test on the 4th. The
number of steps is chosen by an inner validation repetition taken from the training
repetitions only; the test repetition never influences training or model selection.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from capstone_imu.core.imu_smpl24 import (IMUSMPL24Model, forward_kinematics, load_model_checkpoint,
                                          rotation_6d_to_matrix)
from capstone_imu.inference.predictor import predict_sequence

from .evaluate import TEMPLATE_OFFSETS

LABEL_BONES = (  # (name, SMPL a, SMPL b, COCO a, COCO b, weight)
    ("left_upper_arm", 16, 18, 5, 7, 1.0),
    ("left_forearm", 18, 20, 7, 9, 1.0),
    ("right_upper_arm", 17, 19, 6, 8, 1.0),
    ("right_forearm", 19, 21, 8, 10, 1.0),
    ("shoulder_line", 17, 16, 6, 5, 0.5),
    ("hip_line", 2, 1, 12, 11, 0.25),
)
TORSO_WEIGHT = 0.5
UNLABELLED_JOINTS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23)


@dataclass
class FTConfig:
    mode: str = "full"            # full | head | scratch
    steps: int = 600
    lr: float = 1e-4
    batch: int = 16
    window: int = 250
    weight_decay: float = 1e-4
    distill: float = 0.5
    l2sp: float = 0.0
    yaw_aug: bool = True
    noise: bool = True
    eval_every: int = 50
    seed: int = 0
    device: str = "cuda"


def make_targets(points: np.ndarray, valid: np.ndarray):
    """Unit bone vectors [T,B,3] and masks [T,B] (+ torso as last bone)."""
    vecs, masks = [], []
    for _, _, _, ca, cb, _ in LABEL_BONES:
        v = points[:, cb] - points[:, ca]
        vecs.append(v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9, None))
        masks.append(valid[:, ca] & valid[:, cb])
    torso = (points[:, 5] + points[:, 6]) / 2 - (points[:, 11] + points[:, 12]) / 2
    vecs.append(torso / np.clip(np.linalg.norm(torso, axis=-1, keepdims=True), 1e-9, None))
    masks.append(valid[:, 5] & valid[:, 6] & valid[:, 11] & valid[:, 12])
    return np.stack(vecs, 1).astype(np.float32), np.stack(masks, 1)


def predicted_bone_vectors(joints: torch.Tensor) -> torch.Tensor:
    vecs = [joints[..., b, :] - joints[..., a, :] for _, a, b, _, _, _ in LABEL_BONES]
    vecs.append((joints[..., 16, :] + joints[..., 17, :]) / 2 - (joints[..., 1, :] + joints[..., 2, :]) / 2)
    return F.normalize(torch.stack(vecs, -2), dim=-1)


BONE_WEIGHTS = torch.tensor([w for *_, w in LABEL_BONES] + [TORSO_WEIGHT])


def yaw_matrix(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    z, o = torch.zeros_like(angle), torch.ones_like(angle)
    return torch.stack((torch.stack((c, -s, z), -1), torch.stack((s, c, z), -1), torch.stack((z, z, o), -1)), -2)


def rotate_features(raw: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """raw [B,T,96] (unnormalized); rotate orientation 6D columns by world yaw R [B,3,3]."""
    x = raw.view(*raw.shape[:2], 8, 12).clone()
    c1 = x[..., 6:9]
    c2 = x[..., 9:12]
    x[..., 6:9] = torch.einsum("bij,btsj->btsi", R, c1)
    x[..., 9:12] = torch.einsum("bij,btsj->btsi", R, c2)
    return x.view_as(raw)


def add_noise(raw: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    x = raw.view(*raw.shape[:2], 8, 12).clone()
    shape = x.shape[:3]
    dev = raw.device
    x[..., 0:3] += 0.05 * torch.randn(*shape, 3, device=dev, generator=generator)
    x[..., 3:6] += 0.01 * torch.randn(*shape, 3, device=dev, generator=generator)
    # constant per-window per-sensor orientation jitter (~1.5 deg) of the 6D columns
    angle = torch.randn(raw.shape[0], 8, 3, device=dev, generator=generator) * math.radians(1.5)
    jit = axis_angle_to_matrix(angle)  # [B,8,3,3]
    x[..., 6:9] = torch.einsum("bsij,btsj->btsi", jit, x[..., 6:9])
    x[..., 9:12] = torch.einsum("bsij,btsj->btsi", jit, x[..., 9:12])
    return x.view_as(raw)


def axis_angle_to_matrix(v: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-9)
    k = v / theta
    K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s = torch.sin(theta)[..., None]
    c = torch.cos(theta)[..., None]
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


def fresh_model_like(model: torch.nn.Module, checkpoint: dict) -> torch.nn.Module:
    config = checkpoint["model_config"]
    if config["architecture"] == "imu_poser_style_bilstm_6d":
        return IMUSMPL24Model(hidden_size=int(config["hidden_size"]), dropout=float(config["dropout"]),
                              layers=int(config.get("layers", 2)))
    from capstone_imu.core.imu_smpl24_tcn import IMUSMPL24TCN
    return IMUSMPL24TCN(channels=int(config["channels"]), dropout=float(config["dropout"]),
                        dilations=tuple(int(v) for v in config["dilations"]))


@dataclass
class FoldData:
    features: np.ndarray          # [T,96] raw (unnormalized)
    targets: np.ndarray           # [T,B,3]
    masks: np.ndarray             # [T,B]
    train_segments: list          # list of (start, stop) frame ranges usable for training windows
    teacher_local: np.ndarray     # [T,24,3,3] pretrained predictions (for distillation)


def sample_batch(data: FoldData, cfg: FTConfig, rng: np.random.Generator):
    lengths = np.array([b - a for a, b in data.train_segments], dtype=float)
    usable = np.clip(lengths - cfg.window + 1, 0, None)
    probs = usable / usable.sum()
    starts = []
    for _ in range(cfg.batch):
        seg = rng.choice(len(data.train_segments), p=probs)
        a, b = data.train_segments[seg]
        starts.append(int(rng.integers(a, b - cfg.window + 1)))
    idx = np.stack([np.arange(s, s + cfg.window) for s in starts])
    return idx


def train(checkpoint_path: str, data: FoldData, cfg: FTConfig, eval_fn=None, log=None):
    """Fine-tune and return (best model state per eval step history, final model)."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    pretrained, checkpoint = load_model_checkpoint(checkpoint_path, device)
    if cfg.mode == "scratch":
        model = fresh_model_like(pretrained, checkpoint).to(device)
    else:
        model = copy.deepcopy(pretrained)
    anchor = {k: v.detach().clone() for k, v in pretrained.state_dict().items()}
    if cfg.mode == "head":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("output_projection")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps)))
    mean = checkpoint["input_mean"].to(device).view(1, 1, -1)
    std = checkpoint["input_std"].to(device).view(1, 1, -1).clamp_min(1e-3)
    feats = torch.from_numpy(data.features).to(device)
    targets = torch.from_numpy(data.targets).to(device)
    masks = torch.from_numpy(data.masks.astype(np.float32)).to(device)
    teacher = torch.from_numpy(data.teacher_local.astype(np.float32)).to(device)
    offsets = TEMPLATE_OFFSETS.to(device)
    weights = BONE_WEIGHTS.to(device)
    unl = torch.tensor(UNLABELLED_JOINTS, device=device)
    history = []
    for step in range(1, cfg.steps + 1):
        model.train()
        idx = torch.from_numpy(sample_batch(data, cfg, rng)).to(device)
        raw = feats[idx]                       # [B,W,96]
        tgt = targets[idx]                     # [B,W,nb,3]
        msk = masks[idx]
        if cfg.yaw_aug:
            ang = torch.rand(raw.shape[0], device=device, generator=gen) * 2 * math.pi
            Ry = yaw_matrix(ang)
            raw = rotate_features(raw, Ry)
            tgt = torch.einsum("bij,btnj->btni", Ry, tgt)
        if cfg.noise:
            raw = add_noise(raw, gen)
        out = model((raw - mean) / std)
        R = rotation_6d_to_matrix(out)        # [B,W,24,3,3]
        joints = forward_kinematics(R, offsets)
        pred = predicted_bone_vectors(joints)
        cos = (pred * tgt).sum(-1)
        loss_dir = ((1 - cos) * msk * weights).sum() / (msk * weights).sum().clamp_min(1.0)
        loss = loss_dir
        if cfg.distill > 0 and cfg.mode != "scratch":
            tr = teacher[idx][:, :, unl]
            rel = R[:, :, unl].transpose(-1, -2) @ tr
            cosang = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
            loss = loss + cfg.distill * (1 - cosang).mean()
        if cfg.l2sp > 0 and cfg.mode == "full":
            reg = sum(((p - anchor[n]) ** 2).sum() for n, p in model.named_parameters())
            loss = loss + cfg.l2sp * reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        if eval_fn is not None and (step % cfg.eval_every == 0 or step == cfg.steps):
            history.append({"step": step, "loss": float(loss_dir.item()), **eval_fn(model, checkpoint)})
            if log:
                log(history[-1])
    model.eval()
    return model, checkpoint, history


@torch.no_grad()
def predict_full(model, checkpoint, features: np.ndarray, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model.eval()
    return predict_sequence(model, features, checkpoint, device, stride=0)
