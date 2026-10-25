"""YOLO loading, device selection, and batched two-camera inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from . import DEFAULT_MODEL_PATH


def load_model(path: Path = DEFAULT_MODEL_PATH) -> YOLO:
    if not path.is_file():
        raise FileNotFoundError(f"HPE 모델 파일을 찾을 수 없습니다: {path}\nmodels/weights/yolo26n-pose.pt 파일을 준비하세요.")
    print(f"HPE 모델 로드: {path}")
    return YOLO(str(path))


def resolve_device(requested: str) -> str:
    normalized = requested.strip().lower()
    if normalized in {"", "auto", "gpu", "cuda"}:
        return "0" if torch.cuda.is_available() else "cpu"
    return requested


def use_half_precision(device: str) -> bool:
    return device != "cpu" and torch.cuda.is_available()


def predict_pair(model: YOLO, frame_a: np.ndarray, frame_b: np.ndarray, args):
    return model.predict(source=[frame_a, frame_b], conf=args.conf, imgsz=args.imgsz,
                         device=args.device, half=use_half_precision(args.device),
                         max_det=args.max_persons, verbose=False)
