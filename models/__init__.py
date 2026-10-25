"""Model code and the default local weight path; no inference imports at startup."""

from pathlib import Path


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "weights" / "yolo26n-pose.pt"
