"""Run a COCO-17 pose model on every frame of a recorded AVI and keep the main person.

Usage:
    python -m capstone_imu.real.video_pose2d --video camera_a.avi --output pose2d_a.npz \
        --model yolo26x-pose.pt --imgsz 1280
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def select_main_person(boxes: np.ndarray, scores: np.ndarray, previous_center: np.ndarray | None) -> int:
    """Largest confident box, preferring continuity with the previous frame."""
    if len(boxes) == 1:
        return 0
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    score = areas * scores
    if previous_center is not None:
        centers = np.stack(((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2), axis=1)
        distance = np.linalg.norm(centers - previous_center, axis=1)
        score = score / (1.0 + distance / 200.0)
    return int(np.argmax(score))


def run(video: Path, output: Path, model_name: str, imgsz: int, conf: float, device: str, batch: int) -> None:
    from ultralytics import YOLO

    model = YOLO(model_name)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {video}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keypoints = np.full((frame_count, 17, 3), np.nan, dtype=np.float32)
    boxes = np.full((frame_count, 5), np.nan, dtype=np.float32)
    person_count = np.zeros(frame_count, dtype=np.int16)
    previous_center = None
    index = 0
    started = time.time()
    while True:
        frames = []
        for _ in range(batch):
            ok, image = capture.read()
            if not ok:
                break
            frames.append(image)
        if not frames:
            break
        results = model.predict(frames, imgsz=imgsz, conf=conf, device=device, half=True, verbose=False)
        for result in results:
            if index >= frame_count:
                break
            if result.boxes is not None and len(result.boxes) > 0 and result.keypoints is not None:
                b = result.boxes.xyxy.cpu().numpy()
                s = result.boxes.conf.cpu().numpy()
                k = result.keypoints.data.cpu().numpy()  # [P,17,3] x,y,conf
                chosen = select_main_person(b, s, previous_center)
                keypoints[index] = k[chosen]
                boxes[index, :4] = b[chosen]
                boxes[index, 4] = s[chosen]
                person_count[index] = len(b)
                previous_center = np.array(((b[chosen, 0] + b[chosen, 2]) / 2, (b[chosen, 1] + b[chosen, 3]) / 2))
            index += 1
        if index % 200 < batch:
            print(f"{video.name}: {index}/{frame_count} frames ({time.time() - started:.1f}s)", flush=True)
    capture.release()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        keypoints=keypoints[:index],
        boxes=boxes[:index],
        person_count=person_count[:index],
        image_size=np.array((width, height)),
        model=np.array(model_name),
        imgsz=np.array(imgsz),
        source_video=np.array(str(video)),
    )
    detected = np.isfinite(keypoints[:index, 0, 0]).mean()
    print(f"Saved {output}: {index} frames, person detected in {detected:.1%}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="yolo26x-pose.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    run(args.video, args.output, args.model, args.imgsz, args.conf, args.device, args.batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
