"""Self-calibrate a two-camera rig from the subject's COCO-17 keypoints.

The 2026-11-05 session was shared without its ChArUco calibration, so the stereo
geometry is recovered from body keypoints seen by both cameras:

1. pair frames on uniform per-camera timelines (camera B interpolated at A times),
2. robust fundamental matrix,
3. grid search of the two focal lengths (principal point = image centre),
4. variable-projection bundle adjustment over focal lengths, radial k1,
   relative rotation/translation, with a bone-length constancy prior.

The result is a metric-up-to-scale reconstruction in camera-A coordinates.
Scale is fixed afterwards from an assumed anthropometric length.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

COCO = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle")
USED = np.arange(13)  # knees/ankles are out of frame
BONES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12))


def interpolate_keypoints(keypoints: np.ndarray, times: np.ndarray, query: np.ndarray) -> np.ndarray:
    out = np.empty((len(query), keypoints.shape[1], 3), dtype=np.float64)
    for j in range(keypoints.shape[1]):
        for c in range(3):
            out[:, j, c] = np.interp(query, times, keypoints[:, j, c])
    # Linear interpolation of confidence is fine; also require both neighbours confident.
    left = np.clip(np.searchsorted(times, query) - 1, 0, len(times) - 1)
    right = np.clip(left + 1, 0, len(times) - 1)
    out[:, :, 2] = np.minimum(keypoints[left, :, 2], keypoints[right, :, 2])
    return out


def load_pairs(pose_a: Path, pose_b: Path, duration: float, offset_b: float = 0.0):
    a = np.load(pose_a)
    b = np.load(pose_b)
    ka = a["keypoints"].astype(np.float64)
    kb = b["keypoints"].astype(np.float64)
    ta = np.arange(len(ka)) * duration / len(ka)
    tb = np.arange(len(kb)) * duration / len(kb) + offset_b
    inside = (ta >= tb[0]) & (ta <= tb[-1])
    kb_at_a = interpolate_keypoints(kb, tb, ta)
    size_a = tuple(int(v) for v in a["image_size"])
    size_b = tuple(int(v) for v in b["image_size"])
    return ka, kb_at_a, ta, inside, size_a, size_b


def normalize(points: np.ndarray, f: float, c: np.ndarray, k1: float) -> np.ndarray:
    """Pixel -> undistorted normalized coordinates (one fixed-point refinement step x3)."""
    xd = (points - c) / f
    xu = xd.copy()
    for _ in range(3):
        r2 = (xu ** 2).sum(-1, keepdims=True)
        xu = xd / (1.0 + k1 * r2)
    return xu


def project(points3d: np.ndarray, R: np.ndarray, t: np.ndarray, f: float, c: np.ndarray, k1: float) -> np.ndarray:
    cam = points3d @ R.T + t
    xy = cam[..., :2] / cam[..., 2:3]
    r2 = (xy ** 2).sum(-1, keepdims=True)
    return xy * (1.0 + k1 * r2) * f + c


def triangulate(xa: np.ndarray, xb: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear triangulation in normalized coordinates (inhomogeneous least squares). xa,xb: [N,2]."""
    P1 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = np.hstack((R, t.reshape(3, 1)))
    A = np.stack((
        xa[:, 0:1] * P1[2] - P1[0],
        xa[:, 1:2] * P1[2] - P1[1],
        xb[:, 0:1] * P2[2] - P2[0],
        xb[:, 1:2] * P2[2] - P2[1],
    ), axis=1)  # [N,4,4]
    A3 = A[:, :, :3]
    b = -A[:, :, 3]
    M = np.einsum("nij,nik->njk", A3, A3)
    rhs = np.einsum("nij,ni->nj", A3, b)
    return np.linalg.solve(M, rhs[..., None])[..., 0]


def unpack(params: np.ndarray):
    fa, fb = np.exp(params[0]), np.exp(params[1])
    k1a, k1b = params[2], params[3]
    R = Rotation.from_rotvec(params[4:7]).as_matrix()
    theta, phi = params[7], params[8]
    t = np.array((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)))
    return fa, fb, k1a, k1b, R, t


def pack(fa, fb, k1a, k1b, R, t) -> np.ndarray:
    t = t / np.linalg.norm(t)
    theta = np.arccos(np.clip(t[2], -1, 1))
    phi = np.arctan2(t[1], t[0])
    return np.concatenate(([np.log(fa), np.log(fb), k1a, k1b], Rotation.from_matrix(R).as_rotvec(), [theta, phi]))


class SelfCalibration:
    def __init__(self, ka, kb, valid_frames, size_a, size_b, conf_threshold=0.5, bone_weight=30.0):
        self.ca = np.array((size_a[0] / 2.0, size_a[1] / 2.0))
        self.cb = np.array((size_b[0] / 2.0, size_b[1] / 2.0))
        frames = np.where(valid_frames)[0]
        self.frames = frames
        conf = np.minimum(ka[frames][:, USED, 2], kb[frames][:, USED, 2])
        self.mask = conf >= conf_threshold  # [F,13]
        self.ua = ka[frames][:, USED, :2]
        self.ub = kb[frames][:, USED, :2]
        self.bone_weight = bone_weight
        self.bones = [(i, j) for i, j in BONES if i in USED and j in USED]

    def reconstruct(self, params):
        fa, fb, k1a, k1b, R, t = unpack(params)
        flat = self.mask.reshape(-1)
        xa = normalize(self.ua.reshape(-1, 2)[flat], fa, self.ca, k1a)
        xb = normalize(self.ub.reshape(-1, 2)[flat], fb, self.cb, k1b)
        X = np.full((flat.size, 3), np.nan)
        X[flat] = triangulate(xa, xb, R, t)
        return X.reshape(self.mask.shape + (3,))

    def residuals(self, params):
        fa, fb, k1a, k1b, R, t = unpack(params)
        X = self.reconstruct(params)
        m = self.mask
        pa = project(X[m], np.eye(3), np.zeros(3), fa, self.ca, k1a)
        pb = project(X[m], R, t, fb, self.cb, k1b)
        reproj = np.concatenate(((pa - self.ua[m]).ravel(), (pb - self.ub[m]).ravel()))
        bone_terms = []
        for i, j in self.bones:
            ok = m[:, i] & m[:, j]
            length = np.linalg.norm(X[ok, i] - X[ok, j], axis=-1)
            med = np.median(length)
            bone_terms.append(self.bone_weight * (length / med - 1.0))
        # Cheirality: points must be in front of both cameras.
        depth_a = X[m][:, 2]
        depth_b = (X[m] @ R.T + t)[:, 2]
        cheiral = 100.0 * (np.clip(-depth_a, 0, None) + np.clip(-depth_b, 0, None))
        return np.concatenate((reproj, *bone_terms, cheiral))

    def report(self, params):
        fa, fb, k1a, k1b, R, t = unpack(params)
        X = self.reconstruct(params)
        m = self.mask
        pa = project(X[m], np.eye(3), np.zeros(3), fa, self.ca, k1a)
        pb = project(X[m], R, t, fb, self.cb, k1b)
        ea = np.linalg.norm(pa - self.ua[m], axis=-1)
        eb = np.linalg.norm(pb - self.ub[m], axis=-1)
        bones = {}
        for i, j in self.bones:
            ok = m[:, i] & m[:, j]
            length = np.linalg.norm(X[ok, i] - X[ok, j], axis=-1)
            bones[f"{COCO[i]}-{COCO[j]}"] = {
                "median": float(np.median(length)),
                "cv": float(np.std(length) / np.mean(length)),
                "p5_p95_ratio": float(np.percentile(length, 95) / np.percentile(length, 5)),
            }
        baseline_angle = float(np.degrees(np.arccos(np.clip(np.trace(R) / 2 - 0.5, -1, 1))))
        return {
            "f_a": float(fa), "f_b": float(fb), "k1_a": float(k1a), "k1_b": float(k1b),
            "R_b_from_a": R.tolist(), "t_b_from_a_unit": t.tolist(),
            "relative_rotation_deg": baseline_angle,
            "camera_b_center_in_a": (-R.T @ t).tolist(),
            "reproj_px_median_a": float(np.median(ea)), "reproj_px_median_b": float(np.median(eb)),
            "reproj_px_p90_a": float(np.percentile(ea, 90)), "reproj_px_p90_b": float(np.percentile(eb, 90)),
            "bones": bones,
            "points_used": int(m.sum()),
            "frames_used": int(len(self.frames)),
        }


def initial_from_fundamental(cal: SelfCalibration, f_grid):
    m = cal.mask
    pa = cal.ua[m]
    pb = cal.ub[m]
    F, inliers = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 4.0, 0.9999, 20000)
    inlier_ratio = float(inliers.mean())
    candidates = []
    for fa in f_grid:
        for fb in f_grid:
            Ka = np.array([[fa, 0, cal.ca[0]], [0, fa, cal.ca[1]], [0, 0, 1]])
            Kb = np.array([[fb, 0, cal.cb[0]], [0, fb, cal.cb[1]], [0, 0, 1]])
            E = Kb.T @ F @ Ka
            s = np.linalg.svd(E, compute_uv=False)
            sv_ratio = s[1] / s[0]
            sel = inliers.ravel() == 1
            xa = normalize(pa[sel], fa, cal.ca, 0.0)
            xb = normalize(pb[sel], fb, cal.cb, 0.0)
            _, R, t, _ = cv2.recoverPose(E, xa, xb, np.eye(3))
            params = pack(fa, fb, 0.0, 0.0, R, t.ravel())
            r = cal.residuals(params)
            cost = float(np.mean(np.minimum(r ** 2, 400.0)))
            candidates.append((cost, fa, fb, sv_ratio, params))
    candidates.sort(key=lambda item: item[0])
    return F, inlier_ratio, candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-a", type=Path, required=True)
    parser.add_argument("--pose-b", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bone-weight", type=float, default=30.0)
    parser.add_argument("--frame-step", type=int, default=2, help="Subsample frames for the optimisation")
    args = parser.parse_args()

    ka, kb, ta, inside, size_a, size_b = load_pairs(args.pose_a, args.pose_b, args.duration)
    use = inside.copy()
    use[np.arange(len(use)) % args.frame_step != 0] = False
    cal = SelfCalibration(ka, kb, use, size_a, size_b, bone_weight=args.bone_weight)
    f_grid = np.arange(700, 3001, 100, dtype=float)
    F, inlier_ratio, candidates = initial_from_fundamental(cal, f_grid)
    print(f"F inlier ratio {inlier_ratio:.3f}; best grid candidates:")
    for cost, fa, fb, svr, _ in candidates[:8]:
        print(f"  fa={fa:.0f} fb={fb:.0f} cost={cost:.2f} E sv ratio={svr:.3f}")

    results = []
    for cost, fa, fb, svr, params in candidates[:6]:
        sol = least_squares(cal.residuals, params, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=200)
        rep = cal.report(sol.x)
        rep["cost"] = float(sol.cost)
        rep["init"] = {"f_a": fa, "f_b": fb}
        results.append((sol.cost, sol.x, rep))
        print(f"  init fa={fa:.0f} fb={fb:.0f} -> fa={rep['f_a']:.0f} fb={rep['f_b']:.0f} k1=({rep['k1_a']:.3f},{rep['k1_b']:.3f}) "
              f"rot={rep['relative_rotation_deg']:.1f}deg reproj med=({rep['reproj_px_median_a']:.2f},{rep['reproj_px_median_b']:.2f}) cost={sol.cost:.1f}")
    results.sort(key=lambda item: item[0])
    best_cost, best_params, best_report = results[0]
    best_report["fundamental_inlier_ratio"] = inlier_ratio
    best_report["params"] = best_params.tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(best_report, indent=2))
    print(json.dumps({k: v for k, v in best_report.items() if k != "params"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
