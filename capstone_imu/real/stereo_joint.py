"""Joint stereo self-calibration: keypoint reprojection + scene vanishing directions + bone constancy.

Unknowns: f_A, f_B (principal point = image centre, no distortion), R, t (unit) of B w.r.t. A.
Constraints:
  * robust reprojection of the subject's COCO keypoints in both views,
  * the screen's vertical borders give the same 3D 'up' direction in both cameras,
  * the screen's top edge is one horizontal 3D direction seen in both cameras,
  * forearm / upper-arm lengths are constant over the motion.
The IMU is deliberately NOT used here so it can serve as an independent check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .stereo_selfcal import load_pairs, normalize, project, triangulate

# Screen-border segments detected with HoughLinesP on the median background (full-resolution pixels).
VERTICAL_A = [((360, 639), (402, 0)), ((326, 1079), (352, 740)), ((306, 867), (333, 547)),
              ((1828, 106), (1917, 655)), ((1845, 102), (1916, 529))]
VERTICAL_B = [((373, 635), (457, 52)), ((398, 621), (478, 51)), ((1760, 19), (1866, 540)),
              ((1826, 455), (1898, 863)), ((1756, 96), (1827, 461))]
TOP_EDGE_A = ((1366, 2), (1866, 106))
TOP_EDGE_B = ((872, 39), (1296, 27))
KEYPOINTS = np.array([0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12])
BONES = ((5, 7), (7, 9), (6, 8), (8, 10))


def homogeneous_line(p, q):
    line = np.cross((p[0], p[1], 1.0), (q[0], q[1], 1.0))
    return line / np.linalg.norm(line[:2])


def vanishing_point(segments):
    _, _, vt = np.linalg.svd(np.asarray([homogeneous_line(p, q) for p, q in segments]))
    return vt[-1]


def K(f, c):
    return np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])


def up_direction(vp, f, c):
    d = np.linalg.solve(K(f, c), vp)
    d /= np.linalg.norm(d)
    return -d if d[1] > 0 else d


class JointCalibration:
    def __init__(self, ka, kb, frames, size_a, size_b, conf=0.6, vp_sigma_deg=0.5, bone_sigma=0.05):
        self.ca = np.array((size_a[0] / 2, size_a[1] / 2))
        self.cb = np.array((size_b[0] / 2, size_b[1] / 2))
        c = np.minimum(ka[frames][:, KEYPOINTS, 2], kb[frames][:, KEYPOINTS, 2])
        self.mask = c >= conf
        self.ua = ka[frames][:, KEYPOINTS, :2]
        self.ub = kb[frames][:, KEYPOINTS, :2]
        self.vp_a = vanishing_point(VERTICAL_A)
        self.vp_b = vanishing_point(VERTICAL_B)
        self.top_a = homogeneous_line(*TOP_EDGE_A)
        self.top_b = homogeneous_line(*TOP_EDGE_B)
        self.vp_sigma = np.radians(vp_sigma_deg)
        self.bone_sigma = bone_sigma
        self.index = {k: i for i, k in enumerate(KEYPOINTS)}

    @staticmethod
    def unpack(x):
        fa, fb = np.exp(x[0]), np.exp(x[1])
        R = Rotation.from_rotvec(x[2:5]).as_matrix()
        t = x[5:8] / np.linalg.norm(x[5:8])
        return fa, fb, R, t

    def points(self, x):
        fa, fb, R, t = self.unpack(x)
        flat = self.mask.reshape(-1)
        X = np.full((flat.size, 3), np.nan)
        X[flat] = triangulate(normalize(self.ua.reshape(-1, 2)[flat], fa, self.ca, 0.0),
                              normalize(self.ub.reshape(-1, 2)[flat], fb, self.cb, 0.0), R, t)
        return X.reshape(self.mask.shape + (3,))

    def residuals(self, x, parts=False):
        fa, fb, R, t = self.unpack(x)
        X = self.points(x)
        m = self.mask
        ra = project(X[m], np.eye(3), np.zeros(3), fa, self.ca, 0.0) - self.ua[m]
        rb = project(X[m], R, t, fb, self.cb, 0.0) - self.ub[m]
        reproj = np.concatenate((ra.ravel(), rb.ravel()))
        up_a = up_direction(self.vp_a, fa, self.ca)
        up_b = up_direction(self.vp_b, fb, self.cb)
        vert = np.cross(R @ up_a, up_b) / self.vp_sigma  # ~sin(angle) per axis
        n_a = K(fa, self.ca).T @ self.top_a
        n_b = K(fb, self.cb).T @ self.top_b
        h = np.cross(n_a, up_a)
        h /= np.linalg.norm(h)
        horiz = np.array([(n_b / np.linalg.norm(n_b)) @ (R @ h) / self.vp_sigma])
        bones = []
        for i, j in BONES:
            ok = m[:, self.index[i]] & m[:, self.index[j]]
            L = np.linalg.norm(X[ok, self.index[i]] - X[ok, self.index[j]], axis=-1)
            bones.append((L / np.median(L) - 1.0) / self.bone_sigma)
        bones = np.concatenate(bones)
        # scale the dense terms so each family has comparable total weight
        w_reproj = 1.0 / np.sqrt(max(len(reproj), 1) / 2000.0)
        w_bone = 1.0 / np.sqrt(max(len(bones), 1) / 500.0)
        if parts:
            return {"reproj": reproj, "vert": vert, "horiz": horiz, "bones": bones}
        return np.concatenate((w_reproj * reproj / 3.0, vert * 10.0, horiz * 10.0, w_bone * bones))


def initial_extrinsics(cal: JointCalibration, fa, fb):
    m = cal.mask
    pa, pb = cal.ua[m], cal.ub[m]
    F, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 4.0, 0.9999, 20000)
    E = K(fb, cal.cb).T @ F @ K(fa, cal.ca)
    sel = inl.ravel() == 1
    _, R, t, _ = cv2.recoverPose(E, normalize(pa[sel], fa, cal.ca, 0), normalize(pb[sel], fb, cal.cb, 0), np.eye(3))
    return np.concatenate(([np.log(fa), np.log(fb)], Rotation.from_matrix(R).as_rotvec(), t.ravel()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-a", type=Path, required=True)
    parser.add_argument("--pose-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--frame-step", type=int, default=2)
    args = parser.parse_args()
    ka, kb, ta, inside, size_a, size_b = load_pairs(args.pose_a, args.pose_b, args.duration)
    frames = np.where(inside)[0][::args.frame_step]
    cal = JointCalibration(ka, kb, frames, size_a, size_b)
    results = []
    for fa0, fb0 in ((1500, 900), (1900, 1250), (2300, 1600), (1600, 1600), (2600, 1900)):
        x0 = initial_extrinsics(cal, fa0, fb0)
        sol = least_squares(cal.residuals, x0, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=300)
        fa, fb, R, t = cal.unpack(sol.x)
        p = cal.residuals(sol.x, parts=True)
        e = np.linalg.norm(p["reproj"].reshape(-1, 2), axis=1)
        info = {"init": [fa0, fb0], "f_a": float(fa), "f_b": float(fb), "cost": float(sol.cost),
                "relative_rotation_deg": float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))),
                "reproj_median_px": float(np.median(e)), "reproj_p90_px": float(np.percentile(e, 90)),
                "vertical_mismatch_deg": float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(p["vert"]) * cal.vp_sigma)))),
                "horizontal_mismatch_deg": float(np.degrees(np.arcsin(min(1.0, abs(p["horiz"][0]) * cal.vp_sigma)))),
                "bone_rel_std": float(np.std(p["bones"]) * cal.bone_sigma),
                "params": sol.x.tolist()}
        results.append(info)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k != "params"}), flush=True)
    best = dict(min(results, key=lambda r: r["cost"]))
    fa, fb, R, t = JointCalibration.unpack(np.asarray(best["params"]))
    best.update({"R_b_from_a": R.tolist(), "t_b_from_a_unit": t.tolist(),
                 "up_a": up_direction(cal.vp_a, fa, cal.ca).tolist(),
                 "up_b": up_direction(cal.vp_b, fb, cal.cb).tolist(),
                 "all_candidates": results})
    args.output.write_text(json.dumps(best, indent=2))
    print("best:", {k: best[k] for k in ("f_a", "f_b", "relative_rotation_deg", "reproj_median_px", "vertical_mismatch_deg", "bone_rel_std")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
