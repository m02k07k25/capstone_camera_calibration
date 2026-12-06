"""Print the result tables (markdown) from the experiment JSON files."""
from __future__ import annotations

import json
from pathlib import Path


OUT = Path("outputs/real_20261105")
METRICS = (("arm_dir_deg", "팔 분절 방향"), ("arm_elev_deg", "거상각"), ("elbow_angle_deg", "팔꿈치 각도"),
           ("arm_joint_err_mm", "팔꿈치·손목 위치(mm)"), ("torso_dir_deg", "몸통 방향"))
SETTINGS = (("imu_only", "IMU-only 캘리브레이션(현재 수집 방식)"), ("camera", "카메라 보조 캘리브레이션(≈캘리브레이션 자세)"))
MODELS = (("bilstm", "BiLSTM"), ("tcn", "TCN"))
MODES = (("full", "파인튜닝(전체 층)"), ("head", "파인튜닝(출력층만)"), ("scratch", "실측만으로 처음부터 학습"))


def fmt(pair, digits=1):
    mean, std = pair
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def main() -> int:
    for setting, title in SETTINGS:
        print(f"\n### {title}\n")
        print("| 방법 | " + " | ".join(name for _, name in METRICS) + " |")
        print("|---|" + "---:|" * len(METRICS))
        for model, mname in MODELS:
            p = OUT / "cv" / f"{setting}_{model}_full.json"
            if not p.exists():
                continue
            s = json.loads(p.read_text())["summary"]
            print(f"| {mname} 사전학습 그대로(zero-shot) | " + " | ".join(fmt(s["zeroshot"][k], 0 if "mm" in k else 1) for k, _ in METRICS) + " |")
            for mode, label in MODES:
                q = OUT / "cv" / f"{setting}_{model}_{mode}.json"
                if q.exists():
                    sm = json.loads(q.read_text())["summary"]["finetuned"]
                    bold = "**" if mode == "full" else ""
                    print(f"| {bold}{mname} {label}{bold} | " + " | ".join(fmt(sm[k], 0 if "mm" in k else 1) for k, _ in METRICS) + " |")
        p = OUT / "cv" / f"{setting}_bilstm_full.json"
        if p.exists():
            s = json.loads(p.read_text())["summary"]
            print("| IMU-direct(보정된 센서 자세 그대로, 신경망 없음) | " + " | ".join(fmt(s["imu_direct"][k], 0 if "mm" in k else 1) for k, _ in METRICS) + " |")
    for model, mname in MODELS:
        p = OUT / f"robustness_imu_only_{model}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        q = OUT / f"robustness_imu_only_{model}_scratch.json"
        s = json.loads(q.read_text()) if q.exists() else None
        sc = (lambda get: fmt(get(s))) if s else (lambda get: "—")
        print(f"\n### 강건성 — {mname}, IMU-only (팔 분절 방향 오차, °)\n")
        print("| 센서 부착 오차 σ | 사전학습 그대로 | 파인튜닝 | 실측만 처음부터 | IMU-direct |\n|---:|---:|---:|---:|---:|")
        for sigma, v in r["A_perturb"].items():
            print(f"| {sigma}° | {fmt(v['pretrained'])} | {fmt(v['finetuned'])} | "
                  f"{sc(lambda x: x['A_perturb'][sigma]['finetuned'])} | {fmt(v['imu_direct'])} |")
        b = r["B_extrapolate"]
        print("\n| 학습 라벨 | 방법 | 거상 100° 초과 구간 | 100° 이하 구간 |\n|---|---|---:|---:|")
        print(f"| 없음 | 사전학습 그대로 | {b['zeroshot']['high_frames']:.1f} | {b['zeroshot']['low_frames']:.1f} |")
        for key, label in (("labels_below_100deg", "100° 이하만"), ("all_labels", "전체")):
            print(f"| {label} | 파인튜닝 | {fmt(b[key]['high_frames'])} | {fmt(b[key]['low_frames'])} |")
            print(f"| {label} | 실측만 처음부터 | {sc(lambda x: x['B_extrapolate'][key]['high_frames'])} | "
                  f"{sc(lambda x: x['B_extrapolate'][key]['low_frames'])} |")
        c = r["C_data"]
        print("\n| 학습에 쓴 반복 | 라벨 길이 | 사전학습 그대로 | 파인튜닝 | 실측만 처음부터 |\n|---|---:|---:|---:|---:|")
        for k, v in c.items():
            print(f"| {k.split('_')[0]}회 | {v['train_seconds']:.0f} s | {v['zeroshot']:.1f} | {fmt(v['finetuned'])} | "
                  f"{sc(lambda x: x['C_data'][k]['finetuned'])} |")
        print("\n| 월드 방위 | 0° | 90° | 180° | 270° |\n|---|---:|---:|---:|---:|")
        print("| zero-shot 팔 방향 오차 | " + " | ".join(f"{r['D_heading'][d]['arm_dir_deg']:.1f}" for d in ("0", "90", "180", "270")) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
