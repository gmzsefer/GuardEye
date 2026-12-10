"""
Her sınıftaki videoların gerçek optical flow değerlerini ölçer.
Bu değerlere bakarak action_recognition.py eşiklerini ayarlarız.
"""
import csv
import sys
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES = ["normal", "aggressive", "suspicious", "panic"]


def get_motion_features(video_path, max_frames=60, stride=5):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frame_buf = []
    idx = 0
    while len(frame_buf) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frame_buf.append(frame)
        idx += 1
    cap.release()

    if len(frame_buf) < 3:
        return None

    magnitudes, chaoses = [], []
    for i in range(len(frame_buf) - 1):
        prev = cv2.cvtColor(frame_buf[i],   cv2.COLOR_BGR2GRAY)
        curr = cv2.cvtColor(frame_buf[i+1], cv2.COLOR_BGR2GRAY)
        prev = cv2.resize(prev, (160, 90))
        curr = cv2.resize(curr, (160, 90))
        try:
            flow = cv2.calcOpticalFlowFarneback(
                prev, curr, None,
                pyr_scale=0.5, levels=3, winsize=13,
                iterations=3, poly_n=5, poly_sigma=1.1, flags=0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            magnitudes.append(float(np.mean(mag)))
            chaoses.append(float(np.std(ang)))
        except Exception:
            pass

    if not magnitudes:
        return None

    return {
        "velocity_mean": round(np.mean(magnitudes), 4),
        "velocity_max":  round(np.max(magnitudes), 4),
        "chaos_mean":    round(np.mean(chaoses), 4),
        "accel":         round(np.std(magnitudes), 4),
    }


def main():
    label_csv = ROOT / "data" / "labels_4class.csv"
    entries = []
    with open(label_csv) as f:
        for row in csv.DictReader(f):
            entries.append((Path(row["path"]), row["label"]))

    stats = defaultdict(list)
    total = len(entries)

    for i, (path, label) in enumerate(entries, 1):
        if not path.exists():
            continue
        print(f"[{i}/{total}] {path.name} ({label})", end=" ... ", flush=True)
        feat = get_motion_features(path)
        if feat:
            stats[label].append(feat)
            print(f"vel={feat['velocity_mean']:.3f} chaos={feat['chaos_mean']:.3f}")
        else:
            print("SKIP")

    print("\n\n═══ SONUÇ ═══════════════════════════════════════")
    print(f"{'Class':<12} {'vel_mean':>9} {'vel_max':>9} {'chaos':>9} {'accel':>9} {'N':>5}")
    print("─" * 55)
    for cls in CLASSES:
        feats = stats[cls]
        if not feats:
            continue
        vm  = np.mean([f["velocity_mean"] for f in feats])
        vmx = np.mean([f["velocity_max"]  for f in feats])
        ch  = np.mean([f["chaos_mean"]    for f in feats])
        ac  = np.mean([f["accel"]         for f in feats])
        print(f"{cls:<12} {vm:>9.3f} {vmx:>9.3f} {ch:>9.3f} {ac:>9.3f} {len(feats):>5}")

    # CSV'ye kaydet
    out = ROOT / "data" / "motion_stats_4class.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class","velocity_mean","velocity_max","chaos_mean","accel"])
        for cls in CLASSES:
            for feat in stats[cls]:
                w.writerow([cls, feat["velocity_mean"], feat["velocity_max"],
                            feat["chaos_mean"], feat["accel"]])
    print(f"\nDetaylı CSV: {out}")


if __name__ == "__main__":
    main()
