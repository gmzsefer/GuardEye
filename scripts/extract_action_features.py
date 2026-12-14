"""
GuardEye — extract window features for the action classifier.

Every video in data/videos/3class/<class>/ is read the same way the dashboard
reads it: every REF_STRIDE-th frame from the start, up to MAX_SAMPLED frames.
Each sampled frame gives a small grayscale image (optical flow) and MediaPipe
pose keypoints. Windows of WINDOW frames (step WINDOW_STEP) become feature rows.

Output: data/action_features.npz with X, y, video (one row per window).
Usage:  python scripts/extract_action_features.py [--workers 6]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.action_features import REF_STRIDE, WINDOW, to_flow_gray, window_features  # noqa: E402

CLASSES = ["normal", "aggressive", "suspicious"]
DATA = ROOT / "data" / "videos" / "3class"
OUT = ROOT / "data" / "action_features.npz"
MAX_SAMPLED = 150      # 150 sampled frames x stride 3 = first ~15 s of video
WINDOW_STEP = 5

_pose = None


def _init():
    global _pose
    from modules.pose_estimation import PoseEstimator
    _pose = PoseEstimator()


def video_rows(args):
    path, label = args
    cap = cv2.VideoCapture(str(path))
    grays, kps, idx = [], [], 0
    while len(grays) < MAX_SAMPLED:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % REF_STRIDE == 0:
            grays.append(to_flow_gray(frame))
            kps.append(_pose.estimate(frame))
        idx += 1
    cap.release()
    rows = []
    for start in range(0, max(len(grays) - WINDOW + 1, 0), WINDOW_STEP):
        rows.append(window_features(grays[start:start + WINDOW], kps[start:start + WINDOW]))
    return path.name, label, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    jobs = [(p, c) for c in CLASSES for p in sorted((DATA / c).glob("*"))
            if p.suffix.lower() in {".mp4", ".avi", ".mov"}]
    print(f"{len(jobs)} videos")
    X, y, vid = [], [], []
    with Pool(a.workers, initializer=_init) as pool:
        for i, (name, label, rows) in enumerate(pool.imap_unordered(video_rows, jobs), 1):
            X += rows
            y += [label] * len(rows)
            vid += [name] * len(rows)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} videos, {len(X)} windows", flush=True)
    np.savez(OUT, X=np.array(X, dtype=np.float32), y=np.array(y), video=np.array(vid))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
