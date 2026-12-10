"""
GuardEye — Full Pipeline Test
Her sınıftan 3 video alır, tüm modülleri çalıştırır, sonuç özetler.
Kullanım: python scripts/test_pipeline.py
"""
import sys, cv2, csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "venv311/lib/python3.11/site-packages"))

from utils.video_utils import GuardEyeAnalyzer

CLASSES = {
    "normal":     list((ROOT / "data/videos/3class/normal").glob("*.mp4"))[:3],
    "aggressive": list((ROOT / "data/videos/3class/aggressive").glob("*.mp4"))[:3],
    "suspicious": list((ROOT / "data/videos/3class/suspicious").glob("*.mp4"))[:3],
}

FRAME_STRIDE = 3
MAX_FRAMES   = 60

def run_video(vpath, analyzer):
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return None

    action_votes  = Counter()
    risk_scores   = []
    max_risk      = 0.0
    frame_idx = analyzed = 0

    while analyzed < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % FRAME_STRIDE != 0:
            frame_idx += 1
            continue

        result       = analyzer.process_frame(frame)
        action       = result.get("action_label", "normal")
        risk         = result["score_result"]["smoothed_score"]
        level        = result["score_result"]["level"]
        breakdown    = result["score_result"]["breakdown"]

        action_votes[action] += 1
        risk_scores.append(risk)
        max_risk = max(max_risk, risk)

        analyzed  += 1
        frame_idx += 1

    cap.release()

    total = sum(action_votes.values())
    agg_f = action_votes.get("aggressive", 0) / max(total, 1)
    sus_f = action_votes.get("suspicious",  0) / max(total, 1)

    if agg_f >= 0.35:
        predicted = "aggressive"
    elif sus_f >= 0.30:
        predicted = "suspicious"
    else:
        predicted = "normal"

    import numpy as np
    return {
        "predicted":   predicted,
        "max_risk":    round(max_risk, 3),
        "avg_risk":    round(float(np.mean(risk_scores)), 3) if risk_scores else 0,
        "agg_frac":    round(agg_f, 2),
        "sus_frac":    round(sus_f, 2),
        "frames":      analyzed,
        "action_votes": dict(action_votes),
    }


def main():
    print("GuardEye Full Pipeline Testi")
    print("=" * 60)

    analyzer = GuardEyeAnalyzer(enable_sound=False, operating_mode="balanced")

    results = []
    for true_label, paths in CLASSES.items():
        print(f"\n── {true_label.upper()} videoları ──────────────────────────")
        for vpath in paths:
            if not vpath.exists():
                print(f"  SKIP: {vpath.name}")
                continue
            print(f"  {vpath.name} ... ", end="", flush=True)
            r = run_video(vpath, analyzer)
            if r is None:
                print("AÇILAMADI")
                continue
            correct = r["predicted"] == true_label
            sign    = "✓" if correct else "✗"
            print(f"pred={r['predicted']}  max_risk={r['max_risk']}  "
                  f"agg={r['agg_frac']}  sus={r['sus_frac']}  {sign}")
            results.append({"true": true_label, **r})

    print("\n" + "=" * 60)
    print("ÖZET")
    print("=" * 60)
    correct_total = sum(1 for r in results if r["true"] == r["predicted"])
    print(f"Genel doğruluk: {correct_total}/{len(results)} = "
          f"{correct_total/max(len(results),1):.1%}")

    for cls in ["normal", "aggressive", "suspicious"]:
        sub = [r for r in results if r["true"] == cls]
        c   = sum(1 for r in sub if r["predicted"] == cls)
        print(f"  {cls}: {c}/{len(sub)}")


if __name__ == "__main__":
    main()
