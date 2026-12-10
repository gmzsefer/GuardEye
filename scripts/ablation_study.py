"""
GuardEye — Ablation Study
Her modülü sırayla devre dışı bırakarak F1 değişimini ölçer.
"""
import cv2, os, random, sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

random.seed(42)
BASE = ROOT / "data" / "videos" / "real_life_violence" / "Real Life Violence Dataset"
N = 15  # Her sınıftan kaç video test edilsin


def run_test(operating_mode="balanced", disabled_modules=None):
    from utils.video_utils import GuardEyeAnalyzer
    disabled = disabled_modules or []

    results = {"Violence": Counter(), "NonViolence": Counter()}
    for cls in ["Violence", "NonViolence"]:
        for vid in random.sample(os.listdir(str(BASE / cls)), N):
            a = GuardEyeAnalyzer(operating_mode=operating_mode, environment="general")
            cap = cv2.VideoCapture(str(BASE / cls / vid))
            levels = []
            for i in range(90):
                ok, frame = cap.read()
                if not ok: break
                if i % 5 != 0: continue
                result = a.process_frame(frame)
                bd = result["score_result"]["breakdown"]

                # Modülü devre dışı bırak
                score = result["score_result"]["smoothed_score"]
                if "pose" in disabled:
                    score -= bd["pose"]
                if "action" in disabled:
                    score -= bd["action"]
                if "proximity" in disabled:
                    score -= bd["proximity"]
                if "emotion" in disabled:
                    score -= bd["emotion"]

                # Seviyeyi yeniden hesapla
                thresh = a.scorer.thresholds
                if score >= thresh["HIGH"]:    level = "HIGH"
                elif score >= thresh["MEDIUM"]: level = "MEDIUM"
                elif score >= thresh["LOW"]:    level = "LOW"
                else:                           level = "SAFE"
                levels.append(level)
            cap.release()
            if levels:
                results[cls][Counter(levels).most_common(1)[0][0]] += 1

    tp = results["Violence"]["HIGH"] + results["Violence"]["MEDIUM"]
    fp = results["NonViolence"]["HIGH"] + results["NonViolence"]["MEDIUM"]
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall    = tp / N
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return round(precision, 3), round(recall, 3), round(f1, 3)


def main():
    configs = [
        ("Tüm modüller (baseline)",   []),
        ("Pose kapalı",               ["pose"]),
        ("Action kapalı",             ["action"]),
        ("Proximity kapalı",          ["proximity"]),
        ("Emotion kapalı",            ["emotion"]),
        ("Sadece action",             ["pose", "proximity", "emotion"]),
    ]

    print(f"\n{'Konfigürasyon':<35} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("─" * 65)

    import csv
    rows = []
    for name, disabled in configs:
        p, r, f = run_test(disabled_modules=disabled)
        print(f"{name:<35} {p:>10.3f} {r:>8.3f} {f:>8.3f}")
        rows.append({"config": name, "precision": p, "recall": r, "f1": f})

    out = ROOT / "data" / "ablation_study.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "precision", "recall", "f1"])
        w.writeheader(); w.writerows(rows)
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main()
