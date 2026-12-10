"""
GuardEye – Evaluation Script
Classes: normal / aggressive / suspicious
Outputs: per-class metrics, FAR, TTA, confusion matrix PNG, AUC-ROC PNG
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "venv311" / "lib" / "python3.11" / "site-packages"))

import cv2
import numpy as np

from utils.video_utils import GuardEyeAnalyzer

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
CLASSES = ["normal", "aggressive", "suspicious"]
ROOT = Path(__file__).resolve().parent


# ── Label loading ────────────────────────────────────────────────────────────

def load_4class_labels(csv_path):
    """
    Reads labels_4class.csv with columns: filename, label, path
    Returns list of (abs_path, label_str)
    """
    entries = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row.get("label", "").strip().lower()
            path  = row.get("path", "").strip()
            if label in CLASSES and path:
                entries.append((Path(path), label))
    return entries


# ── Single video evaluation ──────────────────────────────────────────────────

def _reset_analyzer(analyzer):
    """
    Analyzer state'ini sıfırla (modelleri yeniden yüklemeden).
    Video başında çağrılır — buffer'lar ve tracker temizlenir.
    """
    from collections import deque
    ar = analyzer.action
    ar.frame_buffer.clear()
    ar.pose_buffer.clear()
    ar._prev_gray = None
    ar._mag_history.clear()
    ar._chaos_history.clear()
    ar._last_label = "normal"
    ar._last_conf  = 0.0
    ar._frames_since_update = 0
    ar._action_history.clear()
    if hasattr(ar, '_prev_gray_fb'):
        ar._prev_gray_fb = None
    analyzer.tracker.tracks.clear() if hasattr(analyzer.tracker, 'tracks') else None
    try: analyzer.tracker.reset()
    except Exception: pass


def evaluate_video(video_path, frame_stride, max_frames, operating_mode,
                   analyzer=None):
    """
    Returns predicted class and confidence scores per class.
    Prediction = most frequent action label across analyzed frames.
    analyzer: önceden oluşturulmuş GuardEyeAnalyzer (None ise yeni oluşturulur).
    """
    if analyzer is None:
        analyzer = GuardEyeAnalyzer(enable_sound=False, operating_mode=operating_mode)
    else:
        _reset_analyzer(analyzer)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    action_votes = Counter()
    scores_by_class = defaultdict(list)
    timestamps, risk_scores, risk_levels = [], [], []
    frame_index = analyzed = 0
    max_risk = 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    while analyzed < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % frame_stride != 0:
            frame_index += 1
            continue

        result = analyzer.process_frame(frame)
        action = result.get("action_label", "normal")
        risk   = result["score_result"]["smoothed_score"]
        level  = result["score_result"]["level"]

        # Map legacy labels
        if action in ("fighting", "pushing", "aggressive_movement"):
            action = "aggressive"
        elif action in ("sudden_movement",):
            action = "panic"
        elif action in ("active",):
            action = "suspicious"
        elif action not in CLASSES:
            action = "normal"

        action_votes[action] += 1
        scores_by_class[action].append(risk)
        max_risk = max(max_risk, risk)

        timestamps.append(frame_index / fps)
        risk_scores.append(risk)
        risk_levels.append(level)

        analyzed += 1
        frame_index += 1

    cap.release()

    if not action_votes:
        return None

    total_votes = sum(action_votes.values())
    confidence = {cls: action_votes[cls] / total_votes for cls in CLASSES}

    # Tahmin mantığı: agresif sinyal eşiği
    # Normal → en az %30 aggressive/suspicious oyu varsa o sınıfı tercih et
    # Bu çoğunluk oyuna göre çok daha iyi recall sağlar
    agg_frac = confidence.get("aggressive", 0)
    sus_frac  = confidence.get("suspicious", 0)

    # Aggressive: 1/5 pencere yeterli (kısa videolar için düşük eşik)
    # Suspicious: 1/4 pencere yeterli — ama isolated/kısa suspicious sinyali
    #             false positive yaratabilir, bu yüzden 0.20 eşiği kullanıyoruz
    if agg_frac >= 0.20:
        predicted = "aggressive"
    elif sus_frac >= 0.25:
        predicted = "suspicious"
    else:
        predicted = "normal"

    # TTA: ilk HIGH/MEDIUM risk frame'inin zamanı (saniye)
    tta = None
    for ts, risk, level in zip(timestamps, risk_scores, risk_levels):
        if level in ("HIGH", "MEDIUM"):
            tta = round(ts, 2)
            break

    return {
        "video_name": video_path.name,
        "predicted":  predicted,
        "confidence": confidence,
        "max_risk":   round(max_risk, 3),
        "action_votes": dict(action_votes),
        "analyzed_frames": analyzed,
        "tta_seconds": tta,
    }


# ── Metrics ──────────────────────────────────────────────────────────────────

def compute_multiclass_metrics(y_true, y_pred, y_scores):
    """
    y_true:   list of true class strings
    y_pred:   list of predicted class strings
    y_scores: list of dicts {class: confidence}
    Returns dict with per-class and overall metrics.
    """
    from sklearn.metrics import (
        classification_report, confusion_matrix,
        roc_auc_score, ConfusionMatrixDisplay
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import label_binarize

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    # Classification report
    report = classification_report(
        y_true, y_pred, labels=CLASSES,
        output_dict=True, zero_division=0
    )

    # AUC-ROC (one-vs-rest)
    y_bin   = label_binarize(y_true, classes=CLASSES)
    y_score_matrix = np.array([
        [s.get(cls, 0.0) for cls in CLASSES]
        for s in y_scores
    ])
    try:
        # Sadece test setinde bulunan sınıfları kullan
        present = sorted(set(y_true))
        if len(present) >= 2:
            y_bin_present = label_binarize(y_true, classes=CLASSES)
            auc_roc = roc_auc_score(y_bin_present, y_score_matrix,
                                    multi_class="ovr", average="macro")
        else:
            auc_roc = None
    except Exception:
        auc_roc = None

    return cm, report, auc_roc


def save_confusion_matrix(cm, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(CLASSES)), yticks=range(len(CLASSES)),
        xticklabels=CLASSES, yticklabels=CLASSES,
        ylabel="True label", xlabel="Predicted label",
        title="GuardEye – 4-Class Confusion Matrix"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix kaydedildi: {out_path}")


def save_roc_curves(y_true, y_scores, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    y_bin = label_binarize(y_true, classes=CLASSES)
    y_score_matrix = np.array([
        [s.get(cls, 0.0) for cls in CLASSES]
        for s in y_scores
    ])

    colors = ["#e74c3c", "#e67e22", "#3498db", "#2ecc71"]
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (cls, color) in enumerate(zip(CLASSES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score_matrix[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{cls} (AUC = {roc_auc:.2f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlim=[0, 1], ylim=[0, 1.02],
           xlabel="False Positive Rate",
           ylabel="True Positive Rate",
           title="GuardEye – ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"ROC eğrileri kaydedildi: {out_path}")


def save_metrics_bar(report, out_path):
    """Per-class precision/recall/F1 bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = {"Precision": [], "Recall": [], "F1": []}
    for cls in CLASSES:
        m = report.get(cls, {})
        metrics["Precision"].append(m.get("precision", 0))
        metrics["Recall"].append(m.get("recall", 0))
        metrics["F1"].append(m.get("f1-score", 0))

    x = range(len(CLASSES))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    for i, (metric, vals) in enumerate(metrics.items()):
        bars = ax.bar([xi + i * width for xi in x], vals, width,
                      label=metric, color=colors[i], alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("GuardEye — Per-Class Metrics (Precision / Recall / F1)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Per-class metrics kaydedildi: {out_path}")


def compute_far_tta(rows):
    """
    FAR  = False Alarm Rate: normal videoların kaçı yanlış tehdit olarak işaretlendi?
    TTA  = Time-to-Alert: tehdit videolarında ilk alarm ne zaman geldi?
    """
    normal_rows = [r for r in rows if r["true_label"] == "normal"]
    threat_rows = [r for r in rows if r["true_label"] != "normal"]

    # FAR: normal video iken tahmin tehdit ise yanlış alarm
    false_alarms = sum(1 for r in normal_rows if r["predicted_label"] != "normal")
    far = false_alarms / len(normal_rows) if normal_rows else 0.0

    # TTA: tehdit videolarında doğru yakalananların TTA değeri
    ttas = [r["tta_seconds"] for r in threat_rows
            if r["predicted_label"] == r["true_label"] and r.get("tta_seconds") is not None]

    return {
        "far": round(far, 3),
        "far_pct": round(far * 100, 1),
        "false_alarms": false_alarms,
        "total_normal": len(normal_rows),
        "avg_tta": round(float(np.mean(ttas)), 2) if ttas else None,
        "median_tta": round(float(np.median(ttas)), 2) if ttas else None,
    }


def print_report(report, auc_roc, far_tta=None):
    print("\n── Per-Class Metrics ──────────────────────────────")
    print(f"{'Class':<14} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("-" * 52)
    for cls in CLASSES:
        m = report.get(cls, {})
        print(f"{cls:<14} {m.get('precision',0):>10.3f} "
              f"{m.get('recall',0):>8.3f} "
              f"{m.get('f1-score',0):>8.3f} "
              f"{int(m.get('support',0)):>8}")
    print("-" * 52)
    wa = report.get("weighted avg", {})
    print(f"{'weighted avg':<14} {wa.get('precision',0):>10.3f} "
          f"{wa.get('recall',0):>8.3f} "
          f"{wa.get('f1-score',0):>8.3f}")
    if auc_roc is not None:
        print(f"\nAUC-ROC (macro, OvR): {auc_roc:.3f}")
    if far_tta:
        print(f"\n── False Alarm Rate & Time-to-Alert ───────────────")
        print(f"FAR  : {far_tta['far_pct']}%  ({far_tta['false_alarms']}/{far_tta['total_normal']} normal video yanlış alarm)")
        if far_tta['avg_tta'] is not None:
            print(f"TTA  : ort {far_tta['avg_tta']}s  |  medyan {far_tta['median_tta']}s")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GuardEye 4-Class Evaluation")
    parser.add_argument("--labels", default=str(ROOT / "data" / "labels_4class.csv"))
    parser.add_argument("--output", default=str(ROOT / "data" / "eval_4class_results.csv"))
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--max-frames",   type=int, default=120)
    parser.add_argument("--operating-mode",
                        choices=["high_recall", "balanced", "low_false_alarm"],
                        default="balanced")
    args = parser.parse_args()

    # Load labels
    entries = load_4class_labels(args.labels)
    print(f"Yüklenen video: {len(entries)}")
    counts = Counter(lbl for _, lbl in entries)
    for cls in CLASSES:
        print(f"  {cls}: {counts[cls]}")
    print(f"Mode: {args.operating_mode}\n")

    # Shared analyzer — modeller bir kez yüklenir, her video için state sıfırlanır
    print("Modeller yükleniyor...", end=" ", flush=True)
    shared_analyzer = GuardEyeAnalyzer(enable_sound=False,
                                       operating_mode=args.operating_mode)
    print("✓\n")

    # Evaluate
    y_true, y_pred, y_scores, rows = [], [], [], []
    total = len(entries)

    for i, (video_path, true_label) in enumerate(entries, 1):
        if not video_path.exists():
            print(f"[{i}/{total}] SKIP: {video_path.name}")
            continue

        print(f"[{i}/{total}] {video_path.name} (true={true_label})", end=" ... ", flush=True)
        result = evaluate_video(video_path, args.frame_stride,
                                args.max_frames, args.operating_mode,
                                analyzer=shared_analyzer)
        if result is None:
            print("AÇILAMADI")
            continue

        predicted = result["predicted"]
        correct   = "✓" if predicted == true_label else "✗"
        print(f"pred={predicted} max_risk={result['max_risk']:.3f} {correct}")

        y_true.append(true_label)
        y_pred.append(predicted)
        y_scores.append(result["confidence"])

        rows.append({
            "video_name":      result["video_name"],
            "true_label":      true_label,
            "predicted_label": predicted,
            "correct":         predicted == true_label,
            "max_risk":        result["max_risk"],
            "analyzed_frames": result["analyzed_frames"],
            "tta_seconds":     result.get("tta_seconds"),
            **{f"conf_{cls}": round(result["confidence"].get(cls, 0), 3)
               for cls in CLASSES},
        })

    if not rows:
        raise SystemExit("Hiçbir video işlenemedi.")

    # Save results CSV
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (["video_name", "true_label", "predicted_label", "correct",
                   "max_risk", "analyzed_frames", "tta_seconds"] +
                  [f"conf_{cls}" for cls in CLASSES])
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSonuçlar kaydedildi: {out_path}")

    # Compute & print metrics
    cm, report, auc_roc = compute_multiclass_metrics(y_true, y_pred, y_scores)
    far_tta = compute_far_tta(rows)
    print_report(report, auc_roc, far_tta)

    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    print(f"\nGenel Accuracy: {accuracy:.3f}  ({sum(1 for t,p in zip(y_true,y_pred) if t==p)}/{len(y_true)})")

    # Save plots (guardeye filenames = app.py ile uyumlu)
    data_dir = ROOT / "data"
    save_confusion_matrix(cm, data_dir / "confusion_matrix_guardeye.png")
    save_roc_curves(y_true, y_scores, data_dir / "roc_curves_guardeye.png")
    save_metrics_bar(report, data_dir / "metrics_per_class.png")

    # Save metrics CSV
    metrics_rows = []
    for cls in CLASSES:
        m = report.get(cls, {})
        metrics_rows.append({
            "class":     cls,
            "precision": round(m.get("precision", 0), 3),
            "recall":    round(m.get("recall", 0), 3),
            "f1_score":  round(m.get("f1-score", 0), 3),
            "support":   int(m.get("support", 0)),
        })
    wa = report.get("weighted avg", {})
    metrics_rows.append({
        "class":     "weighted_avg",
        "precision": round(wa.get("precision", 0), 3),
        "recall":    round(wa.get("recall", 0), 3),
        "f1_score":  round(wa.get("f1-score", 0), 3),
        "support":   int(wa.get("support", 0)),
    })
    metrics_path = data_dir / "metrics_4class.csv"
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class","precision","recall","f1_score","support"])
        w.writeheader()
        w.writerows(metrics_rows)
    print(f"Metrikler kaydedildi: {metrics_path}")


if __name__ == "__main__":
    main()
