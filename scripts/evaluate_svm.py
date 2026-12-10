"""
SVM'i tam video feature extraction ile evaluate eder.
Eğitimle aynı yöntemi kullanır → gerçek SVM performansı.
"""
import csv, pickle, sys
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_action_classifier import extract_features, CLASSES

MODEL_PATH = ROOT / "models" / "action_classifier.pkl"
LABEL_CSV  = ROOT / "data" / "labels_3class_test.csv"


def main():
    # Model yükle
    with open(MODEL_PATH, "rb") as f:
        clf = pickle.load(f)["model"]

    # Test videolarını yükle
    entries = []
    with open(LABEL_CSV) as f:
        for row in csv.DictReader(f):
            entries.append((Path(row["path"]), row["label"]))

    print(f"Test seti: {len(entries)} video")
    y_true, y_pred = [], []

    for i, (path, true_label) in enumerate(entries, 1):
        if not path.exists():
            print(f"[{i}] SKIP: {path.name}")
            continue

        feat = extract_features(path, max_frames=80, stride=3)
        if feat is None:
            print(f"[{i}] SKIP (feature yok): {path.name}")
            continue

        # Pad/trim
        while len(feat) < 18: feat.append(0.0)
        feat = feat[:18]

        pred = clf.predict([feat])[0]
        correct = "✓" if pred == true_label else "✗"
        print(f"[{i}/{len(entries)}] {path.name} | true={true_label} pred={pred} {correct}")

        y_true.append(true_label)
        y_pred.append(pred)

    # Metrikler
    from sklearn.metrics import classification_report, confusion_matrix
    print("\n── SVM Test Metrikleri ──────────────────────────────")
    print(classification_report(y_true, y_pred, labels=CLASSES, zero_division=0))

    acc = sum(t==p for t,p in zip(y_true,y_pred)) / len(y_true)
    print(f"Accuracy: {acc:.3f} ({sum(t==p for t,p in zip(y_true,y_pred))}/{len(y_true)})")

    # Confusion matrix kaydet
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(7,6))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    n = len(CLASSES)
    ax.set(xticks=range(n), yticks=range(n),
           xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True",
           title="GuardEye – SVM Test Confusion Matrix")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    fig.tight_layout()
    out = ROOT / "data" / "confusion_matrix_svm_test.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"\nConfusion matrix: {out}")


if __name__ == "__main__":
    main()
