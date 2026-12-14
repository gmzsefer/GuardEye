"""
GuardEye — train and evaluate the action classifier with a video-level split.

Videos (not windows) are split 70/30 into train and test, so no test video is
ever seen in training. Model choice uses grouped 5-fold cross-validation on the
training videos only; the test videos are used once, at the end.

A video's label = argmax of the mean window probabilities (same rule as the
dashboard). Writes models/action_classifier.pkl, data/action_split.csv,
data/action_test_metrics.csv and data/confusion_matrix_action_test.png.
Usage:  python scripts/train_action_model.py
"""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.action_features import FEATURE_NAMES, REF_STRIDE, WINDOW  # noqa: E402

CLASSES = ["normal", "aggressive", "suspicious"]
SEED = 42


def models():
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=4, gamma="scale",
                                              probability=True, class_weight="balanced",
                                              random_state=SEED))
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(
        n_estimators=400, min_samples_leaf=3, class_weight="balanced",
        random_state=SEED, n_jobs=-1))
    return {
        "svm": svm,
        "random_forest": rf,
        "svm+rf": VotingClassifier([("svm", svm), ("rf", rf)], voting="soft"),
    }


def video_predictions(model, X, videos):
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    out = {}
    for v in np.unique(videos):
        out[v] = classes[int(np.argmax(proba[videos == v].mean(axis=0)))]
    return out


def main():
    d = np.load(ROOT / "data" / "action_features.npz")
    X, y, vid = d["X"], d["y"], d["video"]
    vids = np.unique(vid)
    vlabel = {v: y[vid == v][0] for v in vids}
    train_v, test_v = train_test_split(vids, test_size=0.3, random_state=SEED,
                                       stratify=[vlabel[v] for v in vids])
    tr, te = np.isin(vid, train_v), np.isin(vid, test_v)
    print(f"videos: {len(train_v)} train / {len(test_v)} test; windows: {tr.sum()} / {te.sum()}")

    # model choice: grouped CV on training videos only
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {}
    for name, m in models().items():
        f1s = []
        for a, b in cv.split(X[tr], y[tr], vid[tr]):
            m.fit(X[tr][a], y[tr][a])
            pv = video_predictions(m, X[tr][b], vid[tr][b])
            f1s.append(f1_score([vlabel[v] for v in pv], list(pv.values()), average="macro"))
        scores[name] = float(np.mean(f1s))
        print(f"  CV video macro-F1 {name}: {scores[name]:.3f}")
    best = max(scores, key=scores.get)
    model = models()[best].fit(X[tr], y[tr])
    print(f"selected: {best}")

    pv = video_predictions(model, X[te], vid[te])
    yt = [vlabel[v] for v in pv]
    yp = list(pv.values())
    acc = accuracy_score(yt, yp)
    f1 = f1_score(yt, yp, average="macro")
    print(f"\nTEST ({len(yt)} unseen videos): accuracy {acc:.3f}, macro-F1 {f1:.3f}")
    print(classification_report(yt, yp, labels=CLASSES, digits=3))
    cm = confusion_matrix(yt, yp, labels=CLASSES)
    print(cm)

    with open(ROOT / "data" / "action_split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "split"])
        for v in sorted(vids):
            w.writerow([v, vlabel[v], "test" if v in set(test_v) else "train"])
    rep = classification_report(yt, yp, labels=CLASSES, output_dict=True)
    with open(ROOT / "data" / "action_test_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for c in CLASSES + ["macro avg"]:
            r = rep[c]
            w.writerow([c, round(r["precision"], 3), round(r["recall"], 3),
                        round(r["f1-score"], 3), int(r["support"])])
        w.writerow(["accuracy", "", "", round(acc, 3), len(yt)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"Unseen test videos (n={len(yt)})\naccuracy {acc:.1%}, macro-F1 {f1:.2f}")
    fig.tight_layout()
    fig.savefig(ROOT / "data" / "confusion_matrix_action_test.png", dpi=150)

    with open(ROOT / "models" / "action_classifier.pkl", "wb") as f:
        pickle.dump({"model": model, "feature_names": FEATURE_NAMES, "window": WINDOW,
                     "ref_stride": REF_STRIDE, "model_type": best,
                     "test_accuracy": acc, "test_macro_f1": f1,
                     "test_videos": sorted(test_v.tolist())}, f)
    print("saved models/action_classifier.pkl")


if __name__ == "__main__":
    main()
