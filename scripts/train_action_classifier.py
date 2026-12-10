"""
GuardEye — Action Classifier Training
Features: optical flow (velocity, chaos, accel, temporal) + MediaPipe pose (angles, wrist velocity)
Model: SVM + Random Forest ensemble → saved as models/action_classifier.pkl
"""
import csv
import os
import sys
import pickle
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES = ["normal", "aggressive", "suspicious"]
MODEL_PATH = ROOT / "models" / "action_classifier.pkl"


# ── Feature Extraction ───────────────────────────────────────────────────────

def extract_optical_flow_features(frames):
    """Extract temporal optical flow statistics from frame sequence."""
    if len(frames) < 4:
        return None

    magnitudes, chaoses, accel_list = [], [], []

    for i in range(len(frames) - 1):
        prev = cv2.cvtColor(frames[i],   cv2.COLOR_BGR2GRAY)
        curr = cv2.cvtColor(frames[i+1], cv2.COLOR_BGR2GRAY)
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
            magnitudes.append(0.0)
            chaoses.append(0.0)

    if not magnitudes:
        return None

    mag_arr = np.array(magnitudes)
    cha_arr = np.array(chaoses)

    # Temporal features: split into 3 segments
    seg = max(1, len(mag_arr) // 3)
    seg_means = [float(np.mean(mag_arr[i*seg:(i+1)*seg])) for i in range(3)]

    return {
        "vel_mean":   float(np.mean(mag_arr)),
        "vel_max":    float(np.max(mag_arr)),
        "vel_std":    float(np.std(mag_arr)),
        "chaos_mean": float(np.mean(cha_arr)),
        "chaos_std":  float(np.std(cha_arr)),
        "accel":      float(np.std(mag_arr)),  # speed variance = acceleration
        "vel_seg0":   seg_means[0],
        "vel_seg1":   seg_means[1],
        "vel_seg2":   seg_means[2],
        "vel_trend":  seg_means[2] - seg_means[0],  # increasing/decreasing speed
        "burst":      float(np.max(mag_arr) / (np.mean(mag_arr) + 1e-6)),  # burst ratio
    }


def extract_pose_features(frames):
    """Extract MediaPipe pose features from frame sequence."""
    try:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
            static_image_mode=False
        )
    except Exception:
        return None

    wrist_velocities = []
    arm_angles = []
    asymmetries = []
    prev_kps = None

    for frame in frames[::2]:  # her 2 karede bir
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)
        if not result.pose_landmarks:
            continue

        kps = result.pose_landmarks.landmark

        def vis(i): return kps[i].visibility > 0.4
        def pt(i): return np.array([kps[i].x, kps[i].y])

        # Wrist velocity
        if prev_kps is not None:
            for wrist_idx in [15, 16]:
                if vis(wrist_idx):
                    v = np.linalg.norm(pt(wrist_idx) - prev_kps[wrist_idx])
                    wrist_velocities.append(float(v))

        # Elbow angle (arm bent = aggressive)
        if vis(11) and vis(13) and vis(15):
            ba = pt(11) - pt(13)
            bc = pt(15) - pt(13)
            cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
            arm_angles.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))

        # Wrist height asymmetry
        if vis(15) and vis(16):
            asymmetries.append(float(abs(kps[15].y - kps[16].y)))

        prev_kps = kps

    pose.close()

    if not wrist_velocities and not arm_angles:
        return None

    return {
        "wrist_vel_mean": float(np.mean(wrist_velocities)) if wrist_velocities else 0.0,
        "wrist_vel_max":  float(np.max(wrist_velocities))  if wrist_velocities else 0.0,
        "wrist_vel_std":  float(np.std(wrist_velocities))  if wrist_velocities else 0.0,
        "arm_angle_mean": float(np.mean(arm_angles))       if arm_angles else 180.0,
        "arm_angle_min":  float(np.min(arm_angles))        if arm_angles else 180.0,
        "asymmetry_mean": float(np.mean(asymmetries))      if asymmetries else 0.0,
        "asymmetry_max":  float(np.max(asymmetries))       if asymmetries else 0.0,
    }


def extract_features(video_path, max_frames=80, stride=3):
    """Full feature vector for one video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frames = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frames.append(frame)
        idx += 1
    cap.release()

    if len(frames) < 4:
        return None

    of = extract_optical_flow_features(frames)
    if of is None:
        return None

    pose = extract_pose_features(frames)

    # Combine features
    feat = list(of.values())
    if pose:
        feat += list(pose.values())
    else:
        feat += [0.0] * 7  # default pose features

    return feat


# ── Feature names ────────────────────────────────────────────────────────────

FEATURE_NAMES = [
    "vel_mean", "vel_max", "vel_std", "chaos_mean", "chaos_std",
    "accel", "vel_seg0", "vel_seg1", "vel_seg2", "vel_trend", "burst",
    "wrist_vel_mean", "wrist_vel_max", "wrist_vel_std",
    "arm_angle_mean", "arm_angle_min", "asymmetry_mean", "asymmetry_max"
]


# ── Training ─────────────────────────────────────────────────────────────────

def collect_features(data_dir):
    """Extract features from all videos in data_dir/{class}/ folders."""
    X, y = [], []
    base = Path(data_dir)

    for cls in CLASSES:
        folder = base / cls
        if not folder.exists():
            print(f"  SKIP: {folder} bulunamadı")
            continue

        videos = [f for f in sorted(folder.iterdir())
                  if f.suffix.lower() in {".mp4", ".avi", ".mov"}]
        print(f"\n{cls}: {len(videos)} video işleniyor...")

        for i, vpath in enumerate(videos, 1):
            print(f"  [{i}/{len(videos)}] {vpath.name}", end=" ... ", flush=True)
            feat = extract_features(vpath)
            if feat is None:
                print("SKIP")
                continue
            X.append(feat)
            y.append(cls)
            print(f"✓  vel={feat[0]:.3f} chaos={feat[3]:.3f} wrist={feat[11]:.3f}")

    return np.array(X, dtype=np.float32), np.array(y)


def train_and_save(X, y):
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"\n{'='*50}")
    print(f"Eğitim: {len(X)} örnek, {X.shape[1]} feature")
    from collections import Counter
    print("Sınıf dağılımı:", dict(Counter(y)))

    # Modeller
    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale",
                    probability=True, class_weight="balanced"))
    ])
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=10,
                                       class_weight="balanced", random_state=42))
    ])
    ensemble = VotingClassifier(
        estimators=[("svm", svm), ("rf", rf)],
        voting="soft"
    )

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(ensemble, X, y, cv=cv, scoring="f1_weighted")
    print(f"\nCross-validation F1 (weighted): {scores.mean():.3f} ± {scores.std():.3f}")

    # Final model - tüm veriyle eğit
    ensemble.fit(X, y)

    # Train set performansı
    y_pred = ensemble.predict(X)
    print("\n── Train Set Metrikleri ──")
    print(classification_report(y, y_pred, target_names=CLASSES))

    # Feature importance (RF'den)
    rf_clf = ensemble.estimators_[1].named_steps["clf"]
    importances = rf_clf.feature_importances_
    print("\nEn önemli 5 feature:")
    for idx in np.argsort(importances)[::-1][:5]:
        if idx < len(FEATURE_NAMES):
            print(f"  {FEATURE_NAMES[idx]}: {importances[idx]:.3f}")

    # Confusion matrix kaydet
    cm = confusion_matrix(y, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    n = len(CLASSES)
    ax.set(xticks=range(n), yticks=range(n),
           xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True",
           title="GuardEye – Action Classifier (Train)")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(ROOT / "data" / "confusion_matrix_train.png", dpi=150)
    plt.close()

    return ensemble


def main():
    data_dir = ROOT / "data" / "videos" / "3class"
    MODEL_PATH.parent.mkdir(exist_ok=True)

    # Feature extraction
    feat_cache = ROOT / "data" / "3class_features.npz"
    if feat_cache.exists():
        print("Cache bulundu, feature'lar yükleniyor...")
        cache = np.load(feat_cache, allow_pickle=True)
        X, y = cache["X"], cache["y"]
    else:
        print("Feature extraction başlıyor...")
        X, y = collect_features(data_dir)
        if len(X) == 0:
            raise SystemExit("Hiç feature çıkarılamadı!")
        np.savez(feat_cache, X=X, y=y)
        print(f"\nFeature'lar cache'e kaydedildi: {feat_cache}")

    # Train
    model = train_and_save(X, y)

    # Save model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "feature_names": FEATURE_NAMES}, f)
    print(f"\nModel kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    main()
