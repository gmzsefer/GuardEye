"""
GuardEye — MobileNetV2 + SVM Action Classifier
Her videodan MobileNetV2 ile 1280-boyutlu görsel feature çıkarır.
Optical flow yerine derin görsel özellikler kullanır.
"""
import csv, sys, pickle
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES    = ["normal", "aggressive", "suspicious"]
MODEL_PATH = ROOT / "models" / "mobilenet_classifier.pkl"
CACHE_PATH = ROOT / "data" / "mobilenet_features.npz"


# ── MobileNetV2 Feature Extractor ────────────────────────────────────────────

def get_extractor():
    import torch
    import torchvision.models as models
    import torchvision.transforms as T

    model = models.mobilenet_v2(weights="IMAGENET1K_V1")
    model.classifier = torch.nn.Identity()  # son katmanı kaldır → 1280 özellik
    model.eval()

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])
    return model, transform


def extract_mobilenet_features(video_path, model, transform, max_frames=16, stride=5):
    """Her videodan max_frames frame seç → MobileNetV2 → temporal average pool."""
    import torch

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    idx = 0
    while len(frames) < max_frames * stride:
        ok, frame = cap.read()
        if not ok: break
        if idx % stride == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        idx += 1
    cap.release()

    if len(frames) < 4:
        return None

    # Her frame için feature çıkar
    feats = []
    with torch.no_grad():
        for frame in frames[:max_frames]:
            tensor = transform(frame).unsqueeze(0)
            feat = model(tensor).squeeze().numpy()
            feats.append(feat)

    # Temporal pooling: mean + std → 2560 boyut
    feats_arr = np.array(feats)
    feat_mean = feats_arr.mean(axis=0)
    feat_std  = feats_arr.std(axis=0)
    return np.concatenate([feat_mean, feat_std])


# ── Data Collection ───────────────────────────────────────────────────────────

def collect_features(data_dir, model, transform):
    X, y = [], []
    base = Path(data_dir)

    for cls in CLASSES:
        folder = base / cls
        if not folder.exists():
            print(f"SKIP: {folder}")
            continue

        videos = [f for f in sorted(folder.iterdir())
                  if f.suffix.lower() in {".mp4", ".avi", ".mov"}]
        print(f"\n{cls}: {len(videos)} video")

        for i, vpath in enumerate(videos, 1):
            print(f"  [{i}/{len(videos)}] {vpath.name}", end=" ... ", flush=True)
            feat = extract_mobilenet_features(vpath, model, transform)
            if feat is None:
                print("SKIP")
                continue
            X.append(feat)
            y.append(cls)
            print(f"✓ shape={feat.shape}")

    return np.array(X, dtype=np.float32), np.array(y)


# ── Training ──────────────────────────────────────────────────────────────────

def train(X, y):
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.metrics import classification_report

    print(f"\n{'='*50}")
    print(f"Eğitim: {len(X)} örnek, {X.shape[1]} feature")
    print("Sınıf dağılımı:", dict(Counter(y)))

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale",
                    probability=True, class_weight="balanced"))
    ])
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=15,
                                       class_weight="balanced", random_state=42))
    ])
    ensemble = VotingClassifier([("svm", svm), ("rf", rf)], voting="soft")

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(ensemble, X, y, cv=cv, scoring="f1_weighted")
    print(f"\nCross-validation F1 (weighted): {scores.mean():.3f} ± {scores.std():.3f}")

    # Final eğitim
    ensemble.fit(X, y)
    y_pred = ensemble.predict(X)
    print("\n── Train Set Metrikleri ──")
    print(classification_report(y, y_pred, target_names=CLASSES))

    return ensemble


def main():
    data_dir = ROOT / "data" / "videos" / "3class"
    MODEL_PATH.parent.mkdir(exist_ok=True)

    model, transform = get_extractor()
    print("MobileNetV2 yüklendi ✓")

    if CACHE_PATH.exists():
        print("Cache bulundu, yükleniyor...")
        cache = np.load(CACHE_PATH, allow_pickle=True)
        X, y = cache["X"], cache["y"]
    else:
        print("Feature extraction başlıyor...")
        X, y = collect_features(data_dir, model, transform)
        if len(X) == 0:
            raise SystemExit("Hiç feature çıkarılamadı!")
        np.savez(CACHE_PATH, X=X, y=y)
        print(f"Cache kaydedildi: {CACHE_PATH}")

    clf = train(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "type": "mobilenet"}, f)
    print(f"\nModel kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    main()
