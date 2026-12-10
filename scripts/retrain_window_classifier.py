"""
GuardEye — Window-Based Action Classifier Retraining (v2)
==========================================================
Geliştirmeler:
  - Suspicious: videonun %20-80'inden window seç (suç anı orada olur)
  - Tüm video yüklenir (300 → sınırsız)
  - Yeni loitering özellikleri eklendi (velocity pattern, direction_changes)
  - Aggressive/Normal: ilk 600 kareden dengeli sample
  - Balanced class weights + daha güçlü hiperparametreler
"""

import csv
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES      = ["normal", "aggressive", "suspicious"]
MODEL_PATH   = ROOT / "models" / "action_classifier.pkl"
WINDOW_SIZE  = 30
WINDOW_STRIDE = 10

# Suspicious videolarda suç anı genellikle ortada
SUSPICIOUS_START_FRAC = 0.15   # videonun %15'inden başla
SUSPICIOUS_END_FRAC   = 0.85   # %85'inde bitir
MAX_FRAMES_AGGRESSIVE = 600    # kısa videolar zaten kısa, hepsini al
MAX_FRAMES_NORMAL     = 400    # normal videolardan örnek al


# ── Feature extraction ───────────────────────────────────────────────────────

def extract_window_features(frames):
    """
    30 frame'lik window'dan optical flow + pose + loitering features çıkar.
    Inference'daki _classify_with_model ile BİREBİR aynı mantık.
    Toplam: 11 (optical flow) + 7 (pose) + 4 (loitering) = 22 özellik
    """
    if len(frames) < 4:
        return None

    magnitudes, chaoses, directions = [], [], []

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
            # Dominant direction (açının ortalaması)
            directions.append(float(np.mean(ang)))
        except Exception:
            magnitudes.append(0.0)
            chaoses.append(0.0)
            directions.append(0.0)

    if not magnitudes:
        return None

    mag_arr = np.array(magnitudes)
    seg = max(1, len(mag_arr) // 3)
    seg_means = [float(np.mean(mag_arr[i*seg:(i+1)*seg])) for i in range(3)]

    # ── 11 optical flow özellikleri ─────────────────────────────────────────
    of_feats = [
        float(np.mean(mag_arr)),           # vel_mean
        float(np.max(mag_arr)),            # vel_max
        float(np.std(mag_arr)),            # vel_std
        float(np.mean(chaoses)),           # chaos_mean
        float(np.std(chaoses)),            # chaos_std
        float(np.std(mag_arr)),            # accel (velocity variance)
        seg_means[0], seg_means[1], seg_means[2],  # vel_seg0/1/2
        seg_means[2] - seg_means[0],       # vel_trend
        float(np.max(mag_arr) / (np.mean(mag_arr) + 1e-6)),  # burst ratio
    ]

    # ── 7 pose özellikleri ──────────────────────────────────────────────────
    pose_feats = _extract_pose_features(frames)

    # ── 4 loitering / suspicious-pattern özellikleri ────────────────────────
    # Shoplifting/Burglary: yavaş, kasıtlı, yön değiştiren hareket
    vel_mean = float(np.mean(mag_arr))
    vel_low_frac = float(np.mean(mag_arr < 1.5))   # kaç kare çok yavaş?

    # Yön değişim sayısı: peş peşe yönler arasındaki açı farkı
    dir_arr = np.array(directions)
    dir_diffs = np.abs(np.diff(dir_arr))
    dir_diffs = np.minimum(dir_diffs, 2*np.pi - dir_diffs)  # dairesel fark
    direction_changes = float(np.mean(dir_diffs > 0.5))    # frac büyük değişimler

    # Loiter skoru: yavaş + yön değişimi = bekleme/gözetleme davranışı
    loiter_score = vel_low_frac * (1.0 + direction_changes)

    # Hız tutarsızlığı: normal = sabit, şüpheli = düzensiz yavaş-hızlı
    vel_irregularity = float(np.std(mag_arr) / (np.mean(mag_arr) + 1e-6))

    loiter_feats = [vel_low_frac, direction_changes, loiter_score, vel_irregularity]

    feat = of_feats + pose_feats + loiter_feats
    while len(feat) < 22:
        feat.append(0.0)
    return feat[:22]


def _extract_pose_features(frames):
    try:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        pose_model = mp_pose.Pose(
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
            static_image_mode=False)
    except Exception:
        return [0.0] * 7

    wrist_vels, arm_angles, asymmetries = [], [], []
    prev_kps = None

    for frame in frames[::2]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)
        if not res.pose_landmarks:
            continue
        kps = res.pose_landmarks.landmark

        def vis(i): return kps[i].visibility > 0.4
        def pt(i): return np.array([kps[i].x, kps[i].y])

        if prev_kps is not None:
            for wi in [15, 16]:
                if vis(wi):
                    v = np.linalg.norm(pt(wi) - np.array([prev_kps[wi].x, prev_kps[wi].y]))
                    wrist_vels.append(float(v))

        if vis(11) and vis(13) and vis(15):
            ba = pt(11) - pt(13)
            bc = pt(15) - pt(13)
            cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
            arm_angles.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))

        if vis(15) and vis(16):
            asymmetries.append(float(abs(kps[15].y - kps[16].y)))

        prev_kps = kps

    pose_model.close()

    return [
        float(np.mean(wrist_vels))   if wrist_vels   else 0.0,
        float(np.max(wrist_vels))    if wrist_vels   else 0.0,
        float(np.std(wrist_vels))    if wrist_vels   else 0.0,
        float(np.mean(arm_angles))   if arm_angles   else 180.0,
        float(np.min(arm_angles))    if arm_angles   else 180.0,
        float(np.mean(asymmetries))  if asymmetries  else 0.0,
        float(np.max(asymmetries))   if asymmetries  else 0.0,
    ]


# ── Window collection ────────────────────────────────────────────────────────

def load_video_frames(vpath, max_frames=None, start_frac=0.0, end_frac=1.0):
    """Video'dan belirtilen aralıkta frame yükle."""
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 9999  # bilinmiyorsa hepsini al

    start_frame = int(total * start_frac)
    end_frame   = int(total * end_frac)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames = []
    collected = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if current > end_frame:
            break
        frames.append(frame)
        collected += 1
        if max_frames and collected >= max_frames:
            break

    cap.release()
    return frames


def collect_window_features(data_dir):
    """Her video için sliding window'lardan feature çıkar."""
    X, y = [], []
    base = Path(data_dir)

    for cls in CLASSES:
        folder = base / cls
        if not folder.exists():
            print(f"  SKIP: {folder} bulunamadı")
            continue

        videos = [f for f in sorted(folder.iterdir())
                  if f.suffix.lower() in {".mp4", ".avi", ".mov"}]
        print(f"\n{cls}: {len(videos)} video, window çıkarılıyor...")

        for i, vpath in enumerate(videos, 1):
            # Sınıfa göre farklı strateji
            if cls == "suspicious":
                # Suç genellikle videonun ortasında → %15-%85 arası
                all_frames = load_video_frames(
                    vpath,
                    max_frames=None,
                    start_frac=SUSPICIOUS_START_FRAC,
                    end_frac=SUSPICIOUS_END_FRAC
                )
            elif cls == "aggressive":
                all_frames = load_video_frames(vpath, max_frames=MAX_FRAMES_AGGRESSIVE)
            else:  # normal
                all_frames = load_video_frames(vpath, max_frames=MAX_FRAMES_NORMAL)

            if len(all_frames) < WINDOW_SIZE:
                print(f"  [{i}/{len(videos)}] {vpath.name} → kısa ({len(all_frames)} kare), skip")
                continue

            # Sliding windows
            windows_extracted = 0
            for start in range(0, len(all_frames) - WINDOW_SIZE + 1, WINDOW_STRIDE):
                window = all_frames[start:start + WINDOW_SIZE]
                feat = extract_window_features(window)
                if feat is not None:
                    X.append(feat)
                    y.append(cls)
                    windows_extracted += 1

            if i % 10 == 0 or i == len(videos):
                print(f"  [{i}/{len(videos)}] {vpath.name} → {windows_extracted} window")

    return np.array(X, dtype=np.float32), np.array(y)


# ── Training ─────────────────────────────────────────────────────────────────

def train_and_save(X, y):
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report

    print(f"\n{'='*60}")
    print(f"Window-based eğitim: {len(X)} örnek, {X.shape[1]} feature")
    print("Sınıf dağılımı:", dict(Counter(y)))

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=8, gamma="scale",
                    probability=True, class_weight="balanced"))
    ])
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=15,
                                       min_samples_leaf=3,
                                       class_weight="balanced", random_state=42,
                                       n_jobs=-1))
    ])
    ensemble = VotingClassifier(
        estimators=[("svm", svm), ("rf", rf)],
        voting="soft",
        weights=[1, 1.5]  # RF biraz daha ağır — feature importance için
    )

    print("\n5-fold CV hesaplanıyor...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(ensemble, X, y, cv=cv, scoring="f1_weighted", n_jobs=1)
    print(f"CV F1 (weighted): {scores.mean():.3f} ± {scores.std():.3f}")

    acc_scores = cross_val_score(ensemble, X, y, cv=cv, scoring="accuracy", n_jobs=1)
    print(f"CV Accuracy:      {acc_scores.mean():.3f} ± {acc_scores.std():.3f}")

    ensemble.fit(X, y)
    y_pred = ensemble.predict(X)
    print("\n── Train Set Metrikleri ──")
    print(classification_report(y, y_pred, target_names=CLASSES, zero_division=0))

    return ensemble


def main():
    data_dir  = ROOT / "data" / "videos" / "3class"
    cache_path = ROOT / "data" / "window_features_v2.npz"

    if cache_path.exists():
        print("Cache bulundu (v2), window feature'lar yükleniyor...")
        cache = np.load(cache_path, allow_pickle=True)
        X, y = cache["X"], cache["y"]
        print(f"Yüklendi: {len(X)} örnek, {X.shape[1]} feature")
    else:
        print("Window feature extraction başlıyor...")
        print("(Suspicious vidyolar %15-%85 aralığından alınıyor)")
        X, y = collect_window_features(data_dir)
        if len(X) == 0:
            raise SystemExit("Hiç feature çıkarılamadı!")
        np.savez(cache_path, X=X, y=y)
        print(f"\nCache kaydedildi: {cache_path}")

    model = train_and_save(X, y)

    FEATURE_NAMES = [
        "vel_mean", "vel_max", "vel_std",
        "chaos_mean", "chaos_std", "accel",
        "vel_seg0", "vel_seg1", "vel_seg2",
        "vel_trend", "burst",
        "wrist_vel_mean", "wrist_vel_max", "wrist_vel_std",
        "arm_angle_mean", "arm_angle_min",
        "asymmetry_mean", "asymmetry_max",
        "vel_low_frac", "direction_changes",
        "loiter_score", "vel_irregularity",
    ]

    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model": model,
            "feature_names": FEATURE_NAMES,
            "window_size":   WINDOW_SIZE,
            "window_stride": WINDOW_STRIDE,
            "n_features":    22,
        }, f)
    print(f"\nModel kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    main()
