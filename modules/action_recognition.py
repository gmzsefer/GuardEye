import cv2
import numpy as np
import pickle
from pathlib import Path
from collections import deque

_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "action_classifier.pkl"
_classifier = None


def _load_classifier():
    global _classifier
    if _classifier is None and _MODEL_PATH.exists():
        with open(_MODEL_PATH, "rb") as f:
            _classifier = pickle.load(f)["model"]
    return _classifier


class ActionRecognizer:
    """
    Classifies actions using dense optical flow (Farneback).
    Flow magnitude  → speed of movement
    Flow angle std  → direction chaos (e.g. chaotic = fighting)
    Flow acceleration → sudden bursts
    Falls back to frame-diff if optical flow fails.
    """

    def __init__(self, sequence_length=80):
        self.sequence_length = sequence_length
        self.frame_buffer = deque(maxlen=sequence_length)
        self.pose_buffer = deque(maxlen=sequence_length)
        self._prev_gray = None

        # Rolling optical flow stats for smoothing
        self._mag_history = deque(maxlen=15)
        self._chaos_history = deque(maxlen=15)

        # Son SVM tahmini — buffer dolana kadar önceki sonucu tut
        self._last_label = "normal"
        self._last_conf  = 0.0
        self._frames_since_update = 0

        # Temporal tutarlılık: son 4 pencere kararı
        self._action_history = deque(maxlen=4)

    def add_frame(self, frame, keypoints):
        self.frame_buffer.append(frame)
        self.pose_buffer.append(keypoints)

    def extract_motion_features(self):
        if len(self.frame_buffer) < 5:
            return None

        frames = list(self.frame_buffer)
        window = frames[-min(10, len(frames)):]  # last 10 frames

        magnitudes = []
        chaoses = []

        for i in range(len(window) - 1):
            prev = cv2.cvtColor(window[i], cv2.COLOR_BGR2GRAY)
            curr = cv2.cvtColor(window[i + 1], cv2.COLOR_BGR2GRAY)
            prev = cv2.resize(prev, (160, 90))
            curr = cv2.resize(curr, (160, 90))

            try:
                flow = cv2.calcOpticalFlowFarneback(
                    prev, curr, None,
                    pyr_scale=0.5, levels=3, winsize=13,
                    iterations=3, poly_n=5, poly_sigma=1.1,
                    flags=0,
                )
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                magnitudes.append(float(np.mean(mag)))
                # High angle std → movement in many directions → fight/struggle
                chaoses.append(float(np.std(ang)))
            except Exception:
                # Fallback: simple frame diff
                diff = cv2.absdiff(prev, curr)
                magnitudes.append(float(np.mean(diff > 20)))
                chaoses.append(0.0)

        if not magnitudes:
            return None

        avg_mag = float(np.mean(magnitudes))
        accel = float(np.std(magnitudes))   # speed variance = acceleration
        avg_chaos = float(np.mean(chaoses))

        self._mag_history.append(avg_mag)
        self._chaos_history.append(avg_chaos)

        smoothed_mag = float(np.mean(self._mag_history))
        smoothed_chaos = float(np.mean(self._chaos_history))

        # Temporal segments for model features
        seg = max(1, len(magnitudes) // 3)
        seg_means = [float(np.mean(magnitudes[i*seg:(i+1)*seg])) for i in range(3)]

        return {
            "velocity":        smoothed_mag,
            "velocity_max":    float(np.max(magnitudes)),
            "velocity_std":    float(np.std(magnitudes)),
            "acceleration":    accel,
            "direction_chaos": smoothed_chaos,
            "chaos_std":       float(np.std(chaoses)),
            "sudden_movement": accel > 1.0,
            "vel_seg0":        seg_means[0],
            "vel_seg1":        seg_means[1],
            "vel_seg2":        seg_means[2],
            "vel_trend":       seg_means[2] - seg_means[0],
            "burst":           float(np.max(magnitudes) / (avg_mag + 1e-6)),
            "source":          "optical_flow",
        }

    def _compute_normalized_motion(self):
        """
        Frame buffer'dan normalize edilmiş hareket skoru hesapla.
        160x90'a resize ederek domain-invariant hale getirilir.

        Empirik eşikler (160x90, absdiff ortalaması):
          < 6.0   → yavaş/kasıtlı hareket → suspicious (UCF-Crime örüntüsü)
          6–15    → orta hız → normal (veya SVM kararına güven)
          > 15    → yüksek hız → aggressive onaylanabilir
        """
        frames = list(self.frame_buffer)
        if len(frames) < 5:
            return None
        # Son 15 ardışık buffer frame — buffer zaten her 3. orijinal frame'i içerdiğinden
        # [::3] subsampling ek aralık ekler ve motion değerlerini şişirir.
        # frames[-15:] konsistant motion ölçümü sağlar.
        sample = frames[-15:]
        diffs = []
        for i in range(1, len(sample)):
            prev = cv2.resize(cv2.cvtColor(sample[i-1], cv2.COLOR_BGR2GRAY), (160, 90))
            curr = cv2.resize(cv2.cvtColor(sample[i],   cv2.COLOR_BGR2GRAY), (160, 90))
            diffs.append(float(np.mean(cv2.absdiff(prev, curr))))
        return float(np.mean(diffs)) if diffs else None

    def classify_action(self):
        """
        Optical flow SVM + motion threshold cascade ile aksiyon sınıflandırma.

        Domain-aware Motion Cascade (nm = normalized_motion @ 160x90):
          nm < 6.0              → suspicious (yavaş/kasıtlı, UCF-Crime örüntüsü)
          nm in [6, 15) + SVM=aggressive → SVM yanlışı → normal (false-pos düzelt)
          nm >= 15 + SVM=aggressive      → aggressive onaylandı
        """
        self._frames_since_update += 1
        should_update = (self._frames_since_update >= 6 and
                         len(self.frame_buffer) >= 15)

        if should_update:
            clf = _load_classifier()
            if clf is not None:
                label, conf = self._classify_with_model(clf)
            else:
                label, conf = self._classify_rule_based()

            # ── Motion-threshold cascade (domain-aware) ─────────────────────
            # Suspicious (UCF-Crime):  norm_motion  < 6.0   (yavaş, kasıtlı)
            # Normal/Aggressive:       norm_motion >= 6.0   (hızlı kamera/gerçek dövüş)
            # SVM aggressive yanlışı:  norm_motion  < 15.0  (dövüş için yetersiz hız)
            norm_motion = self._compute_normalized_motion()

            if norm_motion is not None:
                if norm_motion < 6.0:
                    # Çok yavaş hareket → suspicious (domain-invariant sinyal)
                    label = "suspicious"
                    conf  = round(min(0.9, (6.0 - norm_motion) / 6.0), 2)
                elif label == "aggressive" and norm_motion < 15.0:
                    # SVM aggressive dedi ama hareket dövüş için yeterince hızlı değil
                    # → false positive, normal olarak düzelt
                    label = "normal"
                    conf  = 0.1

            # Temporal buffer'a ekle
            self._action_history.append((label, conf))

            history = list(self._action_history)
            agg_count = sum(1 for l, _ in history if l == "aggressive")
            sus_count = sum(1 for l, _ in history if l == "suspicious")

            if agg_count >= 1:
                agg_confs = [c for l, c in history if l == "aggressive"]
                label = "aggressive"
                conf = float(np.mean(agg_confs))
            elif sus_count >= 1:  # 1 pencere yeterli (Stealing/Burglary kısa video)
                sus_confs = [c for l, c in history if l == "suspicious"]
                label = "suspicious"
                conf = float(np.mean(sus_confs))

            self._last_label = label
            self._last_conf  = conf
            self._frames_since_update = 0

        return self._last_label, self._last_conf

    def _classify_with_model(self, clf):
        """Use trained SVM+RF ensemble — same feature extraction as training."""
        frames = list(self.frame_buffer)[-30:]  # son 30 frame (veya mevcut tümü)
        if len(frames) < 5:
            return "normal", 0.0

        # ── Optical flow features (eğitimle aynı) ──────────────────────────
        magnitudes, chaoses = [], []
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
            return "normal", 0.0

        mag_arr = np.array(magnitudes)
        seg = max(1, len(mag_arr) // 3)
        seg_means = [float(np.mean(mag_arr[i*seg:(i+1)*seg])) for i in range(3)]

        of_feats = [
            float(np.mean(mag_arr)),           # vel_mean
            float(np.max(mag_arr)),            # vel_max
            float(np.std(mag_arr)),            # vel_std
            float(np.mean(chaoses)),           # chaos_mean
            float(np.std(chaoses)),            # chaos_std
            float(np.std(mag_arr)),            # accel
            seg_means[0], seg_means[1], seg_means[2],  # vel_seg0/1/2
            seg_means[2] - seg_means[0],       # vel_trend
            float(np.max(mag_arr) / (np.mean(mag_arr) + 1e-6)),  # burst
        ]

        # ── Pose features ───────────────────────────────────────────────────
        pose_feats = self._get_pose_features()

        # ── Loitering features (eğitimle aynı) ─────────────────────────────
        vel_low_frac = float(np.mean(mag_arr < 1.5))
        dir_arr = np.array(chaoses)  # chaos ~ direction variance
        dir_diffs = np.abs(np.diff(dir_arr)) if len(dir_arr) > 1 else np.array([0.0])
        direction_changes = float(np.mean(dir_diffs > 0.5))
        loiter_score = vel_low_frac * (1.0 + direction_changes)
        vel_irregularity = float(np.std(mag_arr) / (np.mean(mag_arr) + 1e-6))
        loiter_feats = [vel_low_frac, direction_changes, loiter_score, vel_irregularity]

        # Mevcut model 18 feature ile eğitildi — loiter feats model dışında kullanılır
        feat_vec = of_feats + pose_feats
        while len(feat_vec) < 18: feat_vec.append(0.0)
        feat_vec = feat_vec[:18]

        try:
            proba = clf.predict_proba([feat_vec])[0]
            classes = list(clf.classes_)
            prob_dict = {c: p for c, p in zip(classes, proba)}

            p_agg = prob_dict.get("aggressive", 0)
            p_sus = prob_dict.get("suspicious", 0)
            p_nor = prob_dict.get("normal", 1)

            # Label: aggressive/suspicious ancak normal'den açıkça yüksekse ateşlenir
            # Bu false positive'i önler ama recall'u korur
            if p_agg > p_nor and p_agg > 0.32:
                label = "aggressive"
            elif p_sus > p_nor and p_sus > 0.28:
                label = "suspicious"
            else:
                label = "normal"

            # Confidence = 1 - P(normal): SVM ne kadar emin DEĞİL
            # → "normal" olduğundan emin olunca düşük, belirsizlikte yüksek
            threat_conf = 1.0 - p_nor
            return label, float(threat_conf)
        except Exception:
            pred = clf.predict([feat_vec])[0]
            return str(pred), 0.3

    def _get_pose_features(self):
        """Extract pose features from pose buffer."""
        poses = list(self.pose_buffer)
        if len(poses) < 3:
            return [0.0] * 7

        wrist_vels = []
        arm_angles = []
        asymmetries = []

        for i in range(1, len(poses)):
            prev, curr = poses[i-1], poses[i]
            if len(prev) > 16 and len(curr) > 16:
                lv = np.hypot(curr[15]["x"]-prev[15]["x"], curr[15]["y"]-prev[15]["y"])
                rv = np.hypot(curr[16]["x"]-prev[16]["x"], curr[16]["y"]-prev[16]["y"])
                wrist_vels.append(max(lv, rv))

        for kps in poses:
            if len(kps) > 16:
                try:
                    def pt(i): return np.array([kps[i]["x"], kps[i]["y"]])
                    if kps[11]["visibility"]>0.4 and kps[13]["visibility"]>0.4 and kps[15]["visibility"]>0.4:
                        ba = pt(11)-pt(13); bc = pt(15)-pt(13)
                        cos = np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc)+1e-6)
                        arm_angles.append(float(np.degrees(np.arccos(np.clip(cos,-1,1)))))
                    if kps[15]["visibility"]>0.4 and kps[16]["visibility"]>0.4:
                        asymmetries.append(abs(kps[15]["y"]-kps[16]["y"]))
                except Exception:
                    pass

        return [
            float(np.mean(wrist_vels)) if wrist_vels else 0.0,
            float(np.max(wrist_vels))  if wrist_vels else 0.0,
            float(np.std(wrist_vels))  if wrist_vels else 0.0,
            float(np.mean(arm_angles)) if arm_angles else 180.0,
            float(np.min(arm_angles))  if arm_angles else 180.0,
            float(np.mean(asymmetries)) if asymmetries else 0.0,
            float(np.max(asymmetries))  if asymmetries else 0.0,
        ]

    def _classify_rule_based(self):
        """Fallback rule-based classification."""
        features = self.extract_motion_features()
        if features is None:
            return "normal", 0.0
        vel   = features["velocity"]
        accel = features["acceleration"]
        chaos = features["direction_chaos"]
        if vel > 5.5 and chaos > 1.4:
            return "aggressive", 0.90
        elif vel > 4.0 and chaos > 1.0:
            return "aggressive", 0.72
        elif 0.3 < vel <= 2.0 and chaos < 0.7:
            return "suspicious", 0.50
        else:
            return "normal", 0.05

    def _classify_from_pose(self):
        """Use wrist keypoint velocity when pose is available."""
        poses = list(self.pose_buffer)
        if len(poses) < 5:
            return None

        velocities = []
        for i in range(1, len(poses)):
            prev, curr = poses[i - 1], poses[i]
            if len(prev) > 16 and len(curr) > 16:
                lv = np.hypot(
                    curr[15]["x"] - prev[15]["x"],
                    curr[15]["y"] - prev[15]["y"],
                )
                rv = np.hypot(
                    curr[16]["x"] - prev[16]["x"],
                    curr[16]["y"] - prev[16]["y"],
                )
                velocities.append(max(lv, rv))

        if not velocities:
            return None

        vel = float(np.mean(velocities))
        accel = float(np.std(velocities))

        if vel > 0.12 and accel > 0.05:
            return "aggressive", 0.88
        elif vel > 0.10 and accel > 0.04:
            return "aggressive", 0.70
        elif vel > 0.08 and accel > 0.03:
            return "aggressive", 0.55
        # Sudden burst with low wrist chaos → panic (fleeing, not fighting)
        elif vel > 0.10 and accel < 0.03:
            return "panic", 0.60
        elif 0.03 < vel <= 0.06:
            return "suspicious", 0.40
        else:
            return "normal", 0.10
