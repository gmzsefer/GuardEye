"""
GuardEye — Pose Estimation
MediaPipe Tasks API (0.10+) ile poz tahmini.
"""
import cv2
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker.task"

_landmarker = None
_available = False


def _init_landmarker():
    global _landmarker, _available
    if _available or not MODEL_PATH.exists():
        return

    try:
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        base_options = mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            min_pose_detection_confidence=0.4,
            min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4,
            num_poses=2,
            running_mode=mp_vision.RunningMode.IMAGE,
        )
        _landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        _available = True
    except Exception as e:
        print(f"[PoseEstimator] MediaPipe Tasks yüklenemedi: {e}")
        _available = False


class PoseEstimator:
    def __init__(self):
        _init_landmarker()
        self.available = _available

    def estimate(self, frame):
        if not self.available or _landmarker is None:
            return []

        try:
            import mediapipe as mp
            # 640x480'e küçült — daha hızlı ve daha iyi tespit
            h, w = frame.shape[:2]
            scale = min(640/w, 480/h, 1.0)
            if scale < 1.0:
                small = cv2.resize(frame, (int(w*scale), int(h*scale)))
            else:
                small = frame

            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = _landmarker.detect(mp_image)

            if not result.pose_landmarks:
                return []

            # İlk kişinin keypoint'leri
            keypoints = []
            for lm in result.pose_landmarks[0]:
                keypoints.append({
                    "x": lm.x,
                    "y": lm.y,
                    "z": lm.z,
                    "visibility": lm.visibility if hasattr(lm, 'visibility') else 1.0,
                })
            return keypoints

        except Exception as e:
            return []

    def get_angle(self, a, b, c):
        a = np.array([a["x"], a["y"]])
        b = np.array([b["x"], b["y"]])
        c = np.array([c["x"], c["y"]])
        ba = a - b
        bc = c - b
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    def is_sitting(self, keypoints):
        """Kişi oturuyor mu? Oturma pozu agresif sayılmamalı."""
        if len(keypoints) < 27:
            return False
        try:
            # Kalça omuzdan aşağıdaysa ve diz kalçadan aşağıdaysa → oturuyor
            left_hip    = keypoints[23]["y"]
            left_knee   = keypoints[25]["y"]
            left_shoulder = keypoints[11]["y"]
            # Y koordinatı büyüdükçe aşağı (MediaPipe normalize)
            # Oturuyorsa: kalça ≈ diz seviyesi (fark az)
            hip_knee_diff = abs(left_hip - left_knee)
            if hip_knee_diff < 0.15 and left_hip > left_shoulder:
                return True
        except Exception:
            pass
        return False

    def is_aggressive_pose(self, keypoints):
        if len(keypoints) < 25:
            return False, 0.0

        # Oturuyor mu? → agresif sayma
        if self.is_sitting(keypoints):
            return False, 0.05

        def vis(idx):
            return keypoints[idx].get("visibility", 1.0) > 0.35

        signals = []

        # Dirsek açısı — yumruk/kavrama
        if vis(11) and vis(13) and vis(15):
            angle = self.get_angle(keypoints[11], keypoints[13], keypoints[15])
            if angle < 90:   signals.append(0.65)
            elif angle < 120: signals.append(0.35)

        if vis(12) and vis(14) and vis(16):
            angle = self.get_angle(keypoints[12], keypoints[14], keypoints[16])
            if angle < 90:   signals.append(0.65)
            elif angle < 120: signals.append(0.35)

        # Bilek omuz üstünde
        if vis(15) and vis(11) and keypoints[15]["y"] < keypoints[11]["y"] - 0.04:
            signals.append(0.55)
        if vis(16) and vis(12) and keypoints[16]["y"] < keypoints[12]["y"] - 0.04:
            signals.append(0.55)

        # Asimetrik kol yüksekliği
        if vis(15) and vis(16):
            diff = abs(keypoints[15]["y"] - keypoints[16]["y"])
            if diff > 0.18:   signals.append(0.50)
            elif diff > 0.12: signals.append(0.30)

        # Geniş kol açıklığı
        if vis(11) and vis(12) and vis(15) and vis(16):
            sw = abs(keypoints[11]["x"] - keypoints[12]["x"])
            span = abs(keypoints[15]["x"] - keypoints[16]["x"])
            if sw > 0 and span > sw * 2.2:
                signals.append(0.40)

        if not signals:
            return False, 0.10

        score = max(signals)
        if len(signals) >= 2:
            score = min(score + 0.15, 0.90)

        return score >= 0.40, round(score, 3)

    def draw_pose(self, frame, keypoints):
        if not keypoints:
            return frame
        try:
            h, w = frame.shape[:2]
            connections = [
                (11,13),(13,15),(12,14),(14,16),
                (11,12),(11,23),(12,24),(23,24),
                (23,25),(25,27),(24,26),(26,28)
            ]
            pts = [(int(kp["x"]*w), int(kp["y"]*h)) for kp in keypoints]
            for a, b in connections:
                if a < len(pts) and b < len(pts):
                    if keypoints[a].get("visibility",1)>0.3 and keypoints[b].get("visibility",1)>0.3:
                        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
            for pt in pts:
                cv2.circle(frame, pt, 3, (0, 255, 255), -1)
        except Exception:
            pass
        return frame
