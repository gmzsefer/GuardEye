import cv2
import numpy as np

try:
    from fer.fer import FER as _FER
    _FER_AVAILABLE = True
except Exception:
    _FER_AVAILABLE = False

# DeepFace fallback
try:
    from deepface import DeepFace as _DeepFace
    _DEEPFACE_AVAILABLE = True
except Exception:
    _DEEPFACE_AVAILABLE = False

# Risk ağırlıkları — tehdit tespiti perspektifinden
EMOTION_RISK = {
    "angry":    0.85,
    "fear":     0.75,
    "disgust":  0.50,
    "surprise": 0.30,
    "sad":      0.20,
    "neutral":  0.10,
    "happy":    0.05,
}


_FACE_DETECTOR = None

def _get_face_detector():
    global _FACE_DETECTOR
    if _FACE_DETECTOR is not None:
        return _FACE_DETECTOR
    try:
        from pathlib import Path
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision
        model_path = Path(__file__).resolve().parents[1] / "models" / "face_detector.tflite"
        if model_path.exists():
            opts = mp_vision.FaceDetectorOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
                min_detection_confidence=0.3,
                running_mode=mp_vision.RunningMode.IMAGE
            )
            _FACE_DETECTOR = mp_vision.FaceDetector.create_from_options(opts)
    except Exception:
        pass
    return _FACE_DETECTOR


class FERAnalyzer:
    def __init__(self):
        self._model = None
        self._available = False
        self._use_deepface = False

        if _FER_AVAILABLE:
            try:
                self._model = _FER(mtcnn=False)
                self._available = True
            except Exception:
                pass

        if not self._available and _DEEPFACE_AVAILABLE:
            self._use_deepface = True
            self._available = True

        # Haar cascade — son çare
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _detect_faces_mediapipe(self, frame):
        """MediaPipe ile yüz bölgelerini tespit et — profile dahil."""
        import mediapipe as mp
        detector = _get_face_detector()
        if detector is None:
            return []
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)
            h, w = frame.shape[:2]
            boxes = []
            for det in result.detections:
                bb = det.bounding_box
                x = max(0, bb.origin_x)
                y = max(0, bb.origin_y)
                bw = min(bb.width, w - x)
                bh = min(bb.height, h - y)
                boxes.append((x, y, bw, bh))
            return boxes
        except Exception:
            return []

    def analyze(self, frame):
        if self._available and not self._use_deepface:
            return self._analyze_with_fer(frame)
        if self._use_deepface:
            return self._analyze_with_deepface(frame)
        return self._analyze_fallback(frame)

    def _analyze_with_deepface(self, frame):
        results = []
        try:
            small = cv2.resize(frame, (320, 240)) if frame.shape[1] > 320 else frame
            analysis = _DeepFace.analyze(
                small, actions=["emotion"],
                enforce_detection=False, silent=True)
            if isinstance(analysis, list):
                analysis = analysis[0]
            emotions = analysis.get("emotion", {})
            emotions_lower = {k.lower(): v/100.0 for k, v in emotions.items()}
            dominant = analysis.get("dominant_emotion", "neutral").lower()
            risk = sum(EMOTION_RISK.get(e, 0) * s for e, s in emotions_lower.items())
            risk = min(round(risk, 3), 1.0)
            h, w = small.shape[:2]
            region = analysis.get("region", {"x":0,"y":0,"w":w,"h":h})
            results.append({
                "dominant_emotion": dominant,
                "emotions": emotions_lower,
                "risk_score": risk,
                "box": (region["x"], region["y"], region["w"], region["h"]),
                "source": "deepface",
            })
        except Exception:
            pass
        return results

    def _analyze_with_fer(self, frame):
        results = []
        try:
            # FER 640x480 boyutunda en iyi çalışıyor
            frame = cv2.resize(frame, (640, 480))

            # FER direkt — kendi yüz dedektörü kullanır
            detections = self._model.detect_emotions(frame)
            for det in detections:
                x, y, w, h = det["box"]
                emotions = det["emotions"]
                dominant = max(emotions, key=emotions.get)
                risk = sum(EMOTION_RISK.get(e, 0) * s for e, s in emotions.items())
                results.append({
                    "dominant_emotion": dominant,
                    "emotions": emotions,
                    "risk_score": min(round(risk, 3), 1.0),
                    "box": (x, y, w, h),
                    "source": "fer_model",
                })
        except Exception:
            pass
        return results

    def _analyze_fallback(self, frame):
        """Basit kontrast/kenar tabanlı gerginlik tahmini."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        results = []
        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]
            std_val = np.std(roi)
            edge_density = np.mean(cv2.Canny(roi, 60, 140) > 0)
            if std_val > 50:
                dominant, risk = "angry", min(0.8, 0.55 + edge_density)
            elif std_val > 30:
                dominant, risk = "neutral", 0.2
            else:
                dominant, risk = "happy", 0.1
            results.append({
                "dominant_emotion": dominant,
                "emotions": {dominant: 1.0},
                "risk_score": round(risk, 3),
                "box": (x, y, w, h),
                "source": "fallback",
            })
        return results

    def get_group_emotion_risk(self, emotions):
        if not emotions:
            return 0.1
        return max(e["risk_score"] for e in emotions)

    def draw_emotions(self, frame, emotions):
        for e in emotions:
            x, y, w, h = e["box"]
            risk = e["risk_score"]
            dominant = e["dominant_emotion"]
            color = (0, 0, 255) if risk > 0.6 else (0, 165, 255) if risk > 0.3 else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            label = f"{dominant} {risk:.2f}"
            cv2.putText(frame, label, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return frame
