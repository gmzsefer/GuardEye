import cv2

from modules.object_detection import ObjectDetector
from modules.pose_estimation import PoseEstimator
from modules.action_recognition import ActionRecognizer
from modules.fer_analysis import FERAnalyzer
from modules.tracker import PersonTracker
from modules.risk_scoring import RiskScorer
from modules.alert_system import AlertSystem
from modules.privacy_filter import PrivacyFilter
from modules.visual_explanation import VisualExplainer


class GuardEyeAnalyzer:
    def __init__(self, enable_sound=False, operating_mode="balanced",
                 environment="general", frame_stride=3):
        self.detector  = ObjectDetector()
        self.pose      = PoseEstimator()
        self.action    = ActionRecognizer(stride=frame_stride)
        self.fer       = FERAnalyzer()
        self.tracker   = PersonTracker()
        self.scorer    = RiskScorer(operating_mode=operating_mode,
                                    environment=environment)
        self.alert     = AlertSystem(enable_sound=enable_sound)
        self.privacy   = PrivacyFilter()
        self.visual_explainer = VisualExplainer()
        self.visual_explainer.attach_model(self.detector.model)

    def process_frame(self, frame):
        raw = frame.copy()   # action/pose features use the frame before any drawing
        # ── Nesne tespiti ───────────────────────────────────────────────────
        detections = self.detector.detect(frame)
        frame = self.detector.draw_detections(frame, detections)
        object_score = 0.0
        for det in detections:
            if det["is_dangerous"]:
                object_score = max(object_score,
                                   det["confidence"] * det["risk_weight"])

        # ── Poz tahmini ─────────────────────────────────────────────────────
        keypoints = self.pose.estimate(raw)
        _, pose_score = self.pose.is_aggressive_pose(keypoints)
        if keypoints:
            frame = self.pose.draw_pose(frame, keypoints)

        # ── Aksiyon tanıma (SVM) ────────────────────────────────────────────
        self.action.add_frame(raw, keypoints)
        action_label, action_score = self.action.classify_action()

        # action_score = 1 - P(normal): SVM'in "tehlikeli olabilir" sinyali.
        # Label aggressive → tam ağırlık, suspicious → yarı ağırlık
        if action_label == "suspicious":
            action_score = action_score * 0.5

        # ── Yüz duygu analizi ───────────────────────────────────────────────
        emotions = self.fer.analyze(frame)
        emotion_score = self.fer.get_group_emotion_risk(emotions)
        dominant_emotion = (emotions[0]["dominant_emotion"]
                            if emotions else None)
        frame = self.fer.draw_emotions(frame, emotions)
        frame, blurred_faces = self.privacy.blur_faces(
            frame, [e["box"] for e in emotions])

        # ── Kişi takibi + temporal hafıza ───────────────────────────────────
        person_detections = [d for d in detections if d["label"] == "person"]
        self.tracker.update(person_detections)

        # Sinyal 3: Kafa yönü (MediaPipe burun-kulak açısından yaw tahmini)
        if keypoints and len(keypoints) > 8:
            try:
                nose  = keypoints[0]
                l_ear = keypoints[7]
                r_ear = keypoints[8]
                if (nose.get("visibility",0) > 0.4 and
                    l_ear.get("visibility",0) > 0.3 and
                    r_ear.get("visibility",0) > 0.3):
                    ear_mid_x = (l_ear["x"] + r_ear["x"]) / 2
                    yaw = (nose["x"] - ear_mid_x) * 180
                    for tid in self.tracker.tracks:
                        self.tracker.update_head_direction(tid, yaw)
            except Exception:
                pass

        # Sinyal 4: Yaklaşıp uzaklaşma
        self.tracker.update_approach_retreat()

        proximity_score  = self.tracker.get_proximity_risk()
        stationary_bonus = self.tracker.get_suspicious_risk()
        temporal_bonus   = self.tracker.get_temporal_risk()

        # Hareketsiz / temporal riski action score'a ekle
        action_score = min(action_score + stationary_bonus + temporal_bonus, 1.0)

        # ── Kalabalık yoğunluğu ─────────────────────────────────────────────
        person_count = len(person_detections)
        crowd_bonus = 0.0
        if person_count >= 5 and action_label == "panic":
            crowd_bonus = 0.3   # 5+ kişi kaçışıyor → toplu panik
        elif person_count >= 3 and action_label == "aggressive":
            crowd_bonus = 0.15  # 3+ kişi kavga → kalabalık kavgası
        action_score = min(action_score + crowd_bonus, 1.0)

        # ── Risk skorlama (bağlam + ortam) ──────────────────────────────────
        score_result = self.scorer.calculate(
            object_score,
            pose_score,
            action_score,
            emotion_score,
            proximity_score,
            action_label=action_label,
            dominant_emotion=dominant_emotion,
        )

        # Tracker'a risk geçmişi kaydet
        for tid in self.tracker.tracks:
            self.tracker.add_risk_to_track(
                tid, score_result["smoothed_score"])

        # ── Açıklamalar ─────────────────────────────────────────────────────
        explanations = self.scorer.get_explanation(
            score_result, action_label=action_label)

        # Bağlam notu varsa ekle
        context = score_result.get("context_note")
        if context == "positive_emotion_conflict":
            explanations.append("ℹ️ Positive facial expression — risk reduced")
        elif context == "friendly_contact":
            explanations.append("ℹ️ Friendly contact possible — risk reduced")
        elif context == "threat_confirmed":
            explanations.append("⚠️ Threat confirmed — facial expression and motion aligned")
        elif context == "panic_confirmed":
            explanations.append("🚨 Panic confirmed — fear expression detected")

        # ── Görselleştirme ──────────────────────────────────────────────────
        frame = self.visual_explainer.draw_gradcam(frame, score_result)
        frame, alert_triggered = self.alert.process(frame, score_result,
                                                     explanations)
        frame = self.visual_explainer.draw_breakdown(frame, score_result)

        return {
            "frame":           frame,
            "detections":      detections,
            "action_label":    action_label,
            "video_label":     self.action.video_label()[0],
            "score_result":    score_result,
            "explanations":    explanations,
            "alert_triggered": alert_triggered,
            "alert_history":   self.alert.get_alert_history(),
            "blurred_faces":   blurred_faces,
            "breakdown":       score_result["breakdown"],
            "tracker_summary": self.tracker.get_track_summary(),
        }


def get_video_metadata(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"fps": 0, "frame_count": 0, "duration": 0}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return {"fps": fps, "frame_count": frame_count,
            "duration": frame_count / fps if fps else 0}
