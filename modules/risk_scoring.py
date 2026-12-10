import numpy as np
from collections import deque
from modules.environment_config import get_profile

class RiskScorer:
    def __init__(self, operating_mode="balanced", environment="general"):
        # Her modülün ağırlığı - toplamı 1.0 olmalı
        self.weights = {
            "object":   0.30,  # Silah tespiti
            "pose":     0.15,  # Vücut pozu
            "action":   0.35,  # Hareket/eylem (SVM) — en önemli
            "emotion":  0.10,  # Yüz ifadesi
            "proximity":0.10   # Kişiler arası mesafe
        }
        
        # Risk geçmişi - temporal analiz için (10 frame: daha reaktif)
        self.score_history = deque(maxlen=10)
        
        self.operating_mode = operating_mode
        self.environment = environment
        profile = get_profile(environment)
        self.thresholds = profile["thresholds"].get(
            operating_mode,
            profile["thresholds"]["balanced"]
        )
        self.env_action_weights = profile["action_weights"]
    
    def calculate(self, object_score, pose_score,
                  action_score, emotion_score, proximity_score,
                  action_label=None, dominant_emotion=None):

        # ── Bağlam Çelişki Mantığı ──────────────────────────────────────────
        context_modifier = 1.0
        context_note = None

        # 1. Mutlu yüz + agresif hareket → şakalaşma olabilir
        if dominant_emotion == "happy" and action_label == "aggressive":
            context_modifier *= 0.5
            context_note = "positive_emotion_conflict"

        # 2. Mutlu yüz + yakınlık → dost temas
        if dominant_emotion == "happy" and proximity_score > 0.3:
            context_modifier *= 0.6
            context_note = "friendly_contact"

        # 3. Korku/öfke + agresif → gerçek tehdit (fiziksel kanıt gerekli)
        # FER güvenilmez olabilir; boost için silah veya tehdit pozu da olmalı.
        if dominant_emotion in ("angry", "fear") and action_label == "aggressive":
            if object_score > 0.10 or pose_score > 0.15:
                context_modifier *= 1.3
                context_note = "threat_confirmed"

        # 4. Panik + korku → gerçek acil durum
        if dominant_emotion == "fear" and action_label == "panic":
            context_modifier *= 1.4
            context_note = "panic_confirmed"

        # 5. Action katkısını fiziksel kanıtsız durumlarda sınırla.
        # SVM hız özelliklerine %64 ağırlık verir; spor/egzersiz kavga gibi görünür.
        # Silah yok + tehdit pozu yok + yakın temas yok → action skoru gürültüdür.
        if action_label == "aggressive":
            if object_score < 0.10 and pose_score < 0.15 and proximity_score < 0.40:
                action_score = min(action_score, 0.15)
                context_note = "motion_without_corroboration"

        # Ağırlıklı ortalama ile risk skoru hesapla
        raw_score = (
            self.weights["object"]    * object_score +
            self.weights["pose"]      * pose_score +
            self.weights["action"]    * action_score +
            self.weights["emotion"]   * emotion_score +
            self.weights["proximity"] * proximity_score
        ) * context_modifier
        
        # Geçmişe ekle
        self.score_history.append(raw_score)

        # Exponential smoothing — ama hızlı düşüşe izin ver
        history = list(self.score_history)
        if len(history) == 1:
            smoothed_score = history[0]
        else:
            weights = np.exp(np.linspace(0, 1.5, len(history)))
            weights /= weights.sum()
            smoothed_score = float(np.dot(weights, history))
            # Hızlı düşüş: raw skor düşükse smoothed'ı da hızla düşür
            if raw_score < smoothed_score * 0.5:
                smoothed_score = smoothed_score * 0.7 + raw_score * 0.3
        
        level = self._get_level(smoothed_score)

        # ── Çoklu sinyal kontrolü ────────────────────────────────────────────
        # Kural: Action TEK BAŞINA HIGH veremez
        # HIGH için action + en az 1 başka modül gerekir
        # VEYA silah tespiti (object) tek başına HIGH verebilir

        if object_score > 0.3:
            # Silah tespiti → direkt HIGH (en kritik sinyal)
            pass
        elif action_label == "aggressive":
            # Kavga tespiti: action skoru çok yüksekse (yerde kavga, pose görünmez)
            # HIGH için pose şartı — ama action_score >= 0.60 ise pose şartsız geç.
            physical_threat = (pose_score > 0.18 or object_score > 0.15
                               or action_score >= 0.60)
            if not physical_threat and level == "HIGH":
                level = "MEDIUM"
        elif action_label == "suspicious":
            # Şüpheli davranış: HIGH için en az 1 ek sinyal
            other_elevated = sum([
                pose_score      > 0.18,
                proximity_score > 0.40,
                emotion_score   > 0.40,
                object_score    > 0.15,
            ])
            if level == "HIGH" and other_elevated == 0:
                level = "MEDIUM"
        else:
            # Normal label ama action_score yüksekse gerçek tehdit sinyali var:
            # action_score < 0.15 → gürültü → MEDIUM'a düşür
            # action_score >= 0.15 → model emin değil ama sinyal güçlü → HIGH kalsın
            if level == "HIGH" and action_score < 0.15:
                level = "MEDIUM"
            elif level == "MEDIUM" and action_score < 0.08:
                level = "LOW"

        return {
            "raw_score": round(raw_score, 3),
            "smoothed_score": round(smoothed_score, 3),
            "level": level,
            "context_note": context_note,
            "breakdown": {
                "object":    round(object_score * self.weights["object"], 3),
                "pose":      round(pose_score * self.weights["pose"], 3),
                "action":    round(action_score * self.weights["action"], 3),
                "emotion":   round(emotion_score * self.weights["emotion"], 3),
                "proximity": round(proximity_score * self.weights["proximity"], 3)
            }
        }
    
    def _get_level(self, score):
        if score >= self.thresholds["HIGH"]:
            return "HIGH"
        elif score >= self.thresholds["MEDIUM"]:
            return "MEDIUM"
        elif score >= self.thresholds["LOW"]:
            return "LOW"
        else:
            return "SAFE"
    
    def is_alert_needed(self, score_result):
        return score_result["level"] in ["MEDIUM", "HIGH"]
    
    def get_explanation(self, score_result, action_label=None):
        breakdown = score_result["breakdown"]
        level = score_result.get("level", "SAFE")
        reasons = []

        # Explanation based on risk level
        if level == "HIGH":
            reasons.append("🚨 High risk detected")
        elif level == "MEDIUM":
            reasons.append("⚠️ Medium risk detected")

        # Action-based explanation
        if action_label == "aggressive":
            reasons.append("⚠️ Aggressive behaviour (fight/attack)")
        elif action_label == "suspicious":
            reasons.append("⚠️ Suspicious behaviour (lurking/loitering)")

        if breakdown["object"] > 0.1:
            reasons.append("🔫 Dangerous object detected")
        if breakdown["pose"] > 0.05:
            reasons.append("🤜 Aggressive body pose")
        if breakdown["emotion"] > 0.05:
            reasons.append("😰 Tense facial expression")
        if breakdown["proximity"] > 0.02:
            reasons.append("👥 Persons at dangerous proximity")
        if breakdown["action"] > 0.1:
            reasons.append("🏃 High motion activity")

        if not reasons:
            reasons.append("✅ Normal behaviour")

        return reasons
