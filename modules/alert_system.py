import cv2
import numpy as np
import time
import os

class AlertSystem:
    def __init__(self, enable_sound=True):
        self.alert_history = []
        self.last_alert_time = 0
        self.alert_cooldown = 3  # 3 saniye bekle, tekrar alert verme
        self.enable_sound = enable_sound
        
        # Renk kodları
        self.colors = {
            "SAFE":   (0, 255, 0),    # Yeşil
            "LOW":    (0, 255, 255),  # Sarı
            "MEDIUM": (0, 165, 255),  # Turuncu
            "HIGH":   (0, 0, 255)     # Kırmızı
        }
    
    def process(self, frame, score_result, explanations):
        level = score_result["level"]
        score = score_result["smoothed_score"]
        
        # Ekrana risk bilgisi çiz
        frame = self._draw_risk_overlay(frame, score_result, explanations)
        
        # Alert gerekiyor mu?
        alert_triggered = False
        if level in ["MEDIUM", "HIGH"]:
            current_time = time.time()
            if current_time - self.last_alert_time > self.alert_cooldown:
                alert_triggered = True
                self.last_alert_time = current_time
                self._save_alert(score_result, explanations)
                # Sesli uyarı
                if self.enable_sound:
                    self._play_alert_sound(level)
        
        return frame, alert_triggered
    
    def _draw_risk_overlay(self, frame, score_result, explanations):
        level = score_result["level"]
        score = score_result["smoothed_score"]
        color = self.colors.get(level, (255, 255, 255))
        h, w = frame.shape[:2]
        
        # Üst panel - risk seviyesi
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"GUARD EYE - Risk Level: {level}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"Score: {score:.2f}",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Risk çubuğu
        bar_width = int(w * score)
        cv2.rectangle(frame, (0, 75), (bar_width, 80), color, -1)
        
        # Açıklamalar - sağ üst
        for i, reason in enumerate(explanations):
            y_pos = 110 + i * 25
            cv2.putText(frame, reason, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # HIGH alert ise kırmızı çerçeve
        if level == "HIGH":
            cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 4)
            cv2.putText(frame, "! HIGH RISK ALERT !",
                       (w//2 - 150, h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        
        return frame
    
    def _play_alert_sound(self, level):
        # Mac'te sistem sesi çal
        if level == "HIGH":
            os.system("afplay /System/Library/Sounds/Sosumi.aiff &")
        elif level == "MEDIUM":
            os.system("afplay /System/Library/Sounds/Ping.aiff &")
    
    def _save_alert(self, score_result, explanations):
        alert = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "level": score_result["level"],
            "score": score_result["smoothed_score"],
            "reasons": explanations
        }
        self.alert_history.append(alert)
    
    def get_alert_history(self):
        return self.alert_history
