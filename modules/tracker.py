"""
GuardEye — Person Tracker with Temporal Memory
IoU + centroid tabanlı tracker. ByteTrack benzeri temporal hafıza ekler.
Her kişi için: konum geçmişi, hareketsiz kalma süresi, risk geçmişi
"""
import numpy as np
from collections import deque


class PersonTracker:
    def __init__(self, fps=30, max_disappeared=30):
        self.next_id = 0
        self.tracks = {}
        self.max_disappeared = max_disappeared
        self.fps = fps

    def update(self, detections):
        if len(detections) == 0:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]["disappeared"] += 1
                if self.tracks[tid]["disappeared"] > self.max_disappeared:
                    del self.tracks[tid]
            return self.tracks

        new_centers = []
        for det in detections:
            bbox = det["bbox"]
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            new_centers.append((cx, cy))

        if len(self.tracks) == 0:
            for i, center in enumerate(new_centers):
                self._add_track(center, detections[i])
        else:
            track_ids = list(self.tracks.keys())
            track_centers = [self.tracks[t]["center"] for t in track_ids]
            used_tracks = set()

            for i, new_center in enumerate(new_centers):
                min_dist = float("inf")
                min_track = None
                for j, tc in enumerate(track_centers):
                    if j in used_tracks:
                        continue
                    dist = np.hypot(new_center[0]-tc[0], new_center[1]-tc[1])
                    if dist < min_dist:
                        min_dist = dist
                        min_track = j

                if min_track is not None and min_dist < 100:
                    tid = track_ids[min_track]
                    self._update_track(tid, new_center, detections[i])
                    used_tracks.add(min_track)
                else:
                    self._add_track(new_center, detections[i])

            for j, tid in enumerate(track_ids):
                if j not in used_tracks:
                    self.tracks[tid]["disappeared"] += 1
                    if self.tracks[tid]["disappeared"] > self.max_disappeared:
                        del self.tracks[tid]

        return self.tracks

    def _add_track(self, center, detection):
        self.tracks[self.next_id] = {
            "center": center,
            "bbox": detection["bbox"],
            "disappeared": 0,
            "frame_count": 1,
            "position_history": deque([center], maxlen=90),
            "risk_history": deque(maxlen=60),
            "stationary_frames": 0,
            "total_distance": 0.0,
            "last_center": center,
            # Sinyal 2: Dur/yürü paterni
            "stop_go_count": 0,       # kaç kez dur/yürü geçişi
            "was_moving": False,
            # Sinyal 3: Kafa hareketi (MediaPipe'dan dışarıdan set edilir)
            "head_turn_count": 0,
            "last_head_yaw": None,
            # Sinyal 4: Kişiye yaklaşıp uzaklaşma
            "approach_retreat_count": 0,
            "last_target_dist": {},   # {other_id: dist}
            # Sarılma/selamlama tespiti
            "proximity_frames": 0,     # yakın kaç frame kaldı
            "motion_after_proximity": deque(maxlen=15),  # yakınlaşma sonrası hareket
        }
        self.next_id += 1

    def _update_track(self, tid, new_center, detection):
        track = self.tracks[tid]
        prev = track["last_center"]

        dist = np.hypot(new_center[0]-prev[0], new_center[1]-prev[1])
        track["total_distance"] += dist

        # Sinyal 1: Hareketsizlik
        if dist < 5:
            track["stationary_frames"] += 1
        else:
            track["stationary_frames"] = max(0, track["stationary_frames"] - 2)

        # Sinyal 2: Dur/yürü paterni
        is_moving = dist > 8
        if track["was_moving"] != is_moving:
            track["stop_go_count"] += 1
        track["was_moving"] = is_moving

        track["center"] = new_center
        track["last_center"] = new_center
        track["bbox"] = detection["bbox"]
        track["disappeared"] = 0
        track["frame_count"] += 1
        track["position_history"].append(new_center)

    def add_risk_to_track(self, tid, risk_score):
        if tid in self.tracks:
            self.tracks[tid]["risk_history"].append(risk_score)

    def update_head_direction(self, tid, yaw_angle):
        """Sinyal 3: MediaPipe'dan kafa yön açısı gelir, sık dönüş = suspicious."""
        if tid not in self.tracks:
            return
        track = self.tracks[tid]
        if track["last_head_yaw"] is not None:
            delta = abs(yaw_angle - track["last_head_yaw"])
            if delta > 25:  # 25 derece üstü ani dönüş
                track["head_turn_count"] += 1
        track["last_head_yaw"] = yaw_angle

    def update_approach_retreat(self):
        """Sinyal 4: Kişiler arası mesafe geçmişine bakarak yaklaş/uzaklaş tespiti."""
        track_ids = list(self.tracks.keys())
        for i in range(len(track_ids)):
            for j in range(i+1, len(track_ids)):
                tid_a = track_ids[i]
                tid_b = track_ids[j]
                c1 = self.tracks[tid_a]["center"]
                c2 = self.tracks[tid_b]["center"]
                dist = np.hypot(c1[0]-c2[0], c1[1]-c2[1])

                # Önceki mesafeyle karşılaştır
                prev_dist = self.tracks[tid_a]["last_target_dist"].get(tid_b)
                if prev_dist is not None:
                    # Yaklaştı sonra uzaklaştı veya tam tersi
                    if abs(dist - prev_dist) > 20:
                        self.tracks[tid_a]["approach_retreat_count"] += 1

                self.tracks[tid_a]["last_target_dist"][tid_b] = dist
                self.tracks[tid_b]["last_target_dist"][tid_a] = dist

    def get_suspicious_risk(self, fps=30):
        """4 sinyal birleşik suspicious risk skoru."""
        max_risk = 0.0

        for tid, track in self.tracks.items():
            risk = 0.0

            # Sinyal 1: Uzun süre hareketsiz kalma
            stationary_secs = track["stationary_frames"] / fps
            if stationary_secs > 120:   # 2 dakika
                risk += 0.35
            elif stationary_secs > 60:  # 1 dakika
                risk += 0.15

            # Sinyal 2: Sık dur/yürü geçişi (sinsi hareket)
            stop_go = track["stop_go_count"]
            if stop_go > 10:
                risk += 0.25
            elif stop_go > 5:
                risk += 0.10

            # Sinyal 3: Sık kafa dönüşü (etrafı kollama)
            head_turns = track["head_turn_count"]
            if head_turns > 8:
                risk += 0.20
            elif head_turns > 4:
                risk += 0.10

            # Sinyal 4: Yaklaşıp uzaklaşma paterni
            ar_count = track["approach_retreat_count"]
            if ar_count > 6:
                risk += 0.20
            elif ar_count > 3:
                risk += 0.10

            max_risk = max(max_risk, min(risk, 0.8))

        return max_risk

    # Geriye dönük uyumluluk
    def get_stationary_risk(self, fps=30):
        return self.get_suspicious_risk(fps)

    def get_proximity_risk(self):
        """İki kişi birbirine yaklaşırsa risk üret. Sarılma/selamlama ayırt eder."""
        track_list = list(self.tracks.values())
        if len(track_list) < 2:
            return 0.0

        max_risk = 0.0
        for i in range(len(track_list)):
            for j in range(i+1, len(track_list)):
                c1 = track_list[i]["center"]
                c2 = track_list[j]["center"]
                dist = np.hypot(c1[0]-c2[0], c1[1]-c2[1])

                if dist < 80:
                    # Yakınlık süresi takibi
                    track_list[i]["proximity_frames"] += 1
                    prox_frames = track_list[i]["proximity_frames"]

                    # Hareket miktarı
                    motion = track_list[i]["total_distance"] / max(track_list[i]["frame_count"], 1)
                    track_list[i]["motion_after_proximity"].append(motion)

                    # Sarılma/selamlama tespiti:
                    # Kısa temas (< 20 frame) + hareket azalıyorsa → greeting
                    recent_motion = list(track_list[i]["motion_after_proximity"])
                    motion_decreasing = (len(recent_motion) > 5 and
                                        np.mean(recent_motion[-3:]) < np.mean(recent_motion[:3]) * 0.5)

                    if prox_frames < 20 and motion_decreasing:
                        # Kısa temas + hareket azalıyor → muhtemelen selamlama
                        max_risk = max(max_risk, 0.1)
                    elif prox_frames > 30:
                        # Uzun süre yakın → şüpheli
                        max_risk = max(max_risk, 0.6)
                    else:
                        max_risk = max(max_risk, 0.35)
                else:
                    # Uzaklaştı — proximity sayacını sıfırla
                    track_list[i]["proximity_frames"] = max(0, track_list[i]["proximity_frames"] - 2)

        return max_risk

    def get_temporal_risk(self):
        """Son karelerdeki ortalama risk yüksekse artır."""
        max_risk = 0.0
        for track in self.tracks.values():
            if len(track["risk_history"]) >= 10:
                avg = np.mean(list(track["risk_history"]))
                if avg > 0.15:
                    max_risk = max(max_risk, avg * 1.2)
        return min(max_risk, 1.0)

    def get_track_summary(self):
        """Dashboard için özet."""
        return [{
            "id": tid,
            "frames": t["frame_count"],
            "stationary_sec": round(t["stationary_frames"] / self.fps, 1),
            "distance": round(t["total_distance"], 1),
        } for tid, t in self.tracks.items()]
