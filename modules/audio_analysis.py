"""
GuardEye — Audio Analysis
YAMNet ile ses sınıflandırma: çığlık, silah sesi, gülüşme tespiti.
YAMNet yoksa RMS yoğunluk tabanlı fallback.
"""
import numpy as np
import subprocess

THREAT_SOUNDS = {
    "high":   ["gunshot", "screaming", "explosion", "glass", "fighting", "crying", "siren"],
    "medium": ["shout", "yell", "bang", "crash", "alarm"],
    "safe":   ["laughter", "music", "applause", "cheering", "speech"],
}

_yamnet_model  = None
_yamnet_labels = None
_yamnet_tried  = False


def _get_yamnet():
    global _yamnet_model, _yamnet_labels, _yamnet_tried
    if _yamnet_tried:
        return _yamnet_model, _yamnet_labels
    _yamnet_tried = True
    try:
        import tensorflow_hub as hub, csv, io, urllib.request
        _yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")
        url = ("https://raw.githubusercontent.com/tensorflow/models/"
               "master/research/audioset/yamnet/yamnet_class_map.csv")
        with urllib.request.urlopen(url) as r:
            _yamnet_labels = [row[2] for row in csv.reader(io.TextIOWrapper(r))][1:]
    except Exception:
        pass
    return _yamnet_model, _yamnet_labels


class AudioAnalyzer:
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate

    def analyze_video(self, video_path):
        audio = self._extract_audio(video_path)
        if audio is None:
            return self._empty("no_audio_track")
        model, labels = _get_yamnet()
        if model and labels:
            return self._analyze_yamnet(audio, model, labels)
        return self._analyze_rms(audio)

    def _extract_audio(self, video_path):
        try:
            import imageio_ffmpeg
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(),
                   "-i", str(video_path), "-vn", "-ac", "1",
                   "-ar", str(self.sample_rate), "-f", "s16le", "-"]
            r = subprocess.run(cmd, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, check=False)
            if r.returncode != 0 or not r.stdout:
                return None
            a = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            return a if a.size > 0 else None
        except Exception:
            return None

    def _analyze_yamnet(self, audio, model, labels):
        try:
            scores, _, _ = model(audio)
            top = scores.numpy().mean(axis=0).argsort()[::-1][:10]
            top_labels = [labels[i].lower() for i in top]

            audio_risk   = 0.0
            risk_modifier = 1.0
            events        = []

            for lbl in top_labels:
                for t in THREAT_SOUNDS["high"]:
                    if t in lbl:
                        audio_risk = max(audio_risk, 0.9)
                        events.append(f"HIGH:{lbl}")
                for t in THREAT_SOUNDS["medium"]:
                    if t in lbl:
                        audio_risk = max(audio_risk, 0.5)
                        events.append(f"MED:{lbl}")
                for s in THREAT_SOUNDS["safe"]:
                    if s in lbl:
                        risk_modifier = 0.7
                        events.append(f"SAFE:{lbl}")

            return {
                "available": True, "status": "yamnet",
                "audio_score": round(audio_risk * risk_modifier, 3),
                "risk_modifier": round(risk_modifier, 2),
                "detected_events": events[:5],
                "max_rms": float(np.sqrt(np.mean(np.square(audio)))),
                "loud_event_count": sum(1 for e in events if e.startswith("HIGH")),
                "loud_event_times": [],
            }
        except Exception:
            return self._analyze_rms(audio)

    def _analyze_rms(self, audio):
        ws = max(1, self.sample_rate // 2)
        rms_vals = [float(np.sqrt(np.mean(np.square(audio[s:s+ws]))))
                    for s in range(0, len(audio), ws)
                    if len(audio[s:s+ws]) > 0]
        if not rms_vals:
            return self._empty("empty_windows")
        arr = np.array(rms_vals)
        thr = float(np.median(arr)) + max(0.08, 2.5 * float(np.std(arr)))
        peaks = [round(i*0.5, 2) for i, v in enumerate(rms_vals)
                 if v >= thr and v >= 0.12]
        max_rms = float(np.max(arr))
        return {
            "available": True, "status": "rms_fallback",
            "audio_score": round(min(max_rms / 0.5, 1.0), 3),
            "risk_modifier": 1.0, "detected_events": [],
            "max_rms": round(max_rms, 3),
            "loud_event_count": len(peaks),
            "loud_event_times": peaks[:20],
        }

    def _empty(self, status):
        return {"available": False, "status": status, "audio_score": 0.0,
                "risk_modifier": 1.0, "detected_events": [],
                "max_rms": 0.0, "loud_event_count": 0, "loud_event_times": []}
