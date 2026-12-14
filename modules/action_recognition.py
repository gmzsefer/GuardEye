"""
GuardEye — action recognition (normal / aggressive / suspicious).

Uses the classifier trained by scripts/train_action_model.py on optical-flow
and pose features from modules/action_features.py (the same code as training).

- add_frame() must receive the RAW frame (before boxes/skeletons are drawn).
- A window of WINDOW sampled frames is classified every WINDOW_STEP frames.
- The frame-level label is the argmax of the last few window probabilities.
- video_label() is the label for the whole video so far: argmax of the mean
  of all window probabilities (the same rule used for the test results).
"""
import pickle
from collections import deque
from pathlib import Path

import numpy as np

from modules.action_features import REF_STRIDE, WINDOW, to_flow_gray, window_features

_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "action_classifier.pkl"
WINDOW_STEP = 5      # classify every 5 sampled frames (same step as training)
SMOOTH = 3           # frame-level label = mean of the last 3 windows
_model = None


def _load_model():
    global _model
    if _model is None and _MODEL_PATH.exists():
        with open(_MODEL_PATH, "rb") as f:
            _model = pickle.load(f)["model"]
    return _model


class ActionRecognizer:
    def __init__(self, stride=REF_STRIDE):
        self.stride = stride
        self.grays = deque(maxlen=WINDOW)
        self.poses = deque(maxlen=WINDOW)
        self.recent = deque(maxlen=SMOOTH)
        self.video_sum = None
        self.n_windows = 0
        self._since = 0
        self._label, self._conf = "normal", 0.0

    def reset(self):
        self.__init__(self.stride)

    def add_frame(self, raw_frame, keypoints):
        self.grays.append(to_flow_gray(raw_frame))
        self.poses.append(keypoints or [])
        self._since += 1

    def _classes(self):
        return [str(c) for c in _load_model().classes_]

    def classify_action(self):
        model = _load_model()
        if model is None or len(self.grays) < WINDOW or self._since < WINDOW_STEP:
            return self._label, self._conf
        self._since = 0
        feats = window_features(list(self.grays), list(self.poses), self.stride)
        proba = model.predict_proba([feats])[0]
        self.recent.append(proba)
        self.video_sum = proba if self.video_sum is None else self.video_sum + proba
        self.n_windows += 1

        mean = np.mean(self.recent, axis=0)
        classes = self._classes()
        self._label = classes[int(np.argmax(mean))]
        # threat confidence = 1 - P(normal)
        self._conf = float(1.0 - mean[classes.index("normal")])
        return self._label, self._conf

    def video_label(self):
        """(label, probabilities) for the whole video analysed so far."""
        if self.video_sum is None:
            return "normal", {}
        mean = self.video_sum / self.n_windows
        classes = self._classes()
        return classes[int(np.argmax(mean))], dict(zip(classes, map(float, mean)))
