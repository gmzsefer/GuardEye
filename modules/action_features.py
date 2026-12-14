"""
GuardEye — shared action-recognition features.

The SAME functions are used for training (scripts/train_action_model.py) and at
inference time (modules/action_recognition.py), so the classifier always sees
features computed the same way.

A window is WINDOW sampled frames taken every REF_STRIDE-th original frame
(10 frames x stride 3 = about 1 second of 30 fps video). Motion values are
scaled by REF_STRIDE / stride, so a different "analyze every N-th frame"
setting in the dashboard still gives comparable feature values.
"""
import cv2
import numpy as np

WINDOW = 10          # sampled frames per window
REF_STRIDE = 3       # frame stride used for training
FLOW_SIZE = (160, 90)

FEATURE_NAMES = [
    "vel_mean", "vel_max", "vel_std",
    "chaos_mean", "chaos_std",
    "vel_seg0", "vel_seg1", "vel_seg2", "vel_trend", "burst",
    "motion_area",
    "wrist_vel_mean", "wrist_vel_max", "wrist_vel_std",
    "arm_angle_mean", "arm_angle_min",
    "asymmetry_mean", "asymmetry_max",
    "pose_found_frac",
]


def to_flow_gray(frame):
    """Raw BGR frame -> small grayscale image used for optical flow."""
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), FLOW_SIZE)


def _flow_stats(grays, scale):
    mags, chaos, area = [], [], []
    for prev, curr in zip(grays[:-1], grays[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            prev, curr, None, pyr_scale=0.5, levels=3, winsize=13,
            iterations=3, poly_n=5, poly_sigma=1.1, flags=0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mag = mag * scale
        mags.append(float(np.mean(mag)))
        moving = mag > 1.0
        area.append(float(np.mean(moving)))
        chaos.append(float(np.std(ang[moving])) if moving.sum() > 20 else 0.0)
    return np.array(mags), np.array(chaos), np.array(area)


def _pose_stats(keypoints_list, scale):
    wrist, angles, asym = [], [], []
    found = [k for k in keypoints_list if k and len(k) > 16]
    for prev, curr in zip(keypoints_list[:-1], keypoints_list[1:]):
        if prev and curr and len(prev) > 16 and len(curr) > 16:
            lv = np.hypot(curr[15]["x"] - prev[15]["x"], curr[15]["y"] - prev[15]["y"])
            rv = np.hypot(curr[16]["x"] - prev[16]["x"], curr[16]["y"] - prev[16]["y"])
            wrist.append(max(lv, rv) * scale)
    for k in found:
        def pt(i):
            return np.array([k[i]["x"], k[i]["y"]])
        if min(k[11]["visibility"], k[13]["visibility"], k[15]["visibility"]) > 0.4:
            ba, bc = pt(11) - pt(13), pt(15) - pt(13)
            cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
            angles.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
        if min(k[15]["visibility"], k[16]["visibility"]) > 0.4:
            asym.append(abs(k[15]["y"] - k[16]["y"]))
    return [
        float(np.mean(wrist)) if wrist else 0.0,
        float(np.max(wrist)) if wrist else 0.0,
        float(np.std(wrist)) if wrist else 0.0,
        float(np.mean(angles)) if angles else 180.0,
        float(np.min(angles)) if angles else 180.0,
        float(np.mean(asym)) if asym else 0.0,
        float(np.max(asym)) if asym else 0.0,
        len(found) / max(len(keypoints_list), 1),
    ]


def window_features(grays, keypoints_list, stride=REF_STRIDE):
    """Feature vector for one window (len(grays) == len(keypoints_list) >= 4)."""
    scale = REF_STRIDE / float(stride)
    mags, chaos, area = _flow_stats(grays, scale)
    seg = max(1, len(mags) // 3)
    s = [float(np.mean(mags[i * seg:(i + 1) * seg])) for i in range(3)]
    flow = [
        float(np.mean(mags)), float(np.max(mags)), float(np.std(mags)),
        float(np.mean(chaos)), float(np.std(chaos)),
        s[0], s[1], s[2], s[2] - s[0],
        float(np.max(mags) / (np.mean(mags) + 1e-6)),
        float(np.mean(area)),
    ]
    return flow + _pose_stats(keypoints_list, scale)
