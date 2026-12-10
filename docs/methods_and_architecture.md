# Materials and Methods Draft

GuardEye is designed as a modular video analysis pipeline for behavior-based threat detection. The system receives recorded video samples as input and processes them frame by frame. Each frame is analyzed by multiple modules, and the outputs of these modules are combined into a single risk score.

## Input and Preprocessing

The system accepts recorded video files through a Streamlit-based dashboard. Videos are read using OpenCV. To reduce computational cost, the user may analyze every Nth frame. During processing, each selected frame is passed to the object detection, motion analysis, face/privacy, and tracking modules.

## Object Detection

Object detection is performed using YOLOv8n. The object detection module identifies visible objects and people in each frame. Since the default YOLOv8n model is trained on general object classes, weapon detection is treated as a limited component in the current version. A separate weapon mini-test showed that a custom fine-tuned weapon model is required for reliable weapon detection.

## Motion-Based Action Analysis

The action module estimates short-term movement using either pose keypoints when available or frame-to-frame motion differences. It classifies motion into categories such as normal, low-motion activity, sudden movement, and high-motion activity. This module provides a lightweight approximation of action recognition and contributes to the final risk score.

## Face Privacy and Affective Cue Analysis

The privacy module detects face regions using OpenCV Haar Cascade and automatically blurs them before displaying the output. This supports privacy-preserving analysis by reducing identifiable facial information in the dashboard output. The affective cue module also computes simple contrast and edge-density features from face regions to estimate whether the detected face region appears relaxed, neutral, or tense. This is not a full facial emotion recognition classifier; it is used as a lightweight supporting signal.

## Person Tracking and Proximity Analysis

Detected people are tracked using a simple centroid-based tracking method. The system assigns temporary IDs to detected people and calculates distances between tracked persons. When two or more people are very close to each other, the proximity risk score increases. This is important for detecting close physical interactions that may occur during fights or harassment-like scenarios.

## Audio Cue Analysis

The audio module extracts audio from the input video using ffmpeg and computes RMS-based audio intensity. It produces an audio score and counts loud audio events. In the current version, this module detects loud-event patterns rather than semantic classes such as scream or gunshot.

## Risk Scoring

The final risk score is calculated using weighted late fusion:

```text
Risk = 0.35*S_object + 0.20*S_pose + 0.25*S_action + 0.10*S_face + 0.10*S_proximity
```

The score is smoothed over recent frames to reduce unstable frame-level changes. The system supports three operating modes: high recall, balanced, and low false alarm. These modes use different threshold profiles and allow the operator to choose between sensitivity and false-alarm control.

## Alert Generation and Explanation

When the smoothed risk score exceeds the selected threshold, the system generates an alert. The dashboard displays the risk level, alert timestamp, textual explanation, and risk contribution panel. The explanation is generated from the weighted module contributions, such as aggressive movement, dangerous object detection, tense face cue, or risky proximity.

## Evaluation Methodology

The main evaluation used a balanced subset of 100 real surveillance-style videos consisting of 50 fight and 50 non-fight samples. The evaluation script calculated per-video average risk score, maximum risk score, final risk score, alert count, blurred face count, audio score, and loud event count. With labels provided, the script also calculated accuracy, precision, recall, F1-score, and false alarm rate.

In addition, a threshold sweep was performed to analyze the trade-off between recall and false alarm rate. A separate weapon mini-test was conducted using 50 weapon images to evaluate the limitations of the base YOLOv8n model.
