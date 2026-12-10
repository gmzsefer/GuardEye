# GuardEye

GuardEye is a behavior-based video threat analysis prototype. It processes recorded videos, detects people and objects, estimates risk from motion/proximity/face/audio cues, blurs detected faces for privacy, and presents interpretable alerts through a Streamlit dashboard.

> Graduation project, B.Sc. Computer Engineering, Haliç University (2026).

![Confusion matrix (4-class)](data/confusion_matrix_4class.png)

## Highlights

- Combines object detection (YOLOv8, fine-tuned weapon model), pose estimation (MediaPipe) and action recognition into one per-person risk score.
- Privacy by design: faces are detected and blurred, and all processing runs locally.
- Action classifier results on a balanced 3-class test set (468 clips): weighted F1 = 0.71 (normal / aggressive / suspicious).
- On 100 real surveillance videos (50 fight / 50 non-fight): best F1 = 0.71 with recall 0.88 (threshold 0.09).

## Setup

```bash
git clone https://github.com/gmzsefer/GuardEye.git
cd GuardEye
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Pre-trained models used by the pipeline are in `models/`. The video datasets (~16 GB) are not included in this repository.

## Project Status

The current version is a working graduation-project prototype with:

- Streamlit dashboard for uploaded or selected videos
- YOLOv8 object detection
- Motion-based action analysis
- Person proximity risk analysis
- Face detection and automatic face blurring
- Lightweight affective cue analysis from face regions
- Optional audio loud-event analysis
- Risk scoring with selectable operating modes
- Alert timeline and textual explanations
- Evaluation scripts for labeled video datasets
- Real fight/non-fight evaluation on 100 videos
- Weapon detection mini-test and YOLO-format weapon dataset preparation

## Folder Structure

```text
guardeye/
  app.py                         Streamlit dashboard
  main.py                        OpenCV-based legacy runner
  evaluate.py                    Batch evaluation script
  generate_report_summary.py     Generates report-ready result summary
  prepare_weapon_yolo_dataset.py Prepares weapon images in YOLO format
  modules/                       Detection, action, risk, privacy, audio modules
  utils/video_utils.py           Shared GuardEye analyzer pipeline
  data/
    videos/real_surveillance_100 100 labeled fight/non-fight videos
    labels_real_100.csv          Labels for real surveillance subset
    real_100_evaluation_results.csv
    real_100_threshold_sweep.csv
    real_100_risk_distribution.png
    real_100_threshold_sweep.png
    weapon_subset/               Weapon image mini-test data/results
  yolov8n.pt                     YOLOv8 nano model
```

## How to Run the Dashboard

Open a terminal:

```bash
cd GuardEye
python -m streamlit run app.py --server.headless true --server.port 8501
```

Then open:

```text
http://localhost:8501
```

In the dashboard:

1. Choose `Upload video` or `Select sample video`.
2. Select the risk mode:
   - `high_recall`: catches more risky segments but may increase false alarms.
   - `balanced`: balanced prototype mode.
   - `low_false_alarm`: reduces false alarms but may miss some risky scenes.
3. Click `Run Analysis`.
4. Observe:
   - annotated video frames
   - risk score and risk level
   - action label
   - blurred face count
   - textual explanations
   - alert timeline
   - downloadable frame-level CSV results

## How to Run Evaluation

Run evaluation on the 100-video real subset:

```bash
cd GuardEye
python evaluate.py data/videos/real_surveillance_100 --labels data/labels_real_100.csv --frame-stride 5 --max-frames 80 --operating-mode balanced --threshold 0.105 --output data/real_100_evaluation_results_balanced.csv
```

Run a high-recall evaluation:

```bash
python evaluate.py data/videos/real_surveillance_100 --labels data/labels_real_100.csv --frame-stride 5 --max-frames 80 --operating-mode high_recall --threshold 0.09 --output data/real_100_evaluation_results_high_recall.csv
```

Evaluation outputs include:

- per-video average/max/final risk scores
- number of alerts
- blurred face count
- audio score
- loud event count
- accuracy, precision, recall, F1-score, false alarm rate when labels are provided

## Current Real-Data Results

The system was evaluated on a balanced real video subset:

| Dataset | Fight | Non-fight | Total |
|---|---:|---:|---:|
| fight-detection-surv-dataset subset | 50 | 50 | 100 |

Summary from the current experiment:

| Result | Value |
|---|---:|
| Average max risk, fight videos | 0.111 |
| Average max risk, non-fight videos | 0.087 |
| Best F1 threshold | 0.09 |
| Best F1-score | 0.710 |
| Precision at best F1 threshold | 0.595 |
| Recall at best F1 threshold | 0.880 |
| Lowest-FAR threshold | 0.15 |
| False alarm rate at lowest-FAR threshold | 0.020 |
| Precision at lowest-FAR threshold | 0.833 |
| Recall at lowest-FAR threshold | 0.100 |

Privacy/audio/object observations:

| Module | Result |
|---|---:|
| Total blurred face regions | 197 |
| Videos with at least one blurred face | 54 |
| Average audio score | 0.159 |
| Loud event count | 0 |
| Weapon images tested with base YOLOv8n | 50 |
| Weapon images with risky detections | 0 |

The weapon mini-test shows that the base YOLOv8n model is not sufficient for reliable weapon detection. A custom or fine-tuned weapon detection model is required for stronger performance.

## Report Summary

Generate a report-ready summary:

```bash
python generate_report_summary.py
```

Output:

```text
data/report_summary.md
```

Additional report support files are available under `docs/`:

- `docs/diagrams.md`: system architecture, flowchart, risk scoring, and evaluation diagrams
- `docs/methods_and_architecture.md`: materials and methods draft text
- `docs/references_draft.md`: reference list draft
- `docs/delivery_cleanup.md`: recommended clean submission contents

## Weapon Dataset Preparation

Prepare a YOLO-format weapon mini dataset from the downloaded WeaponDetection parquet file:

```bash
python prepare_weapon_yolo_dataset.py --limit 200 --output data/weapon_yolo
```

This creates:

```text
data/weapon_yolo/images/val
data/weapon_yolo/labels/val
data/weapon_yolo/data.yaml
```

This is preparation for future custom weapon model training.

## Known Limitations

- The action recognition module is lightweight and motion/proximity based, not a full deep temporal model such as SlowFast or TSM.
- The base YOLOv8n model does not reliably detect weapons; custom training is required.
- The face/emotion module is an explainable affective cue module, not a full FER benchmark classifier.
- The audio module detects loud events/audio intensity, not semantic gunshot or scream classes.
- Results depend on the selected risk threshold. Lower thresholds improve recall but increase false alarms.

## Demo Checklist

Before presentation:

1. Start the dashboard.
2. Select a fight video from `data/videos/real_surveillance_100`.
3. Run analysis in `high_recall` or `balanced` mode.
4. Show risk score, alert timeline, explanations, and blurred face count.
5. Select a non-fight video and show the difference in risk behavior.
6. Open `data/real_100_threshold_sweep.png` and explain the precision/recall/FAR trade-off.
7. Open `data/report_summary.md` for the final experimental summary.
