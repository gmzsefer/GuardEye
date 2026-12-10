# GuardEye Evaluation Summary

## Real Fight/Non-Fight Video Evaluation
- Total videos: 100
- Fight videos: 50
- Non-fight videos: 50
- Average maximum risk score for fight videos: 0.111
- Average maximum risk score for non-fight videos: 0.087
- Best F1 threshold: 0.09 (F1=0.710, Precision=0.595, Recall=0.880)
- Lowest-FAR threshold: 0.15 (FAR=0.020, Precision=0.833, Recall=0.100)

## Privacy / Face Processing
- Total blurred face regions: 197
- Videos with at least one blurred face: 54

## Audio Cue Analysis
- Average audio score: 0.159
- Loud event count: 0

## Weapon Detection Mini-Test
- Weapon images tested with base YOLOv8n: 50
- Images with risky weapon detections: 0
- Interpretation: a custom/fine-tuned weapon model is required for reliable weapon detection.
