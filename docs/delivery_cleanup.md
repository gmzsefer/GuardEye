# Delivery Cleanup Notes

For final submission, do not include unnecessary generated or environment folders unless the advisor specifically asks for a runnable local environment.

Recommended to include:

- `app.py`
- `main.py`
- `evaluate.py`
- `generate_report_summary.py`
- `prepare_weapon_yolo_dataset.py`
- `modules/`
- `utils/`
- `data/labels_real_100.csv`
- `data/real_100_evaluation_results.csv`
- `data/real_100_threshold_sweep.csv`
- `data/real_100_risk_distribution.png`
- `data/real_100_threshold_sweep.png`
- `data/report_summary.md`
- `data/weapon_subset/weapon_yolo_results.csv`
- `README.md`
- `requirements.txt`
- `yolov8n.pt`

Recommended to exclude from a clean code submission:

- `venv/`
- `venv311/`
- `__pycache__/`
- `.DS_Store`
- temporary CSV files in the project root
- very large raw dataset files unless explicitly required

If video samples are required for demo, include a small subset only, for example:

- 3 fight videos
- 3 non-fight videos

The full 100-video subset can be kept locally for evaluation and screenshots.
