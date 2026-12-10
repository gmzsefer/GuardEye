import csv
from pathlib import Path


DATA_DIR = Path("data")


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    rows = read_rows(DATA_DIR / "real_100_evaluation_results.csv")
    sweep = read_rows(DATA_DIR / "real_100_threshold_sweep.csv")
    weapon = read_rows(DATA_DIR / "weapon_subset" / "weapon_yolo_results.csv")

    fight = [row for row in rows if row["video"].startswith("fight_")]
    normal = [row for row in rows if row["video"].startswith("normal_")]

    total_faces = sum(int(row["blurred_faces"]) for row in rows)
    videos_with_faces = sum(1 for row in rows if int(row["blurred_faces"]) > 0)
    avg_fight_risk = sum(float(row["maximum_risk_score"]) for row in fight) / len(fight)
    avg_normal_risk = sum(float(row["maximum_risk_score"]) for row in normal) / len(normal)
    weapon_risky = sum(1 for row in weapon if int(row["risky_detections"]) > 0)

    best_f1 = max(sweep, key=lambda row: float(row["f1"]))
    low_far = min(sweep, key=lambda row: (float(row["false_alarm_rate"]), -float(row["precision"])))

    lines = [
        "# GuardEye Evaluation Summary",
        "",
        "## Real Fight/Non-Fight Video Evaluation",
        f"- Total videos: {len(rows)}",
        f"- Fight videos: {len(fight)}",
        f"- Non-fight videos: {len(normal)}",
        f"- Average maximum risk score for fight videos: {avg_fight_risk:.3f}",
        f"- Average maximum risk score for non-fight videos: {avg_normal_risk:.3f}",
        f"- Best F1 threshold: {best_f1['threshold']} "
        f"(F1={float(best_f1['f1']):.3f}, Precision={float(best_f1['precision']):.3f}, "
        f"Recall={float(best_f1['recall']):.3f})",
        f"- Lowest-FAR threshold: {low_far['threshold']} "
        f"(FAR={float(low_far['false_alarm_rate']):.3f}, Precision={float(low_far['precision']):.3f}, "
        f"Recall={float(low_far['recall']):.3f})",
        "",
        "## Privacy / Face Processing",
        f"- Total blurred face regions: {total_faces}",
        f"- Videos with at least one blurred face: {videos_with_faces}",
        "",
        "## Audio Cue Analysis",
        f"- Average audio score: {sum(float(row['audio_score']) for row in rows) / len(rows):.3f}",
        f"- Loud event count: {sum(int(row['loud_event_count']) for row in rows)}",
        "",
        "## Weapon Detection Mini-Test",
        f"- Weapon images tested with base YOLOv8n: {len(weapon)}",
        f"- Images with risky weapon detections: {weapon_risky}",
        "- Interpretation: a custom/fine-tuned weapon model is required for reliable weapon detection.",
        "",
    ]

    output = DATA_DIR / "report_summary.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
