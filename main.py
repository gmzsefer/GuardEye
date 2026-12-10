import cv2
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "venv311/lib/python3.11/site-packages"))

from utils.video_utils import GuardEyeAnalyzer


def main(source=0, operating_mode="balanced", environment="general"):
    print("GuardEye başlatılıyor...")
    analyzer = GuardEyeAnalyzer(
        enable_sound=False,
        operating_mode=operating_mode,
        environment=environment,
    )
    print("Tüm modüller hazır!")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Hata: Video kaynağı açılamadı: {source}")
        return

    print("Analiz başladı. Çıkmak için 'q' bas.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Video bitti.")
            break

        result = analyzer.process_frame(frame)
        output_frame = result.get("frame", frame)

        alert = result.get("alert_triggered", False)
        if alert:
            level = result["score_result"]["level"]
            score = result["score_result"]["smoothed_score"]
            print(f"[ALERT] {level} - Score: {score:.3f}")
            for reason in result.get("explanations", []):
                print(f"  {reason}")

        cv2.imshow("GuardEye", output_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    history = analyzer.alert.get_alert_history()
    print(f"\nToplam {len(history)} alert üretildi.")
    for h in history:
        print(f"  {h['timestamp']} - {h['level']} - Score: {h['score']:.3f}")


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    mode   = sys.argv[2] if len(sys.argv) > 2 else "balanced"
    env    = sys.argv[3] if len(sys.argv) > 3 else "general"

    # int'e çevir (webcam index ise)
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    main(source, mode, env)
