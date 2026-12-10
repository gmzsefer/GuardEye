from ultralytics import YOLO
import cv2
from pathlib import Path

# COCO tabanlı YOLOv8n silah sınıflarını doğrudan kapsamaz. Bu nedenle
# mevcut modelin görebildiği tehlikeli/süpheli nesneler risk ağırlığıyla tutulur.
OBJECT_RISK_WEIGHTS = {
    # Kesici/delici aletler
    "knife": 1.0,
    "dagger": 1.0,
    "blade": 1.0,
    "sword": 1.0,
    "machete": 1.0,
    "cleaver": 0.9,
    "scissors": 0.7,
    # Künt silahlar / dövme aletleri
    "baseball bat": 0.6,
    "hammer": 0.5,
    "crowbar": 0.6,
    "stick": 0.4,
    "club": 0.5,
    "wrench": 0.4,
    "axe": 0.8,
    "hatchet": 0.8,
    # Diğer tehlikeli nesneler
    "chain": 0.4,
    "bottle": 0.3,
}

# Özel eğitilmiş weapon model kullanılırsa bu sınıflar da otomatik risk üretir.
CUSTOM_WEAPON_LABELS = {
    "gun": 1.0,
    "pistol": 1.0,
    "rifle": 1.0,
    "shotgun": 1.0,
    "handgun": 1.0,
    "heavyweapon": 1.0,
    "weapon": 1.0,
    "knife_weapon": 1.0,
    "knife_deploy": 1.0,
    "long guns": 1.0,
    "guns": 1.0,
    "guns perspective": 1.0,
    "heavy gun": 1.0,
    "pistols": 1.0,
}

OBJECT_RISK_WEIGHTS.update(CUSTOM_WEAPON_LABELS)

class ObjectDetector:
    def __init__(self):
        weapon_model_path = Path(__file__).resolve().parents[1] / "models" / "weapon_yolov8n.pt"
        base_model_path   = Path(__file__).resolve().parents[1] / "yolov8n.pt"

        # YOLOv8s varsa onu kullan (daha iyi), yoksa nano
        yolov8s_path = Path(__file__).resolve().parents[1] / "yolov8s.pt"
        base_model_path = yolov8s_path if yolov8s_path.exists() else base_model_path
        self.model = YOLO(str(base_model_path))
        print(f"[ObjectDetector] Base model: {base_model_path.name}")
        self._weapon_model_active = False

        # Weapon model → sadece silah tespiti (ikinci model)
        self._weapon_model = None
        if weapon_model_path.exists():
            self._weapon_model = YOLO(str(weapon_model_path))
            self._weapon_model_active = True
            print("[ObjectDetector] Base YOLOv8n + Fine-tuned weapon modeli yüklendi ✓")
        else:
            print("[ObjectDetector] Base YOLOv8n yüklendi")

    def detect(self, frame):
        detections = []

        # Base model: kişi + genel nesne tespiti
        for result in self.model(frame, verbose=False):
            for box in result.boxes:
                label = self.model.names[int(box.cls)]
                confidence = float(box.conf)
                coords = box.xyxy[0].tolist()
                risk = OBJECT_RISK_WEIGHTS.get(label.lower(), 0.0)
                detections.append({
                    "label": label,
                    "confidence": confidence,
                    "bbox": coords,
                    "risk_weight": risk,
                    "is_dangerous": risk > 0
                })

        # Weapon model: sadece silah tespiti
        if self._weapon_model is not None:
            for result in self._weapon_model(frame, verbose=False):
                for box in result.boxes:
                    label = self._weapon_model.names[int(box.cls)]
                    confidence = float(box.conf)
                    if confidence < 0.4:
                        continue
                    coords = box.xyxy[0].tolist()
                    detections.append({
                        "label": "weapon",
                        "confidence": confidence,
                        "bbox": coords,
                        "risk_weight": 1.0,
                        "is_dangerous": True
                    })

        return detections
    
    def draw_detections(self, frame, detections):
        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det["bbox"]]
            color = (0, 0, 255) if det["is_dangerous"] else (0, 255, 0)
            label = f'{det["label"]} {det["confidence"]:.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame
