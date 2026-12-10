"""
GuardEye — Weapon Detector Fine-tuning
Dataset: simuletic/cctv-weapon-dataset
Model: YOLOv8n fine-tuned for weapon detection
Output: models/weapon_yolov8n.pt
"""
import csv
import shutil
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR  = ROOT / "data" / "weapon_training" / "Dataset"
YOLO_DIR  = ROOT / "data" / "weapon_yolo_ft"
MODEL_OUT = ROOT / "models" / "weapon_yolov8n.pt"


def prepare_yolo_dataset():
    """Convert CSV annotations to YOLO format."""
    images_dir = DATA_DIR / "images"
    ann_file   = DATA_DIR / "annotation_sample.csv"

    if not ann_file.exists():
        # Try alternate path
        for f in DATA_DIR.rglob("*.csv"):
            ann_file = f
            break

    print(f"Annotation: {ann_file}")
    print(f"Images: {images_dir}")

    # Read annotations
    annotations = {}
    with open(ann_file) as f:
        for row in csv.DictReader(f):
            img  = row.get("image_name", "").strip()
            lbl  = row.get("label_name", "").strip().lower()
            if lbl != "weapon":
                continue
            x, y, w, h = (float(row["bbox_x"]), float(row["bbox_y"]),
                          float(row["bbox_width"]), float(row["bbox_height"]))
            iw, ih = float(row["image_width"]), float(row["image_height"])
            # Convert to YOLO format (cx, cy, w, h normalized)
            cx = (x + w/2) / iw
            cy = (y + h/2) / ih
            nw = w / iw
            nh = h / ih
            if img not in annotations:
                annotations[img] = []
            annotations[img].append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    print(f"Weapon annotated images: {len(annotations)}")

    # Create YOLO directory structure
    for split in ["train", "val"]:
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Split 80/20
    img_list = sorted(annotations.keys())
    split_idx = int(len(img_list) * 0.8)
    splits = {"train": img_list[:split_idx], "val": img_list[split_idx:]}

    for split, imgs in splits.items():
        for img_name in imgs:
            src = images_dir / img_name
            if not src.exists():
                continue
            # Copy image
            dst_img = YOLO_DIR / "images" / split / img_name
            shutil.copy2(src, dst_img)
            # Write label
            stem = Path(img_name).stem
            label_path = YOLO_DIR / "labels" / split / f"{stem}.txt"
            with open(label_path, "w") as f:
                f.write("\n".join(annotations[img_name]))

    # data.yaml
    yaml_content = {
        "path": str(YOLO_DIR),
        "train": "images/train",
        "val":   "images/val",
        "nc": 1,
        "names": ["weapon"]
    }
    with open(YOLO_DIR / "data.yaml", "w") as f:
        yaml.dump(yaml_content, f)

    print(f"Train: {len(splits['train'])} | Val: {len(splits['val'])}")
    return YOLO_DIR / "data.yaml"


def train():
    from ultralytics import YOLO

    yaml_path = prepare_yolo_dataset()

    print("\nYOLOv8n fine-tuning başlıyor...")
    model = YOLO(str(ROOT / "yolov8n.pt"))

    results = model.train(
        data=str(yaml_path),
        epochs=30,
        imgsz=640,
        batch=8,
        patience=10,
        device="cpu",
        project=str(ROOT / "models"),
        name="weapon_ft",
        exist_ok=True,
        verbose=False,
        plots=True,
    )

    # Copy best model
    best = ROOT / "models" / "weapon_ft" / "weights" / "best.pt"
    if best.exists():
        shutil.copy2(best, MODEL_OUT)
        print(f"\nModel kaydedildi: {MODEL_OUT}")
    else:
        print("best.pt bulunamadı, last.pt deneniyor...")
        last = ROOT / "models" / "weapon_ft" / "weights" / "last.pt"
        if last.exists():
            shutil.copy2(last, MODEL_OUT)
            print(f"Model kaydedildi: {MODEL_OUT}")

    return results


if __name__ == "__main__":
    train()
