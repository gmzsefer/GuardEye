import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


WEAPON_NAMES = {
    # Ateşli silahlar
    "weapons", "guns", "gun", "guns perspective", "heavy gun",
    "long guns", "pistol", "rifle", "shotgun", "handgun",
    "heavyweapon", "pistols", "weapon",
    # Kesici/delici aletler
    "knife", "knife_deploy", "knife_weapon",
    "dagger", "blade", "sword", "machete", "cleaver", "scissors",
    # Künt silahlar
    "baseball bat", "hammer", "crowbar", "axe", "hatchet", "club",
}


def get_category_names(table):
    meta = json.loads(table.schema.metadata[b"huggingface"])
    return meta["info"]["features"]["objects"]["feature"]["category"]["names"]


def convert_bbox_to_yolo(bbox, width, height):
    x, y, w, h = bbox
    cx = (x + w / 2) / width
    cy = (y + h / 2) / height
    return cx, cy, w / width, h / height


def main():
    parser = argparse.ArgumentParser(description="Prepare a YOLO-format weapon mini dataset.")
    parser.add_argument("--parquet", default="data/raw/weapon_test.parquet")
    parser.add_argument("--output", default="data/weapon_yolo")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    table = pq.read_table(args.parquet)
    category_names = get_category_names(table)
    output = Path(args.output)
    image_dir = output / "images" / "val"
    label_dir = output / "labels" / "val"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    exported = 0
    for row in table.to_pylist():
        if exported >= args.limit:
            break

        objects = row.get("objects") or {}
        categories = objects.get("category") or []
        bboxes = objects.get("bbox") or []
        weapon_boxes = []

        for bbox, category in zip(bboxes, categories):
            name = category_names[int(category)].lower()
            if name in WEAPON_NAMES:
                weapon_boxes.append(bbox)

        if not weapon_boxes:
            continue

        image_path = image_dir / f"weapon_{exported:04d}.jpg"
        label_path = label_dir / f"weapon_{exported:04d}.txt"
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(image_path)

        lines = []
        for bbox in weapon_boxes:
            cx, cy, bw, bh = convert_bbox_to_yolo(bbox, row["width"], row["height"])
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        label_path.write_text("\n".join(lines), encoding="utf-8")
        exported += 1

    (output / "data.yaml").write_text(
        "path: .\n"
        "train: images/val\n"
        "val: images/val\n"
        "names:\n"
        "  0: weapon\n",
        encoding="utf-8",
    )
    print(f"Exported {exported} labeled weapon images to {output}")


if __name__ == "__main__":
    main()
