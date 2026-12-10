"""
GuardEye — Dataset Download & Preparation Script

Desteklenen veri setleri:
  1. RWF-2000       — Gerçek güvenlik kamerası kavga/normal videolar (2000 video, ~4 GB)
  2. UCF-Crime      — 13 suç kategorisi + normal video (1900 video, ~7 GB)
  3. fight-detection-surv — Kaggle hafif kavga veri seti (seymanurakti, ~500 MB)

Kullanım:
  python scripts/download_datasets.py --dataset rwf2000
  python scripts/download_datasets.py --dataset ucfcrime
  python scripts/download_datasets.py --dataset fight_surv
  python scripts/download_datasets.py --all

Gereksinim:
  pip install kaggle
  Kaggle API anahtarı: ~/.kaggle/kaggle.json
  (kaggle.com → Account → Create New API Token)
"""

import argparse
import csv
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
VIDEO_DIR = DATA_DIR / "videos"
LABELS_PATH = DATA_DIR / "labels_master.csv"


DATASETS = {
    "rwf2000": {
        "kaggle_id": "vulamnguyen/rwf2000",
        "zip_name": "rwf2000.zip",
        "extract_to": VIDEO_DIR / "rwf2000",
        "description": "RWF-2000: 1000 fight + 1000 normal surveillance videos",
        "fight_glob": "fight/**/*.avi",
        "normal_glob": "NonFight/**/*.avi",
        "fight_label": "fight",
        "normal_label": "normal",
    },
    "ucfcrime": {
        "kaggle_id": "odins0n/ucf-crime-dataset",
        "zip_name": "ucfcrime.zip",
        "extract_to": VIDEO_DIR / "ucfcrime",
        "description": "UCF-Crime: 13 anomaly classes + normal videos",
        "fight_glob": "Fighting/**/*.mp4",
        "normal_glob": "Normal_Videos_for_Event_Recognition/**/*.mp4",
        "fight_label": "fight",
        "normal_label": "normal",
    },
    "fight_surv": {
        "kaggle_id": "seymanurakti/fight-detection-surv-dataset",
        "zip_name": "fight_surv.zip",
        "extract_to": VIDEO_DIR / "fight_surv",
        "description": "Fight Detection Surveillance Dataset (lightweight)",
        "fight_glob": "fi/**/*.mp4",
        "normal_glob": "nofi/**/*.mp4",
        "fight_label": "fight",
        "normal_label": "normal",
    },
}


def check_kaggle():
    try:
        result = subprocess.run(["kaggle", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            return True
    except FileNotFoundError:
        pass
    print("[ERROR] kaggle CLI bulunamadı. Kurmak için:")
    print("  pip install kaggle")
    print("  Sonra kaggle.com → Account → Create New API Token → ~/.kaggle/kaggle.json")
    return False


def download_dataset(key: str):
    cfg = DATASETS[key]
    extract_to: Path = cfg["extract_to"]
    extract_to.mkdir(parents=True, exist_ok=True)

    zip_path = extract_to / cfg["zip_name"]

    print(f"\n[{key}] {cfg['description']}")

    if not any(extract_to.iterdir()):
        print(f"  İndiriliyor: {cfg['kaggle_id']} ...")
        cmd = [
            "kaggle", "datasets", "download",
            "-d", cfg["kaggle_id"],
            "-p", str(extract_to),
            "--unzip",
        ]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"  [HATA] İndirme başarısız: {cfg['kaggle_id']}")
            return []
    else:
        print(f"  Zaten mevcut: {extract_to}")

    return _collect_labels(key, extract_to)


def _collect_labels(key: str, base: Path):
    cfg = DATASETS[key]
    rows = []

    for pattern, label in [
        (cfg["fight_glob"], cfg["fight_label"]),
        (cfg["normal_glob"], cfg["normal_label"]),
    ]:
        found = sorted(base.glob(pattern))
        if not found:
            # Try case-insensitive fallback
            found = sorted(base.rglob("*.mp4")) + sorted(base.rglob("*.avi"))
            found = [f for f in found if label in str(f).lower()]

        for video_path in found:
            rows.append({
                "video": str(video_path.relative_to(DATA_DIR)),
                "label": label,
                "source": key,
            })

    print(f"  {len([r for r in rows if r['label']=='fight'])} fight, "
          f"{len([r for r in rows if r['label']=='normal'])} normal video bulundu.")
    return rows


def write_labels(all_rows: list[dict]):
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["video", "label", "source"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nEtiket dosyası yazıldı: {LABELS_PATH}")
    print(f"Toplam: {len(all_rows)} video")
    fight_count = sum(1 for r in all_rows if r["label"] == "fight")
    normal_count = sum(1 for r in all_rows if r["label"] == "normal")
    print(f"  fight:  {fight_count}")
    print(f"  normal: {normal_count}")


def main():
    parser = argparse.ArgumentParser(description="GuardEye dataset downloader")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), help="Tek veri seti")
    parser.add_argument("--all", action="store_true", help="Tüm veri setlerini indir")
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="İndirmeden sadece mevcut dosyaları etiketle",
    )
    args = parser.parse_args()

    if not args.dataset and not args.all and not args.list_only:
        parser.print_help()
        sys.exit(0)

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    if args.list_only:
        for key in DATASETS:
            cfg = DATASETS[key]
            if cfg["extract_to"].exists():
                all_rows.extend(_collect_labels(key, cfg["extract_to"]))
        write_labels(all_rows)
        return

    if not check_kaggle():
        sys.exit(1)

    targets = list(DATASETS.keys()) if args.all else [args.dataset]
    for key in targets:
        rows = download_dataset(key)
        all_rows.extend(rows)

    if all_rows:
        write_labels(all_rows)


if __name__ == "__main__":
    main()
