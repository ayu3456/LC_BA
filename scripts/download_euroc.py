#!/usr/bin/env python3
"""
EuRoC Dataset Downloader & Loader Demo
========================================
Downloads a small EuRoC MAV dataset sequence and demonstrates
the dataset loader.

Usage:
    python scripts/download_euroc.py --sequence MH_01_easy --dest data/euroc
    python scripts/download_euroc.py --list

Available sequences:
    MH_01_easy, MH_02_easy, MH_03_medium, MH_04_difficult, MH_05_difficult
    V1_01_easy, V1_02_medium, V1_03_difficult
    V2_01_easy, V2_02_medium, V2_03_difficult
"""

import argparse
import os
import sys
import urllib.request
import zipfile
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("euroc_downloader")

# EuRoC dataset URLs (ASL ETH Zurich)
EUROC_URLS = {
    "MH_01_easy": "http://rpg.ifi.uzh.ch/docs/IJRR17_Burri/datasets/MH_01_easy.zip",
    "MH_02_easy": "http://rpg.ifi.uzh.ch/docs/IJRR17_Burri/datasets/MH_02_easy.zip",
    "MH_03_medium": "http://rpg.ifi.uzh.ch/docs/IJRR17_Burri/datasets/MH_03_medium.zip",
    "V1_01_easy": "http://rpg.ifi.uzh.ch/docs/IJRR17_Burri/datasets/V1_01_easy.zip",
    "V1_02_medium": "http://rpg.ifi.uzh.ch/docs/IJRR17_Burri/datasets/V1_02_medium.zip",
    "V2_01_easy": "http://rpg.ifi.uzh.ch/docs/IJRR17_Burri/datasets/V2_01_easy.zip",
}


def list_sequences():
    print("\nAvailable EuRoC sequences:")
    for name in EUROC_URLS:
        print(f"  {name}")
    print()


def download_sequence(name: str, dest: str):
    if name not in EUROC_URLS:
        logger.error(f"Unknown sequence: {name}. Use --list to see available sequences.")
        sys.exit(1)

    url = EUROC_URLS[name]
    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)

    zip_path = dest_path / f"{name}.zip"
    extract_path = dest_path / name

    if extract_path.exists():
        logger.info(f"Sequence already exists: {extract_path}")
        return str(extract_path)

    logger.info(f"Downloading {name} from {url} …")
    logger.info("This may take several minutes depending on your connection.")

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb = downloaded / 1e6
            total_mb = total_size / 1e6
            print(f"\r  {pct:.1f}% ({mb:.1f}/{total_mb:.1f} MB)", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, str(zip_path), reporthook=progress)
        print()
        logger.info(f"Downloaded: {zip_path}")
    except Exception as e:
        logger.error(f"Download failed: {e}")
        sys.exit(1)

    logger.info(f"Extracting to {extract_path} …")
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(dest_path))

    os.remove(str(zip_path))
    logger.info(f"Dataset ready at: {extract_path}")
    return str(extract_path)


def demo_loader(dataset_path: str):
    """Demonstrate the EuRoC dataset loader."""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from camera.camera_interface import EuRoCCamera

    cam = EuRoCCamera(dataset_path)
    if not cam.open():
        logger.error("Failed to open dataset.")
        return

    logger.info(f"Dataset: {len(cam)} frames, {cam.fps:.1f} fps, "
                f"{cam.width}×{cam.height}")

    import cv2
    for i, (frame, ts) in enumerate(cam):
        cv2.putText(frame, f"EuRoC Frame {i} | t={ts:.3f}s",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("EuRoC Dataset", frame)
        if cv2.waitKey(33) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
    cam.release()


def main():
    parser = argparse.ArgumentParser(description="EuRoC Dataset Tool")
    parser.add_argument("--sequence", type=str, default="MH_01_easy")
    parser.add_argument("--dest", type=str, default="data/euroc")
    parser.add_argument("--list", action="store_true",
                        help="List available sequences")
    parser.add_argument("--demo", action="store_true",
                        help="Run demo loader after download")
    args = parser.parse_args()

    if args.list:
        list_sequences()
        return

    path = download_sequence(args.sequence, args.dest)

    if args.demo:
        demo_loader(path)


if __name__ == "__main__":
    main()
