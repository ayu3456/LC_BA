#!/usr/bin/env python3
"""
Camera Calibration Script
==========================
Calibrates a camera using a checkerboard pattern and saves the
calibration parameters to a YAML file compatible with this project.

Usage:
    python scripts/calibrate_camera.py --device 0 --rows 9 --cols 6 --size 25
    python scripts/calibrate_camera.py --images /path/to/calib_images/

Arguments:
    --device  : Webcam device index (default: 0)
    --rows    : Number of inner corners per row (default: 9)
    --cols    : Number of inner corners per column (default: 6)
    --size    : Square size in mm (default: 25)
    --images  : Directory of pre-captured calibration images (optional)
    --output  : Output YAML file path (default: configs/camera_calib.yaml)
    --n       : Number of images to capture (default: 20)
"""

import argparse
import cv2
import numpy as np
import yaml
import os
import sys
import glob
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("calibrate")


def capture_calibration_images(device: int, rows: int, cols: int,
                                n_images: int, save_dir: str) -> list:
    """Capture calibration images from webcam interactively."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        logger.error(f"Cannot open camera {device}")
        sys.exit(1)

    pattern = (rows, cols)
    captured = []
    logger.info(f"Press SPACE to capture, Q to quit. Need {n_images} images.")

    while len(captured) < n_images:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern, None)

        display = frame.copy()
        if found:
            cv2.drawChessboardCorners(display, pattern, corners, found)
            cv2.putText(display, "FOUND - Press SPACE to capture",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(display, "Searching for checkerboard...",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(display, f"Captured: {len(captured)}/{n_images}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.imshow("Calibration", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found:
            path = os.path.join(save_dir, f"calib_{len(captured):03d}.png")
            cv2.imwrite(path, frame)
            captured.append(path)
            logger.info(f"Captured {len(captured)}/{n_images}: {path}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return captured


def calibrate(image_paths: list, rows: int, cols: int,
              square_size_mm: float) -> dict:
    """Run OpenCV camera calibration on a set of images."""
    pattern = (rows, cols)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # 3D object points
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:rows, 0:cols].T.reshape(-1, 2)
    objp *= square_size_mm

    obj_points = []
    img_points = []
    img_size = None

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            logger.warning(f"Cannot read: {path}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = gray.shape[::-1]

        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners2)
            logger.info(f"  ✓ {path}")
        else:
            logger.warning(f"  ✗ Checkerboard not found: {path}")

    if len(obj_points) < 5:
        logger.error(f"Need at least 5 valid images, got {len(obj_points)}.")
        sys.exit(1)

    logger.info(f"Calibrating with {len(obj_points)} images …")
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    # Reprojection error
    total_error = 0
    for i in range(len(obj_points)):
        proj, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], K, dist)
        error = cv2.norm(img_points[i], proj, cv2.NORM_L2) / len(proj)
        total_error += error
    mean_error = total_error / len(obj_points)

    logger.info(f"Calibration complete. RMS reprojection error: {mean_error:.4f} px")

    return {
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "k1": float(dist[0, 0]),
        "k2": float(dist[0, 1]),
        "p1": float(dist[0, 2]),
        "p2": float(dist[0, 3]),
        "rms_error": float(mean_error),
        "image_width": img_size[0],
        "image_height": img_size[1],
    }


def save_calibration(calib: dict, output_path: str):
    """Save calibration parameters to YAML."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump({"camera": {"calibration": calib}}, f, default_flow_style=False)
    logger.info(f"Calibration saved to: {output_path}")
    logger.info(f"  fx={calib['fx']:.3f}  fy={calib['fy']:.3f}")
    logger.info(f"  cx={calib['cx']:.3f}  cy={calib['cy']:.3f}")
    logger.info(f"  k1={calib['k1']:.6f}  k2={calib['k2']:.6f}")
    logger.info(f"  p1={calib['p1']:.6f}  p2={calib['p2']:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Camera Calibration Tool")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=9,
                        help="Inner corners per row")
    parser.add_argument("--cols", type=int, default=6,
                        help="Inner corners per column")
    parser.add_argument("--size", type=float, default=25.0,
                        help="Square size in mm")
    parser.add_argument("--images", type=str, default=None,
                        help="Directory of pre-captured images")
    parser.add_argument("--output", type=str,
                        default="configs/camera_calib.yaml")
    parser.add_argument("--n", type=int, default=20,
                        help="Number of images to capture")
    args = parser.parse_args()

    if args.images:
        patterns = ["*.png", "*.jpg", "*.jpeg", "*.bmp"]
        image_paths = []
        for p in patterns:
            image_paths.extend(glob.glob(os.path.join(args.images, p)))
        image_paths.sort()
        logger.info(f"Found {len(image_paths)} images in {args.images}")
    else:
        save_dir = "output/calibration_images"
        image_paths = capture_calibration_images(
            args.device, args.rows, args.cols, args.n, save_dir
        )

    calib = calibrate(image_paths, args.rows, args.cols, args.size)
    save_calibration(calib, args.output)


if __name__ == "__main__":
    main()
