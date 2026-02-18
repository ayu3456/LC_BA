"""
Obstacle Detection Module
==========================
Detects obstacles in camera frames using two strategies:

  1. OpenCV-based (classical):
       - Background subtraction / frame differencing
       - Contour detection
       - Danger-zone classification

  2. YOLO-based (deep learning, optional):
       - Uses Ultralytics YOLOv8 if available
       - Falls back to OpenCV if YOLO not installed

Output:
    List of Detection objects with bounding boxes, labels, and danger flags.

Usage:
    detector = ObstacleDetector(config)
    detections = detector.detect(frame)
    annotated = detector.draw(frame, detections)
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single detected obstacle."""
    x: int
    y: int
    w: int
    h: int
    label: str = "obstacle"
    confidence: float = 1.0
    is_danger: bool = False

    @property
    def center(self) -> Tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """(x, y, w, h)"""
        return self.x, self.y, self.w, self.h


# ══════════════════════════════════════════════════════════════════════════════
#  OpenCV Detector
# ══════════════════════════════════════════════════════════════════════════════

class OpenCVDetector:
    """
    Classical obstacle detection using background subtraction and contours.

    Works well for detecting moving objects and foreground changes.
    For static obstacle detection, uses edge-based methods.
    """

    def __init__(self, config: dict):
        self.min_area = config.get("opencv_min_area", 500)
        self.blur_kernel = config.get("opencv_blur_kernel", 21)
        self.danger_zone_ratio = config.get("danger_zone_ratio", 0.4)

        # Background subtractor (MOG2 is robust to gradual lighting changes)
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=50, detectShadows=False
        )
        self._prev_gray: Optional[np.ndarray] = None
        self._frame_count = 0

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect obstacles in a BGR frame.

        Returns:
            List of Detection objects.
        """
        h, w = frame.shape[:2]
        danger_y = int(h * (1.0 - self.danger_zone_ratio))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)

        # ── Background subtraction ───────────────────────────────────────
        fg_mask = self._bg_subtractor.apply(blurred)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel, iterations=2)

        # ── Edge-based static obstacle detection ────────────────────────
        edges = cv2.Canny(blurred, 50, 150)
        combined = cv2.bitwise_or(fg_mask, edges)

        # ── Contour extraction ──────────────────────────────────────────
        contours, _ = cv2.findContours(
            combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections: List[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            is_danger = (y + bh) > danger_y
            detections.append(Detection(
                x=x, y=y, w=bw, h=bh,
                label="obstacle",
                confidence=min(1.0, area / 5000.0),
                is_danger=is_danger,
            ))

        self._frame_count += 1
        return detections

    def get_danger_density(
        self, frame: np.ndarray, detections: List[Detection]
    ) -> Tuple[float, float, float]:
        """
        Compute obstacle density in left / center / right thirds of the frame.

        Returns:
            (left_density, center_density, right_density) in [0, 1].
        """
        h, w = frame.shape[:2]
        third = w // 3
        left = center = right = 0.0

        for d in detections:
            if not d.is_danger:
                continue
            cx = d.center[0]
            norm_area = d.area / (w * h)
            if cx < third:
                left += norm_area
            elif cx < 2 * third:
                center += norm_area
            else:
                right += norm_area

        return min(left, 1.0), min(center, 1.0), min(right, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  YOLO Detector (optional)
# ══════════════════════════════════════════════════════════════════════════════

class YOLODetector:
    """
    Deep-learning obstacle detection using Ultralytics YOLOv8.

    Requires:  pip install ultralytics
    Falls back to OpenCV detector if ultralytics is not installed.
    """

    # COCO classes considered obstacles for navigation
    OBSTACLE_CLASSES = {
        "person", "bicycle", "car", "motorcycle", "bus", "truck",
        "chair", "couch", "potted plant", "bed", "dining table",
        "toilet", "tv", "laptop", "bottle", "cup", "book",
        "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
        "dog", "cat", "horse", "cow", "elephant", "bear", "zebra",
        "wall", "door", "stairs",
    }

    def __init__(self, config: dict):
        self.model_path = config.get("yolo_model", "yolov8n.pt")
        self.conf_threshold = config.get("yolo_conf_threshold", 0.5)
        self.nms_threshold = config.get("yolo_nms_threshold", 0.4)
        self.danger_zone_ratio = config.get("danger_zone_ratio", 0.4)
        self._model = None
        self._available = False
        self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            self._available = True
            logger.info(f"YOLO model loaded: {self.model_path}")
        except ImportError:
            logger.warning(
                "Ultralytics not installed. Install with: pip install ultralytics. "
                "Falling back to OpenCV detector."
            )
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if not self._available or self._model is None:
            return []

        h, w = frame.shape[:2]
        danger_y = int(h * (1.0 - self.danger_zone_ratio))

        results = self._model(frame, conf=self.conf_threshold, verbose=False)
        detections: List[Detection] = []

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = self._model.names.get(cls_id, "object")

                bx, by = x1, y1
                bw, bh = x2 - x1, y2 - y1
                is_danger = (by + bh) > danger_y

                detections.append(Detection(
                    x=bx, y=by, w=bw, h=bh,
                    label=label,
                    confidence=conf,
                    is_danger=is_danger,
                ))

        return detections

    @property
    def is_available(self) -> bool:
        return self._available


# ══════════════════════════════════════════════════════════════════════════════
#  Unified Obstacle Detector
# ══════════════════════════════════════════════════════════════════════════════

class ObstacleDetector:
    """
    Unified obstacle detector that selects the best available backend.

    Priority:
      1. YOLO (if 'method' == 'yolo' and ultralytics installed)
      2. OpenCV (always available)
    """

    def __init__(self, config: dict):
        det_cfg = config.get("detection", {})
        self._enabled = det_cfg.get("enabled", True)
        method = det_cfg.get("method", "opencv").lower()

        self._opencv_detector = OpenCVDetector(det_cfg)
        self._yolo_detector: Optional[YOLODetector] = None

        if method == "yolo":
            self._yolo_detector = YOLODetector(det_cfg)
            if not self._yolo_detector.is_available:
                logger.warning("YOLO unavailable, using OpenCV detector.")
                self._yolo_detector = None

        self._use_yolo = self._yolo_detector is not None
        logger.info(f"Obstacle detector: {'YOLO' if self._use_yolo else 'OpenCV'}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect obstacles in a BGR frame.

        Returns:
            List of Detection objects (empty if detection disabled).
        """
        if not self._enabled:
            return []

        if self._use_yolo and self._yolo_detector:
            detections = self._yolo_detector.detect(frame)
            if not detections:
                # Fallback to OpenCV if YOLO finds nothing
                detections = self._opencv_detector.detect(frame)
        else:
            detections = self._opencv_detector.detect(frame)

        return detections

    def get_danger_density(
        self, frame: np.ndarray, detections: List[Detection]
    ) -> Tuple[float, float, float]:
        """Return (left, center, right) obstacle density in [0, 1]."""
        return self._opencv_detector.get_danger_density(frame, detections)

    def draw(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        show_density: bool = True,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on a copy of the frame.

        Args:
            frame:        BGR image.
            detections:   List of Detection objects.
            show_density: Whether to draw the danger-zone overlay.

        Returns:
            Annotated BGR image.
        """
        out = frame.copy()
        h, w = out.shape[:2]

        # Danger zone line
        danger_y = int(h * (1.0 - self._opencv_detector.danger_zone_ratio))
        cv2.line(out, (0, danger_y), (w, danger_y), (0, 165, 255), 1)
        cv2.putText(out, "DANGER ZONE", (5, danger_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)

        for d in detections:
            color = (0, 0, 255) if d.is_danger else (0, 255, 0)
            cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), color, 2)
            label_text = f"{d.label} {d.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (d.x, d.y - th - 6), (d.x + tw + 4, d.y), color, -1)
            cv2.putText(out, label_text, (d.x + 2, d.y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        if show_density and detections:
            left, center, right = self.get_danger_density(frame, detections)
            bar_h = 8
            bar_y = h - 20
            third = w // 3
            for i, (density, label) in enumerate(
                [(left, "L"), (center, "C"), (right, "R")]
            ):
                bx = i * third
                bar_w = int(third * density)
                cv2.rectangle(out, (bx, bar_y), (bx + bar_w, bar_y + bar_h),
                              (0, 0, 255), -1)
                cv2.rectangle(out, (bx, bar_y), (bx + third, bar_y + bar_h),
                              (100, 100, 100), 1)
                cv2.putText(out, label, (bx + 2, bar_y + bar_h - 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        return out
