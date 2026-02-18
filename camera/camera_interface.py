"""
Camera Interface Module
========================
Unified interface for multiple camera/data sources:

  - Webcam (OpenCV VideoCapture)
  - Video file
  - EuRoC MAV dataset (image folder + timestamps CSV)
  - Synthetic test pattern (no hardware required)

All sources expose the same iterator API:

    cam = CameraInterface(config)
    cam.open()
    for frame, timestamp in cam:
        process(frame, timestamp)
    cam.release()

Thread-safe frame grabbing is supported via CameraThread.
"""

import cv2
import csv
import time
import logging
import threading
import queue
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Iterator, Tuple, List

import numpy as np

logger = logging.getLogger(__name__)

# Type alias
Frame = np.ndarray


# ══════════════════════════════════════════════════════════════════════════════
#  Abstract Base
# ══════════════════════════════════════════════════════════════════════════════

class BaseCamera(ABC):
    """Abstract camera source."""

    @abstractmethod
    def open(self) -> bool:
        """Open the camera/source. Returns True on success."""

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[Frame], float]:
        """
        Read the next frame.

        Returns:
            (success, frame_bgr, timestamp_seconds)
        """

    @abstractmethod
    def release(self):
        """Release resources."""

    @property
    @abstractmethod
    def width(self) -> int: ...

    @property
    @abstractmethod
    def height(self) -> int: ...

    @property
    @abstractmethod
    def fps(self) -> float: ...

    def __iter__(self) -> Iterator[Tuple[Frame, float]]:
        while True:
            ok, frame, ts = self.read()
            if not ok or frame is None:
                break
            yield frame, ts

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.release()


# ══════════════════════════════════════════════════════════════════════════════
#  Webcam Source
# ══════════════════════════════════════════════════════════════════════════════

class WebcamCamera(BaseCamera):
    """Live webcam via OpenCV VideoCapture."""

    def __init__(self, device_id: int = 0, width: int = 640,
                 height: int = 480, fps: int = 30):
        self._device_id = device_id
        self._width = width
        self._height = height
        self._fps = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._start_time = 0.0

    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self._device_id)
        if not self._cap.isOpened():
            logger.error(f"Cannot open webcam device {self._device_id}")
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)
        self._start_time = time.time()
        logger.info(f"Webcam {self._device_id} opened ({self._width}×{self._height} @ {self._fps}fps)")
        return True

    def read(self) -> Tuple[bool, Optional[Frame], float]:
        if self._cap is None or not self._cap.isOpened():
            return False, None, 0.0
        ret, frame = self._cap.read()
        ts = time.time() - self._start_time
        return ret, frame if ret else None, ts

    def release(self):
        if self._cap:
            self._cap.release()
            self._cap = None
        logger.info("Webcam released.")

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self._cap else self._width

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self._cap else self._height

    @property
    def fps(self) -> float:
        return self._fps


# ══════════════════════════════════════════════════════════════════════════════
#  Video File Source
# ══════════════════════════════════════════════════════════════════════════════

class VideoFileCamera(BaseCamera):
    """Read frames from a video file."""

    def __init__(self, path: str):
        self._path = path
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        if not Path(self._path).exists():
            logger.error(f"Video file not found: {self._path}")
            return False
        self._cap = cv2.VideoCapture(self._path)
        if not self._cap.isOpened():
            logger.error(f"Cannot open video file: {self._path}")
            return False
        logger.info(f"Video file opened: {self._path} "
                    f"({self.width}×{self.height} @ {self.fps:.1f}fps, "
                    f"{int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames)")
        return True

    def read(self) -> Tuple[bool, Optional[Frame], float]:
        if self._cap is None:
            return False, None, 0.0
        ret, frame = self._cap.read()
        if not ret:
            return False, None, 0.0
        # Use video timestamp (milliseconds → seconds)
        ts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        return True, frame, ts

    def release(self):
        if self._cap:
            self._cap.release()
            self._cap = None

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self._cap else 0

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self._cap else 0

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS) if self._cap else 30.0


# ══════════════════════════════════════════════════════════════════════════════
#  EuRoC Dataset Source
# ══════════════════════════════════════════════════════════════════════════════

class EuRoCCamera(BaseCamera):
    """
    Load images from an EuRoC MAV dataset.

    Expected directory layout:
        <dataset_path>/
            mav0/
                cam0/
                    data/           ← PNG images
                    data.csv        ← #timestamp [ns],filename
    """

    def __init__(self, dataset_path: str, cam_id: int = 0):
        self._root = Path(dataset_path)
        self._cam_id = cam_id
        self._entries: List[Tuple[float, Path]] = []
        self._index = 0
        self._sample_frame: Optional[Frame] = None

    def open(self) -> bool:
        cam_dir = self._root / "mav0" / f"cam{self._cam_id}"
        csv_path = cam_dir / "data.csv"
        data_dir = cam_dir / "data"

        if not csv_path.exists():
            logger.error(f"EuRoC CSV not found: {csv_path}")
            return False

        self._entries = []
        with open(csv_path, newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                ts_ns = int(row[0].strip())
                filename = row[1].strip() if len(row) > 1 else f"{ts_ns}.png"
                img_path = data_dir / filename
                if img_path.exists():
                    self._entries.append((ts_ns / 1e9, img_path))

        if not self._entries:
            logger.error(f"No images found in EuRoC dataset: {data_dir}")
            return False

        self._index = 0
        logger.info(f"EuRoC dataset loaded: {len(self._entries)} frames from {cam_dir}")
        return True

    def read(self) -> Tuple[bool, Optional[Frame], float]:
        if self._index >= len(self._entries):
            return False, None, 0.0
        ts, img_path = self._entries[self._index]
        frame = cv2.imread(str(img_path))
        if frame is None:
            logger.warning(f"Cannot read image: {img_path}")
            self._index += 1
            return False, None, ts
        if self._sample_frame is None:
            self._sample_frame = frame
        self._index += 1
        return True, frame, ts

    def release(self):
        self._entries = []

    @property
    def width(self) -> int:
        return self._sample_frame.shape[1] if self._sample_frame is not None else 752

    @property
    def height(self) -> int:
        return self._sample_frame.shape[0] if self._sample_frame is not None else 480

    @property
    def fps(self) -> float:
        if len(self._entries) < 2:
            return 20.0
        dt = self._entries[1][0] - self._entries[0][0]
        return 1.0 / dt if dt > 0 else 20.0

    def __len__(self) -> int:
        return len(self._entries)


# ══════════════════════════════════════════════════════════════════════════════
#  Synthetic Test Pattern (no hardware)
# ══════════════════════════════════════════════════════════════════════════════

class SyntheticCamera(BaseCamera):
    """
    Generates synthetic moving frames for testing without any hardware.
    Draws a checkerboard pattern that pans slowly.
    """

    def __init__(self, width: int = 640, height: int = 480, fps: float = 30.0):
        self._width = width
        self._height = height
        self._fps = fps
        self._frame_count = 0
        self._start_time = 0.0

    def open(self) -> bool:
        self._start_time = time.time()
        logger.info(f"Synthetic camera started ({self._width}×{self._height} @ {self._fps}fps)")
        return True

    def read(self) -> Tuple[bool, Optional[Frame], float]:
        ts = time.time() - self._start_time
        frame = self._generate_frame(ts)
        self._frame_count += 1
        # Throttle to target FPS
        time.sleep(max(0.0, 1.0 / self._fps - 0.001))
        return True, frame, ts

    def _generate_frame(self, t: float) -> Frame:
        """Generate a checkerboard frame with slow panning."""
        frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        tile = 40
        offset_x = int(t * 20) % tile
        offset_y = int(t * 10) % tile
        for y in range(-tile, self._height + tile, tile):
            for x in range(-tile, self._width + tile, tile):
                xi, yi = x + offset_x, y + offset_y
                color = (200, 200, 200) if ((x // tile + y // tile) % 2 == 0) else (50, 50, 50)
                cv2.rectangle(frame, (xi, yi), (xi + tile, yi + tile), color, -1)
        # Add moving circle
        cx = int(self._width / 2 + np.sin(t) * 100)
        cy = int(self._height / 2 + np.cos(t * 0.7) * 60)
        cv2.circle(frame, (cx, cy), 20, (0, 120, 255), -1)
        cv2.putText(frame, f"SYNTHETIC t={t:.2f}s", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return frame

    def release(self):
        pass

    @property
    def width(self) -> int: return self._width

    @property
    def height(self) -> int: return self._height

    @property
    def fps(self) -> float: return self._fps


# ══════════════════════════════════════════════════════════════════════════════
#  Thread-safe Camera Wrapper
# ══════════════════════════════════════════════════════════════════════════════

class CameraThread:
    """
    Wraps any BaseCamera in a background thread for non-blocking frame access.
    Maintains a queue of the latest N frames.
    """

    def __init__(self, camera: BaseCamera, queue_size: int = 5):
        self._camera = camera
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self):
        self._camera.open()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()
        logger.info("Camera thread started.")

    def _grab_loop(self):
        while not self._stop_event.is_set():
            ok, frame, ts = self._camera.read()
            if not ok:
                break
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put((frame, ts))
        logger.info("Camera grab loop ended.")

    def read(self, timeout: float = 1.0) -> Tuple[bool, Optional[Frame], float]:
        try:
            frame, ts = self._queue.get(timeout=timeout)
            return True, frame, ts
        except queue.Empty:
            return False, None, 0.0

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        self._camera.release()
        logger.info("Camera thread stopped.")


# ══════════════════════════════════════════════════════════════════════════════
#  Factory
# ══════════════════════════════════════════════════════════════════════════════

class CameraInterface:
    """
    Factory that creates the appropriate camera source from config.

    Usage:
        cam = CameraInterface(config)
        cam.open()
        for frame, ts in cam:
            ...
        cam.release()
    """

    def __init__(self, config: dict):
        cam_cfg = config.get("camera", {})
        source = cam_cfg.get("source", "webcam").lower()
        w = cam_cfg.get("width", 640)
        h = cam_cfg.get("height", 480)
        fps = cam_cfg.get("fps", 30)

        if source == "webcam":
            device_id = cam_cfg.get("device_id", 0)
            self._camera: BaseCamera = WebcamCamera(device_id, w, h, fps)
        elif source == "video":
            path = cam_cfg.get("video_path", "")
            self._camera = VideoFileCamera(path)
        elif source == "dataset":
            path = cam_cfg.get("dataset_path", "")
            self._camera = EuRoCCamera(path)
        elif source == "synthetic":
            self._camera = SyntheticCamera(w, h, fps)
        else:
            logger.warning(f"Unknown camera source '{source}', using synthetic.")
            self._camera = SyntheticCamera(w, h, fps)

        self._threaded = cam_cfg.get("threaded", False)
        self._thread_wrapper: Optional[CameraThread] = None

    def open(self) -> bool:
        if self._threaded:
            self._thread_wrapper = CameraThread(self._camera)
            self._thread_wrapper.start()
            return True
        return self._camera.open()

    def read(self) -> Tuple[bool, Optional[Frame], float]:
        if self._threaded and self._thread_wrapper:
            return self._thread_wrapper.read()
        return self._camera.read()

    def release(self):
        if self._threaded and self._thread_wrapper:
            self._thread_wrapper.stop()
        else:
            self._camera.release()

    def __iter__(self) -> Iterator[Tuple[Frame, float]]:
        while True:
            ok, frame, ts = self.read()
            if not ok or frame is None:
                break
            yield frame, ts

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.release()

    @property
    def camera(self) -> BaseCamera:
        return self._camera
