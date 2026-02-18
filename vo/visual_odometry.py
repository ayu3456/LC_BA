"""
Pure-Python Visual Odometry Module
====================================
Estimates camera motion frame-by-frame using classical computer vision:

  1. ORB feature detection & description
  2. Feature matching (BFMatcher or FLANN)
  3. Lowe's ratio test for outlier rejection
  4. Essential matrix estimation via RANSAC
  5. Pose recovery (R, t) from the essential matrix
  6. Incremental trajectory accumulation

No C++ or external SLAM library required.

Usage:
    vo = VisualOdometry(config)
    pose = vo.process_frame(frame)
    trajectory = vo.get_trajectory()
"""

import cv2
import numpy as np
import logging
from typing import Optional, List, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class VOPose:
    """Incremental pose estimate from visual odometry."""
    frame_id: int
    timestamp: float
    rotation: np.ndarray          # 3×3
    translation: np.ndarray       # (3,)
    position: np.ndarray          # Accumulated world position (3,)
    num_matches: int = 0
    num_inliers: int = 0
    is_keyframe: bool = False


class CameraModel:
    """Pinhole camera model with distortion."""

    def __init__(self, calibration: dict):
        self.fx = calibration.get("fx", 458.654)
        self.fy = calibration.get("fy", 457.296)
        self.cx = calibration.get("cx", 320.0)
        self.cy = calibration.get("cy", 240.0)
        self.k1 = calibration.get("k1", 0.0)
        self.k2 = calibration.get("k2", 0.0)
        self.p1 = calibration.get("p1", 0.0)
        self.p2 = calibration.get("p2", 0.0)

        self.K = np.array([
            [self.fx,    0, self.cx],
            [   0, self.fy, self.cy],
            [   0,    0,    1     ],
        ], dtype=np.float64)

        self.dist_coeffs = np.array(
            [self.k1, self.k2, self.p1, self.p2], dtype=np.float64
        )

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """Remove lens distortion from a frame."""
        return cv2.undistort(frame, self.K, self.dist_coeffs)


class FeatureTracker:
    """
    Detects and matches ORB features between consecutive frames.
    Supports BFMatcher and FLANN-based matching.
    """

    def __init__(self, config: dict):
        n_features = config.get("n_features", 2000)
        detector_name = config.get("feature_detector", "ORB").upper()
        self.ratio_test = config.get("ratio_test", 0.75)
        self.matcher_type = config.get("matcher", "BF").upper()

        # ── Detector ────────────────────────────────────────────────────
        if detector_name == "ORB":
            self.detector = cv2.ORB_create(nfeatures=n_features)
            norm = cv2.NORM_HAMMING
        elif detector_name == "SIFT":
            self.detector = cv2.SIFT_create(nfeatures=n_features)
            norm = cv2.NORM_L2
        elif detector_name == "AKAZE":
            self.detector = cv2.AKAZE_create()
            norm = cv2.NORM_HAMMING
        else:
            logger.warning(f"Unknown detector '{detector_name}', falling back to ORB.")
            self.detector = cv2.ORB_create(nfeatures=n_features)
            norm = cv2.NORM_HAMMING

        # ── Matcher ─────────────────────────────────────────────────────
        if self.matcher_type == "FLANN":
            if norm == cv2.NORM_HAMMING:
                # FLANN with LSH for binary descriptors
                index_params = dict(algorithm=6, table_number=6,
                                    key_size=12, multi_probe_level=1)
            else:
                index_params = dict(algorithm=1, trees=5)
            search_params = dict(checks=50)
            self.matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            self.matcher = cv2.BFMatcher(norm, crossCheck=False)

    def detect_and_compute(
        self, gray: np.ndarray
    ) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
        """Detect keypoints and compute descriptors."""
        kps, descs = self.detector.detectAndCompute(gray, None)
        return kps, descs

    def match(
        self,
        descs1: np.ndarray,
        descs2: np.ndarray,
    ) -> List[cv2.DMatch]:
        """
        Match descriptors using kNN (k=2) and apply Lowe's ratio test.

        Returns:
            List of good DMatch objects.
        """
        if descs1 is None or descs2 is None:
            return []
        if len(descs1) < 2 or len(descs2) < 2:
            return []

        try:
            matches = self.matcher.knnMatch(descs1, descs2, k=2)
        except cv2.error as e:
            logger.debug(f"Matcher error: {e}")
            return []

        good = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.ratio_test * n.distance:
                    good.append(m)
        return good


class VisualOdometry:
    """
    Incremental monocular visual odometry pipeline.

    Pipeline per frame:
      1. Convert to grayscale & undistort.
      2. Detect ORB features.
      3. Match with previous frame features.
      4. Compute essential matrix via RANSAC.
      5. Recover R, t from essential matrix.
      6. Accumulate global pose.
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Full config dict (uses 'visual_odometry' and 'camera' sections).
        """
        vo_cfg = config.get("visual_odometry", {})
        cam_cfg = config.get("camera", {})

        self.camera = CameraModel(cam_cfg.get("calibration", {}))
        self.tracker = FeatureTracker(vo_cfg)

        self.min_matches = vo_cfg.get("min_matches", 10)
        self.ransac_threshold = vo_cfg.get("ransac_threshold", 1.0)
        self.ransac_confidence = vo_cfg.get("ransac_confidence", 0.999)
        self.min_inliers = vo_cfg.get("min_inliers", 8)

        # State
        self._frame_id = 0
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_kps: Optional[List[cv2.KeyPoint]] = None
        self._prev_descs: Optional[np.ndarray] = None

        # Accumulated pose (world frame)
        self._R_world = np.eye(3)
        self._t_world = np.zeros((3, 1))

        self._trajectory: List[VOPose] = []
        self._scale = 1.0   # Monocular scale (unknown without ground truth)

        logger.info("Visual Odometry initialised.")

    # ------------------------------------------------------------------ #
    #  Main API                                                            #
    # ------------------------------------------------------------------ #

    def process_frame(
        self, frame: np.ndarray, timestamp: float = 0.0
    ) -> Optional[VOPose]:
        """
        Process a single BGR frame and return the estimated pose.

        Args:
            frame:     BGR image.
            timestamp: Frame timestamp in seconds.

        Returns:
            VOPose on success, None if not enough features/matches.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self.camera.undistort(gray)

        kps, descs = self.tracker.detect_and_compute(gray)

        if self._prev_gray is None:
            # First frame — initialise
            self._prev_gray = gray
            self._prev_kps = kps
            self._prev_descs = descs
            self._frame_id += 1
            pose = VOPose(
                frame_id=self._frame_id,
                timestamp=timestamp,
                rotation=np.eye(3),
                translation=np.zeros(3),
                position=np.zeros(3),
                is_keyframe=True,
            )
            self._trajectory.append(pose)
            return pose

        # ── Match features ──────────────────────────────────────────────
        matches = self.tracker.match(self._prev_descs, descs)
        n_matches = len(matches)

        if n_matches < self.min_matches:
            logger.debug(f"Frame {self._frame_id}: too few matches ({n_matches}).")
            self._update_prev(gray, kps, descs)
            self._frame_id += 1
            return None

        # ── Extract matched point coordinates ───────────────────────────
        pts1 = np.float32([self._prev_kps[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kps[m.trainIdx].pt for m in matches])

        # ── Essential matrix ────────────────────────────────────────────
        E, mask = cv2.findEssentialMat(
            pts1, pts2,
            self.camera.K,
            method=cv2.RANSAC,
            prob=self.ransac_confidence,
            threshold=self.ransac_threshold,
        )

        if E is None or mask is None:
            logger.debug(f"Frame {self._frame_id}: essential matrix failed.")
            self._update_prev(gray, kps, descs)
            self._frame_id += 1
            return None

        # ── Recover pose ─────────────────────────────────────────────────
        n_inliers, R, t, pose_mask = cv2.recoverPose(
            E, pts1, pts2, self.camera.K, mask=mask
        )

        if n_inliers < self.min_inliers:
            logger.debug(f"Frame {self._frame_id}: too few inliers ({n_inliers}).")
            self._update_prev(gray, kps, descs)
            self._frame_id += 1
            return None

        # ── Accumulate global pose ───────────────────────────────────────
        self._t_world = self._t_world + self._scale * self._R_world @ t
        self._R_world = R @ self._R_world

        position = self._t_world.flatten()

        pose = VOPose(
            frame_id=self._frame_id,
            timestamp=timestamp,
            rotation=self._R_world.copy(),
            translation=t.flatten(),
            position=position.copy(),
            num_matches=n_matches,
            num_inliers=n_inliers,
        )
        self._trajectory.append(pose)

        self._update_prev(gray, kps, descs)
        self._frame_id += 1

        logger.debug(
            f"Frame {self._frame_id}: matches={n_matches}, inliers={n_inliers}, "
            f"pos=({position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f})"
        )
        return pose

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _update_prev(self, gray, kps, descs):
        self._prev_gray = gray
        self._prev_kps = kps
        self._prev_descs = descs

    def get_trajectory(self) -> List[VOPose]:
        """Return all accumulated poses."""
        return list(self._trajectory)

    def get_current_position(self) -> np.ndarray:
        """Return the current world-frame position as (x, y, z)."""
        return self._t_world.flatten()

    def reset(self):
        """Reset the VO state (e.g. after tracking loss)."""
        self._prev_gray = None
        self._prev_kps = None
        self._prev_descs = None
        self._R_world = np.eye(3)
        self._t_world = np.zeros((3, 1))
        self._frame_id = 0
        self._trajectory.clear()
        logger.info("Visual Odometry reset.")

    def draw_matches(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        max_draw: int = 50,
    ) -> np.ndarray:
        """
        Draw feature matches between two frames (for debugging).

        Returns:
            Side-by-side image with match lines drawn.
        """
        if self._prev_kps is None:
            return frame2

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        kps1, descs1 = self.tracker.detect_and_compute(gray1)
        kps2, descs2 = self.tracker.detect_and_compute(gray2)
        matches = self.tracker.match(descs1, descs2)[:max_draw]

        out = cv2.drawMatches(
            frame1, kps1, frame2, kps2, matches, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        return out

    def set_scale(self, scale: float):
        """
        Set the metric scale factor.
        In monocular VO the scale is unobservable; provide it from
        ground truth or an external sensor (e.g. IMU, wheel odometry).
        """
        self._scale = scale
        logger.info(f"VO scale set to {scale:.4f}")
