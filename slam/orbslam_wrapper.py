"""
ORB-SLAM3 Python Wrapper Module
================================
Provides a pure-Python interface to the ORB-SLAM3 C++ executable via subprocess.
No C++ knowledge required — all interaction is through process I/O and file parsing.

Supported modes:
  - Monocular
  - Stereo
  - RGB-D

Usage:
    wrapper = ORBSLAMWrapper(config)
    wrapper.start()
    pose = wrapper.process_frame(frame, timestamp)
    wrapper.stop()
    trajectory = wrapper.get_trajectory()
"""

import os
import subprocess
import threading
import logging
import time
import tempfile
import shutil
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict

logger = logging.getLogger(__name__)


class Pose3D:
    """Represents a 6-DOF camera pose."""

    def __init__(self, timestamp: float, rotation: np.ndarray, translation: np.ndarray):
        """
        Args:
            timestamp: Frame timestamp in seconds.
            rotation:  3×3 rotation matrix (numpy).
            translation: 3-element translation vector (numpy).
        """
        self.timestamp = timestamp
        self.rotation = rotation          # (3, 3)
        self.translation = translation    # (3,)

    @property
    def position(self) -> np.ndarray:
        """Camera position in world coordinates."""
        return self.translation

    @property
    def transformation_matrix(self) -> np.ndarray:
        """4×4 homogeneous transformation matrix."""
        T = np.eye(4)
        T[:3, :3] = self.rotation
        T[:3, 3] = self.translation
        return T

    def __repr__(self):
        x, y, z = self.translation
        return f"Pose3D(t={self.timestamp:.3f}, pos=({x:.3f}, {y:.3f}, {z:.3f}))"


class ORBSLAMWrapper:
    """
    Python wrapper around the ORB-SLAM3 executable.

    Strategy:
      1. Writes incoming frames to a temporary image directory.
      2. Launches ORB-SLAM3 in a subprocess with an image-list text file.
      3. Reads the KeyFrameTrajectory.txt output and parses poses.
      4. Exposes poses as Pose3D Python objects.

    Fallback:
      If the ORB-SLAM3 binary is not found, the wrapper logs a warning and
      operates in a no-op / simulation mode so the rest of the pipeline
      continues to function.
    """

    TRAJECTORY_FILE = "KeyFrameTrajectory.txt"

    def __init__(self, config: dict):
        """
        Args:
            config: The 'slam' section of config.yaml as a dict.
        """
        self.config = config
        self.orbslam3_path = Path(config.get("orbslam3_path", "/opt/ORB_SLAM3"))
        self.vocabulary_path = Path(config.get("vocabulary_path",
                                               "/opt/ORB_SLAM3/Vocabulary/ORBvoc.txt"))
        self.config_path = Path(config.get("config_path", "configs/orbslam3_mono.yaml"))
        self.mode = config.get("mode", "monocular")
        self.viewer = config.get("viewer", False)
        self.timeout = config.get("timeout", 30)

        self._process: Optional[subprocess.Popen] = None
        self._trajectory: List[Pose3D] = []
        self._lock = threading.Lock()
        self._frame_dir: Optional[Path] = None
        self._image_list_path: Optional[Path] = None
        self._frame_index = 0
        self._available = False
        self._simulation_mode = False

        self._check_availability()

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    def _check_availability(self):
        """Check whether the ORB-SLAM3 binary exists."""
        binary = self._get_binary_path()
        if binary and binary.exists():
            self._available = True
            logger.info(f"ORB-SLAM3 binary found: {binary}")
        else:
            self._available = False
            self._simulation_mode = True
            logger.warning(
                "ORB-SLAM3 binary NOT found. Running in simulation mode. "
                "Install ORB-SLAM3 and set 'slam.orbslam3_path' in config.yaml."
            )

    def _get_binary_path(self) -> Optional[Path]:
        """Return the path to the correct ORB-SLAM3 binary for the chosen mode."""
        mode_map = {
            "monocular": "Monocular/mono_euroc",
            "stereo": "Stereo/stereo_euroc",
            "rgbd": "RGB-D/rgbd_tum",
        }
        rel = mode_map.get(self.mode, "Monocular/mono_euroc")
        binary = self.orbslam3_path / "Examples" / rel
        return binary

    def start(self):
        """Prepare the wrapper for frame processing."""
        if self._simulation_mode:
            logger.info("SLAM wrapper started in simulation mode.")
            return

        # Create a temporary working directory for frames
        self._frame_dir = Path(tempfile.mkdtemp(prefix="orbslam3_frames_"))
        self._image_list_path = self._frame_dir / "image_list.txt"
        self._image_list_path.touch()
        logger.info(f"SLAM frame directory: {self._frame_dir}")

    def stop(self):
        """Stop the ORB-SLAM3 process and clean up."""
        if self._process and self._process.poll() is None:
            logger.info("Terminating ORB-SLAM3 process …")
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()

        if self._frame_dir and self._frame_dir.exists():
            shutil.rmtree(self._frame_dir, ignore_errors=True)

        logger.info("SLAM wrapper stopped.")

    # ------------------------------------------------------------------ #
    #  Frame Processing                                                    #
    # ------------------------------------------------------------------ #

    def process_frame(self, frame: np.ndarray, timestamp: float) -> Optional[Pose3D]:
        """
        Feed a single BGR frame to ORB-SLAM3.

        In simulation mode, returns a synthetic pose that drifts slowly.

        Args:
            frame:     BGR image as numpy array.
            timestamp: Frame timestamp in seconds.

        Returns:
            Pose3D if a pose is available, else None.
        """
        if self._simulation_mode:
            return self._simulate_pose(timestamp)

        # Save frame to disk
        import cv2
        frame_path = self._frame_dir / f"frame_{self._frame_index:06d}.png"
        cv2.imwrite(str(frame_path), frame)

        # Append to image list
        with open(self._image_list_path, "a") as f:
            f.write(f"{frame_path} {timestamp:.6f}\n")

        self._frame_index += 1

        # For real-time usage, we run ORB-SLAM3 as a batch at the end.
        # For streaming, we return None until the process finishes.
        return None

    def run_batch(self) -> List[Pose3D]:
        """
        Run ORB-SLAM3 on all collected frames (batch mode).

        Returns:
            List of Pose3D objects parsed from KeyFrameTrajectory.txt.
        """
        if self._simulation_mode:
            logger.info("Batch run skipped (simulation mode).")
            return self._trajectory

        if not self._image_list_path or self._frame_index == 0:
            logger.warning("No frames collected for batch SLAM run.")
            return []

        binary = self._get_binary_path()
        cmd = [
            str(binary),
            str(self.vocabulary_path),
            str(self.config_path),
            str(self._image_list_path),
        ]
        if not self.viewer:
            # Disable Pangolin viewer for headless operation
            cmd.append("--no-viewer")

        logger.info(f"Launching ORB-SLAM3: {' '.join(cmd)}")
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout * self._frame_index,
                cwd=str(self.orbslam3_path),
            )
            if result.returncode != 0:
                logger.error(f"ORB-SLAM3 failed:\n{result.stderr}")
                return []
            logger.info("ORB-SLAM3 finished successfully.")
        except subprocess.TimeoutExpired:
            logger.error("ORB-SLAM3 timed out.")
            return []
        except FileNotFoundError:
            logger.error(f"ORB-SLAM3 binary not found: {binary}")
            return []

        # Parse trajectory
        traj_file = Path(self.TRAJECTORY_FILE)
        if not traj_file.exists():
            traj_file = self.orbslam3_path / self.TRAJECTORY_FILE
        self._trajectory = self._parse_trajectory(traj_file)
        return self._trajectory

    # ------------------------------------------------------------------ #
    #  Trajectory Parsing                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_trajectory(path: Path) -> List[Pose3D]:
        """
        Parse a TUM-format trajectory file.

        Format per line:
            timestamp tx ty tz qx qy qz qw

        Returns:
            List of Pose3D objects.
        """
        poses: List[Pose3D] = []
        if not path.exists():
            logger.warning(f"Trajectory file not found: {path}")
            return poses

        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 8:
                    continue
                try:
                    ts = float(parts[0])
                    tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
                    qx, qy, qz, qw = (float(parts[4]), float(parts[5]),
                                      float(parts[6]), float(parts[7]))
                    R = ORBSLAMWrapper._quat_to_rot(qx, qy, qz, qw)
                    t = np.array([tx, ty, tz])
                    poses.append(Pose3D(ts, R, t))
                except ValueError:
                    continue

        logger.info(f"Parsed {len(poses)} poses from {path}")
        return poses

    @staticmethod
    def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
        """Convert quaternion to 3×3 rotation matrix."""
        n = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
        if n < 1e-10:
            return np.eye(3)
        qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
        R = np.array([
            [1 - 2*(qy**2 + qz**2),     2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
            [    2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2),     2*(qy*qz - qx*qw)],
            [    2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)],
        ])
        return R

    # ------------------------------------------------------------------ #
    #  Simulation Mode                                                     #
    # ------------------------------------------------------------------ #

    def _simulate_pose(self, timestamp: float) -> Pose3D:
        """Generate a synthetic drifting pose for testing without ORB-SLAM3."""
        angle = timestamp * 0.1
        R = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0,             1, 0            ],
            [-np.sin(angle),0, np.cos(angle)],
        ])
        t = np.array([np.sin(timestamp * 0.2) * 2,
                      0.0,
                      timestamp * 0.1])
        pose = Pose3D(timestamp, R, t)
        with self._lock:
            self._trajectory.append(pose)
        return pose

    # ------------------------------------------------------------------ #
    #  Public Accessors                                                    #
    # ------------------------------------------------------------------ #

    def get_trajectory(self) -> List[Pose3D]:
        """Return the full list of estimated poses."""
        with self._lock:
            return list(self._trajectory)

    def save_trajectory(self, path: str):
        """Save trajectory to a TUM-format text file."""
        poses = self.get_trajectory()
        with open(path, "w") as f:
            f.write("# timestamp tx ty tz qx qy qz qw\n")
            for p in poses:
                R = p.rotation
                # Rotation matrix → quaternion
                trace = R[0, 0] + R[1, 1] + R[2, 2]
                if trace > 0:
                    s = 0.5 / np.sqrt(trace + 1.0)
                    qw = 0.25 / s
                    qx = (R[2, 1] - R[1, 2]) * s
                    qy = (R[0, 2] - R[2, 0]) * s
                    qz = (R[1, 0] - R[0, 1]) * s
                else:
                    qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
                tx, ty, tz = p.translation
                f.write(f"{p.timestamp:.6f} {tx:.6f} {ty:.6f} {tz:.6f} "
                        f"{qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")
        logger.info(f"Trajectory saved to {path} ({len(poses)} poses)")

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def is_simulation(self) -> bool:
        return self._simulation_mode
