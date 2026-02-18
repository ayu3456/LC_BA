"""
AR-DRDO Autonomous Navigation System
======================================
Main entry point for the autonomous robot navigation pipeline.

Supports:
  - Visual Odometry only (--mode vo)
  - ORB-SLAM3 integration (--mode slam)
  - Webcam, video file, or dataset input
  - Real-time visualization dashboard
  - Obstacle detection and avoidance
  - Robot control (mock / serial / ROS)
  - Trajectory saving and evaluation

Usage:
    python main.py --camera 0                    # Webcam VO
    python main.py --mode slam --camera 0        # Webcam SLAM
    python main.py --dataset /path/to/euroc      # EuRoC dataset
    python main.py --video path/to/video.mp4     # Video file
    python main.py --config configs/config.yaml  # Custom config
"""

import argparse
import logging
import signal
import sys
import time
import threading
from pathlib import Path

import yaml
import numpy as np

# ── Module imports ───────────────────────────────────────────────────────────
from camera.camera_interface import CameraInterface
from vo.visual_odometry import VisualOdometry
from slam.orbslam_wrapper import ORBSLAMWrapper
from detection.obstacle_detector import ObstacleDetector
from navigation.navigator import Navigator
from robot.robot_controller import RobotController
from visualization.viewer import Viewer
from evaluation.metrics import TrajectoryEvaluator


# ══════════════════════════════════════════════════════════════════════════════
#  Logging Setup
# ══════════════════════════════════════════════════════════════════════════════

def setup_logging(level: str = "INFO", log_file: str = "logs/system.log"):
    Path("logs").mkdir(exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, mode="a"),
    ]
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=handlers,
    )


logger = logging.getLogger("main")


# ══════════════════════════════════════════════════════════════════════════════
#  Config Loader
# ══════════════════════════════════════════════════════════════════════════════

def load_config(path: str) -> dict:
    """Load and return the YAML configuration file."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config loaded from: {path}")
    return cfg


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Override config values with CLI arguments."""
    if args.camera is not None:
        config["camera"]["source"] = "webcam"
        config["camera"]["device_id"] = args.camera
    if args.video:
        config["camera"]["source"] = "video"
        config["camera"]["video_path"] = args.video
    if args.dataset:
        config["camera"]["source"] = "dataset"
        config["camera"]["dataset_path"] = args.dataset
    if args.mode:
        config["system"]["mode"] = args.mode
        if args.mode == "slam":
            config["slam"]["enabled"] = True
    if args.no_viz:
        config["visualization"]["enabled"] = False
    if args.no_nav:
        config["navigation"]["enabled"] = False
    if args.output:
        config["system"]["output_dir"] = args.output
    return config


# ══════════════════════════════════════════════════════════════════════════════
#  Pipeline
# ══════════════════════════════════════════════════════════════════════════════

class NavigationPipeline:
    """
    Main pipeline orchestrator.

    Runs the following stages per frame:
      1. Capture frame from camera
      2. Run Visual Odometry (always)
      3. Run SLAM wrapper (if mode == slam)
      4. Detect obstacles
      5. Compute navigation command
      6. Send command to robot
      7. Update visualization
    """

    def __init__(self, config: dict):
        self._config = config
        self._mode = config["system"]["mode"]
        self._output_dir = Path(config["system"]["output_dir"])
        self._output_dir.mkdir(parents=True, exist_ok=True)
        (self._output_dir / "trajectories").mkdir(exist_ok=True)
        (self._output_dir / "maps").mkdir(exist_ok=True)

        # ── Components ───────────────────────────────────────────────────
        self._camera = CameraInterface(config)
        self._vo = VisualOdometry(config)
        self._slam = ORBSLAMWrapper(config["slam"]) if self._mode == "slam" else None
        
        # ── SLAM Backend (Loop Closure, Optimization) ───────────────
        from slam.slam_backend import SLAMBackend
        self._backend = SLAMBackend(config) if config["slam_backend"]["enabled"] else None
        
        self._detector = ObstacleDetector(config)
        self._navigator = Navigator(config)
        self._robot = RobotController(config)
        self._viewer = Viewer(config)
        self._evaluator = TrajectoryEvaluator(config)

        # ── State ────────────────────────────────────────────────────────
        self._running = False
        self._frame_count = 0
        self._start_time = 0.0
        self._current_pose = None
        self._last_cmd = None
        self._stop_event = threading.Event()

        # Graceful shutdown on Ctrl+C
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, sig, frame):
        logger.info(f"Signal {sig} received — shutting down …")
        self._stop_event.set()

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    def start(self):
        """Initialise all components and start the pipeline."""
        logger.info("=" * 60)
        logger.info("  AR-DRDO Autonomous Navigation System")
        logger.info(f"  Mode: {self._mode.upper()}")
        logger.info(f"  Camera: {self._config['camera']['source']}")
        logger.info("=" * 60)

        # Open camera
        if not self._camera.open():
            logger.error("Failed to open camera. Exiting.")
            sys.exit(1)

        # Connect robot
        self._robot.connect()

        # Start SLAM if needed
        if self._slam:
            self._slam.start()

        # Start SLAM Backend if needed
        if self._backend:
            self._backend.start()

        # Start viewer
        self._viewer.start()

        self._running = True
        self._start_time = time.time()
        logger.info("Pipeline started. Press 'q' in the viewer window to stop.")

    def stop(self):
        """Gracefully stop all components and save outputs."""
        if not self._running:
            return
        self._running = False
        logger.info("Stopping pipeline …")

        # Save trajectory
        traj_path = str(self._output_dir / "trajectories" / "trajectory.txt")
        self._save_trajectory(traj_path)

        # Save trajectory plot
        plot_path = str(self._output_dir / "trajectories" / "trajectory.png")
        self._viewer.save_trajectory_plot(plot_path)

        # Run evaluation if configured
        if self._config["evaluation"]["enabled"]:
            poses = self._vo.get_trajectory()
            result = self._evaluator.evaluate(poses)
            if result:
                self._evaluator.plot(result, poses,
                                     output_dir=str(self._output_dir))
                self._evaluator.save_results(
                    result, str(self._output_dir / "evaluation.txt")
                )

        # Save robot command log
        self._robot.save_command_log(
            str(self._output_dir / "command_log.json")
        )

        # Stop SLAM
        if self._slam:
            self._slam.stop()
            
        # Stop Backend
        if self._backend:
            self._backend.stop()

        # Disconnect robot
        self._robot.disconnect()

        # Release camera
        self._camera.release()

        # Stop viewer
        self._viewer.stop()

        elapsed = time.time() - self._start_time
        fps = self._frame_count / elapsed if elapsed > 0 else 0
        logger.info(
            f"Pipeline stopped. Processed {self._frame_count} frames "
            f"in {elapsed:.1f}s ({fps:.1f} fps avg)."
        )

    # ------------------------------------------------------------------ #
    #  Main Loop                                                           #
    # ------------------------------------------------------------------ #

    def run(self):
        """Run the main processing loop."""
        self.start()

        try:
            while not self._stop_event.is_set():
                ok, frame, timestamp = self._camera.read()
                if not ok or frame is None:
                    logger.info("End of camera stream.")
                    break

                self._process_frame(frame, timestamp)
                
                # Use optimized pose for navigation and viewer if available
                opt_pose_mat = None
                if self._backend:
                    opt_pose_mat = self._backend.get_optimized_pose(self._frame_count)
                
                # Overlay visualization and navigation context
                if not self._viewer.update(
                    frame=frame,
                    pose=self._current_pose,
                    detections=None,
                    cmd=self._last_cmd,
                    nav_state=self._navigator.state,
                    mode=self._mode,
                    slam_sim=self._slam.is_simulation if self._slam else True,
                    optimized_pose=opt_pose_mat,
                    keyframes=self._backend.kf_manager.get_all_keyframes() if self._backend else None
                ):
                    logger.info("Viewer quit signal received.")
                    break

        except Exception as e:
            logger.exception(f"Pipeline error: {e}")
        finally:
            self.stop()

    def _process_frame(self, frame, timestamp: float):
        """Process a single frame through the full pipeline."""
        self._frame_count += 1

        # ── 1. Visual Odometry ───────────────────────────────────────────
        vo_pose = self._vo.process_frame(frame, timestamp)
        if vo_pose is not None:
            self._current_pose = vo_pose

        # ── 2. SLAM (optional) ───────────────────────────────────────────
        if self._slam:
            slam_pose = self._slam.process_frame(frame, timestamp)
            if slam_pose is not None:
                self._current_pose = slam_pose

        # ── 3. Feed to SLAM Backend (Background loop closure/PGO) ────────
        if self._backend:
            # We need to extract descriptors if not already done, 
            # but VO usually does it internally. 
            # For this demo, we'll re-detect ORB if needed or pass from VO.
            # Simplified: re-detect here or extract from VO if exposed.
            orb = cv2.ORB_create(nfeatures=500)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kps, des = orb.detectAndCompute(gray, None)
            
            # Use current best pose as initial guess for backend
            pose_mat = np.eye(4)
            if self._current_pose:
                pose_mat[:3, :3] = self._current_pose.rotation
                pose_mat[:3, 3] = self._current_pose.position
            
            self._backend.add_frame(self._frame_count, timestamp, pose_mat, kps, des, 
                                   cv2.resize(frame, (160, 120)) if self._frame_count % 5 == 0 else None)

        # ── 4. Obstacle Detection ────────────────────────────────────────
        detections = self._detector.detect(frame)

        # ── 4. Navigation ────────────────────────────────────────────────
        cmd = self._navigator.compute_command(
            detections, frame, self._detector
        )
        self._last_cmd = cmd

        # ── 5. Robot Control ─────────────────────────────────────────────
        self._robot.send_command(cmd)

        # ── 6. Logging ───────────────────────────────────────────────────
        if self._frame_count % 30 == 0:
            pos_str = "N/A"
            if self._current_pose is not None:
                p = self._current_pose.position
                pos_str = f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
            logger.info(
                f"Frame {self._frame_count} | t={timestamp:.2f}s | "
                f"Pos={pos_str} | Nav={cmd.action} | "
                f"Obstacles={len(detections)}"
            )

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _save_trajectory(self, path: str):
        """Save the VO trajectory to a TUM-format file."""
        poses = self._vo.get_trajectory()
        if not poses:
            logger.warning("No trajectory to save.")
            return
        with open(path, "w") as f:
            f.write("# timestamp tx ty tz qx qy qz qw\n")
            for p in poses:
                x, y, z = p.position
                # Simplified: identity quaternion (rotation not serialised here)
                f.write(f"{p.timestamp:.6f} {x:.6f} {y:.6f} {z:.6f} "
                        f"0.000000 0.000000 0.000000 1.000000\n")
        logger.info(f"VO trajectory saved: {path} ({len(poses)} poses)")

        # Also save SLAM trajectory if available
        if self._slam:
            slam_path = path.replace("trajectory.txt", "slam_trajectory.txt")
            self._slam.save_trajectory(slam_path)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AR-DRDO Autonomous Navigation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --camera 0                    # Webcam, VO mode
  python main.py --camera 0 --mode slam        # Webcam, SLAM mode
  python main.py --video footage.mp4           # Video file
  python main.py --dataset /data/euroc/MH_01   # EuRoC dataset
  python main.py --camera 0 --no-viz           # Headless mode
        """,
    )
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--camera", type=int, default=None,
                        help="Webcam device index (e.g. 0)")
    parser.add_argument("--video", type=str, default=None,
                        help="Path to video file")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Path to EuRoC dataset directory")
    parser.add_argument("--mode", choices=["vo", "slam"], default=None,
                        help="Processing mode: vo (Visual Odometry) or slam (ORB-SLAM3)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for trajectories and plots")
    parser.add_argument("--no-viz", action="store_true",
                        help="Disable visualization (headless mode)")
    parser.add_argument("--no-nav", action="store_true",
                        help="Disable navigation commands")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging verbosity")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    setup_logging(args.log_level)

    # Load config
    config_path = args.config
    if not Path(config_path).exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    config = load_config(config_path)
    config = apply_cli_overrides(config, args)

    # If no camera source specified, default to synthetic (for demo)
    if (args.camera is None and args.video is None and args.dataset is None):
        logger.info("No camera source specified — using synthetic test pattern.")
        config["camera"]["source"] = "synthetic"

    # Run pipeline
    pipeline = NavigationPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
