"""
Visualization & Dashboard Module
==================================
Provides real-time visualization of:
  - Live camera feed with overlays
  - 2D trajectory plot (top-down view)
  - Robot pose information panel
  - FPS counter
  - Navigation state indicator
  - Obstacle detection overlay

Uses OpenCV for the main dashboard window (no external GUI toolkit needed).
Matplotlib is used for trajectory export/saving.

Usage:
    viewer = Viewer(config)
    viewer.start()
    viewer.update(frame, pose, detections, cmd)
    viewer.stop()
"""

import cv2
import time
import logging
import threading
import queue
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for thread safety
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple, Any
from pathlib import Path

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  FPS Counter
# ══════════════════════════════════════════════════════════════════════════════

class FPSCounter:
    """Rolling-window FPS estimator."""

    def __init__(self, window: int = 30):
        self._times = []
        self._window = window

    def tick(self):
        now = time.time()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)

    @property
    def fps(self) -> float:
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ══════════════════════════════════════════════════════════════════════════════
#  Trajectory Canvas
# ══════════════════════════════════════════════════════════════════════════════

class TrajectoryCanvas:
    """
    Renders a 2D top-down trajectory plot as an OpenCV image.
    Keeps the last N positions and scales them to fit the canvas.
    """

    def __init__(self, width: int = 400, height: int = 400,
                 max_points: int = 500, bg_color=(20, 20, 30)):
        self._w = width
        self._h = height
        self._max_pts = max_points
        self._bg = bg_color
        self._positions: List[Tuple[float, float]] = []  # (x, z) world coords
        self._optimized_positions: List[Tuple[float, float]] = []
        self._loop_edges: List[Tuple[int, int]] = []
        self._canvas = self._blank()

    def _blank(self) -> np.ndarray:
        img = np.full((self._h, self._w, 3), self._bg, dtype=np.uint8)
        # Grid lines
        for i in range(0, self._w, 40):
            cv2.line(img, (i, 0), (i, self._h), (40, 40, 50), 1)
        for j in range(0, self._h, 40):
            cv2.line(img, (0, j), (self._w, j), (40, 40, 50), 1)
        return img

    def add_position(self, x: float, y: float, z: float, optimized: bool = False):
        """Add a world-frame position. Uses (x, z) for top-down view."""
        if optimized:
            self._optimized_positions.append((x, z))
            if len(self._optimized_positions) > self._max_pts:
                self._optimized_positions.pop(0)
        else:
            self._positions.append((x, z))
            if len(self._positions) > self._max_pts:
                self._positions.pop(0)

    def set_keyframes(self, keyframes: list):
        """Extract optimized trajectory and loop closures from keyframes."""
        if not keyframes: return
        self._optimized_positions = [(kf.translation[0], kf.translation[2]) for kf in keyframes]
        self._loop_edges = []
        kf_idx_map = {kf.id: i for i, kf in enumerate(keyframes)}
        for i, kf in enumerate(keyframes):
            for neighbor_id in kf.loop_neighbors:
                if neighbor_id in kf_idx_map:
                    self._loop_edges.append((i, kf_idx_map[neighbor_id]))

    def render(self) -> np.ndarray:
        """Render the trajectory to an image."""
        canvas = self._blank()

        if len(self._positions) < 2 and not self._optimized_positions:
            cv2.putText(canvas, "Collecting trajectory...", (10, self._h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            return canvas

        # Scale to canvas
        xs_raw = [p[0] for p in self._positions]
        zs_raw = [p[1] for p in self._positions]
        xs_opt = [p[0] for p in self._optimized_positions]
        zs_opt = [p[1] for p in self._optimized_positions]
        
        all_xs = xs_raw + xs_opt
        all_zs = zs_raw + zs_opt
        
        if not all_xs: return canvas
        
        x_min, x_max = min(all_xs), max(all_xs)
        z_min, z_max = min(all_zs), max(all_zs)
        x_range = max(x_max - x_min, 0.1)
        z_range = max(z_max - z_min, 0.1)

        margin = 35

        def to_px(x, z):
            px = int(margin + (x - x_min) / x_range * (self._w - 2 * margin))
            py = int(margin + (z - z_min) / z_range * (self._h - 2 * margin))
            return px, py

        # 1. Draw loop closure edges (Red)
        if self._optimized_positions:
            pts_opt = [to_px(x, z) for x, z in self._optimized_positions]
            for id1, id2 in self._loop_edges:
                if id1 < len(pts_opt) and id2 < len(pts_opt):
                    cv2.line(canvas, pts_opt[id1], pts_opt[id2], (0, 0, 255), 1, cv2.LINE_AA)

        # 2. Draw raw VO trajectory (Cyan)
        if self._positions:
            pts_raw = [to_px(x, z) for x, z in self._positions]
            for i in range(1, len(pts_raw)):
                cv2.line(canvas, pts_raw[i - 1], pts_raw[i], (255, 255, 100), 1)

        # 3. Draw optimized SLAM trajectory (Green)
        if self._optimized_positions:
            pts_opt = [to_px(x, z) for x, z in self._optimized_positions]
            for i in range(1, len(pts_opt)):
                cv2.line(canvas, pts_opt[i - 1], pts_opt[i], (0, 255, 100), 2)
            # Draw keyframe nodes
            for p in pts_opt:
                cv2.circle(canvas, p, 3, (255, 255, 255), -1)

        # 4. Current robot position marker
        if self._positions:
            curr = to_px(*self._positions[-1])
            cv2.drawMarker(canvas, curr, (0, 255, 255), cv2.MARKER_TRIANGLE_UP, 15, 2)

        # Labels
        cv2.putText(canvas, "TRAJECTORY (Cyan: VO, Green: SLAM, Red: Loops)", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        return canvas

    def save_matplotlib(self, path: str):
        """Save a high-quality trajectory plot using matplotlib."""
        if len(self._positions) < 2:
            return
        xs = [p[0] for p in self._positions]
        zs = [p[1] for p in self._positions]

        fig, ax = plt.subplots(figsize=(8, 8), facecolor="#0d1117")
        ax.set_facecolor("#0d1117")
        sc = ax.scatter(xs, zs, c=range(len(xs)), cmap="plasma",
                        s=8, zorder=2)
        ax.plot(xs, zs, color="#444", linewidth=0.8, zorder=1)
        ax.scatter([xs[0]], [zs[0]], color="lime", s=80, zorder=3, label="Start")
        ax.scatter([xs[-1]], [zs[-1]], color="red", s=80, zorder=3, label="End")
        plt.colorbar(sc, ax=ax, label="Frame index")
        ax.set_xlabel("X (m)", color="white")
        ax.set_ylabel("Z (m)", color="white")
        ax.set_title("Estimated Trajectory", color="white", fontsize=14)
        ax.tick_params(colors="white")
        ax.legend(facecolor="#1a1a2e", labelcolor="white")
        ax.grid(True, color="#333", linewidth=0.5)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Trajectory plot saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Info Panel
# ══════════════════════════════════════════════════════════════════════════════

class InfoPanel:
    """Renders a dark info panel with pose, FPS, and navigation state."""

    def __init__(self, width: int = 300, height: int = 400):
        self._w = width
        self._h = height

    def render(
        self,
        fps: float,
        pose_position: Optional[np.ndarray],
        nav_state: str,
        nav_cmd,
        frame_id: int,
        mode: str,
        slam_sim: bool,
    ) -> np.ndarray:
        panel = np.full((self._h, self._w, 3), (15, 15, 25), dtype=np.uint8)

        # Title bar
        cv2.rectangle(panel, (0, 0), (self._w, 35), (30, 30, 60), -1)
        cv2.putText(panel, "AR-DRDO NAVIGATOR", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 1)

        y = 55
        dy = 28

        def put(label, value, color=(220, 220, 220)):
            nonlocal y
            cv2.putText(panel, f"{label}:", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 160), 1)
            cv2.putText(panel, str(value), (130, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
            y += dy

        put("Mode", mode.upper(), (100, 255, 150))
        put("Frame", frame_id)
        put("FPS", f"{fps:.1f}", (100, 255, 100) if fps > 15 else (255, 100, 100))

        y += 5
        cv2.line(panel, (10, y), (self._w - 10, y), (50, 50, 80), 1)
        y += 15

        # Pose
        if pose_position is not None:
            px, py, pz = pose_position
            put("Pos X", f"{px:.3f} m")
            put("Pos Y", f"{py:.3f} m")
            put("Pos Z", f"{pz:.3f} m")
        else:
            put("Pose", "Initializing...", (180, 180, 100))

        y += 5
        cv2.line(panel, (10, y), (self._w - 10, y), (50, 50, 80), 1)
        y += 15

        # Navigation
        state_colors = {
            "forward": (0, 255, 0),
            "turn_left": (0, 200, 255),
            "turn_right": (0, 200, 255),
            "stop": (0, 0, 255),
            "reverse": (255, 100, 0),
            "avoid": (255, 200, 0),
        }
        sc = state_colors.get(nav_state, (200, 200, 200))
        put("Nav State", nav_state.upper(), sc)

        if nav_cmd:
            put("Linear", f"{nav_cmd.linear:.3f} m/s")
            put("Angular", f"{nav_cmd.angular:.3f} r/s")

        y += 5
        cv2.line(panel, (10, y), (self._w - 10, y), (50, 50, 80), 1)
        y += 15

        # SLAM status
        slam_label = "SIMULATION" if slam_sim else "ACTIVE"
        slam_color = (255, 165, 0) if slam_sim else (0, 255, 100)
        put("SLAM", slam_label, slam_color)

        # Footer
        cv2.rectangle(panel, (0, self._h - 25), (self._w, self._h), (20, 20, 40), -1)
        cv2.putText(panel, "AR-DRDO | Visual Nav System", (8, self._h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 80, 120), 1)
        return panel


# ══════════════════════════════════════════════════════════════════════════════
#  Main Viewer
# ══════════════════════════════════════════════════════════════════════════════

class Viewer:
    """
    Composite dashboard viewer.

    Layout:
        ┌─────────────────────┬──────────────┐
        │   Camera Feed       │  Info Panel  │
        │   (with overlays)   │              │
        ├─────────────────────┴──────────────┤
        │         Trajectory Canvas          │
        └────────────────────────────────────┘
    """

    def __init__(self, config: dict):
        vis_cfg = config.get("visualization", {})
        self._enabled = vis_cfg.get("enabled", True)
        self._show_camera = vis_cfg.get("show_camera_feed", True)
        self._show_trajectory = vis_cfg.get("show_trajectory", True)
        self._traj_len = vis_cfg.get("trajectory_length", 500)
        self._win_w = vis_cfg.get("window_width", 1280)
        self._win_h = vis_cfg.get("window_height", 720)

        self._fps_counter = FPSCounter()
        self._trajectory_canvas = TrajectoryCanvas(
            width=self._win_w, height=300, max_points=self._traj_len
        )
        self._info_panel = InfoPanel(width=300, height=420)

        self._window_name = "AR-DRDO Autonomous Navigation"
        self._running = False
        self._frame_id = 0

    def start(self):
        if not self._enabled:
            return
        cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self._window_name, self._win_w, self._win_h)
        self._running = True
        logger.info("Viewer started.")

    def update(
        self,
        frame: np.ndarray,
        pose=None,
        detections=None,
        cmd=None,
        nav_state: str = "stop",
        mode: str = "vo",
        slam_sim: bool = True,
        optimized_pose=None,
        keyframes=None
    ) -> bool:
        """
        Update the dashboard with new data.

        Returns:
            False if the user pressed 'q' to quit, True otherwise.
        """
        if not self._enabled or not self._running:
            return True

        self._fps_counter.tick()
        self._frame_id += 1

        # ── Update trajectory ────────────────────────────────────────────
        if pose is not None:
            pos = pose.position if hasattr(pose, "position") else pose
            self._trajectory_canvas.add_position(pos[0], pos[1], pos[2], optimized=False)
        
        if optimized_pose is not None:
            pos_opt = optimized_pose[:3, 3]
            self._trajectory_canvas.add_position(pos_opt[0], 0, pos_opt[2], optimized=True)
            
        if keyframes is not None:
            self._trajectory_canvas.set_keyframes(keyframes)

        # ── Resize camera frame ──────────────────────────────────────────
        cam_w = self._win_w - 300
        cam_h = 420
        cam_frame = cv2.resize(frame, (cam_w, cam_h))

        # ── Draw FPS on camera feed ──────────────────────────────────────
        fps = self._fps_counter.fps
        cv2.putText(cam_frame, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(cam_frame, f"Frame: {self._frame_id}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # ── Info panel ───────────────────────────────────────────────────
        pos_arr = None
        if pose is not None:
            pos_arr = pose.position if hasattr(pose, "position") else np.array(pose)
        info = self._info_panel.render(
            fps=fps,
            pose_position=pos_arr,
            nav_state=nav_state,
            nav_cmd=cmd,
            frame_id=self._frame_id,
            mode=mode,
            slam_sim=slam_sim,
        )

        # ── Trajectory canvas ────────────────────────────────────────────
        traj = self._trajectory_canvas.render()
        traj_resized = cv2.resize(traj, (self._win_w, 300))

        # ── Composite layout ─────────────────────────────────────────────
        top_row = np.zeros((cam_h, self._win_w, 3), dtype=np.uint8)
        top_row[:, :cam_w] = cam_frame
        info_h = min(cam_h, info.shape[0])
        top_row[:info_h, cam_w:cam_w + 300] = info[:info_h]

        dashboard = np.vstack([top_row, traj_resized])
        cv2.imshow(self._window_name, dashboard)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            logger.info("User pressed 'q' — stopping.")
            return False
        return True

    def save_trajectory_plot(self, path: str):
        """Save the trajectory as a matplotlib PNG."""
        self._trajectory_canvas.save_matplotlib(path)

    def stop(self):
        if self._enabled:
            cv2.destroyAllWindows()
        self._running = False
        logger.info("Viewer stopped.")

    @property
    def is_running(self) -> bool:
        return self._running
