"""
AR-DRDO Live Camera Pipeline
==============================
Opens your webcam, detects ORB features, runs Visual Odometry,
detects obstacles, and shows a rich real-time dashboard.

Controls:
  Q  — quit
  R  — reset VO
  S  — save screenshot
  F  — toggle feature overlay
  T  — toggle trajectory panel

Run:
    python scripts/live_camera_run.py
    python scripts/live_camera_run.py --camera 1   # alternate device
"""

import sys, os, time, argparse, logging
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("live_run")

# ── Load config ──────────────────────────────────────────────
with open("configs/config.yaml") as f:
    CONFIG = yaml.safe_load(f)

CONFIG["visualization"]["enabled"] = False   # we draw manually
CONFIG["navigation"]["enabled"] = True


# ══════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════

def open_camera(device: int, w: int = 640, h: int = 480):
    """Try to open the webcam; return cap or None."""
    for backend in [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]:
        cap = cv2.VideoCapture(device, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, 30)
            # Warm-up: read a few frames so macOS permission dialog fires
            for _ in range(5):
                cap.read()
            ret, frame = cap.read()
            if ret and frame is not None:
                log.info(f"Camera {device} opened via backend {backend}: "
                         f"{int(cap.get(3))}x{int(cap.get(4))}")
                return cap
            cap.release()
    return None


class FPS:
    def __init__(self, n=30):
        self._t = []
        self._n = n
    def tick(self):
        self._t.append(time.time())
        if len(self._t) > self._n:
            self._t.pop(0)
    @property
    def value(self):
        if len(self._t) < 2:
            return 0.0
        return (len(self._t) - 1) / (self._t[-1] - self._t[0])


class TrajectoryMini:
    """Tiny top-down trajectory canvas drawn with OpenCV."""
    def __init__(self, size=260):
        self.size = size
        self.pts = []          # list of (x, z) world coords
        self.margin = 20

    def add(self, x, y, z):
        self.pts.append((float(x), float(z)))
        if len(self.pts) > 800:
            self.pts.pop(0)

    def render(self):
        s = self.size
        img = np.zeros((s, s, 3), dtype=np.uint8)
        img[:] = (12, 14, 22)
        # grid
        for i in range(0, s, 30):
            cv2.line(img, (i, 0), (i, s), (28, 32, 48), 1)
            cv2.line(img, (0, i), (s, i), (28, 32, 48), 1)

        if len(self.pts) < 2:
            cv2.putText(img, "Collecting...", (10, s//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80,80,80), 1)
            return img

        xs = [p[0] for p in self.pts]
        zs = [p[1] for p in self.pts]
        xr = max(max(xs)-min(xs), 0.01)
        zr = max(max(zs)-min(zs), 0.01)
        m  = self.margin

        def px(x, z):
            px_ = int(m + (x - min(xs)) / xr * (s - 2*m))
            py_ = int(m + (z - min(zs)) / zr * (s - 2*m))
            return px_, py_

        pts_px = [px(x, z) for x, z in self.pts]
        n = len(pts_px)
        for i in range(1, n):
            a = i / n
            col = (int(50+150*a), int(200*a), int(255*(1-a)))
            cv2.line(img, pts_px[i-1], pts_px[i], col, 2)

        cv2.circle(img, pts_px[0],  5, (0,255,0),  -1)
        cv2.circle(img, pts_px[-1], 7, (0,100,255), -1)
        cv2.circle(img, pts_px[-1], 7, (255,255,255), 1)

        cv2.putText(img, "TRAJECTORY", (4, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160,160,160), 1)
        cv2.putText(img, f"{n} pts", (4, s-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (80,80,80), 1)
        return img


def draw_features(frame, kps, color=(0, 255, 80)):
    """Draw ORB keypoints as small circles."""
    out = frame.copy()
    for kp in kps:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        r = max(2, int(kp.size / 4))
        cv2.circle(out, (x, y), r, color, 1)
        cv2.circle(out, (x, y), 1, color, -1)
    return out


def draw_info_panel(frame, fps, pose, nav_cmd, n_feats, n_obstacles,
                    frame_id, slam_sim, nav_state):
    """Overlay HUD on the camera frame."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 36), (10, 12, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # FPS
    fps_color = (0, 255, 80) if fps > 15 else (0, 100, 255)
    cv2.putText(frame, f"FPS {fps:.1f}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, fps_color, 2)

    # Frame counter
    cv2.putText(frame, f"Frame #{frame_id}", (110, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)

    # Features
    cv2.putText(frame, f"Feats: {n_feats}", (250, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100,220,255), 1)

    # Obstacles
    obs_col = (0,0,255) if n_obstacles > 0 else (0,200,80)
    cv2.putText(frame, f"Obs: {n_obstacles}", (380, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, obs_col, 1)

    # SLAM badge
    slam_txt = "SLAM:SIM" if slam_sim else "SLAM:ON"
    slam_col = (0,140,255) if slam_sim else (0,255,120)
    cv2.putText(frame, slam_txt, (w-130, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, slam_col, 1)

    # Nav state badge (bottom-left)
    state_colors = {
        "forward":    (0, 220, 80),
        "turn_left":  (0, 200, 255),
        "turn_right": (0, 200, 255),
        "reverse":    (0, 100, 255),
        "stop":       (0, 0, 255),
        "avoid":      (0, 200, 180),
        "disabled":   (80, 80, 80),
    }
    sc = state_colors.get(nav_state, (200,200,200))
    nav_label = f"NAV: {nav_state.upper()}"
    cv2.rectangle(frame, (0, h-30), (200, h), (10,12,20), -1)
    cv2.putText(frame, nav_label, (6, h-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, sc, 2)

    # Velocity bar (bottom-right)
    if nav_cmd:
        bar_x = w - 160
        bar_y = h - 28
        # Linear speed bar
        lv = max(0, min(1, nav_cmd.linear / 0.5))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x+120, bar_y+10), (30,30,30), -1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(120*lv), bar_y+10), (0,200,80), -1)
        cv2.putText(frame, f"Lin {nav_cmd.linear:.2f}", (bar_x, bar_y-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160,160,160), 1)
        # Angular bar (centered)
        av = (nav_cmd.angular + 1.0) / 2.0
        cv2.rectangle(frame, (bar_x, bar_y+14), (bar_x+120, bar_y+22), (30,30,30), -1)
        cv2.rectangle(frame, (bar_x+60, bar_y+14),
                      (bar_x+60+int(60*(nav_cmd.angular/1.0)), bar_y+22),
                      (0,150,255), -1)
        cv2.putText(frame, f"Ang {nav_cmd.angular:.2f}", (bar_x, bar_y+34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160,160,160), 1)

    # Pose (right side)
    if pose is not None:
        p = pose.position
        lines = [
            f"X: {p[0]:+.3f}",
            f"Y: {p[1]:+.3f}",
            f"Z: {p[2]:+.3f}",
        ]
        for i, ln in enumerate(lines):
            cv2.putText(frame, ln, (w-110, 60 + i*20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,255), 1)
        cv2.putText(frame, "POSE (m)", (w-110, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120,120,180), 1)

    return frame


def build_dashboard(cam_frame, traj_canvas, show_traj):
    """Composite camera + trajectory side-by-side."""
    if not show_traj:
        return cam_frame
    h, w = cam_frame.shape[:2]
    ts = traj_canvas.size
    # Resize traj canvas to match frame height
    traj_img = cv2.resize(traj_canvas, (ts, h))
    return np.hstack([cam_frame, traj_img])


# ══════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width",  type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    # ── Open camera ─────────────────────────────────────────
    log.info(f"Opening camera {args.camera} …")
    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        log.error(
            "\n"
            "  ❌  Could not open camera.\n"
            "  On macOS you must grant Terminal/IDE camera access:\n"
            "    System Settings → Privacy & Security → Camera\n"
            "    → Enable for Terminal (or your IDE)\n"
            "  Then re-run this script.\n"
        )
        sys.exit(1)

    # ── Init modules ────────────────────────────────────────
    from vo.visual_odometry import VisualOdometry
    from slam.orbslam_wrapper import ORBSLAMWrapper
    from detection.obstacle_detector import ObstacleDetector
    from navigation.navigator import Navigator
    from robot.robot_controller import RobotController

    vo       = VisualOdometry(CONFIG)
    slam     = ORBSLAMWrapper(CONFIG["slam"])
    detector = ObstacleDetector(CONFIG)
    nav      = Navigator(CONFIG)
    robot    = RobotController(CONFIG)
    robot.connect()
    slam.start()

    orb = cv2.ORB_create(nfeatures=1500)

    fps_counter = FPS()
    traj        = TrajectoryMini(size=260)

    show_feats = True
    show_traj  = True
    frame_id   = 0
    pose       = None
    nav_cmd    = None
    start_time = time.time()

    WIN = "AR-DRDO | Live Navigation  [Q=quit  R=reset  S=save  F=features  T=trajectory]"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, args.width + (260 if show_traj else 0), args.height)

    log.info("Pipeline running. Press Q in the window to quit.")
    log.info(f"SLAM: {'SIMULATION' if slam.is_simulation else 'ACTIVE'}")

    os.makedirs("output/screenshots", exist_ok=True)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                log.warning("Frame grab failed — retrying …")
                time.sleep(0.05)
                continue

            ts = time.time() - start_time
            frame_id += 1
            fps_counter.tick()

            # ── ORB feature detection (for display) ─────────
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kps, _ = orb.detectAndCompute(gray, None)

            # ── Visual Odometry ──────────────────────────────
            pose = vo.process_frame(frame, ts) or pose

            # ── SLAM (simulation) ────────────────────────────
            slam.process_frame(frame, ts)

            # ── Obstacle detection ───────────────────────────
            detections = detector.detect(frame)

            # ── Navigation ───────────────────────────────────
            nav_cmd = nav.compute_command(detections, frame, detector)
            robot.send_command(nav_cmd)

            # ── Update trajectory ────────────────────────────
            if pose is not None:
                traj.add(*pose.position)

            # ── Draw feature overlay ─────────────────────────
            display = draw_features(frame, kps) if show_feats else frame.copy()

            # ── Draw obstacle boxes ──────────────────────────
            display = detector.draw(display, detections, show_density=True)

            # ── Draw HUD ─────────────────────────────────────
            display = draw_info_panel(
                display,
                fps=fps_counter.value,
                pose=pose,
                nav_cmd=nav_cmd,
                n_feats=len(kps),
                n_obstacles=len(detections),
                frame_id=frame_id,
                slam_sim=slam.is_simulation,
                nav_state=nav.state,
            )

            # ── Compose dashboard ─────────────────────────────
            traj_img = traj.render()
            dashboard = build_dashboard(display, traj_img, show_traj)

            cv2.imshow(WIN, dashboard)

            # ── Console log every 30 frames ──────────────────
            if frame_id % 30 == 0:
                pos_str = "N/A"
                if pose:
                    p = pose.position
                    pos_str = f"({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})"
                log.info(
                    f"Frame {frame_id:4d} | FPS {fps_counter.value:5.1f} | "
                    f"Feats {len(kps):4d} | Obs {len(detections):3d} | "
                    f"Nav {nav.state:12s} | Pos {pos_str}"
                )

            # ── Key handling ──────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                log.info("Quit key pressed.")
                break
            elif key == ord("r"):
                vo.reset()
                traj.pts.clear()
                pose = None
                log.info("VO reset.")
            elif key == ord("s"):
                path = f"output/screenshots/frame_{frame_id:06d}.png"
                cv2.imwrite(path, dashboard)
                log.info(f"Screenshot saved: {path}")
            elif key == ord("f"):
                show_feats = not show_feats
                log.info(f"Feature overlay: {'ON' if show_feats else 'OFF'}")
            elif key == ord("t"):
                show_traj = not show_traj
                new_w = args.width + (260 if show_traj else 0)
                cv2.resizeWindow(WIN, new_w, args.height)
                log.info(f"Trajectory panel: {'ON' if show_traj else 'OFF'}")

    except KeyboardInterrupt:
        log.info("Interrupted.")
    finally:
        # ── Save outputs ─────────────────────────────────────
        log.info("Saving outputs …")
        os.makedirs("output/trajectories", exist_ok=True)

        traj_poses = vo.get_trajectory()
        if traj_poses:
            with open("output/trajectories/live_trajectory.txt", "w") as f:
                f.write("# timestamp tx ty tz qx qy qz qw\n")
                for p in traj_poses:
                    x, y, z = p.position
                    f.write(f"{p.timestamp:.6f} {x:.6f} {y:.6f} {z:.6f} "
                            f"0 0 0 1\n")
            log.info(f"Trajectory saved ({len(traj_poses)} poses).")

        robot.disconnect()
        slam.stop()
        cap.release()
        cv2.destroyAllWindows()

        elapsed = time.time() - start_time
        log.info(
            f"\n{'='*55}\n"
            f"  Session complete\n"
            f"  Frames processed : {frame_id}\n"
            f"  Duration         : {elapsed:.1f}s\n"
            f"  Avg FPS          : {frame_id/elapsed:.1f}\n"
            f"  VO poses         : {len(traj_poses)}\n"
            f"{'='*55}"
        )


if __name__ == "__main__":
    main()
