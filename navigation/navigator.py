"""
Navigation Module
==================
Implements reactive obstacle-avoidance navigation.

Decision logic:
  - Reads obstacle density from the detector (left / center / right).
  - Produces velocity commands (linear, angular) based on simple rules.
  - Supports configurable thresholds and speed limits.

Output:
    VelocityCommand(linear, angular) — ready to send to the robot controller.

Usage:
    nav = Navigator(config)
    cmd = nav.compute_command(detections, frame)
    print(cmd)  # VelocityCommand(linear=0.3, angular=-0.5)
"""

import logging
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VelocityCommand:
    """Robot velocity command."""
    linear: float   # m/s  (positive = forward)
    angular: float  # rad/s (positive = left turn)
    action: str = "forward"

    def __repr__(self):
        return (f"VelocityCommand(linear={self.linear:.3f} m/s, "
                f"angular={self.angular:.3f} rad/s, action='{self.action}')")


class Navigator:
    """
    Reactive navigator that converts obstacle detections into velocity commands.

    State machine:
        FORWARD  → move forward when path is clear
        TURN_LEFT  → turn left when right/center blocked
        TURN_RIGHT → turn right when left/center blocked
        STOP       → stop when all paths blocked
        REVERSE    → back up briefly when stuck
    """

    # State constants
    STATE_FORWARD = "forward"
    STATE_TURN_LEFT = "turn_left"
    STATE_TURN_RIGHT = "turn_right"
    STATE_STOP = "stop"
    STATE_REVERSE = "reverse"

    def __init__(self, config: dict):
        nav_cfg = config.get("navigation", {})
        self._enabled = nav_cfg.get("enabled", True)
        self._max_linear = nav_cfg.get("max_linear_speed", 0.5)
        self._max_angular = nav_cfg.get("max_angular_speed", 1.0)
        self._stop_dist = nav_cfg.get("obstacle_stop_distance", 0.5)
        self._turn_thresh = nav_cfg.get("turn_threshold", 0.3)
        self._fwd_thresh = nav_cfg.get("forward_threshold", 0.1)

        self._state = self.STATE_FORWARD
        self._state_start = time.time()
        self._reverse_duration = 1.0   # seconds to reverse
        self._turn_duration = 1.5      # seconds to turn

        self._last_cmd = VelocityCommand(0.0, 0.0, "stop")
        logger.info("Navigator initialised.")

    # ------------------------------------------------------------------ #
    #  Main API                                                            #
    # ------------------------------------------------------------------ #

    def compute_command(
        self,
        detections,           # List[Detection] from obstacle_detector
        frame: np.ndarray,
        detector=None,        # ObstacleDetector instance (for density)
    ) -> VelocityCommand:
        """
        Compute a velocity command from the current detections.

        Args:
            detections: List of Detection objects.
            frame:      Current BGR frame (for density calculation).
            detector:   ObstacleDetector instance (optional).

        Returns:
            VelocityCommand.
        """
        if not self._enabled:
            return VelocityCommand(0.0, 0.0, "disabled")

        # Get danger density per zone
        if detector is not None:
            left, center, right = detector.get_danger_density(frame, detections)
        else:
            left, center, right = self._estimate_density(detections, frame)

        cmd = self._state_machine(left, center, right)
        self._last_cmd = cmd
        return cmd

    # ------------------------------------------------------------------ #
    #  State Machine                                                       #
    # ------------------------------------------------------------------ #

    def _state_machine(
        self, left: float, center: float, right: float
    ) -> VelocityCommand:
        """Simple reactive state machine."""
        now = time.time()
        elapsed = now - self._state_start

        all_clear = left < self._fwd_thresh and center < self._fwd_thresh and right < self._fwd_thresh
        center_blocked = center > self._turn_thresh
        left_blocked = left > self._turn_thresh
        right_blocked = right > self._turn_thresh
        all_blocked = left_blocked and center_blocked and right_blocked

        # ── REVERSE ─────────────────────────────────────────────────────
        if self._state == self.STATE_REVERSE:
            if elapsed < self._reverse_duration:
                return VelocityCommand(-self._max_linear * 0.3, 0.0, "reverse")
            else:
                self._transition(self.STATE_TURN_LEFT)

        # ── TURN_LEFT ───────────────────────────────────────────────────
        if self._state == self.STATE_TURN_LEFT:
            if elapsed < self._turn_duration:
                return VelocityCommand(0.0, self._max_angular * 0.7, "turn_left")
            else:
                self._transition(self.STATE_FORWARD)

        # ── TURN_RIGHT ──────────────────────────────────────────────────
        if self._state == self.STATE_TURN_RIGHT:
            if elapsed < self._turn_duration:
                return VelocityCommand(0.0, -self._max_angular * 0.7, "turn_right")
            else:
                self._transition(self.STATE_FORWARD)

        # ── Decision logic ───────────────────────────────────────────────
        if all_blocked:
            if self._state != self.STATE_REVERSE:
                logger.info("All paths blocked — reversing.")
                self._transition(self.STATE_REVERSE)
            return VelocityCommand(-self._max_linear * 0.3, 0.0, "reverse")

        if all_clear:
            if self._state != self.STATE_FORWARD:
                logger.info("Path clear — moving forward.")
                self._transition(self.STATE_FORWARD)
            speed = self._max_linear * (1.0 - center * 0.5)
            return VelocityCommand(speed, 0.0, "forward")

        if center_blocked or right_blocked:
            if self._state != self.STATE_TURN_LEFT:
                logger.info(f"Obstacle right/center (L={left:.2f} C={center:.2f} R={right:.2f}) — turning left.")
                self._transition(self.STATE_TURN_LEFT)
            return VelocityCommand(0.0, self._max_angular * 0.7, "turn_left")

        if left_blocked:
            if self._state != self.STATE_TURN_RIGHT:
                logger.info(f"Obstacle left (L={left:.2f}) — turning right.")
                self._transition(self.STATE_TURN_RIGHT)
            return VelocityCommand(0.0, -self._max_angular * 0.7, "turn_right")

        # Partial obstacle — slow down and steer away
        steer = (left - right) * self._max_angular * 0.5
        speed = self._max_linear * (1.0 - max(left, center, right))
        return VelocityCommand(max(0.05, speed), steer, "avoid")

    def _transition(self, new_state: str):
        self._state = new_state
        self._state_start = time.time()

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    def _estimate_density(
        self,
        detections,
        frame: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Estimate left/center/right density without a detector instance."""
        if not detections:
            return 0.0, 0.0, 0.0
        h, w = frame.shape[:2]
        third = w // 3
        left = center = right = 0.0
        for d in detections:
            if not d.is_danger:
                continue
            cx = d.center[0]
            norm = d.area / (w * h)
            if cx < third:
                left += norm
            elif cx < 2 * third:
                center += norm
            else:
                right += norm
        return min(left, 1.0), min(center, 1.0), min(right, 1.0)

    # ------------------------------------------------------------------ #
    #  Properties                                                          #
    # ------------------------------------------------------------------ #

    @property
    def state(self) -> str:
        return self._state

    @property
    def last_command(self) -> VelocityCommand:
        return self._last_cmd

    def stop(self) -> VelocityCommand:
        """Return a stop command."""
        self._transition(self.STATE_STOP)
        return VelocityCommand(0.0, 0.0, "stop")
