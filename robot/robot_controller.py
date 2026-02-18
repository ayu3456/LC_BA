"""
Robot Controller Module
========================
Translates VelocityCommand objects into hardware signals.

Three backends:
  1. Mock  — logs commands to console (no hardware needed)
  2. Serial — sends commands over UART to a microcontroller
  3. ROS   — publishes geometry_msgs/Twist to /cmd_vel

Protocol (serial):
    Each command is a JSON line:
        {"linear": 0.3, "angular": -0.5, "ts": 1234567890.123}\n

Usage:
    controller = RobotController(config)
    controller.connect()
    controller.send_command(cmd)
    controller.disconnect()
"""

import json
import logging
import time
import threading
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Abstract Base
# ══════════════════════════════════════════════════════════════════════════════

class BaseController(ABC):
    """Abstract robot controller backend."""

    @abstractmethod
    def connect(self) -> bool: ...

    @abstractmethod
    def send_command(self, linear: float, angular: float): ...

    @abstractmethod
    def disconnect(self): ...

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()


# ══════════════════════════════════════════════════════════════════════════════
#  Mock Controller
# ══════════════════════════════════════════════════════════════════════════════

class MockController(BaseController):
    """
    Simulated robot controller.
    Logs all commands — no hardware required.
    """

    def __init__(self):
        self._connected = False
        self._cmd_count = 0
        self._last_linear = 0.0
        self._last_angular = 0.0

    def connect(self) -> bool:
        self._connected = True
        logger.info("Mock robot controller connected (simulation mode).")
        return True

    def send_command(self, linear: float, angular: float):
        self._last_linear = linear
        self._last_angular = angular
        self._cmd_count += 1
        logger.debug(
            f"[MOCK CMD #{self._cmd_count}] linear={linear:.3f} m/s, "
            f"angular={angular:.3f} rad/s"
        )

    def disconnect(self):
        self._connected = False
        logger.info(f"Mock controller disconnected. Total commands sent: {self._cmd_count}")

    @property
    def last_command(self):
        return self._last_linear, self._last_angular


# ══════════════════════════════════════════════════════════════════════════════
#  Serial Controller
# ══════════════════════════════════════════════════════════════════════════════

class SerialController(BaseController):
    """
    Send velocity commands over a serial (UART) connection.

    Expects a microcontroller that reads JSON lines, e.g.:
        {"linear": 0.3, "angular": -0.5, "ts": 1234567890.123}

    Compatible with Arduino / STM32 / ESP32 firmware that parses JSON.
    """

    def __init__(self, port: str, baud: int = 115200):
        self._port = port
        self._baud = baud
        self._serial = None
        self._lock = threading.Lock()

    def connect(self) -> bool:
        try:
            import serial
            self._serial = serial.Serial(self._port, self._baud, timeout=1.0)
            time.sleep(2.0)  # Allow Arduino to reset
            logger.info(f"Serial controller connected: {self._port} @ {self._baud} baud")
            return True
        except ImportError:
            logger.error("pyserial not installed. Run: pip install pyserial")
            return False
        except Exception as e:
            logger.error(f"Serial connection failed: {e}")
            return False

    def send_command(self, linear: float, angular: float):
        if self._serial is None or not self._serial.is_open:
            logger.warning("Serial port not open.")
            return
        payload = json.dumps({
            "linear": round(linear, 4),
            "angular": round(angular, 4),
            "ts": time.time(),
        }) + "\n"
        with self._lock:
            try:
                self._serial.write(payload.encode("utf-8"))
            except Exception as e:
                logger.error(f"Serial write error: {e}")

    def disconnect(self):
        if self._serial and self._serial.is_open:
            self.send_command(0.0, 0.0)  # Safety stop
            self._serial.close()
        logger.info("Serial controller disconnected.")


# ══════════════════════════════════════════════════════════════════════════════
#  ROS Controller
# ══════════════════════════════════════════════════════════════════════════════

class ROSController(BaseController):
    """
    Publish velocity commands to a ROS topic as geometry_msgs/Twist.

    Requires ROS Noetic + rospy installed.
    """

    def __init__(self, cmd_topic: str = "/cmd_vel", odom_topic: str = "/odom"):
        self._cmd_topic = cmd_topic
        self._odom_topic = odom_topic
        self._publisher = None
        self._node_initialized = False

    def connect(self) -> bool:
        try:
            import rospy
            from geometry_msgs.msg import Twist
            if not rospy.core.is_initialized():
                rospy.init_node("ar_drdo_navigator", anonymous=True)
            self._publisher = rospy.Publisher(
                self._cmd_topic, Twist, queue_size=10
            )
            self._Twist = Twist
            self._node_initialized = True
            logger.info(f"ROS controller connected. Publishing to {self._cmd_topic}")
            return True
        except ImportError:
            logger.error("rospy not found. Install ROS Noetic and source setup.bash.")
            return False
        except Exception as e:
            logger.error(f"ROS init failed: {e}")
            return False

    def send_command(self, linear: float, angular: float):
        if not self._node_initialized or self._publisher is None:
            return
        try:
            twist = self._Twist()
            twist.linear.x = linear
            twist.angular.z = angular
            self._publisher.publish(twist)
        except Exception as e:
            logger.error(f"ROS publish error: {e}")

    def disconnect(self):
        if self._publisher:
            self.send_command(0.0, 0.0)  # Safety stop
        logger.info("ROS controller disconnected.")


# ══════════════════════════════════════════════════════════════════════════════
#  Unified Robot Controller
# ══════════════════════════════════════════════════════════════════════════════

class RobotController:
    """
    Factory that selects the appropriate backend from config.

    Modes:
      - "mock"   → MockController (default, no hardware)
      - "serial" → SerialController
      - "ros"    → ROSController
    """

    def __init__(self, config: dict):
        robot_cfg = config.get("robot", {})
        mode = robot_cfg.get("mode", "mock").lower()

        if mode == "serial":
            port = robot_cfg.get("serial_port", "/dev/ttyUSB0")
            baud = robot_cfg.get("serial_baud", 115200)
            self._backend: BaseController = SerialController(port, baud)
        elif mode == "ros":
            cmd_topic = robot_cfg.get("ros_cmd_topic", "/cmd_vel")
            odom_topic = robot_cfg.get("ros_odom_topic", "/odom")
            self._backend = ROSController(cmd_topic, odom_topic)
        else:
            self._backend = MockController()

        self._mode = mode
        self._connected = False
        self._command_history = []
        logger.info(f"Robot controller mode: {mode}")

    def connect(self) -> bool:
        self._connected = self._backend.connect()
        return self._connected

    def send_command(self, cmd):
        """
        Send a VelocityCommand to the robot.

        Args:
            cmd: VelocityCommand object from navigator.py
        """
        if not self._connected:
            logger.warning("Controller not connected.")
            return
        self._backend.send_command(cmd.linear, cmd.angular)
        self._command_history.append({
            "ts": time.time(),
            "linear": cmd.linear,
            "angular": cmd.angular,
            "action": cmd.action,
        })
        # Keep last 1000 commands
        if len(self._command_history) > 1000:
            self._command_history.pop(0)

    def disconnect(self):
        self._backend.disconnect()
        self._connected = False

    def save_command_log(self, path: str):
        """Save command history to a JSON file."""
        import json
        with open(path, "w") as f:
            json.dump(self._command_history, f, indent=2)
        logger.info(f"Command log saved to {path} ({len(self._command_history)} entries)")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_connected(self) -> bool:
        return self._connected
