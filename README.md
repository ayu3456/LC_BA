# AR-DRDO: Autonomous Robot Navigation using Visual Odometry & SLAM (Python)

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Platform](https://img.shields.io/badge/Platform-Ubuntu%2020.04-orange?logo=ubuntu)

**A complete, Python-first autonomous navigation system using Visual Odometry and ORB-SLAM3.**

</div>

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Installation](#installation)
  - [Ubuntu 20.04 Setup](#ubuntu-2004-setup)
  - [ORB-SLAM3 Installation](#orb-slam3-installation)
  - [Optional Dependencies](#optional-dependencies)
- [Usage](#usage)
  - [Run with Webcam](#run-with-webcam)
  - [Run with Video File](#run-with-video-file)
  - [Run with EuRoC Dataset](#run-with-euroc-dataset)
  - [Run SLAM Mode](#run-slam-mode)
  - [Headless Mode](#headless-mode)
- [Module Documentation](#module-documentation)
- [Configuration](#configuration)
- [Camera Calibration](#camera-calibration)
- [Evaluation](#evaluation)
- [ROS Integration](#ros-integration)
- [Troubleshooting](#troubleshooting)

---

## Overview

AR-DRDO is a **Python-first** autonomous robot navigation system that:

1. 📷 **Captures live video** from webcam, video file, or dataset
2. 🗺️ **Estimates motion** using pure-Python Visual Odometry (ORB features + Essential Matrix)
3. 🤖 **Runs ORB-SLAM3** via a Python subprocess wrapper (no C++ required)
4. 🚧 **Detects obstacles** using OpenCV background subtraction or YOLO
5. 🧭 **Navigates autonomously** with a reactive state-machine planner
6. 📊 **Visualizes** trajectory, map, and robot pose in real-time

### Key Design Principles

| Principle | Implementation |
|-----------|----------------|
| **Python-first** | All logic in Python; ORB-SLAM3 via subprocess |
| **Modular** | Each module is independently usable |
| **No-hardware fallback** | Synthetic camera mode for testing |
| **Graceful degradation** | SLAM simulation if binary not found |
| **Multithreaded** | Camera thread + processing thread |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        main.py (Pipeline)                        │
└──────────┬──────────────────────────────────────────────────────┘
           │
    ┌──────▼──────┐    ┌──────────────┐    ┌──────────────────┐
    │   Camera    │    │  Visual VO   │    │  ORB-SLAM3       │
    │  Interface  │───▶│  (Python)    │    │  Wrapper         │
    │             │    │  ORB+RANSAC  │    │  (subprocess)    │
    └─────────────┘    └──────┬───────┘    └────────┬─────────┘
                              │                     │
                    ┌─────────▼─────────────────────▼──────────┐
                    │            Pose Estimator                  │
                    │         (VOPose / Pose3D)                  │
                    └──────────────────┬────────────────────────┘
                                       │
          ┌────────────────────────────┼────────────────────────┐
          │                            │                        │
   ┌──────▼──────┐            ┌────────▼───────┐      ┌────────▼───────┐
   │  Obstacle   │            │   Navigator    │      │  Visualization  │
   │  Detector   │───density──▶  (State Machine│      │   Dashboard     │
   │  CV / YOLO  │            │  forward/turn) │      │  (OpenCV+MPL)   │
   └─────────────┘            └────────┬───────┘      └────────────────┘
                                       │
                              ┌────────▼───────┐
                              │ Robot Controller│
                              │ mock/serial/ROS │
                              └────────────────┘
```

---

## Project Structure

```
AR_DRDO/
├── main.py                    # Main entry point
├── requirements.txt           # Python dependencies
├── README.md
│
├── slam/
│   └── orbslam_wrapper.py     # ORB-SLAM3 Python wrapper (subprocess)
│
├── vo/
│   └── visual_odometry.py     # Pure-Python VO (ORB + Essential Matrix)
│
├── camera/
│   └── camera_interface.py    # Webcam / Video / EuRoC / Synthetic
│
├── detection/
│   └── obstacle_detector.py   # OpenCV + optional YOLO detection
│
├── navigation/
│   └── navigator.py           # Reactive obstacle avoidance
│
├── robot/
│   └── robot_controller.py    # Mock / Serial / ROS backends
│
├── visualization/
│   └── viewer.py              # Real-time OpenCV dashboard
│
├── evaluation/
│   └── metrics.py             # ATE / RPE trajectory evaluation
│
├── configs/
│   ├── config.yaml            # Main system configuration
│   └── orbslam3_mono.yaml     # ORB-SLAM3 camera config
│
├── scripts/
│   ├── calibrate_camera.py    # Camera calibration tool
│   ├── download_euroc.py      # EuRoC dataset downloader
│   └── install_orbslam3.py    # ORB-SLAM3 build automation
│
├── logs/                      # Runtime logs
└── output/
    ├── trajectories/          # Saved trajectory files
    └── maps/                  # Map outputs
```

---

## Quick Start

```bash
# 1. Clone / navigate to project
cd /path/to/AR_DRDO

# 2. Create virtual environment
python3 -m venv venv && source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run with synthetic camera (no hardware needed)
python main.py

# 5. Run with webcam
python main.py --camera 0

# 6. Run with video file
python main.py --video path/to/video.mp4
```

---

## Installation

### Ubuntu 20.04 Setup

```bash
# System packages
sudo apt-get update
sudo apt-get install -y \
    python3.8 python3.8-dev python3-pip python3-venv \
    libopencv-dev python3-opencv \
    build-essential cmake git \
    libgl1-mesa-glx libglib2.0-0

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### ORB-SLAM3 Installation

ORB-SLAM3 is **optional** — the system runs in simulation mode without it.

#### Automated Installation (Recommended)

```bash
# Install ORB-SLAM3 automatically
python scripts/install_orbslam3.py --prefix /opt/ORB_SLAM3

# Verify installation
python scripts/install_orbslam3.py --check
```

#### Manual Installation

```bash
# 1. Install dependencies
sudo apt-get install -y \
    libopencv-dev libeigen3-dev libglew-dev \
    libboost-all-dev libssl-dev

# 2. Install Pangolin (optional viewer)
git clone https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && mkdir build && cd build
cmake .. && make -j$(nproc) && sudo make install
cd ../..

# 3. Clone ORB-SLAM3
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git /opt/ORB_SLAM3
cd /opt/ORB_SLAM3

# 4. Extract vocabulary
cd Vocabulary && tar -xzf ORBvoc.txt.tar.gz && cd ..

# 5. Build
chmod +x build.sh && ./build.sh

# 6. Update config.yaml
# Set slam.orbslam3_path: /opt/ORB_SLAM3
# Set slam.vocabulary_path: /opt/ORB_SLAM3/Vocabulary/ORBvoc.txt
```

### Optional Dependencies

```bash
# YOLO obstacle detection
pip install ultralytics

# Serial robot control
pip install pyserial

# Intel RealSense
pip install pyrealsense2

# 3D visualization
pip install open3d

# GPU acceleration (CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# ROS Noetic (Ubuntu 20.04)
sudo apt-get install ros-noetic-rospy ros-noetic-geometry-msgs
```

---

## Usage

### Run with Webcam

```bash
# Visual Odometry mode (default)
python main.py --camera 0

# SLAM mode (requires ORB-SLAM3)
python main.py --camera 0 --mode slam

# Custom config
python main.py --camera 0 --config configs/config.yaml
```

### Run with Video File

```bash
python main.py --video /path/to/footage.mp4
python main.py --video /path/to/footage.mp4 --mode slam
```

### Run with EuRoC Dataset

```bash
# Download dataset first
python scripts/download_euroc.py --sequence MH_01_easy --dest data/euroc

# Run with dataset
python main.py --dataset data/euroc/MH_01_easy
```

### Run SLAM Mode

```bash
# Ensure ORB-SLAM3 is installed and config.yaml is updated
python main.py --camera 0 --mode slam
```

### Headless Mode

```bash
# No visualization window (for servers/embedded systems)
python main.py --camera 0 --no-viz

# Disable navigation commands too
python main.py --camera 0 --no-viz --no-nav
```

### All CLI Options

```
python main.py [OPTIONS]

Options:
  --config PATH        YAML config file (default: configs/config.yaml)
  --camera INT         Webcam device index (e.g. 0)
  --video PATH         Path to video file
  --dataset PATH       Path to EuRoC dataset directory
  --mode {vo,slam}     Processing mode (default: vo)
  --output PATH        Output directory for results
  --no-viz             Disable visualization
  --no-nav             Disable navigation commands
  --log-level LEVEL    Logging verbosity (DEBUG/INFO/WARNING/ERROR)
```

---

## Module Documentation

### 1. SLAM Wrapper (`slam/orbslam_wrapper.py`)

Interfaces with ORB-SLAM3 via subprocess. No C++ required.

```python
from slam.orbslam_wrapper import ORBSLAMWrapper

wrapper = ORBSLAMWrapper(config["slam"])
wrapper.start()

for frame, ts in camera:
    pose = wrapper.process_frame(frame, ts)  # Returns Pose3D or None

trajectory = wrapper.get_trajectory()        # List[Pose3D]
wrapper.save_trajectory("output/slam_traj.txt")
wrapper.stop()
```

**Simulation mode**: If ORB-SLAM3 binary is not found, the wrapper automatically generates synthetic poses so the rest of the pipeline continues to work.

### 2. Visual Odometry (`vo/visual_odometry.py`)

Pure-Python VO using ORB features and Essential Matrix decomposition.

```python
from vo.visual_odometry import VisualOdometry

vo = VisualOdometry(config)

for frame, ts in camera:
    pose = vo.process_frame(frame, ts)  # Returns VOPose or None
    if pose:
        print(f"Position: {pose.position}")

trajectory = vo.get_trajectory()  # List[VOPose]
```

### 3. Camera Interface (`camera/camera_interface.py`)

```python
from camera.camera_interface import CameraInterface

# Webcam
config["camera"]["source"] = "webcam"
config["camera"]["device_id"] = 0

# Video file
config["camera"]["source"] = "video"
config["camera"]["video_path"] = "video.mp4"

# EuRoC dataset
config["camera"]["source"] = "dataset"
config["camera"]["dataset_path"] = "data/euroc/MH_01_easy"

# Synthetic (no hardware)
config["camera"]["source"] = "synthetic"

cam = CameraInterface(config)
cam.open()
for frame, timestamp in cam:
    process(frame, timestamp)
cam.release()
```

### 4. Obstacle Detector (`detection/obstacle_detector.py`)

```python
from detection.obstacle_detector import ObstacleDetector

detector = ObstacleDetector(config)
detections = detector.detect(frame)

for d in detections:
    print(f"{d.label}: ({d.x},{d.y},{d.w},{d.h}) danger={d.is_danger}")

annotated = detector.draw(frame, detections)
left, center, right = detector.get_danger_density(frame, detections)
```

### 5. Navigator (`navigation/navigator.py`)

```python
from navigation.navigator import Navigator

nav = Navigator(config)
cmd = nav.compute_command(detections, frame, detector)
print(cmd)  # VelocityCommand(linear=0.3, angular=-0.5, action='forward')
```

### 6. Robot Controller (`robot/robot_controller.py`)

```python
from robot.robot_controller import RobotController

# Modes: "mock" | "serial" | "ros"
config["robot"]["mode"] = "mock"

robot = RobotController(config)
robot.connect()
robot.send_command(cmd)  # VelocityCommand object
robot.disconnect()
```

### 7. Viewer (`visualization/viewer.py`)

```python
from visualization.viewer import Viewer

viewer = Viewer(config)
viewer.start()

running = viewer.update(
    frame=frame,
    pose=pose,
    detections=detections,
    cmd=cmd,
    nav_state="forward",
    mode="vo",
    slam_sim=True,
)
if not running:
    break  # User pressed 'q'

viewer.save_trajectory_plot("output/trajectory.png")
viewer.stop()
```

### 8. Evaluator (`evaluation/metrics.py`)

```python
from evaluation.metrics import TrajectoryEvaluator

evaluator = TrajectoryEvaluator(config)
result = evaluator.evaluate(
    estimated_poses=vo.get_trajectory(),
    gt_path="data/ground_truth.txt"
)
print(result)
evaluator.plot(result, vo.get_trajectory(), output_dir="output")
```

---

## Configuration

Edit `configs/config.yaml` to customize the system:

```yaml
system:
  mode: "vo"          # "vo" or "slam"

camera:
  source: "webcam"    # webcam | video | dataset | synthetic
  device_id: 0
  calibration:
    fx: 458.654       # Focal length X
    fy: 457.296       # Focal length Y
    cx: 367.215       # Principal point X
    cy: 248.375       # Principal point Y

visual_odometry:
  feature_detector: "ORB"   # ORB | SIFT | AKAZE
  n_features: 2000
  matcher: "BF"             # BF | FLANN

slam:
  orbslam3_path: "/opt/ORB_SLAM3"
  mode: "monocular"

detection:
  method: "opencv"    # opencv | yolo
  yolo_model: "yolov8n.pt"

navigation:
  max_linear_speed: 0.5
  max_angular_speed: 1.0

robot:
  mode: "mock"        # mock | serial | ros
  serial_port: "/dev/ttyUSB0"
```

---

## Camera Calibration

For accurate VO/SLAM, calibrate your camera:

```bash
# Print a checkerboard: https://calib.io/pages/camera-calibration-pattern-generator
# Use a 9×6 inner corners pattern

# Interactive calibration (press SPACE to capture)
python scripts/calibrate_camera.py --device 0 --rows 9 --cols 6 --size 25

# From existing images
python scripts/calibrate_camera.py --images /path/to/calib_images/

# Output is saved to configs/camera_calib.yaml
# Copy the values into configs/config.yaml under camera.calibration
```

---

## Evaluation

Compare your trajectory against ground truth:

```bash
# Download EuRoC ground truth
python scripts/download_euroc.py --sequence MH_01_easy

# Run with evaluation enabled
# Edit configs/config.yaml:
#   evaluation.enabled: true
#   evaluation.ground_truth_path: data/euroc/MH_01_easy/mav0/state_groundtruth_estimate0/data.csv

python main.py --dataset data/euroc/MH_01_easy

# Results saved to output/evaluation.txt and output/evaluation.png
```

---

## ROS Integration

```bash
# Source ROS
source /opt/ros/noetic/setup.bash

# Set robot mode to ROS in config.yaml
# robot.mode: ros
# robot.ros_cmd_topic: /cmd_vel

# Run the system
python main.py --camera 0

# In another terminal, visualize in RViz
rosrun rviz rviz
```

---

## Troubleshooting

### Camera not found
```bash
# List available cameras
ls /dev/video*
# Try different device IDs: --camera 1, --camera 2
```

### Too few features / tracking lost
```bash
# Increase features in config.yaml
visual_odometry:
  n_features: 3000
  min_matches: 5
```

### ORB-SLAM3 not found (simulation mode)
```bash
# Check installation
python scripts/install_orbslam3.py --check

# Update config.yaml with correct paths
slam:
  orbslam3_path: /opt/ORB_SLAM3
  vocabulary_path: /opt/ORB_SLAM3/Vocabulary/ORBvoc.txt
```

### Low FPS
```bash
# Reduce resolution in config.yaml
camera:
  width: 320
  height: 240

# Reduce features
visual_odometry:
  n_features: 500

# Disable visualization
python main.py --camera 0 --no-viz
```

### YOLO not working
```bash
pip install ultralytics
# Set in config.yaml:
detection:
  method: yolo
  yolo_model: yolov8n.pt  # Downloads automatically on first run
```

---

## Output Files

After running, check the `output/` directory:

```
output/
├── trajectories/
│   ├── trajectory.txt        # VO trajectory (TUM format)
│   ├── slam_trajectory.txt   # SLAM trajectory (if enabled)
│   └── trajectory.png        # Matplotlib trajectory plot
├── command_log.json          # Robot command history
└── evaluation.txt            # ATE/RPE metrics (if enabled)
    evaluation.png            # Evaluation plots
```

---

## License

MIT License — free for academic and commercial use.

---

## Citation

If you use this project in research, please cite:

```bibtex
@software{ar_drdo_nav,
  title  = {AR-DRDO: Autonomous Robot Navigation using Visual Odometry and SLAM},
  year   = {2026},
  note   = {Python-first autonomous navigation with ORB-SLAM3 integration}
}
```
