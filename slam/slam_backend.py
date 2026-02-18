"""
SLAM Backend Orchestrator
=========================
Coordinates keyframe management, loop detection, and pose graph optimization.
Runs in a background thread to avoid blocking the VO frontend.
"""

import threading
import queue
import time
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

from .keyframe_manager import KeyframeManager, Keyframe
from .loop_detector import LoopDetector
from .pose_graph import PoseGraph
from .bundle_adjustment import BundleAdjustment

logger = logging.getLogger(__name__)

class SLAMBackend(threading.Thread):
    """Orchestrates the SLAM backend components in a separate thread."""
    
    def __init__(self, config: dict):
        super().__init__(name="SLAMBackend", daemon=True)
        self.config = config
        self.backend_config = config.get("slam_backend", {})
        
        self.kf_manager = KeyframeManager(config)
        self.loop_detector = LoopDetector(config)
        self.pose_graph = PoseGraph(config)
        self.ba = BundleAdjustment(config)
        
        self.input_queue = queue.Queue(maxsize=100)
        self.output_queue = queue.Queue(maxsize=100)
        
        self.stop_event = threading.Event()
        self.all_poses: Dict[int, np.ndarray] = {}  # Normalized ID -> Pose
        self.optimized_poses: Dict[int, np.ndarray] = {}
        
        self.last_optimized_kf_id = -1
        self.new_kf_counter = 0
        self.opt_interval = self.backend_config.get("optimization_interval", 10)
        
        # Camera Intrinsics
        calib = config.get("camera", {}).get("calibration", {})
        self.K = np.eye(3)
        self.K[0, 0] = calib.get("fx", 458.0)
        self.K[1, 1] = calib.get("fy", 457.0)
        self.K[0, 2] = calib.get("cx", 320.0)
        self.K[1, 2] = calib.get("cy", 240.0)

    def add_frame(self, frame_id: int, timestamp: float, pose: np.ndarray, 
                  keypoints: list, descriptors: np.ndarray, image: Optional[np.ndarray] = None):
        """Called by the frontend to push data to the backend."""
        try:
            self.input_queue.put_nowait((frame_id, timestamp, pose, keypoints, descriptors, image))
        except queue.Full:
            logger.warning("SLAM Backend input queue full, dropping frame.")

    def get_optimized_pose(self, frame_id: int) -> Optional[np.ndarray]:
        """Returns the most recent optimized pose for a frame (if available)."""
        return self.optimized_poses.get(frame_id)

    def run(self):
        """Main backend loop."""
        logger.info("SLAM Backend thread started.")
        
        while not self.stop_event.is_set():
            try:
                # Get data from queue
                try:
                    data = self.input_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                
                frame_id, ts, pose, kps, des, img = data
                
                # Check for keyframe creation
                last_kf = self.kf_manager.get_last_keyframe()
                
                # Construct 4x4 pose for last_kf
                last_pose_mat = None
                if last_kf:
                    last_pose_mat = np.eye(4)
                    last_pose_mat[:3, :3] = last_kf.rotation
                    last_pose_mat[:3, 3] = last_kf.translation
                
                # Determine if new keyframe is needed
                if self.kf_manager.should_create_keyframe(pose, last_pose_mat):
                    self.process_keyframe(frame_id, ts, pose, kps, des, img)
                    
                self.input_queue.task_done()
                
            except Exception as e:
                logger.error(f"Error in SLAM Backend: {e}")
                time.sleep(0.1)

    def process_keyframe(self, frame_id: int, ts: float, pose: np.ndarray, 
                         kps: list, des: np.ndarray, img: Optional[np.ndarray]):
        """Processes a new keyframe: adds to graph, detects loops, optimizes."""
        
        # 1. Create and add keyframe
        new_kf = Keyframe(id=frame_id, timestamp=ts, 
                          rotation=pose[:3, :3], translation=pose[:3, 3],
                          keypoints=kps, descriptors=des, image_small=img)
        
        self.kf_manager.add_keyframe(new_kf)
        
        # 2. Update Pose Graph
        is_first = (self.kf_manager.size() == 1)
        self.pose_graph.add_pose(frame_id, pose, is_prior=is_first)
        
        last_kf = None
        all_kf = self.kf_manager.get_all_keyframes()
        if len(all_kf) > 1:
            last_kf = all_kf[-2]
            
            # Construct 4x4 for last_kf
            last_mat = np.eye(4)
            last_mat[:3, :3] = last_kf.rotation
            last_mat[:3, 3] = last_kf.translation
            
            # Proper relative transform (T_last^-1 * T_curr)
            rel_transform = np.linalg.inv(last_mat) @ pose
            
            self.pose_graph.add_edge(last_kf.id, frame_id, rel_transform, is_loop=False)

        # 3. Loop Detection
        if self.backend_config.get("enable_loop_closure", True):
            past_kf = [kf for kf in all_kf if kf.id != frame_id]
            loops = self.loop_detector.detect_loop(new_kf, past_kf)
            
            for loop_kf_id, score in loops:
                logger.info(f"💡 Loop detected: {frame_id} <-> {loop_kf_id} (score={score:.4f})")
                loop_kf = self.kf_manager.get_keyframe(loop_kf_id)
                
                # Geometric verification and relative pose estimation
                rel_pose = self.loop_detector.verify_loop(new_kf, loop_kf, self.K)
                if rel_pose is not None:
                    self.pose_graph.add_edge(loop_kf_id, frame_id, rel_pose, is_loop=True)
                    new_kf.loop_neighbors.append(loop_kf_id)
                    # Trigger optimization immediately on loop
                    self.new_kf_counter = self.opt_interval 

        # 4. Periodic Optimization
        self.new_kf_counter += 1
        if self.new_kf_counter >= self.opt_interval:
            self.optimize()
            self.new_kf_counter = 0

    def optimize(self):
        """Optimizes the pose graph and updates keyframes."""
        logger.info("Triggering pose graph optimization...")
        optimized = self.pose_graph.optimize()
        
        # Update keyframe poses
        for kf_id, pose in optimized.items():
            kf = self.kf_manager.get_keyframe(kf_id)
            if kf:
                kf.rotation = pose[:3, :3]
                kf.translation = pose[:3, 3]
            self.optimized_poses[kf_id] = pose
            
        # Potentially run Bundle Adjustment here
        if self.backend_config.get("enable_bundle_adjustment", False):
            # self.ba.local_ba(...)
            pass

    def stop(self):
        self.stop_event.set()
        if self.is_alive():
            self.join()
        logger.info("SLAM Backend stopped.")

    def get_trajectory(self) -> List[Tuple[int, np.ndarray]]:
        """Returns the current optimized trajectory of keyframes."""
        kfs = self.kf_manager.get_all_keyframes()
        traj = []
        for kf in kfs:
            pose = np.eye(4)
            pose[:3, :3] = kf.rotation
            pose[:3, 3] = kf.translation
            traj.append((kf.id, pose))
        return traj
