"""
Keyframe Management Module
==========================
Manages the lifecycle of keyframes in the SLAM backend.
Handles storage, retrieval, and indexing of keyframes.
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import logging

logger = logging.getLogger(__name__)

@dataclass
class Keyframe:
    """Represents a keyframe in the SLAM system."""
    id: int
    timestamp: float
    rotation: np.ndarray       # 3x3 rotation matrix (world to camera or camera to world, usually camera to world in VO)
    translation: np.ndarray    # 3x1 translation vector
    keypoints: List[cv2.KeyPoint]
    descriptors: np.ndarray
    image_small: Optional[np.ndarray] = None  # Scaled down image for visualization/loop detection
    points_3d: Optional[np.ndarray] = None    # Landmarks associated with this frame
    
    # Relationships for pose graph
    neighbors: List[int] = field(default_factory=list)
    loop_neighbors: List[int] = field(default_factory=list)

class KeyframeManager:
    """Stores and manages the collection of keyframes."""
    
    def __init__(self, config: dict):
        self.config = config.get("slam_backend", {})
        self.keyframes: Dict[int, Keyframe] = {}
        self.last_keyframe_id: int = -1
        
        # Configuration thresholds
        self.dist_thresh = self.config.get("keyframe_translation_threshold", 0.2)
        self.rot_thresh = self.config.get("keyframe_rotation_threshold", 5.0) * (np.pi / 180.0)
        self.max_interval = self.config.get("keyframe_max_interval", 50)
        
        self.frame_count_since_last = 0

    def should_create_keyframe(self, current_pose: Optional[np.ndarray], 
                                 last_pose: Optional[np.ndarray],
                                 feature_overlap: float = 1.0) -> bool:
        """Determines if a new keyframe should be created based on motion."""
        
        if self.last_keyframe_id == -1:
            return True  # First frame is always a keyframe
            
        self.frame_count_since_last += 1
        
        if self.frame_count_since_last >= self.max_interval:
            return True
            
        if current_pose is None or last_pose is None:
            return False
            
        # Relative transformation
        # Assuming poses are 4x4 matrices
        rel_transform = np.linalg.inv(last_pose) @ current_pose
        
        # Check translation
        dist = np.linalg.norm(rel_transform[:3, 3])
        if dist > self.dist_thresh:
            return True
            
        # Check rotation
        R_rel = rel_transform[:3, :3]
        angle = np.arccos(np.clip((np.trace(R_rel) - 1) / 2, -1.0, 1.0))
        if angle > self.rot_thresh:
            return True
            
        # Check feature overlap
        if feature_overlap < self.config.get("keyframe_min_feature_overlap", 0.6):
            return True
            
        return False

    def add_keyframe(self, keyframe: Keyframe):
        """Adds a keyframe to the manager."""
        self.keyframes[keyframe.id] = keyframe
        self.last_keyframe_id = keyframe.id
        self.frame_count_since_last = 0
        logger.debug(f"Added keyframe {keyframe.id}")

    def get_keyframe(self, kf_id: int) -> Optional[Keyframe]:
        """Retrieves a keyframe by ID."""
        return self.keyframes.get(kf_id)

    def get_all_keyframes(self) -> List[Keyframe]:
        """Returns all keyframes sorted by ID."""
        return [self.keyframes[i] for i in sorted(self.keyframes.keys())]

    def get_last_keyframe(self) -> Optional[Keyframe]:
        """Returns the most recently added keyframe."""
        if self.last_keyframe_id == -1:
            return None
        return self.keyframes[self.last_keyframe_id]

    def size(self) -> int:
        """Returns the number of keyframes stored."""
        return len(self.keyframes)
