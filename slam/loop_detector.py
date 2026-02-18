"""
Loop Detection and Place Recognition Module
============================================
Detects loops in the trajectory by comparing current descriptors with past keyframes.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple, Dict
from .keyframe_manager import Keyframe

logger = logging.getLogger(__name__)

class LoopDetector:
    """Detects loop closure candidates."""
    
    def __init__(self, config: dict):
        self.config = config.get("slam_backend", {})
        self.min_matches = self.config.get("loop_min_matches", 40)
        self.score_thresh = self.config.get("loop_score_threshold", 0.05)
        self.min_id_diff = self.config.get("loop_min_id_diff", 50)
        self.num_candidates = self.config.get("loop_candidates", 3)
        
        # Matcher for loop detection
        # Using Brute Force for stability or FLANN for speed
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
    def detect_loop(self, current_kf: Keyframe, past_keyframes: List[Keyframe]) -> List[Tuple[int, float]]:
        """
        Detects loop candidates among past keyframes.
        """
        if current_kf.descriptors is None or len(past_keyframes) < 5:
            return []
            
        candidates = []
        eligible_kf = [kf for kf in past_keyframes if (current_kf.id - kf.id) > self.min_id_diff]
        
        if not eligible_kf: return []
            
        for kf in eligible_kf:
            if kf.descriptors is None: continue
                
            matches = self.matcher.knnMatch(current_kf.descriptors, kf.descriptors, k=2)
            good_matches = [m for m, n in matches if m.distance < 0.7 * n.distance]
            
            if len(good_matches) < self.min_matches: continue
            
            # Geometric verification
            src_pts = np.float32([current_kf.keypoints[m.queryIdx].pt for m in good_matches])
            dst_pts = np.float32([kf.keypoints[m.trainIdx].pt for m in good_matches])
            
            if len(src_pts) < 8: continue # Need at least 8 pts for Fundamental Mat
            
            try:
                _, mask = cv2.findFundamentalMat(src_pts, dst_pts, cv2.FM_RANSAC, 3.0, 0.99)
                inliers = mask.sum() if mask is not None else 0
                
                if inliers >= self.min_matches:
                    score = inliers / len(current_kf.keypoints)
                    candidates.append((kf.id, score))
            except Exception as e:
                logger.warning(f"Loop geometry check failed for kf {kf.id}: {e}")
                    
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:self.num_candidates]

    def verify_loop(self, kf1: Keyframe, kf2: Keyframe, K: np.ndarray) -> Optional[np.ndarray]:
        """
        Verifies a loop candidate and computes the relative transform using camera matrix K.
        """
        matches = self.matcher.knnMatch(kf1.descriptors, kf2.descriptors, k=2)
        good_matches = [m for m, n in matches if m.distance < 0.7 * n.distance]
        
        if len(good_matches) < self.min_matches: return None
            
        src_pts = np.float32([kf1.keypoints[m.queryIdx].pt for m in good_matches])
        dst_pts = np.float32([kf2.keypoints[m.trainIdx].pt for m in good_matches])
        
        try:
            # Recover relative pose from Essential Matrix
            E, mask = cv2.findEssentialMat(src_pts, dst_pts, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
            if E is None or E.shape != (3, 3): return None
            
            _, R, t, mask_pose = cv2.recoverPose(E, src_pts, dst_pts, K, mask=mask)
            
            # Construct 4x4
            rel_pose = np.eye(4)
            rel_pose[:3, :3] = R
            rel_pose[:3, 3] = t.flatten()
            return rel_pose
        except Exception as e:
            logger.warning(f"Loop relative pose recovery failed: {e}")
            return None
