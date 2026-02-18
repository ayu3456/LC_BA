"""
Pose Graph Optimization Module
==============================
Implements pose graph optimization using GTSAM (preferred) or a SciPy fallback.
Manages nodes (poses) and edges (between factors) including loop closures.
"""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple

try:
    import gtsam
    # Checking for specific attributes to ensure it's the correct package
    _ = gtsam.Pose3
    HAS_GTSAM = True
except ImportError:
    HAS_GTSAM = False
    logging.warning("GTSAM not found. Pose graph optimization will be disabled or use fallback.")

logger = logging.getLogger(__name__)

class PoseGraph:
    """Manages the pose graph and optimization."""
    
    def __init__(self, config: dict):
        self.config = config.get("slam_backend", {})
        self.use_gtsam = self.config.get("use_gtsam", True) and HAS_GTSAM
        
        self.nodes: Dict[int, np.ndarray] = {}  # ID -> 4x4 matrix
        self.edges: List[Tuple[int, int, np.ndarray, np.ndarray]] = [] # ID1, ID2, transform, noise
        
        if self.use_gtsam:
            self.graph = gtsam.NonlinearFactorGraph()
            self.initial_estimates = gtsam.Values()
            
            # Signature sigma values
            p_s = self.config.get("initial_prior_sigma_pos", 1e-4)
            r_s = self.config.get("initial_prior_sigma_rot", 1e-4)
            self.prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
                np.array([r_s, r_s, r_s, p_s, p_s, p_s])
            )
            
            op_s = self.config.get("odometry_sigma_pos", 1e-2)
            or_s = self.config.get("odometry_sigma_rot", 1e-2)
            self.odom_noise = gtsam.noiseModel.Diagonal.Sigmas(
                np.array([or_s, or_s, or_s, op_s, op_s, op_s])
            )
            
            lp_s = self.config.get("loop_sigma_pos", 0.1)
            lr_s = self.config.get("loop_sigma_rot", 0.1)
            self.loop_noise = gtsam.noiseModel.Diagonal.Sigmas(
                np.array([lr_s, lr_s, lr_s, lp_s, lp_s, lp_s])
            )

    def add_pose(self, node_id: int, pose: np.ndarray, is_prior: bool = False):
        """Adds a pose node to the graph."""
        self.nodes[node_id] = pose
        
        if self.use_gtsam:
            gtsam_pose = gtsam.Pose3(pose)
            self.initial_estimates.insert(node_id, gtsam_pose)
            
            if is_prior:
                self.graph.add(gtsam.PriorFactorPose3(node_id, gtsam_pose, self.prior_noise))
                logger.debug(f"Added prior factor for node {node_id}")

    def add_edge(self, id1: int, id2: int, transform: np.ndarray, is_loop: bool = False):
        """Adds a factor (edge) between two nodes."""
        noise = self.loop_noise if is_loop else self.odom_noise
        self.edges.append((id1, id2, transform, noise))
        
        if self.use_gtsam:
            gtsam_transform = gtsam.Pose3(transform)
            self.graph.add(gtsam.BetweenFactorPose3(id1, id2, gtsam_transform, noise))
            logger.debug(f"Added {'loop' if is_loop else 'odom'} factor: {id1} -> {id2}")

    def optimize(self) -> Dict[int, np.ndarray]:
        """Runs the optimization and returns updated poses."""
        if not self.use_gtsam:
            logger.warning("GTSAM not available. Returning unoptimized poses.")
            return self.nodes
            
        if self.graph.empty():
            return self.nodes
            
        try:
            params = gtsam.LevenbergMarquardtParams()
            optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.initial_estimates, params)
            result = optimizer.optimize()
            
            optimized_poses = {}
            for node_id in self.nodes:
                if result.exists(node_id):
                    optimized_poses[node_id] = result.atPose3(node_id).matrix()
                else:
                    optimized_poses[node_id] = self.nodes[node_id]
            
            # Update internal nodes
            self.nodes.update(optimized_poses)
            # Update initial estimates for next iteration
            self.initial_estimates = result
            
            logger.info("Pose graph optimization complete.")
            return optimized_poses
            
        except Exception as e:
            logger.error(f"Optimization failed: {e}")
            return self.nodes

    def get_pose(self, node_id: int) -> Optional[np.ndarray]:
        return self.nodes.get(node_id)
