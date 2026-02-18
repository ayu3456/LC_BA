"""
Unit-test style Demo for SLAM Backend
======================================
Tests the SLAM Backend with synthetic data to verify:
  1. Keyframe creation
  2. Pose graph optimization
  3. Loop closure detection
  4. Global trajectory correction
"""

import sys, os, time
import numpy as np
import cv2
import yaml

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from slam.slam_backend import SLAMBackend

def create_pose_mat(x, y, z, angle_deg):
    """Creates a 4x4 pose matrix."""
    theta = np.radians(angle_deg)
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta),  np.cos(theta), 0],
        [0, 0, 1]
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T

def main():
    # 1. Load config
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    
    config["slam_backend"]["enabled"] = True
    config["slam_backend"]["loop_min_id_diff"] = 5 # Small for demo
    config["slam_backend"]["optimization_interval"] = 1
    
    # 2. Start SLAM Backend
    print("🚀 Initializing SLAM Backend...")
    backend = SLAMBackend(config)
    backend.start()
    
    # Generate dummy features (random but deterministic for the same frame)
    def get_dummy_features(id, noise=0.0):
        np.random.seed(id)
        # Create a grid of points to avoid colinearity issues
        pts = []
        for r in range(10):
            for c in range(10):
                pts.append([c * 60 + 20, r * 40 + 20])
        pts = np.array(pts, dtype=np.float32)
        if noise > 0:
            pts += np.random.normal(0, noise, pts.shape)
            
        kps = [cv2.KeyPoint(p[0], p[1], 1) for p in pts]
        # Use binary descriptors that are somewhat unique
        des = np.zeros((100, 128), dtype=np.uint8)
        for i in range(100):
            des[i, i % 128] = 255
        return kps, des

    print("📊 Simulating trajectory (drifted circle)...")
    
    # 3. Simulate a circle with drift
    n_steps = 20
    trajectory_drifted = []
    
    for i in range(n_steps):
        angle = (360 / n_steps) * i
        # Exact circle coordinates
        x_true = 5.0 * np.cos(np.radians(angle))
        y_true = 5.0 * np.sin(np.radians(angle))
        
        # Add artificial drift
        drift = i * 0.05
        x_drift = x_true + drift
        y_drift = y_true + drift
        
        pose = create_pose_mat(x_drift, 0, y_drift, angle)
        kps, des = get_dummy_features(i)
        
        if i == n_steps - 1:
            # Match frame 0 features for loop detection (with tiny noise to avoid degeneracy)
            kps, des = get_dummy_features(0, noise=0.1)
        else:
            kps, des = get_dummy_features(i)
            
        backend.add_frame(i, i*0.1, pose, kps, des)
        time.sleep(0.1) # Simulate processing time

    # 4. Wait for processing and optimization
    print("⏳ Waiting for backend to finish optimization...")
    time.sleep(2)
    
    # 5. Check results
    optimized_traj = backend.kf_manager.get_all_keyframes()
    print(f"\n✅ Total Keyframes: {len(optimized_traj)}")
    
    for kf in optimized_traj:
        loop_str = f" [LOOP with {kf.loop_neighbors}]" if kf.loop_neighbors else ""
        print(f"  KF {kf.id:2d} | Pos: ({kf.translation[0]:.2f}, {kf.translation[2]:.2f}){loop_str}")
        
    # 6. Stop
    backend.stop()
    print("\n🏁 Demo complete.")

if __name__ == "__main__":
    main()
