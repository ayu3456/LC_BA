"""
Evaluation Module
==================
Computes standard trajectory evaluation metrics:

  - ATE (Absolute Trajectory Error): measures global consistency
  - RPE (Relative Pose Error): measures local drift
  - Trajectory length
  - Scale factor estimation

Ground truth format: TUM (timestamp tx ty tz qx qy qz qw)

Usage:
    evaluator = TrajectoryEvaluator(config)
    results = evaluator.evaluate(estimated_poses, gt_path)
    evaluator.plot(results, output_dir)
"""

import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Container for evaluation metrics."""
    ate_rmse: float          # Root Mean Square ATE (meters)
    ate_mean: float          # Mean ATE (meters)
    ate_std: float           # Std dev ATE (meters)
    ate_max: float           # Max ATE (meters)
    rpe_rmse: float          # Root Mean Square RPE (meters)
    rpe_mean: float          # Mean RPE (meters)
    trajectory_length: float # Total estimated trajectory length (meters)
    n_poses: int             # Number of matched poses
    scale_factor: float      # Estimated scale (est / gt)

    def __str__(self):
        return (
            f"\n{'='*50}\n"
            f"  Trajectory Evaluation Results\n"
            f"{'='*50}\n"
            f"  Poses matched:       {self.n_poses}\n"
            f"  Traj. length:        {self.trajectory_length:.3f} m\n"
            f"  Scale factor:        {self.scale_factor:.4f}\n"
            f"\n  ATE RMSE:            {self.ate_rmse:.4f} m\n"
            f"  ATE Mean:            {self.ate_mean:.4f} m\n"
            f"  ATE Std:             {self.ate_std:.4f} m\n"
            f"  ATE Max:             {self.ate_max:.4f} m\n"
            f"\n  RPE RMSE:            {self.rpe_rmse:.4f} m\n"
            f"  RPE Mean:            {self.rpe_mean:.4f} m\n"
            f"{'='*50}"
        )


class TrajectoryEvaluator:
    """
    Evaluates estimated trajectories against ground truth.

    Implements the standard TUM benchmark evaluation methodology.
    """

    def __init__(self, config: dict):
        eval_cfg = config.get("evaluation", {})
        self._enabled = eval_cfg.get("enabled", False)
        self._gt_path = eval_cfg.get("ground_truth_path", "")
        self._ate_threshold = eval_cfg.get("ate_threshold", 0.5)
        self._output_plots = eval_cfg.get("output_plots", True)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        estimated_poses,        # List[VOPose] or List[Pose3D]
        gt_path: Optional[str] = None,
    ) -> Optional[EvaluationResult]:
        """
        Evaluate estimated trajectory against ground truth.

        Args:
            estimated_poses: List of pose objects with .timestamp and .position.
            gt_path:         Path to TUM ground truth file (overrides config).

        Returns:
            EvaluationResult or None if ground truth unavailable.
        """
        path = gt_path or self._gt_path
        if not path:
            logger.warning("No ground truth path specified. Skipping evaluation.")
            return None

        gt_poses = self._load_tum(path)
        if not gt_poses:
            return None

        # Match timestamps
        est_matched, gt_matched = self._match_timestamps(estimated_poses, gt_poses)
        if len(est_matched) < 3:
            logger.warning(f"Too few matched poses ({len(est_matched)}) for evaluation.")
            return None

        est_xyz = np.array([p[:3] for p in est_matched])
        gt_xyz = np.array([p[:3] for p in gt_matched])

        # Align scale (monocular VO has unknown scale)
        scale = self._estimate_scale(est_xyz, gt_xyz)
        est_xyz_scaled = est_xyz * scale

        # Align trajectories (Umeyama alignment)
        est_aligned = self._align_trajectories(est_xyz_scaled, gt_xyz)

        # ATE
        errors = np.linalg.norm(est_aligned - gt_xyz, axis=1)
        ate_rmse = float(np.sqrt(np.mean(errors**2)))
        ate_mean = float(np.mean(errors))
        ate_std = float(np.std(errors))
        ate_max = float(np.max(errors))

        # RPE (frame-to-frame)
        rpe_errors = []
        for i in range(1, len(est_aligned)):
            d_est = np.linalg.norm(est_aligned[i] - est_aligned[i - 1])
            d_gt = np.linalg.norm(gt_xyz[i] - gt_xyz[i - 1])
            rpe_errors.append(abs(d_est - d_gt))
        rpe_rmse = float(np.sqrt(np.mean(np.array(rpe_errors)**2))) if rpe_errors else 0.0
        rpe_mean = float(np.mean(rpe_errors)) if rpe_errors else 0.0

        # Trajectory length
        traj_len = float(np.sum(np.linalg.norm(np.diff(gt_xyz, axis=0), axis=1)))

        result = EvaluationResult(
            ate_rmse=ate_rmse,
            ate_mean=ate_mean,
            ate_std=ate_std,
            ate_max=ate_max,
            rpe_rmse=rpe_rmse,
            rpe_mean=rpe_mean,
            trajectory_length=traj_len,
            n_poses=len(est_matched),
            scale_factor=scale,
        )
        logger.info(str(result))
        return result

    def plot(
        self,
        result: EvaluationResult,
        est_poses,
        gt_path: Optional[str] = None,
        output_dir: str = "output",
    ):
        """Generate and save evaluation plots."""
        if not self._output_plots:
            return

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        path = gt_path or self._gt_path

        gt_poses = self._load_tum(path) if path else []
        est_matched, gt_matched = self._match_timestamps(est_poses, gt_poses) if gt_poses else ([], [])

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="#0d1117")

        # ── Trajectory comparison ────────────────────────────────────────
        ax1 = axes[0]
        ax1.set_facecolor("#0d1117")
        if est_matched and gt_matched:
            est_xyz = np.array([p[:3] for p in est_matched])
            gt_xyz = np.array([p[:3] for p in gt_matched])
            scale = self._estimate_scale(est_xyz, gt_xyz)
            est_aligned = self._align_trajectories(est_xyz * scale, gt_xyz)
            ax1.plot(gt_xyz[:, 0], gt_xyz[:, 2], "g-", linewidth=2, label="Ground Truth")
            ax1.plot(est_aligned[:, 0], est_aligned[:, 2], "r--", linewidth=1.5, label="Estimated")
        ax1.set_xlabel("X (m)", color="white")
        ax1.set_ylabel("Z (m)", color="white")
        ax1.set_title("Trajectory Comparison", color="white")
        ax1.legend(facecolor="#1a1a2e", labelcolor="white")
        ax1.tick_params(colors="white")
        ax1.grid(True, color="#333", linewidth=0.5)

        # ── ATE over time ────────────────────────────────────────────────
        ax2 = axes[1]
        ax2.set_facecolor("#0d1117")
        if est_matched and gt_matched:
            est_xyz = np.array([p[:3] for p in est_matched])
            gt_xyz = np.array([p[:3] for p in gt_matched])
            scale = self._estimate_scale(est_xyz, gt_xyz)
            est_aligned = self._align_trajectories(est_xyz * scale, gt_xyz)
            errors = np.linalg.norm(est_aligned - gt_xyz, axis=1)
            ax2.plot(errors, color="#ff6b6b", linewidth=1.5)
            ax2.axhline(result.ate_rmse, color="yellow", linestyle="--",
                        label=f"RMSE={result.ate_rmse:.3f}m")
            ax2.fill_between(range(len(errors)), errors, alpha=0.3, color="#ff6b6b")
        ax2.set_xlabel("Frame", color="white")
        ax2.set_ylabel("ATE (m)", color="white")
        ax2.set_title("Absolute Trajectory Error", color="white")
        ax2.legend(facecolor="#1a1a2e", labelcolor="white")
        ax2.tick_params(colors="white")
        ax2.grid(True, color="#333", linewidth=0.5)

        plt.tight_layout()
        out_path = Path(output_dir) / "evaluation.png"
        plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Evaluation plot saved: {out_path}")

    def save_results(self, result: EvaluationResult, path: str):
        """Save evaluation results to a text file."""
        with open(path, "w") as f:
            f.write(str(result))
        logger.info(f"Evaluation results saved: {path}")

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_tum(path: str) -> List[Tuple[float, ...]]:
        """
        Load a TUM-format trajectory file.

        Returns:
            List of (timestamp, tx, ty, tz, qx, qy, qz, qw) tuples.
        """
        poses = []
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) >= 4:
                        poses.append(tuple(float(v) for v in parts[:8]))
        except FileNotFoundError:
            logger.error(f"Ground truth file not found: {path}")
        return poses

    @staticmethod
    def _match_timestamps(
        estimated,
        gt_poses: List[Tuple],
        max_diff: float = 0.02,
    ) -> Tuple[List, List]:
        """
        Associate estimated and ground truth poses by nearest timestamp.

        Args:
            max_diff: Maximum allowed timestamp difference (seconds).
        """
        gt_ts = np.array([p[0] for p in gt_poses])
        est_matched, gt_matched = [], []

        for pose in estimated:
            ts = pose.timestamp if hasattr(pose, "timestamp") else pose[0]
            idx = np.argmin(np.abs(gt_ts - ts))
            if abs(gt_ts[idx] - ts) <= max_diff:
                pos = pose.position if hasattr(pose, "position") else np.array(pose[1:4])
                est_matched.append(pos)
                gt_matched.append(gt_poses[idx][1:4])

        return est_matched, gt_matched

    @staticmethod
    def _estimate_scale(est: np.ndarray, gt: np.ndarray) -> float:
        """Estimate scale factor between estimated and ground truth trajectories."""
        est_len = np.sum(np.linalg.norm(np.diff(est, axis=0), axis=1))
        gt_len = np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1))
        if est_len < 1e-6:
            return 1.0
        return gt_len / est_len

    @staticmethod
    def _align_trajectories(est: np.ndarray, gt: np.ndarray) -> np.ndarray:
        """
        Align estimated trajectory to ground truth using Umeyama method
        (rotation + translation, no scale since we already applied scale).
        """
        mu_est = est.mean(axis=0)
        mu_gt = gt.mean(axis=0)
        est_c = est - mu_est
        gt_c = gt - mu_gt

        H = est_c.T @ gt_c
        U, S, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        D = np.diag([1, 1, d])
        R = Vt.T @ D @ U.T
        t = mu_gt - R @ mu_est

        return (R @ est.T).T + t
