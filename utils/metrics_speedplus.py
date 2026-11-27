"""SPEED+ pose metrics, matching spnv2 core/utils/metrics.py.

eR is the geodesic angle in degrees. eT is the Euclidean translation error in the
same unit as the translation vectors (meters in this project). The pose score is

    speed_t = ||t_pr - t_gt|| / ||t_gt||
    speed_q = eR in radians
    pose    = speed_t + speed_q

On lightbox and sunlamp, a term below the SPNv2 threshold is set to 0:
theta_q = 0.169 deg, theta_t = 2.173e-3.
"""

from __future__ import annotations

import numpy as np


def error_translation(t_pr, t_gt):
    t_pr = np.reshape(np.asarray(t_pr, dtype=np.float64), (3,))
    t_gt = np.reshape(np.asarray(t_gt, dtype=np.float64), (3,))
    return float(np.sqrt(np.sum(np.square(t_gt - t_pr))))


def _error_orientation_quaternion(q_pr, q_gt):
    q_pr = np.reshape(np.asarray(q_pr, dtype=np.float64), (4,))
    q_gt = np.reshape(np.asarray(q_gt, dtype=np.float64), (4,))
    qdot = np.abs(np.dot(q_pr, q_gt))
    qdot = np.minimum(qdot, 1.0)
    return float(np.rad2deg(2 * np.arccos(qdot)))


def _error_orientation_rotationmatrix(R_pr, R_gt):
    R_pr = np.asarray(R_pr, dtype=np.float64)
    R_gt = np.asarray(R_gt, dtype=np.float64)
    if R_pr.shape != R_gt.shape or R_pr.ndim != 2:
        raise ValueError(f"rotation matrices must share shape (3, 3), got {R_pr.shape} and {R_gt.shape}")
    det = np.linalg.det(R_pr)
    if abs(det - 1.0) >= 1e-4:
        raise ValueError(f"determinant of R_pr is {det}")
    Rdot = np.dot(R_pr, np.transpose(R_gt))
    trace = (np.trace(Rdot) - 1.0) / 2.0
    trace = np.clip(trace, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(trace)))


def error_orientation(ori_pr, ori_gt, representation="quaternion"):
    if representation not in ("quaternion", "rotationmatrix"):
        raise ValueError("representation must be 'quaternion' or 'rotationmatrix'")
    if representation == "quaternion":
        return _error_orientation_quaternion(ori_pr, ori_gt)
    return _error_orientation_rotationmatrix(ori_pr, ori_gt)


def speed_score(t_pr, ori_pr, t_gt, ori_gt, representation="quaternion",
                applyThreshold=True, theta_q=0.169, theta_t=2.173e-3):
    """Return (speed_t, speed_q, pose). speed_q is radians, speed_t is unitless."""
    err_t = error_translation(t_pr, t_gt)
    err_q = error_orientation(ori_pr, ori_gt, representation)

    t_gt = np.reshape(np.asarray(t_gt, dtype=np.float64), (3,))
    speed_t = err_t / np.sqrt(np.sum(np.square(t_gt)))
    speed_q = np.deg2rad(err_q)

    if applyThreshold and err_q < theta_q:
        speed_q = 0.0
    if applyThreshold and speed_t < theta_t:
        speed_t = 0.0

    return float(speed_t), float(speed_q), float(speed_t + speed_q)


def evaluate_pose_batch(t_pr, R_pr, t_gt, R_gt, apply_threshold, theta_q=0.169, theta_t=2.173e-3):
    """Per-sample SPEED+ metrics. Arrays are (N, 3) translations and (N, 3, 3) rotations.

    Returns eR [deg], eT [m], eR_HIL [rad], eT_norm_HIL, pose.
    """
    t_pr = np.asarray(t_pr, dtype=np.float64).reshape(-1, 3)
    t_gt = np.asarray(t_gt, dtype=np.float64).reshape(-1, 3)
    R_pr = np.asarray(R_pr, dtype=np.float64).reshape(-1, 3, 3)
    R_gt = np.asarray(R_gt, dtype=np.float64).reshape(-1, 3, 3)

    eT = np.linalg.norm(t_gt - t_pr, axis=1)
    Rdot = np.matmul(R_pr, np.transpose(R_gt, (0, 2, 1)))
    trace = (Rdot[:, 0, 0] + Rdot[:, 1, 1] + Rdot[:, 2, 2] - 1.0) / 2.0
    eR = np.rad2deg(np.arccos(np.clip(trace, -1.0, 1.0)))

    t_norm = np.sqrt(np.sum(np.square(t_gt), axis=1))
    eT_norm = eT / t_norm
    eR_hil = np.deg2rad(eR)
    if apply_threshold:
        eR_hil = np.where(eR < theta_q, 0.0, eR_hil)
        eT_norm = np.where(eT_norm < theta_t, 0.0, eT_norm)
    pose = eT_norm + eR_hil
    return eR, eT, eR_hil, eT_norm, pose
