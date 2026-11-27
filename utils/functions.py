import os
import cv2
import torch
import random
import argparse
import numpy as np
import open3d as o3d

def use_cuda_devices(gpu_spec):
    """Expose only the requested physical GPUs, renumbered from zero.

    Call this before any CUDA API. ``"1"`` becomes local ``"0"``; ``"2,3"``
    becomes ``"0,1"``. Inside the process there is no second device for the
    current-device pointer to fall back onto.
    """
    physical = [part.strip() for part in str(gpu_spec).split(",") if part.strip()]
    if not physical or any(not part.isdigit() for part in physical):
        raise ValueError(f"gpu spec must be comma-separated ids, got {gpu_spec!r}")
    if torch.cuda.is_initialized():
        raise RuntimeError("use_cuda_devices() must run before the first CUDA call")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(physical)
    return ",".join(str(i) for i in range(len(physical)))

def set_seed(seed=2025):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 若使用 DataLoader
    def worker_init_fn(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        # worker_info = torch.utils.data.get_worker_info()
        # dataset = worker_info.dataset

        # # 递归判断 Subset 包装的原 dataset
        # while isinstance(dataset, torch.utils.data.Subset):
        #     dataset = dataset.dataset

        # if hasattr(dataset, '_init_lmdb'):
        #     dataset._init_lmdb()

    return worker_init_fn, torch.Generator().manual_seed(seed)

def sixd_to_rotmat(sixd, method="gs"):
    """6D 表示 -> 旋转矩阵，支持任意前导维度。

    6D 布局与 `R[..., :, :2].reshape(..., 6)` 一致，即
    [R00, R01, R10, R11, R20, R21]；步长索引取到的正好是前两列。

    method="gs"（默认）：用叉乘重建第三列。对合法的 6D 表示是解析精确的，
        且任意 batch 形状下结果一致，比 SVD 更快。
    method="svd"：正交 Procrustes 近似。矩阵第三列为 0 时是秩亏矩阵，
        batched SVD 的第三个奇异向量符号任意，实测在 4 维输入
        （如 [N,K,6]）上会产生 0.3~1.7 的错误；因此这里先展平到
        [M,6] 计算再还原形状，保证与低维输入结果一致。
    """
    lead_shape = sixd.shape[:-1]
    flat = sixd.reshape(-1, 6)
    r1 = flat[:, (0, 2, 4)]
    r2 = flat[:, (1, 3, 5)]

    if method in ["gram-schmidt", "gs"]:
        # Gram-Schmidt 正交化 + 叉乘补第三列
        r1 = r1 / r1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r2 = r2 - (r1 * r2).sum(dim=-1, keepdim=True) * r1
        r2 = r2 / r2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        r3 = torch.cross(r1, r2, dim=-1)
        rot = torch.stack([r1, r2, r3], dim=-1)  # (M, 3, 3)
    elif method == "svd":
        r3_dummy = torch.zeros_like(r1)
        R_approx = torch.stack([r1, r2, r3_dummy], dim=-1)  # (M,3,3)
        U, _, Vt = torch.linalg.svd(R_approx)
        rot = U @ Vt
        # 确保行列式为 +1
        det_mask = torch.det(rot) < 0
        if det_mask.any():
            rot[det_mask, :, 2] *= -1
    else:
        raise ValueError("Unknown method: choose 'svd' or 'gs'")
    return rot.reshape(*lead_shape, 3, 3)

def rotation_distance(R1, R2):
    Rt = torch.matmul(R1.transpose(-2,-1), R2)
    # clip trace to avoid numerical errors
    cos_theta = (Rt[...,0,0] + Rt[...,1,1] + Rt[...,2,2] - 1)/2
    cos_theta = cos_theta.clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    return theta

def pairwise_angle_deg(rot_mat):
    """rot_mat: [K, B, 3, 3] -> 每对采样之间的测地角 [B, K, K]，单位 deg。"""
    rot = rot_mat.permute(1, 0, 2, 3)                            # [B, K, 3, 3]
    rel = rot.transpose(-1, -2).unsqueeze(2) @ rot.unsqueeze(1)  # [B, K, K, 3, 3]
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(-1)               # [B, K, K]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_theta))

def ensemble_medoid(pred_t_list, pred_r_list, inlier_deg=30.0):
    """K 次 DDIM 采样聚合：旋转取 medoid，平移取 medoid 内点的均值。

    medoid 是“到其余样本测地距离之和最小”的那一个采样，因此不会被少数
    180° 翻转的离群采样带偏；平移用同一内点集合平均以降低采样方差。
    pred_t_list / pred_r_list 是 K 个 [B, 3] / [B, 3, 3] 张量。
    """
    rot_all = torch.stack(pred_r_list, dim=0)          # [K, B, 3, 3]
    trans_all = torch.stack(pred_t_list, dim=0)        # [K, B, 3]
    num_samples, batch_size = rot_all.shape[0], rot_all.shape[1]

    if num_samples == 1:
        return trans_all[0], rot_all[0], torch.zeros((), device=rot_all.device)

    ang = pairwise_angle_deg(rot_all)                  # [B, K, K]
    batch_arange = torch.arange(batch_size, device=rot_all.device)
    medoid_idx = ang.sum(dim=1).argmin(dim=1)          # [B]

    rot_medoid = rot_all[medoid_idx, batch_arange]                 # [B, 3, 3]
    dist_to_medoid = ang[batch_arange, medoid_idx]                 # [B, K]
    inlier = (dist_to_medoid <= inlier_deg).to(trans_all.dtype).unsqueeze(-1)  # [B, K, 1]
    trans_agg = (trans_all.permute(1, 0, 2) * inlier).sum(dim=1) / inlier.sum(dim=1).clamp_min(1.0)

    spread = dist_to_medoid.mean()
    return trans_agg, rot_medoid, spread

def symmetry_disambiguate(pred_r, gt_r, sym_mat):
    """在 180° 对称等价类 {R, R @ sym_mat} 中取与 GT 更近的表示。"""
    reduced = pred_r @ sym_mat
    d_raw = rotation_distance(pred_r, gt_r)
    d_red = rotation_distance(reduced, gt_r)
    use_reduced = (d_red < d_raw).view(-1, 1, 1)
    return torch.where(use_reduced, reduced, pred_r)

def symmetric_y_180(R_mat):
    Ry_180 = np.array([
        [-1, 0,  0],
        [ 0, 1,  0],
        [ 0, 0, -1]
    ])
    # return Ry_180 @ R_mat
    return R_mat @ Ry_180

def rotation_matrix_angle_error(R1, R2):
    R_diff = R1.T @ R2
    trace = np.trace(R_diff)
    cos_theta = (trace - 1) / 2
    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # 防止数值误差
    angle_rad = np.arccos(cos_theta)
    return np.degrees(angle_rad)

def save_pointcloud(pc_tensor, save_path):
    if pc_tensor.dim() == 2 and pc_tensor.size(0) == 3:
        pc_np = pc_tensor.cpu().numpy().T  # 转成 [N,3]
    else:
        pc_np = pc_tensor.cpu().numpy()  # 已经 [N,3]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc_np)
    o3d.io.write_point_cloud(save_path, pcd)