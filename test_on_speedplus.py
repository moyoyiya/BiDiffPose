import os
import json
import torch
import random
import argparse
import logging

from tqdm import tqdm
from datetime import datetime
from torch.utils.data import DataLoader, Subset
from torch.amp import autocast
from scipy.spatial.transform import Rotation as R

from utils.functions import (
    set_seed, sixd_to_rotmat, ensemble_medoid, symmetry_disambiguate,
)
from utils.metrics_speedplus import evaluate_pose_batch
from utils.utils import get_logger_speedplus as get_logger, EMAHelper
from utils.visualize import plot_3dbbox_speedplus as plot_3dbbox
from utils.config import CFG_BIDIFFPOSE_ON_SPEEDPLUS, load_config, resolve_derived

from dataset.dataset_speedplus import build_dataloader
from BiDiffPose.diffusion_rgb import BiDiffPose
from BiDiffPose.model_scale import SCALE_CHOICES

# 三个测试子集；synthetic 没有独立 test.json，会回退到 validation.json
SUBSETS = ("synthetic", "lightbox", "sunlamp")

def parse_args():
    parser = argparse.ArgumentParser(description="Test BiDiffPose (SPEED+) with the configuration in cfg/*.yaml.")
    parser.add_argument(
        "--scale",
        type=str,
        default=None,
        choices=SCALE_CHOICES,
        help="override cfg.model.scale; omit to use the yaml value (s3 by default)",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="CUDA device ids, comma-separated, e.g. 0 or 0,1",
    )
    parser.add_argument(
        "--test_ckpt_pth",
        type=str,
        default=None,
        help="path to checkpoint for testing (cfg.test.ckpt)",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default=CFG_BIDIFFPOSE_ON_SPEEDPLUS,
        help="config yaml (default: cfg/bidiffpose_on_speedplus.yaml)",
    )
    return parser.parse_args()

def init(scale=None, cfg_file=CFG_BIDIFFPOSE_ON_SPEEDPLUS):
    """加载 cfg/bidiffpose_on_speedplus.yaml，并补齐派生字段（与 train_on_speedplus.py 使用同一套配置来源）。

    - ``scale`` 为 None 时直接用 yaml 中的值，非 None 时覆盖
    - model.dim / cond_dim / num_heads ... 由 model.scale 解析
    - dataset.camera_json_path / bbox_json_path / axis_len：yaml 为 null 时按
      dataset_root / dataset_name 推导
    """
    cfg = load_config(cfg_file)
    if scale is not None:
        cfg.model.scale = scale
    return resolve_derived(cfg)

def _reset_logger(path, name):
    """每个子集用独立 logger，先清掉旧 handler，避免日志重复写入。"""
    logger = logging.getLogger(name)
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    return get_logger(global_name=name, path=path)

def _hil_threshold_enabled(subset):
    """SPNv2 applies the score threshold only on lightbox and sunlamp."""
    return subset in ("lightbox", "sunlamp")

@torch.no_grad()
def test(cfg, model, dataloader, device, logger, img_path):
    model.eval()
    
    ens = max(1, int(getattr(cfg.test, 'ens', 1)))
    apply_sym = bool(getattr(cfg.test, 'sym_disambiguation', False))
    sym_mat = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=device))

    sums = {"eR": 0.0, "eT": 0.0, "eR_HIL": 0.0, "eT_norm_HIL": 0.0, "pose": 0.0}
    apply_threshold = _hil_threshold_enabled(cfg.dataset.subset)
    theta_q = float(cfg.test.speed_threshold_q)
    theta_t = float(cfg.test.speed_threshold_t)
    n_samples = 0
    gt_and_pred_list = []

    logger.info(
        f"SPEED+ metrics: subset={cfg.dataset.subset}, threshold={'on' if apply_threshold else 'off'}, "
        f"theta_q={theta_q} deg, theta_t={theta_t}"
    )
    logger.info(
        f"Ensemble inference: steps={cfg.test.num_inference_steps}, "
        f"clip_sample={getattr(cfg.test, 'clip_sample', True)}, "
        f"ens={ens}, sym_disambiguation={apply_sym}"
    )

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Testing", ncols=120)
    for batch_idx, batch in pbar:
        high_rgb = batch['high_rgb'].to(device)
        bbox_norm = batch['bbox_norm'].to(device)
        gt_t = batch['t'].to(device)
        gt_r = batch['r'].to(device)
        gt_r6 = gt_r[:, :, :2].reshape(gt_t.size(0), 6).to(device)

        # === K 次独立 DDIM 采样（初始噪声不同），medoid 聚合 ===
        pred_t_samples = []
        pred_r_samples = []
        for _ in range(ens):
            with autocast(device_type="cuda"):
                output = model(high_rgb, gt_t, gt_r6, bbox_norm)
            pred_t_samples.append(output['pred_t'].float())
            pred_r_samples.append(sixd_to_rotmat(output['pred_r'].float())) # [B, 6] -> [B, 3, 3]

        pred_t_agg, rotmat_medoid, spread = ensemble_medoid(pred_t_samples, pred_r_samples)
        # rotmat_final = (
        #     symmetry_disambiguate(rotmat_medoid, gt_r, sym_mat) if apply_sym else rotmat_medoid
        # )

        output = {"pred_t": pred_t_agg, "pred_r": rotmat_medoid}

        # if batch_idx % max(1, (len(dataloader) // 1000)) == 0:
        #     plot_3dbbox(cfg, batch, output, img_path, is_plot_gt=False, is_plot_pred=False, is_plot_pred_compared=True)

        rgb_path_batch = batch["rgb_path"]
        gt_t_batch = gt_t.detach().float().cpu().numpy()
        pred_t_batch = output['pred_t'].detach().float().cpu().numpy()
        gt_r_batch = gt_r.detach().float().cpu().numpy()
        pred_r_batch = output['pred_r'].detach().float().cpu().numpy()
        eR, eT, eR_hil, eT_norm, pose = evaluate_pose_batch(
            pred_t_batch, pred_r_batch, gt_t_batch, gt_r_batch,
            apply_threshold, theta_q, theta_t,
        )

        n_batch = eR.shape[0]
        n_samples += n_batch
        sums["eR"] += float(eR.sum())
        sums["eT"] += float(eT.sum())
        sums["eR_HIL"] += float(eR_hil.sum())
        sums["eT_norm_HIL"] += float(eT_norm.sum())
        sums["pose"] += float(pose.sum())
        avg = {k: v / n_samples for k, v in sums.items()}

        pbar.set_postfix({
            "eR": f"{avg['eR']:.3f}",
            "eT": f"{avg['eT']:.4f}",
            "pose": f"{avg['pose']:.5f}",
        })

        for i, rgb_path in enumerate(rgb_path_batch):
            gt_and_pred_list.append({
                "rgb_path": rgb_path,
                "gt_t": gt_t_batch[i].tolist(),
                "pred_t": pred_t_batch[i].tolist(),
                "t_error": (pred_t_batch[i] - gt_t_batch[i]).tolist(),
                "gt_r": gt_r_batch[i].reshape(-1).tolist(),
                "pred_r": pred_r_batch[i].reshape(-1).tolist(),

                # SPEED+ metrics
                "eR": float(eR[i]),
                "eT": float(eT[i]),
                "eR_HIL": float(eR_hil[i]),
                "eT_norm_HIL": float(eT_norm[i]),
                "pose": float(pose[i]),
            })

    if n_samples == 0:
        raise RuntimeError("No samples were evaluated")

    lines = [
        f"subset: {cfg.dataset.subset}",
        f"threshold: {'on' if apply_threshold else 'off'} (theta_q={theta_q} deg, theta_t={theta_t})",
        f"eR [deg]: {avg['eR']:.5f}",
        f"eT [m]: {avg['eT']:.5f}",
        f"eR_HIL [rad]: {avg['eR_HIL']:.5f}",
        f"eT_norm_HIL: {avg['eT_norm_HIL']:.5f}",
        f"pose: {avg['pose']:.5f}",
        f"Final Pose: {avg['pose']:.5f}",
        f"num_samples: {n_samples}",
        f"inference: ens={ens}, sym_disambiguation={apply_sym}, "
        f"clip_sample={getattr(cfg.test, 'clip_sample', True)}, "
        f"steps={cfg.test.num_inference_steps}",
    ]
    logger.info("SPEED+ " + " | ".join(lines[2:7]))

    dir_path = os.path.dirname(img_path)
    gt_and_pred_json_path = os.path.join(dir_path, "gt_and_pred.json")
    with open(gt_and_pred_json_path, "w") as f:
        json.dump(gt_and_pred_list, f, indent=2)
    logger.info(f"Predictions saved to {gt_and_pred_json_path}")

    summary_path = os.path.join(dir_path, "mean_performance.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f"Mean performance written to {summary_path}")

    return avg["pose"]

if __name__ == "__main__":
    args = parse_args()
    cfg = init(scale=args.scale, cfg_file=args.cfg)
    cfg.gpus = args.gpus
    if args.test_ckpt_pth is not None:
        cfg.test.ckpt = args.test_ckpt_pth

    filename_all = os.path.splitext(os.path.basename(__file__))[0]

    ckpt_parts = os.path.normpath(cfg.test.ckpt).split(os.sep)
    if 'workingdir' in ckpt_parts:
        filename = ckpt_parts[ckpt_parts.index('workingdir') + 1]
    else:
        filename = filename_all.replace("test", "bidiffpose")

    test_root = os.path.join('workingdir', filename, 'test')
    subsets = list(SUBSETS)

    if not os.path.exists(cfg.test.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.test.ckpt}")

    # === 3. 模型只构建 / 加载一次，三个子集复用 ===
    model = BiDiffPose(cfg)
    gpu_ids = [int(i) for i in cfg.gpus.split(",")]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(gpu_ids[0])
    model.to(device)

    ckpt = torch.load(cfg.test.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    ema_applied = False
    if "ema" in ckpt and cfg.ema.is_ema:
        ema_helper = EMAHelper()
        ema_helper.load_state_dict(ckpt["ema"])
        ema_helper.ema(model)   # <-- apply to raw model
        ema_applied = True

    if len(gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
    total_params = sum(p.numel() for p in model.parameters())

    # === 4. 逐个测试集推理 ===
    summary = []
    for subset in subsets:
        cfg.dataset.subset = subset
        save_path = os.path.join(test_root, subset)
        img_path = os.path.join(save_path, 'imgs')
        os.makedirs(img_path, exist_ok=True)

        logger = _reset_logger(
            os.path.join(save_path, f'{filename_all}.log'),
            name=f'{filename_all}_{subset}',
        )
        with open(os.path.join(save_path, f'{filename_all}.yaml'), "w") as f:
            f.write(cfg.dump())

        logger.info(
            f"[{subset}] ckpt={cfg.test.ckpt} | ema={'on' if ema_applied else 'off'} "
            f"| gpus={gpu_ids} | Total Parameters: {total_params:,}"
        )
        logger.info(
            f"[{subset}] Model scale={cfg.model.scale}: dim={cfg.model.dim}, "
            f"cond_dim={cfg.model.cond_dim}, trans_layers={cfg.model.trans_layers}, "
            f"rot_layers={cfg.model.rot_layers}, "
            f"num_heads={cfg.model.num_heads}"
        )
        logger.info(f"[{subset}] dir={save_path}")

        seed_worker, set_gen = set_seed(cfg.rd_seed)
        try:
            test_loader = build_dataloader(cfg, phase='test', worker_init=seed_worker, gen=set_gen)
        except Exception as e:
            logger.error(f"[{subset}] 数据集加载失败，跳过：{type(e).__name__}: {e}")
            continue

        if cfg.debug.is_test_debug:
            max_batches = cfg.debug.max_test_batches
            batch_size = test_loader.batch_size
            dataset_size = len(test_loader.dataset)
            sampled_indices = random.sample(
                range(dataset_size), min(max_batches * batch_size, dataset_size)
            )
            test_loader = DataLoader(
                Subset(test_loader.dataset, sampled_indices),
                batch_size=batch_size, shuffle=False,
                num_workers=test_loader.num_workers, pin_memory=True,
                worker_init_fn=seed_worker, generator=set_gen,
            )
        logger.info(
            f"[{subset}] samples={len(test_loader.dataset)} "
            f"num_workers={cfg.test.num_workers} batch_size={cfg.test.batch_size}"
        )

        pose = test(cfg, model, test_loader, device, logger, img_path)
        summary.append((subset, len(test_loader.dataset), pose))

    print("\n===== SPEED+ summary =====")
    for subset, n, pose in summary:
        print(f"{subset:9s} n={n:6d}  pose={pose:.5f}")
    print(f"outputs under: {test_root}/<subset>/")
