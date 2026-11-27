import os
import json
import torch
import random
import argparse

import torch
import torch.nn as nn

from tqdm import tqdm
from datetime import datetime
from torch.amp import autocast
from torch.utils.data import DataLoader, Subset

from utils.functions import set_seed, sixd_to_rotmat, rotation_matrix_angle_error, ensemble_medoid, symmetry_disambiguate
from utils.utils import get_logger
from utils.ema import EMAHelper
from utils.visualize import plot_3dbbox
from utils.config import CFG_BIDIFFPOSE, load_config, resolve_derived

from dataset.dataset_preprocessed_BitDSSD import build_dataloader, npy_cache_dir
from BiDiffPose.diffusion import BiDiffPose, SpeedLoss
from BiDiffPose.model_scale import SCALE_CHOICES

def parse_args():
    parser = argparse.ArgumentParser(description="Test BiDiffPose with the configuration in cfg/*.yaml.")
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
        "--subset",
        type=str,
        default=None,
        choices=["synthetic", "real"],
        help="override cfg.dataset.subset for the first phase (yaml value when omitted)",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default=CFG_BIDIFFPOSE,
        help="config yaml (default: cfg/bidiffpose.yaml)",
    )
    return parser.parse_args()

def init(scale=None, subset=None, cfg_file=CFG_BIDIFFPOSE):
    """加载 cfg/bidiffpose.yaml，并补齐派生字段（与 train.py 使用同一套配置来源）。

    - ``scale`` / ``subset`` 为 None 时直接用 yaml 中的值，非 None 时覆盖
    - model.dim / cond_dim / num_heads ... 由 model.scale 解析
    - dataset.camera_json_path / bbox_json_path / axis_len：yaml 为 null 时按
      dataset_root / dataset_name / subset 推导
    """
    cfg = load_config(cfg_file)
    if scale is not None:
        cfg.model.scale = scale
    if subset is not None:
        cfg.dataset.subset = subset
    return resolve_derived(cfg)


def evaluate(cfg, raw_records, logger, img_path=None, plot_every=0):

    apply_sym = bool(getattr(cfg.test, "sym_disambiguation", True))
    sym_mat = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float32))
    loss_fn = SpeedLoss()  # 位姿指标（alpha=beta=1），在 fp32 CPU 上计算

    rgb_paths = [rec["rgb_path"] for rec in raw_records]
    gt_t = torch.as_tensor([rec["gt_t"] for rec in raw_records], dtype=torch.float32)      # [N,3]
    gt_r6 = torch.as_tensor([rec["gt_r6"] for rec in raw_records], dtype=torch.float32)    # [N,6]
    pred_t = torch.as_tensor([rec["pred_t"] for rec in raw_records], dtype=torch.float32)  # [N,K,3]
    pred_r6 = torch.as_tensor([rec["pred_r6"] for rec in raw_records], dtype=torch.float32)  # [N,K,6]
    if pred_t.dim() != 3 or pred_r6.dim() != 3:
        raise ValueError("pred_t / pred_r6 必须是每样本 K 个采样的列表（[K,3] / [K,6]）")

    n_samples, ens = pred_t.shape[0], pred_t.shape[1]
    gt_r = sixd_to_rotmat(gt_r6)      # [N,3,3]
    pred_r = sixd_to_rotmat(pred_r6)  # [N,K,3,3]

    # K 次采样 medoid 聚合（GT-free）
    pred_t_agg, rotmat_medoid, _ = ensemble_medoid(
        [pred_t[:, k] for k in range(ens)],
        [pred_r[:, k] for k in range(ens)],
    )   # [N,3], [N,3,3]

    # 对称等价类选取（度量侧规范化，依赖 GT）
    rotmat_final = (
        symmetry_disambiguate(rotmat_medoid, gt_r, sym_mat) if apply_sym else rotmat_medoid
    )

    # 位姿指标必须用 fp32：fp16 下 trace≈3 时 acos 会丢失全部有效位
    with torch.autocast(device_type="cpu", enabled=False):
        trans_loss, rot_loss, total_loss = loss_fn(
            {"pred_t": pred_t_agg, "pred_r": rotmat_final}, gt_t, gt_r
        )

    logger.info(
        f"Evaluate: n={n_samples}, ens={ens}, sym_disambiguation={apply_sym}"
    )

    gt_t_np = gt_t.numpy()
    gt_r_np = gt_r.numpy()
    pred_t_np = pred_t_agg.numpy()
    pred_r_np = rotmat_final.numpy()
    pred_r_raw_np = rotmat_medoid.numpy()

    gt_and_pred_list = []
    for i in range(n_samples):
        gt_and_pred_list.append({
            "rgb_path": rgb_paths[i],
            "gt_t": gt_t_np[i].tolist(),
            "pred_t": pred_t_np[i].tolist(),
            "t_error": (pred_t_np[i] - gt_t_np[i]).tolist(),
            "gt_r": gt_r_np[i].reshape(-1).tolist(),
            "pred_r": pred_r_np[i].reshape(-1).tolist(),
            "pred_r_raw": pred_r_raw_np[i].reshape(-1).tolist(),
            "r_error": float(rotation_matrix_angle_error(gt_r_np[i], pred_r_np[i])),  # 对称消歧后
            "r_error_raw": float(rotation_matrix_angle_error(gt_r_np[i], pred_r_raw_np[i])),  # 未消歧
        })

    # 可选：每 plot_every 个样本画一张 GT/预测对比图（直接从 rgb_path 读图，无需 dataloader）
    if img_path is not None and plot_every:
        for i in range(0, n_samples, plot_every):
            batch_i = {
                "rgb_path": [rgb_paths[i]],
                "t": gt_t[i:i + 1],
                "r": gt_r[i:i + 1].reshape(1, 9),
            }
            output_i = {"pred_t": pred_t_agg[i:i + 1], "pred_r": rotmat_final[i:i + 1]}
            # plot_3dbbox(
            #     cfg, batch_i, output_i, img_path,
            #     is_plot_gt=False, is_plot_pred=False, is_plot_pred_compared=True,
            # )

    return gt_and_pred_list, float(trans_loss), float(rot_loss), float(total_loss)

@torch.no_grad()
def test(cfg, model, dataloader, device, logger, img_path):

    model.eval()

    ens = max(1, int(getattr(cfg.test, 'ens', 1)))
    apply_sym = bool(getattr(cfg.test, 'sym_disambiguation', True))
    logger.info(
        f"Test inference: steps={cfg.test.num_inference_steps}, "
        f"clip_sample={getattr(cfg.test, 'clip_sample', True)}, "
        f"ens={ens}, sym_disambiguation={apply_sym}"
    )

    raw_records = []

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Testing", ncols=120)
    for batch_idx, batch in pbar:
        high_rgb = batch['high_rgb'].to(device)
        pts = batch['pts'].to(device)
        gt_t = batch['t'].to(device)
        gt_r = batch['r'].to(device)
        gt_r6 = gt_r[:, :, :2].reshape(gt_t.size(0), 6)

        # === K 次独立 DDIM 采样（初始噪声不同），只收集原始输出 ===
        pred_t_samples = []
        pred_r6_samples = []
        for _ in range(ens):
            with autocast(device_type="cuda"):
                output = model(high_rgb, pts, gt_t, gt_r6)
            pred_t_samples.append(output['pred_t'].float().cpu())
            pred_r6_samples.append(output['pred_r'].float().cpu()) # [B, 6]

        gt_t_np = gt_t.float().cpu().numpy()
        gt_r6_np = gt_r6.float().cpu().numpy()
        pred_t_np = torch.stack(pred_t_samples, dim=1).numpy()   # [B, K, 3]
        pred_r6_np = torch.stack(pred_r6_samples, dim=1).numpy()  # [B, K, 6]

        for i, rgb_path in enumerate(batch["rgb_path"]):
            raw_records.append({
                "rgb_path": rgb_path,
                "gt_t": gt_t_np[i].tolist(),
                "gt_r6": gt_r6_np[i].tolist(),
                "pred_t": pred_t_np[i].tolist(),
                "pred_r6": pred_r6_np[i].tolist(),
            })

        pbar.set_postfix({"n": len(raw_records)})

    if not raw_records:
        logger.warning("Testing dataloader is empty; skip testing")
        return []

    # === 阶段 1 产物：只保存原始模型输出（6D，未聚合） ===
    raw_path = os.path.join(os.path.dirname(img_path), 'model_raw_output.json')
    with open(raw_path, 'w') as f:
        json.dump(raw_records, f, indent=2)
    logger.info(f"Raw model outputs saved to {raw_path} (n={len(raw_records)}, ens={ens})")
    return raw_records

if __name__ == "__main__":
    args = parse_args()
    cfg = init(scale=args.scale, subset=args.subset, cfg_file=args.cfg)
    cfg.gpus = args.gpus
    if args.test_ckpt_pth is not None:
        cfg.test.ckpt = args.test_ckpt_pth

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    filename_all = os.path.splitext(os.path.basename(__file__))[0]
    ckpt_parts = os.path.normpath(cfg.test.ckpt).split(os.sep)

    if 'workingdir' in ckpt_parts:
        filename = ckpt_parts[ckpt_parts.index('workingdir') + 1]
    else:
        filename = filename_all.replace("test", "bidiffpose")

    save_path = os.path.join(
        'workingdir', filename, 'test', 
        # f'{timestamp}'
    )
    os.makedirs(save_path, exist_ok=True)
    img_path = os.path.join(save_path, 'imgs')
    os.makedirs(img_path, exist_ok=True)

    # 创建日志文件
    logger = get_logger(path=os.path.join(save_path, f'{filename_all}.log'))

    # real 子集没有离线 npy 缓存：自动回退到在线读取（SateDataset，逐张读 PNG）
    if cfg.dataset.npy_cache:
        cache_meta = os.path.join(npy_cache_dir(cfg, 'test'), 'meta.json')
        if not os.path.isfile(cache_meta):
            print(f"[bdp6_test] npy cache missing at {cache_meta}; falling back to on-the-fly SateDataset", flush=True)
            cfg.dataset.npy_cache = False

    # === 3. 固定随机种子 ===
    seed_worker, set_gen = set_seed(cfg.rd_seed)

    # === 4. 构建数据集（先建，才能用真实样本数命名输出目录）===
    test_loader = build_dataloader(cfg, phase='test', worker_init=seed_worker, gen=set_gen)
    dataset_size = len(test_loader.dataset)
    if cfg.debug.is_test_debug:
        max_batches = cfg.debug.max_test_batches
        batch_size = test_loader.batch_size
        total_indices = list(range(dataset_size))
        sampled_indices = random.sample(total_indices, min(max_batches * batch_size, dataset_size))
        sampled_subset = Subset(test_loader.dataset, sampled_indices)
        test_loader = DataLoader(sampled_subset, batch_size=batch_size, shuffle=False,
                                 num_workers=test_loader.num_workers, pin_memory=True,
                                 worker_init_fn=seed_worker, generator=set_gen)
        dataset_size = len(test_loader.dataset)

    with open(f'{save_path}/{filename_all}.yaml', "w") as f:
        f.write(cfg.dump())
    logger.info(f"cfg.yaml saved in: {save_path}/{filename_all}.yaml")

    logger.info(
        f"Model scale={cfg.model.scale}: dim={cfg.model.dim}, cond_dim={cfg.model.cond_dim}, "
        f"trans_layers={cfg.model.trans_layers}, rot_layers={cfg.model.rot_layers} | "
        f"derived head_dim={cfg.model.head_dim}, "
        f"num_heads={cfg.model.num_heads}, pc_dim={cfg.model.pc_dim}"
    )

    logger.info(
        f"dataset={cfg.dataset.dataset_name}/{cfg.dataset.subset} "
        f"depth_type={cfg.dataset.depth_type} "
        f"units(t_unit={cfg.dataset.t_unit}, depth_encoding={cfg.dataset.depth_encoding}, "
        f"eval_mask={cfg.dataset.eval_mask})"
    )

    logger.info(f"dataloader_num_workers={cfg.test.num_workers}, batch_size={cfg.test.batch_size}, "
                f"test={dataset_size}")

    # === 5. 模型构建（先构建、再 to(device)，最后 DataParallel） ===
    model = BiDiffPose(cfg) # 实例化模型对象 DiffRGB，还没有移动到 GPU

    gpu_ids = [int(i) for i in cfg.gpus.split(",")]
    main_gpu = gpu_ids[0]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(main_gpu)
        logger.info(f"Using GPUs physical={os.environ['CUDA_VISIBLE_DEVICES']} local={gpu_ids}")
    else:
        logger.info("Using CPU")
    model.to(device)

    if len(gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
        logger.info(f"Model wrapped with DataParallel on devices {gpu_ids}")

    if not os.path.exists(cfg.test.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.test.ckpt}")
    logger.info(f"Loading checkpoint from {cfg.test.ckpt}")
    ckpt = torch.load(cfg.test.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)

    if "ema" in ckpt and cfg.ema.is_ema:
        ema_helper = EMAHelper()
        ema_helper.load_state_dict(ckpt["ema"], device=device)
        uncovered = ema_helper.missing_keys(model)   # 旧 ckpt 的编码器不在 EMA 里
        ema_helper.ema(model)
        logger.info(
            f"Loaded EMA weights: {len(ema_helper.shadow)} 个张量"
            + (f"（{len(uncovered)} 个参数不在 EMA 中，沿用 ckpt['model'] 的值）" if uncovered else "")
        )
    elif "ema" in ckpt:
        logger.warning("Checkpoint has EMA weights but cfg.ema.is_ema=False; EMA state ignored")

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total Parameters: {total_params:,}")

    # === 6. 阶段 1：K 次独立 DDIM 采样，落盘原始输出（6D）===
    raw_records = test(cfg, model, test_loader, device, logger, img_path)
    if not raw_records:
        logger.warning("No prediction produced; skip evaluation")
        raise SystemExit(0)

    # === 7. 阶段 2：6D->R + medoid + 对称消歧 + 指标 + 可视化 ===
    gt_and_pred_list, avg_t, avg_r, avg_total = evaluate(cfg, raw_records, logger, img_path=img_path)

    json_path = os.path.join(os.path.dirname(img_path), 'gt_and_pred.json')
    with open(json_path, 'w') as f:
        json.dump(gt_and_pred_list, f, indent=2)

    logger.info(
        f"Testing ({cfg.dataset.subset}): t={avg_t:.4f}, r={avg_r:.4f}, total={avg_total:.4f}"
    )
    logger.info(f"Test predictions saved to {json_path}")


    # ============================================================
    # testing on real（复用同一份权重，只换 real 子集的配置与数据）
    # 产物目录结构与上面完全一致：
    #   .../test_on_real/{imgs/, {}.yaml, {}.log, model_raw_output.json, gt_and_pred.json}
    # ============================================================
    cfg = init(scale=args.scale, subset='real', cfg_file=args.cfg)
    cfg.gpus = args.gpus
    if args.test_ckpt_pth is not None:
        cfg.test.ckpt = args.test_ckpt_pth

    save_path = os.path.join('workingdir', filename, 'test_on_real')
    os.makedirs(save_path, exist_ok=True)
    img_path = os.path.join(save_path, 'imgs')
    os.makedirs(img_path, exist_ok=True)

    # 创建日志文件（reset=True：避免同一 logger 把 real 的日志也写进 test/ 的 log）
    logger = get_logger(path=os.path.join(save_path, f'{filename_all}.log'))

    # real 子集没有离线 npy 缓存：自动回退到在线读取（SateDataset，逐张读 PNG）
    if cfg.dataset.npy_cache:
        cache_meta = os.path.join(npy_cache_dir(cfg, 'test'), 'meta.json')
        if not os.path.isfile(cache_meta):
            print(f"[bdp6_test] npy cache missing at {cache_meta}; falling back to on-the-fly SateDataset", flush=True)
            cfg.dataset.npy_cache = False

    # === 4. 构建 real 数据集 ===
    test_loader = build_dataloader(cfg, phase='test', worker_init=seed_worker, gen=set_gen)
    if cfg.debug.is_test_debug:
        max_batches = cfg.debug.max_test_batches
        batch_size = test_loader.batch_size
        dataset_size = len(test_loader.dataset)
        total_indices = list(range(dataset_size))
        sampled_indices = random.sample(total_indices, min(max_batches * batch_size, dataset_size))
        sampled_subset = Subset(test_loader.dataset, sampled_indices)
        test_loader = DataLoader(sampled_subset, batch_size=batch_size, shuffle=False,
                                 num_workers=test_loader.num_workers, pin_memory=True,
                                 worker_init_fn=seed_worker, generator=set_gen)
    dataset_size = len(test_loader.dataset)


    with open(f'{save_path}/{filename_all}.yaml', "w") as f:
        f.write(cfg.dump())
    logger.info(f"cfg.yaml saved in: {save_path}/{filename_all}.yaml")

    logger.info(
        f"dataset={cfg.dataset.dataset_name}/{cfg.dataset.subset} "
        f"depth_type={cfg.dataset.depth_type} "
        f"units(t_unit={cfg.dataset.t_unit}, depth_encoding={cfg.dataset.depth_encoding}, "
        f"eval_mask={cfg.dataset.eval_mask})"
    )
    logger.info(f"dataloader_num_workers={cfg.test.num_workers}, batch_size={cfg.test.batch_size}, "
                f"test={dataset_size}")

    # === 6. 阶段 1：K 次独立 DDIM 采样，落盘原始输出（6D）===
    raw_records = test(cfg, model, test_loader, device, logger, img_path)
    if not raw_records:
        logger.warning("No prediction produced; skip evaluation")
        raise SystemExit(0)

    # === 7. 阶段 2：6D->R + medoid + 对称消歧 + 指标 + 可视化 ===
    gt_and_pred_list, avg_t, avg_r, avg_total = evaluate(cfg, raw_records, logger, img_path=img_path)

    json_path = os.path.join(os.path.dirname(img_path), 'gt_and_pred.json')
    with open(json_path, 'w') as f:
        json.dump(gt_and_pred_list, f, indent=2)

    logger.info(
        f"Testing ({cfg.dataset.subset}): t={avg_t:.4f}, r={avg_r:.4f}, total={avg_total:.4f}"
    )
    logger.info(f"Test predictions saved to {json_path}")

    