import os
import re
import glob
import json
import random
import argparse

import torch
import torch.nn as nn

from tqdm import tqdm
from datetime import datetime
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from utils.functions import set_seed, sixd_to_rotmat, rotation_matrix_angle_error, ensemble_medoid, symmetry_disambiguate
from utils.utils import get_logger, get_optimizer, get_scheduler, unfreeze_ready_encoders, align_scheduler_on_resume
from utils.ema import EMAHelper
from utils.visualize import plot_3dbbox
from utils.config import CFG_BIDIFFPOSE, load_config, resolve_derived

from dataset.dataset_preprocessed_BitDSSD import build_dataloader
from BiDiffPose.diffusion import BiDiffPose, SupervisedLoss, SpeedLoss
from BiDiffPose.model_scale import SCALE_CHOICES

def parse_args():
    parser = argparse.ArgumentParser(description="Train BiDiffPose with the configuration in cfg/*.yaml.")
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
        "--train_ckpt_pth",
        type=str,
        default=None,
        help="path to checkpoint for resuming training (cfg.train.ckpt_pth)",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default=CFG_BIDIFFPOSE,
        help="config yaml (default: cfg/bidiffpose.yaml)",
    )
    return parser.parse_args()

def init(scale=None, subset=None, cfg_file=CFG_BIDIFFPOSE):
    """加载 cfg/bidiffpose.yaml，并补齐派生字段。

    - ``scale`` / ``subset`` 为 None 时直接用 yaml 中的值（yaml 默认 s3），非 None 时覆盖
    - model.dim / cond_dim / num_heads ... 由 model.scale 解析
    - dataset.camera_json_path / bbox_json_path / axis_len：yaml 为 null 时按
      dataset_root / dataset_name / subset 推导
    - scheduler.total_steps / warmup_steps：按数据集规模预估（训练脚本会用真实 batch 数重算）
    """
    cfg = load_config(cfg_file)
    if scale is not None:
        cfg.model.scale = scale
    if subset is not None:
        cfg.dataset.subset = subset
    return resolve_derived(cfg)

def train(cfg, epoch, model, dataloader, loss_fn, optimizer, scheduler, scaler, device, logger, writer, ema_helper=None):
    model.train()

    sum_t_loss = 0.0
    sum_r_loss = 0.0
    sum_total_loss = 0.0
    avg_t = avg_r = avg_total = 0.0
    last_t = last_r = last_total = 0.0

    total_batches = len(dataloader)
    logger.info(f"Start epoch {epoch}, lr = {optimizer.param_groups[0]['lr']:.2e}")

    pbar = tqdm(enumerate(dataloader), total=total_batches, desc=f"Epoch {epoch}/{cfg.train.max_epoch}", ncols=120)

    for batch_idx, batch in pbar:
        high_rgb = batch['high_rgb'].to(device)
        pts = batch['pts'].to(device)
        gt_t = batch['t'].to(device)
        gt_r6 = batch['r'][:, :, :2].reshape(gt_t.size(0), 6).to(device)
        
        optimizer.zero_grad()
        with autocast(device_type="cuda"):
            output = model(high_rgb, pts, gt_t, gt_r6)
            t_loss, r_loss, total_loss = loss_fn(output)

        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        if ema_helper is not None:
            ema_helper.update(model)   # update() 内部会 unwrap DataParallel；从第 1 步就开始维护

        last_t, last_r, last_total = t_loss.item(), r_loss.item(), total_loss.item()
        sum_t_loss += last_t
        sum_r_loss += last_r
        sum_total_loss += last_total
        avg_t = sum_t_loss / (batch_idx + 1)
        avg_r = sum_r_loss / (batch_idx + 1)
        avg_total = sum_total_loss / (batch_idx + 1)

        global_step = (epoch - 1) * total_batches + batch_idx + 1
        writer.add_scalar('TrainLoss/t', last_t, global_step)
        writer.add_scalar('TrainLoss/r', last_r, global_step)
        writer.add_scalar('TrainLoss/total', last_total, global_step)

        pbar.set_postfix({
            # "t": f"{last_t:.4f}",
            # "r": f"{last_r:.4f}",
            # "total": f"{last_total:.4f}",
            "avg_t": f"{avg_t:.4f}",
            "avg_r": f"{avg_r:.4f}",
            "avg_total": f"{avg_total:.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.3e}"
        })

        if cfg.scheduler.name == "LinearWarmup_CosineDecay":
            scheduler.step()

    if cfg.scheduler.name == "WarmupCooldown":
        scheduler.step()

    writer.add_scalar('TrainAvgLoss/avg_t', avg_t, epoch)
    writer.add_scalar('TrainAvgLoss/avg_r', avg_r, epoch)
    writer.add_scalar('TrainAvgLoss/avg_total', avg_total, epoch)
    logger.info(f"Finish epoch {epoch}: avg_t={avg_t:.4f}, avg_r={avg_r:.4f}, avg_total={avg_total:.4f}")

@torch.no_grad()
def validate(cfg, epoch, model, dataloader, loss_fn, device, logger, writer, img_path):
    if cfg.debug.is_val_debug:
        max_batches = cfg.debug.max_val_batches
        batch_size = dataloader.batch_size
        dataset_size = len(dataloader.dataset)
        sampled_indices = random.sample(
            range(dataset_size), 
            min(max_batches*batch_size, dataset_size)
        )
        dataloader = DataLoader(
            Subset(dataloader.dataset, sampled_indices), 
            batch_size=batch_size, shuffle=False, 
            num_workers=dataloader.num_workers,
            worker_init_fn=seed_worker_init, generator=set_gen
        )

    model.eval()

    ens = max(1, int(getattr(cfg.test, 'ens', 1)))
    apply_sym = bool(getattr(cfg.test, 'sym_disambiguation', True))
    sym_mat = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=device))
    logger.info(
        f"Validation inference: steps={cfg.test.num_inference_steps}, "
        f"clip_sample={getattr(cfg.test, 'clip_sample', True)}, "
        f"ens={ens}, sym_disambiguation={apply_sym}"
    )

    sum_t_loss = 0.0
    sum_r_loss = 0.0
    sum_total_loss = 0.0
    avg_t = avg_r = avg_total = 0.0
    gt_and_pred_list = []

    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Validating (Epoch {epoch})", ncols=120)
    for batch_idx, batch in pbar:
        high_rgb = batch['high_rgb'].to(device)
        pts = batch['pts'].to(device)
        gt_t = batch['t'].to(device)
        gt_r = batch['r'].to(device)
        gt_r6 = gt_r[:, :, :2].reshape(gt_t.size(0), 6).to(device)

        # === K 次独立 DDIM 采样（初始噪声不同），medoid 聚合 ===
        pred_t_samples = []
        pred_r_samples = []
        for _ in range(ens):
            with autocast(device_type="cuda"):
                output = model(high_rgb, pts, gt_t, gt_r6)
            pred_t_samples.append(output['pred_t'].float())
            pred_r_samples.append(sixd_to_rotmat(output['pred_r'].float())) # [B, 6] -> [B, 3, 3]

        pred_t_agg, rotmat_medoid, _ = ensemble_medoid(pred_t_samples, pred_r_samples)
        rotmat_final = (
            symmetry_disambiguate(rotmat_medoid, gt_r, sym_mat) if apply_sym else rotmat_medoid
        )

        output = {"pred_t": pred_t_agg, "pred_r": rotmat_final, "pred_r_raw": rotmat_medoid}

        # if batch_idx % max(1, (len(dataloader) // 100)) == 0:
        #     plot_3dbbox(cfg, batch, output, img_path, is_plot_gt=False, is_plot_pred=False, is_plot_pred_compared=True)

        with torch.autocast(device_type=device.type, enabled=False):
            t_loss, r_loss, total_loss = loss_fn(output, gt_t.float(), gt_r.float())

        sum_t_loss += t_loss.item()
        sum_r_loss += r_loss.item()
        sum_total_loss += total_loss.item()
        avg_t = sum_t_loss / (batch_idx + 1)
        avg_r = sum_r_loss / (batch_idx + 1)
        avg_total = sum_total_loss / (batch_idx + 1)

        pbar.set_postfix({
            # "t": f"{last_t:.4f}",
            # "r": f"{last_r:.4f}",
            # "total": f"{last_total:.4f}",
            "avg_t": f"{avg_t:.4f}",
            "avg_r": f"{avg_r:.4f}",
            "avg_total": f"{avg_total:.4f}"
        })

        rgb_path_batch = batch["rgb_path"]
        gt_t_np = gt_t.float().cpu().numpy()
        gt_r_np = gt_r.float().cpu().numpy()
        pred_t_np = pred_t_agg.float().cpu().numpy()
        pred_r_np = rotmat_final.float().cpu().numpy()
        pred_r_raw_np = rotmat_medoid.float().cpu().numpy()

        for i, rgb_path in enumerate(rgb_path_batch):
            gt_and_pred_list.append({
                "rgb_path": rgb_path,
                "gt_t": gt_t_np[i].tolist(),
                "pred_t": pred_t_np[i].tolist(),
                "t_error": (pred_t_np[i] - gt_t_np[i]).tolist(),
                "gt_r": gt_r_np[i].reshape(-1).tolist(),
                "pred_r": pred_r_np[i].reshape(-1).tolist(),
                "pred_r_raw": pred_r_raw_np[i].reshape(-1).tolist(),
                "r_error": float(rotation_matrix_angle_error(gt_r_np[i], pred_r_np[i])),
                "r_error_raw": float(rotation_matrix_angle_error(gt_r_np[i], pred_r_raw_np[i])),
            })

    # 统计发散样本：DDIM 无 clip 时，早期模型的平移预测可以爆到 1e2~1e6 m，
    # 单个样本就能主导 avg_t（米制 MSE），所以单独报出来
    n_bad = sum(
        1 for rec in gt_and_pred_list
        if any(abs(v) > 1e3 or v != v for v in rec["pred_t"])
    )
    if n_bad:
        logger.warning(
            f"Validation: {n_bad}/{len(gt_and_pred_list)} 个样本平移预测发散"
            f"（非有限或 |t|>1km），avg_t 会被它们主导"
        )

    writer.add_scalar('ValAvgLoss/avg_t', avg_t, epoch)
    writer.add_scalar('ValAvgLoss/avg_r', avg_r, epoch)
    writer.add_scalar('ValAvgLoss/avg_total', avg_total, epoch)
    logger.info(f"Validation at epoch {epoch}: avg_t={avg_t:.4f}, avg_r={avg_r:.4f}, avg_total={avg_total:.4f}")

    json_path = os.path.join(img_path, 'gt_and_pred.json')
    with open(json_path, 'w') as f:
        json.dump(gt_and_pred_list, f, indent=2)
    logger.info(f"Validation predictions saved to {json_path}")

    return avg_total

if __name__ == "__main__":
    args = parse_args()
    cfg = init(scale=args.scale, cfg_file=args.cfg)
    cfg.gpus = args.gpus
    if args.train_ckpt_pth is not None:
        cfg.train.ckpt_pth = args.train_ckpt_pth

    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    filename_all = os.path.splitext(os.path.basename(__file__))[0]
    filename = filename_all.replace("train", "bidiffpose")

    save_path = os.path.join(
        'workingdir', filename, 'train', 
        f'{timestamp}',
    )
    os.makedirs(save_path, exist_ok=True)
    logs_path = os.path.join(save_path, 'logs')
    ckpt_path = os.path.join(save_path, 'ckpts')
    img_path = os.path.join(save_path, 'imgs')
    os.makedirs(logs_path, exist_ok=True)
    os.makedirs(ckpt_path, exist_ok=True)
    os.makedirs(img_path, exist_ok=True)

    logger = get_logger(path=os.path.join(save_path, f'{filename_all}.log'))

    # === 3. 固定随机种子 ===
    seed_worker_init, set_gen = set_seed(cfg.rd_seed)

    # === 4. 构建数据集（先建，才能用真实样本数命名输出目录）===
    train_loader = build_dataloader(cfg, phase='train', worker_init=seed_worker_init, gen=set_gen)
    dataset_size = len(train_loader.dataset)
    if cfg.debug.is_train_debug: # Debug 模式下随机取 max_train_batches 个 batch
        max_batches = cfg.debug.max_train_batches
        batch_size = train_loader.batch_size
        total_indices = list(range(dataset_size))
        sampled_indices = random.sample(total_indices, min(max_batches * batch_size, dataset_size))
        sampled_subset = Subset(train_loader.dataset, sampled_indices)
        train_loader = DataLoader(sampled_subset, batch_size=batch_size, shuffle=False,
                                  num_workers=train_loader.num_workers, pin_memory=True,
                                  worker_init_fn=seed_worker_init, generator=set_gen)
        dataset_size = len(train_loader.dataset)

    val_loader = build_dataloader(cfg, phase='validation')
    valset_size = len(val_loader.dataset)
    if cfg.debug.is_val_debug:
        valset_size = min(cfg.debug.max_val_batches * val_loader.batch_size, valset_size)

    # === 学习率调度的步数必须按**实际** dataloader 的 batch 数算 ===
    # 否则 debug 子集 / 换数据集时，cfg.dataset.train_dataset_size 与真实步数不符：
    #   warmup 会被拉长到几十个 epoch，而余弦退火永远走不到，lr 全程不衰减。
    steps_per_epoch = len(train_loader)
    cfg.scheduler.total_steps = cfg.train.max_epoch * steps_per_epoch
    cfg.scheduler.warmup_steps = int(cfg.scheduler.total_steps * cfg.scheduler.warmup_ratio)

    with open(f'{save_path}/{filename_all}.yaml', "w") as f:
        f.write(cfg.dump())
    logger.info(f"cfg saved in: {save_path}/{filename_all}.yaml")
    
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
    
    logger.info(f"dataloader_num_workers={cfg.train.num_workers}, batch_size={cfg.train.batch_size}, "
                f"train={dataset_size}, val={valset_size}")
    
    logger.info(
        f"scheduler: steps/epoch={steps_per_epoch}, total_steps={cfg.scheduler.total_steps}, "
        f"warmup_steps={cfg.scheduler.warmup_steps} "
        f"(~{cfg.scheduler.warmup_steps / max(1, steps_per_epoch):.1f} epoch), "
        f"peak_lr={cfg.optim.lr:.1e}"
    )
    
    # === 5. 模型构建（先构建、再 to(device)，最后 DataParallel） ===
    model = BiDiffPose(cfg)
    
    gpu_ids = [int(i) for i in cfg.gpus.split(",")]
    main_gpu = gpu_ids[0]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(main_gpu)
        logger.info(f"Using GPUs physical={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} local={gpu_ids}")
    else:
        logger.info("Using CPU")
    model.to(device)

    if len(gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
        logger.info(f"Model wrapped with DataParallel on devices {gpu_ids}")

    ema_helper = EMAHelper(mu=cfg.ema.ema_rate) if cfg.ema.is_ema else None

    optimizer = get_optimizer(cfg, model.parameters())
    scheduler = get_scheduler(cfg, optimizer, dataset_size)

    scaler = GradScaler()
    noise_loss_fn = SupervisedLoss(alpha=cfg.model.tloss, beta=cfg.model.rloss).to(device)
    pose_loss_fn = SpeedLoss().to(device)
    writer = SummaryWriter(log_dir=logs_path)

    raw_model = model.module if isinstance(model, torch.nn.DataParallel) else model

    # === 断点恢复：权重 -> 优化器 -> 调度器 -> scaler，顺序固定；EMA 在全部加载完之后处理 ===
    ckpt = None
    if cfg.train.ckpt_pth and os.path.isfile(cfg.train.ckpt_pth):
        ckpt = torch.load(cfg.train.ckpt_pth, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint 与模型结构不匹配（scale={cfg.model.scale} 对吗？）"
                f"missing={missing[:5]}... unexpected={unexpected[:5]}..."
            )
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            logger.warning("Checkpoint 无 optimizer 状态，优化器从零开始")
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
            align_scheduler_on_resume(cfg, ckpt, scheduler, optimizer, logger)
        else:
            logger.warning("Checkpoint 无 scheduler 状态，学习率调度从零开始")
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        else:
            logger.warning("Checkpoint 无 scaler 状态，GradScaler 从零开始")
        if "ema" in ckpt and ema_helper is None:
            logger.warning("Checkpoint has EMA weights but cfg.ema.is_ema=False; EMA state ignored")

        logger.info(f"Loading checkpoint from {cfg.train.ckpt_pth}")
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info(
            f"Resuming from epoch {start_epoch}, LR = {optimizer.param_groups[0]['lr']:.3e}, "
            f"scheduler_step = {scheduler.last_epoch}"
        )
    else:
        start_epoch = 1

    # === EMA 初始化 / 恢复（必须在权重加载之后，否则 shadow 会和权重错位）===
    if ema_helper is not None:
        if ckpt is not None and "ema" in ckpt:
            ema_helper.load_state_dict(ckpt["ema"], device=device)
            added = ema_helper.register_missing(raw_model)   # 兼容旧 ckpt（当时编码器没进 EMA）
            logger.info(
                f"EMA 恢复: shadow={len(ema_helper.shadow)} 个张量（补齐 {added} 个）"
            )
        else:
            n = ema_helper.register(raw_model)   # 从头训练 / ckpt 无 EMA：用当前权重初始化
            logger.info(f"EMA 初始化: shadow={n} 个张量（从第 1 步开始维护）")
        uncovered = ema_helper.missing_keys(raw_model)
        if uncovered:
            logger.warning(f"EMA 未覆盖 {len(uncovered)} 个参数: {uncovered[:5]}")
        # 优化器状态里的 step 数（用于确认“真的接上了”）
        opt_steps = [int(v["step"].item()) for v in optimizer.state.values() if "step" in v]
        logger.info(f"optimizer state: {len(optimizer.state)} 个参数有状态，最大 step={max(opt_steps) if opt_steps else 0}")

    # === 解冻策略：先把“起始 epoch 应有的状态”对齐，再统计参数量 ===
    # 否则 start_unfreeze 早已到期时会打印冻结态的 trainable 数值，少报编码器那 ~12M。
    start_unfreeze = int(getattr(cfg.train, 'start_unfreeze', 0) or 0)
    if start_unfreeze <= 0:
        logger.info('编码器解冻策略: 全程冻结（start_unfreeze<=0）')
    elif start_unfreeze <= start_epoch:
        logger.info(
            f'编码器解冻策略: start_unfreeze={start_unfreeze} 已到期（起始 epoch={start_epoch}），'
            f'本轮起即为全量训练'
        )
    else:
        logger.info(f'编码器解冻策略: 第 {start_unfreeze} 个 epoch 起解冻')
    unfreeze_ready_encoders(start_epoch, raw_model, start_unfreeze, ema_helper, optimizer, logger)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    raw = model.module if isinstance(model, torch.nn.DataParallel) else model

    logger.info(f"Total Parameters: {total_params:,}")
    logger.info(f"trainable parameters: {trainable_params:,}")
            
    logger.info(
        f"encoders: rgb={'frozen (weights+BN)' if raw.freeze_rgb_encoder else 'trainable'}"
        f" / {'pretrained' if getattr(raw, 'rgb_pretrained', True) else 'random-init'} | "
        f"pc={'frozen (weights+BN)' if raw.freeze_pc_encoder else 'trainable'}"
        f" / {'pretrained' if getattr(raw, 'pc_pretrained', True) else 'random-init'}"
    )
    
    best_val_total = float('inf') # 用 avg_total（SpeedLoss 的 trans + rot）选 best，值越小越好

    for epoch in range(start_epoch, cfg.train.max_epoch + 1):
        # 幂等：正常训练到点触发一次；从已解冻的 ckpt 恢复时首个 epoch 就补齐
        unfreeze_ready_encoders(epoch, raw_model, start_unfreeze, ema_helper, optimizer, logger)

        train(cfg, epoch, model, train_loader, noise_loss_fn, optimizer, scheduler, scaler, device, logger, writer, ema_helper)
        raw_model = model.module if isinstance(model, torch.nn.DataParallel) else model
        checkpoint = {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "scheduler_total_steps": cfg.scheduler.total_steps,
        }
        if ema_helper is not None:
            checkpoint["ema"] = ema_helper.state_dict()

        torch.save(checkpoint, os.path.join(ckpt_path, f"epoch{epoch}.pth"))
        old_ckpt_path = os.path.join(ckpt_path, f"epoch{epoch - cfg.train.num_save_pth}.pth")
        if os.path.exists(old_ckpt_path):
            try:
                os.remove(old_ckpt_path)
            except Exception as e:
                logger.warning(f"Failed to delete {old_ckpt_path}: {e}")

        if epoch > cfg.train.start_val_epoch > 0 and epoch % cfg.train.val_interval == 0:
            img_save_path = os.path.join(img_path, f'epoch{epoch}')
            os.makedirs(img_save_path, exist_ok=True)

            val_model = ema_helper.ema_copy(raw_model) if ema_helper else raw_model
            val_total = validate(cfg, epoch, val_model, val_loader, pose_loss_fn, device, logger, writer, img_save_path)

            if val_total < best_val_total:
                best_val_total = val_total
                torch.save(checkpoint, os.path.join(ckpt_path, f"best_epoch{epoch}.pth"))
                logger.info(
                    f"Best validation checkpoint saved at epoch {epoch} with avg_total={val_total:.4f}"
                )
                
                # 删除旧best_ckpt
                best_ckpts = glob.glob(os.path.join(ckpt_path, "best_epoch*.pth"))

                def extract_epoch(f):
                    match = re.search(r"best_epoch(\d+)\.pth", f)
                    return int(match.group(1)) if match else -1
                best_ckpts.sort(key=extract_epoch)

                while len(best_ckpts) > cfg.train.num_save_pth:
                    to_delete = best_ckpts.pop(0)
                    try:
                        os.remove(to_delete)
                    except Exception as e:
                        logger.warning(f"Failed to delete {to_delete}: {e}")
    writer.close()
