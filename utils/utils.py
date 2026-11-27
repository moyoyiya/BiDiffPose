import os
import sys
import math
import copy
import torch
import logging
import inspect
import torch.nn as nn

import logging.handlers
from torch.optim import Adam, RMSprop, SGD

# 标记“本模块挂上去的” handler：同一进程里重复初始化 / 换日志文件时能精确摘掉。
# 否则 handler 会越叠越多，同一条日志被写 N 遍。
_LOG_HANDLER_TAG = '_bdp_managed_handler'


class _NoiseFilter(logging.Filter):
    """第三方库只保留 WARNING 及以上（diffusers / torch.hub 的 INFO 会淹没训练日志）。"""

    PREFIXES = ('diffusers', 'transformers', 'urllib3', 'matplotlib', 'PIL',
                'filelock', 'torch.hub', 'huggingface_hub', 'numba')

    def filter(self, record):
        return record.levelno >= logging.WARNING or not record.name.startswith(self.PREFIXES)


def _release_managed_handlers(*loggers):
    """摘掉本模块挂过的 handler。

    关键点：文件 handler 是「主 logger 与 root 共用」的同一个实例。如果某个脚本
    先后创建了多个命名的 logger（如 bdp1_speedplus_test.py 的逐子集 logger），
    在给新 logger 配置时不能把还挂在别的 logger 上的 handler 关掉，
    否则那个 logger 之后再写日志会报 “Logging error / I/O operation on closed file”。
    所以只有「已经没有任何 logger 引用」时才 close。
    """
    removed = []
    for lg in loggers:
        for handler in list(lg.handlers):
            if getattr(handler, _LOG_HANDLER_TAG, False):
                lg.removeHandler(handler)
                if all(handler is not h for h in removed):
                    removed.append(handler)

    still_used = {id(h) for h in logging.getLogger().handlers}
    for obj in logging.root.manager.loggerDict.values():
        if isinstance(obj, logging.Logger):
            still_used.update(id(h) for h in obj.handlers)

    for handler in removed:
        if id(handler) not in still_used:
            handler.close()


def _install_excepthook(logger):
    """未捕获异常也写进 .log（否则训练中途崩了只看到 exit code 1）。"""

    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logger.error("未捕获异常，进程退出", exc_info=(exc_type, exc, tb))

    sys.excepthook = hook


def setup_logging(path, main_name='logger', console_level=logging.DEBUG, save_level=logging.INFO,
                  root_console_level=logging.INFO, max_bytes=0, backup_count=0,
                  capture_warnings=True, install_excepthook=True):
    """统一的日志配置（幂等，可重复调用）。

    结构：
      * 主 logger（训练脚本用的那个）：自己的 console + 文件 handler，propagate=False；
      * root：给 ``logging.getLogger(__name__)`` 的模块（BiDiffPose.*、dataset.*）兜底，接同一份文件；
      * 文件 handler 两边**共用同一个实例**——各建一个会写两遍，且轮转时互相抢同一个文件。

    格式里只保留 ``%(module)s:%(lineno)d``（真正的发出位置）。以前同时打
    ``%(name)s``（= BiDiffPose.diffusion_v2）和 ``%(filename)s``（= diffusion_v2.py），
    同一个模块名在一条日志里出现了两次。
    """
    main_logger = logging.getLogger(main_name)
    root = logging.getLogger()

    # 1) 先摘掉上一次挂的 handler（重复调用 / 同进程换日志文件）
    _release_managed_handlers(main_logger, root)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(module)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S")
    noise = _NoiseFilter()

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    def _prepare(handler, level):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        handler.addFilter(noise)
        setattr(handler, _LOG_HANDLER_TAG, True)
        return handler

    # 2) 文件 handler（主 logger 与 root 共用）
    if max_bytes and backup_count:
        file_handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=int(max_bytes), backupCount=int(backup_count), encoding='utf-8')
    else:
        file_handler = logging.FileHandler(path, encoding='utf-8')
    _prepare(file_handler, save_level)

    # 3) 控制台：主 logger 与其它模块分开阈值。
    #    其它模块默认从 INFO 起（BiDiffPose1.* / dataset.* 的 INFO 都集中在启动阶段，量很小）；
    #    第三方库的 INFO（diffusers / torch.hub / matplotlib …）由 _NoiseFilter 挡住，
    #    所以不会把 tqdm 刷乱。想要更安静就传 root_console_level=logging.WARNING。
    console_main = _prepare(logging.StreamHandler(sys.stdout), console_level)
    console_root = _prepare(logging.StreamHandler(sys.stdout), root_console_level)

    # 4) 挂载
    main_logger.setLevel(logging.DEBUG)
    main_logger.propagate = False          # 只走自己的 handler，避免再经 root 写一遍
    main_logger.addHandler(console_main)
    main_logger.addHandler(file_handler)

    # root 不给 DEBUG，子 logger 的 INFO 连 LogRecord 都不会创建
    root.setLevel(logging.DEBUG)
    root.addHandler(console_root)
    root.addHandler(file_handler)

    # 5) warnings.warn 与未捕获异常也入库
    if capture_warnings:
        logging.captureWarnings(True)
    if install_excepthook:
        _install_excepthook(main_logger)

    return main_logger


def get_logger(global_name='logger', console_level=logging.DEBUG, save_level=logging.INFO,
               path='./workingdir/BiDiffPose/logs/train.log', **kwargs):
    return setup_logging(path, main_name=global_name, console_level=console_level,
                         save_level=save_level, **kwargs)


def get_logger_speedplus(global_name='logger', console_level=logging.DEBUG, save_level=logging.INFO,
                         path='./workingdir/BiDiffPose/logs/training_rdp.log', **kwargs):
    return setup_logging(path, main_name=global_name, console_level=console_level,
                         save_level=save_level, **kwargs)

def get_optimizer(cfg, parameters):
    if cfg.optim.optimizer == 'Adam':
        return Adam(
            parameters, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay,
            betas=(cfg.optim.beta1, 0.999), amsgrad=cfg.optim.amsgrad,
            eps=cfg.optim.eps                          
        )
    elif cfg.optim.optimizer == 'RMSProp':
        return RMSprop(parameters, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    elif cfg.optim.optimizer == 'SGD':
        return SGD(parameters, lr=cfg.optim.lr, momentum=0.9)
    else:
        raise NotImplementedError(f'Optimizer {cfg.optim.optimizer} not understood.')

def get_scheduler(cfg, optimizer, dataset_size):
    if cfg.scheduler.name == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.scheduler.step_size, gamma=cfg.scheduler.gamma)
    elif cfg.scheduler.name == "LinearWarmup_CosineDecay":
        total_steps = cfg.scheduler.total_steps # 总训练步数，例如 num_epochs * len(dataloader)
        warmup_steps = cfg.scheduler.warmup_steps # 预热步数，例如 total_steps * 0.05
        min_lr_ratio = cfg.scheduler.min_lr_ratio
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps)) # Linear warmup: 从 0 到 1 线性上升
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress)) # Cosine decay: 从 1 到 min_lr_ratio
            return min_lr_ratio + (1 - min_lr_ratio) * cosine_decay
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    elif cfg.scheduler.name == "WarmupCooldown":
        def lr_lambda(current_epoch):
            [wu, pl, cd] = cfg.scheduler.wc # [20, 40, 60]
            if current_epoch < wu:
                return float(current_epoch + 1) / float(max(1, wu))
            elif current_epoch < pl:
                return 1
            elif current_epoch < cd:
                return float(cd - current_epoch)/float(cd - pl)
            else:
                return cfg.scheduler.min_lr_ratio 
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    elif cfg.scheduler.name == "CyclicDecay":
        scheduler = torch.optim.lr_scheduler.CyclicLR(
            optimizer,
            base_lr=cfg.scheduler.base_lr,
            max_lr=cfg.scheduler.max_lr,
            step_size_up=dataset_size * cfg.scheduler.cyclic_epoch//2,
            mode='triangular',
            cycle_momentum=False,
            last_epoch=-1)  # 显式声明
    else:
        raise NotImplementedError(f"Scheduler {cfg.scheduler.name} is not implemented.")
    
    return scheduler

class EMAHelper(object):
    def __init__(self, mu=0.999):
        self.mu = mu
        self.shadow = {}  # 保存 EMA 参数

    def register(self, module):
        """初始化 EMA 参数，module 可以是 DataParallel 或普通 nn.Module"""
        if isinstance(module, nn.DataParallel):
            module = module.module
        self.shadow = {}
        for name, param in module.named_parameters():
            if param.requires_grad:
                # 初始化 shadow 在 param.device 上
                self.shadow[name] = param.data.clone().detach().to(param.device)

    def update(self, module):
        """用当前模型参数更新 EMA"""
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad and name in self.shadow:
                # 确保 shadow 在 param 的设备上
                shadow_data = self.shadow[name].to(param.device)
                self.shadow[name] = (1. - self.mu) * param.data + self.mu * shadow_data

    def ema(self, module):
        """将 EMA 参数覆盖到 module"""
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name].to(param.device))

    def ema_copy(self, module):
        """返回一个带 EMA 参数的深拷贝模型"""
        if isinstance(module, nn.DataParallel):
            module_copy = copy.deepcopy(module.module)
            module_copy = nn.DataParallel(module_copy)
        else:
            module_copy = copy.deepcopy(module)

        device = next(module.parameters()).device
        module_copy.to(device)
        self.ema(module_copy)
        return module_copy

    def state_dict(self):
        """返回 EMA 状态 dict"""
        return {k: v.clone().detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict, device=None):
        """
        加载 EMA 状态
        device: 可选，指定加载到哪个设备（默认使用当前模型 device）
        """
        self.shadow = {}
        for k, v in state_dict.items():
            if device is not None:
                self.shadow[k] = v.clone().detach().to(device)
            else:
                self.shadow[k] = v.clone().detach()

def unfreeze_ready_encoders(epoch, raw_model, start_unfreeze, ema_helper, optimizer, logger, encoder=('rgb', 'pc')):
    """到点解冻“当前仍处于冻结态”的编码器；幂等，返回本轮实际解冻的编码器名。

    ``encoder`` 指定本次关心哪些编码器（纯 RGB 变体传 ``('rgb',)``），
    其余完全依据模型自己的 ``freeze_<name>_encoder`` 标志判断，
    因此不依赖某个变体是否实现了 ``is_encoder_frozen`` / ``set_encoder_frozen(which=…)``。
    两个变体签名不一致时也不会炸：有 ``which`` 就传，没有就按旧签名整体解冻。
    """
    if start_unfreeze <= 0 or epoch < start_unfreeze:
        return ()
    if not hasattr(raw_model, 'set_encoder_frozen'):
        logger.warning(
            f"Epoch {epoch}: {type(raw_model).__name__} 没有 set_encoder_frozen()，"
            f"编码器将保持冻结（start_unfreeze={start_unfreeze} 未生效）"
        )
        return ()

    # 只考虑模型真正拥有、且当前确实处于冻结态的编码器
    pending = [w for w in encoder
               if hasattr(raw_model, f'{w}_encoder')
               and bool(getattr(raw_model, f'freeze_{w}_encoder', False))]
    if not pending:
        return ()

    before = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    accepts_which = 'which' in inspect.signature(raw_model.set_encoder_frozen).parameters
    if accepts_which:
        raw_model.set_encoder_frozen(False, which=pending)
    else:
        raw_model.set_encoder_frozen(False)   # 旧签名：一次性解冻它自己所有的编码器
    after = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)

    if after <= before:
        # 不发声就是最坏的情况：以为在微调，其实主干全程冻结
        logger.error(
            f"Epoch {epoch}: 调用 set_encoder_frozen(False) 后可训练参数没有增加"
            f"（{before:,} -> {after:,}），请检查 {type(raw_model).__name__} 的实现"
        )

    if ema_helper is not None:
        ema_helper.register_missing(raw_model)   # 兜底结构变化，正常为 0
    logger.info(
        f"Epoch {epoch}: 解冻编码器 {pending}（权重 + BN）| "
        f"trainable {before:,} -> {after:,} | "
        f"lr={optimizer.param_groups[0]['lr']:.2e}"
    )
    return tuple(pending)

def align_scheduler_on_resume(cfg, ckpt, scheduler, optimizer, logger):
    """断点续训时若 total_steps 变了，按进度比例重定位 step 并重算 lr。

    否则余弦退火的终点不同：lr 要么突然跳回高位，要么永远衰减不到 min_lr。
    用“进度比例”而不是绝对步数，是因为续训最常见的场景就是改 max_epoch。
    """
    saved_total = ckpt.get('scheduler_total_steps', None)
    if saved_total is None:
        logger.info('ckpt 未记录 scheduler_total_steps（旧版 ckpt），跳过 lr 轨迹校验')
        return 'unknown'

    cur_total = int(cfg.scheduler.total_steps)
    old_step = int(getattr(scheduler, 'last_epoch', 0))
    if int(saved_total) == cur_total:
        return 'unchanged'

    new_step = int(round(old_step * cur_total / float(max(1, int(saved_total)))))
    scheduler.last_epoch = new_step
    lambdas = getattr(scheduler, 'lr_lambdas', None)
    if lambdas is not None:
        for g, fn in zip(optimizer.param_groups, lambdas):
            base = g.get('initial_lr', g['lr'])
            g['initial_lr'] = base
            g['lr'] = base * fn(new_step)
    logger.warning(
        f"scheduler.total_steps 与 ckpt 不一致（ckpt={saved_total} -> 当前={cur_total}）："
        f"step {old_step} 按进度比例重定位为 {new_step}，"
        f"lr 重算为 {optimizer.param_groups[0]['lr']:.2e}"
    )
    return 'rescaled'
