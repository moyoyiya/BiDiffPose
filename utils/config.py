# -*- coding: utf-8 -*-
"""cfg/*.yaml 的加载与派生字段计算。

配置分层
========
``cfg/bidiffpose.yaml``               多模态（RGB + 点云），BitDSSD 布局
``cfg/bidiffpose_on_speedplus.yaml``  纯视觉（RGB + bbox），SPEED+

yaml 只放「人可决定」的量，以下字段由 :func:`resolve_derived` 在运行时算出，
避免 yaml 与代码两处维护：

    model.dim / cond_dim / num_heads / head_dim / cond_head_dim / trans_layers / rot_layers
        由 ``model.scale`` 解析（:mod:`BiDiffPose.model_scale`）
    dataset.camera_json_path / bbox_json_path / axis_len
        yaml 写 ``null`` 时按 ``dataset_root`` / ``dataset_name`` / ``subset`` / ``layout`` 推导
    scheduler.total_steps / warmup_steps
        按 ``dataset.train_dataset_size`` 与 ``train.batch_size`` 预估；
        训练脚本拿到真实 dataloader 后会用其 batch 数重算并落盘
    dataset.t_unit / depth_encoding / eval_mask
        由 ``dataset.subset`` 决定，首次构建数据集时在 dataset 模块内补齐
"""
import os

from yacs.config import CfgNode as CN

from BiDiffPose.model_scale import apply_model_scale

# 仓库根目录 / 配置目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_DIR = os.path.join(PROJECT_ROOT, 'cfg')

# 各入口脚本的默认配置
CFG_BIDIFFPOSE = os.path.join(CFG_DIR, 'bidiffpose.yaml')
CFG_BIDIFFPOSE_ON_SPEEDPLUS = os.path.join(CFG_DIR, 'bidiffpose_on_speedplus.yaml')


def load_config(cfg_path=CFG_BIDIFFPOSE):
    """读 yaml → ``CfgNode``。

    ``cfg_path`` 可以是绝对路径、相对当前工作目录的路径，也可以只是 ``cfg/`` 下的文件名。
    yaml 源文件里 ``1e-4`` 会被 PyYAML 当成字符串，请写成 ``0.0001`` 之类的十进制形式。
    """
    path = cfg_path
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(CFG_DIR, os.path.basename(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f'找不到配置文件: {cfg_path} (CFG_DIR={CFG_DIR})')
    with open(path, 'r', encoding='utf-8') as f:
        return CN.load_cfg(f)


def is_bitdssd_layout(cfg):
    """数据集是否走 BitDSSD 目录约定（``subset/`` 子目录 + ``cam_K_*.json``）。"""
    layout = str(cfg.dataset.get('layout', 'auto') or 'auto').strip().lower()
    if layout in ('bitdssd', 'speedplus'):
        return layout == 'bitdssd'
    return not str(cfg.dataset.dataset_name).strip().lower().startswith('speedplus')


def resolve_derived(cfg):
    """补齐 yaml 中留空（``null``）的路径 / 尺度，并计算模型规模与调度步数。"""
    ds = cfg.dataset
    root_dir = os.path.join(ds.dataset_root, ds.dataset_name)
    if is_bitdssd_layout(cfg):
        default_camera = os.path.join(root_dir, ds.subset, 'cam_K_640x480.json')
        default_bbox = os.path.join(root_dir, 'models', 'sate_3D_bbox_Zup_8vertex.json')
    else:
        default_camera = os.path.join(root_dir, 'camera.json')
        default_bbox = ''

    if ds.get('camera_json_path') is None:
        ds.camera_json_path = default_camera
    if ds.get('bbox_json_path') is None:
        ds.bbox_json_path = default_bbox
    if ds.get('axis_len') is None:
        ds.axis_len = 0.5 * sum(side * side for side in ds.obj_size) ** 0.5

    # 模型规模：scale → dim / cond_dim / num_heads / *_layers / desc
    apply_model_scale(cfg)

    # 调度步数：先用数据集规模预估，训练脚本会用真实 dataloader 的 batch 数覆盖
    steps_per_epoch = max(1, int(ds.train_dataset_size) // max(1, int(cfg.train.batch_size)))
    cfg.scheduler.total_steps = int(cfg.train.max_epoch) * steps_per_epoch
    cfg.scheduler.warmup_steps = int(cfg.scheduler.total_steps * cfg.scheduler.warmup_ratio)
    return cfg
