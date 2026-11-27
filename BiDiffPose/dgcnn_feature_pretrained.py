"""DGCNN 点云编码器，可选加载官方 ModelNet40 预训练权重。

权重来自 WangYueFt/dgcnn 的 pytorch 实现（ModelNet40 分类）：

    pytorch/pretrained/model.1024.t7   1024 点 / k=20
    pytorch/pretrained/model.2048.t7   2048 点 / k=40

只迁移**编码器**：conv1..conv4（EdgeConv）+ conv5（512 -> emb_dims）；
官方的分类头（linear1..linear3 / bn6 / bn7 / dropout）与输入 STN 不使用。

官方 ckpt 的键布局有个坑：``bn{i}`` 既被注册成顶层模块、又被塞进 ``conv{i}`` 这个
Sequential，同一份 BN 会以 ``bn{i}.*`` 与 ``conv{i}.1.*`` 两种键重复出现。这里优先
用 ``conv{i}.1.*``，缺失时回退 ``bn{i}.*``；conv5 另按形状匹配，兼容 conv5/conv6 命名。

用法::

    enc = DGCNN_Feature(out_dim=1024)                    # 自动找权重（缺失会报错）
    enc = DGCNN_Feature(out_dim=1024, ckpt_path='.../model.1024.t7')
    enc = DGCNN_Feature(out_dim=1024, download=True)     # 自动下载到 weights/dgcnn/
    enc = DGCNN_Feature(out_dim=1024, pretrained=False)  # 随机初始化（对照实验）
"""
from contextlib import nullcontext

import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# 官方 ModelNet40（1024 点 / k=20）分类权重
MODELNET40_URL = (
    'https://raw.githubusercontent.com/WangYueFt/dgcnn/master/pytorch/pretrained/model.1024.t7'
)
# 依次尝试的默认位置（相对仓库根目录 / HOME）
DEFAULT_WEIGHT_PATHS = (
    'weights/dgcnn/model.1024.t7',
    'BiDiffPose/weights/dgcnn/model.1024.t7',
    os.path.join('~', '.cache', 'dgcnn', 'model.1024.t7'),
)

# def knn(x, k=20):
#     # x: [B, C, N]
#     inner = -2 * torch.matmul(x.transpose(2, 1), x)  # [B, N, N]
#     xx = torch.sum(x**2, dim=1, keepdim=True)        # [B, 1, N]
#     pairwise_distance = -xx - inner - xx.transpose(2, 1)

#     idx = pairwise_distance.topk(k=k, dim=-1)[1]     # [B, N, k]
#     return idx

def knn(x, k=20):
    # x: [B, C, N]
    # autocast 下 matmul 走 fp16。EdgeConv 特征的点积会超过 65504，
    # 距离变成 Inf/NaN。邻域搜索固定在 fp32，并清掉非有限值。
    # topk 使用当前 CUDA 设备，而不是张量所在设备，所以切换一次当前设备。
    device_ctx = torch.cuda.device(x.device) if x.is_cuda else nullcontext()
    with device_ctx, torch.autocast(device_type=x.device.type, enabled=False), torch.no_grad():
        x = x.float()
        inner = -2 * torch.matmul(x.transpose(2, 1), x)  # [B, N, N]
        xx = torch.sum(x**2, dim=1, keepdim=True)        # [B, 1, N]
        pairwise_distance = -xx - inner - xx.transpose(2, 1)
        # 距离里出现 NaN/Inf 时，topk 内部"选出第 k 大值"那一步可能失败，
        # 失败的 slice 不会写下标，留下未初始化显存的垃圾值（实测出现过
        # 负数和上万的下标），后面的 index_select 就会报
        # "vectorized gather kernel index out of bounds" 并触发 device-side assert。
        pairwise_distance = torch.nan_to_num(
            pairwise_distance, nan=1e30, posinf=1e30, neginf=1e30)
        idx = pairwise_distance.topk(k=k, dim=-1)[1]     # [B, N, k]
    # 兜底：上一步的 topk 在个别 slice 上仍可能留下垃圾下标（与运行/显存状态有关，
    # 所以同一份代码在另一张卡上未必复现）。下标不参与反传，直接钳到合法范围，
    # 保证 [B*N, C][idx] 这次 gather 永远不会越界。
    idx.clamp_(0, x.size(2) - 1)
    return idx

def get_graph_feature(x, k=20):
    B, C, N = x.size()
    idx = knn(x, k=k)  # [B, N, k]

    # 为 batch reshape
    idx_base = torch.arange(0, B, device=x.device).view(-1, 1, 1) * N
    idx = idx + idx_base
    idx = idx.view(-1)

    # 展开
    x = x.transpose(2, 1).contiguous()            # [B, N, C]
    feature = x.view(B * N, C)[idx, :]            # [B*N*k, C]
    feature = feature.view(B, N, k, C)            # [B, N, k, C]
    x = x.view(B, N, 1, C).repeat(1, 1, k, 1)     # [B, N, k, C]

    # EdgeConv 输入形式：[x_i, x_j - x_i]
    graph_feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2)
    # shape: [B, 2C, N, k]
    return graph_feature


def _read_state_dict(ckpt_path):
    """读成扁平 state_dict，兼容三种保存方式：纯 dict / {'state_dict': ...} / 整个 nn.Module。"""
    try:
        try:
            obj = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        except Exception:
            obj = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            f'读取 DGCNN checkpoint 失败: {ckpt_path}\n'
            f'  可能是下载不完整（对比文件大小）或格式不支持。\n'
            f'  原始异常: {type(exc).__name__}: {exc}\n'
            f'  重新下载: curl -L -o {ckpt_path} {MODELNET40_URL}'
        ) from exc

    if hasattr(obj, 'state_dict'):
        obj = obj.state_dict()
    elif isinstance(obj, dict) and isinstance(obj.get('state_dict'), dict):
        obj = obj['state_dict']
    if not isinstance(obj, dict):
        raise TypeError(f'{ckpt_path} 不是可识别的 checkpoint（{type(obj).__name__}）')
    return {k[len('module.'):] if k.startswith('module.') else k: v for k, v in obj.items()}


def resolve_weight_path(ckpt_path=None, download=False):
    """定位权重文件；``ckpt_path`` 可以是文件或目录（目录时拼 model.1024.t7）。"""
    if ckpt_path:
        path = Path(ckpt_path)
        if path.is_dir():
            path = path / 'model.1024.t7'
        if not path.is_file():
            raise FileNotFoundError(f'DGCNN 权重不存在: {path}')
        return path

    for candidate in DEFAULT_WEIGHT_PATHS:
        path = Path(candidate).expanduser()
        if path.is_file():
            logger.info('DGCNN 预训练权重：命中本地文件 %s', path.resolve())
            return path

    if download:
        dest = Path(DEFAULT_WEIGHT_PATHS[0]).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info('下载 DGCNN ModelNet40 权重 -> %s', dest)
        try:
            torch.hub.download_url_to_file(MODELNET40_URL, str(dest), progress=True)
            return dest
        except Exception as exc:
            raise RuntimeError(
                f'自动下载失败（{type(exc).__name__}: {exc}）。\n'
                f'请手动下载后放到 {dest}：\n    curl -L -o {dest} {MODELNET40_URL}'
            ) from exc

    raise FileNotFoundError(
        '未找到 DGCNN ModelNet40 预训练权重（model.1024.t7）。三选一：\n'
        f'  1) 下载到默认位置：curl -L -o {DEFAULT_WEIGHT_PATHS[0]} {MODELNET40_URL}\n'
        '  2) 构造时指定：DGCNN_Feature(ckpt_path="/path/to/model.1024.t7") 或 download=True\n'
        '  3) 不需要预训练：DGCNN_Feature(pretrained=False)'
    )


def load_modelnet40_weights(module, ckpt_path, verbose=True):
    """把官方 ModelNet40 权重加载进 ``DGCNN_Feature``，返回加载报告。

    只加载编码器（conv1..conv4 + conv_fuse），分类头/STN 忽略；
    ``out_dim != 1024`` 时 conv_fuse 形状对不上，会跳过并告警。
    """
    state = _read_state_dict(ckpt_path)
    refs = {**dict(module.named_parameters()), **dict(module.named_buffers())}
    picked, used = {}, set()

    def take(dst, src):
        if dst in picked or src not in state or dst not in refs:
            return False
        if tuple(state[src].shape) != tuple(refs[dst].shape):
            return False
        picked[dst] = state[src]
        used.add(src)
        return True

    # 1) 同名直取：conv1.0.weight / conv1.1.* / conv2..conv4
    for dst in refs:
        take(dst, dst)

    # 2) 官方 BN 双注册，直取失败时从 bn{i} 回退
    for i in (1, 2, 3, 4):
        for suf in ('weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked'):
            take(f'conv{i}.1.{suf}', f'bn{i}.{suf}')

    # 3) conv_fuse = 官方 conv5（512 -> emb_dims），按形状找 Conv1d，兼容 conv6 命名
    out_dim = module.conv_fuse[0].out_channels
    for src, value in state.items():
        if value.ndim == 3 and tuple(value.shape) == (out_dim, 512, 1):
            picked['conv_fuse.0.weight'] = value
            used.add(src)
            break
    for suf in ('weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked'):
        for src in (f'conv5.1.{suf}', f'bn5.{suf}', f'conv6.1.{suf}', f'bn6.{suf}'):
            if take(f'conv_fuse.1.{suf}', src):
                break

    missing, _ = module.load_state_dict(picked, strict=False)
    report = {
        'path': str(ckpt_path),
        'loaded': len(picked),
        'expected': len(refs),
        'missing': list(missing),
        'not_used': [k for k in state if k not in used],
    }
    if verbose:
        logger.info('DGCNN 预训练权重：%d/%d 张量 <- %s',
                    report['loaded'], report['expected'], Path(ckpt_path).resolve())
        if report['missing']:
            logger.warning('DGCNN 未加载的键: %s', report['missing'])
        if out_dim != 1024:
            logger.warning(
                'out_dim=%d != 1024，conv_fuse 与官方 emb_dims 不匹配，这部分保持随机初始化',
                out_dim,
            )
    return report


class DGCNN_Feature(nn.Module):
    def __init__(self, k=20, out_dim=1024, pretrained=True, ckpt_path=None, download=False):
        super().__init__()
        self.k = k

        # EdgeConv layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=1, bias=False),  # (x_j - x_i, x_i)
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2)
        )

        # 最终融合
        self.conv_fuse = nn.Sequential(
            nn.Conv1d(512, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.LeakyReLU(0.2)
        )

        # 加载 ModelNet40 编码器权重（构造完成后才能做形状校验）
        self.load_report = None
        if pretrained:
            weight_path = resolve_weight_path(ckpt_path, download=download)
            self.load_report = load_modelnet40_weights(self, weight_path)

    def forward(self, x):
        # x: [B, N, 3]
        # 邻域点积和 EdgeConv 的 1x1 卷积在 fp16 下会溢出成 Inf/NaN，
        # 下一层 topk 因此得到越界下标。整段编码器固定 fp32。
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            x = x.transpose(2, 1).contiguous()    # [B, 3, N]

            # EdgeConv blocks
            x1 = self.conv1(get_graph_feature(x, k=self.k)).max(dim=-1)[0]  # [B, 64, N]
            x2 = self.conv2(get_graph_feature(x1, k=self.k)).max(dim=-1)[0] # [B, 64, N]
            x3 = self.conv3(get_graph_feature(x2, k=self.k)).max(dim=-1)[0] # [B, 128, N]
            x4 = self.conv4(get_graph_feature(x3, k=self.k)).max(dim=-1)[0] # [B, 256, N]

            # concat 多尺度特征
            feat = torch.cat((x1, x2, x3, x4), dim=1)  # [B, 512, N]

            # Fuse
            feat = self.conv_fuse(feat)                # [B, out_dim, N]

            # 全局最大池化
            global_feat = torch.max(feat, dim=2)[0]    # [B, out_dim]

        return global_feat