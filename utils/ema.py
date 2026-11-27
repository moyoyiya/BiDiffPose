"""指数滑动平均（EMA）辅助类。

关键约定（与冻结/解冻、断点续训解耦）：
1. ``register`` 收录**全部**参数（不再按 ``requires_grad`` 过滤）。冻结的编码器也进
   shadow，其值保持不变；一旦解冻，``update`` 自动开始跟踪，不需要再补注册。
   这是修掉“解冻后编码器永远不进 EMA”的关键。
2. ``update`` / ``ema`` 只看 “name 是否在 shadow 里”，与冻结状态彻底解耦；
   因此测试时无论 cfg 里 freeze_* 是什么，EMA 权重都能正确覆盖。
3. ``update`` 只更新 ``requires_grad=True`` 的参数（冻结参数不会变，无需参与），
   且用原地 ``mul_/add_`` 更新，不产生临时张量（头部 30M 参数 = 120MB/步）。
4. 断点续训：``state_dict`` 存 CPU 副本，``load_state_dict(..., device=...)`` 直接
   落回 GPU（省掉每步 H2D 拷贝）；``register_missing`` / ``missing_keys`` 用来兼容
   旧 ckpt 与模型结构变化，避免 EMA 和模型权重错位。
"""

import copy

import torch
import torch.nn as nn


class EMAHelper(object):
    def __init__(self, mu=0.999):
        self.mu = float(mu)
        self.shadow = {}  # name -> Tensor（与参数同 device / dtype）

    @staticmethod
    def _unwrap(module):
        return module.module if isinstance(module, nn.DataParallel) else module

    def register(self, module):
        """用当前参数初始化 shadow（**全部**参数，含冻结的编码器）。返回张量数。"""
        module = self._unwrap(module)
        self.shadow = {
            name: param.detach().clone() for name, param in module.named_parameters()
        }
        return len(self.shadow)

    def register_missing(self, module):
        """把 shadow 里缺失的参数按当前值补进来（兼容旧 ckpt / 结构变化）。返回补齐个数。"""
        module = self._unwrap(module)
        added = 0
        for name, param in module.named_parameters():
            if name not in self.shadow:
                self.shadow[name] = param.detach().clone()
                added += 1
        return added

    def missing_keys(self, module):
        """模型里有、但 shadow 里没有的参数名（EMA 覆盖不到的部分）。"""
        module = self._unwrap(module)
        return [name for name, _ in module.named_parameters() if name not in self.shadow]

    def update(self, module):
        """EMA 滑动更新：shadow = mu * shadow + (1 - mu) * param（原地，无临时张量）。

        只更新 requires_grad=True 的参数：冻结参数本就不变，它们的 shadow 已经等于自身值，
        跳过既省时间又避免浮点反复乘加带来的漂移。解冻那一刻起自动开始跟踪。
        """
        module = self._unwrap(module)
        with torch.no_grad():
            for name, param in module.named_parameters():
                shadow = self.shadow.get(name)
                if shadow is None or not param.requires_grad:
                    continue
                if shadow.shape != param.shape:
                    # 结构变化（理论上不该发生）：丢弃旧值，从当前权重重新开始跟踪
                    self.shadow[name] = param.detach().clone()
                    continue
                if shadow.device != param.device or shadow.dtype != param.dtype:
                    shadow = shadow.to(device=param.device, dtype=param.dtype)
                    self.shadow[name] = shadow
                shadow.mul_(self.mu).add_(param.detach(), alpha=1.0 - self.mu)

    def ema(self, module):
        """把 shadow 覆盖到 module：只覆盖 shadow 里存在的键（不按 requires_grad 过滤）。"""
        module = self._unwrap(module)
        with torch.no_grad():
            for name, param in module.named_parameters():
                shadow = self.shadow.get(name)
                if shadow is None or shadow.shape != param.shape:
                    continue
                param.copy_(shadow.to(device=param.device, dtype=param.dtype))

    def ema_copy(self, module, device=None):
        """返回一个带 EMA 权重的深拷贝（不修改原模型）。

        DataParallel 场景沿用原模型的 device_ids，避免误用到其它可见 GPU。
        """
        wrapped = isinstance(module, nn.DataParallel)
        raw = self._unwrap(module)
        module_copy = copy.deepcopy(raw)
        self.ema(module_copy)
        device = device if device is not None else next(raw.parameters()).device
        module_copy.to(device)
        if wrapped:
            return nn.DataParallel(module_copy, device_ids=module.device_ids)
        return module_copy

    def state_dict(self):
        """返回可序列化的 EMA 状态（CPU 副本，不共享显存）。"""
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict, device=None):
        """恢复 EMA 状态。

        device: 建议传训练设备，shadow 直接落在 GPU 上，省掉每步 update 的 H2D 拷贝。
        返回 shadow 的键列表，便于和 missing_keys(module) 比对。
        """
        self.shadow = {}
        for k, v in state_dict.items():
            v = v.detach().clone()
            self.shadow[k] = v.to(device) if device is not None else v
        return list(self.shadow.keys())

