# -*- coding: utf-8 -*-
"""模型规模（scale）：从档位名直接解析出 BFI 条件编码的规模。

档位语法
========
<宽度字母><层数>    如 p0 / p2 / n3 / l4
    宽度字母 → cond_dim：p=256  n=384  s=512  m=768  l=1024
    数字     → trans_layers = rot_layers（BFI 平移 / 旋转分支的 FCAM + FSAM 层数）

主干 dim 恒为 TRUNK_DIM = 256（不参与缩放）；num_heads 恒为 NUM_HEADS，
所以头维随宽度变化：主干 head_dim = dim / H = 32，条件 head_dim = cond_dim / H。

硬约束（对应模型里的 reshape / assert，解析后立即校验）
========================================================
C1  cond_dim % 4 == 0              SinePositionalEncoding2D: assert dim % 4 == 0   module.py:61
C2  cond_dim % H == 0              FCAM / FSAM: reshape(B, N, H, C // H)           attention.py:39,88
C3  dim % H == 0                   T_SAB: SelfAttention(dim, H)
C4  (dim + cond_dim) % H == 0      TC_SAB: 先 concat 再进 attention                module.py:20
"""
import re
from dataclasses import dataclass

from yacs.config import CfgNode

# =============================================================================
# 常量
# =============================================================================
TRUNK_DIM = 256        # 扩散主干宽度（固定）
NUM_HEADS = 8          # 恒定头数（头维随宽度变化）
MAX_LAYERS = 4         # 层数上限，仅用于生成 CLI 候选（解析本身不限制）
_SINEPE_MOD = 4        # C1

# 宽度字母 → cond_dim（BFI 隐藏维）
# _COND_DIM = {'p': 128, 'n': 256, 's': 512, 'm': 768, 'l': 1024}
_COND_DIM = {'p': 128, 'n': 192, 's': 256, 'm': 384, 'l': 512, 'x': 1024}
_TRUNK_DIM = []
# =============================================================================
# 规格对象
# =============================================================================
@dataclass(frozen=True)
class ScaleSpec:
    """一个档位解析出的三个参数；dim / num_heads 由常量给出。"""
    cond_dim: int
    trans_layers: int
    rot_layers: int

    @property
    def dim(self) -> int:
        return TRUNK_DIM

    @property
    def num_heads(self) -> int:
        return NUM_HEADS

    @property
    def head_dim(self) -> int:
        """主干侧每头维度（TimeEmb / T_SAB / TC_SAB 的 x 分支）。"""
        return TRUNK_DIM // NUM_HEADS

    @property
    def cond_head_dim(self) -> int:
        """条件侧每头维度（BFI 的 FCAM / FSAM 与 TC_SAB 的 cond 分支）。"""
        return self.cond_dim // NUM_HEADS

    def check(self, name=''):
        """C1~C4 校验，不合法直接抛错。"""
        bad = []
        if self.cond_dim % _SINEPE_MOD:                 # C1
            bad.append(f'cond_dim={self.cond_dim} % {_SINEPE_MOD} != 0 (SinePositionalEncoding2D)')
        if self.cond_dim % NUM_HEADS:                   # C2
            bad.append(f'cond_dim={self.cond_dim} % num_heads={NUM_HEADS} != 0 (FCAM/FSAM reshape)')
        if TRUNK_DIM % NUM_HEADS:                       # C3
            bad.append(f'dim={TRUNK_DIM} % num_heads={NUM_HEADS} != 0 (T_SAB)')
        if (TRUNK_DIM + self.cond_dim) % NUM_HEADS:     # C4
            bad.append(f'(dim + cond_dim)={TRUNK_DIM + self.cond_dim} % num_heads={NUM_HEADS} != 0 '
                       f'(TC_SAB concat)')
        if bad:
            raise ValueError(
                f"Invalid model scale {name!r} (cond_dim={self.cond_dim}, "
                f"trans_layers={self.trans_layers}, rot_layers={self.rot_layers}):\n  "
                + '\n  '.join(bad)
            )
        return self


# =============================================================================
# 解析：档位名 → ScaleSpec
# =============================================================================
_SCALE_RE = re.compile(r'^([a-z])(\d+)$')      # p3 / n0 / l4


def parse_scale(scale):
    """'p2' → ScaleSpec(cond_dim=256, trans_layers=2, rot_layers=2)。"""
    key = str(scale).strip().lower()
    m = _SCALE_RE.match(key)
    if not m:
        raise ValueError(
            f"无法解析 model scale {scale!r}，应形如 <宽度字母><层数>，如 p2 / n3 / l4"
        )
    base, layers = m.group(1), int(m.group(2))
    if base not in _COND_DIM:
        raise ValueError(
            f"model scale {scale!r} 的宽度字母 {base!r} 未知，可选 {sorted(_COND_DIM)}"
        )
    return ScaleSpec(_COND_DIM[base], layers, layers)


def get_scale(scale):
    """解析 + 校验，返回 ScaleSpec。"""
    return parse_scale(scale).check(scale)


class _AnyName(list):
    """argparse 的 choices 只在 --help 里展示候选；任何字符串都放行。

    档位空间是开放的（p7 之类也能用），合法性由 parse_scale 校验。
    """

    def __contains__(self, item):
        return True


SCALE_CHOICES = _AnyName(f'{base}{n}' for base in _COND_DIM for n in range(MAX_LAYERS + 1))


def describe(scale):
    """展开成可落盘 / 打印的字段。"""
    spec = get_scale(scale)
    return {
        'scale': str(scale).strip().lower(),
        'dim': spec.dim,
        'cond_dim': spec.cond_dim,
        'num_heads': spec.num_heads,
        'head_dim': spec.head_dim,
        'cond_head_dim': spec.cond_head_dim,
        'trans_layers': spec.trans_layers,
        'rot_layers': spec.rot_layers,
    }

def apply_model_scale(cfg):
    """解析 cfg.model.scale，把 cond_dim / trans_layers / rot_layers 等写进 cfg.model。"""
    name = str(cfg.model.scale).strip().lower()
    spec = get_scale(name)

    cfg.model.scale = name
    cfg.model.dim = spec.dim
    cfg.model.cond_dim = spec.cond_dim
    cfg.model.trans_layers = spec.trans_layers
    cfg.model.rot_layers = spec.rot_layers
    cfg.model.head_dim = spec.head_dim
    cfg.model.cond_head_dim = spec.cond_head_dim
    cfg.model.num_heads = spec.num_heads

    # 随脚本里的 cfg.dump() 落盘：每次 run 的 yaml 自带完整规模信息
    cfg.model.desc = CfgNode(describe(name))
    return cfg
