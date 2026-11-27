"""BitDSSD 数据集读取：在线 PNG 版（``SateDataset``）与离线 npy 缓存版（``NPYSateDataset``）。

目录约定（``{root}/{name}/{subset}``）::

    normal_composite/{img}.png   RGB
    {depth_dir}/{img}.png        16bit 深度（synthetic: depth / degraded_depth；real: depth）
    mask/{img}.png               前景掩膜
    pkls/{img}.pkl               检测器输出（val/test 裁剪用；eval_mask='gt' 时不需要）
    {phase}.json                 位姿标签（img / t / r）
    preprocess_v3/{phase}_{depth_dir}/   离线 npy 缓存（tools/preprocess_dataset.py 生成）

``cfg.dataset.subset`` 对应的 ``t_unit`` / ``depth_encoding`` / ``eval_mask`` 由
:func:`apply_dataset_conventions` 自动补齐。裁剪窗口、深度解码、掩膜阈值必须与
``tools/preprocess_dataset.py`` 保持一致——改这里就要重建 npy 缓存。
"""
import os
import json
import pickle
import logging
import hashlib

import cv2
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from dataset.augmentation import add_gaussian_noise

logger = logging.getLogger(__name__)

_MAX_RESAMPLE = 10          # 掩膜/有效点为空时最多重采样次数
NPY_CACHE_VERSION = 3       # 与 tools/preprocess_dataset.py 的 meta["version"] 对齐
PHASES = ('train', 'validation', 'test')

CROP_SIDE_MULTIPLE = 40     # 裁剪窗口边长按此取整，给目标多留一圈背景
DEPTH_FULL_COUNT = 65535.0  # 深度 uint16 满量程
DEPTH_SCALE_M = 12.0        # 满量程对应的米数，也是有效深度上限
MIN_VALID_DEPTH_M = 0.01
GT_MASK_THRESHOLD = 127     # uint8 掩膜阈值，等价 float32/255 > 0.5
PRED_MASK_THRESHOLD = 0.4

# subset -> (t_unit, depth_encoding, eval_mask)
#   t_unit:         'mm' 标签是毫米（×1e-3）；'m' 已是米
#   depth_encoding: 'norm12' uint16 满量程 12 m；'mm' uint16 毫米
#   eval_mask:      val/test 裁剪用 'pkl' 检测器预测掩膜，'gt' 用真值（无 pkls/ 的子集）
SUBSET_CONVENTIONS = {
    'synthetic': ('mm', 'norm12', 'pkl'),
    'real': ('m', 'mm', 'gt'),
}

DEPTH_DIRS = {
    'real': 'depth',
    'synthetic': {'ideal': 'depth', 'degraded': 'degraded_depth'},
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_IMAGENET_MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)


def _square_crop_bounds(bbox, height, width):
    """目标外接框 (ymin, xmin, ymax, xmax) 外扩成正方形窗口，越界部分交给 _crop_pad 补边。

    能装下窗口的轴整体平移进图内；装不下的轴保持居中，不做裁剪。
    """
    y1, x1, y2, x2 = [int(round(float(v))) for v in bbox]
    side = max(y2 - y1, x2 - x1, 1)
    window = (side // CROP_SIDE_MULTIPLE + 1) * CROP_SIDE_MULTIPLE
    half = window // 2

    center_y, center_x = (y1 + y2) // 2, (x1 + x2) // 2
    rmin, rmax = center_y - half, center_y + half
    cmin, cmax = center_x - half, center_x + half

    if window <= height:
        if rmin < 0:
            rmax -= rmin
            rmin = 0
        elif rmax > height:
            rmin -= rmax - height
            rmax = height
    if window <= width:
        if cmin < 0:
            cmax -= cmin
            cmin = 0
        elif cmax > width:
            cmin -= cmax - width
            cmax = width

    return rmin, rmax, cmin, cmax


def _crop_pad(arr, rmin, rmax, cmin, cmax, fill=0):
    """裁 [rmin:rmax, cmin:cmax]，窗口越界处用 fill 补齐。"""
    height, width = arr.shape[:2]
    out_h = rmax - rmin
    out_w = cmax - cmin
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"invalid crop size {(out_h, out_w)}")
    out = np.full((out_h, out_w) + arr.shape[2:], fill, dtype=arr.dtype)
    src_r0, src_r1 = max(rmin, 0), min(rmax, height)
    src_c0, src_c1 = max(cmin, 0), min(cmax, width)
    if src_r1 <= src_r0 or src_c1 <= src_c0:
        return out
    dst_r0 = src_r0 - rmin
    dst_c0 = src_c0 - cmin
    out[dst_r0:dst_r0 + (src_r1 - src_r0), dst_c0:dst_c0 + (src_c1 - src_c0)] = (
        arr[src_r0:src_r1, src_c0:src_c1]
    )
    return out


def _crop_resize_rgb(img, rmin, rmax, cmin, cmax, size):
    """裁剪 + 越界补 0 + resize，语义等价于 _crop_pad(...) 后再 cv2.resize，但少一次整块拷贝。"""
    height, width = img.shape[:2]
    src_r0, src_r1 = max(rmin, 0), min(rmax, height)
    src_c0, src_c1 = max(cmin, 0), min(cmax, width)
    if src_r1 <= src_r0 or src_c1 <= src_c0:
        cropped = np.zeros((rmax - rmin, cmax - cmin) + img.shape[2:], dtype=img.dtype)
    else:
        cropped = img[src_r0:src_r1, src_c0:src_c1]
        top, bottom = src_r0 - rmin, rmax - src_r1
        left, right = src_c0 - cmin, cmax - src_c1
        if top or bottom or left or right:
            cropped = cv2.copyMakeBorder(
                cropped, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
            )
    if cropped.shape[0] != size or cropped.shape[1] != size:
        cropped = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_LINEAR)
    return cropped


def _to_tensor_rgb(rgb_uint8, img_norm='imagenet'):
    """uint8 HWC(RGB) -> float32 CHW；'imagenet' 走 mean/std，'pm1' 映射到 [-1, 1]。"""
    arr = np.ascontiguousarray(rgb_uint8.transpose(2, 0, 1))
    tensor = torch.from_numpy(arr).to(torch.float32).div_(255.0)
    if img_norm == 'imagenet':
        return (tensor - _IMAGENET_MEAN_T) / _IMAGENET_STD_T
    return tensor.mul_(2.0).sub_(1.0)


_PIL_MODE = {cv2.IMREAD_COLOR: 'RGB', cv2.IMREAD_GRAYSCALE: 'L'}


def _imread(path, flag=cv2.IMREAD_COLOR):
    """读图：COLOR 返回 RGB uint8，UNCHANGED 保持位深（16bit 深度）；cv2 失败时回退 PIL。"""
    img = cv2.imread(path, flag)
    if img is not None:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if flag == cv2.IMREAD_COLOR else img
    pil = Image.open(path)
    return np.array(pil if flag == cv2.IMREAD_UNCHANGED else pil.convert(_PIL_MODE[flag]))


def depth_dirname(cfg):
    """深度图子目录名（由 subset + depth_type 决定）。"""
    subset = cfg.dataset.subset
    if subset not in DEPTH_DIRS:
        raise ValueError(
            f"cfg.dataset.subset must be one of {list(DEPTH_DIRS)}, got {subset!r}"
        )
    entry = DEPTH_DIRS[subset]
    if isinstance(entry, dict):
        depth_type = cfg.dataset.depth_type
        if depth_type not in entry:
            raise ValueError(
                f"cfg.dataset.depth_type must be one of {list(entry)}, got {depth_type!r}"
            )
        return entry[depth_type]
    return entry


def apply_dataset_conventions(cfg):
    """按 subset 补齐 t_unit / depth_encoding / eval_mask；已显式设置的字段不覆盖。

    Returns: 解析后的 ``(t_unit, depth_encoding, eval_mask)``。
    """
    subset = cfg.dataset.subset
    if subset not in SUBSET_CONVENTIONS:
        raise ValueError(
            f"cfg.dataset.subset must be one of {list(SUBSET_CONVENTIONS)}, got {subset!r}"
        )
    for key, value in zip(('t_unit', 'depth_encoding', 'eval_mask'), SUBSET_CONVENTIONS[subset]):
        if key not in cfg.dataset:
            setattr(cfg.dataset, key, value)
    return cfg.dataset.t_unit, cfg.dataset.depth_encoding, cfg.dataset.eval_mask


def npy_cache_dir(cfg, phase):
    """离线 npy 缓存目录；``cfg.dataset.npy_cache_dir`` 可覆盖根目录（对应 --out_dir）。"""
    root = getattr(cfg.dataset, "npy_cache_dir", None)
    if not root:
        subset_dir = os.path.join(
            cfg.dataset.dataset_root, cfg.dataset.dataset_name, cfg.dataset.subset
        )
        root = os.path.join(subset_dir, "preprocess_v3")
    return os.path.join(root, f"{phase}_{depth_dirname(cfg)}")


def _load_keypoints(kpt_path):
    """3D 包围盒顶点（mm -> m）；未配置或文件缺失时返回 None。"""
    if not kpt_path or not os.path.isfile(kpt_path):
        return None
    with open(kpt_path, 'r') as f:
        return np.array(json.load(f), dtype=np.float32) / 1000.0


def build_sample(datasetpath, img_id, depth_dir, sample, intrinsics, image_size, phase,
                 pkl_data=None, t_unit='mm', depth_encoding='norm12', eval_mask='pkl'):
    """裁剪/缩放一个样本。

    返回 ``rgb``（uint8，已 resize）、``pts``（全部有效点 Nx3，光栅序）、
    ``bbox``（cx, cy, bw, bh）、``t``（米）、``r``（3x3）；掩膜为空或无有效点时返回 None。
    噪声与点抽样不在这里做。

    裁剪窗口：train 用真值掩膜外接框，val/test 用 pkl 预测掩膜（``eval_mask='gt'`` 时用真值）。
    """
    trans = np.asarray(sample['t'], dtype=np.float32) * (0.001 if t_unit == 'mm' else 1.0)
    rot = np.asarray(sample['r'], dtype=np.float32).reshape(3, 3)

    rgb = _imread(os.path.join(datasetpath, 'normal_composite', f'{img_id}.png'))
    depth = _imread(os.path.join(datasetpath, depth_dir, f'{img_id}.png'), cv2.IMREAD_UNCHANGED)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"depth must be single-channel, got shape {depth.shape}")

    gt_mask = _imread(os.path.join(datasetpath, 'mask', f'{img_id}.png'),
                      cv2.IMREAD_GRAYSCALE) > GT_MASK_THRESHOLD

    img_h, img_w = rgb.shape[:2]
    if depth.shape[:2] != (img_h, img_w) or gt_mask.shape[:2] != (img_h, img_w):
        raise ValueError(
            f"RGB-D-mask are not aligned: rgb={(img_h, img_w)} "
            f"depth={depth.shape[:2]} mask={gt_mask.shape[:2]}"
        )

    if phase == 'train' or eval_mask == 'gt':
        crop_src_mask = gt_mask
    else:
        if pkl_data is None:
            raise ValueError(f"phase {phase} needs a pkl predicted mask")
        crop_src_mask = pkl_data['masks'][0].squeeze(0) > PRED_MASK_THRESHOLD
        if crop_src_mask.shape[:2] != (img_h, img_w):
            raise ValueError(
                f"pred mask {crop_src_mask.shape[:2]} does not match image {(img_h, img_w)}"
            )

    # cv2.boundingRect 比 np.where + min/max 快，且不生成全部非零像素索引
    bx, by, bw, bh = cv2.boundingRect(np.ascontiguousarray(crop_src_mask).view(np.uint8))
    if bw == 0 or bh == 0:
        return None
    bbox = (by, bx, by + bh - 1, bx + bw - 1)      # ymin, xmin, ymax, xmax

    rmin, rmax, cmin, cmax = _square_crop_bounds(bbox, img_h, img_w)
    if (rmax - rmin) != (cmax - cmin):
        raise RuntimeError(
            f"square crop failed: {(rmax - rmin, cmax - cmin)} for image {(img_h, img_w)}"
        )

    crop_mask = _crop_pad(crop_src_mask, rmin, rmax, cmin, cmax, fill=False)
    if not crop_mask.any():
        return None

    # 先在原始 uint16 上裁剪再转 float32，省掉一次整图 float 拷贝
    crop_depth = _crop_pad(depth, rmin, rmax, cmin, cmax, fill=0).astype(np.float32)
    if depth_encoding == 'mm':
        crop_depth /= 1000.0
    else:
        crop_depth /= DEPTH_FULL_COUNT
        crop_depth *= DEPTH_SCALE_M

    # 像素坐标用原图索引；补边区域深度为 0，不会进入有效点
    grid_x, grid_y = np.meshgrid(
        np.arange(cmin, cmax, dtype=np.float32),
        np.arange(rmin, rmax, dtype=np.float32),
    )
    fx, fy, cx, cy = intrinsics
    pts = np.stack([
        (grid_x - cx) * crop_depth / fx,
        (grid_y - cy) * crop_depth / fy,
        crop_depth,
    ], axis=-1).astype(np.float32)

    valid = (
        np.isfinite(crop_depth)
        & (crop_depth > MIN_VALID_DEPTH_M)
        & (crop_depth <= DEPTH_SCALE_M)
        & crop_mask
    )
    valid_pts = pts[valid]
    if valid_pts.shape[0] == 0:
        return None

    return {
        'rgb': _crop_resize_rgb(rgb, rmin, rmax, cmin, cmax, image_size),
        'pts': valid_pts,
        'bbox': np.array([
            (cmin + cmax) * 0.5 / img_w,
            (rmin + rmax) * 0.5 / img_h,
            (cmax - cmin) / img_w,
            (rmax - rmin) / img_h,
        ], dtype=np.float32),
        't': trans,
        'r': rot,
    }


class _PoseDatasetBase(Dataset):
    """SateDataset / NPYSateDataset 的公共部分：路径、数据约定、点抽样与输出封装。"""

    def _init_common(self, cfg, phase, add_img_noise, add_pc_noise):
        if phase not in PHASES:
            raise ValueError(f"Invalid phase: {phase}")
        self.cfg = cfg
        self.phase = phase
        self.add_img_noise = bool(add_img_noise)
        self.add_pc_noise = bool(add_pc_noise)
        self.pts_sample_num = cfg.dataset.sample_num
        self.imgs_size = cfg.dataset.image_size
        self.size = cfg.dataset.obj_size
        self.datasetpath = os.path.join(
            cfg.dataset.dataset_root, cfg.dataset.dataset_name, cfg.dataset.subset
        )
        self.depth_dirname = depth_dirname(cfg)
        self.t_unit, self.depth_encoding, self.eval_mask = apply_dataset_conventions(cfg)
        self.img_norm = str(getattr(cfg.dataset, 'img_norm', 'imagenet'))
        if self.img_norm not in ('imagenet', 'pm1'):
            raise ValueError(
                f"cfg.dataset.img_norm must be 'imagenet' or 'pm1', got {self.img_norm!r}"
            )
        self.keypoints_3d = _load_keypoints(getattr(cfg.dataset, 'bbox_json_path', ''))

    def _point_indices(self, n_valid, img_id):
        """train 用全局 np.random（每轮不同）；val/test 用 img_id 的 md5 做种子（可复现）。"""
        replace = n_valid < self.pts_sample_num
        if self.phase == 'train':
            return np.random.choice(n_valid, self.pts_sample_num, replace=replace)
        digest = int.from_bytes(hashlib.md5(str(img_id).encode()).digest()[:4], 'little')
        rng = np.random.default_rng(digest ^ int(getattr(self.cfg, 'rd_seed', 0)))
        return rng.choice(n_valid, self.pts_sample_num, replace=replace)

    def _finalize(self, img_id, rgb, pts, t, r, bbox):
        """噪声 -> 点抽样 -> 归一化，在线/缓存两条路径共用的输出格式。"""
        if self.add_img_noise:
            rgb = np.clip(add_gaussian_noise(rgb.astype(np.float32)), 0, 255).astype(np.uint8)
        if self.add_pc_noise:
            pts = pts + np.clip(0.001 * np.random.randn(*pts.shape), -0.005, 0.005)

        out = {
            'img_id': img_id,
            'high_rgb': _to_tensor_rgb(rgb, self.img_norm),
            'pts': torch.as_tensor(pts[self._point_indices(pts.shape[0], img_id)], dtype=torch.float32),
            's': torch.as_tensor(self.size, dtype=torch.float32),
            # np.array 而非 asarray：npy 缓存是 mmap 只读视图，转 tensor 前必须拷贝
            't': torch.as_tensor(np.array(t, dtype=np.float32)),
            'r': torch.as_tensor(np.array(r, dtype=np.float32)).reshape(3, 3),
            'bbox': torch.as_tensor(np.array(bbox, dtype=np.float32)),
            'rgb_path': os.path.join(self.datasetpath, 'normal_composite', f'{img_id}.png'),
        }
        if self.keypoints_3d is not None:
            out['kps'] = torch.as_tensor(self.keypoints_3d, dtype=torch.float32)
        return out


class SateDataset(_PoseDatasetBase):
    """在线读取：逐样本解码 RGB / 深度 / 掩膜并反投影出全部有效点。"""

    def __init__(self, cfg, phase, add_img_noise=False, add_pc_noise=False):
        self._init_common(cfg, phase, add_img_noise, add_pc_noise)
        with open(cfg.dataset.camera_json_path, 'r') as f:
            K = json.load(f)['cameraMatrix']
        self.intrinsics = [float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])]
        self.all_samples = self._filter_samples(self._load_labels())
        logger.info(
            "SateDataset[%s]: subset=%s depth_dir=%s dir=%s (t_unit=%s, depth=%s, eval_mask=%s)",
            phase, cfg.dataset.subset, self.depth_dirname, self.datasetpath,
            self.t_unit, self.depth_encoding, self.eval_mask,
        )

    def _load_labels(self):
        with open(os.path.join(self.datasetpath, f'{self.phase}.json'), 'r') as f:
            return json.load(f)

    def _filter_samples(self, samples):
        """丢掉缺文件的样本；val/test 还要 pkl（eval_mask='gt' 时不需要）。"""
        need_pkl = self.phase != 'train' and self.eval_mask != 'gt'
        kept = []
        for sample in samples:
            img_id = sample['img']
            paths = [
                os.path.join(self.datasetpath, 'normal_composite', f'{img_id}.png'),
                os.path.join(self.datasetpath, self.depth_dirname, f'{img_id}.png'),
                os.path.join(self.datasetpath, 'mask', f'{img_id}.png'),
            ]
            if need_pkl:
                paths.append(os.path.join(self.datasetpath, 'pkls', f'{img_id}.pkl'))
            if all(os.path.isfile(p) for p in paths):
                kept.append(sample)
        if len(kept) != len(samples):
            logger.warning(
                "SateDataset[%s]: skipped %d/%d samples with missing files under %s",
                self.phase, len(samples) - len(kept), len(samples), self.datasetpath,
            )
        return kept

    def safe_sample(self, origin_idx, resample_depth=0):
        """样本无效时随机换一张（最多 _MAX_RESAMPLE 次）。"""
        if resample_depth >= _MAX_RESAMPLE:
            raise RuntimeError(
                f"SateDataset[{self.phase}]: exceeded {_MAX_RESAMPLE} resamples (last idx={origin_idx})"
            )
        n = len(self)
        if n == 0:
            raise RuntimeError(f"SateDataset[{self.phase}]: no valid samples after filtering")
        j = np.random.randint(n)
        while n > 1 and j == origin_idx:
            j = np.random.randint(n)
        return self.__getitem__(j, resample_depth=resample_depth + 1)

    def __len__(self):
        return len(self.all_samples)

    def __getitem__(self, idx, resample_depth=0):
        sample = self.all_samples[idx]
        img_id = sample['img']
        try:
            pkl_data = None
            if self.phase != 'train' and self.eval_mask != 'gt':
                # 不缓存 pkl：worker 里会随样本数无限增长，读取开销远小于三张 PNG 解码
                with open(os.path.join(self.datasetpath, 'pkls', f'{img_id}.pkl'), 'rb') as f:
                    pkl_data = pickle.load(f)

            built = build_sample(
                self.datasetpath, img_id, self.depth_dirname, sample,
                self.intrinsics, self.imgs_size, self.phase, pkl_data,
                t_unit=self.t_unit, depth_encoding=self.depth_encoding, eval_mask=self.eval_mask,
            )
            if built is None:
                return self.safe_sample(idx, resample_depth)
            return self._finalize(
                img_id, built['rgb'], built['pts'], built['t'], built['r'], built['bbox']
            )
        except Exception as e:
            logger.warning("Failed to process img %s (idx=%s): %s", img_id, idx, e)
            return self.safe_sample(idx, resample_depth)

class NPYSateDataset(_PoseDatasetBase):
    """读取 ``tools/preprocess_dataset.py`` 写的离线 npy 缓存（version 3）。

    缓存里已经存好 resize 后的 RGB、全部有效点、位姿与归一化 bbox；
    点抽样 / 噪声 / 归一化仍在取样本时完成。
    """

    def __init__(self, cfg, phase, add_img_noise=False, add_pc_noise=False):
        self._init_common(cfg, phase, add_img_noise, add_pc_noise)
        self.cache_dir = npy_cache_dir(cfg, phase)
        self.ids = np.zeros((0,), dtype=np.int64)
        self.labels_t = self.labels_r = self.labels_bbox = None
        self._shard_ends = np.zeros((0,), dtype=np.int64)
        self._shards = {}

        meta_path = os.path.join(self.cache_dir, 'meta.json')
        if not os.path.isfile(meta_path):
            # train 必须有缓存；val/test 允许暂时缺失，退化为空数据集（不产出 batch）
            if phase == 'train' or not getattr(cfg.dataset, 'skip_missing_eval_cache', True):
                raise FileNotFoundError(
                    f"npy cache missing: {meta_path}\n"
                    f"build it with: python preprocess_dataset.py --phases {phase}"
                )
            logger.warning(
                "NPYSateDataset[%s]: cache missing at %s -> empty dataset; "
                "build it with: python preprocess_dataset.py --phases %s",
                phase, self.cache_dir, phase,
            )
            self.meta = {
                "version": NPY_CACHE_VERSION, "status": "skipped",
                "image_size": self.imgs_size, "sample_num": self.pts_sample_num,
                "shards": [],
                "recipe": {"phase": phase, "crop_window": None, "depth_dir": self.depth_dirname},
            }
            return

        with open(meta_path, 'r') as f:
            self.meta = json.load(f)
        self._check_meta()

        self.ids = np.load(os.path.join(self.cache_dir, 'ids.npy'))
        self.labels_t = np.load(os.path.join(self.cache_dir, 't.npy'), mmap_mode='r')
        self.labels_r = np.load(os.path.join(self.cache_dir, 'r.npy'), mmap_mode='r')
        self.labels_bbox = np.load(os.path.join(self.cache_dir, 'bbox.npy'), mmap_mode='r')
        counts = [int(record["count"]) for record in self.meta["shards"]]
        self._shard_ends = np.cumsum(counts, dtype=np.int64)
        if len(self.ids) != int(self._shard_ends[-1]):
            raise ValueError(
                f"{self.cache_dir} ids.npy has {len(self.ids)} rows but the shards cover "
                f"{int(self._shard_ends[-1])}"
            )
        if self.labels_t.shape != (len(self.ids), 3) or self.labels_r.shape[0] != len(self.ids):
            raise ValueError(f"{self.cache_dir} pose arrays do not match ids.npy")
        if self.labels_bbox.shape != (len(self.ids), 4):
            raise ValueError(
                f"{self.cache_dir} bbox.npy shape {self.labels_bbox.shape} != ({len(self.ids)}, 4)"
            )
        logger.info(
            "NPYSateDataset[%s]: %d samples, %d shards, crop=%s, cache=%s",
            phase, len(self.ids), len(counts), self.meta["recipe"]["crop_window"], self.cache_dir,
        )

    def _check_meta(self):
        """缓存必须与当前 phase / 深度目录 / 输入尺寸匹配，否则读数会静默错位。"""
        recipe = self.meta.get('recipe') or {}
        expected_crop = 'gt_mask' if self.phase == 'train' else 'pred_mask'
        problems = []
        if int(self.meta.get('version', 0)) != NPY_CACHE_VERSION or self.meta.get('status') != 'complete':
            problems.append(f"version={self.meta.get('version')} status={self.meta.get('status')!r}")
        if recipe.get('phase') != self.phase or recipe.get('crop_window') != expected_crop:
            problems.append(
                f"built for {recipe.get('phase')!r}/{recipe.get('crop_window')!r}, "
                f"need {self.phase}/{expected_crop}"
            )
        if recipe.get('depth_dir') != self.depth_dirname:
            problems.append(f"depth_dir={recipe.get('depth_dir')!r}, cfg asks {self.depth_dirname!r}")
        if (int(self.meta.get('image_size', -1)), int(self.meta.get('sample_num', -1))) != (
                self.imgs_size, self.pts_sample_num):
            problems.append(
                f"image_size/sample_num={self.meta.get('image_size')}/{self.meta.get('sample_num')}, "
                f"cfg asks {self.imgs_size}/{self.pts_sample_num}"
            )
        if not self.meta.get('shards'):
            problems.append("no shards")
        if problems:
            raise ValueError(f"{self.cache_dir} unusable: " + "; ".join(problems))

    def _shard(self, shard_idx):
        if shard_idx not in self._shards:
            self._shards[shard_idx] = tuple(
                np.load(os.path.join(self.cache_dir, f'{name}_{shard_idx:04d}.npy'), mmap_mode='r')
                for name in ('rgb', 'pts', 'ptr')
            )
        return self._shards[shard_idx]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        if len(self.ids) == 0:
            raise IndexError(
                f"NPYSateDataset[{self.phase}] is empty: no cache at {self.cache_dir}"
            )
        shard_idx = int(np.searchsorted(self._shard_ends, idx, side='right'))
        prev = 0 if shard_idx == 0 else int(self._shard_ends[shard_idx - 1])
        row = idx - prev
        rgb_shard, pts_shard, ptr_shard = self._shard(shard_idx)
        p0, p1 = int(ptr_shard[row]), int(ptr_shard[row + 1])
        return self._finalize(
            str(self.ids[idx]),
            np.array(rgb_shard[row], copy=True),
            np.array(pts_shard[p0:p1], copy=True),
            self.labels_t[idx], self.labels_r[idx], self.labels_bbox[idx],
        )


def build_dataloader(cfg, phase, worker_init=None, gen=None):
    """按 phase 构建 DataLoader（只有 train 开噪声增强与 shuffle）。"""
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")

    apply_dataset_conventions(cfg)
    if phase == 'train':
        batch_size = cfg.train.batch_size
        num_workers = cfg.train.num_workers
        shuffle, drop_last = True, True
        add_img_noise, add_pc_noise = cfg.aug.add_img_noise, cfg.aug.add_pc_noise
    else:
        batch_size = cfg.test.batch_size
        num_workers = cfg.test.num_workers
        shuffle, drop_last = False, False
        add_img_noise, add_pc_noise = False, False

    dataset_cls = NPYSateDataset if getattr(cfg.dataset, 'npy_cache', False) else SateDataset
    dataset = dataset_cls(cfg, phase, add_img_noise=add_img_noise, add_pc_noise=add_pc_noise)

    if len(dataset) == 0:
        if phase == 'train':
            raise RuntimeError(
                f"train dataset under {cfg.dataset.dataset_name}/{cfg.dataset.subset} is empty"
            )
        logger.warning("build_dataloader[%s]: dataset is empty, yields 0 batches", phase)

    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init,
        generator=gen,
    )
    if num_workers > 0:
        # PyTorch 默认 2；CPU 侧是瓶颈时可以调到 4~8
        kwargs['prefetch_factor'] = int(getattr(cfg.dataset, 'prefetch_factor', 2))
    return DataLoader(dataset, **kwargs)
