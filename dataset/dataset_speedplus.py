import os
import cv2
import json
import random
import logging
import hashlib
import torch
import pickle
import numpy as np

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from dataset.augmentation import add_gaussian_noise

logger = logging.getLogger(__name__)

_MAX_RESAMPLE = 10

def _square_crop_bounds(bbox, height, width):
    """Square window around the target. Bounds may lie outside the image.

    Side length is the target long side rounded up to a multiple of 40, so a
    small margin remains. An axis that can hold the window is shifted inside
    the image. An axis shorter than the window stays centered on the target;
    the caller pads that side instead of clipping a large object.
    """
    y1, x1, y2, x2 = [int(round(float(v))) for v in bbox]
    side = max(y2 - y1, x2 - x1, 1)
    window = (side // 40 + 1) * 40
    half = window // 2

    center_y = (y1 + y2) // 2
    center_x = (x1 + x2) // 2
    rmin = center_y - half
    rmax = center_y + half
    cmin = center_x - half
    cmax = center_x + half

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
    """Crop [rmin:rmax, cmin:cmax], padding with fill where the window leaves the image."""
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


def _crop_window(arr, rmin, rmax, cmin, cmax, fill=0):
    """_crop_pad 的快速版：窗口完全落在图内时直接切片，不额外分配整幅输出。"""
    height, width = arr.shape[:2]
    if rmin >= 0 and cmin >= 0 and rmax <= height and cmax <= width:
        return arr[rmin:rmax, cmin:cmax]
    return _crop_pad(arr, rmin, rmax, cmin, cmax, fill=fill)


# cv2 在每个 DataLoader worker 里默认开满 CPU 线程数；16 workers × 16 线程会严重超订。
# 实测 workers=16 时 dataloader 吞吐 28.5 -> 88.5 img/s（3.1x）。每个进程只需设一次。
_CV2_THREADS_APPLIED = False


# =============================================================================
# SPNv2 图像增强（复刻 spnv2_original/core/dataset/transforms/）
# -----------------------------------------------------------------------------
# 参考：
#   transforms/build.py         —— A.Compose 的应用顺序
#   transforms/coarsedropout.py —— 只在目标框内挖洞的 CoarseDropout
#   transforms/randomsunflare.py—— 只在目标框内生成光斑的 RandomSunFlare
# 原版每一项都以 cfg.AUGMENT.P（默认 0.5）独立触发，顺序为：
#   1) RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2)
#   2) CoarseDropout(min_holes=1, max_holes=5, min_ratio=0.2, max_ratio=0.5)  [框内]
#   3) RandomSunFlare(num_flare_circles_lower=1, num_flare_circles_upper=10)  [框内]
#   4) OneOf([MotionBlur(3~9), MedianBlur(3~7), GlassBlur(sigma=0.5, max_delta=2)])
#   5) OneOf([GaussNoise(std=40), ISONoise(color_shift=(0.1,0.5), intensity=(0.5,1.0))])
#
# 全部是“像素级 / 光度级”变换，不改变几何（不裁剪、不旋转、不缩放），
# 因此增强后的 mask / bbox / 位姿仍然一致 —— 可以放心用增强后的 mask 去裁目标区域。
# 这里用 numpy / cv2 复刻，不引入 albumentations 依赖（其 2.x 的 API 也已变更）。
# =============================================================================

def _rand_odd(lo, hi):
    """在 [lo, hi] 内取一个奇数（cv2 模糊核只接受奇数）。"""
    lo, hi = int(lo), int(hi)
    lo = lo if lo % 2 == 1 else lo + 1
    hi = hi if hi % 2 == 1 else hi - 1
    if hi < lo:
        return max(lo, 1)
    return int(random.choice(range(lo, hi + 1, 2)))


def apply_brightness_contrast(rgb, brightness_limit=0.2, contrast_limit=0.2, p=0.5):
    """RandomBrightnessContrast：img * alpha + beta，alpha~U(1±c)，beta~U(±b·255)。"""
    if random.random() >= p:
        return rgb
    alpha = 1.0 + random.uniform(-contrast_limit, contrast_limit)
    beta = random.uniform(-brightness_limit, brightness_limit) * 255.0
    out = rgb.astype(np.float32) * alpha + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_motion_blur(rgb, blur_limit=(3, 9)):
    """MotionBlur：随机奇尺寸 + 随机角度的方向性模糊核。"""
    k = _rand_odd(*blur_limit)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), random.uniform(0, 360), 1.0)
    kernel = cv2.warpAffine(kernel, mat, (k, k))
    kernel /= max(float(kernel.sum()), 1e-6)
    return cv2.filter2D(rgb, -1, kernel)


def apply_median_blur(rgb, blur_limit=(3, 7)):
    return cv2.medianBlur(rgb, _rand_odd(*blur_limit))


def apply_gaussian_blur(rgb, blur_limit=(3, 7)):
    k = _rand_odd(*blur_limit)
    return cv2.GaussianBlur(rgb, (k, k), 0)


def apply_glass_blur(rgb, sigma=0.5, max_delta=2, iterations=2):
    """GlassBlur 的近似复刻：先高斯模糊，再在 ±dxy 邻域内随机重采样像素。

    原版（albumentations）的实现是逐像素交换；这里用 take_along_axis 向量化，
    在 1920x1080 上只需毫秒级，而原版约 90 ms。
    """
    out = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
    h, w = out.shape[:2]
    dxy = max(int(max_delta) // 2, 1)
    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :]
    for _ in range(iterations):
        shift = np.random.randint(-dxy, dxy + 1, size=(h, w))
        idx = np.clip(rows + shift, 0, h - 1)[..., None]
        out = np.take_along_axis(out, idx, axis=0)
        shift = np.random.randint(-dxy, dxy + 1, size=(h, w))
        idx = np.clip(cols + shift, 0, w - 1)[..., None]
        out = np.take_along_axis(out, idx, axis=1)
    return out


def _rng():
    """由 numpy 全局随机流派生一个 Generator（保持 worker 内部可复现，且支持 float32 采样）。"""
    return np.random.default_rng(int(np.random.randint(0, 2 ** 31 - 1)))


def apply_gauss_noise(rgb, var=40 ** 2):
    """GaussNoise(var_limit=40²)：σ=40（uint8 尺度），逐通道独立。"""
    noise = _rng().standard_normal(rgb.shape, dtype=np.float32) * float(var) ** 0.5
    return np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply_iso_noise(rgb, color_shift=(0.1, 0.5), intensity=(0.5, 1.0)):
    """ISONoise：在 HLS 空间给亮度加散粒噪声、给色调加随机偏移。

    按 albumentations / imagecorruptions 的算法复刻，在 [0,1] 浮点空间计算
    （OpenCV 的 float HLS 约定：H∈[0,360)，L,S∈[0,1]），最后还原到 [0,255] uint8。
    亮度噪声用等均值等方差的正常近似代替泊松采样（快 5~8 倍，视觉一致）。
    """
    cs = random.uniform(*color_shift)
    it = random.uniform(*intensity)
    hls = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2HLS)
    _, stddev = cv2.meanStdDev(hls)

    rng = _rng()
    lam = float(stddev[1]) * it                     # 亮度通道的标准差 × 强度
    lum_noise = lam * rng.standard_normal(hls.shape[:2], dtype=np.float32)
    hue_noise = (cs * 360.0 * it) * rng.standard_normal(hls.shape[:2], dtype=np.float32)

    hue = (hls[..., 0] + hue_noise) % 360.0
    lum = np.clip(hls[..., 1] + lum_noise * (1.0 - hls[..., 1]), 0.0, 1.0)
    hls[..., 0], hls[..., 1] = hue, lum

    out = cv2.cvtColor(hls, cv2.COLOR_HLS2RGB) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_sun_flare(img, fx, fy, src_radius, src_color, circles):
    """albumentations.functional.add_sun_flare 的复刻。"""
    overlay = img.copy()
    output = img.copy()
    for alpha, (x, y), rad3, circle_color in circles:
        cv2.circle(overlay, (int(x), int(y)), max(int(rad3), 1), circle_color, -1)
        output = cv2.addWeighted(overlay, alpha, output, 1 - alpha, 0)

    point = (int(fx), int(fy))
    num_times = int(src_radius) // 10
    if num_times > 0:
        alphas = np.linspace(0.0, 1.0, num=num_times)
        radii = np.linspace(1, src_radius, num=num_times)
        # 原版逐圈 addWeighted（num_times 次全图混合）很慢；这里先把 alpha 累加到一张单通道
        # 图上（半径从大到小画，保证中心 alpha 最大），最后只做一次混合，视觉等价。
        alpha_map = np.zeros(img.shape[:2], dtype=np.float32)
        for i in range(num_times - 1, -1, -1):
            cv2.circle(alpha_map, point, max(int(radii[i]), 1),
                       float(alphas[num_times - i - 1]) ** 3, -1)
        a = alpha_map[..., None]
        output = output.astype(np.float32) * (1.0 - a) + np.asarray(src_color, np.float32) * a
        output = output.astype(np.uint8)
    return output


def apply_sun_flare(rgb, bbox_xyxy, num_flare_circles=(1, 10), p=0.5):
    """RandomSunFlare：光斑中心落在目标 bbox 内，半径与图像尺寸成比例。"""
    if random.random() >= p:
        return rgb
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    if x2 <= x1 or y2 <= y1:
        return rgb

    angle = 2.0 * np.pi * random.uniform(0.0, 1.0)
    fx = int(random.uniform(x1, x2))
    fy = int(random.uniform(y1, y2))
    num_circles = random.randint(num_flare_circles[0], num_flare_circles[1])
    src_color_val = random.randint(0, 255)
    src_radius = int(random.uniform(0.2, 0.4) * max(h, w))
    clr = random.choice([0, 255])
    src_color = (clr, clr, clr)

    xs = list(range(0, w, 10))
    ys = [np.tan(angle) * (x - fx) + fy for x in xs]
    circles = []
    for _ in range(num_circles):
        alpha = random.uniform(0.05, 0.2)
        r = random.randint(0, max(len(xs) - 1, 0))
        rad = random.randint(1, max(h // 100 - 2, 2))
        lo = max(src_color_val - 50, 0)
        color = tuple(random.randint(lo, src_color_val) for _ in range(3))
        circles.append((
            alpha,
            (int(np.clip(xs[r], -1e4, 1e4)), int(np.clip(ys[r], -1e4, 1e4))),
            rad ** 3,
            color,
        ))

    out = _add_sun_flare(rgb, fx, fy, src_radius, src_color, circles)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_coarse_dropout(rgb, mask_bool, bbox_xyxy, min_holes=1, max_holes=5,
                         min_ratio=0.2, max_ratio=0.5, p=0.5, erase_mask=False):
    """CoarseDropout（限定在目标框内）：矩形洞的边长是 bbox 边长的 20%~50%。

    与 SPNv2 一致：图像洞填一个随机灰度。
    与原版唯一的差异：默认**不**同步挖掉掩码（erase_mask=False）。原版的掩码作为
    分割标签，挖洞相当于把它标成背景；而本仓库的掩码只用来定位/裁剪目标区域，
    挖掉会让“目标区域”随增强随机消失，所以默认保留几何掩码。
    """
    if random.random() >= p:
        return rgb, mask_bool
    h, w = rgb.shape[:2]
    x1, x2 = sorted([float(bbox_xyxy[0]), float(bbox_xyxy[2])])
    y1, y2 = sorted([float(bbox_xyxy[1]), float(bbox_xyxy[3])])
    x1, x2 = max(int(x1), 0), min(int(x2), w)
    y1, y2 = max(int(y1), 0), min(int(y2), h)
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        return rgb, mask_bool

    min_h, max_h = max(int(min_ratio * bh), 1), int(max_ratio * bh)
    min_w, max_w = max(int(min_ratio * bw), 1), int(max_ratio * bw)
    if max_h < 1 or max_w < 1:
        return rgb, mask_bool

    fill = random.randint(0, 255)
    out = rgb.copy()
    mask_out = mask_bool.copy()
    for _ in range(random.randint(min_holes, max_holes)):
        hole_h = min(random.randint(min_h, max_h), bh)
        hole_w = min(random.randint(min_w, max_w), bw)
        yy = random.randint(y1, y2 - hole_h)
        xx = random.randint(x1, x2 - hole_w)
        out[yy:yy + hole_h, xx:xx + hole_w] = fill
        if erase_mask:
            mask_out[yy:yy + hole_h, xx:xx + hole_w] = False
    return out, mask_out


def apply_one_of_blur(rgb, p=0.5, blur_impl='glass', blur_limit=(3, 9)):
    """OneOf([MotionBlur, MedianBlur, GlassBlur/GaussianBlur])，各自等概率。"""
    if random.random() >= p:
        return rgb
    choice = random.randint(0, 2)
    if choice == 0:
        return apply_motion_blur(rgb, blur_limit=blur_limit)
    if choice == 1:
        return apply_median_blur(rgb)
    if blur_impl == 'gaussian':
        return apply_gaussian_blur(rgb)
    return apply_glass_blur(rgb, sigma=0.5, max_delta=2)


def apply_one_of_noise(rgb, p=0.5):
    """OneOf([GaussNoise(var=40²), ISONoise])，各 50%。"""
    if random.random() >= p:
        return rgb
    if random.random() < 0.5:
        return apply_gauss_noise(rgb, var=40 ** 2)
    return apply_iso_noise(rgb, color_shift=(0.1, 0.5), intensity=(0.5, 1.0))


class Spnv2Augmentor:
    """SPNv2 的 SPEED+ 训练增强流水线（顺序与 A.Compose 一致）。

    - 只在训练集使用；验证/测试必须保持干净。
    - 所有变换都不改几何，所以增强后的 mask / bbox / 位姿仍然对齐。
    - bbox 相关的两项（CoarseDropout / RandomSunFlare）以像素质心的方式作用在
      “整幅图的目标区域”上，这与 SPNv2 在 768x512 原图上做的语义一致。
    """

    def __init__(self, p=0.5, brightness_contrast=True, random_erase=True,
                 solar_flare=True, blur=True, noise=True, blur_impl='glass'):
        self.p = float(p)
        self.brightness_contrast = bool(brightness_contrast)
        self.random_erase = bool(random_erase)
        self.solar_flare = bool(solar_flare)
        self.blur = bool(blur)
        self.noise = bool(noise)
        self.blur_impl = str(blur_impl)

    def enabled(self):
        return [
            name for name, on in (
                ('brightness_contrast', self.brightness_contrast),
                ('random_erase', self.random_erase),
                ('solar_flare', self.solar_flare),
                ('blur', self.blur),
                ('noise', self.noise),
            ) if on
        ]

    def __call__(self, rgb, mask_bool, bbox_xyxy):
        if self.brightness_contrast:
            rgb = apply_brightness_contrast(rgb, brightness_limit=0.2, contrast_limit=0.2, p=self.p)
        if self.random_erase:
            rgb, mask_bool = apply_coarse_dropout(rgb, mask_bool, bbox_xyxy, p=self.p)
        if self.solar_flare:
            rgb = apply_sun_flare(rgb, bbox_xyxy, p=self.p)
        if self.blur:
            rgb = apply_one_of_blur(rgb, p=self.p, blur_impl=self.blur_impl)
        if self.noise:
            rgb = apply_one_of_noise(rgb, p=self.p)
        return rgb, mask_bool


class SateDataset(Dataset):
    def __init__(self, cfg, phase, add_img_noise=False, add_pc_noise=False):
        assert phase in ['train', 'validation', 'test'], f"Invalid phase: {phase}"
        self.cfg = cfg
        self.phase = phase

        self.add_img_noise = add_img_noise
        self.add_pc_noise = add_pc_noise
        self.pts_sample_num = cfg.dataset.sample_num

        self.datasetpath = os.path.join(cfg.dataset.dataset_root, cfg.dataset.dataset_name, cfg.dataset.subset)

        # 两种目录布局：
        #   bitdssd   —— normal_composite/ + depth/ + mask/ + pkls/，标签为 {phase}.json
        #   speedplus —— images/ + masks/（jpg），标签为 labels_for_bdp/{subset}/{phase}.json
        self.layout = self._resolve_layout(cfg)
        if self.layout == 'bitdssd':
            self.img_dirname, self.img_ext = 'normal_composite', '.png'
            self.mask_dirname, self.mask_ext, self.pkls_dirname = 'mask', '.png', 'pkls'
        else:
            self.img_dirname, self.img_ext = 'images', '.jpg'
            self.mask_dirname, self.mask_ext, self.pkls_dirname = 'masks', '.jpg', None

        self.depth_dirname = None
        if self.layout == 'bitdssd':
            subset = cfg.dataset.subset
            depth_dirs = {
                'real': 'depth',
                'synthetic': {
                    'ideal': 'depth',
                    'degraded': 'degraded_depth',
                },
            }
            if subset not in depth_dirs:
                raise ValueError(
                    f"cfg.dataset.subset must be one of {list(depth_dirs)}, got {subset!r}"
                )
            entry = depth_dirs[subset]
            if isinstance(entry, dict):
                depth_type = cfg.dataset.depth_type
                if depth_type not in entry:
                    raise ValueError(
                        f"cfg.dataset.depth_type must be one of {list(entry)}, got {depth_type!r}"
                    )
                self.depth_dirname = entry[depth_type]
            else:
                self.depth_dirname = entry

        logger.info(
            "SateDataset[%s]: layout=%s subset=%s depth_dir=%s dir=%s",
            phase, self.layout, cfg.dataset.subset, self.depth_dirname, self.datasetpath,
        )

        self.imgs_size = cfg.dataset.image_size
        # 图像归一化方式：'imagenet' = ImageNet mean/std（默认，与 ResNet 预训练权重配套）；
        # 'pm1' = [-1,1]（scratch backbone，旧实验口径）。
        self.img_norm = str(getattr(cfg.dataset, 'img_norm', 'imagenet'))
        if self.img_norm not in ('pm1', 'imagenet'):
            raise ValueError(
                f"cfg.dataset.img_norm must be 'pm1' or 'imagenet', got {self.img_norm!r}"
            )
        # 预乘形状 (3,1,1)，直接作用于 CHW 张量，train/val/test 共用同一套常量。
        self._img_mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self._img_std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        logger.info("SateDataset[%s]: img_norm=%s", phase, self.img_norm)

        # === 数据侧性能开关（都可用 cfg.dataset.* 覆盖，不改其它脚本也能生效）===
        # cv2 每个 worker 默认开满线程，16 workers × 16 线程严重超订。
        self.cv2_threads = int(getattr(
            cfg.dataset, 'cv2_threads', os.environ.get('BDP_CV2_THREADS', 1)))
        # 先裁窗口再增强：增强作用的像素数从 1920x1200 降到 ~600x600，输出几何不变。
        self.aug_on_crop = bool(getattr(cfg.dataset, 'aug_on_crop', True))
        # 可选预裁剪缓存（由 tools/build_speedplus_crop_cache.py 生成）。
        self._cache_meta, self._cache_img_dir, self._cache_size = self._resolve_crop_cache(cfg)
        if self._cache_meta is not None:
            logger.info(
                "SateDataset[%s]: crop cache hit -> %s (%d entries, %dx%d)",
                phase, self._cache_img_dir, len(self._cache_meta), self._cache_size, self._cache_size,
            )

        self.size = cfg.dataset.obj_size
        self.intrinsics = self._load_intrinsics(cfg.dataset.camera_json_path)
        self.keypoints_3d = self._load_keypoints(getattr(cfg.dataset, 'bbox_json_path', ''))

        if self.layout == 'speedplus' and phase != 'train':
            logger.warning(
                "SateDataset[%s]: speedplus 没有检测器输出，val/test 使用 GT mask 的 bbox（oracle bbox）",
                phase,
            )

        # === SPNv2 图像增强：只用于训练，且只作用于 RGB（掩码只参与 CoarseDropout 同步挖洞）===
        self.augmentor = None
        if phase == 'train' and bool(getattr(cfg.aug, 'spnv2', True)):
            self.augmentor = Spnv2Augmentor(
                p=float(getattr(cfg.aug, 'spnv2_p', 0.5)),
                brightness_contrast=bool(getattr(cfg.aug, 'spnv2_brightness_contrast', True)),
                random_erase=bool(getattr(cfg.aug, 'spnv2_random_erase', True)),
                solar_flare=bool(getattr(cfg.aug, 'spnv2_solar_flare', True)),
                blur=bool(getattr(cfg.aug, 'spnv2_blur', True)),
                noise=bool(getattr(cfg.aug, 'spnv2_noise', True)),
                blur_impl=str(getattr(cfg.aug, 'spnv2_blur_impl', 'glass')),
            )
            logger.info(
                "SateDataset[%s]: SPNv2 增强已开启 p=%.2f, 启用项=%s",
                phase, self.augmentor.p, ",".join(self.augmentor.enabled()) or 'none',
            )

        raw_samples = self._load_labels()
        self.all_samples = self._filter_samples(raw_samples)
        self._pkl_cache = {}

    def _resolve_layout(self, cfg):
        layout = getattr(cfg.dataset, 'layout', 'auto')
        if layout == 'auto':
            layout = 'bitdssd' if os.path.isdir(os.path.join(self.datasetpath, 'normal_composite')) else 'speedplus'
        if layout not in ('bitdssd', 'speedplus'):
            raise ValueError(f"cfg.dataset.layout must be 'auto', 'bitdssd' or 'speedplus', got {layout!r}")
        return layout

    def _resolve_label_phase(self):
        """返回实际会读取的标签文件所在阶段名（不含扩展名）。

        synthetic 没有 test.json 时会回退到 validation.json（见 _load_speedplus_labels），
        缓存目录必须跟着标签走，否则 cache/{subset}/test 不存在会让测试静默退回在线裁剪，
        变成“训练用 512 缓存、测试用原图”的口径混用。
        """
        if self.layout != 'speedplus':
            return self.phase
        labels_dir = os.path.join(
            self.cfg.dataset.dataset_root, self.cfg.dataset.dataset_name,
            'labels_for_bdp', self.cfg.dataset.subset,
        )
        if os.path.isfile(os.path.join(labels_dir, f'{self.phase}.json')):
            return self.phase
        if os.path.isfile(os.path.join(labels_dir, 'validation.json')):
            return 'validation'
        return self.phase

    @staticmethod
    def _is_cache_dir(cache_dir):
        return (os.path.isfile(os.path.join(cache_dir, 'meta.json'))
                and os.path.isdir(os.path.join(cache_dir, 'images')))

    def _resolve_crop_cache(self, cfg):
        """查找预裁剪缓存目录：data/{dataset_name}/cache/{subset}/{phase}/。

        目录约定（由 tools/build_speedplus_crop_cache.py 生成）：
            cache/{subset}/{phase}/meta.json      -> {img_id: {"bbox_norm", "bbox_local", "win_size", "size"}}
            cache/{subset}/{phase}/images/{img}.jpg
        缓存命中时直接读 size×size 的小图，跳过全图解码、mask 读盘与裁剪。

        探测顺序：先按“标签实际对应的 phase”（synthetic test 会回退 validation.json），
        再退回按 self.phase 命名的目录（兼容手工建的 cache/{subset}/test）。
        """
        mode = str(getattr(cfg.dataset, 'crop_cache', 'auto'))
        if mode in ('none', 'off', 'False', 'false', '0'):
            return None, None, 0

        if mode == 'auto':
            root_dir = os.path.join(
                cfg.dataset.dataset_root, cfg.dataset.dataset_name,
                'cache', cfg.dataset.subset,
            )
            label_phase = self._resolve_label_phase()
            candidates = [os.path.join(root_dir, label_phase)]
            if label_phase != self.phase:
                candidates.append(os.path.join(root_dir, self.phase))

            cache_dir = next((c for c in candidates if self._is_cache_dir(c)), None)
            if cache_dir is None:
                logger.info(
                    "SateDataset[%s]: crop cache 未命中（试过 %s），使用在线裁剪",
                    self.phase, ", ".join(candidates),
                )
                return None, None, 0
            if not cache_dir.endswith(os.sep + self.phase):
                logger.info(
                    "SateDataset[%s]: 标签回退，crop cache 使用 %s", self.phase, cache_dir,
                )
        else:
            cache_dir = mode
            if not self._is_cache_dir(cache_dir):
                logger.warning("SateDataset[%s]: crop cache 不存在 -> %s，回退在线裁剪", self.phase, cache_dir)
                return None, None, 0

        meta_path = os.path.join(cache_dir, 'meta.json')
        img_dir = os.path.join(cache_dir, 'images')
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        size = int(next(iter(meta.values())).get('size', 0)) if meta else 0
        return meta, img_dir, size

    def _load_intrinsics(self, camera_json_path):
        with open(camera_json_path, 'r') as f:
            cam = json.load(f)
        K = cam['cameraMatrix']
        fx, fy, cx, cy = float(K[0][0]), float(K[1][1]), float(K[0][2]), float(K[1][2])
        return [fx, fy, cx, cy]

    def _load_labels(self):
        if self.layout == 'speedplus':
            return self._load_speedplus_labels()
        json_filename = f'{self.phase}.json'
        labels_path = os.path.join(self.datasetpath, json_filename)
        with open(labels_path, 'r') as f:
            return json.load(f)
        #     data = json.load(f)
        # return (
        #     data[172:173] +
        #     data[175:176] +
        #     data[261:262] +
        #     data[266:267] +
        #     data[311:312] +
        #     data[354:355] +
        #     data[491:492] +
        #     data[622:623] +
        #     data[1172:1173] +
        #     data[1359:1360] +
        #     data[3517:3518] +
        #     data[4831:4832]
        # )

    def _load_speedplus_labels(self):
        """读取 labels_for_bdp 下的标签（satev7 格式：img/t/r/q）。

        训练固定使用 synthetic/train.json；测试时按 cfg.dataset.subset 选择
        lightbox/test.json 或 sunlamp/test.json。synthetic 没有独立 test 划分时回退 validation。
        """
        labels_dir = os.path.join(
            self.cfg.dataset.dataset_root,
            self.cfg.dataset.dataset_name,
            'labels_for_bdp',
            self.cfg.dataset.subset,
        )
        labels_path = os.path.join(labels_dir, f'{self.phase}.json')
        if not os.path.isfile(labels_path):
            labels_path = os.path.join(labels_dir, 'validation.json')
            if not os.path.isfile(labels_path):
                raise FileNotFoundError(f"speedplus labels not found under {labels_dir}")
            logger.warning(
                "SateDataset[%s]: %s.json 不存在，回退使用 validation.json",
                self.phase, self.phase,
            )

        with open(labels_path, 'r') as f:
            samples = json.load(f)
        logger.info(
            "SateDataset[%s]: speedplus labels=%s (%d samples)",
            self.phase, labels_path, len(samples),
        )
        return samples

    def _load_keypoints(self, kpt_path):
        if not kpt_path or not os.path.isfile(kpt_path):
            return None
        with open(kpt_path, 'r') as f:
            bbox_data = json.load(f)
            bbox_3d = np.array(bbox_data, dtype=np.float32) / 1000.0  # [8, 3] 单位转为米
        return bbox_3d  # [N, 3]

    def _filter_samples(self, samples):
        kept = []
        for sample in samples:
            img_id = sample['img']
            paths = [
                os.path.join(self.datasetpath, self.img_dirname, f"{img_id}{self.img_ext}"),
            ]
            if self.layout == 'bitdssd':
                paths += [
                    os.path.join(self.datasetpath, self.depth_dirname, f"{img_id}.png"),
                    os.path.join(self.datasetpath, f"mask/{img_id}.png"),
                ]
                if self.phase != 'train':
                    paths.append(os.path.join(self.datasetpath, f"pkls/{img_id}.pkl"))
            else:
                # speedplus 的 bbox 由 GT mask 计算，因此 mask 必须存在
                paths.append(
                    os.path.join(self.datasetpath, self.mask_dirname, f"{img_id}{self.mask_ext}")
                )
            if all(os.path.isfile(p) for p in paths):
                kept.append(sample)
        skipped = len(samples) - len(kept)
        if skipped > 0:
            logger.warning(
                "SateDataset[%s]: skipped %d/%d samples with missing files under %s",
                self.phase, skipped, len(samples), self.datasetpath,
            )
        return kept

    def _load_pkl(self, pkls_path, img_id):
        if img_id not in self._pkl_cache:
            with open(pkls_path, 'rb') as f:
                self._pkl_cache[img_id] = pickle.load(f)
        return self._pkl_cache[img_id]

    def _point_sample_indices(self, n_valid, img_id):
        replace = n_valid < self.pts_sample_num
        if self.phase == 'train':
            return np.random.choice(n_valid, self.pts_sample_num, replace=replace)
        seed = int.from_bytes(hashlib.md5(str(img_id).encode()).digest()[:4], 'little')
        seed ^= int(getattr(self.cfg, 'rd_seed', 0))
        rng = np.random.default_rng(seed)
        return rng.choice(n_valid, self.pts_sample_num, replace=replace)

    def safe_sample(self, origin_idx, resample_depth=0):
        if resample_depth >= _MAX_RESAMPLE:
            raise RuntimeError(
                f"SateDataset[{self.phase}]: exceeded {_MAX_RESAMPLE} resamples (last idx={origin_idx})"
            )
        n = len(self)
        if n == 0:
            raise RuntimeError(f"SateDataset[{self.phase}]: no valid samples after filtering")
        j = np.random.randint(n)
        if n > 1:
            while j == origin_idx:
                j = np.random.randint(n)
        return self.__getitem__(j, resample_depth=resample_depth + 1)

    def __len__(self):
        return len(self.all_samples)

    def _augment_full_image(self, rgb, mask_bool, bbox):
        """对整幅图施加 SPNv2 增强，返回 (增强后的 rgb, 增强后的 mask, 用于裁剪的 bbox)。

        - 增强只改像素/光度，不改几何，因此图像、掩码、位姿仍然对齐；
        - CoarseDropout 会挖掉目标框内一部分像素（掩码同步置 0）。如果直接用挖洞后的
          掩码重算 bbox，裁剪窗口可能突然变小；这里取“原 bbox ∪ 增强后掩码的 bbox”，
          保证窗口稳定。
        """
        y1, x1, y2, x2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        rgb, mask_bool = self.augmentor(rgb, mask_bool, (x1, y1, x2, y2))

        ys, xs = np.where(mask_bool)
        if ys.size:
            bbox = (
                min(int(ys.min()), y1), min(int(xs.min()), x1),
                max(int(ys.max()), y2), max(int(xs.max()), x2),
            )
        else:
            bbox = (y1, x1, y2, x2)
        return rgb, mask_bool, bbox

    def __getitem__(self, idx, resample_depth=0):
        global _CV2_THREADS_APPLIED
        if not _CV2_THREADS_APPLIED:
            # fork 出来的每个 worker 进程各自设一次；避免 16 workers × 16 线程超订
            cv2.setNumThreads(self.cv2_threads)
            _CV2_THREADS_APPLIED = True

        sample = self.all_samples[idx]
        img_id = sample['img']
        bbox_norm_override = None

        try:
            trans = np.asarray(sample['t'], dtype=np.float32) / 1000.0 # 转为米单位
            # assert trans.shape == (3,), f"Invalid t shape: {trans.shape}"
            rot = np.asarray(sample['r'], dtype=np.float32).reshape(3, 3)

            high_rgb_path = os.path.join(self.datasetpath, self.img_dirname, f"{img_id}{self.img_ext}")
            # 预裁剪缓存命中时不需要解码 1920x1200 原图（约省 6-7 ms/样本）
            cache_meta = (
                self._cache_meta.get(img_id)
                if (self.layout == 'speedplus' and self._cache_meta is not None)
                else None
            )
            if cache_meta is not None:
                high_rgb_array = None
                img_h = img_w = 0
            else:
                high_rgb_array = cv2.imread(high_rgb_path, cv2.IMREAD_COLOR)  # BGR, uint8
                if high_rgb_array is None:
                    raise FileNotFoundError(f"cv2.imread failed: {high_rgb_path}")
                high_rgb_array = cv2.cvtColor(high_rgb_array, cv2.COLOR_BGR2RGB)
                img_h, img_w = high_rgb_array.shape[:2]

            if self.layout == 'bitdssd':
                depth_path = os.path.join(self.datasetpath, self.depth_dirname, f"{img_id}.png")
                depth_array = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)  # 保留 16-bit
                if depth_array is None:
                    raise FileNotFoundError(f"cv2.imread failed: {depth_path}")
                if depth_array.ndim == 3:
                    depth_array = depth_array[..., 0]
                depth_array = depth_array.astype(np.float32)

                # === Mask ===
                gt_mask_path = os.path.join(self.datasetpath, f"mask/{img_id}.png")
                gt_mask_arry = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
                if gt_mask_arry is None:
                    raise FileNotFoundError(f"cv2.imread failed: {gt_mask_path}")
                gt_mask_bool = gt_mask_arry.astype(np.float32) / 255.0 > 0.5

                if depth_array.shape[:2] != (img_h, img_w) or gt_mask_bool.shape[:2] != (img_h, img_w):
                    raise ValueError(
                        f"RGB-D-mask are not aligned: rgb={(img_h, img_w)} "
                        f"depth={depth_array.shape[:2]} mask={gt_mask_bool.shape[:2]}"
                    )

                # 确定边界框。窗口按当前图像的高宽计算，可超出图像，超出部分稍后补边。
                if self.phase == 'train':
                    ys, xs = np.where(gt_mask_bool)
                    if ys.size == 0 or xs.size == 0:
                        return self.safe_sample(idx, resample_depth)
                    bbox = (ys.min(), xs.min(), ys.max(), xs.max())
                    crop_src_mask = gt_mask_bool
                else:
                    pkls_path = os.path.join(self.datasetpath, f"pkls/{img_id}.pkl")
                    pkls_data = self._load_pkl(pkls_path, img_id)
                    pred_mask_bool = pkls_data['masks'][0].squeeze(0) > 0.5
                    if pred_mask_bool.shape[:2] != (img_h, img_w):
                        raise ValueError(
                            f"pred mask {pred_mask_bool.shape[:2]} does not match image {(img_h, img_w)}"
                        )
                    ys, xs = np.where(pred_mask_bool)
                    if ys.size == 0 or xs.size == 0:
                        return self.safe_sample(idx, resample_depth)
                    msk_pred_bboxes = pkls_data['boxes'][0]
                    bbox = msk_pred_bboxes[[1, 0, 3, 2]]
                    crop_src_mask = pred_mask_bool

                # 先对整幅图增强（不改变几何），再用增强后的掩码确定裁剪窗口
                if self.augmentor is not None:
                    high_rgb_array, crop_src_mask, bbox = self._augment_full_image(
                        high_rgb_array, crop_src_mask, bbox
                    )

                rmin, rmax, cmin, cmax = _square_crop_bounds(bbox, img_h, img_w)
                if (rmax - rmin) != (cmax - cmin):
                    raise RuntimeError(
                        f"square crop failed: {(rmax - rmin, cmax - cmin)} for image {(img_h, img_w)}"
                    )

                crop_mask_bool = _crop_pad(crop_src_mask, rmin, rmax, cmin, cmax, fill=False)
                if crop_mask_bool.sum() == 0:
                    return self.safe_sample(idx, resample_depth)

                depth_12m = depth_array / 65535.0 * 12.0
                crop_depth = _crop_pad(depth_12m, rmin, rmax, cmin, cmax, fill=0)

                # 像素坐标用原图索引。补边区域深度为 0，不会进入有效点。
                cols = np.arange(cmin, cmax, dtype=np.float32)
                rows = np.arange(rmin, rmax, dtype=np.float32)
                grid_x, grid_y = np.meshgrid(cols, rows)
                cam_fx, cam_fy, cam_cx, cam_cy = self.intrinsics
                pts0 = (grid_x - cam_cx) * crop_depth / cam_fx
                pts1 = (grid_y - cam_cy) * crop_depth / cam_fy
                pts2 = crop_depth
                crop_pts = np.stack([pts0, pts1, pts2], axis=-1).astype(np.float32)    # [H_crop, W_crop, 3]
                if self.add_pc_noise:
                    crop_pts = crop_pts + np.clip(0.001 * np.random.randn(crop_pts.shape[0], crop_pts.shape[1],3), -0.005, 0.005)

                # 有效 mask
                valid_mask = np.isfinite(crop_depth) & (crop_depth > 0.01) & (crop_depth < 10.) & (crop_mask_bool > 0)
                valid_pts = crop_pts[valid_mask]

                if valid_pts.shape[0] == 0:
                    return self.safe_sample(idx, resample_depth)
                pick = self._point_sample_indices(valid_pts.shape[0], img_id)
                pts = valid_pts[pick]
            else:
                # === 预裁剪缓存命中：直接读 size×size 小图，解码/裁剪/增强全部变便宜 ===
                if cache_meta is not None:
                    cache_size = int(cache_meta.get('size', self._cache_size))
                    win_path = os.path.join(self._cache_img_dir, f"{img_id}.jpg")
                    rgb_win = cv2.imread(win_path, cv2.IMREAD_COLOR)
                    if rgb_win is None:
                        raise FileNotFoundError(f"cv2.imread failed: {win_path}")
                    rgb_win = cv2.cvtColor(rgb_win, cv2.COLOR_BGR2RGB)
                    if rgb_win.shape[0] != cache_size or rgb_win.shape[1] != cache_size:
                        raise ValueError(
                            f"cache image {win_path} is {rgb_win.shape[:2]}, expected {cache_size}"
                        )

                    # bbox_local 已换算到缓存分辨率；mask 仅供 eval/inference.py 使用，这里按 bbox 生成
                    y1, x1, y2, x2 = [int(round(float(v))) for v in cache_meta['bbox_local']]
                    mask_u8 = np.zeros((cache_size, cache_size), dtype=np.uint8)
                    mask_u8[max(y1, 0):min(max(y2, 1), cache_size),
                            max(x1, 0):min(max(x2, 1), cache_size)] = 1
                    crop_mask_bool = mask_u8 > 0

                    if self.augmentor is not None:
                        rgb_win, crop_mask_bool = self.augmentor(
                            rgb_win, crop_mask_bool, (x1, y1, x2, y2)
                        )

                    high_rgb_array = rgb_win
                    rmin, rmax, cmin, cmax = 0, cache_size, 0, cache_size
                    bbox_norm_override = np.asarray(cache_meta['bbox_norm'], dtype=np.float32)
                else:
                    # SPEED+：无深度图，RGB-only 模型也不需要点云；bbox 取 GT mask 的紧致外框。
                    mask_path = os.path.join(
                        self.datasetpath, self.mask_dirname, f"{img_id}{self.mask_ext}"
                    )
                    gt_mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    if gt_mask_img is None:
                        raise FileNotFoundError(f"cv2.imread failed: {mask_path}")
                    gt_mask_bool = gt_mask_img > 0
                    if gt_mask_bool.shape[:2] != (img_h, img_w):
                        raise ValueError(
                            f"mask {gt_mask_bool.shape[:2]} does not match image {(img_h, img_w)}"
                        )
                    ys, xs = np.where(gt_mask_bool)
                    if ys.size == 0:
                        return self.safe_sample(idx, resample_depth)
                    bbox = (ys.min(), xs.min(), ys.max(), xs.max())

                    rmin, rmax, cmin, cmax = _square_crop_bounds(bbox, img_h, img_w)
                    if (rmax - rmin) != (cmax - cmin):
                        raise RuntimeError(
                            f"square crop failed: {(rmax - rmin, cmax - cmin)} for image {(img_h, img_w)}"
                        )

                    if self.aug_on_crop and self.augmentor is not None:
                        # === 先裁出方形窗口，再在窗口上增强 ===
                        # 增强像素量从 1920x1200 降到 ~600x600（≈1/10），输出几何完全一致。
                        win = _crop_window(high_rgb_array, rmin, rmax, cmin, cmax)
                        crop_mask_bool = _crop_pad(gt_mask_bool, rmin, rmax, cmin, cmax, fill=False)
                        if crop_mask_bool.sum() == 0:
                            return self.safe_sample(idx, resample_depth)

                        y1, x1, y2, x2 = bbox
                        # bbox_local = (y1 - rmin, x1 - cmin, y2 - rmin, x2 - cmin)
                        bbox_local = (x1 - cmin, y1 - rmin, x2 - cmin, y2 - rmin)
                        win, crop_mask_bool = self.augmentor(win, crop_mask_bool, bbox_local)

                        high_rgb_array = win
                        bbox_norm_override = np.array(
                            [
                                (cmin + cmax) * 0.5 / img_w,
                                (rmin + rmax) * 0.5 / img_h,
                                (cmax - cmin) / img_w,
                                (rmax - rmin) / img_h,
                            ],
                            dtype=np.float32,
                        )
                        rmin, rmax, cmin, cmax = 0, win.shape[0], 0, win.shape[1]
                    else:
                        # 旧路径：先对整幅图增强，再按（增强后的）掩码裁目标区域
                        if self.augmentor is not None:
                            high_rgb_array, gt_mask_bool, bbox = self._augment_full_image(
                                high_rgb_array, gt_mask_bool, bbox
                            )
                        crop_mask_bool = _crop_pad(gt_mask_bool, rmin, rmax, cmin, cmax, fill=False)
                        if crop_mask_bool.sum() == 0:
                            return self.safe_sample(idx, resample_depth)

            high_rgb_cropped = _crop_window(high_rgb_array, rmin, rmax, cmin, cmax, fill=0)
            high_rgb_resized = cv2.resize(high_rgb_cropped, (self.imgs_size, self.imgs_size), interpolation=cv2.INTER_LINEAR)

            # 掩码同样按裁剪窗口裁出并缩放到网络输入尺寸（最近邻，保持 0/1）
            mask_resized = cv2.resize(
                crop_mask_bool.astype(np.uint8), (self.imgs_size, self.imgs_size),
                interpolation=cv2.INTER_NEAREST,
            )
       
            if self.add_img_noise:
                high_rgb_resized = add_gaussian_noise(high_rgb_resized.astype(np.float32))
                high_rgb_resized = np.clip(high_rgb_resized, 0, 255).astype(np.uint8)

            # HWC uint8 [0,255] -> CHW contiguous float32
            #   pm1      : [-1,1]（scratch backbone）
            #   imagenet : (x/255 - mean) / std，与 ResNet 预训练权重配套
            high_rgb = torch.from_numpy(np.ascontiguousarray(high_rgb_resized.transpose(2, 0, 1)))
            high_rgb = high_rgb.float().div_(255.0)
            if self.img_norm == 'imagenet':
                high_rgb = (high_rgb - self._img_mean) / self._img_std
            else:
                high_rgb = high_rgb.mul_(2.0).sub_(1.0)

            if bbox_norm_override is not None:
                bbox_norm = bbox_norm_override
            else:
                cx = (cmin + cmax) * 0.5 / img_w
                cy = (rmin + rmax) * 0.5 / img_h
                bw = (cmax - cmin) / img_w
                bh = (rmax - rmin) / img_h
                bbox_norm = np.array([cx, cy, bw, bh], dtype=np.float32)

            ret_dict = {
                'img_id': sample['img'],
                'high_rgb': high_rgb,
                'bbox_norm': torch.as_tensor(bbox_norm, dtype=torch.float32),
                's': torch.as_tensor(self.size, dtype=torch.float32),
                't': torch.as_tensor(trans, dtype=torch.float32),
                'r': torch.as_tensor(rot, dtype=torch.float32).reshape(3, 3),
                'rgb_path': high_rgb_path,
                'mask': torch.from_numpy(mask_resized.astype(np.float32)),
            }
            if self.keypoints_3d is not None:
                ret_dict['kps'] = torch.as_tensor(self.keypoints_3d, dtype=torch.float32)

            return ret_dict

        except Exception as e:
            logger.warning("Failed to process img %s (idx=%s): %s", img_id, idx, e)
            return self.safe_sample(idx, resample_depth)


def build_dataloader(cfg, phase, worker_init=None, gen=None):
    assert phase in ['train', 'validation', 'test']

    if phase == 'train':
        dataset = SateDataset(
            cfg, phase,
            add_img_noise=cfg.aug.add_img_noise,
            add_pc_noise=cfg.aug.add_pc_noise
        )
        batch_size = cfg.train.batch_size
        shuffle = True
        num_workers = cfg.train.num_workers
        drop_last = True
    else:
        dataset = SateDataset(
            cfg, phase,
            add_img_noise=False,
            add_pc_noise=False
        )
        batch_size = cfg.test.batch_size
        shuffle = False
        num_workers = cfg.test.num_workers
        drop_last = False

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        worker_init_fn=worker_init,
        generator=gen
    )
    return dataloader
