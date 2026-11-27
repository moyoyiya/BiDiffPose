import random
import numpy as np

def add_photometric_jitter(image, p=0.5, brightness=(0.80, 1.25),
                           contrast=(0.85, 1.20), gamma=(0.80, 1.25)):
    """训练集光度扰动：亮度 × 对比度 × gamma，三项都是单调变换且把 0 映射到 0。

    用途：模拟跨序列的太阳入射角、曝光与成像响应曲线差异。对 SwissCube 这类
    “深空背景 + 暗机体 + 高光帆板”的多量程数据，光度扰动比加性噪声安全得多：
    不会抬高黑背景、也不会把暗面轮廓翻转掉。

    顺序：先亮度（乘性，模拟曝光/入射角）→ 再对比度（围绕图像自身中位数缩放，
    深空图像中位≈0 时退化为乘性拉伸，背景保持为黑）→ 最后 gamma。

    Args:
        image: HWC RGB，uint8 或 float，值域 [0,255]。
        p: 施加扰动的概率，否则原样返回（训练集，测试/验证不加）。
        brightness: 亮度乘性系数范围。
        contrast: 对比度系数范围。
        gamma: gamma 指数范围（>0）。

    Returns:
        float32 HWC RGB，值域 [0,255]（未 clip，由调用方统一 clip 转 uint8）。
    """
    img = image.astype(np.float32)
    if random.random() > p:
        return img

    # 1) 亮度：乘性，0 仍为 0
    img *= random.uniform(*brightness)

    # 2) 对比度：围绕图像自身中位数缩放；用下采样估计中位数，快且足够稳
    pivot = float(np.median(img[::4, ::4]))
    img = (img - pivot) * random.uniform(*contrast) + pivot

    # 3) gamma：在 [0,1] 归一化空间做幂变换
    img = np.clip(img, 0.0, 255.0) / 255.0
    img = np.power(img, random.uniform(*gamma)) * 255.0
    return img.astype(np.float32)


def add_gaussian_noise(image, mean=0, std_min=2, std_max=8, p=0.5):
    """训练集图像噪声。以概率 1-p 保持原图，否则标准差在 [std_min, std_max] 内均匀抽取。

    测试集不加噪声，因此训练时约一半样本保持干净。σ=2–8 对应满幅度的约 1%–3%，
    黑背景被截断后只抬高几个灰度，帆板等细结构仍然可见。
    """
    if random.random() > p:
        return image
    std = np.random.uniform(std_min, std_max)
    h, w, _ = image.shape
    if random.random() < 0.5:
        noise = np.random.normal(mean, std, (h, w, 1)).astype(np.float32)
        noise = np.repeat(noise, 3, axis=2)
    else:
        noise = np.random.normal(mean, std, (h, w, 3)).astype(np.float32)

    noisy_image = image.astype(np.float32) + noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

def get_bbox_improved(bbox, height=512, width=512):
    """Compute square crop window centered at the object, clipped to image bounds."""
    y1, x1, y2, x2 = [int(round(v)) for v in bbox]

    # Compute the window size as the next multiple of 40
    # +1是为了使窗口大于目标尺寸，保留余量
    window_size = (max(y2 - y1, x2 - x1) // 40 + 1) * 40
    window_size = min(window_size, 440)

    # Object center
    center_y = (y1 + y2) // 2
    center_x = (x1 + x2) // 2

    # Compute min/max bounds
    rmin = center_y - window_size // 2
    rmax = center_y + window_size // 2
    cmin = center_x - window_size // 2
    cmax = center_x + window_size // 2

    # Shift if out of bounds
    if rmin < 0:
        shift = -rmin
        rmin += shift
        rmax += shift
    if cmin < 0:
        shift = -cmin
        cmin += shift
        cmax += shift
    if rmax > height:
        shift = rmax - height
        rmax -= shift
        rmin -= shift
    if cmax > width:
        shift = cmax - width
        cmax -= shift
        cmin -= shift

    # Clip again to be safe
    rmin = max(0, rmin)
    rmax = min(height, rmax)
    cmin = max(0, cmin)
    cmax = min(width, cmax)

    return rmin, rmax, cmin, cmax
