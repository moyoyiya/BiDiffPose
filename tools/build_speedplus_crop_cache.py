"""预裁剪 SPEED+ 图像缓存，加速 dataset 读取。

做三件事（一次性离线完成，训练时 `dataset_speedplus_aug_norm.py` 会自动命中）：

1. 读 GT mask 求目标紧致外框；
2. 用与 dataset 完全相同的 `_square_crop_bounds` 算方形窗口，裁出来 resize 到 --size；
3. 把 `bbox_norm` / `bbox_local`（缓存分辨率下的像素框）写进 meta.json。

缓存目录约定（dataset 的 `_resolve_crop_cache` 就是按这个找的）::

    data/speedplus/cache/{subset}/{phase}/meta.json
    data/speedplus/cache/{subset}/{phase}/images/{img_id}.jpg

用法::

    # 全量（约 55k 张，写 ~5 GB，机械盘上 15-30 分钟）
    python3 tools/build_speedplus_crop_cache.py --size 512 --workers 12

    # 先在小样本上验证
    python3 tools/build_speedplus_crop_cache.py --subsets lightbox --phases test --limit 300

    # 数据集根目录 / 输出目录不同
    python3 tools/build_speedplus_crop_cache.py --root data/speedplus --out data/speedplus/cache
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dataset.dataset_speedplus import _crop_pad, _square_crop_bounds  # noqa: E402


def _list_phases(root, subset):
    label_dir = os.path.join(root, 'labels_for_bdp', subset)
    if not os.path.isdir(label_dir):
        return []
    phases = []
    for name in sorted(os.listdir(label_dir)):
        if name.endswith('.json'):
            phases.append(os.path.splitext(name)[0])
    return phases


def _process_one(job):
    img_id, rgb_path, mask_path, out_path, size, quality = job
    bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return img_id, None, 'rgb_missing'
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return img_id, None, 'mask_missing'
    if mask.shape[:2] != bgr.shape[:2]:
        return img_id, None, 'shape_mismatch'

    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return img_id, None, 'empty_mask'

    h, w = bgr.shape[:2]
    bbox = (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()))
    rmin, rmax, cmin, cmax = _square_crop_bounds(bbox, h, w)
    side = rmax - rmin
    if side != (cmax - cmin):
        return img_id, None, 'non_square'

    win = _crop_pad(bgr, rmin, rmax, cmin, cmax, fill=0)
    win = cv2.resize(win, (size, size), interpolation=cv2.INTER_LINEAR)
    if not cv2.imwrite(out_path, win, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]):
        return img_id, None, 'write_failed'

    y1, x1, y2, x2 = bbox
    scale = size / float(side)
    meta = {
        # 原图坐标系下的归一化框，供 bbox_norm 条件使用（与在线路径完全一致）
        'bbox_norm': [
            (cmin + cmax) * 0.5 / w,
            (rmin + rmax) * 0.5 / h,
            (cmax - cmin) / w,
            (rmax - rmin) / h,
        ],
        # 缓存图坐标系下的像素框，供增强（CoarseDropout / SunFlare）使用
        'bbox_local': [
            (y1 - rmin) * scale,
            (x1 - cmin) * scale,
            (y2 - rmin) * scale,
            (x2 - cmin) * scale,
        ],
        'win': [int(rmin), int(rmax), int(cmin), int(cmax)],
        'size': int(size),
    }
    return img_id, meta, None


def build(root, out, subset, phase, size, quality, workers, limit, overwrite):
    labels_path = os.path.join(root, 'labels_for_bdp', subset, f'{phase}.json')
    with open(labels_path, 'r') as f:
        samples = json.load(f)
    if limit:
        samples = samples[:limit]
    img_ids = [s['img'] for s in samples]

    out_dir = os.path.join(out, subset, phase)
    img_dir = os.path.join(out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, 'meta.json')

    meta = {}
    if os.path.isfile(meta_path) and not overwrite:
        with open(meta_path, 'r') as f:
            meta = json.load(f)

    jobs = []
    for img_id in img_ids:
        out_path = os.path.join(img_dir, f'{img_id}.jpg')
        if not overwrite and img_id in meta and os.path.isfile(out_path):
            continue
        jobs.append((
            img_id,
            os.path.join(root, subset, 'images', f'{img_id}.jpg'),
            os.path.join(root, subset, 'masks', f'{img_id}.jpg'),
            out_path,
            size,
            quality,
        ))

    print(f'[cache] {subset}/{phase}: labels={len(img_ids)}, 已完成={len(meta)}, 待处理={len(jobs)}')
    if not jobs:
        with open(meta_path, 'w') as f:
            json.dump(meta, f)
        return len(meta), 0

    t0 = time.perf_counter()
    failed = {}
    done = 0
    with Pool(processes=workers) as pool:
        for img_id, item, err in pool.imap_unordered(_process_one, jobs, chunksize=16):
            if item is None:
                failed[err] = failed.get(err, 0) + 1
            else:
                meta[img_id] = item
            done += 1
            if done % 2000 == 0:
                rate = done / (time.perf_counter() - t0)
                print(f'[cache] {subset}/{phase}: {done}/{len(jobs)}  {rate:.0f} img/s')

    with open(meta_path, 'w') as f:
        json.dump(meta, f)
    dt = time.perf_counter() - t0
    print(f'[cache] {subset}/{phase}: 完成 {len(meta)} 条, 用时 {dt/60:.1f} min, 失败 {failed or "无"}')
    print(f'[cache]   -> {out_dir}')
    return len(meta), len(failed) and sum(failed.values())


def main():
    ap = argparse.ArgumentParser(description='Build pre-cropped SPEED+ cache for fast dataloading.')
    ap.add_argument('--root', default='data/speedplus', help='SPEED+ 数据集根目录')
    ap.add_argument('--out', default=None, help='缓存根目录（默认 {root}/cache）')
    ap.add_argument('--size', type=int, default=512, help='缓存图边长（最终会 resize 到 dataset.image_size）')
    ap.add_argument('--quality', type=int, default=92, help='JPEG 质量')
    ap.add_argument('--workers', type=int, default=12, help='并行进程数')
    ap.add_argument('--subsets', nargs='+', default=['synthetic', 'lightbox', 'sunlamp'])
    ap.add_argument('--phases', nargs='+', default=None, help='默认自动发现 labels_for_bdp/{subset}/*.json')
    ap.add_argument('--limit', type=int, default=0, help='每个 subset/phase 只处理前 N 张（调试用）')
    ap.add_argument('--overwrite', action='store_true', help='重算已有缓存')
    args = ap.parse_args()

    out = args.out or os.path.join(args.root, 'cache')
    os.makedirs(out, exist_ok=True)

    total = 0
    for subset in args.subsets:
        phases = args.phases or _list_phases(args.root, subset)
        if not phases:
            print(f'[cache] 跳过 {subset}: 没有找到 labels')
            continue
        for phase in phases:
            n, _ = build(args.root, out, subset, phase, args.size, args.quality,
                         args.workers, args.limit, args.overwrite)
            total += n
    print(f'[cache] 全部完成，共 {total} 张 -> {out}')
    print('[cache] 训练时 dataset 会自动检测该目录（cfg.dataset.crop_cache 默认 auto）')


if __name__ == '__main__':
    main()
