"""Build the npy cache read by NPYSateDataset.

The training loader memory-maps fixed-size RGB crops and then gathers a short
slice of points, so the cache stays in that layout instead of a compressed
container. HDF5, zarr, and per-image archives would add a decode on every
sample. One npz per image would also turn training into a small-file walk.

    {root}/{name}/{subset}/npy/{phase}_{depth_dir}/
        meta.json            recipe, shard index, checksums, resume cursor
        ids.npy              (N,)    image ids, split order, skips removed
        t.npy                (N, 3)  float32 meters
        r.npy                (N, 9)  float32 row-major rotation
        bbox.npy             (N, 4)  float32 cx, cy, bw, bh
        rgb_XXXX.npy         (n, H, W, 3) uint8
        pts_XXXX.npy         (P, 3)  float32, concatenated in sample order
        ptr_XXXX.npy         (n + 1,) int64 CSR offsets into that point shard
        lab_XXXX.npz         ids, t, r, bbox for the shard; resume and checks

Every shard is written with os.replace and recorded in meta.json only after
its four files exist. A rerun with the same recipe continues at next_index.
Worker count is not part of the recipe: imap keeps split order, and a point
pool (pool_size > 0) is drawn from md5(img_id) only.

Noise and the 1024-point training draw stay in the dataloader. A cache whose
version is not 3 is left in place unless --overwrite is set.

Usage (from the repo root):
    python preprocess_dataset.py --phases train validation test --workers 8
    python preprocess_dataset.py --phases train --check
"""

import argparse
import errno
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import re
from datetime import datetime, timezone

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

cv2.setNumThreads(1)

FORMAT_VERSION = 3
# Bump this when the crop, depth, or mask rule below changes.
ALGORITHM_ID = "sate-mask-crop-v1"



GT_MASK_THRESHOLD = 0.5
PRED_MASK_THRESHOLD = 0.4

DEPTH_SCALE_M = 12.0
DEPTH_FULL_COUNT = 65535.0
VALID_DEPTH_MIN_M = 0.01

CROP_SIDE_MULTIPLE = 40

ID_DTYPE = "<U32"
SHARD_FILE = re.compile(r"^(?:rgb|pts|ptr|lab|ids|t|r|bbox)_(\d+)\.(?:npy|npz)$")
LABEL_FILES = ("ids.npy", "t.npy", "r.npy", "bbox.npy")
DATASET_NAMES = ("BitDSSD")

_W = {}


def parse_args():
    parser = argparse.ArgumentParser(description="Build a reproducible npy cache for SateDataset.")
    parser.add_argument("--dataset_root", default="data")

    parser.add_argument("--dataset_name", default="BitDSSD", choices=DATASET_NAMES)
    
    parser.add_argument("--subset", default="synthetic", choices=["synthetic", "real"])
    parser.add_argument("--depth_type", default="ideal", choices=["ideal", "degraded"])

    # cam_K_640x480 | cam_K_512x512
    parser.add_argument("--camera_json", default="cam_K_640x480.json",
                        help="intrinsics json; relative to the subset directory unless it is an absolute path")

    parser.add_argument("--phases", nargs="+", default=["train"],
                        choices=["train", "validation", "test"])

    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--sample_num", type=int, default=1024,
                        help="recorded for the dataloader; points are not subsampled to this")

    parser.add_argument("--pool_size", type=int, default=0,
                        help="valid points stored per sample; 0 keeps every valid point")

    parser.add_argument("--shard_size", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunksize", type=int, default=16)
    parser.add_argument("--limit", type=int, default=-1,
                        help="only the first N usable samples; this changes the recipe")

    parser.add_argument("--out_dir", default="data/BitDSSD/synthetic/preprocess_v3",
                        help="write {out_dir}/{phase}_{depth} instead of the dataset npy directory")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--overwrite", action="store_true",
                       help="delete an existing cache in this directory and rebuild it")
    group.add_argument("--check", action="store_true",
                       help="recompute checksums and compare them to meta.json")
    args = parser.parse_args()
    
    if args.image_size < 1 or args.shard_size < 1 or args.workers < 1 or args.pool_size < 0:
        parser.error("image_size, shard_size and workers must be >= 1, and pool_size >= 0")
    if args.sample_num < 1:
        parser.error("sample_num must be >= 1")
    return args


def die(message):
    raise SystemExit(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(obj):
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_npy(path, array):
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as handle:
            np.save(handle, array)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError:
        if os.path.isfile(tmp):
            os.remove(tmp)
        raise


def atomic_savez(path, **arrays):
    partial = path + ".partial"
    written = partial + ".npz"
    try:
        np.savez(partial, **arrays)
        os.replace(written, path)
    except OSError:
        if os.path.isfile(written):
            os.remove(written)
        raise


def shard_path(cache_dir, kind, index):
    suffix = "npz" if kind == "lab" else "npy"
    return os.path.join(cache_dir, f"{kind}_{index:04d}.{suffix}")


def remove_shard(cache_dir, index):
    for kind in ("rgb", "pts", "ptr", "lab"):
        path = shard_path(cache_dir, kind, index)
        for candidate in (path, path + ".tmp", path + ".partial.npz"):
            if os.path.isfile(candidate):
                os.remove(candidate)


def discard_uncommitted(cache_dir, keep):
    """Delete shard files that meta.json does not list, plus any partial writes."""
    if not os.path.isdir(cache_dir):
        return
    for name in os.listdir(cache_dir):
        path = os.path.join(cache_dir, name)
        if not os.path.isfile(path):
            continue
        if name.endswith(".tmp") or ".partial" in name or name.startswith("done_"):
            os.remove(path)
            continue
        if name in LABEL_FILES:
            os.remove(path)
            continue
        match = SHARD_FILE.match(name)
        if match and int(match.group(1)) not in keep:
            os.remove(path)


def reset_dir(path):
    if not os.path.isdir(path):
        return
    for name in os.listdir(path):
        candidate = os.path.join(path, name)
        if os.path.isfile(candidate) or os.path.islink(candidate):
            os.remove(candidate)
        else:
            die(f"{candidate} is a directory; refusing to delete it")


def depth_dirname(subset, depth_type):
    if subset == "real":
        return "depth"
    if subset == "synthetic" and depth_type == "ideal":
        return "depth"
    if subset == "synthetic" and depth_type == "degraded":
        return "degraded_depth"
    die(f"no depth directory for subset={subset!r} depth_type={depth_type!r}")


def cache_directory(args, phase):
    depth_dir = depth_dirname(args.subset, args.depth_type)
    if args.out_dir:
        return os.path.join(args.out_dir, f"{phase}_{depth_dir}"), depth_dir
    subset_dir = os.path.join(args.dataset_root, args.dataset_name, args.subset)
    return os.path.join(subset_dir, "npy", f"{phase}_{depth_dir}"), depth_dir


def square_crop_bounds(bbox, height, width):
    """Square window around the target. Bounds may lie outside the image.

    Side length is the target long side rounded up to a multiple of 40, so a
    small margin remains. An axis that can hold the window is shifted inside
    the image. An axis shorter than the window stays centered on the target;
    that side is padded instead of clipping a large object.
    """
    y1, x1, y2, x2 = [int(round(float(v))) for v in bbox]
    side = max(y2 - y1, x2 - x1, 1)
    window = (side // CROP_SIDE_MULTIPLE + 1) * CROP_SIDE_MULTIPLE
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


def crop_pad(arr, rmin, rmax, cmin, cmax, fill=0):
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


def norm_bbox(rmin, rmax, cmin, cmax, height, width):
    """cx, cy, bw, bh of the square crop, normalized by the original image size."""
    return np.array([
        (cmin + cmax) * 0.5 / float(width),
        (rmin + rmax) * 0.5 / float(height),
        (cmax - cmin) / float(width),
        (rmax - rmin) / float(height),
    ], dtype=np.float32)


def resolve_crop_mask(phase, gt_mask_bool, pkl_data, img_h, img_w):
    """Mask and its tight box. Train uses the GT mask; other phases use the pkl mask.

    Returns None when the chosen mask is empty. Validation and test do not fall back to the GT mask.
    """
    if phase == "train":
        mask = gt_mask_bool
    else:
        if pkl_data is None:
            raise ValueError(f"phase {phase} needs a pkl predicted mask")
        mask = pkl_data["masks"][0].squeeze(0) > PRED_MASK_THRESHOLD
        if mask.shape[:2] != (img_h, img_w):
            raise ValueError(f"pred mask {mask.shape[:2]} does not match image {(img_h, img_w)}")
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return None
    bbox = (int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max()))
    return mask, bbox


def build_sample(datasetpath, img_id, depth_dir, sample, intrinsics, image_size, phase, pkl_data=None):
    """Crop one sample the same way as SateDataset.

    Checked against ``build_sample`` in dataset_satev9_npy.py and dataset_satev7_npy.py:
    those two copies are the same crop, depth unprojection, and mask rule.
    Train uses the GT mask. Validation and test use the pkl predicted mask.
    Returns rgb uint8 HxWx3, every valid point as Nx3 float32 in raster order,
    bbox (cx, cy, bw, bh), t in meters, and r as 3x3. Returns None when that
    mask has no valid point. Noise and the training point draw are not applied.
    """
    translation = np.asarray(sample["t"], dtype=np.float32) / 1000.0
    rotation = np.asarray(sample["r"], dtype=np.float32).reshape(3, 3)

    rgb_path = os.path.join(datasetpath, "normal_composite", f"{img_id}.png")
    rgb = np.array(Image.open(rgb_path).convert("RGB"))

    depth_path = os.path.join(datasetpath, depth_dir, f"{img_id}.png")
    depth = np.array(Image.open(depth_path))
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"depth must be single-channel, got shape {depth.shape}")
    depth = depth.astype(np.float32)

    mask_path = os.path.join(datasetpath, "mask", f"{img_id}.png")
    gt_mask = np.array(Image.open(mask_path).convert("L")).astype(np.float32) / 255.0 > GT_MASK_THRESHOLD

    img_h, img_w = rgb.shape[:2]
    if depth.shape[:2] != (img_h, img_w) or gt_mask.shape[:2] != (img_h, img_w):
        raise ValueError(
            f"RGB-D-mask are not aligned: rgb={(img_h, img_w)} "
            f"depth={depth.shape[:2]} mask={gt_mask.shape[:2]}"
        )

    resolved = resolve_crop_mask(phase, gt_mask, pkl_data, img_h, img_w)
    if resolved is None:
        return None
    crop_src_mask, bbox = resolved

    rmin, rmax, cmin, cmax = square_crop_bounds(bbox, img_h, img_w)
    if (rmax - rmin) != (cmax - cmin):
        raise RuntimeError(f"square crop failed: {(rmax - rmin, cmax - cmin)} for image {(img_h, img_w)}")

    crop_mask = crop_pad(crop_src_mask, rmin, rmax, cmin, cmax, fill=False)
    if crop_mask.sum() == 0:
        return None

    depth_m = depth / DEPTH_FULL_COUNT * DEPTH_SCALE_M
    crop_depth = crop_pad(depth_m, rmin, rmax, cmin, cmax, fill=0)

    cols = np.arange(cmin, cmax, dtype=np.float32)
    rows = np.arange(rmin, rmax, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(cols, rows)
    cam_fx, cam_fy, cam_cx, cam_cy = intrinsics
    points = np.stack([
        (grid_x - cam_cx) * crop_depth / cam_fx,
        (grid_y - cam_cy) * crop_depth / cam_fy,
        crop_depth,
    ], axis=-1).astype(np.float32)

    valid = (
        np.isfinite(crop_depth)
        & (crop_depth > VALID_DEPTH_MIN_M)
        & (crop_depth <= DEPTH_SCALE_M)
        & (crop_mask > 0)
    )
    valid_pts = points[valid]
    if valid_pts.shape[0] == 0:
        return None

    cropped = crop_pad(rgb, rmin, rmax, cmin, cmax, fill=0)
    resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    return {
        "rgb": resized,
        "pts": valid_pts,
        "bbox": norm_bbox(rmin, rmax, cmin, cmax, img_h, img_w),
        "t": translation,
        "r": rotation,
    }


def camera_json_path(args, datasetpath):
    if os.path.isabs(args.camera_json):
        return args.camera_json
    return os.path.join(datasetpath, args.camera_json)


def load_intrinsics(path):
    with open(path, "r", encoding="utf-8") as handle:
        camera = json.load(handle)
    matrix = camera["cameraMatrix"]
    return [float(matrix[0][0]), float(matrix[1][1]), float(matrix[0][2]), float(matrix[1][2])]


def list_usable_samples(datasetpath, phase, depth_dir):
    list_path = os.path.join(datasetpath, f"{phase}.json")
    with open(list_path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    kept = []
    for sample in raw:
        img_id = sample["img"]
        needed = [
            os.path.join(datasetpath, "normal_composite", f"{img_id}.png"),
            os.path.join(datasetpath, depth_dir, f"{img_id}.png"),
            os.path.join(datasetpath, "mask", f"{img_id}.png"),
        ]
        if phase != "train":
            needed.append(os.path.join(datasetpath, "pkls", f"{img_id}.pkl"))
        if all(os.path.isfile(path) for path in needed):
            kept.append(sample)
    return kept, len(raw) - len(kept)


def crop_window_name(phase):
    return "gt_mask" if phase == "train" else "pred_mask"


def make_recipe(args, phase, depth_dir, intrinsics, samples, phase_json, camera_json):
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(str(sample["img"]).encode("utf-8"))
        digest.update(b"\n")
    return {
        "format": FORMAT_VERSION,
        "algorithm": ALGORITHM_ID,
        "dataset_name": args.dataset_name,
        "subset": args.subset,
        "depth_type": args.depth_type,
        "depth_dir": depth_dir,
        "phase": phase,
        "image_size": args.image_size,
        "pool_size": args.pool_size,
        "shard_size": args.shard_size,
        "limit": args.limit,
        "crop_window": crop_window_name(phase),
        "pred_mask_threshold": None if phase == "train" else PRED_MASK_THRESHOLD,
        "gt_mask_threshold": GT_MASK_THRESHOLD,
        "resize": "cv2.INTER_LINEAR",
        "depth_scale_m": DEPTH_SCALE_M,
        "depth_full_count": DEPTH_FULL_COUNT,
        "valid_depth_m": [VALID_DEPTH_MIN_M, DEPTH_SCALE_M],
        "crop_side_multiple": CROP_SIDE_MULTIPLE,
        "pool_sample": "md5(img_id)[:4] little-endian, choice without replacement, then sort",
        "intrinsics": intrinsics,
        "camera_json": args.camera_json,
        "phase_json_sha256": sha256_file(phase_json),
        "camera_json_sha256": sha256_file(camera_json),
        "sample_ids_sha256": digest.hexdigest(),
        "num_listed": len(samples),
    }


def recipe_diff(stored, current):
    keys = sorted(set(stored) | set(current))
    return [key for key in keys if stored.get(key) != current.get(key)]


def load_meta(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        die(f"{path} cannot be read ({exc}); use --overwrite to rebuild")
    if not isinstance(meta, dict):
        die(f"{path} is not an object; use --overwrite to rebuild")
    return meta


def labels_match(cache_dir, count):
    paths = [os.path.join(cache_dir, name) for name in LABEL_FILES]
    if not all(os.path.isfile(path) for path in paths):
        return False
    try:
        ids = np.load(paths[0])
        translation = np.load(paths[1], mmap_mode="r")
        rotation = np.load(paths[2], mmap_mode="r")
        bbox = np.load(paths[3], mmap_mode="r")
    except (OSError, ValueError):
        return False
    return (
        ids.shape == (count,)
        and translation.shape == (count, 3)
        and rotation.shape == (count, 9)
        and bbox.shape == (count, 4)
    )


def shard_shapes_ok(cache_dir, record, image_size):
    index = int(record["index"])
    count = int(record["count"])
    rgb_path = shard_path(cache_dir, "rgb", index)
    pts_path = shard_path(cache_dir, "pts", index)
    ptr_path = shard_path(cache_dir, "ptr", index)
    lab_path = shard_path(cache_dir, "lab", index)
    if not all(os.path.isfile(path) for path in (rgb_path, pts_path, ptr_path, lab_path)):
        return False
    try:
        rgb = np.load(rgb_path, mmap_mode="r")
        pts = np.load(pts_path, mmap_mode="r")
        ptr = np.load(ptr_path, mmap_mode="r")
        with np.load(lab_path) as lab:
            lab_count = int(lab["ids"].shape[0])
            lab_ok = (
                lab["t"].shape == (lab_count, 3)
                and lab["r"].shape == (lab_count, 9)
                and lab["bbox"].shape == (lab_count, 4)
            )
    except (OSError, ValueError, KeyError):
        return False
    if rgb.shape != (count, image_size, image_size, 3) or rgb.dtype != np.uint8:
        return False
    if ptr.shape != (count + 1,) or int(ptr[0]) != 0 or int(ptr[-1]) != int(pts.shape[0]):
        return False
    if pts.ndim != 2 or pts.shape[1] != 3:
        return False
    if np.any(np.diff(np.asarray(ptr, dtype=np.int64)) < 0):
        return False
    return lab_ok and lab_count == count


def truncate_to(meta, keep):
    """Drop shard records after the first bad one and rewind the resume cursor."""
    kept = meta["shards"][:keep]
    cursor = 0 if not kept else int(kept[-1]["next_index"])
    meta["shards"] = kept
    meta["next_index"] = cursor
    meta["status"] = "building"
    meta["skipped"] = [row for row in meta.get("skipped", []) if int(row["i"]) < cursor]
    meta["failures"] = [row for row in meta.get("failures", []) if int(row["i"]) < cursor]


def file_sha256_or_missing(path):
    if not os.path.isfile(path):
        return None
    return sha256_file(path)


def verify_checksums(cache_dir, meta):
    mismatches = []
    for record in meta["shards"]:
        index = int(record["index"])
        recorded = record.get("sha256", {})
        for kind in ("rgb", "pts", "ptr", "lab"):
            current = file_sha256_or_missing(shard_path(cache_dir, kind, index))
            if current != recorded.get(kind):
                mismatches.append(f"{kind}_{index:04d}")
    return mismatches


def point_stats(cache_dir, shards):
    total = 0
    lowest = None
    highest = 0
    for record in shards:
        ptr = np.load(shard_path(cache_dir, "ptr", int(record["index"])))
        counts = np.diff(ptr.astype(np.int64))
        if counts.size == 0:
            continue
        total += int(counts.sum())
        hi = int(counts.max())
        lo = int(counts.min())
        highest = max(highest, hi)
        lowest = lo if lowest is None else min(lowest, lo)
    return total, lowest, highest


def subsample_pool(pts, pool_size, img_id):
    """Deterministic pool. The seed is the image id, never the worker or the epoch."""
    points = np.ascontiguousarray(pts, dtype=np.float32)
    count = int(points.shape[0])
    if pool_size <= 0 or count <= pool_size:
        return points
    seed = int.from_bytes(hashlib.md5(img_id.encode("utf-8")).digest()[:4], "little")
    picked = np.random.default_rng(seed).choice(count, pool_size, replace=False)
    picked.sort()
    return np.ascontiguousarray(points[picked])


def _init_worker(shared):
    cv2.setNumThreads(1)
    _W.clear()
    _W.update(shared)


def _work(index):
    sample = _W["samples"][index]
    img_id = str(sample["img"])
    phase = _W["phase"]
    pkl_data = None
    if phase != "train":
        pkl_path = os.path.join(_W["datasetpath"], "pkls", f"{img_id}.pkl")
        try:
            with open(pkl_path, "rb") as handle:
                pkl_data = pickle.load(handle)
        except (OSError, pickle.UnpicklingError) as exc:
            return {"index": index, "img": img_id, "error": f"pkl: {exc}"}
    try:
        built = build_sample(
            _W["datasetpath"], img_id, _W["depth_dir"], sample,
            _W["intrinsics"], _W["image_size"], phase, pkl_data,
        )
    except Exception as exc:  # noqa: BLE001 - one sample must not kill the pool
        return {"index": index, "img": img_id, "error": str(exc)}
    if built is None:
        return {"index": index, "img": img_id, "skip": True}
    rgb = np.ascontiguousarray(built["rgb"])
    expected = (_W["image_size"], _W["image_size"], 3)
    if rgb.dtype != np.uint8 or rgb.shape != expected:
        return {"index": index, "img": img_id, "error": f"rgb {rgb.shape} {rgb.dtype}"}
    pts = subsample_pool(built["pts"], _W["pool_size"], img_id)
    if pts.ndim != 2 or pts.shape[1] != 3:
        return {"index": index, "img": img_id, "error": f"pts {pts.shape}"}
    return {
        "index": index,
        "img": img_id,
        "t": np.asarray(built["t"], dtype=np.float32).reshape(3),
        "r": np.asarray(built["r"], dtype=np.float32).reshape(9),
        "rgb": rgb,
        "pts": pts,
        "bbox": np.asarray(built["bbox"], dtype=np.float32).reshape(4),
    }


def blank_meta(recipe, recipe_sha, source, audit):
    return {
        "version": FORMAT_VERSION,
        "status": "building",
        "source": source,
        "recipe": recipe,
        "recipe_sha256": recipe_sha,
        "shards": [],
        "next_index": 0,
        "skipped": [],
        "failures": [],
        "audit": audit,
    }


def public_fields(meta, args):
    """Fields NPYSateDataset reads. sample_num is not part of the recipe."""
    recipe = meta["recipe"]
    count = sum(int(record["count"]) for record in meta["shards"])
    meta.update({
        "version": FORMAT_VERSION,
        "phase": recipe["phase"],
        "depth_dir": recipe["depth_dir"],
        "crop_window": recipe["crop_window"],
        "pred_mask_threshold": recipe["pred_mask_threshold"],
        "image_size": recipe["image_size"],
        "sample_num": args.sample_num,
        "pool_size": recipe["pool_size"],
        "shard_size": recipe["shard_size"],
        "num_samples": count,
        "num_shards": len(meta["shards"]),
        "skipped_no_valid_points": len(meta["skipped"]),
        "failed": len(meta["failures"]),
    })
    return meta


def save_meta(cache_dir, meta, args):
    atomic_json(os.path.join(cache_dir, "meta.json"), public_fields(meta, args))


def seal_shard(cache_dir, meta, args, rows, cursor):
    index = len(meta["shards"])
    rgb = np.stack([row["rgb"] for row in rows])
    pts = np.concatenate([row["pts"] for row in rows], axis=0)
    counts = [int(row["pts"].shape[0]) for row in rows]
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(counts, dtype=np.int64)
    ids = np.asarray([row["img"] for row in rows], dtype=ID_DTYPE)
    translation = np.stack([row["t"] for row in rows]).astype(np.float32, copy=False)
    rotation = np.stack([row["r"] for row in rows]).astype(np.float32, copy=False)
    bbox = np.stack([row["bbox"] for row in rows]).astype(np.float32, copy=False)
    targets = {kind: shard_path(cache_dir, kind, index) for kind in ("rgb", "pts", "ptr", "lab")}
    try:
        atomic_npy(targets["rgb"], rgb)
        atomic_npy(targets["pts"], pts)
        atomic_npy(targets["ptr"], ptr)
        atomic_savez(targets["lab"], ids=ids, t=translation, r=rotation, bbox=bbox)
        hashes = {kind: sha256_file(path) for kind, path in targets.items()}
    except OSError as exc:
        remove_shard(cache_dir, index)
        if exc.errno == errno.ENOSPC:
            print(f"[{meta['recipe']['phase']}] disk full while writing shard {index}. "
                  "Free space and rerun the same command to continue.")
        raise
    meta["shards"].append({
        "index": index,
        "count": len(rows),
        "next_index": cursor,
        "points": int(pts.shape[0]),
        "sha256": hashes,
    })
    meta["next_index"] = cursor
    meta["status"] = "building"
    save_meta(cache_dir, meta, args)


def finalize_labels(cache_dir, meta, args):
    ids, translation, rotation, bbox = [], [], [], []
    for record in meta["shards"]:
        with np.load(shard_path(cache_dir, "lab", int(record["index"]))) as lab:
            if int(lab["ids"].shape[0]) != int(record["count"]):
                die(f"shard {record['index']} label count does not match meta.json")
            ids.append(np.asarray(lab["ids"], dtype=ID_DTYPE))
            translation.append(np.asarray(lab["t"], dtype=np.float32))
            rotation.append(np.asarray(lab["r"], dtype=np.float32))
            bbox.append(np.asarray(lab["bbox"], dtype=np.float32))
    if ids:
        ids = np.concatenate(ids)
        translation = np.concatenate(translation)
        rotation = np.concatenate(rotation)
        bbox = np.concatenate(bbox)
    else:
        ids = np.asarray([], dtype=ID_DTYPE)
        translation = np.zeros((0, 3), dtype=np.float32)
        rotation = np.zeros((0, 9), dtype=np.float32)
        bbox = np.zeros((0, 4), dtype=np.float32)
    atomic_npy(os.path.join(cache_dir, "ids.npy"), ids)
    atomic_npy(os.path.join(cache_dir, "t.npy"), translation)
    atomic_npy(os.path.join(cache_dir, "r.npy"), rotation)
    atomic_npy(os.path.join(cache_dir, "bbox.npy"), bbox)
    meta["status"] = "complete"
    save_meta(cache_dir, meta, args)
    return int(ids.shape[0])


def audit_block():
    return {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder_sha256": sha256_file(os.path.abspath(__file__)),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }


def warn_if_code_changed(meta):
    recorded = meta.get("audit", {}).get("builder_sha256")
    current = sha256_file(os.path.abspath(__file__))
    if recorded and recorded != current:
        print(f"[{meta['recipe']['phase']}] preprocess_dataset.py changed after this cache was built. "
              "Stored samples were kept. Pass --overwrite if the crop or depth code changed.")


def accept_or_resume(args, cache_dir, recipe, recipe_sha, source):
    """Return the manifest to continue, or None when the cache is already done."""
    meta_path = os.path.join(cache_dir, "meta.json")
    if args.overwrite or not os.path.isfile(meta_path):
        if args.overwrite:
            reset_dir(cache_dir)
        os.makedirs(cache_dir, exist_ok=True)
        return blank_meta(recipe, recipe_sha, source, audit_block())

    meta = load_meta(meta_path)
    version = meta.get("version")
    if version != FORMAT_VERSION:
        die(f"{cache_dir} is cache version {version}, this script writes version {FORMAT_VERSION}. "
            "Pass --overwrite to rebuild it.")
    if "recipe" not in meta or sha256_json(meta["recipe"]) != meta.get("recipe_sha256"):
        die(f"{meta_path} recipe does not match its recipe_sha256. Pass --overwrite to rebuild.")
    if meta["recipe_sha256"] != recipe_sha:
        changed = ", ".join(recipe_diff(meta["recipe"], recipe)) or "recipe_sha256"
        die(f"{cache_dir} was built with a different recipe ({changed}). Pass --overwrite to rebuild.")

    if meta.get("status") == "complete" and labels_match(cache_dir, int(meta.get("num_samples", -1))):
        warn_if_code_changed(meta)
        if int(meta.get("sample_num", -1)) != args.sample_num:
            meta["sample_num"] = args.sample_num
            save_meta(cache_dir, meta, args)
            print(f"[{recipe['phase']}] recorded sample_num={args.sample_num}; arrays were not rebuilt")
        else:
            print(f"[{recipe['phase']}] cache ready, {meta['num_samples']} samples, "
                  f"recipe {recipe_sha[:12]}")
        return None

    repaired = False
    for pos, record in enumerate(list(meta.get("shards", []))):
        if int(record["index"]) != pos or not shard_shapes_ok(cache_dir, record, args.image_size):
            print(f"[{recipe['phase']}] shard {pos} is incomplete; rebuilding from there")
            truncate_to(meta, pos)
            repaired = True
            break
    if not repaired and meta.get("status") == "complete":
        print(f"[{recipe['phase']}] labels are missing or the wrong shape; rewriting them")
    meta.setdefault("skipped", [])
    meta.setdefault("failures", [])
    meta.setdefault("audit", audit_block())
    meta["status"] = "building"
    discard_uncommitted(cache_dir, {int(record["index"]) for record in meta["shards"]})
    save_meta(cache_dir, meta, args)
    return meta


def report_done(cache_dir, meta, missing):
    phase = meta["recipe"]["phase"]
    count = int(meta["num_samples"])
    total, lowest, highest = point_stats(cache_dir, meta["shards"])
    mean = 0 if count == 0 else total / count
    image_size = int(meta["image_size"])
    rgb_gb = count * image_size * image_size * 3 / 1e9
    pts_gb = total * 12 / 1e9
    low_txt = "-" if lowest is None else str(lowest)
    shard_word = "shard" if int(meta["num_shards"]) == 1 else "shards"
    print(f"[{phase}] wrote {count} samples in {meta['num_shards']} {shard_word} -> {cache_dir}")
    print(f"[{phase}] crop_window={meta['crop_window']}, dropped_missing={missing}, "
          f"skipped={meta['skipped_no_valid_points']}, failed={meta['failed']}")
    print(f"[{phase}] points/sample min/mean/max = {low_txt}/{mean:.0f}/{highest}")
    print(f"[{phase}] {rgb_gb:.2f} GB rgb, {pts_gb:.2f} GB points, recipe {meta['recipe_sha256'][:12]}")


def check_phase(args, phase):
    datasetpath = os.path.join(args.dataset_root, args.dataset_name, args.subset)
    cache_dir, depth_dir = cache_directory(args, phase)
    meta_path = os.path.join(cache_dir, "meta.json")
    if not os.path.isfile(meta_path):
        die(f"[{phase}] no meta.json in {cache_dir}")
    samples, _missing = list_usable_samples(datasetpath, phase, depth_dir)
    if args.limit > 0:
        samples = samples[:args.limit]
    camera_json = camera_json_path(args, datasetpath)
    if not os.path.isfile(camera_json):
        die(f"[{phase}] missing {camera_json}")
    recipe = make_recipe(
        args, phase, depth_dir, load_intrinsics(camera_json), samples,
        os.path.join(datasetpath, f"{phase}.json"), camera_json,
    )
    meta = load_meta(meta_path)
    if meta.get("version") != FORMAT_VERSION:
        die(f"[{phase}] version {meta.get('version')} is not {FORMAT_VERSION}")
    if sha256_json(meta.get("recipe", {})) != meta.get("recipe_sha256"):
        die(f"[{phase}] recipe_sha256 does not match the stored recipe")
    if meta["recipe_sha256"] != sha256_json(recipe):
        changed = ", ".join(recipe_diff(meta["recipe"], recipe)) or "recipe_sha256"
        die(f"[{phase}] recipe differs from the current inputs ({changed})")
    if meta.get("status") != "complete":
        die(f"[{phase}] cache status is {meta.get('status')}; rerun without --check to finish it")
    for record in meta["shards"]:
        if not shard_shapes_ok(cache_dir, record, args.image_size):
            die(f"[{phase}] shard {record['index']} failed the shape check")
    mismatches = verify_checksums(cache_dir, meta)
    if mismatches:
        die(f"[{phase}] checksum mismatch: {', '.join(mismatches)}")
    count = sum(int(record["count"]) for record in meta["shards"])
    if not labels_match(cache_dir, count) or int(meta.get("num_samples", -1)) != count:
        die(f"[{phase}] label arrays do not match the shards")
    print(f"[{phase}] checked {count} samples, {len(meta['shards'])} shards, recipe {meta['recipe_sha256'][:12]}")


def build_phase(args, phase):
    datasetpath = os.path.join(args.dataset_root, args.dataset_name, args.subset)
    cache_dir, depth_dir = cache_directory(args, phase)
    camera_json = camera_json_path(args, datasetpath)
    phase_json = os.path.join(datasetpath, f"{phase}.json")
    for path in (camera_json, phase_json):
        if not os.path.isfile(path):
            die(f"[{phase}] missing {path}")

    samples, missing = list_usable_samples(datasetpath, phase, depth_dir)
    if args.limit > 0:
        samples = samples[:args.limit]
    if not samples:
        print(f"[{phase}] no usable sample under {datasetpath}; cache was left untouched")
        return

    intrinsics = load_intrinsics(camera_json)
    recipe = make_recipe(args, phase, depth_dir, intrinsics, samples, phase_json, camera_json)
    recipe_sha = sha256_json(recipe)
    meta = accept_or_resume(args, cache_dir, recipe, recipe_sha, datasetpath)
    if meta is None:
        return

    start = int(meta["next_index"])
    if start > len(samples):
        die(f"[{phase}] resume index {start} is past the {len(samples)} listed samples")
    meta["dropped_missing_files"] = missing
    skipped = list(meta["skipped"])
    failures = list(meta["failures"])
    if start < len(samples):
        free = os.statvfs(cache_dir)
        free_gb = free.f_bavail * free.f_frsize / 1e9
        print(f"[{phase}] {len(samples)} samples (dropped {missing} missing files), "
              f"resume {start}, shards {len(meta['shards'])}, pool_size={args.pool_size}, "
              f"workers={args.workers}, free {free_gb:.1f} GB")
        shared = {
            "samples": samples,
            "phase": phase,
            "datasetpath": datasetpath,
            "depth_dir": depth_dir,
            "intrinsics": intrinsics,
            "image_size": args.image_size,
            "pool_size": args.pool_size,
        }
        rows = []
        cursor = start
        context = mp.get_context("fork")
        with context.Pool(args.workers, initializer=_init_worker, initargs=(shared,)) as pool:
            iterator = pool.imap(_work, range(start, len(samples)), chunksize=args.chunksize)
            for item in tqdm(iterator, total=len(samples), initial=start, ncols=110, desc=phase):
                if item["index"] != cursor:
                    die(f"[{phase}] result index {item['index']} arrived at cursor {cursor}")
                cursor += 1
                if item.get("error"):
                    failures.append({"i": item["index"], "img": item["img"], "error": item["error"][:300]})
                    tqdm.write(f"[fail] {item['img']}: {item['error']}")
                    continue
                if item.get("skip"):
                    skipped.append({"i": item["index"], "img": item["img"]})
                    continue
                rows.append(item)
                if len(rows) == args.shard_size:
                    meta["skipped"] = skipped
                    meta["failures"] = failures
                    seal_shard(cache_dir, meta, args, rows, cursor)
                    rows = []
        meta["skipped"] = skipped
        meta["failures"] = failures
        meta["next_index"] = cursor
        if rows:
            seal_shard(cache_dir, meta, args, rows, cursor)
        else:
            save_meta(cache_dir, meta, args)

    written = finalize_labels(cache_dir, meta, args)
    if written == 0:
        print(f"[{phase}] every sample was skipped or failed; wrote an empty cache to {cache_dir}")
    report_done(cache_dir, meta, missing)


def main():
    args = parse_args()
    for phase in args.phases:
        if args.check:
            check_phase(args, phase)
        else:
            build_phase(args, phase)


if __name__ == "__main__":
    main()
