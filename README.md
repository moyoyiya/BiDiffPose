<div align="center">

# BiDiffPose: Bidirectional Feature Interaction Guided Decoupled Diffusion for Satellite Pose Estimation under Degraded Observation

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

</div>

This is the PyTorch implementation of the paper **BiDiffPose** for satellite 6D pose estimation under degraded observation.
Given a single observation, the model learns the pose distribution with DDPM and infers the translation $t$ and rotation $R$ with DDIM sampling plus medoid ensembling.

<p align="center">
  <img src="assets/BiDiffPose.png" alt="Architecture of BiDiffPose" width="95%">
</p>

Two complete pipelines are provided:

| Pipeline | Train / Test entry | Dataset | Conditioning | Model definition |
| --- | --- | --- | --- | --- |
| Multimodal | `train.py` / `test.py` | BitDSSD | RGB + point cloud | `BiDiffPose/diffusion.py` |
| RGB-only | `train_on_speedplus.py` / `test_on_speedplus.py` | SPEED+ | RGB (+ bbox) | `BiDiffPose/diffusion_rgb.py` |

- **Decoupled diffusion**: translation and rotation own separate diffusion processes and decoders (`TransEncoder/TransDecoder`, `RotEncoder/RotDecoder`).
- **Bidirectional feature interaction (BFI)**: `FCAM` / `FSAM` exchange information between the image and geometric conditions (`BiDiffPose/attention.py`, `module.py`).
- **Inference strategy**: DDIM sampling `K` times, medoid for rotation and inlier mean for translation (`--test.ens`, default 5).


## Installation

**1. Clone the repository**
```
git clone https://github.com/moyoyiya/BiDiffPose.git
cd BiDiffPose
```

**2. Create a Conda environment**
```
conda create -n bidiffpose python=3.9 -y
conda activate bidiffpose
```

**3. Install dependencies**
```
# Please make sure the PyTorch build matches your CUDA driver.
# Verified with torch 2.8.0 + CUDA 12.8; any torch >= 2.3 works (see requirements.txt).
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

If your driver supports another CUDA version, replace `cu128` with `cu121` / `cu118` (or `cpu` for CPU-only builds).

The verified environment is:

| Component | Version |
| --- | --- |
| Python | 3.9.0 |
| CUDA / driver | 12.8 / 570.211.01 (RTX 3090 Ti) |
| torch / torchvision | 2.8.0+cu128 / 0.23.0+cu128 |
| numpy / scipy | 2.0.2 / 1.13.1 |
| opencv-python / open3d | 4.12.0.88 / 0.19.0 |
| diffusers / timm | 0.36.0 / 1.0.22 |
| tensorboard / yacs / tqdm | 2.21.0 / 0.1.8 / 4.67.1 |

> Do not install `opencv-python` and `opencv-python-headless` together: both provide the `cv2` module and the later one silently shadows the former.
>
> On Linux, `open3d` / `cv2` need a few system libraries: `sudo apt install -y libgl1 libgomp1 libx11-6`.


## Dataset

### BitDSSD — multimodal pipeline

The BitDSSD is a degraded space satellite pose dataset, which contains 50,000 samples including degraded RGB-D images, masks, and 6D pose annotations, with satellite distances ranging from 0.5 m to 10 m.

> **Coming soon.** The download links for the BitDSSD dataset, its validation / test segmentation results, and the Mask R-CNN model used to produce them will be released here.

Unzip and organize the files under `data/` (`cfg.dataset.dataset_root=data`, `cfg.dataset.dataset_name=BitDSSD`):

```
BiDiffPose/
└── data/
    └── BitDSSD/
        ├── synthetic/                       # subset = synthetic
        │   ├── cam_K_640x480.json           # camera intrinsics
        │   ├── models/sate_3D_bbox_Zup_8vertex.json
        │   ├── normal_composite/*.png       # RGB
        │   ├── degraded_depth/*.png         # 16-bit depth (used when depth_type=degraded)
        │   ├── mask/*.png                   # foreground mask
        │   ├── pkls/*.pkl                   # segmentation results of val / test set
        │   ├── train.json / validation.json / test.json
        │   └── preprocess_v3/               # optional offline npy cache
        └── real/                            # subset = real
            ├── cam_K_640x480.json
            ├── models/sate_3D_bbox_Zup_8vertex.json
            ├── normal_composite/  depth/  mask/
            ├── validation.json / test.json
            └── preprocess_v3/
```

Each label JSON is a list of entries with `img`, `t` and `r` (3x3 rotation matrix). The `real` subset falls back to online reading when no offline cache is available.

Optional: build the offline npy cache to speed up data loading

```bash
python tools/preprocess_dataset.py \
    --dataset_root data --dataset_name BitDSSD \
    --subset synthetic --depth_type degraded \
    --phases train validation test --workers 16
```

### SPEED+ — RGB-only pipeline

Download SPEED+ from the [Kelvins pose estimation challenge](https://kelvins.esa.int/pose-estimation-2021/data/) and organize it as follows:

```
data/speedplus/
├── camera.json
├── images/*.jpg                     # synthetic images
├── masks/*.jpg                      # foreground masks
├── labels_for_bdp/
│   ├── synthetic/{train,validation}.json
│   ├── lightbox/test.json
│   └── sunlamp/test.json
└── cache/                           # optional pre-cropped cache
```

Labels follow the satev7 style (`img` / `t` / `r` / `q`). When `synthetic` has no `test.json`, `validation.json` is used instead; `lightbox` / `sunlamp` are scored with the SPNv2 thresholds.

Optional: build the pre-cropped cache (size 512)

```bash
python tools/build_speedplus_crop_cache.py --root data/speedplus --size 512 --workers 12
```


## Pretrained Weights

The BiDiffPose checkpoints trained on BitDSSD and SPEED+ are released on Google Drive:

| Pipeline | Dataset | Checkpoint | Size | Download |
| --- | --- | --- | --- | --- |
| RGB-D | BitDSSD (synthetic) | `bdp_on_bitdssd.pth` | 319 MiB | [Google Drive](https://drive.google.com/file/d/1mCFoWD3wG00Id9SZjgmFNGSec4eteVwg/view?usp=drive_link) |
| RGB-only | SPEED+ (synthetic) | `bdp_on_speedplus.pth` | 415 MiB | [Google Drive](https://drive.google.com/file/d/187Usfb-4O888xXEaI9cDfi2KOvGuVJxi/view?usp=drive_link) |

The Google Drive files are **inference-only** checkpoints: model weights and the EMA shadow weights. `test.py` / `test_on_speedplus.py` only read `ckpt["model"]` (and `ckpt["ema"]` when `cfg.ema.is_ema=true`). Put them under `workingdir/weights/` — any path works, it only has to be passed to `--test_ckpt_pth`:

```
BiDiffPose/
└── workingdir/
    └── weights/
        ├── bdp_on_bitdssd.pth
        └── bdp_on_speedplus.pth
```

The third-party weights below are only needed to build / train the model:

| Weights | Required | Where to put | Notes |
| --- | --- | --- | --- |
| ResNet18 (ImageNet-1k) | automatic | `~/.cache/torch/hub/checkpoints/` | downloaded by `torchvision` on the first build |
| DGCNN (ModelNet40, 1024 points) | `train.py` / `test.py` | `weights/dgcnn/model.1024.t7` | from the official DGCNN repository; when missing, use `DGCNN_Feature(pretrained=False)` for ablation |

The SPEED+ pipeline does not need the DGCNN weights.


## Inference

Download a checkpoint as described in [Pretrained Weights](#pretrained-weights) — a checkpoint from your own training run works the same way — and pass it with `--test_ckpt_pth`:

```bash
# BitDSSD test set
python test.py --gpus 0 --subset synthetic \
    --test_ckpt_pth workingdir/weights/bdp_on_bitdssd.pth

# SPEED+ (synthetic / lightbox / sunlamp in one run)
python test_on_speedplus.py --gpus 0 \
    --test_ckpt_pth workingdir/weights/bdp_on_speedplus.pth
```

Results are written to `workingdir/{exp_name}/test/`:

| Script | Outputs |
| --- | --- |
| `test.py` | `imgs/`, `gt_and_pred.json`, `model_raw_output.json`, `*.yaml`, `*.log` |
| `test_on_speedplus.py` | `{synthetic,lightbox,sunlamp}/`, each with `imgs/`, `gt_and_pred.json`, `mean_performance.txt` |


## Evaluation

Pose accuracy is computed inline while `test.py` / `test_on_speedplus.py` runs: translation and rotation errors are logged, and the per-sample predictions are written to `gt_and_pred.json` for further analysis. For SPEED+, the per-subset summary is stored in `mean_performance.txt`.

Provide the checkpoint through `--test_ckpt_pth` and run the inference commands above; the metrics printed to the log are the final scores.


## Training

```bash
# BitDSSD (RGB + point cloud)
python train.py --gpus 0

# SPEED+ (RGB)
python train_on_speedplus.py --gpus 0 
```

Resume from a checkpoint:

```bash
python train.py --gpus 0 \
    --train_ckpt_pth workingdir/<exp>/train/<timestamp>/ckpts/epoch50.pth
```

> Resuming needs the full training state (`optimizer` / `scheduler` / `scaler` / `epoch`) that `train.py` writes during training; when it is missing, the run continues from the weights but restarts the optimizer and LR schedule. The published checkpoints are inference-only, so use them as an initialization for fine-tuning rather than as a resume target.


## Citation

The paper associated with this project is currently under review. The citation information will be updated upon publication.

If you find this work useful in your research, please consider citing it in the future. A BibTeX entry will be provided here once the paper is accepted.


## Acknowledgements

This repository is inspired by and builds upon several excellent open-source projects:

- [SecondPose](https://github.com/NOrangeeroli/SecondPose.git)
- [VI-Net](https://github.com/JiehongLin/VI-Net.git)
- [Diff9D](https://github.com/CNJianLiu/Diff9D.git)

We sincerely thank the authors and the open-source community for their valuable contributions.


## License

This project is released under the MIT License.


