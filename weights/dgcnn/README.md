# DGCNN 预训练权重

`train.py` / `test.py`（多模态流水线）默认使用 ModelNet40 预训练的 DGCNN 点云编码器。
把权重放在本目录下：

```
weights/dgcnn/model.1024.t7
```

权重来自 DGCNN 官方仓库（`pytorch/pretrained/model.1024.t7`，1024 点 / k=20）。

如需自动下载，可在代码中构造 `DGCNN_Feature(..., download=True)`；
只做对照实验时也可以用 `DGCNN_Feature(pretrained=False)` 随机初始化。

查找顺序见 `BiDiffPose/dgcnn_feature_pretrained.py` 中的 `DEFAULT_WEIGHT_PATHS`。
