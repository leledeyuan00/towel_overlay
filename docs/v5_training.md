# V5 单条毛巾：是否引入 DINOv2

## 实验

仅使用 `outputs/isaac_v5/dataset`。120 张均为 simulation / pending，权重 0.6，不代表人工真值。沿用 V5 的来源划分：训练 84 张、验证 18 张、测试 18 张，同一物理姿态的两个视角不跨集合。测试集只有 9 个姿态，其中 5 张图无可评角点。3 个种子复用同一划分，不是 3 个独立测试集。实拍 6 张仅用于观察迁移，没有定量评分。

两组均从 ImageNet 的 ResNet18 初始化，使用相同 U-Net 解码器。实验组额外冻结 DINOv2-S/14，去掉 CLS，将 32×32 个图块特征经零初始化 1×1 卷积投影至 256 通道，双线性缩放后与步长 16 的特征相加。只比较这种融合方式，不代表直接用 DINO 做编码器或微调 DINO 的结果。

输入为 448×448 RGB，同种子下初始主干、解码器、打乱顺序、旋转翻转与亮度对比度扰动配对一致。只增强训练集，三通道 sigmoid、加权 BCE + Dice，ignore 和填充对所有通道均无损失。其余参数见 [训练配置](../configs/train_unet.yaml)。AdamW，批大小 6，最多 35 轮，混合精度；按验证损失最小选择权重。FP32 单图推理，阈值 0.5，640×640 原分辨率统计像素 F1。按面积至少 4 像素的连通域统计角点，按图像对角线 5% 距离作一对一匹配。

## 实际结果

| 种子 | 模型 | 最佳轮 | 外边 F1 | 内边 F1 | 角点 F1 | 无角误报图 | 角点漏检 / 多检 | 中位耗时 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 基线 | 33 | .8624 | .7683 | .7123 | 4/5 | 2 / 20 | 5.65 |
| 42 | 加 DINO | 35 | .8572 | .7750 | .7461 | 2/5 | 3 / 7 | 9.81 |
| 43 | 基线 | 34 | .8587 | .7711 | .7589 | 3/5 | 2 / 6 | 6.09 |
| 43 | 加 DINO | 34 | .8775 | .7948 | .7690 | 4/5 | 2 / 13 | 10.08 |
| 44 | 基线 | 34 | .8381 | .7541 | .7504 | 1/5 | 4 / 2 | 6.07 |
| 44 | 加 DINO | 35 | .8533 | .7592 | .6152 | 5/5 | 2 / 29 | 10.30 |

[三次汇总](../runs/compare_v7/summary.json)。每次耗时为预热后的中位数，含输入处理、传输、输出恢复和二值化，不含读盘。两组验证损失最低的均为种子 43：[测试样例](../runs/compare_v7/43/test.jpg)、[实拍样例](../runs/compare_v7/43/real.jpg)、[基线权重](../runs/compare_v7/43/resnet/best.pt)、[融合权重](../runs/compare_v7/43/dino/best.pt)。注意 [种子 44](../runs/compare_v7/44/test.jpg) 的角点波动；均值不能解释为显著性结论。

现阶段保留基线。白底实拍中存在桌面痕迹、画面上下边缘误报和大面积漏边。应先人工审核真实留出集，覆盖白底、无角和堆叠，在独立验证集上校准角点阈值，再评估融合是否值得。

## 复现

Ubuntu 24.04.5，RTX 4090，Python 3.11，PyTorch 2.7.0+cu126、torchvision 0.22.0+cu126、timm 1.0.22。主环境的 PyTorch 只有 CPU；本机复用已有独立解释器，不启动仿真软件。使用 timm 和 safetensors 的额外依赖放在 `.cache/dino/deps`。本机已缓存：

- [ResNet18](https://download.pytorch.org/models/resnet18-f37072fd.pth) 放在 `.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`，SHA256 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。
- [DINOv2-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/tree/4610ca143709d58a633b6397a74412c2c3842454) 的 `model.safetensors` 放在 `.cache/dino/model.safetensors`，SHA256 为 `04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081`。

项目根目录执行。首次训练默认写入 `runs/compare_v7/{42,43,44}`，再次训练须加 `--out 新目录`。各模型的 `best.pt` 含推理所需的全部权重，使用项目 Predictor 读取；融合模型需 timm。只重评时用第二条命令。GPU 求解、训练和推理计时会有波动。

```bash
env PYTHONPATH=.cache/dino/deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .cache/isaac51/bin/python -u -m docs.compare_v5
env PYTHONPATH=.cache/dino/deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .cache/isaac51/bin/python -u -m docs.compare_v5 --evaluate-only
env PYTHONPATH=.cache/dino/deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .cache/isaac51/bin/python -m unittest tests.test_compare_v5 tests.test_feature_eval tests.test_feature_gallery
```
