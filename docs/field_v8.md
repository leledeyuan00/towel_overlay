# 现场外观增强与推理耗时

## 数据

六张现场图里五张是暖白桌面，RGB 中位数约为 (190,181,172)，多数为 4:3。V7 误检集中在桌面磨损、边界和补边附近，浅色布面漏边明显。它们用于观察失败和设计增强，不是盲测，也没用它们的像素或伪标签训练。

沿用 [V7](v5_training.md) 的固定 V5 划分。训练的 84 张各扩 12 张，合计 1092 张，仍只有 42 个训练姿态。每组 9 张用实例轮廓离线合成弱对比背景，随机磨损、接缝、投影和色温，3 张保留原背景。另有随机旋转、近景裁切、不同宽高比、光照、噪声、失焦和 JPEG 压缩。几何变换同步应用到标签；补边不计损失。实例图不输入网络。原始 18 张验证及 18 张测试不增强。

[变体样例](../outputs/field_v8/examples.jpg) · [训练衍生清单](../outputs/field_v8/manifest.json)。NPZ 为训练缓存，包含 rgb、labels、valid，按父样本 ID、审核状态和标注摘要校验，来源为待审仿真衍生。若改标需重新划分并用新目录重建。

## 效果

同一 ResNet18 U-Net，ImageNet 初始化，448 输入，混合精度，批大小 14，训练 18 轮。按原始验证损失选权重。相比 V7 训练步数也有变化，不能把全部变化归因于噪声。以下均为原分辨率阈值 0.5 的仿真结果。

| 实验 | 最佳轮 | 外边 F1 | 内边 F1 | 角点 F1 | 角点漏检 / 多检 | 无角误报图 |
|---|---:|---:|---:|---:|---:|---:|
| 42 |16|.8527|.7688|.7723|5 / 1|0/5|
| 43 |17|.8546|.7701|.7132|7 / 2|0/5|
| 44 |14|.8348|.7522|.7101|6 / 3|0/5|
| V8 平均 | |.8474|.7637|.7319|6 / 2|0/5|
| V7 基线平均 | |.8530|.7645|.7405|2.67 / 9.33|2.67/5|

只有 9 个测试姿态。三个种子复用相同图，不是三个独立测试集。[实拍](../runs/field_v8/real.jpg) 和 [测试](../runs/field_v8/test.jpg) 固定比较种子 43。实拍桌面和边框误报肉眼减少，但白底仍漏掉部分边带和角，尤其是真实多条毛巾相互遮挡时。不能据此声称现场精度已提升。未替换默认权重。

## 延迟

RTX 4090，PyTorch 2.7.0+cu126，batch 1，448×448 模型，预热 30 次，循环 200 次，每次前后同步 GPU。输入是已解码 RGB，输出为原分辨率三张概率图，无阈值或抓取后处理。非实时相机采集，不含排队、其他模型、冷启动、磁盘或显示。各段独立测量，不能将分位数直接相加。

| 中位数 / P95，毫秒 | [640×640 仿真 18 张](../runs/field_v8/bench_640.json) | [1440×1080 实拍 4 张](../runs/field_v8/bench_1440.json) |
|---|---:|---:|
| 原 FP32 CPU 输入输出 |5.26 / 5.61|5.61 / 5.68|
| 原 CPU 预处理 |2.66 / 2.99|3.09 / 3.21|
| 原前向 |1.58 / 1.58|1.49 / 1.58|
| 快速 CPU 输入输出 |1.69 / 1.71|2.87 / 2.89|
| 快速 GPU 输入输出 |1.20 / 1.20|1.32 / 1.32|
| 快速纯前向 |1.05 / 1.05|1.05 / 1.06|

固定尺寸、FP16、channels-last、CUDA Graph 重放。640 方图快慢两路径阈值掩膜 IoU 分别 0.9982、0.9981、0.9963；1440 实拍为 0.9969、0.9959、角点两边都没预测故无定义。这里比较数值一致性，不是对真值的准确率。原 Predictor 仍可用。

```python
from towel_features.fast_inference import FastPredictor

predictor = FastPredictor("runs/field_v8/43/resnet/best.pt", (1080, 1440))
# gpu_rgb: CUDA HWC uint8 in RGB order; output: CUDA CHW float32.
maps = predictor.predict_cuda(gpu_rgb)
# For CPU arrays instead: predictor.predict(cpu_rgb)
```

每种分辨率、每条 CUDA 流创建独立实例，初始化一次，帧间复用。下游若也在 GPU 上，避免把概率图先转到 CPU 再传回 GPU。

## 复现

环境沿用 V7。项目根目录执行，生成和训练需空的新目录；重跑用 `--cache`、`--out` 指定新位置，后续脚本同步调整路径。

```bash
export PYTHONPATH=.cache/dino/deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py=.cache/isaac51/bin/python
$py -u -m docs.field_train --generate
$py -u -m docs.field_train --seeds 43 42 44
.venv/bin/python -m docs.field_gallery
$py -u -m docs.benchmark_rgb --checkpoint runs/field_v8/43/resnet/best.pt --output runs/field_v8/bench_640.json --frames 18
$py -u -m docs.benchmark_rgb --checkpoint runs/field_v8/43/resnet/best.pt --output runs/field_v8/bench_1440.json --root datasets --real-hw 1080 1440
$py -m unittest tests.test_field tests.test_fast_inference tests.test_field_gallery -v
```
