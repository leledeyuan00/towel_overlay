# V9 预标候选与实拍复核

[六张实拍，按 GUI 预标](../runs/prelabel_v9/gui/real.jpg) · [仿真对照](../runs/prelabel_v9/gui/test.jpg) · [权重](../runs/prelabel_v9/resnet/best.pt) · [标注入门与启动](field_annotation.md)

2026-12-15。候选仅供开发图试用，不替换 `checkpoints/best.pt`。实拍对照从左到右是原图、默认、V8、V9。第二行能找回一部分斜边，但底部仍有漏标；第三行上方包边较连续，左边仍漏。第五行的白毛巾堆和机器边缘有大量误报。**这些是看过的开发照片，没有独立人工答案，不计分。** 建议先在几张新开发图上记录从零标注和修正草稿的用时，连同漏边、假角一起复核，再决定是否批量预标。

## 模型学什么

输入只是一张 RGB 照片，缩放并补边。ResNet18 编码器逐级提取从纹理到整体形状的特征，U-Net 解码器逐级放大并把浅层细节接回来。最后分别预测外带、内带、角区三个概率，互不排斥。这不是整条毛巾分割，也不自动给每条毛巾分配实例编号。正常推理另有[局部几何](../towel_features/geometry.py)，用外带向内带的关系判断局部内向；[长短边模板](template_edges.md) 是独立实验，不作为输入。曾在 [V5 做 DINOv2 对照](v5_training.md)，本次不使用。

训练需要照片与对应的答案。每次用当前模型预测，拿结果与三张目标掩码比较，反向调整网络参数。加权 BCE 惩罚逐像素判断错误，Dice 衡量预测与目标的重合，ignore 和补边不参加。训练后根据验证集损失挑权重，再用未参与挑选的测试集测表现。点工具中的审核按钮不会自动改网络。[网络与损失](../towel_features/learning.py) · [训练循环](compare_v5.py)

## 训练记录

- [来源](plush_v9.md)：按审计表检查样本和姿态唯一、来源、标注与审核状态。1000 张全为 simulation / pending，非人工真值。沿用[划分](../runs/prelabel_v9/split.json) 700/150/150。没有读入实拍标注训练，也未把 V5、V8 或旧模型的预测当答案。
- 训练组每张增加一份现场风格变体，合计 1400 张，仍然只有 700 个独立姿态。实例图只用于制作背景等变化，不输入网络。在线再做同步旋转、翻转和 RGB 亮度对比度扰动。验证与测试不增强。[变体样例](../runs/prelabel_v9/field/examples.jpg) · [父图记录](../runs/prelabel_v9/field/manifest.json)
- Linux、RTX 4090、Python 3.11.18、PyTorch 2.7.0+cu126。使用缓存的 ImageNet ResNet18 初始化，不从旧毛巾权重续训。448×448，种子 43，批量 14，AdamW、混合精度，学习率 0.0007，编码器为其 0.15 倍。正例权重 3/3/12，待审样本权重 0.6，衍生图再乘 0.8。
- 第 21 轮验证损失最低 0.15594，连续 10 轮未改善后停止。训练循环 111.27 秒，不含增强、数据准备和评测。[配置](../runs/prelabel_v9/resnet/config.json) · [曲线](../runs/prelabel_v9/resnet/loss.png) · [日志](../runs/prelabel_v9/resnet/history.json)

## 同一批 150 张仿真测试图

阈值统一为 0.5，预测恢复至原图尺寸，汇总全部有效像素后算 F1，越接近 1 越好。仅按参考标签中的 ignore 屏蔽，不允许任何模型靠多标灰区缩小考题范围。角区像素 F1 和角点个数是不同指标；后者按连通区域匹配，距离上限为对角线的 5%。

| GUI 预标 | 外带 F1 | 内带 F1 | 角区 F1 | 漏角 / 多报角 | 无可见角图中有误报 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 0.274 | 0.225 | 0.111 | 93 / 255 | 42 / 62 |
| V8 | 0.462 | 0.404 | 0.215 | 132 / 2 | 0 / 62 |
| V9 | 0.825 | 0.746 | 0.775 | 23 / 7 | 2 / 62 |

[GUI 口径完整数据](../runs/prelabel_v9/gui/comparison.json)。预标会过滤贴着画框的部分预测，这能去掉假边，也可能截掉真实包边。对照[未过滤的原始输出](../runs/prelabel_v9/comparison.json)，默认、V8、V9 的外带 / 内带 / 角区 F1 分别是 0.288 / 0.228 / 0.090、0.502 / 0.421 / 0.229、0.893 / 0.792 / 0.780。V9 训练和测试属于同类仿真，不能据此宣称在实拍上也有同样提升。

## 本机复现

下列为实际命令。使用已有 CUDA Python 环境，不启动仿真。训练要求输出目录不存在，重跑可加 `--out runs/prelabel_v9_repeat`；[对照脚本](prelabel_compare.py) 的三个权重路径固定在 `CHECKPOINTS`，换权重须同步修改该表，`--output` 只控制报告位置。实拍复测另选空输出目录。

```bash
env PYTHONPATH=.cache/dino/deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .cache/isaac51/bin/python -u -m docs.prelabel_v9
env PYTHONPATH=.cache/dino/deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .cache/isaac51/bin/python -u -m docs.prelabel_compare --device cuda
env PYTHONPATH=.cache/dino/deps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .cache/isaac51/bin/python -u -m docs.prelabel_compare --device cuda --gui --output runs/prelabel_v9/gui
env PATH=/tmp/towel-xvfb-oTQePP/usr/bin:/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 xvfb-run -a .venv/bin/python -B -m unittest discover -s tests -v
env CUDA_VISIBLE_DEVICES=-1 TMPDIR=/tmp PATH=/tmp/towel-xvfb-oTQePP/usr/bin:/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 xvfb-run -a .venv/bin/python -m tests.field_annotation_check --checkpoint runs/prelabel_v9/resnet/best.pt --out outputs/annotation_check_v9
```

Tk 9.0、Xvfb、CPU，临时根导入两张照片，覆盖预标、擦除、重标、替换撤销、保存和重开。原片和权重摘要不变，重标前后四层像素一致，CLI 验证通过。[检查报告](../outputs/annotation_check_v9/check.json)。脚本模拟审核，不产生人工真值；未实测 Windows。
