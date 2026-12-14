# 毛巾 RGB 边缘、角点与抓取方向

目前已训练一个 RGB-only ResNet18 U-Net。它把可见外边、紧邻内边和角点输出为三张独立概率图，随后用局部几何估计内向和二维抓取候选。适用于验证数据和模型流程，未连接机器人。

**先看结果**　[7 张对比总览](outputs/overview.jpg) · [21 张逐图索引](outputs/INDEX.md) · [6 张现场参考图对比](outputs/real.jpg) · [训练曲线](runs/loss.png) · [测试指标](runs/test.json) · [进度与失败案例](PROJECT_STATUS.md)

## 在当前电脑直接运行

在项目根目录打开 PowerShell。当前目录已包含虚拟环境、数据和权重。以下示例使用变量 `$py`，每次新开终端时先设置一次。也可直接输入 `.\.venv\Scripts\python.exe`。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m towel_features doctor
& $py -m towel_features predict --input pics/towel_tem/20261213-221014.jpg --output outputs/single
& $py -m towel_features annotate --input pics/towel_tem
```

首条推理的结果在 [叠加图](outputs/single/20261213-221014.jpg/overlay.png) 和 [几何 JSON](outputs/single/20261213-221014.jpg/geometry.json)。关闭标注窗口后可继续执行命令。原始照片不随编辑改变。

## 全新安装

推荐 Python 3.10 x64 和自带 Tcl/Tk 的安装包。项目包放在根目录，可直接通过 `python -m` 使用。以下安装步骤用于新目录，已有的项目环境可跳过。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
# 使用 NVIDIA CUDA 12.1 构建。仅用 CPU 时换成下文的 CPU 命令。
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m towel_features doctor
```

CPU 版安装命令为 `& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu`。固定 NumPy 1.26.4 和 OpenCV 4.6.0.66，避免旧 OpenCV 与 NumPy 2 的 ABI 冲突和不同版本的像素栅格化差异。若 Windows Tk 提示找不到 init.tcl，可在虚拟环境尚无 tcl 目录时运行以下命令。

```powershell
$base = & $py -c "import sys;print(sys.base_prefix)"
Copy-Item -Recurse -LiteralPath "$base\tcl" -Destination .venv\tcl
```

现有推理权重为 [best.pt](checkpoints/best.pt)。仅从头训练需要考虑编码器初始化。配置 `pretrained: auto` 优先使用项目缓存和 torch hub 本机缓存，均无文件时随机初始化。当前电脑已有校验过的权重，新环境可执行以下命令获取并验证。

```powershell
& $py -c "import torch; torch.hub.download_url_to_file('https://download.pytorch.org/models/resnet18-f37072fd.pth','resnet18-f37072fd.pth',hash_prefix='f37072fd')"
New-Item -ItemType Directory -Force .cache/torch/hub/checkpoints
Move-Item -LiteralPath resnet18-f37072fd.pth -Destination .cache/torch/hub/checkpoints/
```

迁移时携带源代码、configs、templates 以及所需的 pics、datasets、checkpoints、runs、outputs。后五个目录和 .venv 默认被 Git 忽略。请在新机器重建虚拟环境。

## 数据与标注

本轮的 [100 张 AI 原图](pics/generated) 来自 Codex 内置 image_gen，完整提示词、场景与参考照片名见 [生成记录](runs/generation.json)。同名 JSON 也保存在每张 PNG 旁边。现场参考照片位于 [pics/towel_tem](pics/towel_tem)。可先检查 [数据规范和外观判断](docs/labels.md)。

- 想继续审核当前数据，运行 `& $py -m towel_features annotate`。工具按状态筛选，支持文件、文件夹和标注 JSON 导入，原图、标签、叠加视图，图层开关和透明度。
- 沿可见物理边逐点单击，用 X 翻转内侧，Enter 结束。选择已有折线可改两条带的宽度或方向。遮挡处断开，局部另起一段。灰色忽略区不会参与训练。在灰色区域补标时先用橡皮擦清除对应忽略层。
- 数字 1 到 7 对应边缘、角点、多边形、画笔、橡皮擦、忽略区域和顶点移动。滚轮缩放，右键平移，A/D 翻页，Esc 取消，Ctrl+Z/Y 撤销重做，Ctrl+S 保存。自动保存延时 800 毫秒。
- 模型预标当前图或全部未标注图后，以栅格层为底，用画笔、橡皮擦和几何图形修正，最后点击通过审核或剔除。人工修改与已审核样本有覆盖保护。只使用人工审核数据时加 `split --reviewed-only`，须有足够的独立来源。
- 对新图片可用不同的 `--root` 与本轮数据隔离。下面用已有照片演示新数据导入，换成现场拍摄目录即可。

```powershell
& $py -m towel_features auto-label --root datasets_live --input pics/towel_tem --checkpoint checkpoints/best.pt
& $py -m towel_features annotate --root datasets_live --checkpoint checkpoints/best.pt
& $py -m towel_features validate-dataset --root datasets_live
```

## 生图与增强

```powershell
& $py -m towel_features generate --reference pics/towel_tem --count 5 --dry-run
$id = (Get-Content datasets/splits/split.json -Raw | ConvertFrom-Json).train[0]
& $py -m towel_features ai-augment --sample-id $id --count 1 --dry-run
& $py -m towel_features augment --gui
```

Python 后端默认只输出计划，不调用图像服务。在线生成、鉴权、重试、去重、断点恢复和估算预算见 [AI 后端说明](docs/generation.md)。不会自动读取 .env 文件。API 路径只做了离线测试。AI 增强会重新标注并保留父 ID。开启付费调用前应核对上传内容与费用。

传统增强不依赖密钥。旋转、水平和垂直翻转、随机裁切、缩放、透视及尺寸调整合并为一张变换矩阵。RGB 线性插值，四个掩码最近邻，折线和角点同步映射，翻转相应改变内侧。外部填充像素标记为 ignore。亮度、对比度、Gamma、色温、阴影、噪声、高斯或运动模糊、JPEG 压缩只修改 RGB。CLI 参数见 `& $py -m towel_features augment --help`。数量为每张训练原图的派生数。

## 复现本轮验证

数据已经生成，下列命令用于复现。单独部署新数据时请使用独立根目录或工程副本，重新训练会更新默认 runs 和 checkpoints 下的文件。重建本批数据时需有原始图片及同名 JSON。相同 RGB 已有待审核或人工标签时会保留现状。

```powershell
& $py -m towel_features auto-label --input pics/generated --annotations configs/seed_annotations.json
& $py -m towel_features auto-label --input pics/towel_tem --annotations configs/seed_annotations.json
& $py -m towel_features.inspect_labels
& $py -m towel_features split --source synthetic --seed 42
& $py -m towel_features train --overfit 2 --size 160 --epochs 24 --batch-size 2 --device cpu
& $py -m towel_features augment --count 1 --size 512 --seed 42
& $py -m towel_features validate-dataset
& $py -m towel_features train --config configs/train_unet.yaml --device cuda
& $py -m towel_features evaluate --checkpoint checkpoints/best.pt --output runs/test.json
& $py -m towel_features predict --split test --output outputs/test --batch-size 3
& $py -m towel_features predict --input pics/towel_tem --output outputs/real
& $py -m towel_features.report
& $py -m unittest discover -s tests -v
```

`configs/seed_annotations.json` 按 RGB 摘要保存 28 份视觉辅助折线和角点，只在显式导入时使用。其他照片使用亮度阈值、轮廓与邻域对比度产生初始候选。两者均需审核。新图也可省略该参数，或采用上文的模型预标注。检查图在 [runs/review](runs/review)。

按最早的父样本分组，随机种子 42。先划分后增强，验证和测试集不做传统增强。修改原始标注后，重新执行 split、augment 和 validate-dataset，已过期的派生样本会从新划分中排除，保留旧文件。新增独立样本后重划可能改变测试集，正式对比实验应固定并备份划分清单。

训练用独立 sigmoid、类别加权 BCE 和 Dice、来源与审核权重、AdamW、早停和可用时的混合精度。Letterbox 缩放和填充保护宽高比，padding 不计损失。默认 JSON 配置为 512 像素，本轮 [YAML 配置](configs/train_unet.yaml) 为 384 像素。无 CUDA 时移除 `--device cuda`。断点续训可用 `& $py -m towel_features train --resume checkpoints/last.pt --epochs 40`，轮数指总轮数，保留原训练的早停条件。硬件、软件版本及并行计算会影响数值。

## 推理与应用

```powershell
& $py -m towel_features predict --input runs/smoke.mp4 --output outputs/video
& $py -m towel_features camera --device 0
```

相机窗口按 Q 或 Esc 退出。可加 `--headless --limit 30 --output outputs/capture.mp4`。按需访问本地相机，未在实体 USB 相机上验收。视频测试使用 15 张测试图组成的短片。相机与视频共用 OpenCV 帧循环，无 RealSense 依赖。

每张图单独保存原图、三张掩码、prediction.png、overlay.png、comparison.png、三通道最大概率 confidence.png、独立原分辨率 probabilities.npz 和 geometry.json。无标注时对比图标明 No label。CLI 的 `--threshold`、`--max-distance` 和 `--offset` 控制二值化、配对搜索和内向偏移。掩码和几何默认过滤与画框相接且位于短边 6% 范围内的预测区域，`--border-fraction 0` 可关闭。原始概率与 evaluate 不经过此过滤。

```python
from PIL import Image
from towel_features import TowelFeatureExtractor
from towel_features.data import read_rgb

rgb = read_rgb("pics/towel_tem/20261213-221014.jpg")
extractor = TowelFeatureExtractor("checkpoints/best.pt", threshold=0.5)
result = extractor.predict(rgb)
print(result["grasps"])
overlay = extractor.render_overlay(
    rgb, result, alpha=0.4, target_size=(224, 224), line_width=2,
    show_direction=True, show_grasps=False, colors={"direction": (180, 30, 255)}
)
Image.fromarray(overlay).save("outputs/overlay_224.png")
```

`predict_batch([rgb1, rgb2])` 支持不同原图尺寸。输入是 H×W×3 的 uint8 RGB。返回字典含 rgb、probabilities、masks、edges、corners、grasps、overlay。内向通过局部骨架切线两侧的多条法线搜索，要求内边连通和邻域一致。证据不足返回空方向。紫色箭头是内向，红点为候选，最多保留 8 个。颜色、线宽和位置均为图像空间量，候选未经过物理可抓性验证。

## 后续阶段

[论文和开源实现](docs/references.md) · [Stage 2 模板与拓扑](docs/stage2_template_reasoning.md) · [示例模板](templates/example_towel/template.yaml) · [Stage 3 仿真数据导入](docs/stage3_isaac_newton.md) · [开发规范](AGENTS.md)
