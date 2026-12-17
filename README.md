# 毛巾 RGB 边缘、角点与抓取方向

目前已训练一个 RGB-only ResNet18 U-Net。它把可见外边、紧邻内边和角点输出为三张独立概率图，随后用局部几何估计内向和二维抓取候选。适用于验证数据和模型流程，未连接机器人。

**先看结果**　[7 张对比总览](outputs/overview.jpg) · [21 张逐图索引](outputs/INDEX.md) · [6 张现场参考图对比](outputs/real.jpg) · [训练曲线](runs/loss.png) · [测试指标](runs/test.json) · [进度与失败案例](PROJECT_STATUS.md)

## 现场 MCAP 转图片

本机已导出 [ZJC 三机位预览](outputs/zjc_rgb/overview.jpg) · [各机位 50 张样本](outputs/zjc_rgb/samples/) · [逐帧索引](outputs/zjc_rgb/frames.csv)。图片用普通看图软件打开即可。部分全局照片含现场人员，请在本地使用。

[提取脚本](docs/extract_mcap.py) 适用于本批 NEDF3 三机位 Protobuf RGBD 录制，需要根目录的 `selection.txt` 和每段的 `metadata.json`、`timestamps.json`、`data/mcap_index.json`。读取 MCAP 内嵌消息定义，只保存彩色 JPEG 原始字节，逐张解码并核对分辨率和录制时间。Linux 项目根目录下执行，首行依赖本机已装。重复运行时须换用新的输出目录。

```bash
uv pip install --python .venv/bin/python --target .cache/mcap mcap==1.3.1 mcap-protobuf-support==0.5.4
PYTHONPATH=.cache/mcap .venv/bin/python -m docs.extract_mcap --input ~/Documents/zjc_full_nedf3_50ep_20261216 --out outputs/zjc_rgb --workers 6
```

原图按 `批次/场次/机位/帧号_拍摄纳秒.jpg` 存放。CSV 的 `stamp_ns` 为相机时间，`publish_time_ns` 和 `log_time_ns` 为发布和记录时间，表格软件请按文本导入这些列以免损失精度。机位帧号不严格同步，样本取全局中间帧及左右手拍摄时间最近的各一帧。可将 `outputs/zjc_rgb/samples/global` 作为[标注器](docs/web_annotation.md)的 `--input`。样本是原图副本，不能重复计入训练；后续划分须按 CSV 的 `scene` 整段分组，三个机位保持同组。

## ZJC 现场合成

[实拍、合成和标注对照](outputs/zjc_composite/overview.jpg) · [200 张 RGB](outputs/zjc_composite/dataset/images/) · [标签叠加](outputs/zjc_composite/dataset/overlays/) · [来源审计](outputs/zjc_composite/audit.json)

[离线合成](docs/zjc_composite.py) 使用已导出的 ZJC 背景与 V9 训练分区的完整毛巾，在原机位分辨率模拟落台、左右手接近和夹持。无新增物理仿真。合成前景带三通道标签，未确认的实拍区域及夹爪轮廓附近为灰色忽略区，叠加图不可作模型输入。需要本机已有 V9 素材、原始划分与上方 MCAP 导出。重跑须换新输出目录：

```bash
.venv/bin/python -m docs.zjc_composite --out outputs/zjc_composite --count 200 --seed 1217
```

**仅作待审核的训练补充集**。不得重新随机划分。将 `ZJC_FULL_1103/scene_0001` 和 `ZJC_FULL_1117/scene_0003` 三个机位的整段实拍保留给训练，不能再用于独立验证或测试。背景和遮挡轮廓绑定指定帧，更换录制须重新校准。未更新权重。

## 本机分步流程

[运行与交接手册](docs/pipeline.md) · [100 张新姿态](outputs/isaac_v10_smoke/overview.jpg) · [仿真对照](runs/v10_smoke/eval/test.jpg) · [实拍对照](runs/v10_smoke/eval/real.jpg)

[V10 万张结果与复现](docs/v10.md) · [七类场景](outputs/isaac_v10/overview.jpg) · [逐图标注](outputs/isaac_v10/INDEX.md) · [实拍对照](runs/v10/eval/real.jpg) · [合成测试](runs/v10/eval/test.jpg) · [候选权重](runs/v10/resnet/best.pt)

本机已完成 V10 的 10000 张合成、训练及评估。`--scene layered` 用已有 V9 渲染的 814 个姿态作素材，在图像层组合遮挡、材质外观、背景和负样本，不是 10000 次独立物理仿真。未替换默认模型。下例使用新版本名，已完成的 `v10` 只需查看状态。命令逐条执行，检查成功再继续。

```bash
./pipeline.sh doctor --count 10000
./pipeline.sh generate --scene layered --version v10_repeat --count 10000 --seed 10231
./pipeline.sh train --version v10_repeat --epochs 10 --batch-size 28 --workers 10 --seed 43
./pipeline.sh evaluate --version v10_repeat
```

用 `./pipeline.sh status --version v10` 查看正式版。中断后使用 `./pipeline.sh resume --version v10_repeat`，只恢复原任务。按批传输数据至 GPU，不预装整个数据集。旧数据与权重不会被新版本替换。不要省略 `--scene layered`，默认的 plush 为旧单条物理流程。

## V9 与现场采集

## 局域网网页标注

新增浏览器标注器，电脑或手机访问同一局域网即可操作，桌面 Tk 版本仍保留。服务默认只监听本机；需要局域网访问时显式指定本机地址，并使用终端打印的配对码。不要把端口转发到公网，也不要在不可信网络使用。

```bash
# 练习目录，不改 pics 原图；首次使用可导入目录
.venv/bin/python -m towel_features annotate-web \
  --root field/web --input pics/towel_tem \
  --checkpoint runs/v10/resnet/best.pt \
  --host 10.130.1.10 --port 8765
```

在另一台设备打开 `http://10.130.1.10:8765/`，输入终端显示的配对码。`--host 0.0.0.0` 也可监听所有网卡，但仍需自行保证局域网隔离。浏览器版本支持原图/叠加/标签、边线、角点、多边形、画笔、连续橡皮、圈选擦除、撤销重做、单图模型预标、保存和审核；服务器保存前会重新栅格化并校验。模型预标是草稿，人工修改后才保存为人工来源。网页和 Tk 共享同一数据根，后提交的旧版本会被 409 拒绝。

网页标注快捷键：`A` 边缘折线，`F` 翻转内侧，`C` 角点，`E` 橡皮，`R` 圈选擦除，`空格` 完成当前图形。画布光标随工具切换。快捷键只在画布或页面主体聚焦时生效，详见[网页标注手册](docs/web_annotation.md)。

服务按 `TOWEL_WEB_CODE` 使用固定配对码；默认随机生成并只打印一次。用 systemd 或后台运行时必须显式设置该变量，避免配对码被重定向输出遗漏。结束后按 `Ctrl+C`，并关闭数据目录中的临时服务。

- [现场采集与标注手册](docs/field_annotation.md) · [实拍工具截图](outputs/annotation_check/manual.png) · [检查记录](outputs/annotation_check/check.json)。同一堆的连拍和不同角度归为一组；单独留出不看模型预测的人工验证集。
- [平铺模板长短边实验](docs/template_edges.md) · [四角顺序](outputs/template_edges/flat.jpg) · [实拍结果](outputs/template_edges/real.jpg)。基于局部包边间距，证据不足返回未知，不改变 RGB 网络。
- [新姿态总览](outputs/isaac_v9/overview.jpg) · [1000 张原图](outputs/isaac_v9/rgb_1000.zip) · [逐张标注](outputs/isaac_v9/INDEX.md) · [生成与验收](docs/plush_v9.md)。一姿态一张，仿真标签待审，按 700/150/150 划分。
- [V9 预标训练与复测](docs/prelabel_v9.md) · [六张实拍对比](runs/prelabel_v9/gui/real.jpg) · [仿真测试对比](runs/prelabel_v9/gui/test.jpg)。另训的候选在 V9 仿真集上有明显改善，但密集实拍堆叠误报多。未替换默认权重。已有开发项目可运行 `.venv/bin/python -m towel_features annotate --root field/dev --checkpoint runs/prelabel_v9/resnet/best.pt`，再点“模型预标当前”。请换成实际开发根；独立人工验证和测试不预标。

## V8 实景增强与测速

[增强图](outputs/field_v8/examples.jpg) · [实拍对比](runs/field_v8/real.jpg) · [留出集对比](runs/field_v8/test.jpg) · [训练、测速与接入](docs/field_v8.md)

仅从 V5 训练集扩出 1008 张衍生图。较 V7 基线，桌面及补边误报减少，但角点召回下降，未覆盖默认权重。RTX 4090 固定尺寸推理可选 `FastPredictor`，1440×1080 实拍回放的 CPU 输入输出中位数为 2.87 ms，GPU 常驻为 1.32 ms。未计相机采集和下游处理。

## V7 仅用 V5 训练

[三次对照与复现](docs/v5_training.md) · [V5 测试对比](runs/compare_v7/43/test.jpg) · [实拍对比](runs/compare_v7/43/real.jpg) · [指标汇总](runs/compare_v7/summary.json)

仅用 V5 的待审仿真标注训练，不混入 V2、V3、V4、V6 或实拍。三次重复中，冻结 DINOv2-S 的残差特征使内外边平均 F1 小幅提高，但角点不稳定，推理变慢。实拍仍有明显漏检和误报，暂不替换旧推理权重。

## V6 毛巾堆预览

[20 张总览](outputs/isaac_v6_piles/overview.jpg) · [逐张查看](outputs/isaac_v6_piles/INDEX.md) · [RGB 原图](outputs/isaac_v6_piles/rgb_20.zip) · [几何抽查](outputs/isaac_v6_piles/diagnostics.json) · [复现命令](docs/piles.md)

10、20、40、70、100 条各 4 次独立落堆，只拍毛巾和承载面。每张取仿真第 6 秒的终态。翻滚仅用于后台形变。粒子接触无法完全阻止布面穿插，当前只看外观，不生成训练标注。

## V5 烘干后形态

[实拍与渲染对照](outputs/isaac_v5/reference.jpg) · [新图总览](outputs/isaac_v5/overview.jpg) · [无角样例](outputs/isaac_v5/no_corners.jpg) · [逐图索引](outputs/isaac_v5/INDEX.md) · [120 张 RGB](outputs/isaac_v5/rgb_120.zip) · [40 张无角 RGB](outputs/isaac_v5/no_corners_40.zip) · [复现与筛选](docs/tumble.md)

参考本地 `pics/towel_tem/non-corner.jpg` 的大片布面和斜向翻边，生成松散、局部包角、聚成团三类单条毛巾。没有规则卷轴、持续保形弹簧或篮筐。每个终态两视角，黑带、绿带、白桌面轮换。仅 RGB 为模型输入，标签为待审核仿真数据。

## V4 落体与堆叠

[三条毛巾落体视频](outputs/isaac_v4/drop_preview/drop.mp4) · [300 张图索引](outputs/isaac_v4/INDEX.md) · [物理与标注复核](docs/stack_physics.md)

V4 的固定卷形过于平行，保留作历史对照，不并入 V5。V4 未用于训练。

## V3 本机 RTX 渲染

[100 张渲染总览](outputs/isaac_v3/overview.jpg) · [逐张 RGB、标签与叠加](outputs/isaac_v3/INDEX.md) · [100 张 PNG 压缩包](outputs/isaac_v3/rgb_100.zip) · [验收报告](outputs/isaac_v3/audit.json)

RTX 4090 已跑通 Isaac Sim 6.2 Kit 的静态实时路径追踪。[安装与复现](docs/isaac_render.md)。Maillage 网格经拓扑匹配后复用 V2 的形变、实拍纹理和相机，通过同帧实例 ID 校验投影。[场景清单](outputs/isaac_v3/scenes.json) 记录原始 ID、相机和投影回读误差。这批数据是 V2 同源场景的新外观，并非新增 100 个独立场景。

## V2 网格合成

[五种形变与旧轮廓法对照](outputs/mesh_v2_rerun/audit/page_01.jpg) · [角点遮挡示例](outputs/mesh_v2_rerun/audit/page_04.jpg) · [100 张验收](outputs/mesh_v2_rerun/audit/check_100.json) · [Maillage 平铺和折叠](outputs/maillage_v2/comparison.png) · [Sculta 与 Maillage 复测](docs/v2_references.md)

本地 CPU 渲染，不调用图片 API。安装下文的项目环境即可，主流程不依赖 Maillage 或 Sculta。保留在 `pics/towel_tem` 内的 `Weixin Image_20261214154541_39_140.jpg`（1414×960）和 `20261213-221050.jpg`（1440×1080）用于提取纹理，裁剪坐标只适用于这两张原图。迁移时要另带照片，Git 不跟踪它们。

在根目录运行，换成空的输出目录。Linux 将解释器换成 `.venv/bin/python`。已有数据只需运行检查或标注命令，复跑版本在 `outputs/mesh_v2_rerun`。

```powershell
$py = ".\.venv\Scripts\python.exe"
$root = "outputs/mesh_new"
& $py -m towel_features generate-mesh --root $root --count 20 --seed 42 --size 640
& $py -m towel_features validate-mesh --root $root
# 检查 audit/page_01.jpg 至 page_04.jpg 后，扩至总数 100
& $py -m towel_features generate-mesh --root $root --count 100 --seed 42 --size 640
& $py -m towel_features split --root $root --source simulation --seed 42
& $py -m towel_features validate-dataset --root $root
& $py -m towel_features evaluate --root $root --checkpoint checkpoints/best.pt --device cpu --output "$root/audit/baseline_model.json"
& $py -m towel_features annotate --root $root
```

- 每 5 张依次为波浪、细褶、局部折叠、扭转、悬垂。`--count` 为总量，`--size` 允许 192 至 1280。超过 20 张须同目录有匹配的 20 张报告。只在相同配置、无划分、样本仍能回放时追加。每帧完成后更新清单；中断在两帧之间可用相同目标总量继续。已划分的数据要另建目录重跑。
- `mesh_config.json` 记录种子、样本顺序、纹理来源及摘要。`topology.json` 存放四角、四条边与缝线的 ID 和顶点序列；每个 `meshes/*.npz` 存放米制 xyz、三角面 faces 和材料 uv。相机、光照种子、形变、可见角及边带计数在 `metadata/*.json` 的 `simulation` 中。训练只读 RGB，长短边不作为类别。
- 同一正交相机按 Z-buffer 最近面采样纹理及 UV。距材料边界 0 至 10 mm 为 outer，10 至 20 mm 为 inner，能看到角尖时取 20 mm 内的可见角邻域，可与边带重叠。这些是合成假设，缝纫线位置与训练带宽分开定义。标签使用现有四层 PNG、可编辑栅格底图、`labeled/` 和 `overlays/`。来源标为 `simulation`，状态为 `pending`，不等于人工真值或物理仿真。
- `validate-mesh` 用于原始生成集：检查固定连接、UV、拉伸、退化、自交、桌面穿透、逐像素 RGB 与掩码回放，并按投影层数抽样独立射线。严格回放依赖相同平台及库版本。异机检查、人工编辑或增强后请用 `validate-dataset`，按来源重建划分及训练集增强，留存原始生成集供对照。

## 在原 Windows 电脑直接运行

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

首轮的 [100 张 AI 原图](pics/generated) 来自 Codex 内置 image_gen，完整提示词、场景与参考照片名见 [生成记录](runs/generation.json)。同名 JSON 也保存在每张 PNG 旁边。现场参考照片位于 [pics/towel_tem](pics/towel_tem)。可先检查 [数据规范和外观判断](docs/labels.md)。

- 想继续审核当前数据，运行 `& $py -m towel_features annotate`。工具按状态筛选，支持文件、文件夹和标注 JSON 导入，原图、标签、叠加视图，图层开关和透明度。
- 沿可见物理边逐点单击，用 X 翻转内侧，Enter 结束。选择已有折线可改两条带的宽度或方向。遮挡处断开，局部另起一段。灰色忽略区不会参与训练。在灰色区域补标时先用橡皮擦清除对应忽略层。
- 数字 1 到 8 对应边缘、角点、多边形、画笔、拖动橡皮擦、忽略区域、顶点移动和圈选擦除。5 和 8 默认擦全部层（含隐藏层、忽略区），可改成单层；圈选后 Enter 确认。滚轮缩放，右键平移，A/D 翻页，Esc 取消，Ctrl+Z/Y 撤销重做，Ctrl+S 保存。自动保存延时 800 毫秒。
- 模型预标后，用画笔、橡皮擦和几何图形修正，检查整图后通过审核或剔除。单图可在清空后重新预标；还有标记、已审核或剔除时须确认整图替换，切图或关闭前能撤销。批量只处理未标注样本。`split --reviewed-only` 仅限制审核状态，不保证没有模型参与。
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
