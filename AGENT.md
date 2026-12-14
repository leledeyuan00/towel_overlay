# Project: Template-guided RGB Towel Feature Extraction for Robotic Manipulation

## 1. 项目背景

你现在是一名资深机器人视觉、深度学习、计算机视觉及软件工程研究员。

请在当前本地工作目录中，设计并实现一个完整、可运行、可持续迭代的毛巾视觉特征提取系统。

本项目服务于工业双臂机器人毛巾操作任务，未来希望通过显式的几何及物理先验，辅助 π0.5 等 Vision-Language-Action（VLA）模型进行学习和操作。

实际任务包括：

- 从随机堆叠、揉皱、相互遮挡的白色酒店毛巾中抓取单条毛巾。
- 识别真实物理边缘，而不是折痕、阴影或普通图像边缘。
- 识别真实物理角点。
- 判断边缘的内侧方向，辅助选择抓取点。
- 在抓住一个角之后，判断相邻的两条边分别是长边还是短边。
- 引导另一只机械臂沿指定边缘进行捋边操作。
- 将识别结果 Overlay 到原始 RGB 图像中，为 VLA 提供视觉先验。

目前整个视觉系统以 RGB-only 为基础，不依赖深度信息。

未来希望全局 RGB 相机和腕部 RGB 相机可以共享同一个基础特征提取模型。

## 2. 项目阶段及本次执行范围

整个项目分为三个阶段。

### Stage 1: Learning-based RGB Geometric Feature Extraction

本次必须实际实现并验证。

主要内容：

- AI 合成毛巾图片。
- 自动生成初始标签。
- 数据标注工具。
- 传统及 AI 数据增强工具。
- RGB 语义分割小模型。
- 模型训练、测试及推理。
- 边缘内侧方向估计。
- 抓取候选点提取。
- Overlay 可视化及独立 API。

当前主要目标是 Proof of Concept，验证端到端工作流的可行性，而不是追求最终工业部署精度。

### Stage 2: Template-guided Rule-based Topological Reasoning

下一阶段实施。

在 Stage 1 提取的边缘及角点基础上，利用当前批次毛巾的 Template、边缘纹理、物理尺寸及拓扑约束，判断长边、短边及边缘连接关系。

这一阶段原则上不通过重新训练 Stage 1 网络实现，而是采用独立的几何算法、模板匹配及规则推理模块。

本次只需要完成架构设计、数据格式及必要的接口预留。不要求完成实际分类算法。

### Stage 3: Physics-based Synthetic Data Generation

后续阶段实施。

计划使用 NVIDIA Isaac Lab / Newton 相关仿真技术，实现柔性毛巾的物理仿真、自动标注及大规模数据增强。

目前本地没有配置该仿真环境，之后会在公司的 GPU 工作站上配置。

本次任务：

- 不安装 Isaac Lab。
- 不安装 Newton。
- 不使用 Blender。
- 不开发完整的布料仿真环境。
- 仅预留仿真数据导入接口，并记录未来的技术路线。

后续需要根据届时的官方文档，验证 Isaac Lab 与 Newton 的实际版本兼容性、布料仿真能力及渲染、标注接口，不要假定这些功能已经全部支持。

**当前 Session 优先完成 Stage 1，不要因为 Stage 2 或 Stage 3 的工作而延误第一阶段。**

## 3. 参考资料

请阅读以下相关论文和开源代码，理解其技术路线，但不需要完全复现。

主要参考：

Cloth Region Segmentation for Robust Grasp Selection, IROS 2020

- Paper: https://arxiv.org/abs/2008.05626
- Code: https://github.com/thomasweng15/cloth-segmentation

该工作通过深度图识别：

- Outer Edge
- Inner Edge
- Corner

随后通过 Outer Edge 和 Inner Edge 的空间关系判断抓取方向。

考虑到实际环境中的 RealSense 深度噪声、薄布料边界以及未来腕部 RGB 相机的使用，我们希望使用现代 RGB 视觉模型实现类似功能。

其他参考：

SIS: Seam-Informed Strategy for T-shirt Unfolding

- Paper: https://arxiv.org/abs/2409.06990
- Project: https://github.com/lancexz/sis

OpenPI:

- https://github.com/Physical-Intelligence/openpi

未来通过 Overlay 或其他视觉表征形式与 π0.5 进行集成，但本次不需要训练 VLA。

## 4. 执行原则

请先检查当前工作目录及本地环境：

- 操作系统。
- Python 版本。
- GPU、显存及 CUDA。
- PyTorch 可用性。
- Codex 当前能够调用的视觉及图像生成工具。
- 是否存在可用的 OpenAI API 配置。
- 当前工程中已有的文件和依赖。

根据实际环境自主选择适合的实现方式。

请遵循：

1. 优先完成最小可运行版本，再逐渐改善。
2. 不要只提供代码示例或实施计划，需要实际创建文件、运行程序和验证结果。
3. 不要为了追求完美的合成数据而阻塞整个工程。
4. 遇到普通工程问题时自主分析并修复。
5. 优先使用成熟的开源库。
6. 不要伪造生成图片、模型权重、训练日志或测试结果。
7. 不要覆盖用户的原始图片。
8. 不要将 API Key 写入源代码、日志或 Git 仓库。
9. 涉及付费 API、大规模网络调用或将本地参考图片上传至外部服务时，先获得用户授权。
10. 如果某个可选工具无法使用，先完成其他可运行模块。
11. 不要过度设计，第一阶段应保持轻量、模块化和易于修改。

请在项目根目录维护：

- AGENTS.md：项目开发规范。
- PROJECT_STATUS.md：当前进度、技术决策、问题及后续工作。
- README.md：完整安装及使用说明。

其他 Codex Session 应当能够通过这些文件理解并继续当前项目。

# Stage 1: RGB Geometric Feature Extraction

## 5. AI 合成数据生成

### 5.1 参考毛巾

我会将白色酒店毛巾的参考图片放在：

`./pics/towel_tem/`

请首先分析这些图片，尽可能提取和保留毛巾的外观特点，包括：

- 白色毛圈织物。
- 毛巾整体长宽比例。
- 包边及缝纫线结构。
- 长边、短边可能存在的工艺差异。
- 毛巾厚度及柔软程度的视觉表现。
- 实际使用环境中的光照与背景。

如果参考图片无法支持某些判断，应将对应属性作为未知或可配置参数，而不是自行认定。

### 5.2 初始生成任务

请尝试使用当前可用的 AI 图像生成能力，基于参考毛巾生成 100 张不同形态的 RGB 图片。

第一批数据建议采用以下分布：

| 场景 | 数量 |
|---|---:|
| 单条毛巾平铺或轻微变形 | 10 |
| 单条毛巾随机揉皱 | 25 |
| 单条毛巾复杂折叠及自遮挡 | 25 |
| 2–3 条毛巾随机堆叠 | 20 |
| 多条毛巾复杂堆叠 | 20 |
| 合计 | 100 |

生成图片需要尽可能包含：

- 随机旋转角度。
- 随机褶皱。
- 不同折叠程度。
- 毛巾之间的遮挡。
- 毛巾自身遮挡。
- 真实边缘与折痕。
- 可见及不可见的角点。
- 不同相机观察角度。
- 不同光照和背景。

背景可以包含灰色工业桌面、传送带、工业上料筐等。

以全局相机的视角为主，可以适当加入少量局部放大的场景，为未来腕部相机做准备。

保持毛巾外观与参考图片尽可能一致，不要随机生成不同颜色或不同种类的布料。

建议生成分辨率为 1024 像素级或以上。

所有用于训练的 RGB 原图不得包含标签颜色、文字、箭头及其他提示信息。

### 5.3 AI 生成工具

请检查当前 Codex 是否具有直接生成图片的工具。

如果没有，尝试设计一个独立的 OpenAI Image Generation API Backend。

注意区分：

- Codex / 语言模型负责工程实现、Prompt 生成、视觉理解及辅助标注。
- 实际图像生成由可用的图像生成工具或图像模型完成。

不要假设 GPT-6.3 Astra 或 Codex CLI 自身一定具有直接生成图像的接口。

如果图像生成依赖额外 API，请参考实际可用的官方接口。

AI Backend 应支持：

- 输入一张或多张参考图片。
- 批量生成。
- 随机场景 Prompt。
- 可配置生成数量。
- 输出目录配置。
- 保存生成记录。
- 错误重试。
- 断点续传。
- 已生成图片检查及去重。
- Dry-run。
- API 调用次数和预算限制。

请先生成 3–5 张图片，检查实际效果及标签生成能力，再扩展到 100 张。

如果 AI 图像生成不可用或缺少授权，先完成数据生成接口，并利用已有参考图片、少量人工标注或其他真实可用数据跑通后续流程。

不要为了生成 100 张图片而改用 Blender，也不要将简单的二维变形图片冒充真实复杂毛巾场景。

请如实记录实际生成数量和未完成原因。

## 6. 自动标签生成

针对每张 AI 合成图片，尝试自动生成对应的特征标签。

可采用以下方法：

- 使用视觉模型分析生成的原始 RGB 图片。
- 使用视觉模型输出真实边缘的 Polyline、角点坐标及内侧方向。
- 根据结构化坐标在本地生成 Mask。
- 使用图像编辑能力生成与原始 RGB 对应的标注图。
- 必要时使用传统图像处理或现有分割模型辅助修正。

当前阶段允许自动标签存在一定误差。

我们暂时不要求达到物理仿真 Ground Truth 的精确程度，也不需要对第一批全部合成图片进行细致的人工标注。

但是至少需要确保：

- RGB 和 Label 尺寸一致。
- Label 大致对应原图中的毛巾结构。
- 标签类别正确。
- 不存在严重的整体位置偏移。
- 明显错误的标签能够被剔除或修改。

如果由图像生成模型独立生成 Label Image，必须标记为未经验证的 pseudo-label，不能宣称为精确 Ground Truth。

优先保存结构化标签，以便人工标注工具可以继续修改。

## 7. Label Specification

第一阶段只训练三个主要语义特征，不在神经网络中训练长边和短边分类。

### 7.1 Outer Edge

毛巾真实物理边缘附近、向布料内部延伸一定宽度的区域。

颜色：黄色，RGB (255, 255, 0)。

不要将以下特征作为真实 Outer Edge：

- 折痕。
- 阴影。
- 内部纹理变化。
- 单纯由折叠产生的视觉轮廓。
- 图像裁剪边界。
- 被遮挡且不可见的物理边界。

### 7.2 Inner Edge

紧邻 Outer Edge、继续向同一条毛巾内部延伸的区域。

颜色：绿色，RGB (0, 255, 0)。

Inner Edge 与 Outer Edge 的对应关系应能够表达毛巾内部方向。

注意，Inner Edge 不是毛巾的全部内部区域。

### 7.3 Corner

毛巾未变形状态下真实四个角点及其附近的可见区域。

颜色：蓝色，RGB (0, 128, 255)。

需要区分真实角点与折叠形成的伪角点。

### 7.4 Background / Other

除三个目标特征外的已知区域。

### 7.5 Unknown / Ignore

用于无法可靠判断的区域，例如：

- 难以区分真实边缘与折痕。
- 多条毛巾遮挡导致归属不明确。
- 自动标注结果存在较大不确定性。

Ignore 区域不参与对应的训练 Loss。

### 7.6 标签宽度

可以参考原论文关于 Outer Edge、Inner Edge 及 Corner 区域的定义。

但是由于本项目只使用 RGB 图像，无法直接获得每个位置的真实物理尺度，因此第一阶段使用可配置的像素宽度或图像归一化宽度。

不要将固定像素宽度直接等同于固定物理尺寸。

标注工具应支持局部调整宽度。

### 7.7 数据格式

推荐采用三个独立的 Binary Mask，而不是互斥的单一分类 Mask。

允许 Corner 与 Edge 存在重叠。

每个样本保存：

- 原始 RGB。
- Outer Edge Mask。
- Inner Edge Mask。
- Corner Mask。
- Ignore Mask。
- 可编辑 JSON Annotation。
- 彩色 Label Image。
- Overlay Image。
- Metadata。

Metadata 至少包含：

- sample_id
- source
- parent_sample_id
- label_source
- review_status
- generation_prompt
- image_size

预留以下可选字段：

- instance_id
- edge_id
- corner_id
- edge_type
- template_id
- uv_coordinate

上述可选字段用于未来的拓扑推理和物理仿真，不要求当前全部实现。

## 8. 项目目录

建议采用以下目录结构，可以根据现有项目调整：

```text
project/
├── README.md
├── AGENTS.md
├── PROJECT_STATUS.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
│
├── pics/
│   ├── towel_tem/
│   ├── generated/
│   └── real/
│
├── datasets/
│   ├── synthetic/
│   │   ├── images/
│   │   ├── labeled/
│   │   ├── masks/
│   │   ├── annotations/
│   │   ├── overlays/
│   │   └── metadata/
│   ├── real/
│   ├── augmented/
│   └── splits/
│
├── templates/
│   └── example_towel/
│
├── configs/
├── src/
│   └── towel_features/
│       ├── generation/
│       ├── data/
│       ├── annotation/
│       ├── augmentation/
│       ├── models/
│       ├── training/
│       ├── inference/
│       ├── geometry/
│       ├── topology/
│       ├── template_matching/
│       └── visualization/
│
├── tools/
│   ├── annotation_app/
│   └── augmentation_app/
│
├── checkpoints/
├── runs/
├── outputs/
├── tests/
└── docs/
```

第一阶段中，topology 和 template_matching 可以仅包含接口定义及相关文档。

## 9. 数据标注工具

请设计并实现一个轻量、方便使用的本地 GUI 标注工具。

优先考虑 PySide6 + OpenCV，也可以根据实际开发环境选择合适的本地 Web GUI。

### 9.1 基本功能

需要支持：

- 导入单张图片。
- 批量导入文件夹。
- 上一张、下一张。
- 图片缩放、平移及局部放大。
- 原图显示。
- Label 显示。
- Overlay 显示。
- 调整 Overlay 透明度。
- 独立显示或隐藏 Outer Edge、Inner Edge、Corner。
- 保存和自动保存。
- Undo / Redo。
- 常用快捷键。
- 已标注、未标注、待审核状态。
- 导入和修改 AI 生成的标签。

### 9.2 高效边缘标注方式

优先实现基于 Polyline 的标注方式。

用户只需要：

1. 沿真实物理边缘绘制折线。
2. 指定哪一侧属于当前毛巾的内部。
3. 程序自动生成 Outer Edge 和 Inner Edge。
4. 用户调整区域宽度或手动修正。

在遮挡或复杂折叠处，允许中断曲线、裁剪生成区域，并单独调整局部方向。

不要要求用户分别绘制两个完整的细长 Polygon。

其他标注方式包括：

- Corner Point。
- Polygon。
- Brush。
- Eraser。
- Ignore Region。

同时保留原始可编辑的几何标注和 Rasterized Mask。

### 9.3 自动预标注

模型训练完成后，将模型推理集成到标注工具。

支持：

- 自动标注单张图片。
- 批量预标注。
- 将预测结果转换为可编辑标签。
- 用户修改错误的边缘和角点。
- 用户审核后将结果加入训练数据集。

未来真实数据的主要工作流为：

Collect → Predict → Correct → Review → Train → Predict。

## 10. 数据增强工具

请实现统一的数据增强工具，支持传统数据增强及 AI 图像生成。

提供 CLI 和简单 GUI。

### 10.1 传统增强

建议使用 Albumentations。

至少支持：

- Random Rotation。
- Horizontal / Vertical Flip。
- Random Crop。
- Random Scale。
- Resize。
- Perspective Transformation。
- Brightness / Contrast。
- Gamma。
- Color Temperature。
- Gaussian Noise。
- Gaussian Blur。
- Motion Blur。
- Shadow。
- JPEG Compression。
- 可选的局部遮挡。

对于传统数据增强，RGB 和 Label 必须进行严格同步的几何变换。

要求：

- Mask 使用最近邻插值。
- 光照和颜色变化仅作用于 RGB。
- 几何变换同时作用于 RGB、Mask、Corner、Polyline。
- 如果保存内侧方向，则同步更新方向。
- 裁剪边界不被误标记为物理边缘。
- 保存增强样本与原始样本的关联。

GUI 支持参数调整、实时预览、增强数量设置和批量生成。

### 10.2 AI-based Augmentation

复用前述 AI Image Generation Backend。

支持基于已有图片：

- 改变毛巾褶皱。
- 改变毛巾旋转角度。
- 改变相机视角。
- 改变堆叠数量。
- 改变遮挡关系。
- 改变光照和背景。

对于改变形态、姿态或遮挡关系的 AI 增强图片，必须重新生成标签。

即使只修改外观，也需要检查原标签是否仍然适用。

允许初期采用带噪声的自动标签，但应保留人工检查、修正和审核功能。

如果 API 暂时不可用，AI 增强模块可以保留完整调用接口，传统增强模块仍应能够独立运行。

## 11. RGB 特征提取模型

### 11.1 Baseline

第一版优先选择：

ResNet18 Encoder + U-Net Decoder。

使用 PyTorch 实现，尽可能使用成熟的开源实现和预训练权重。

如果实际环境更适合其他轻量模型，可以替换，但需记录理由。

暂时不要同时开发多个 Backbone。

未来可以增加 SegFormer-B0、DINO-based Segmentation Head 等模型进行对比。

### 11.2 输入输出

输入：

- RGB Image。
- 不使用 Depth。
- 不使用彩色 Overlay 作为训练输入。
- 不输入当前批次的长短边 Template。

输出：

```text
RGB Image
    |
Shared Visual Encoder
    |
Segmentation Decoder
    |
    +-- Outer Edge Probability
    +-- Inner Edge Probability
    +-- Corner Probability
```

每个输出通道独立使用 Sigmoid。

默认训练分辨率可以使用 512 × 512 或 640 × 640。

尽量保持原始长宽比，并支持 Padding。

输出 Mask 和 Probability Map 应能够恢复至原始图像分辨率。

### 11.3 Loss Function

考虑边缘和角点占据像素数量较少的问题。

建议第一版使用：

- Weighted BCE Loss。
- Dice Loss。

可选 Focal Loss。

支持：

- 不同类别的 Loss Weight。
- Ignore Mask。
- 不同数据来源的 Sample Weight。
- 自动标签与人工审核标签的不同权重。

### 11.4 Training Configuration

使用 YAML 管理训练参数。

初始建议：

- Optimizer: AdamW。
- Learning Rate: 1e-4。
- Epochs: 50–100。
- Early Stopping。
- Batch Size 根据显存决定。
- Pretrained Encoder。
- Mixed Precision（硬件支持时）。
- Random Seed。
- Checkpoint Resume。

实际训练规模根据本地硬件调整。

优先进行少量数据的 Overfit Test，确认数据、Mask、模型及 Loss 工作正常，然后进行正式的概念验证训练。

### 11.5 数据划分

100 张数据初始可使用：

- Train: 70。
- Validation: 15。
- Test: 15。

必须在数据增强之前完成划分。

同一原始图片产生的所有传统或 AI 增强样本，应根据其来源和派生关系划分到同一个集合，避免数据泄漏。

如果实际生成的数据少于 100 张，可以调整比例并如实记录。

未来独立设置真实现场图片的 Real-world Test Set。

### 11.6 模型评价

记录：

- Per-class Precision。
- Per-class Recall。
- Per-class F1。
- Per-class IoU。
- Boundary F1。
- Corner Localization Error。
- Model Parameters。
- Inference Latency。

保存训练曲线和实际预测结果。

特别关注：

- 折痕是否被误认为物理边缘。
- 复杂堆叠场景是否出现错误边缘连接。
- Inner Edge 是否正确位于毛巾内部。
- 是否将伪角点识别为真实角点。
- 多条毛巾之间的误检和漏检。

由于第一阶段的数据主要来自 AI 生成及近似标签，不要将合成数据上的测试结果解释为真实工业场景的识别精度。

## 12. Geometry Post-processing

在神经网络输出之后，增加独立的传统几何处理模块。

### 12.1 Inward Direction

通过 Outer Edge 和对应的 Inner Edge，估计指向毛巾内部的二维方向。

假设：

- p 为 Outer Edge 中的一个点。
- q 为对应 Inner Edge 中的一个点。

则：

n = (q - p) / ||q - p||

需要考虑：

- 局部距离限制。
- 边缘切向。
- 连通关系。
- 邻域方向一致性。
- 预测置信度。

当不同毛巾相互靠近时，不要直接在全图中无条件寻找最近的 Inner Edge。

无法可靠判断时输出 Unknown 或低置信度。

### 12.2 Edge Polyline Extraction

从 Mask 中尝试提取可用于后续几何推理的边缘曲线。

可以使用：

- Connected Components。
- Morphological Operations。
- Skeletonization。
- Contour Extraction。
- Polyline Simplification。
- Curve Smoothing。

输出至少包括：

- edge_id
- polyline
- endpoints
- pixel_length
- local_tangent
- inward_direction
- confidence

当前只需要获得合理的局部边缘曲线，不要求完成完整毛巾拓扑重建。

### 12.3 Grasp Candidate

根据：

- Edge Confidence。
- Corner Confidence。
- Inward Direction。
- Direction Consistency。

生成二维抓取候选点及方向。

支持从 Outer Edge 向内偏移可配置像素距离。

当前仅做视觉候选点验证，不进行机器人实际控制，也不宣称候选点一定可以只抓起一条毛巾。

## 13. 推理及可视化

实现：

- 单张 RGB 图片推理。
- 批量文件夹推理。
- 视频文件推理。
- 普通 USB RGB 相机实时推理。

不依赖 RealSense SDK。

可视化内容包括：

- Original RGB。
- Ground Truth / Pseudo-label。
- Predicted Outer Edge。
- Predicted Inner Edge。
- Predicted Corner。
- Combined Mask。
- Confidence Map。
- Inward Direction。
- Edge Polyline。
- Grasp Candidates。

颜色约定：

- 黄色：Outer Edge。
- 绿色：Inner Edge。
- 蓝色：Corner。
- 紫色：Inward Direction。
- 红色：Grasp Candidate。

保存可快速比较的结果：

Original | Label | Prediction | Overlay。

## 14. Future VLA Integration API

实现一个独立、易于调用的 Python API。

例如：

```python
extractor = TowelFeatureExtractor(
    checkpoint_path="checkpoints/best.pt"
)

result = extractor.predict(rgb_image)

overlay = extractor.render_overlay(
    rgb_image,
    result,
    alpha=0.4,
    show_outer_edge=True,
    show_inner_edge=True,
    show_corner=True,
    show_direction=False,
)
```

具体接口可以调整。

要求：

- 保留原始 RGB。
- 返回独立 Probability Map。
- 返回 Mask。
- 返回结构化边缘及角点信息。
- 返回 Overlay RGB。
- 支持调整颜色、线宽和透明度。
- 支持置信度过滤。
- 支持批量推理。

未来可以生成适合 π0.5 输入分辨率的 Overlay。

注意高分辨率图像中的细小标记在缩放至 224 × 224 等低分辨率时可能丢失，因此需要支持针对最终输入尺寸调整标记宽度。

当前不需要下载或训练 π0.5。

# Stage 2: Template-guided Topological Reasoning

## 15. 下一阶段的核心设计

这个阶段采用独立的 Rule-based 方法，不要求修改 Stage 1 网络。

Motivation：

工业毛巾与通用布料操作不同，每一批次上料的毛巾通常具有相同的规格、材料及缝纫工艺。

实际观察发现，毛巾的长边和短边通常具有不同的缝纫结构，例如：

- 包边宽度不同。
- 缝纫线结构不同。
- 长边可能采用织边或窄包边。
- 短边可能采用折叠缝边。
- 局部纹理不同。
- 毛圈区域与平织区域的分布不同。

因此，我们希望在每个批次开始时，向系统提供一个 Towel Template。

不要求感知网络直接学习所有毛巾的长短边语义，而是先提取通用几何特征，再结合 Template 推理。

目标架构：

```text
RGB Image
    |
Learning-based Feature Extractor
    |
Edge / Inner Edge / Corner
    |
Geometric Representation
    |
    +-----------------------+
    |                       |
Edge Graph             Batch Template
    |                       |
    +-----------+-----------+
                |
       Rule-based Reasoning
                |
 Long Edge / Short Edge / Unknown
```

## 16. Batch Template

未来用户可以通过以下方式创建某个批次的 Template：

- 提供一张完全平铺的毛巾图片。
- 提供正面和背面图片。
- 提供长边局部特写。
- 提供短边局部特写。
- 提供角点特写。
- 输入毛巾实际长宽尺寸。
- 人工确认参考图片中哪些边是长边、哪些是短边。

建议使用以下数据结构：

```text
templates/
└── towel_batch_001/
    ├── template.yaml
    ├── full_front.jpg
    ├── full_back.jpg
    ├── long_edge/
    ├── short_edge/
    └── corner/
```

template.yaml 建议包含：

```yaml
template_id: towel_batch_001

dimensions:
  length_mm: null
  width_mm: null
  thickness_mm: null

long_edge:
  reference_images: []
  hem_width_mm: null
  description: null

short_edge:
  reference_images: []
  hem_width_mm: null
  description: null

topology:
  shape: rectangle
  corner_count: 4
  edge_count: 4
```

实际尺寸和缝纫属性由用户输入或从经过审核的 Template 中获得，不要预设未知数值。

## 17. Edge Texture Matching

基于 Stage 1 输出的 Polyline 和 Inner Direction，从原始高分辨率 RGB 图像中提取边缘附近的 ROI。

对每个 ROI：

1. 计算边缘局部切向。
2. 将 ROI 旋转至统一方向。
3. 将毛巾内部统一到图像同一侧。
4. 根据局部尺度对 ROI 进行适当归一化。
5. 提取包边纹理和缝纫结构。
6. 与长边及短边 Template 进行匹配。

候选算法：

- Normalized Cross-Correlation。
- HOG。
- LBP。
- Gabor Filter。
- ORB / SIFT。
- 冻结的预训练视觉 Encoder 及 Cosine Similarity。
- 多种纹理特征的综合评分。

优先验证无需额外训练的传统方法。

如传统纹理特征效果不足，可以采用冻结的预训练视觉模型进行 Feature Matching，但暂时不训练专门的长短边分类网络。

输出：

- Long Edge Similarity。
- Short Edge Similarity。
- Texture Confidence。
- Unknown。

## 18. Edge Graph and Topological Reasoning

利用边缘曲线和真实角点构建图结构。

建议定义：

G = (V, E)

其中：

- V 表示角点、边缘端点及必要的连接节点。
- E 表示检测到的真实边缘曲线或局部边缘片段。

矩形毛巾具有如下拓扑先验：

- 四个真实角点。
- 四条真实物理边。
- 两条长边和两条短边。
- 相邻真实边的类型不同。
- 相对真实边的类型相同。
- 每个真实角点连接一条长边和一条短边。

注意图像中检测出的边缘片段数量不一定等于四条真实边的数量。

需要允许：

- 一条真实物理边被遮挡后分成多个片段。
- 部分边缘完全不可见。
- 图像中的伪交叉。
- 褶皱导致的局部方向变化。
- 不同毛巾之间的边缘接近。
- 拓扑归属不确定。

只有确认属于同一条毛巾、且具有真实连接关系的边缘，才能应用矩形拓扑约束。

不能将空间距离接近直接等同于物理连接。

### 18.1 Length-based Reasoning

在能够可靠估计边缘长度的情况下，利用已知毛巾尺寸提供长短边判断。

需要区分：

- 图像中的二维像素长度。
- 可见边缘曲线长度。
- 实际三维布料弧长。
- 完整物理边缘长度。

对于弯曲、遮挡和透视变化后的毛巾，不能简单根据二维图像中哪条边更长进行分类。

如果未来具有可靠尺度标定、三维信息或多帧观测，可利用已知尺寸约束排除不合理假设。

例如，当一条连续真实边的可靠物理长度估计已经超过短边最大允许长度时，可以将其作为支持长边判断的证据。

但仅看到一小段边缘，不能据此确定它一定是短边。

在 RGB-only 条件下，边长信息主要作为弱约束，不能无条件当作真实物理长度。

### 18.2 Multi-cue Reasoning

未来综合以下证据：

- Texture Matching。
- Edge Length Evidence。
- Template Dimensions。
- Corner Connectivity。
- Topology Consistency。
- Temporal Consistency。
- Feature Confidence。

可以设计一个可配置的评分函数：

Score = w_texture × S_texture
      + w_length × S_length
      + w_topology × S_topology
      + w_temporal × S_temporal

当某种证据缺失时，应降低其权重或不使用该项，而不是强行生成结果。

输出：

- Long Edge。
- Short Edge。
- Unknown。
- Confidence。
- Evidence。

尽可能采用可解释的规则。

例如，当一条边具有较高置信度的短边纹理，并且该边与另一条边连接于同一个真实角点时，可以根据拓扑关系推断另一条边为长边。

### 18.3 Future Temporal Tracking

未来在机器人提起、旋转及抖动毛巾时，持续跟踪：

- Edge ID。
- Corner ID。
- Edge Type。
- Texture Similarity。
- Topology Hypothesis。

通过多帧观测提高识别置信度。

当无法判断时，允许输出 Unknown，并由机器人通过新的观察角度或操作获得更多信息。

## 19. Stage 2 本次交付要求

本次不要求实现完整算法。

只需要：

- 创建 topology 模块接口。
- 创建 template_matching 模块接口。
- 定义 Batch Template 数据结构。
- 定义 Edge Graph 数据结构。
- 保证 Stage 1 输出能够被 Stage 2 使用。
- 创建一个示例 Template 配置。
- 编写 docs/stage2_template_reasoning.md。
- 记录候选算法、假设、局限性及后续实验设计。

不要在本阶段投入大量时间优化 Template Matching，也不要训练长短边分类网络。

# Stage 3: NVIDIA Isaac Lab / Newton Data Generation

## 20. 未来仿真目标

下一阶段计划在公司工作站上配置 NVIDIA Isaac Lab / Newton 相关环境。

未来希望通过物理仿真生成大量具有合理物理结构的白色酒店毛巾数据。

目标包括：

- 创建具有实际尺寸、长宽比、厚度及材料参数的毛巾。
- 布料折叠、揉皱及自碰撞。
- 多条毛巾之间的碰撞和堆叠。
- 随机抓取、提起和释放。
- 随机机器人操作。
- 相机视角随机化。
- 光照、材质和背景随机化。
- Domain Randomization。

如果后续仿真及渲染接口支持，希望自动获得：

- RGB Image。
- Outer Edge Mask。
- Inner Edge Mask。
- Corner Mask。
- Long Edge / Short Edge Mask。
- Instance ID。
- Physical Corner ID。
- UV Correspondence。
- Mesh Ground Truth。
- Visibility / Occlusion。

利用原始 Material Coordinate 或 UV 定义真实边缘及角点，并结合渲染可见性生成标签。

这些数据未来不仅用于当前边缘检测，也可用于：

- 长短边识别。
- 拓扑关系推理。
- Mesh Prediction。
- Cloth Correspondence。
- 双臂操作策略训练。

需要注意，即使采用 NVIDIA 仿真技术，也不能假定不存在 Sim-to-Real Gap。未来仍需通过真实照片、材质匹配、相机参数随机化和真实数据微调进行验证。

## 21. Stage 3 本次交付要求

本次只需：

- 定义统一的 Simulation Dataset Import Interface。
- 保证仿真数据能够转换为 Stage 1 的通用数据格式。
- 预留 UV、Instance ID 和 Mesh 等 Metadata。
- 编写 docs/stage3_isaac_newton.md。
- 记录未来技术验证事项。

不安装任何仿真软件，不运行仿真，不要求生成仿真数据。

# Project Execution

## 22. CLI

建议提供统一命令行接口，例如：

```bash
# 检查环境
python -m towel_features doctor

# AI 图片生成测试
python -m towel_features generate \
    --reference pics/towel_tem \
    --count 5 \
    --dry-run

# 生成初始数据集
python -m towel_features generate \
    --reference pics/towel_tem \
    --count 100

# 自动标注
python -m towel_features auto-label \
    --input pics/generated

# 检查数据集
python -m towel_features validate-dataset

# 启动标注工具
python -m towel_features annotate

# 划分数据集
python -m towel_features split --seed 42

# 启动增强工具
python -m towel_features augment --gui

# 模型训练
python -m towel_features train \
    --config configs/train_unet.yaml

# 模型评价
python -m towel_features evaluate \
    --checkpoint checkpoints/best.pt

# 图片推理
python -m towel_features predict \
    --checkpoint checkpoints/best.pt \
    --input pics/real

# 实时相机推理
python -m towel_features camera --device 0
```

以上命令为建议接口，可以根据实际实现调整。

README 必须使用真实可运行的命令，不允许将尚未实现的功能描述为已经可用。

## 23. 本次执行顺序

请按照以下优先级推进。

P0 — 完整概念验证：

1. 检查环境及参考毛巾图片。
2. 阅读参考论文和相关代码。
3. 创建工程结构。
4. 定义 Label Specification。
5. 实现 AI 图片生成接口。
6. 生成少量图片及近似标签。
7. 验证 RGB 和 Label 的基本对应关系。
8. 尝试扩展至 100 张合成图片。
9. 实现 Dataset 和 DataLoader。
10. 实现传统数据增强。
11. 实现轻量 RGB 特征提取模型。
12. 执行 Overfit Test。
13. 实际训练模型。
14. 对独立测试集执行推理和评价。
15. 保存模型权重及可视化结果。

P1 — 数据迭代及应用接口：

16. 实现标注工具。
17. 集成模型自动预标注。
18. 实现数据增强 GUI。
19. 实现边缘曲线提取。
20. 实现 Inward Direction 和 Grasp Candidate。
21. 实现 Overlay 及独立推理 API。

P2 — 未来扩展：

22. 定义 Stage 2 Template 接口及 Edge Graph。
23. 编写 Stage 2 技术路线文档。
24. 定义 Stage 3 仿真数据导入接口。
25. 编写 Isaac Lab / Newton 后续技术路线文档。

如果本地环境或本次运行预算不足，优先保证 P0 能够完整运行，再继续 P1。

不要因为暂时不能生成全部 100 张图片而阻塞整个训练及推理工作流。可以先使用较少的有效样本完成最小验证。

## 24. 验收标准

第一阶段的最低验收标准：

- 存在实际可用的 RGB 和对应标签。
- Dataset 可以正确加载。
- 数据增强可以运行。
- 模型可以正常训练。
- Loss 能够被实际记录。
- 存在实际生成的 Checkpoint。
- 可以对新的图片执行推理。
- 能够输出 Outer Edge、Inner Edge 和 Corner。
- 可以生成 Overlay。
- 可以通过 GUI 修改并保存标签。
- 可以导入后续真实拍摄的毛巾图片。

额外验收目标：

- 完成 100 张合成毛巾图片。
- 完成自动预标注。
- 完成 AI 数据增强接口。
- 完成实时 RGB 相机推理。
- 完成局部边缘曲线及内侧方向估计。
- 完成 Stage 2 和 Stage 3 的架构接口。

当前不设置固定 IoU 或成功率门槛。

本次的目的首先是建立完整的工程闭环，观察 RGB-only 方案是否有潜力，而不是证明模型已经可以在真实毛巾堆中稳定运行。

## 25. 最终交付

请提供：

- 可运行的项目源代码。
- 实际生成的毛巾 RGB 图片及标签。
- 数据标注工具。
- 传统及 AI 数据增强工具。
- 实际训练的模型权重。
- 训练曲线及测试结果。
- Original / Label / Prediction / Overlay 对比图。
- 安装与使用说明。
- 已完成和未完成任务列表。
- Stage 2 Template Reasoning 设计文档。
- Stage 3 Isaac Lab / Newton 技术路线文档。
- 当前局限性及下一阶段改进建议。

README 使用中文，代码、变量名和注释主要使用英文。

请现在开始检查本地工作目录及运行环境，并实际推进 Stage 1 的概念验证。

不要只向我描述计划。请尽可能执行完整工作流，并通过实际运行结果证明各模块能够工作。