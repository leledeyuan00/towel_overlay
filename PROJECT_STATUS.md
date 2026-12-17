# 开发验证记录

## 2026-12-17：ZJC 现场合成试验

- [对照图](outputs/zjc_composite/overview.jpg) · [运行命令与来源限制](README.md#zjc-现场合成)。Linux、Python 3.11、CPU，按两个训练专用场次的 10 帧校准背景和夹爪遮挡。200 张分别来自 200 个 V9 训练姿态，五种视图各 40 张，其中 114 张没有可见角点标签。图像层合成，未模拟夹持受力，不是人工真值。
- 逐图检查 RGB 哈希、实例范围、夹爪遮挡、忽略区及标注往返。全局图平均忽略 92.5%，左右手张开为 59.8% 和 22.2%，左右手夹持各约 1.9%。初版全局上方模糊范围过大，已缩至人员面部附近。右手接近时仍可能出现不自然的悬空边缘，夹持处缺少受力拉伸；背景种类少，不能单独训练或用于评估。
- 亮度检查：两个场次各按帧号等间距取全局 20、左手 40、右手 40 张；V10 训练分区用 NumPy default_rng(1217) 无放回抽 200 张；新合成取全部 200 张。OpenCV RGB 转灰度，逐图计算灰度小于 64 的占比再平均，三组依次为 59.22%、7.16%、50.23%。实拍与合成共享背景来源，仅反映外观统计，不能推断识别精度。
- `PYTHONPATH=.cache/mcap xvfb-run -a .venv/bin/python -m unittest discover -s tests`（临时 Xvfb 在 PATH）129 项，117 通过、12 跳过。新增遮挡角点、实拍忽略区、分辨率与夹持位置测试。

## 2026-12-17：ZJC 现场 RGB 导出

- Linux、Python 3.11、mcap 1.3.1、mcap-protobuf-support 0.5.4、protobuf 7.37.0。按 [README 命令](README.md#现场-mcap-转图片) 本地导出 50 段、218 个分片。未修改原始录制，不导出深度或控制数据，不产生标注或训练样本划分。
- [原图目录](outputs/zjc_rgb/) 中全局 640×480 共 19585 张，左手和右手 848×530 分别 19584 和 19575 张。共 58744 张，约 5.80 GiB，逐帧解码和各机位记录时间校验通过，CSV 路径与原图文件集合一致。另有 150 张抽样副本及 [预览](outputs/zjc_rgb/overview.jpg)。
- CSV 涉及 216 个分片。另两个分片（`ZJC_FULL_1117/scene_0003` 和 `ZJC_FULL_1118/scene_0007` 各自的 `*_2.mcap`）核查索引均无 RGBD 消息。三机位异步，不截断对齐。
- `PYTHONPATH=.cache/mcap xvfb-run -a .venv/bin/python -m unittest discover -s tests`（本机临时 Xvfb 在 PATH）126 项，114 通过、12 跳过。新增测试覆盖跨分片、异步相机、原始字节保留、拒绝覆盖及时间戳错误时不发布残缺结果。

## 2026-12-17：局域网网页标注器

- 网页工具增加 `A/F/C/E/R` 和空格，支持按工具切换光标。仅画布或页面主体聚焦时响应，重复选择当前工具保留未完成的点。首次检查发现窄屏按键标记挤到图标旁，已在 800 px 及以下隐藏标记。
- Linux 本机运行 `env PYTHONPATH=/tmp/towel-web-check .venv/bin/python -m tests.web_annotation_check --out /tmp/towel-shortcut-check --chrome /usr/bin/google-chrome`，桌面 1366×820 和触屏模拟 390×844 均通过。桌面验证四种工具光标解码、输入框与选择框保护、长按翻转和空格完成，保存请求中的三点折线方向为 -1，圈擦为三点、全部图层。两种视口的临时样本均通过校验，未改现场标注或原片。
- 新增 [网页入口](docs/web_annotation.md) 和 `annotate-web` 命令。默认仅监听 127.0.0.1；局域网用 `--host 10.130.1.10`，随机配对码保护，不提供公网认证。浏览器与 Tk 共享数据格式，服务端重新栅格化，带版本摘要冲突保护，批量预标不开放。
- Chrome 1366×820 与 390×844 实测通过：切图、叠加/标签视图、画线、角点、忽略区、连续橡皮、圈选擦除、撤销重做、V10 单图预标、保存、审核和重载。临时数据根 `data.validate` 通过。未修改 `pics` 原图，未创建人工真值。
- 使用临时 systemd 服务在 `10.130.1.10:8765` 验证：无配对码 HTTP 401；过期版本保存 HTTP 409；完成后已停止服务。截图见 `outputs/web_check/1366.png` 和 `390.png`。

## 2026-12-15：V10 分层合成正式批次

- [实验记录、配置、失败与复现](docs/v10.md) · [数据索引](outputs/isaac_v10/INDEX.md) · [实拍对照](runs/v10/eval/real.jpg)。新增 `--scene layered`，按 V9 原姿态隔离后合成七类场景，814 个独立原姿态，10000 张不同 RGB，包含 4000 张多条遮挡和 1500 张困难负样本。未新增物理仿真或人工真值。
- RTX 4090 分批微调 V9，7000/1500/1500，10 轮中第 9 轮最佳，训练峰值分配 3.88 GiB。首次评估被中断，resume 完成。合成测试外带/内带/角区 F1 为 .677/.585/.607，原单条 V9 测试为 .802/.722/.761，后者略有退步。密集堆仍有误报与漏角，保留默认权重。
- Linux Xvfb 全套 124 项，112 通过、12 跳过；V10 实际权重 CPU 标注窗口隔离复测通过，未更改原片。分步操作见[手册](docs/pipeline.md)。

## 2026-12-15：分步流水线与 GPU 按批加载

- [可交接的命令、环境与失败处理](docs/pipeline.md)。新增 doctor、generate、train、evaluate、status、resume。导出有逐帧凭据，审核先写临时数据集，按来源划分后只增强训练组。训练使用 DataLoader、磁盘变体缓存、批量 CUDA 传输和逐轮断点，避免将整个数据集装进显存。
- 已用 4090 完成 [100 张新单条姿态](outputs/isaac_v10_smoke/INDEX.md) 的生成、训练、评估，主动中断第 16 轮后从第 17 轮续至 35，batch 14 峰值分配 2.03 GiB。[15 张仿真测试](runs/v10_smoke/eval/comparison.json) 结果低于 V9，[实拍](runs/v10_smoke/eval/real.jpg) 密集堆仍有误报。20 张独立复测通过，单进程两轮候选 F1 为零。均不作为正式权重。10000 张仅通过环境预检，未正式跑；未混入多条堆叠数据。
- `env PATH=/tmp/towel-xvfb-oTQePP/usr/bin:/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 xvfb-run -a .venv/bin/python -B -m unittest discover -s tests -v` 共 120 项，108 通过、12 跳过；`env PXR_WORK_THREAD_LIMIT=4 .cache/usd/bin/python -m unittest tests.test_plush_export -v` 两项通过。

## 2026-12-15：现场预标与 V9 候选

- [训练、对照、命令与失败案例](docs/prelabel_v9.md)。4090 从 ImageNet 初始化训练 ResNet18 U-Net，只用 700 张 V9 训练原图和 700 张训练衍生图。第 21 轮最佳，验证损失 0.15594。150 张仿真测试图按 GUI 预标处理后外带、内带、角区像素 F1 分别 0.825、0.746、0.775。未覆盖默认模型。
- [六张实拍](runs/prelabel_v9/gui/real.jpg) 只看效果。密集白毛巾堆误报较多，不能推断实拍准确率。未添加人工真值，未改原片或仿真标签。
- [现场手册](docs/field_annotation.md) 增加分组、训练与盲标分工、擦除与忽略示例。5 连续擦、8 圈选擦，默认全部层；支持单张重新预标、确认整图替换、撤销，批量和命令行只预标未标注图。Linux Tk + Xvfb 全套 106 项，94 项通过、12 项跳过。[CPU 实拍复测](outputs/annotation_check_v9/check.json) 通过。对照脚本首次添加 GUI 模式时缺少拼图参数，补齐后评测与测试通过。未在 Windows 实测。

## 2026-12-15：V9、现场工具与模板验证

- [新增 1000 个姿态](docs/plush_v9.md)。1287 个候选保留 1000 个不同中面与不同 RGB，525 个近景，239 张全部材料角在画内且遮挡。三通道仿真标注保留待审核状态，按独立来源划分 700/150/150。ZIP 回读 1000 张且 CRC 正常。未替换权重。
- [现场标注复测](docs/field_annotation.md)。Linux Xvfb + Tk 用两张实拍隔离测试保存、切图、重开、审核、预标和修正。阻止未标注样本经剔除后错误通过审核；修改预标保留初始来源，退回待审。无新增人工真值，未改原片。Windows 命令未在本机执行。
- [模板判边](docs/template_edges.md)。V8 种子 43 权重，V5 测试 18 张：420 个预测片段中 264 个可判，241 个正确；全部可见外边按 6 px 邻域正确覆盖 62.0%。5 张实拍可判 21/70，缺乏独立人工真值。短边漏判和误判突出。
- 主环境 `env PATH=/tmp/towel-xvfb-oTQePP/usr/bin:/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 xvfb-run -a .venv/bin/python -B -m unittest discover -s tests -v` 共 97 项，85 通过、12 个可选项跳过；独立 USD 环境另测 `tests.test_plush_export` 两项通过。

## 2026-12-14：V8 实景增强与固定尺寸推理

- [复现与限制](docs/field_v8.md)。V5 原训练 84 张加 1008 个变体，仍为 42 个独立姿态，验证和测试各 18 张未变。三种子平均外边/内边/角点 F1 为 0.8474/0.7637/0.7319。无角误报减少，角点平均漏检从 2.67 升至 6。实拍仅定性，堆叠仍难识别。
- RTX 4090 实测 FP16 与 CUDA Graph，固定 1440×1080 输入、448 模型，热态中位数原路径 5.61 ms，优化后含回传 2.87 ms，GPU 输入输出 1.32 ms。未测试相机和下游并行负载。
- 主环境 86 项中 76 通过、10 个可选依赖跳过。CUDA 环境本轮 7 项相关测试通过，含图重放、非方形图预处理、增强和新旧样例一致性。原始照片和默认权重均未改动。

## 2026-12-14：V7 纯 V5 训练

- [方法、环境、命令和逐次指标](docs/v5_training.md)。仅用 V5，固定 84/18/18 张，分别是 42/9/9 个独立姿态。RTX 4090 实跑两种架构各 3 个种子、各 35 轮。沿用来源、审核状态和三通道 ignore 规则，仿真标签均待审。原推理权重未改动。
- 外边、内边、角点测试像素 F1 均值：ResNet18 U-Net 为 0.8530/0.7645/0.7405，加入冻结 DINOv2-S 为 0.8627/0.7763/0.7101。后者在种子 44 的角点表现明显退化。实拍 6 张仅可视化，白底漏边、画面边缘误检和多条堆叠漏检突出。
- 首次汇图因查找未参与实验的 piles 目录而中断，已使该组可选并从已保存的权重重新完整评测。主环境 79 测试中 70 通过、9 项可选依赖跳过，CUDA 环境本次 7 项相关测试均通过。

## 2026-12-14：V6 只拍落地毛巾堆

- [预览](outputs/isaac_v6_piles/overview.jpg) · [本机命令与局限](docs/piles.md)。RTX 4090，NVIDIA Warp 1.8.2 XPBD 求解，Isaac Sim 6.2 RTX 采集。10、20、40、70、100 条各 4 次独立落堆，20 张 640×640 的单帧 RGB。绿带 7 张、黑带 7 张、白桌面 6 张。没有滚筒、篮筐或中间过程。旧过程试拍单独存放，未混入。
- 所有粒子都已出筒，20 组终态通过离地高度和速度检查。回投最大误差 0.0000132 像素，20 组 RGB 和实例采集通过哈希及去重检查。11 张至少有一条毛巾完全遮挡。低模终态抽检未见穿地或退化面，但有同布穿插命中 475、跨布命中 1984，不能当作无穿模仿真或人工真值。未导入训练集。

## 2026-12-14：V5 烘干后形态

- [实拍对照](outputs/isaac_v5/reference.jpg) · [120 张图索引](outputs/isaac_v5/INDEX.md) · [命令与筛选条件](docs/tumble.md)。不沿用平行卷或保形弹簧。试验发现仅用初速度容易摊平，持续聚拢易形成细碎皱褶，最终用不等长斜翻边、短时聚拢、自由下落与自接触。保留 60 个独立终态，松散、包角、聚团各 20 个，平均最高点分别 3.89、4.54、6.42 cm。比实拍仍显薄，部分边界偏直。
- 同 V4 的 RTX 4090、Warp 1.8.2 和 Isaac Sim 6.2 环境。正式生成拒收 145 次：露角 95、过平 18、过散 16、伸缩 9、过紧 7。回读 60 组轨迹和终态，伸缩范围 0.9230 至 1.0674，终态未检出穿地和自交。第 022 组轨迹中有约 0.011 mm 的短暂穿地，未输出该中间状态。
- 120 张 640×640，三种背景各 40 张，最大回投误差 0.0000141 px，实例归属最低一致率 99.9991%。严格无角 40 张（包角 39，聚团 1）；第 098 帧有一个可见尖端缺少足够像素支持，未作角点监督。共 47 个 ignore 像素，按来源分割 84/18/18。两份 ZIP 的 CRC 校验通过，数据待审，未训练。
- 主环境 `xvfb-run -a .venv/bin/python -B -m unittest discover -s tests -v` 60 项中 54 通过、6 项缺可选环境跳过。Warp 环境 `-m unittest tests.test_stack_quality tests.test_tumble -v` 12 项通过，USD 环境 `-m unittest tests.test_stack_export tests.test_isaac_export -v` 4 项通过，覆盖跳过项。

## 2026-12-14：V4 物理落体

150 组物理终态、300 张双视角渲染，[复现命令、错误与验收](docs/stack_physics.md)。移除篮筐；单卷与双卷依赖平移保形约束，外观太规整，仅作历史对照。第 111 组中间时刻曾短暂穿地，末帧已恢复。未与 V5 合并。

## 2026-12-14：V3 实机渲染

- 用户确认 EULA 后在 Ubuntu 24.04.5、RTX 4090（24564 MiB）、驱动 620.73.04 上运行。Python 3.11 / Isaac Sim 5.1 在空场景和 Xvfb 下均出现 RTX SceneDB 初始化崩溃（139），未更换驱动。迁移至独立 Python 3.12.3 / Isaac Sim 6.2.0.0 精简环境，通过 KitApp 自定义静态渲染配置完成。[安装及复测命令](docs/isaac_render.md)。未启动布料物理求解或训练模型。
- [100 张总览](outputs/isaac_v3/overview.jpg) · [逐图查看](outputs/isaac_v3/INDEX.md) · [验收](outputs/isaac_v3/audit.json)。实际模式 RealTimePathTracing，灯光曝光 +9 EV，每次采集 3 个子帧、静态场景每帧采集 3 次取最后一次，不是离线 32 spp。5 类形变各 20 张，640×640，均 pending，沿用 V2 划分 70/15/15。先检 5 张，最低轮廓 IoU 1.0；100 张平均 0.999999684、最低 0.999992066，5 个差异像素已忽略。该分数只比较毛巾轮廓，并非三类分割精度。
- 失败记录：初始曝光过暗；自发光校准层在 [002 翻折背面](outputs/isaac_v3/trial_emission/silhouette/002.png) 失效，正式结果改用 Replicator 同帧 [实例 ID](outputs/isaac_v3/silhouette/002.png)。部分扭转与悬垂图如 [044](outputs/isaac_v3/rgb/044.png) 看似悬空；零厚度单条网格和近似法线不能模拟纤维、重力接触或真实堆叠。
- 用 `/tmp/sculta-probe-9Z4S0qsJ/.probe/bin/python -m docs.isaac_export` 导出 100 个场景和 100 个校准层。[清单](outputs/isaac_v3/scenes.json) 对应 V2 复跑的 100 个场景，检查两组共 490200 个顶点，最大回投坐标偏差 0.000039 px。未改变原图、旧训练集或模型。
- 主环境通过 36 项测试，跳过需要 pxr 和 Maillage 的 1 项；该项在独立导出环境单独通过。离线测试覆盖 USD 折叠网格回读、模拟校准图拒绝错位、重复图片防护及继承划分，不等于 GPU 采集结果。

## 2026-12-14：V2 网格合成与复跑

按 [AGENT-V2.md](AGENT-V2.md) 先验收 20 张再扩至 100 张。两次独立运行的根目录分别为 [首轮](outputs/mesh_v2) 和 [复跑](outputs/mesh_v2_rerun)。两轮 100 张 RGB、400 张掩码、彩色标签、叠加图、标注、元数据、网格和划分逐字节相同，不能合并当作 200 个样本。未修改原始照片、旧数据集、模型结构或权重。没有上传照片、调用图片 API 或运行物理仿真。

**依据。** 本机现有 12 张参考图。新增平铺图四角的平均投影长宽比为 1.398:1，取 0.56×0.40 m，长边缝线内移 5 mm，短边 10 mm，均为假设而非尺寸标定。平铺图与 221050 局部毛圈、包边纹理去光照后组成 [贴图](outputs/mesh_v2_rerun/atlas.png)。[模板](outputs/mesh_v2_rerun/topology.json) 固定 57×43 顶点、4704 三角面，按材料弧长弯曲或扭转。真实缝边、角点由材料 UV 和可见面决定，不沿图像外轮廓描边。

|检查|20 张试验|100 张含首批|
|---|---:|---:|
|每种形变数量|4|20|
|有多层投影的图|5|27|
|可见角 / 物理角|79 / 80|394 / 400|
|网格边长比范围|0.96866 至 1.06664|0.96185 至 1.06664|
|独立射线数|800|4064|
|旧轮廓提案 F1：外边、内边、角点|0.607、0.507、0.260|0.596、0.488、0.258|

[20 张审计](outputs/mesh_v2_rerun/audit/check_20.json) · [100 张审计](outputs/mesh_v2_rerun/audit/check_100.json)。所有网格单连通、边长比在 0.92 至 1.08 内，最小面面积 2.4593×10⁻⁵ m²，未检出退化、自交或穿桌。20 次折叠及 7 次悬垂有多层投影。独立射线最大深度差 2.22×10⁻¹⁶ m、UV 差 3.33×10⁻¹⁶，抽查的两条带分类无差异。几何压力测试另对五类分别取种子 0 至 199，仅检查网格，1000/1000 通过。

**失败和限制。** [006](outputs/mesh_v2_rerun/audit/page_02.jpg) 的旧轮廓提案沿褶皱误标，[012](outputs/mesh_v2_rerun/audit/page_03.jpg) 漏掉内部可见边，[019](outputs/mesh_v2_rerun/audit/page_04.jpg) 悬垂时 C1 被遮住，新标签保留 3 角。斜视时角点投影可能断裂，对可见角少于 4 像素或连通域数不符的视角重采样；100 张中 4 张共重选 5 次。旧轮廓提案只用同一批 RGB，不使用视觉描线；其 ignore 占 4.91%，按未提出候选处理，以全图合成标签统计微平均 F1。这个比较不代表现场精度。

**训练接口。** 100 张均为 simulation/pending，按独立场景划分为 70/15/15，无增强。原有 [best.pt](checkpoints/best.pt) 在 [15 张留出图](outputs/mesh_v2_rerun/audit/baseline_model.json) 上以 384 输入、阈值 0.5 复测，外边、内边、角点 F1 为 0.735、0.639、0.234，两轮除延迟外指标相同。角点 54 个匹配，平均误差 8.34 px，漏 6 个，多 8 个；预测角区 89032 像素，目标 14170 像素。旧标签常用完整圆盘，当前是限于可见材料的角邻域，需先统一口径。这些图共享同一贴图、单条零厚度布，缺少真实堆叠、接触和相机噪声。

**外部方案。** [接口实测与复现](docs/v2_references.md) · [Maillage 试渲染](outputs/maillage_v2/comparison.png)。Sculta 的厚片和形变测试出现重细分、预展开 UV 丢失。Maillage 0.7.0 规则浴巾网格补两行顶点后能接入；平铺和局部折叠相对本地同尺寸模板的三类标签差均为 0 像素。其程序纹理可采样，但本次纯色样例缺少实拍针脚细节。两张检查图未进入训练集。

**实测命令。** Linux x86_64、Python 3.11.18、NumPy 1.26.4、OpenCV 4.6.0.66、PyTorch 2.5.1+cpu、torchvision 0.20.1+cpu。复跑使用下列参数，首轮去掉目录后缀 `_rerun`。Tk 9 在空图时查询下拉框报错，已将空图检查提前，临时 Xvfb 下 34/34 测试通过。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=.venv/bin/python
root=outputs/mesh_v2_rerun
$py -m towel_features doctor
$py -m towel_features generate-mesh --root "$root" --count 20 --seed 42
# 读回首批并检查四页对比图后扩容
$py -m towel_features generate-mesh --root "$root" --count 100 --seed 42
$py -m towel_features split --root "$root" --source simulation --seed 42
$py -m towel_features evaluate --root "$root" --checkpoint checkpoints/best.pt --device cpu --output "$root/audit/baseline_model.json"
$py -m towel_features validate-mesh --root "$root"
env PATH=/tmp/towel-xvfb-oTQePP/usr/bin:/usr/bin:/bin xvfb-run -a .venv/bin/python -B -m unittest discover -s tests -v
```

这些目录已有划分，重新生成请换空目录。临时 Xvfb 路径只适用于本次环境，已有显示器时直接执行 unittest。下一步建议实测尺寸、增加实拍材质与多层遮挡案例，按拍摄批次隔离实拍测试集。

## 2026-12-13：原始 Stage 1

原始任务见 [AGENT.md](AGENT.md)。Stage 1 已完成一轮 RGB-only 概念验证，已在本机跑通数据生成、预标注、修正、划分、增强、训练、评价和推理。**当前最明显的限制是浅色背景和白毛巾堆上的漏检，以及相邻布料的归属不清。** 不应直接用于机器人控制。

[结果总览](outputs/overview.jpg) · [全部逐图对比](outputs/INDEX.md) · [模型权重](checkpoints/best.pt) · [复现步骤](README.md)

## 实际数据

|来源|数量|使用情况|
|---|---:|---|
|Codex 内置 image_gen|100|70 训练，15 验证，15 测试|
|传统增强|70|每张训练原图派生 1 张，全部进入训练|
|本地参考照片|6|单独观察跨域效果，未进入训练、验证或合成测试|
|合计|176|RGB、二值层、矢量或栅格标注、叠加图和来源校验通过|

- 内置工具使用 `pics/towel_tem/20261213-221014.jpg` 作为织物外观参考。先生成 3 张并检查 [初始叠加](runs/trial.png)，随后生成 97 张。按提示词为 10 张近似平铺、25 张揉皱、25 张折叠、20 张小堆叠和 20 张复杂堆叠。实际画面中数量与外观可能偏离提示词，99 张为 1254×1254，1 张为 1448×1086。存在重复构图倾向，像素去重不能排除视觉相似。详见 [原图](pics/generated) 和 [提示词](runs/generation.json)。
- 本地未检测到 OPENAI_API_KEY，额外付费 API 请求 0 次。内置工具生成结果与 Python 后端分开记录。后端已完成离线计划、模拟响应、重试、去重、续传和预算测试，未验证真实 API 账单。
- 106 张原图中，78 张使用轮廓启发式伪标签，28 张按图像视觉判断绘制或补正可见边段，其中 22 张为合成图、6 张为参考照片。所有标签仍为 pending，未经人工逐像素审核。未观察到的部分按需用 ignore 排除。合成测试集有约 69.94% 像素参与评价。不同场景监督密度不同。
- 掩码从结构化标注生成，光照和噪声只改 RGB。标注更改后旧增强图会被检测为过期。按祖先 ID 分组、种子 42。保留 [划分快照](runs/split.json)。本轮只按独立生成的场景划分，共享织物参考，不能据此评估陌生批次、机位或拍摄现场上的泛化。

## 训练及评价

本机为 Windows build 26200，Python 3.10.7，RTX 3070 Ti Laptop 8 GiB。系统 Python 的 torch 原为 CPU 版，NumPy 2 与 OpenCV 4.6 不兼容。项目的 .venv 已独立安装 torch 2.5.1+cu121、torchvision 0.20.1+cu121、NumPy 1.26.4 和 OpenCV 4.6.0.66。复查时 4.11 的折线栅格化与已有标签有少量像素差异，已固定训练所用版本，未放宽逐像素检查。

1. 用 2 张训练图在 CPU 运行 24 轮过拟合检查，160×160、batch 2。训练损失 0.927912 → 0.564806，同两张图的评估模式损失降至 0.555871。[日志](runs/overfit/history.json) · [曲线](runs/overfit/loss.png) · [权重](checkpoints/overfit/best.pt)。这仅验证梯度和数据流。
2. 正式运行用了 ImageNet 初始化、ResNet18 U-Net、约 1251 万参数，384×384、batch 6、混合精度、AdamW、加权 BCE 与 Dice。配置上限 35 轮，验证集连续 10 轮未改善，在第 24 轮停止。第 14 轮验证损失最低，为 0.426244。第 24 轮训练损失 0.149033，验证损失回升到 0.488605，存在过拟合。[配置](runs/config.json) · [逐轮日志](runs/history.json) · [曲线](runs/loss.png) · [续训权重](checkpoints/last.pt)。
3. 使用最佳权重在独立 15 张合成场景上评估。阈值 0.5，恢复到原始大小，在非 ignore 像素做微平均。边界容差为 3 像素。以下为未经画框抑制的网络输出。[首次测试](runs/test.json) 与 [复测](runs/recheck.json) 各类分数一致。

|类别|Precision|Recall|F1|IoU|Boundary F1|
|---|---:|---:|---:|---:|---:|
|外边|0.628|0.711|0.667|0.500|0.485|
|内边|0.604|0.702|0.649|0.481|0.422|
|角点|0.568|0.738|0.642|0.473|0.232|

首次测试单图平均 26.61 ms，中位 24.16 ms，含缩放、前向、还原，不含磁盘读写、几何和叠加。角点取至少 4 像素的连通域中心，以图像对角线 5% 为上限一对一匹配。29 个匹配角点的平均中心误差为 8.07 px，另有 4 个漏检、28 个未匹配预测。伪标签也可能漏掉实际可见的角，未匹配预测不全是已证实误检。

## 功能与失败案例

- [20 项自动测试](runs/unittest.log) 通过。Tk 隐藏窗口测试覆盖录入、折线、角点、拖动、撤销恢复、擦除、保存和重载、审核、批量预标注、增强预览、尺寸不匹配与小屏布局。另用真实权重执行过单图 GUI 预标注。尚未进行长时间人工操作验收。
- 比较 [平铺](outputs/test/img_2145c26a22791990.png/comparison.png)、[折叠](outputs/test/img_2a0fb13ad798de10.png/comparison.png) 和 [密集堆叠](outputs/test/img_761709da7a1696b9.png/comparison.png)。外轮廓通常比层间真实缝边更容易被预测，箱沿、输送带和折痕可形成伪边及伪角。配对使用局部法线和同一内边连通域的支持，不能证明两条带属于同一毛巾。
- 浅色背景上的 [画框误检前后对比](runs/frame_comparison.jpg) 显示，默认过滤与画框相接的窄带后，首张参考照片的候选由 8 个降至 5 个，但真实长缝边仍有漏检。过滤也会影响靠画框的真实边。照片 221053 未找到可靠方向，返回 0 个候选。多毛巾参考照片中部几乎没有检出可用缝边。详见 [全部 6 张对比](outputs/real.jpg)。没有真实抓取成功率或现场精度结论。
- 单图、批量、局部几何 JSON、[224 像素示例](outputs/overlay_224.png) 和 [短视频推理](outputs/video/smoke_overlay.mp4) 可用。视频输入为测试图拼成的 15 帧片段，已读回 15 帧。camera 入口用本地视频替代采集设备回放了 3 帧，尚未连接实体 USB 相机测试延迟和稳定性。
- [Stage 2](docs/stage2_template_reasoning.md) 的模板、边图与协议已做转换测试，不包含长短边识别。[Stage 3](docs/stage3_isaac_newton.md) 的导入适配器已通过数组往返测试。未安装仿真软件，未运行仿真或训练 VLA。

## 建议下一轮

1. 先采集固定机位和腕部机位的真实场景，按拍摄序列和批次隔离测试集。人工标注白底、投影、层间遮挡、传送带、缝边与折痕相邻的困难样本，保留明确的负例。
2. 对比仅伪标签、人工复核后、再加入真实微调的结果。固定测试集，另记录内向夹角、未知方向比例、误连接率和候选覆盖率。按验证集调阈值，单独报告画框过滤的收益和损失。
3. 再对 USB 相机端到端帧率、帧间稳定性和 224 像素输入的标记可见度做验收。收集实测长短边特写和模板尺寸后，再评估规则推理。
