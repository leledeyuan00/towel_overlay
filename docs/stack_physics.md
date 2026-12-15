# V4 毛巾重力下落、堆叠与遮挡

[300 帧索引](../outputs/isaac_v4/INDEX.md) · [代表帧](../outputs/isaac_v4/overview.jpg) · [三条毛巾落体视频](../outputs/isaac_v4/drop_preview/drop.mp4) · [时间对照图](../outputs/isaac_v4/drop_preview/keyframes.jpg) · [逐帧审计](../outputs/isaac_v4/audit.json)

V4 在本机 RTX 4090 上用 Warp 离线计算布料运动，再由 Isaac Sim 渲染静态网格。共 **150 组物理状态、300 张 640×640 RGB**。每组两张图共享末帧几何，改变相机和背景，不能视作两次独立下落。黑色传送带、绿色传送带、白桌各 100 张。

**适用范围：** 150 组末帧均通过几何与速度检查，但运动中确有一次采样到短暂穿地。单卷和双卷靠跟随平移的形状约束维持，过于规则，保留为遮挡测试和历史对照，不代表毛巾自然落下后自行卷起的效果。所有标签均为待审核的合成标签。

## 产物与编号

|类型|物理组数|每组条数|渲染帧数|全部角尖被遮挡的帧数|
|---|---:|---|---:|---:|
|普通下落 `drop`|100|1、2 或 3|200|1|
|深褶 `crumple`|20|1|40|7|
|单卷 `roll`|10|1|20|2|
|双卷 `double_roll`|20|1|40|40|
|合计|150|共 270 条|300|50|

- [物理目录](../outputs/isaac_v4/physics)按组编号 `000` 至 `149`。`NNN.json` 记录种子、尝试次数、拒绝原因、求解参数和末帧质量；`NNN.npz` 中 `xyz` 的形状是 `[N,2451,3]`，`trajectory` 是 `[T,N,2451,3]`，含初始姿态，每 0.1 秒采样一次，单位为米。全部 150 组的 `xyz` 与 `trajectory[-1]` 完全相同。
- [场景清单](../outputs/isaac_v4/scenes.json)按渲染编号 `index = 2 * stack_id + view` 排列，`view` 为 0 或 1；`index % 3` 对应黑带、绿带、白桌。`scenes/` 为 USD，`captures/` 记录输入和输出校验值，`rgb/`、`instances/`、`silhouette/` 分别为 RGB、实例编号和前景掩码。
- [全部 RGB](../outputs/isaac_v4/rgb_300.zip)包含[后 100 张困难样本](../outputs/isaac_v4/folds_100.zip)以及[严格无角的 50 张](../outputs/isaac_v4/no_corners_50.zip)。后两包有重叠，不能相加。另有[无角示例](../outputs/isaac_v4/no_corners.jpg)。
- 落体视频使用单独的 [002 组](../outputs/isaac_v4/physics/002.json)，三条毛巾同时释放，固定斜视相机、绿色带面，从 0 到 3.0 秒共 31 个采样时刻，按 10 帧/秒原速播放。视频帧不计入 300 张静态图，也不加入划分。

## 物理模型

### 网格与求解

[固定拓扑](../towel_features/cloth.py)沿用 V2 的材料坐标和三角网格，尺寸假设为 0.56×0.40 m，57×43 个顶点、4704 个三角面。变形不改顶点顺序、UV、缝线或四个材料角的身份。尺寸、刚度和阻尼未按实物标定；[Maillage 对照](v2_references.md)与 V4 求解器是不同环节。

[下落脚本](stack_drop.py)把同组毛巾加入同一个 Warp 1.8.2 模型，Z 向上，水平地面为 `z=0`。在 `cuda:0` 上用 `warp.sim.VBDIntegrator`，开启 `handle_self_contact=True`，同时处理自身和不同毛巾之间的接触。每个 CUDA 图执行 10 个子步，每 6 次执行保存一个时刻。以下为普通下落的配置：

|参数|取值|
|---|---|
|重力、时间步、每步迭代|−9.81 m/s²、1/600 s、5 次|
|面密度、三角面参数|0.4 kg/m²，`tri_ke=320`、`tri_ka=320`、`tri_kd=1e-5`|
|弯曲与速度衰减|`edge_ke=0.006`、`edge_kd=1e-5`；每子步速度乘 0.997|
|粒子半径、软接触半径、接触裕量|2.0、2.8、4.0 mm|
|软接触参数|`contact_ke=450`、`contact_kd=0.0001`、摩擦系数 0.55|

最长模拟 5 秒。从 1 秒起，若所有顶点速度的均方根小于 0.045 m/s，且最高点低于 0.15 m，就提前结束。该条件只看采样时刻，不等于完全静止。背景和护栏在导出 USD 时才加入，物理模型只有静止平面，没有移动带面、滚轮或护栏碰撞。

### 释放方式与姿态偏差

- **000 至 099：** 种子 94，按 `1,2,3,2,3` 循环，共 20 组单条、40 组双条、40 组三条。初态从起皱、悬垂、局部折叠、波浪中抽取，局部折叠权重加倍。随机旋转和横向偏移，最下层离地 45 至 100 mm，层间竖直间隙 25 至 70 mm。各层初速度为零，同时释放，不是上一条静止后再放下一条。
- **100 至 149：** [困难姿态脚本](stack_hard.py)使用种子 174，循环生成双卷、单卷、深褶、双卷、深褶。以 10 mm 的材料步长先构造截面，再加沿宽度的扭转和随机姿态。初态有自交或边长比超出 0.92 至 1.08 即重采。深褶截面约 2.6 至 4.2 个周期，离地 45 至 120 mm，`edge_ke=0.00025`，无卷形回复约束。末帧最高点须达到 25 mm。
- **卷形的额外约束：** 单卷和双卷从螺旋形或两端相向的预卷形状释放，离地仅 5 至 18 mm，`edge_ke=0.002`，每子步速度乘 0.975，末帧最高点须达到 40 mm。令 `r` 为预卷顶点，`q` 为当前顶点，先求平均位移 `d = mean(q - r)`，再给每个顶点增加速度 `dt * 3200 * (r_i + d - q_i)`。模板随整体平移，没有钉死某个世界坐标，但会抵抗自由转动、摊开和局部变形。因此不能将这 30 组归为无约束重力堆叠。

每组最多尝试 30 次，随机数由 `[seed, index, attempt]` 派生。本批 117 组首次通过，33 组发生重试，最多重试 4 次。共拒绝 61 个候选：边长比超限 53、地面或高度条件不符 5、初态不合格 2、越过侧界 1。例如 [004 组](../outputs/isaac_v4/physics/004.json)首次的最小边长比约 0.8965，低于 0.92。下列统计只计最终保留的候选。

## 末帧验收与中途穿地

[独立质量检查](../towel_features/stack_quality.py)对末帧分别做单布自交和跨布三角面相交测试，检查有限值、退化面、边长、接地、边界及速度。验收要求最低点不低于地面、最高点不超过 0.18 m，横向满足 `abs(x)<0.515 m`、`abs(y)<0.465 m`，速度均方根小于 0.06 m/s，边长与平铺参考之比在 0.92 至 1.08 之间。

至少有一条毛巾最低点距地面不超过 12 mm，多条毛巾的接触图须连通。接触图以不同毛巾顶点间距小于 12 mm 为边；自接触另要求这对顶点在平铺材料中相距至少 40 mm。**近邻顶点对是接触的几何代理，不是碰撞冲量或穿透次数。** 求解器的软接触半径、验收的近邻距离、相机遮挡深度是三个不同量。

|保留组的实测项|结果|
|---|---|
|模拟时长|1.0 至 3.8 s，共 270.4 s；10 Hz 含初态共 2854 个时刻|
|末帧几何|150/150 组满足接地条件；未检出退化面、单布自交或跨布相交|
|末帧接触|148 组有非局部自接触；80/80 组多条毛巾有跨布接触|
|末帧全局范围|边长比 0.920006 至 1.076222；顶点高度 0.119 至 97.666 mm；最大速度均方根 0.04444 m/s|

**已确认的失败案例：** 逐组检查留存轨迹，在 [111 组单卷](../outputs/isaac_v4/physics/111.json)的 `trajectory[5,0,1599,2]` 发现一个顶点在 **t=0.5 s** 处低于地面约 **0.131 mm**。到 t=1.0 s 末帧，最低点已回到地面以上 0.745 mm。该组对应 RGB [222](../outputs/isaac_v4/rgb/222.png) 和 [223](../outputs/isaac_v4/rgb/223.png)，不是第 111 张 RGB。2854 个采样时刻只发现这一个负高度顶点；每两次保存相隔 60 个求解子步，不能排除未记录时刻的穿地，也没有逐子步验证自交或跨布穿透。不能据末帧结果宣称全程无穿模。

## 渲染、可见性与标签

[场景导出](stack_export.py)复用 [V2 贴图](../outputs/mesh_v2_rerun/atlas.png)和 [USD 材质](isaac_export.py)，对每条毛巾建立独立的双面网格 `/World/Towel_0` 等。普通组用正交俯视和斜视；困难组从两侧的候选视角中优先选遮挡角尖较多者，以射线深度差大于 2 mm 计数，双卷要求两个视角均遮住四角。用 `camera_bases` 固定相机基向量，按投影范围让最长边约占画幅 70% 至 83%。这会人为增加困难角度的比例，尤其是双卷的 40 张全无角，不能用来估计现场遮挡率。

[Isaac Sim 渲染](isaac_render.md)使用 6.2.0.0、无界面 Kit、`RealTimePathTracing`，主光和补光增加 9 EV。同一渲染产品采集 RGB 和实例编号，物理轨迹不在渲染端重新求解。[审核脚本](stack_audit.py)校验 USD、纹理、图像摘要和前景掩码；把全部毛巾放入同一深度缓冲，按最前方三角面和材料 UV 恢复可见标签。实例一致率是“两边实例编号相同的非背景像素数 / 两边前景并集像素数”，低于 0.99 拒绝。这个指标检查投影对齐，不是模型精度。

- 300 帧的实例一致率最低 99.99821%，平均 99.99992%；160 帧有至少两条毛巾可见。实例不一致的像素置为 `ignore`。
- 2160 个材料角观测中，1341 个射线可见；其中 12 个在投影尖端 2 像素内缺少同一材料角的像素支持，不作正例，相应可见角区置为 `ignore`，剩余 1329 个保留角标签。全批合计 164 个忽略像素，三个独立目标通道均不在这些位置计算损失。
- 需复核帧为 `025, 028, 048, 063, 067, 096, 097, 101, 109, 175, 199, 234`。严格无角帧要求所有物理角尖都在画内、有有限的更近遮挡面，且角点掩码为空；射线未命中、出画或像素支持不足不能作为完全遮挡的证据。
- [数据集](../outputs/isaac_v4/dataset)保留 `simulation/pending`。同一组两个视角通过 `parent_sample_id` 绑定，按来源组用种子 42 划分，训练、验证、测试分别为 106/22/22 组，即 212/44/44 张。只有 RGB 可作为模型输入，不混入实例图、标签、叠加图或深度；这些统计不代表已人工审核或已训练。

## 复现

### 只复查现有结果

在仓库根目录运行。下列命令不启动 Isaac Sim，也不重新解算。第一条从现有图像和网格重算对齐与角点统计，不重建数据集或划分；第二条检查已存数据集。最后一段独立复查采样高度，输出的索引依次为时间、毛巾和顶点，均从 0 起算。

```bash
.venv/bin/python -m docs.stack_audit --root outputs/isaac_v4 --count 300 --check-only
.venv/bin/python -m towel_features validate-dataset --root outputs/isaac_v4/dataset
.venv/bin/python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("outputs/isaac_v4/physics")
samples = 0
for i in range(150):
    with np.load(root / f"{i:03}.npz", allow_pickle=False) as item:
        poses = item["trajectory"]
        assert np.array_equal(poses[-1], item["xyz"])
        samples += len(poses)
        z = poses[..., 2]
        for t, towel, vertex in np.argwhere(z < 0):
            print(i, t, towel, vertex, t / 10, z[t, towel, vertex] * 1000, z[-1].min() * 1000)
print(samples)
PY
```

### 从头重建

以下记录本机 Linux 环境和参数。原产物目录为 `outputs/isaac_v4`，复跑示例改用空目录，避免覆盖历史数据。需已有 `outputs/mesh_v2_rerun` 的参考资产。项目环境通过 `PYTHONPATH` 单独加载 5.1 缓存中的 Warp 1.8.2；导出使用本机临时隔离环境的 `usd-core 26.5`，路径失效时替换为等价解释器。渲染另用 6.2 环境，仅在接受 NVIDIA EULA 后设置接受变量。GPU 求解和渲染不保证逐字节复现；应核对实际的重试记录、末帧质量和审计结果。

```bash
root=outputs/isaac_v4_repeat
warp=.cache/isaac51/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64
usd=/tmp/sculta-probe-9Z4S0qsJ/.probe/bin/python
env PYTHONPATH="$warp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m docs.stack_drop --root "$root" --start 0 --stacks 100 --seed 94
env PYTHONPATH="$warp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m docs.stack_hard --root "$root" --start 100 --stacks 150 --seed 174
env PXR_WORK_THREAD_LIMIT=4 "$usd" -m docs.stack_export --root "$root" --stacks 150
env OMNI_KIT_ACCEPT_EULA=YES .cache/isaac62/bin/python -u -m docs.isaac_render --count 300 --root "$root"
.venv/bin/python -m docs.stack_audit --root "$root" --count 300 --pack
.venv/bin/python -m towel_features validate-dataset --root "$root/dataset"
```

两条物理命令的 `--stacks` 都是不包含的结束编号，第二条只生成 50 组。`--pack` 写入审计、索引、全量和严格无角压缩包；历史困难样本包是另取 `rgb/200.png` 至 `rgb/299.png` 的子集。

### 重建落体演示

以下示例复用原有 002 组轨迹，输出到独立目录。若使用新求解的轨迹，按导出的 `scenes.json` 实际长度调整渲染数量。

```bash
preview=outputs/isaac_v4_repeat/drop_preview
env PXR_WORK_THREAD_LIMIT=4 "$usd" -m docs.drop_preview export --source outputs/isaac_v4/physics/002.npz --root "$preview"
env OMNI_KIT_ACCEPT_EULA=YES .cache/isaac62/bin/python -u -m docs.isaac_render --count 31 --root "$preview"
.venv/bin/python -m docs.drop_preview assemble --root "$preview"
```
