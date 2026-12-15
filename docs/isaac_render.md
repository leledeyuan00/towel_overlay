# Maillage 与 Isaac Sim 静态渲染

使用三套独立 Python 环境，在项目根目录执行。Isaac Sim 仅用于 RTX 渲染，使用现有形变快照，不推进物理时间，不使用 Isaac Lab 或 Newton。几何、UV、相机及校准图仅用于合成和检查。

## 安装与导出

本机 Ubuntu 24.04 x86_64、RTX 4090、驱动 620.73.04。5.1 运行至 RTX SceneDB 时崩溃，类似[官方论坛案例](https://forums.developer.nvidia.com/t/371957)，该帖的驱动版本不同。保留系统驱动，改用 [Isaac Sim 6.2](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html) 组件和 Python 3.12。只需 Isaac Sim 自带 KitApp、RTX、Replicator 和项目[静态配置](towel_rtx.kit)，不需要完整 SimulationApp。首次运行会从 NVIDIA 同步扩展（包含 USD 格式 schema），不运行 Newton 求解。已有环境不需要重建。

```bash
uv venv --python 3.12 .cache/isaac62
UV_HTTP_TIMEOUT=600 uv pip install --python .cache/isaac62/bin/python --index https://pypi.nvidia.com --index-strategy unsafe-first-match --default-index https://pypi.org/simple 'isaacsim[extscache]==6.2.0.0' 'isaacsim-app==6.2.0.0' pillow scipy==1.17.0
uv pip check --python .cache/isaac62/bin/python
```

Maillage 0.7.0 和 usd-core 26.5 使用[参考仓库复测](v2_references.md)的独立环境。下列命令中的 `$py` 指该环境的解释器。已有的 100 份场景可以直接使用。重新导出前核对输入为未编辑的 V2 合成集，并保留原场景及结果。

```bash
.venv/bin/python -m towel_features validate-mesh --root outputs/mesh_v2_rerun
$py -m docs.isaac_export --source outputs/mesh_v2_rerun --output outputs/isaac_v3 --count 100
$py -m unittest discover -s tests -p test_isaac_export.py -v
```

导出 [USD 场景](../outputs/isaac_v3/scenes) 与[校准层](../outputs/isaac_v3/mask_scenes)。两者引用同一个网格和相机，米制、Z 向上、双面、不再细分。正交相机按 [UsdGeomCamera](https://openusd.org/release/api/class_usd_geom_camera.html) 的坐标和光圈单位换算。长宽、缝线和带宽沿用 V2 假设。法线贴图由实拍局部亮度梯度近似，不是测量所得。移动场景时要保留贴图和相对目录。

## 采集与验收

首次运行需要使用者阅读并决定是否接受 [Omniverse 许可](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。程序不会自行同意。本次用户明确授权后，用下面的进程变量启动。先检查五种形变各一张，再扩至总计 100 张。

```bash
OMNI_KIT_ACCEPT_EULA=YES .cache/isaac62/bin/python -m docs.isaac_render --count 5
.venv/bin/python -m docs.isaac_audit --count 5 --check-only
OMNI_KIT_ACCEPT_EULA=YES .cache/isaac62/bin/python -m docs.isaac_render --count 100
.venv/bin/python -m docs.isaac_audit --count 100
.venv/bin/python -m towel_features validate-dataset --root outputs/isaac_v3/dataset
```

- 本次 GPU 0、640×640、RealTimePathTracing、光源曝光 +9 EV。每场景异步调用三次 step_async，每次三个子帧，时间增量为零，取最后一帧。首批清单的 target_samples 是未生效的离线采样目标，不能当成实际采样数。每帧保存到 `rgb/` 和 `silhouette/`，`captures/` 记录版本、模式和摘要。更换曝光或材质请使用新目录。
- 正式轮廓来自同一个 render product 的 `instance_id_segmentation_fast`，按 /World/Towel 取值。导出的白布黑底校准层仅作对照，背面自发光不可靠，不参与正式验收。
- 审计在训练环境执行。将校准轮廓与网格投影逐像素比较，IoU 低于 0.99 或出现空图、重复图时停止。小范围差异加入所有通道共用的 ignore。轮廓指标不证明所有层间遮挡或光照都正确，仍需检查局部折叠的 RGB 与标签。
- 通过后在 `outputs/isaac_v3/` 下写入 `overview.jpg`、`INDEX.md`、`audit.json` 以及兼容标注器的 `dataset/`。复用 V2 的 70/15/15 划分，保存来源 ID，状态为 pending；同源 RGB 不能当作独立场景重划。训练只用 RGB。
