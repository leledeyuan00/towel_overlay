# V5 烘干后单条毛巾

## 形态来源

本地参考图 `pics/towel_tem/non-corner.jpg` 只用于观察布面形态，未上传、修改或作为标注。照片里大块布面遮住角尖，局部有斜向鼓起和不等长的翻边。这里模拟从一堆毛巾取出后可能出现的状态，不模拟烘干机、温度或整桶布料的真实运动，也未测定真实布料刚度。

继续用 [V4](stack_physics.md) 的 2451 个材料点、4704 个三角面、UV 和实拍纹理。V5 的 [初态](tumble.py) 不生成螺旋卷，也不启用 V4 持续保形弹簧。每个角的翻入方向、范围、弯曲半径和角度独立采样；大翻边采用两条不平行的斜线。叠加不同的释放倾角、向内速度和旋转分量。先以 60 Hz 施加 10 至 14 帧水平聚拢冲量，约 0.17 至 0.23 秒后撤去。之后仅剩重力、内力、阻尼、地面和自接触。Warp VBD 每秒 600 步、每步 5 次迭代，弯曲系数 `edge_ke=0.018`。

| 类别 | 初态和验收 |
| --- | --- |
| loose 松散 | 宽波、皱褶、局部翻折等随机释放，终态水平展开半径至少 15.8 cm |
| tucked 包角 | 四个角斜向翻入，终态高度至少 3.5 cm；至少一视角的四个材料角尖均在前层布面后方超过 2 mm |
| bundle 聚团 | 两侧大翻边且聚拢较强，终态水平展开半径至多 15.5 cm，高度至少 5 cm |

水平展开半径为顶点到水平质心（按顶点等权）的平面距离均方根，和相机无关。按物理终态做 [退化、穿插、接地、速度和伸缩验收](../towel_features/stack_quality.py)，不意味着每个中间时刻都无穿透。每个终态保留一张近俯视、一张斜视，每个倾角有 24 个候选方位，优先选遮住角尖较多的视角，故遮挡率不能当作现场频率。

## 本机命令

项目根目录运行。Ubuntu 24.04.5、RTX 4090、独立环境与已同意的 NVIDIA EULA 同 [Isaac 渲染说明](isaac_render.md)。下列为本机环境路径；更换机器时将临时解释器路径替换为已配置 Maillage、usd-core 的独立环境。重建时用空的新输出目录，并对所有命令使用同一个 `--root`。

```bash
env PYTHONPATH=.cache/isaac51/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m docs.tumble --stacks 60
env PXR_WORK_THREAD_LIMIT=4 /tmp/sculta-probe-9Z4S0qsJ/.probe/bin/python -m docs.stack_export --root outputs/isaac_v5 --stacks 60
env OMNI_KIT_ACCEPT_EULA=YES .cache/isaac62/bin/python -u -m docs.isaac_render --count 120 --root outputs/isaac_v5
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m docs.stack_audit --root outputs/isaac_v5 --count 120 --pack
.venv/bin/python -m docs.tumble_compare 17 43 15 99 13
```

默认种子 921，以场景号和尝试号派生。GPU 求解可能有数值差异，精确回放以保留的 `physics/*.npz` 为准，含初速度、每 0.1 秒的轨迹及终态。配套 JSON 含初态参数、聚拢强度、拒收记录、相机和终态指标。只重渲染可直接使用导出的 USD。审计可单独运行最后一条，将 `--pack` 换成 `--check-only`。

## 审核

[逐帧索引](../outputs/isaac_v5/INDEX.md) 与 [审计结果](../outputs/isaac_v5/audit.json) 记录实际画面。无角要求所有角尖在画内，射线先命中更近的布面且最终角点掩码为空。三维信息用于生成和核对标签，不作为模型输入；同帧实例图与几何不一致的像素进入全通道 ignore。独立三通道标注保留为 `simulation/pending`，两个视角按物理来源一起划分。仅 RGB PNG 进入压缩包。历史样本、试拍和实拍参考均未合并，不训练模型。
