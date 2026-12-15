# V9 单条厚毛巾

[总览](../outputs/isaac_v9/overview.jpg) · [近景](../outputs/isaac_v9/rgb/003.png) · [逐图标注](../outputs/isaac_v9/INDEX.md) · [验收结果](../outputs/isaac_v9/audit.json)

## 数据

本批重新计算落体，每个姿态只使用一个视角。1000 个通过检查的独立样本中，松散 286、局部翻折 287、包角 191、聚团 236。类别描述释放方式，不保证最后保持某个指定形状。525 张采用近景相机。暖白台面 445，白桌面 233，黑带 152，绿带 170。640×640 PNG，RGB 压缩包不含标签。

每条毛巾的正反面沿用 2451 个材料点和 4704 个三角面，周界连接侧墙。布面厚度设定 3.2 至 5.4 mm，包边压缩，增加微绒法线、包边法向与软光变化。厚度为渲染外壳参数，不是现场测量值，也不是逐根纤维仿真。照片纹理沿用 V2，形态和光照重新采样。

## 物理和审核

- NVIDIA Warp 1.8.2 的 XPBD 使用 57×41 质点，20 个空间隔离位置并行。按候选号派生随机数，初态采用不对称翻边、斜折或局部包角，短时聚拢，重力下落，自接触。每秒 1200 个子步，每步 10 次迭代，总长 1.5 秒。第一次试算 480 Hz 时伸缩超限。最终用局部边长约束做最多 24 次末态修正，单点校正大于 4 mm 拒收；本批最大 3.93 mm。未逐步验收连续轨迹。
- 恢复非均匀包边行后检查中面伸缩范围 0.92 至 1.08、非退化和自交。另查加厚的封闭外壳是否自交。1287 个候选中 108 个过平或仍在运动，110 个伸缩不合格，20 个需过大修正，4 个中面、45 个外壳相交，均未采纳。保留初态参数、原始终态、校正中面、双层外壳、UV 与三角面。
- RTX 同帧实例轮廓与 CPU 前表面投影最低交并比 99.9986%，USD 读回最大重投影误差 0.0000246 px。近景可铺满画面，不能仅以全前景拒收。轮廓不一致像素忽略。按材料坐标取最外 10 mm 和相邻 10 mm；角点用正反面两个物理端点分别投射射线，至少一端可见且有像素支持才监督其 20 mm 邻域。4000 个角尖中 1288 个可见、1927 个被遮挡、784 个裁出、1 个不确定。239 张四角均在画内且全被遮挡，未把裁切算进此数。
- 只在 `outputs/isaac_v9/dataset` 写入 simulation / pending，按来源生成 700/150/150 的划分。生成阶段没有改旧标签，后续[另训了预标候选](prelabel_v9.md)。实际物理多样性仍限于单条、同款和近似材料，不能代替多条堆叠的实拍盲测。

## 本机命令

Ubuntu 24.04.5，RTX 4090，驱动 620.73.04。独立环境见 [V4 说明](stack_physics.md)。用户此前已许可使用本机 NVIDIA 环境。根目录执行，重建时所有命令使用相同的新 `--root`，不要覆盖已审数据。默认种子 9281；并行数值计算可能存在差异，复用保存的外壳可避免重新落体。批量审核要求目标 dataset 不存在；只读复测加 `--check-only`。

```bash
env PYTHONPATH=.cache/isaac51/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m docs.plush_sim --count 1000
env PXR_WORK_THREAD_LIMIT=4 /tmp/sculta-probe-9Z4S0qsJ/.probe/bin/python -u -m docs.plush_export --root outputs/isaac_v9 --count 1000
env OMNI_KIT_ACCEPT_EULA=YES .cache/isaac62/bin/python -u -m docs.isaac_render --count 1000 --root outputs/isaac_v9
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m docs.plush_audit
```

导出与渲染先用 `--count 12` 检查后扩到 1000；首次整批渲染因近景全前景触发旧规则而中断。修正后检查已采集文件哈希并续跑，通过 1000 对采集验证。早期试算存在 NPZ 与 JSON 临时文件同名问题，已改用独立后缀并重新生成。
