# V6 多条毛巾落堆预览

场景只导出毛巾和承载面。每一档数量的 4 张分别来自种子 614 至 617 的独立计算，随机初始角度、波纹和转速不同。画面是不同堆，不是对同一堆换机位。每张原图只含 RGB，标明数量和可见数的总览与 ZIP 分开存放。实例图中至少有一个像素才计入可见数，不能据此推断人能辨认出整条毛巾。

## 复现

沿用 [V4 环境](stack_physics.md)，Ubuntu 24.04.5，RTX 4090，驱动 620.73.04。项目根目录运行；临时解释器为本机已有 USD 导出环境，换机器请替换相应路径。默认输出根目录为 `outputs/isaac_v6_piles`，重新生成时为以下命令传入相同的空目录 `--root`。Isaac Sim 许可已获用户授权。

```bash
env PYTHONPATH=.cache/isaac51/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m docs.drum_sim
.venv/bin/python -m docs.drum
env PXR_WORK_THREAD_LIMIT=4 /tmp/sculta-probe-9Z4S0qsJ/.probe/bin/python -m docs.drum_export --count 20
env OMNI_KIT_ACCEPT_EULA=YES .cache/isaac62/bin/python -u -m docs.isaac_render --root outputs/isaac_v6_piles --count 20
.venv/bin/python -m docs.drum_audit
.venv/bin/python -m docs.drum_check --root outputs/isaac_v6_piles --count 20
```

## 方法和限制

- 每条 0.56×0.40 米是模板设定，非实测。用 29×21 质点、纵横和斜向弹簧及弯曲链接模拟。XPBD 每秒 480 步、每步 8 次迭代。旋转边界和三条提升筋带动布料，2.5 秒开始倾倒，3 秒开启出口，6 秒取终态。没有模拟烘干热力学。保留 `discharge` 下的 20 Hz 轨迹和参数，GPU 数值计算可能不逐位复现。
- 原 VBD 在拥挤时卡滞。粗网格碰撞距离偏大，加密后带粒子摩擦的试算仍有悬空件。最终保留法向接触以及筒壁和地面摩擦，关闭粒子间切向摩擦。这会改变堆叠和滑动，不能据此预测真实出料速度或堆高。
- 最后一帧要求出筒率 100%、速度均方根不超过 0.08 m/s、顶点高度在 0 至 0.45 米之间。按原 UV 插值回 2451 个点，只对最终堆进行静态渲染，使用 4 个正交机位和黑带、绿带、白桌面的平面纹理。
- [采集检查](../outputs/isaac_v6_piles/audit.json) 不等于物理质量证明。[几何报告](../outputs/isaac_v6_piles/diagnostics.json) 对每帧低模至多抽 1536 个面，检查附近非相邻三角形；命中数不是完整相交总量。粒子碰撞不保证布面不相穿，插值也可能带来误差。此批只作视觉预览。
