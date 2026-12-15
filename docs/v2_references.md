# V2 生成方法对比与复测

2026-12-14，Linux x86_64，Python 3.11.18，CPU。以下是接口与数据语义的对比，不是四种方法在同一个测试集上的分割精度对比。参考仓库只在独立环境中做内存测试，没有上传照片、生成额外训练样本或安装仿真器。

| 方法 | 实际检查 | 对本项目的意义 |
|---|---|---|
| [既有 AI 生图](generation.md) + [图像预标](../towel_features/pseudo.py) | 读取 `datasets/metadata/*.json` 中 `source=synthetic` 的 100 条原样本：78 条轮廓伪标签、22 条视觉描线伪标签，全部 pending | 可得到多毛巾复杂场景，但没有材料坐标或相机深度顺序。外轮廓法不能区分折叠轮廓与材料边，也可能漏掉布面中部的缝边。 |
| [Sculta](https://github.com/wrong-nebula/sculta) | 实测厚片、弯曲、扭曲和 UV 导出，见下表 | 适合表达有厚度的曲面，不能直接把输入网格的顶点 ID 当成形变后的 ID。 |
| [Maillage](https://github.com/drscaon/maillage) | 实测两种网格密度和自定义尺寸的浴巾资产、UV、包边、程序纹理，完成[两帧渲染](../outputs/maillage_v2/comparison.png) | 能复用平面资产和纹理。标量包边不能代替两条语义带，遮挡判断由本地渲染器完成。 |
| [本地 V2](../towel_features/cloth.py) | Python 固定面索引、四个角、四条材料边和四条内缝的 ID，[按可见面取样](../towel_features/cloth_render.py) | 用同一个投影和可见面生成 RGB 与独立掩码。材料坐标只用于生成与检查；几何合成标签不代表实拍真值。解析形变没有模拟真实毛圈动力学。 |

## Sculta

固定 [ad920b8](https://github.com/wrong-nebula/sculta/tree/ad920b892b0e4db71b7876c4367418a1d02ffeca)。通过其 [WASM 接口](https://github.com/wrong-nebula/sculta/blob/ad920b892b0e4db71b7876c4367418a1d02ffeca/crates/sculta-wasm/src/lib.rs) 执行 Sculta-Pipe 严格模式。每行新建会话，输入同一张 5×3 平面点阵（间距 1、厚度 0.01）。顶点数和三角数来自求值结果，不是 GLB 展开法线后的位置计数；UV 列检查导出 GLB 中实际存在的 `TEXCOORD_0`。

| 操作顺序 | 顶点 | 三角 | UV |
|---|---:|---:|---|
| sheet | 30 | 56 | 无 |
| sheet → deform，twist 45°，绕 x | 78 | 152 | 无 |
| sheet → deform，bend 65°，绕 x，subdivs=8 | 78 | 152 | 无 |
| sheet → unwrap | 30 | 56 | 有 |
| sheet → unwrap → twist 45° | 78 | 152 | 无 |
| sheet → unwrap → twist 45°，subdivs=1 | 30 | 56 | 无 |
| sheet → twist 45° → unwrap | 78 | 152 | 有 |

七例均为闭合曲面；另测 `t=0` 明确报错，厚度必须大于零。15 个输入点变成正反两层，不是单层材料中面。[形变实现](https://github.com/wrong-nebula/sculta/blob/ad920b892b0e4db71b7876c4367418a1d02ffeca/crates/sculta-core/src/deform.rs) 包含三角化与细分。减少细分后即使顶点数未增加，测试中形变前展开的 UV 仍未随 GLB 导出。末尾重新展开能得到新图集，却不能证明保留了形变前的材料对应。因此本轮不从该导出反推角点和缝线。

## Maillage

实测 [0.7.0](https://pypi.org/project/maillage/0.7.0/) 的 `generate_scene("bath_towel", topology="grid")`，seed 42，关闭尺寸、裁边、圆角、材质和颜色变化。该预设本次输出 1.4 m × 0.7 m 的 `cotton_terry`，只作对照，不是对现场照片的标定。二维 UV 范围在浮点误差内为 [0,1]。

| 目标顶点 | 实际顶点 | 四边形 | 平均边长 mm | 边界顶点 | hem=1 顶点 |
|---:|---:|---:|---:|---:|---:|
| 2500 | 2485 | 2380 | 20.292 | 208 | 208 |
| 10000 | 10011 | 9800 | 10.000 | 420 | 832 |

预设按离边界不超过 10 mm 标出 `hem`。粗网格只有边界点命中，细网格多标出 412 个内部顶点。要复用资产，需固定规格与连接关系，把 UV 对应到有 ID 的四边、角和缝线，在可见像素处算带宽，不宜把顶点 `hem` 直接当 Inner Edge。

两次 `piece.image` 都是 512×1024×3 的浮点 sRGB，首行为顶行。[纹理模块](https://github.com/drscaon/maillage/blob/main/src/maillage/texture.py) 可按 UV 采样纯色、端带等程序纹理；本例为底色乘随机扰动，不能还原照片中的毛圈、缝线与织纹细节。本轮使用参考照片纹理，外部包不进入训练依赖。

### 接入 V2 实测

**可用，需适配。** 在上述版本按[官方 Python 接口](https://github.com/drscaon/maillage/blob/main/src/maillage/generator.py)指定 `formats="56x40"`、`vertices=2337`、`topology="grid"` 并关闭几何、材质和颜色变化。这里用 56×40 cm 作为本地合成假设，不使用默认的 2:1 规格，也不代表实物测量值。

1. 取得 57×41 顶点、2,240 四边形的平面网格。将中心原点平移至角点，在两条长边内侧各插入一行距边 5 mm 的顶点，同时插值 UV，细分这两行四边形，再按固定对角线三角化。检查 2,451 个顶点、4,704 个面，面索引与本地模板完全相同，静态顶点最大坐标误差 2.12×10⁻¹⁶ m、UV 最大误差 5.28×10⁻¹⁶。语义 ID 取自通过比较的本地模板。
2. 自定义规格的 `piece.image` 为 731×1024×3。Maillage 的 v=0 对应图像底部，本地采样器用行号作 v；因此垂直翻转一次图像并转为 uint8 RGB，保持顶点 UV 不变。本例 `solid` 程序纹理缺少可见的毛圈和包边细节，适合做对照，不建议代替参考照片贴图。
3. [接入脚本](maillage_render.py)用本地解析形变和 Z-buffer 渲染平铺、局部折叠各一帧，均为 512×512。两帧的多层投影像素分别为 0 和 51,446。与同形变、同相机的本地原生模板相比，外边、内边、角点掩码差异均为 **0 像素**。这是转换一致性检验，两条路径共用本地着色和标注代码，不代表独立真值、实际精度或物理仿真。未验证随机裁边、圆角及非结构化网格的直接接入。

[对比图](../outputs/maillage_v2/comparison.png) 上排平铺、下排折叠，左到右为 RGB、标签、叠加。另存[相机与逐帧误差](../outputs/maillage_v2/result.json)、[拓扑](../outputs/maillage_v2/topology.json)、四层掩码与各帧 NPZ，仅作检查，未纳入 V2 划分。

## 复测

独立临时环境中实测 `uv pip check` 通过，[复测脚本](v2_probe.py) 输出上表对应的 JSON。Maillage 单独以 `--no-deps` 安装时导入失败，补齐下列包后成功。其中 [usd-core](https://pypi.org/project/usd-core/26.5/) 仅为其导入所需的场景格式库。没有执行 USD 导出、下落测试或物理求解。以下从项目根目录复现，合并了分次安装命令；只有下载与安装阶段联网，脚本先核对 WASM 的 SHA-256，再离线执行。

```bash
d=$(mktemp -d /tmp/sculta-probe-XXXXXXXX)
uv venv --no-cache --python 3.11 "$d/.probe"
py="$d/.probe/bin/python"
uv pip install --no-cache --python "$py" --only-binary=:all: wasmtime==51.0.0 maillage==0.7.0 numpy==1.26.4 scipy==1.15.3 primvaria-contract==0.6.0b1 usd-core==26.5 opencv-python==4.6.0.66 pillow==13.0.0
uv pip check --no-cache --python "$py"
curl -fsSL https://raw.githubusercontent.com/wrong-nebula/sculta/ad920b892b0e4db71b7876c4367418a1d02ffeca/wasm/sculta.wasm -o "$d/sculta.wasm"
"$py" docs/v2_probe.py "$d/sculta.wasm" --output outputs/maillage_v2/probe.json
"$py" -m docs.maillage_render
```

复测生成的 [Sculta 与 Maillage 接口数据](../outputs/maillage_v2/probe.json) 与上表一致。只测 Maillage 资产接入时可省略 WASM 下载和 `v2_probe.py` 命令。
