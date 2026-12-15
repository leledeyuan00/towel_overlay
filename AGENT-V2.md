# Towel Synthetic Dataset Generator — V2

## Objective

改进现有毛巾合成数据生成 pipeline，重点解决拓扑结构错误、边缘与角点标注不一致的问题。

参考仓库：

- https://github.com/wrong-nebula/sculta
- https://github.com/drscaon/maillage

首先分析当前项目已有的数据生成、标注及训练代码，尽可能复用已有接口，不要修改现有真实数据。

## Phase 1 — Canonical Towel Template

- 根据 `./pics/towel_tem/` 中的参考图片建立标准矩形毛巾模板。
- 使用固定连接关系的结构化 mesh。
- 定义材料 UV 坐标。
- 显式保存四个角点、四条外边缘、内侧缝纫边及其 ID。
- 保存长边和短边信息，但暂时不作为 Stage 1 的训练类别。

## Phase 2 — Geometry Generation

- 调研并测试 Sculta 的 `sheet()` 和 `deform()` 接口。
- 调研 Maillage 是否可以复用其毛巾资产和纹理生成模块。
- 使用 Python 维护 canonical mesh 及语义对应关系。
- 实现 wave、wrinkle、partial folding、twisting、draping 等基础形变。
- 不允许在生成过程中丢失材料坐标和语义 ID。
- 增加网格拉伸、自相交、退化面及桌面穿透检查。

## Phase 3 — Rendering and Annotation

- RGB 和 label 必须来自同一个 mesh、同一个相机。
- 通过 Z-buffer 或 Ray Casting 实现遮挡判断。
- 自动生成 Outer Edge、Inner Edge 和 Corner 标注。
- 保存三维 mesh、相机参数及拓扑 metadata。
- 尽可能使用参考图片中的真实毛巾纹理。
- 保持与现有 `labeled/` 数据及训练代码的兼容性。

## Phase 4 — Validation

- 首先只生成20张样本，覆盖不同类型的形变。
- 输出 RGB、label 和 overlay 对比结果。
- 检查拓扑连通性、角点数量、边缘标注及遮挡关系。
- 输出 Sculta、Maillage 及现有生成方法的对比结果。
- 验证通过后再扩展至100张及更大规模。

暂时不要安装或开发 Isaac Lab Newton，不修改现有模型 backbone，不开发 Stage 2 长短边推理算法。优先保证当前 RGB-only 感知流程的数据正确性。