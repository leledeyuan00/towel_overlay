# Stage 2 批次模板与拓扑推理

当前提供数据结构、空的匹配和推理协议，以及从预测结果构图的转换器。无长短边分类算法，初始类型统一为 `unknown`。Stage 1 训练、输入和输出均保持不变。

## 接口与文件

```python
from towel_features.template_matching import BatchTemplate
from towel_features.topology import EdgeGraph

template = BatchTemplate.load("templates/example_towel/template.yaml")
graph = EdgeGraph.from_prediction(result)  # result 来自 extractor.predict(rgb)
```

也可将推理输出的 `geometry.json` 解析为字典传给 `from_prediction`。示例为 JSON 兼容的 YAML 1.2，可直接读取。自由格式 YAML 需另装 PyYAML。每批使用单独目录，正背面照片、人工确认的长边、短边及角点特写使用相对路径。缺少的实测尺寸、包边宽度及缝纫描述保留 null。

构图时每条局部折线先拥有两个独立端点，真实角点候选也各为独立节点。片段保留原图像素坐标、弧长、局部切向、可为空的内向和置信度。重叠投影与接近的端点不会自动连接。跨帧 ID、实例归属和物理连接仍需额外证据。

## 后续实验

1. 对有可信内向的片段，在原始高分辨率 RGB 裁取边缘条带。按局部切向旋转，统一内侧朝下，按成像尺度归一化。先比较归一化互相关、HOG、LBP、Gabor 对照，再考虑局部关键点或冻结编码器。通过 `Matcher.match` 返回长、短边相似度及置信度。无法区分两类时保留空值。
2. 只对确认同一实例且物理相连的片段应用矩形约束。完整矩形应有四角、两长两短，相邻边类型不同，对边相同。遮挡可产生多个碎片或导致整边缺失。二维投影长度只作弱证据，只有可靠尺度、三维弧长或多帧重建才能支持物理长度排除。
3. 通过 `Reasoner.classify` 按有效证据融合纹理、长度、拓扑和时间一致性。缺失证据不计分，冲突或分差过小时返回未知。输出每个片段的类型、置信度及依据，保留后续跨帧修订空间。
4. 按实物批次和拍摄序列隔离验证集。分别记录平铺、褶皱、遮挡和多条堆叠时的已判断准确率、未知比例、误连接率和跨帧类型翻转次数。对比单纹理、加入拓扑及加入时序的结果。若不同边实际同工艺，允许持续未知。
