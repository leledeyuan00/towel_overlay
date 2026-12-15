# RGB 标签及数据约定

在 datasets 下，以 sample_id 为文件名关联 images、annotations、metadata、masks/{outer,inner,corner,ignore}、labeled、overlays。RGB 统一 EXIF 朝向后无损存为 PNG，原文件单独保留。横轴 x 向右，纵轴 y 向下，JSON image_size 顺序为宽、高，NumPy 数组按高、宽、通道。像素宽度与毫米无固定换算。

|名称|彩色示意 RGB|意义|
|---|---|---|
|outer|255 255 0|从可见真实缝边向当前层布料内部的一条窄带|
|inner|0 255 0|继续朝里紧邻的窄带|
|corner|0 128 255|原始物理角点的可见邻域|
|ignore|127 127 127|不确定、遮挡、未评判或变换填充区域|
|背景|0 0 0|上述各层皆为 0|

四个二值 PNG 取 0 或 255，互不排斥。可视化优先级从高到低为 ignore、corner、inner、outer。折痕、阴影、纹理分界、堆叠遮挡线、画面裁切边界都不能仅凭轮廓判定为真实边。方向有歧义时中断折线并标 ignore。

annotations/*.json 的 shapes 依序栅格化。edge 包含 points、side、outer_width 和 inner_width。side=1 时内法线为 (-dy, dx)，-1 时反向。corner、brush、eraser 使用 radius，polygon 和笔刷用 layer 选择图层。erase_polygon 按至少三个顶点将多边形内像素清零；与 eraser 一样，layer=all 会清除包含 ignore 在内的全部图层。模型预标注的 base 保存 PNG 的 Base64，可用追加笔画修改。增强样本还保留变换后的点、homography 和最近邻栅格快照 warped，编辑既有向量后按新几何重建，局部透视下宽度为近似值。

metadata/*.json 保存 sample_id、source、parent_sample_id、label_source、review_status、generation_prompt、image_size。保留可选的 instance_id、edge_id、corner_id、edge_type、template_id、uv_coordinate。pending 为需要审核的伪标签，reviewed 为用户审核，unlabeled 和 rejected 默认不进入训练。开发验证允许 pending，后续使用 split --reviewed-only 限定人工审核数据。

[参考照片预览](references_preview.jpg) 前五张为浅色台面上的白色毛圈布，部分边缘可见窄条缝线和较宽的菱形织纹，第六张为多条白色布料堆叠。形态显示布料柔软，可形成较厚的弧形折叠。实际长宽比、厚度、材质参数、工艺和长短边对应关系未知。生图提示中的织纹分布属于外观假设，不能拿来判定长短边。
