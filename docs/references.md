# 设计参考

[Qian 等，IROS 2020](https://arxiv.org/pdf/2008.05626) 通过深度分割布料的外边、内边和角，利用邻域方向变化衡量抓取不确定性。结合其[训练代码](https://github.com/thomasweng15/cloth-segmentation/blob/main/network-training/train.py)和[机器人模块](https://github.com/thomasweng15/cloth-segmentation/tree/main/clothgrasp)，这里把三层语义输出、局部方向与可视化解耦，改用 RGB 和可配置像素宽度，沿局部法线查找有连通支持的内边。未复现深度定位和机器人控制。

[SIS 论文](https://arxiv.org/pdf/2409.06990)与[项目页仓库](https://github.com/lancexz/sis)提示可用缝线种类与组合辅助布料操作。这里仅将其作为后续批次模板实验的动机。酒店毛巾是否存在稳定可分的边缘纹理差异仍需采集实物验证。

[OpenPI 的推理接口](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/policy.py)提供从观测到动作的独立推理入口。本项目只准备 RGB 和可缩放的特征叠加图，尚未接入其策略、观测预处理或动作空间。
