# 项目维护

先阅读原始需求 [AGENT.md](AGENT.md)、[README](README.md) 和 [进度](PROJECT_STATUS.md)。保留 AGENT.md 原文。项目包直接放在根目录，Windows 在根目录运行 `.venv\Scripts\python -m towel_features doctor` 和 `.venv\Scripts\python -m unittest discover -s tests -v`。文档用中文，代码与注释用英文。

- 当前阶段只使用 RGB，输入不得混入标签、叠加图、深度或长短边模板。三通道独立，ignore 区域对所有通道无损失。
- 不改写 pics 下的原始照片。涉及外部上传、付费和大批量网络操作遵循用户当次授权，不在仓库或日志存放密钥。
- 训练前检查来源与审核状态，先按来源分组划分，再仅增强训练集。修改标签后需检查、更新衍生样本和划分。禁止把伪标签报告成人工真值。
- 修改数据、API 或命令后同步更新测试、README 和 PROJECT_STATUS。记录实际运行命令、环境、误差和失败案例，保留可以复现的配置。
- 不发机器人控制指令，不训练 VLA。Stage 2 与 3 只保留接口与技术路线，不安装或运行仿真软件。
