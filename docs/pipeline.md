# 本机分步运行手册

适用于这台 Linux + RTX 4090 工作站。入口是项目根目录的 [pipeline.sh](../pipeline.sh)。**每次执行一个命令，检查退出码和对应结果后才进入下一步。** 运行不需要模型 API、密钥或图片上传，不需要聊天模型一直在线。当前使用已安装的 Warp 1.8.2 和 Isaac Sim 6.2 做本地数据生成，不是安装脚本。

## 给接手者的任务说明

> 先读 AGENTS.md、README.md、PROJECT_STATUS.md 和 docs/pipeline.md。只在用户批准的版本和范围内运行。先查看已有版本状态，未开始才用 generate。不要删目录、改旧标签、换默认权重、付费或上传。每一步检查退出码、数量和文件，异常时报告版本、阶段、日志末尾和恢复命令，不跳过校验。只要求生成就停在 audit；只要求训练就停在 train。记录实际运行结果；单独报告仿真指标和实拍观察。

演练版本 `v10_smoke`、`v10_check` 和正式版 `v10` 都已完成，不能重用。先确认场景模式，两个流程不通用。

## 正式版 V10：layered

[万张实验与限制](v10.md)。V10 使用已有 V9 帧进行 **RGB 分层合成**，不启动仿真软件，不调用图片 API，不需要设置许可变量。来源按 V9 原划分隔离，检查原标签、素材 ID、姿态及来源记录。运行环境仍沿用本机的统一 doctor 预检。先用第一条命令查看现有结果。只有明确要求新实验时才执行后续命令，每一步检查成功后再继续。

```bash
./pipeline.sh status --version v10
./pipeline.sh doctor --count 10000
./pipeline.sh generate --scene layered --version v10_repeat --count 10000 --seed 10231
./pipeline.sh train --version v10_repeat --epochs 10 --batch-size 28 --workers 10 --seed 43
./pipeline.sh evaluate --version v10_repeat
```

- 生成只有 audit 阶段，包含合成与逐图校验。看 `runs/v10_repeat/audit.log`，成功为 `complete audit`，分区 7000/1500/1500。输出 `outputs/isaac_v10_repeat/dataset/images/`、`instances/`、`INDEX.md`、`overview.jpg` 和 `audit.json`。不生成独立 USD 或 ZIP。记录文件位于 records，断点重试复用已提交图，校验后将 .building 发布为 dataset。
- 训练从 V9 最佳权重微调，不再套用旧的第二份换背景变体。只有训练集在线旋转、翻转和亮度对比度扰动。不要对合成根重新随机 split，多个样本可能共享原姿态。成功为 `complete train`。
- 评估看 `runs/v10_repeat/eval/comparison.json` 的 by_family，另看 `eval/original_v9/comparison.json` 的原单条回测。成功为 `complete evaluate`。评估中断后 `./pipeline.sh resume --version v10_repeat` 从评估阶段开头重跑，不重新训练。

## 历史流程：plush

以下 0 至 4 节是早期单条厚毛巾物理路线的记录，**不是正式 V10 复现命令**。路径示例使用独立版本名 `v11_plush`，仅限用户另行明确授权时使用。

## 0. 检查

```bash
cd /home/dayuan/towel_overlay
./pipeline.sh doctor --count 10000
./pipeline.sh status --version v10_smoke
```

预期 `OK doctor` 和演练版 `complete evaluate`。预检会读取已有环境、纹理、预训练权重、两版对照权重和开发图，探测 CUDA 和磁盘；不生成样本。万张的预检门槛约 32 GiB，按 V9 估算，另为中断重试预留磁盘。不要在同一 GPU 同时运行多套任务。若跨 SSH 长时间运行，建议在已有的 tmux 会话里执行，断开 SSH 前先确认进程不依赖该终端。

新版本须同时不存在 `outputs/isaac_v11_plush` 和 `runs/v11_plush`。若同名但缺状态文件，停止并检查路径，不能删除目录重来。如需独立新姿态必须改生成种子；仅改版本名不会改变姿态。

## 1. 生成

仅限已同意 NVIDIA EULA、已授权本地仿真的机器。当前终端准备好许可变量后按下面方式执行。新终端续跑渲染前也需要设置。

```bash
export OMNI_KIT_ACCEPT_EULA=YES
./pipeline.sh generate --scene plush --version v11_plush --count 10000 --seed 10231
```

| 日志阶段 | 检查什么 |
| --- | --- |
| physics | 20 个并行位置，按候选编号生成。过滤伸缩异常、相交、过平等姿态，继续补足目标张数，拒收率过高会中止 |
| export | 逐帧导出 USD，核对材质、几何、投影和哈希 |
| render | 同帧采集 RGB、实例图、轮廓。已有帧按摘要校验，不盲目覆盖 |
| audit | 可见性标注、姿态与 RGB 查重、分组划分和数据校验。先写独立临时目录，最后发布 dataset |

成功标志：`OK audit` 和 `complete audit`。查 `outputs/isaac_v11_plush/audit.json` 的 summary：count=10000，train/val/test 应为 7000/1500/1500。打开同目录 `overview.jpg` 和 `INDEX.md` 抽查四类形态、近景、无角图和不同背景。原片包为 `rgb_10000.zip`，训练还需要完整的 `dataset/`、`instances/` 和审计表，不能只留 ZIP。标签是 simulation / pending，不是人工真值。

## 2. 训练

```bash
./pipeline.sh train --version v11_plush --epochs 50 --batch-size 14 --workers 4 --seed 43
```

只使用该版本的数据。先检查来源、审核状态、划分和独立姿态。7000 张原训练图各生成一个现场风格变体，合计 14000 个训练样本；验证和测试均保持原图。模型只输入 RGB，ignore 与补边屏蔽所有通道。ImageNet 初始化的 ResNet18 U-Net，448 方形输入，混合精度，连续 10 轮验证损失未改善会提前停止。50 是上限，不是必须跑满。

训练使用 CPU DataLoader、按需变体磁盘缓存、固定数量的预取批次和逐批 CUDA 传输，不调用旧的全量 GPU pack。首轮会生成缓存，进度慢于后续轮次。成功标志：`OK train`。检查 `runs/v11_plush/resnet/` 下的 `fit.json`（最佳轮、验证损失、训练时间、峰值显存字节）、`history.json`、`loss.png`、`best.pt` 和 `last.pt`。前者用于评估，后者用于续训。不得替换 `checkpoints/best.pt`。

## 3. 评估

```bash
./pipeline.sh evaluate --version v11_plush
```

成功标志：`OK evaluate` 和 `complete evaluate`。评估前检查候选权重哈希、数据内容和划分。查看 `runs/v11_plush/eval/comparison.json` 中的 count、real_scored=false、models.default/v9/v11_plush 的 classes、corner_missed、corner_spurious 和 no_corner_false_positives。按标注工具的 0.5 阈值及画框过滤规则评估。test.jpg 对比仿真标签，real.jpg 对比六张实拍开发图，**实拍只观察，不计分**。

程序退出成功不代表新模型较好。分别报告外带、内带、角区 F1 和无角误报；与同一份测试图上的 V9 比，不跨报告直接比较。检查密集白毛巾堆、机器边缘、折痕和漏角。未经独立实拍验证不要把新权重设成默认。

## 4. 进度和恢复

```bash
./pipeline.sh status --version v11_plush
./pipeline.sh resume --version v11_plush
```

第一条只查看状态；第二条仅在原进程停止、问题处理后执行。看 `runs/v11_plush/pipeline.json` 的 step、done、status 和同目录的 `阶段名.log`，例如 `tail -n 30 runs/v11_plush/train.log`。运行中的状态文件可能在强制关机后仍写着 running，进程锁会阻止并行重复启动。恢复不需要重新提供数量、种子、轮数。已完成阶段的 resume 只提示下一步。生成结束不会自动训练，训练结束也不会自动评估。

| 现象 | 处理 |
| --- | --- |
| 中断在 physics、export 或 render | 续跑会校验并复用已提交的帧。若摘要或种子不同，停止排查，不删不改原文件 |
| 中断在 audit | 核对磁盘并 resume，未发布的数据集从审核阶段重做。保留原临时目录；不要手动改名为 dataset |
| 中断在 train | 从最后完整轮次继续，首轮未完成可重新开始。若共享内存不足或加载进程出错，运行 `./pipeline.sh resume --version v11_plush --workers 0` |
| CUDA 显存不足 | 先释放其他任务占用再恢复。降低 workers 主要减少 CPU 共享内存占用，不是降低模型显存。不要手改断点的 batch-size |
| 权重、划分、图像、标签摘要不符 | 停止，不绕过保护。检查人工编辑及来源；修改标签需重新验证、划分、生成训练衍生样本 |
| 环境检查失败 | 用下面的路径定位缺失依赖，不自动下载、安装或调用外部服务 |

本机路径：`.venv/bin/python` 负责调度、物理与审核；Warp 位于 `.cache/isaac51` 中；`.cache/usd/bin/python` 使用已缓存的 USD 26.5，不再引用 /tmp；`.cache/isaac62/bin/python` 渲染；`.cache/isaac51/bin/python` 配合 `.cache/dino/deps` 提供 PyTorch 2.7.0+cu126。它们是本地环境，不随 git 迁移。旧命令 `docs.prelabel_v9` 仍会全量预载，万张训练不要用它。

## 实测记录

2026-12-15，本机使用上面的 EULA 变量，以下操作均已运行：

```bash
./pipeline.sh doctor --count 10000
./pipeline.sh generate --version v10_smoke --count 100 --seed 10230
./pipeline.sh train --version v10_smoke --epochs 35 --batch-size 14 --workers 4
# 第 16 轮后 Ctrl+C，出现 interrupted 后执行
./pipeline.sh resume --version v10_smoke
./pipeline.sh evaluate --version v10_smoke
./pipeline.sh generate --version v10_check --count 20 --seed 10229
./pipeline.sh train --version v10_check --epochs 2 --workers 0 --batch-size 14
./pipeline.sh evaluate --version v10_check
```

- [100 张总览](../outputs/isaac_v10_smoke/overview.jpg) · [审计表](../outputs/isaac_v10_smoke/audit.json) · [训练](../runs/v10_smoke/resnet/fit.json) · [仿真测试](../runs/v10_smoke/eval/test.jpg) · [六张实拍](../runs/v10_smoke/eval/real.jpg) · [指标](../runs/v10_smoke/eval/comparison.json)。128 个候选，合格 100 个，47 个近景，30 张角尖全部在画内但被遮挡。70/15/15 划分。物理、导出、渲染、审核分别 26.49、2.11、28.55、6.67 秒。第 17 轮接续至第 35 轮，训练循环累计 31.51 秒，最佳验证损失 0.39204。峰值分配 2.03 GiB，峰值保留 3.29 GiB，仅指 PyTorch 训练，不含独立的渲染阶段。阶段 seconds 是最后一次成功调用耗时。
- 同批 15 张仿真测试图，外带/内带/角区 F1：默认 0.142/0.168/0.096，V9 为 0.874/0.795/0.828，小批候选为 0.771/0.679/0.527。小批候选不替换 V9。实拍堆叠仍有误报。
- [20 张复测](../runs/v10_check/eval/comparison.json) 使用 14/3/3 划分，核验单进程读取、权重哈希和报告。只训练两轮，三个通道 F1 均为 0，不能用于预标。上述两次短跑不等于已经完成万张规模压力测试。
