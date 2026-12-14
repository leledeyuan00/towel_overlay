# 图像生成与 AI 增强

## 离线试运行

在项目根目录执行。无需密钥，默认只读取本地参考图，向终端输出 JSON 计划，不上传也不生成图片。

```powershell
python -m towel_features generate --reference pics/towel_tem --count 5 --dry-run
python -m towel_features generate --reference pics/towel_tem --count 100 --dry-run
$id = (Get-Content datasets/splits/split.json -Raw | ConvertFrom-Json).train[0]
python -m towel_features ai-augment --sample-id $id --instruction "改变角度和褶皱，保留织物纹理" --count 2 --dry-run
```

- 参考输入为单图或含 1 至 16 张图片的目录。程序转为 RGB PNG，移除原文件元数据。参考图中可见的人脸、环境或标识仍会保留，授权前请逐张检查。AI 增强只使用父样本 RGB。在线增强仅接受已划入训练集且处于待审核或已审核状态的父样本。
- 随机种子控制场景、背景、旋转、视角和光照提示词。前五张各取一个场景。每百张按平铺 10、揉皱 25、自遮挡 25、两三条堆叠 20、多条堆叠 20 安排。模型可能偏离提示词，需核对实际构图。
- `--seed` 控制本地计划，服务端结果不保证可复现。相同种子和配置扩容时计划前缀不变。新批次请更换种子。
- 默认输出目录分别为 `pics/generated` 和 `pics/augmented_ai`，可用 `--output` 更改。不要用参考图目录作为输出目录。

## 付费 API 操作

实现依据 [OpenAI 图像编辑接口](https://developers.openai.com/api/reference/resources/images/methods/edit) 和 [图像指南](https://developers.openai.com/api/docs/guides/image-generation)。程序使用 JSON 请求，传入参考图的 Base64 数据 URL 和提示词，每次请求一张 1024×1024 PNG。默认 `--model gpt-image-2 --quality medium`。账户权限、模型可用性和实际价格请在调用前核对。项目测试使用本地模拟响应，未验证在线计费及返回质量。

获得上传和付费授权后，在当前进程设置 `OPENAI_API_KEY`，请勿将密钥写入文件、命令历史或日志。付费调用需要同时指定以下参数。

| 参数 | 作用 |
| --- | --- |
| `--live --authorize-upload-and-cost` | 明确同意上传和付费，与 `--dry-run` 互斥 |
| `--max-calls` | 输出目录累计调用上限，默认 1，失败和重试都计入 |
| `--cost-per-call` | 自行估算每次请求费用上界，需包含所有参考图、提示词与输出费用 |
| `--budget` | 同一币种下的累计估算限额，默认 0，GUI 使用美分并在内部换算为美元 |
| `--retries` | 每项最多额外尝试次数，默认 2，仍受总上限约束 |

这只能限制按输入估算的费用。服务端实际账单可能更高。每次请求前写入输出目录的 `calls.sqlite3`。多个批次共用该目录时共用额度，换目录会重新计数。单批中断后用相同配置继续，必要时在重新确认费用后提高累计上限。建议先做 3 至 5 张并检查标签，再扩大数量。

## 生成后检查

同名 JSON 保存任务、参考图文件名和摘要、模型、提示词、用量（若有）、原图关系与 RGB 标识。再次运行会验证已有输出和记录，文件不完整时停止，请先检查并备份。程序拒绝与参考图、输出目录或数据集中已有 RGB 像素完全相同的返回图。相似构图仍需人工去重。

程序对每张新图重新运行 `auto_label`，AI 增强保留 `parent_sample_id`，不会沿用父样本掩码。请在标注 GUI 检查折痕、遮挡、错误角点和裁剪边界，修正或拒绝不可靠标签。使用相同种子重新划分并运行数据验证，检查同一原图的所有派生图都在同一组。
