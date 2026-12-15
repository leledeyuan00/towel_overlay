# 实拍毛巾：采集、标注与独立复核

先用下面这张照片练习：[原图](../pics/towel_tem/20261213-221014.jpg) · [模型预标](../outputs/annotation_check/prelabel.png) · [局部纠正](../outputs/annotation_check/corrected.png)。这张图曾用于开发，不要把它当作新现场的独立测试图。

![演示：右侧轮廓内的黄绿边带、两个蓝色角点和灰色遮挡区](../outputs/annotation_check/manual.png)

图中只演示了**右侧一段缝边**。粉线和紫色箭头是编辑辅助线，不属于标注通道。左侧有大量未标部分，不能照此直接通过整图审核。

## 先分组，再导入

**现场先拍参考物。** 每个款式找一条同批毛巾，正反面分别拍全幅平铺照，尽量正俯视，四角都留出余量。再分别拍长边和短边的针脚近景，记录实际长宽、包边宽度及正反面。固定相机补拍一张空桌或空带。另选一些已知方向的翻折样本，记录哪些边可确认长短、哪些确实无法区分。不要把这些记录叠到 RGB 上。[模板四角示例](../outputs/template_edges/flat.jpg) · [自定义模板命令](template_edges.md)

1. 只采集原始 RGB，不带叠加、深度、时间戳文字或工具界面。保留原始分辨率和相机朝向，照片目录里不要混入标签图、模型输出或生成提示词 JSON。保留原片备份。
2. 给每次重新摆放的毛巾堆分配组号。记录原文件名、组号、拍摄批次、相机、背景、光线和用途。固定机位与腕部机位拍同一堆、连拍、同一视频相邻帧、裁剪版本都归同一组。按能产生重复的最大单元分配，例如同一次连续作业或同一批毛巾；不要只按文件名随机拆分。
3. 先按组决定用途。开发、人工验证、最终测试分别建立独立输入目录和独立数据根，例如 `field/dev`、`field/val_manual`、`field/test_manual`。把同组所有图放进同一个用途；不要让同一批先参与预标修正或训练，又充当独立测试。若目标是跨班次或跨机位，整班次或机位留出。保留分组表，后期补拍沿用。
4. 每组挑有差异的画面：白桌、黑带、绿带，单条和多层，亮暗对比、运动模糊、强折痕、局部遮挡、看不到角的堆叠。优先增加独立摆放次数，少取几乎相同的连续帧。

## 启动与保存

在项目根目录运行。需有桌面及 Tk。下面两个例子都在独立目录练习；首次打开导入指定照片，关闭窗口后运行检查，再次打开省略 `--input` 即可继续。目录导入只读该层图片，不递归。

Windows PowerShell：

```powershell
$py = ".\.venv\Scripts\python.exe"
$root = "field/practice"
& $py -m towel_features annotate --root $root --input pics/towel_tem/20261213-221014.jpg --checkpoint checkpoints/best.pt
& $py -m towel_features validate-dataset --root $root
& $py -m towel_features annotate --root $root
```

Linux：

```bash
py=.venv/bin/python
root=field/practice
"$py" -m towel_features annotate --root "$root" --input pics/towel_tem/20261213-221014.jpg --checkpoint checkpoints/best.pt
"$py" -m towel_features validate-dataset --root "$root"
"$py" -m towel_features annotate --root "$root"
```

正式工作时**同时更换** `--input` 与 `--root`。例如 `annotate --input field_raw/val_manual --root field/val_manual`。输入是待导入照片，根目录用于保存项目数据，不要指向原片目录。导入按校正朝向后的 RGB 内容生成 ID，同图换名不会在同一根重复导入。

## 描线与复核

1. **找真边。** 放大后检查包边、针脚和布面走向。滚轮缩放，右键拖动平移。切换“原图 / 标签 / 叠加”，用透明度和图层开关核对。不要把阴影、折痕、织纹变化、画面裁切线或遮挡轮廓直接当缝边。
2. **画内外边。** 选“边缘折线”（1），沿可见物理边界逐点单击。紫色箭头必须指向这一层毛巾内部；按 X 翻转，Enter 完成。黄色 outer 从真实边界向里，绿色 inner 与它紧邻、位置更靠里。示例底边从左向右画，布在上方，所以选“沿线左侧为内”。选中已有折线改方向或带宽后点“应用参数到所选”。默认外宽、内宽各 12 像素，只适合练习；先在原始分辨率确定本批口径。透视变化大或被遮挡时分段画，勿穿过遮挡连线。
3. **点真实角。** “角点”（2）单击可见的原始角尖，调整半径。允许蓝色角区与黄绿带重叠；不要按轮廓拐点凑满四角。角尖被完全挡住时不点。默认圆盘可能越出布面；采用可见材料口径时，用“橡皮擦”（5）仅选“角点”擦去越界部分，保留下面的边带。
4. **标不确定区。** “忽略区”（6）圈出难判断或未检查区域，Enter 闭合。灰色 ignore 同时屏蔽三个通道。已确认是普通折痕的区域应留作背景负例。灰区补标前先用橡皮擦选“忽略”清掉相应部分，隐藏图层不等于清除。画笔（4）或多边形（3）作用于选定层。“全部（擦除）”会同时清掉 ignore 和三个特征层。
5. **修正与保存。** “选择 / 移动”（7）拖动顶点；Esc 放弃未完成图形，Ctrl+Z 撤销，Ctrl+Y 重做。完成当前线段或多边形后 Ctrl+S 保存，检查底栏“已保存”；A/D 切图再切回检查。快捷键在画布获得焦点时使用，不在参数输入框中使用。
6. **明确审核。** 检查整图每个可见区域，尤其边带方向、可见角、漏标和灰区。未检查处不会自动忽略，三类全空且没有 ignore 的像素会作背景。确认后点“通过审核”；不合格图点“剔除”。已剔除的未标注原图需先标注才能通过。再次编辑会退回“待审核”。格式验证不替代人工判断。

## 训练辅助与独立验证

**训练用图**可按“模型预标当前”或“预标全部未标注”。指定 `--checkpoint` 只是选权重，不会在打开时执行预测。预标保存为 `model_pseudo / pending`，栅格底图在标注 JSON 的 `base`；用画笔、橡皮擦、折线或角点修正。示例中的旧模型漏掉右侧长边，在右下布面上多标一段；应先核对原图，擦除错误带，再补折线和角。修正后 `label_source=manual`，同时保留 `initial_label_source=model_pseudo`，仍须明确点击审核。仅审核未修改的预测仍为 `model_pseudo`。

**独立人工验证和测试**从未预标的空根开始，不点模型预标，不导入模型生成的 JSON。先独立描线、再由另一人对照原图复核，记录审核人及分歧处理。确认 `source=real`、`label_source=manual`、`review_status=reviewed`，排除有预标来源、模型底图或来源不清的旧数据。仅靠 `reviewed` 不能证明盲标。用验证集选择阈值，模型与阈值确定后才看测试集。不要在独立留出根执行增强或训练。

每个根运行 `validate-dataset --root 路径`，核对 `metadata/`、`annotations/` 和四层二值 PNG 与原图、叠加图一致，另查分组表无交叉。命令不会识别两张不同 RGB 是否来自同一现场。默认 `split` 也会接纳待审标签，`--reviewed-only` 只检查审核状态；`parent_sample_id` 能约束已有父子关系，但普通导入不会从文件名推断连拍组。**对未登记父子关系的连拍不可直接随机 split。** 只有每组只保留一张、各组确实独立的开发集，才可在该根使用 `split --source real --reviewed-only --seed 42`（至少三组）。锁定且备份划分后仅增强训练部分；原标注修改后重新检查衍生样本、划分和验证结果。详见[标签格式](labels.md)。

## 实测记录

Linux、Python 3.11.18、Tk 9.0、Xvfb。运行 [GUI 单元测试](../tests/test_gui.py) 6 项通过。另用[隔离检查脚本](../tests/field_annotation_check.py) 导入两张实拍，分别从空白和旧权重预标开始，实际触发键鼠操作、保存、切换、重开、审核状态及覆盖保护；两次 CLI 验证均返回 `2 samples validated`。见[检查记录和输入摘要](../outputs/annotation_check/check.json)。审核动作由脚本模拟，演示标注已随临时目录删除，没有新增人工真值或训练数据。Windows 命令未在本机实测。

下面是本次无桌面环境的复测方式，要求系统能找到 `xvfb-run`、Xvfb 和项目虚拟环境；本机另在 PATH 前加入了临时目录 `/tmp/towel-xvfb-oTQePP/usr/bin`。第二条会产生三张截图和检查记录，请另选输出路径保留原报告。

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 xvfb-run -a .venv/bin/python -m unittest tests.test_gui -v
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 xvfb-run -a .venv/bin/python -m tests.field_annotation_check --out outputs/annotation_recheck
```
