# 局域网网页标注器

网页入口位于 [towel_features/web.py](../towel_features/web.py)，静态界面在 [static](../towel_features/static)。它只使用 Python 标准库 HTTP 服务和浏览器原生 Canvas，不需要 Flask、Node 或外部 CDN。

## 启动

```bash
.venv/bin/python -m towel_features annotate-web \
  --root field/web \
  --input pics/towel_tem \
  --checkpoint runs/v10/resnet/best.pt \
  --host 10.130.1.10 --port 8765
```

`--input` 是导入照片目录，必须是已经存在的目录或单张图片。当前项目可直接使用 `pics/towel_tem`；现场采集时，将它替换成你实际保存照片的目录，例如 `现场照片/第一批`。服务根目录只保存项目数据。若根目录已有照片，可以省略 `--input`。`--checkpoint` 可省略，此时只能人工标注。建议先用 `field/dev`，不要让网页直接打开独立验证或测试根。

例如，先把照片放入目录，再启动：

```bash
mkdir -p field_raw/dev
# 将相机导出的 JPG/PNG 放入 field_raw/dev 后执行
.venv/bin/python -m towel_features annotate-web \
  --root field/dev --input field_raw/dev \
  --checkpoint runs/v10/resnet/best.pt --host 10.130.1.10
```

`--input` 只负责首次导入，不递归读取子目录，也不会修改原始照片；后续继续同一个项目时省略它。

默认 `--host 127.0.0.1`，只有显式指定局域网地址才可被其他设备访问。`--host 0.0.0.0` 会监听所有网卡。启动时生成 8 位以上随机配对码，输入设备不正确的配对码只会收到 401；服务不提供账户、HTTPS 或公网认证，所以不要暴露到公网。长期后台运行时设置 `TOWEL_WEB_CODE`，并把它放在受保护的进程环境中：

```bash
TOWEL_WEB_CODE='replace-with-a-long-random-code' \
  .venv/bin/python -m towel_features annotate-web --root field/web \
  --checkpoint runs/v10/resnet/best.pt --host 10.130.1.10
```

## 操作范围

浏览器版支持边缘折线、角点、多边形、忽略区、拖动画笔、拖动橡皮擦、圈选擦除、图层显示、透明度、缩放、平移、撤销、重做、单图模型预标、保存、通过审核和剔除。坐标以原图像素传给服务器；服务器使用 `towel_features.data.rasterize` 生成四层掩码，再调用 `save_sample` 更新 labeled 和 overlays。

模型预标结果保存为当前页面的临时草稿，修改后标记来源为人工，审核状态回到待审核。服务为每个预标保留短期草稿，未保存草稿不写项目文件。批量操作不通过 HTTP 提供。

每次读取得到 metadata 与 annotation 的 SHA-256 版本摘要。保存必须携带摘要，另一台设备已经保存时返回 HTTP 409；先下载页面草稿或重新载入后再合并。API 只允许受控的 ID 和字段，图片始终从指定数据根读取，不接受任意服务器路径。

## 单手快捷键

画布或页面主体获得焦点时，按字母即可切换工具，不区分大小写。工具按钮和画布光标同步变化。输入配对码、调整半径或选择图层时不会触发工具快捷键。

|按键|操作|
|---|---|
|`A`|选择边缘折线，再按一次保留已画的点。|
|`F` 或 `X`|在边缘工具中翻转内侧箭头，长按只翻转一次。|
|`C`|选择角点，单击落点。|
|`E`|选择橡皮，拖动擦除。|
|`R`|选择圈擦，逐点圈出要擦除的范围，至少三个点。|
|`空格` 或 `Enter`|完成当前折线、多边形、忽略区或圈擦，不保存或审核整张图片。|
|`Esc`|取消未完成的图形。|

例如，按 `A` 沿缝边点选，查看箭头后按需用 `F` 翻转，再按空格完成。按 `C` 点出角点，最后用 `Ctrl+S`（macOS 为 `Cmd+S`）保存整图。

## 验证

本机 Chrome 复测命令：

```bash
PYTHONPATH=/tmp/towel-web-check .venv/bin/python -m tests.web_annotation_check \
  --out outputs/web_check --chrome /usr/bin/google-chrome
```

它使用临时数据根导入两张开发照片，在 1366×820 和 390×844 视口执行模型预标、画线、角点、忽略区、擦除、圈选、保存、切图、审核和重做，然后运行 `data.validate`。本次两种尺寸均通过；`outputs/web_check/` 仅为截图，不是人工真值。
