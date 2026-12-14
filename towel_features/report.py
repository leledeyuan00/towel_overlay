"""Build local comparison sheets and link per-frame evidence for the PoC."""

from html import escape
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .data import metadata_index, read_json


def font(size, bold=False):
    for file in (
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(file, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sheet(rows, output):
    width, step = 342, 350
    height = 100 + step * len(rows)
    bg = "#101820"
    page = Image.new("RGB", (1460, height), bg)
    draw = ImageDraw.Draw(page)
    draw.text((30, 16), "RGB   /   TOWEL FEATURES", font=font(19, True), fill="#71dfcc")
    draw.text(
        (1430, 16),
        "STAGE 1      /      RESNET18  +  U-NET",
        font=font(16, True),
        fill="#b8c4cf",
        anchor="ra",
    )
    for i, title in enumerate(["Original RGB", "Pseudo-label", "Prediction", "Overlay"]):
        draw.text((30 + 352 * i, 53), title, font=font(23, True), fill="white")
    for pos, (name, folder, scene) in enumerate(rows):
        y = pos * step + 94
        with Image.open(folder / "comparison.png") as sample:
            tile = sample.width // 4
            for k in range(4):
                frame = sample.crop((tile * k, 0, tile * (k + 1), sample.height))
                thumb = ImageOps.contain(frame, (width, 304), Image.Resampling.LANCZOS)
                page.paste(
                    thumb, (30 + 352 * k + (width - thumb.width) // 2, y + (304 - thumb.height) // 2)
                )
        details = read_json(folder / "geometry.json")
        line = f"{name}     /     {scene.upper()}      +      {len(details['edges'])} edge fragments     /     {len(details['grasps'])} grasp candidates"
        draw.text((30, y + 312), line, font=font(16), fill="#d4e0e9")
        draw.line((30, y + 340, 1430, y + 340), fill="#2f424f")
    page.save(output, quality=94, subsampling=0)


def main():
    output = Path("outputs")
    report = read_json("runs/test.json")
    metadata = metadata_index("datasets")
    test = [
        (metadata[sid]["filename"], output / "test" / (sid + ".png"), metadata[sid]["scene"] or "test")
        for sid in report["sample_ids"]
    ]
    test.sort()
    real = [(p.name, p, "real reference") for p in sorted((output / "real").iterdir()) if p.is_dir()]
    # First example of each scenario, with two real references for comparison.
    examples = {}
    for row in test:
        examples.setdefault(row[2], row)
    sheet(list(examples.values()) + real[:1] + real[-1:], output / "overview.jpg")
    for i in range(0, len(test), 5):
        sheet(test[i : i + 5], output / f"test_{i // 5 + 1}.jpg")
    if real:
        sheet(real, output / "real.jpg")
    lines = [
        "# 预测结果索引",
        "",
        "按合成测试集和本地参考照片分别列出。每张对比图从左至右为原图、伪标签、后处理后的预测、叠加结果。灰色区域不计损失。",
        "",
        "[测试指标](../runs/test.json) · [训练曲线](../runs/loss.png) · [对比总览](overview.jpg)",
        "",
    ]
    for title, group in [("独立合成测试集", test), ("本地参考照片", real)]:
        lines.extend(
            [
                f"## {title}",
                "",
                "|原图|场景|对比|置信图|局部边段|内向可用|抓取候选|",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for name, folder, scene in group:
            path = quote(folder.relative_to(output).as_posix())
            record = read_json(folder / "geometry.json")
            edges = record["edges"]
            n = sum(e["inward_direction"] is not None for e in edges)
            lines.append(
                f"|[{escape(name)}]({path}/original.png)|{scene}|[四图]({path}/comparison.png)|"
                f"[查看]({path}/confidence.png)|{len(edges)}|{n}|[{len(record['grasps'])}]({path}/geometry.json)|"
            )
        lines.append("")
    (output / "INDEX.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
