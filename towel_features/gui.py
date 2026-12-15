"""Local RGB annotation and augmentation windows. No web service required."""

import itertools
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .data import (
    COLORS,
    files,
    from_masks,
    import_image,
    load_sample,
    metadata_index,
    prelabel,
    prediction_masks,
    rasterize,
    read_json,
    save_sample,
)

STATUS = {"unlabeled": "未标注", "pending": "待审核", "reviewed": "已审核", "rejected": "已剔除"}
TOOLS = ("边缘折线", "角点", "多边形", "画笔", "橡皮擦", "忽略区", "选择 / 移动", "圈选擦除")
KINDS = ("edge", "corner", "polygon", "brush", "eraser", "polygon", None, "erase_polygon")
MIN_POINTS = {"polygon": 3, "erase_polygon": 3, "edge": 2}
LAYERS = {
    "外边缘": "outer",
    "内边缘": "inner",
    "角点": "corner",
    "忽略": "ignore",
    "全部（擦除）": "all",
}


def create_window():
    # Some restricted Windows installations can only load a venv-local Tcl/Tk runtime.
    if sys.platform == "win32" and sys.prefix != sys.base_prefix:
        runtime = Path(sys.prefix) / "tcl"
        if (runtime / f"tcl{tk.TclVersion}" / "init.tcl").exists():
            os.environ.setdefault("TCL_LIBRARY", str(runtime / f"tcl{tk.TclVersion}"))
            os.environ.setdefault("TK_LIBRARY", str(runtime / f"tk{tk.TkVersion}"))
    return tk.Tk()


def button(parent, text, command, side="left"):
    ttk.Button(parent, text=text, width=0, command=command).pack(side=side, padx=3, pady=2)


def row(parent):
    frame = ttk.Frame(parent)
    frame.pack(fill="x", pady=2)
    return frame


def spin(parent, text, value, minimum=1, maximum=512, width=5):
    ttk.Label(parent, text=text).pack(side="left", padx=3)
    var = tk.IntVar(parent, value)
    ttk.Spinbox(parent, textvariable=var, from_=minimum, to=maximum, width=width).pack(side="left")
    return var


def dimensions(var, low=1, high=512):
    try:
        value = var.get()
    except tk.TclError:
        value = None
    if value is None or not low <= value <= high:
        raise ValueError(f"请填入 {low} 至 {high} 的整数")
    return value


def _explain(exc):
    text = str(exc)
    for prefix, hint in (
        ("No images in", "此文件夹中没有支持的图像，请选择含 JPG、PNG 或 TIFF 的目录。"),
        ("cannot identify image", "图片无法解码，请检查文件格式或换一张图片。"),
        ("Invalid base mask", "基础掩码与原图尺寸不一致，请换用本图对应的标注文件。"),
        ("Need at least 16 pixels", "长边至少需 16 像素，填 0 可保持原尺寸。"),
        ("OPENAI_API_KEY", "尚未配置 OPENAI_API_KEY，可先用离线计划。"),
        ("Split the dataset", "请先划分数据集，并选择标有「训练」的图片。"),
        ("Selected parent", "该图已不适合训练，请检查审核状态后重新划分数据集。"),
        ("Output directory's cumulative", "本目录累计调用次数或预算已用完，请检查调用记录。"),
    ):
        if text.startswith(prefix):
            return hint
    if isinstance(exc, FileNotFoundError):
        return f"找不到文件，请检查路径或重新导入样本。\n{exc.filename or text}"
    if isinstance(exc, PermissionError):
        return f"无法访问文件，请检查读写权限及文件占用情况。\n{text}"
    if any("\u4e00" <= c <= "\u9fff" for c in text):
        return text
    return f"请检查所选文件、参数及数据集完整性。\n{text}"


def _read_annotation(path, size):
    path = Path(path)
    ann = read_json(path)
    if not isinstance(ann, dict) or not isinstance(ann.get("shapes"), list):
        raise TypeError("请从 annotations 目录选择含 shapes 的标注 JSON。")
    expected = ann.get("image_size")
    if expected is None and "imageWidth" in ann:
        expected = [ann["imageWidth"], ann.get("imageHeight")]
    if expected is None and "width" in ann:
        expected = [ann["width"], ann.get("height")]
    metadata = path.parent.parent / "metadata" / path.name
    if expected is None and path.parent.name == "annotations" and metadata.is_file():
        expected = read_json(metadata).get("image_size")
    if expected is not None and expected != size:
        raise ValueError(f"标注尺寸 {expected} 与当前图像 {size} 不一致，请选择对应的 JSON。")
    for i, shape in enumerate(ann["shapes"], 1):
        try:
            kind = shape["type"]
            pts = np.asarray(shape["points"], dtype=float)
            minimum = MIN_POINTS.get(kind, 1)
            if (
                not kind
                or kind not in KINDS
                or pts.ndim != 2
                or pts.shape[1] != 2
                or len(pts) < minimum
                or not np.isfinite(pts).all()
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"第 {i} 个图形格式错误，请检查 type 和 points 像素坐标。") from exc
        # Warped geometry legitimately extends outside a crop.
        if not ann.get("warped") and (np.any(pts < 0) or np.any(pts > size)):
            raise ValueError(f"第 {i} 个图形坐标超出当前图像 {size}，请核对标注尺寸。")
    masks = rasterize(size[::-1], ann)
    if any(np.any((mask != 0) & (mask != 255)) for mask in masks.values()):
        raise ValueError("基础掩码必须仅含 0 和 255，请检查导入文件。")
    return ann


class Workspace:
    """Pan and zoom a bounded viewport, even for large input photos."""

    def __init__(self, window, root, title):
        self.window, self.root = window, Path(root)
        window.title(title)
        default_width = min(1140, window.winfo_screenwidth() - 40)
        default_height = min(760, window.winfo_screenheight() - 95)
        left = (window.winfo_screenwidth() - default_width) // 2
        top = (window.winfo_screenheight() - default_height - 65) // 2
        window.geometry(f"{default_width}x{default_height}+{left}+{top}")
        window.minsize(min(default_width, 800), min(default_height, 480))
        window.report_callback_exception = lambda typ, exc, tb: messagebox.showerror(
            "操作失败", _explain(exc)
        )
        self.top = row(window)
        self.message = tk.StringVar(window)
        ttk.Label(window, textvariable=self.message, padding=(8, 6)).pack(side="bottom", fill="x")
        sidebar = ttk.Frame(window)
        sidebar.pack(side="right", fill="y")
        self.scroll = tk.Canvas(sidebar, width=1, height=1, highlightthickness=0)
        scrollbar = ttk.Scrollbar(sidebar, command=self.scroll.yview)
        scrollbar.pack(side="right", fill="y")
        self.scroll.configure(yscrollcommand=scrollbar.set)
        self.scroll.pack(fill="y", expand=True)
        self.side = ttk.Frame(self.scroll, padding=8)
        self.scroll.create_window(0, 0, window=self.side, anchor="nw")
        self.side.bind(
            "<Configure>",
            lambda _: self.scroll.configure(
                width=self.side.winfo_reqwidth(), scrollregion=self.scroll.bbox("all")
            ),
        )
        self.canvas = tk.Canvas(window, bg="#18222e", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.mode = tk.StringVar(window, "叠加")
        self.stroke_masks = None
        self.alpha = tk.DoubleVar(window, 0.55)
        self.show = {k: tk.BooleanVar(window, True) for k in COLORS}
        self.rgb = None
        self.pan = None
        self.scale, self.offset = 1.0, np.zeros(2)
        self.canvas.bind("<Configure>", self.fit)
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Button-4>", self.zoom)
        self.canvas.bind("<Button-5>", self.zoom)
        self.canvas.bind("<ButtonPress-3>", self.start_pan)
        self.canvas.bind("<B3-Motion>", self.move_pan)
        button(self.top, "适应窗口", self.fit)
        self.samples = ttk.Combobox(self.top, state="readonly", width=14)
        self.samples.pack(side="left", padx=4, fill="x", expand=True)
        self.samples.bind("<<ComboboxSelected>>", lambda _: self.open(self.samples.current()))
        button(self.top, "上一张", lambda: self.step(-1))
        button(self.top, "下一张", lambda: self.step(1))
        self.ids = []
        self.index = 0

    def views(self):
        bar = row(self.side)
        for mode in ("原图", "标签", "叠加"):
            ttk.Radiobutton(bar, text=mode, variable=self.mode, value=mode, command=self.draw).pack(
                side="left", padx=3
            )
        ttk.Scale(
            bar, from_=0, to=1, variable=self.alpha, length=86, command=lambda _: self.draw()
        ).pack(side="left")
        bar = row(self.side)
        for i, (key, color) in enumerate(COLORS.items()):
            tk.Label(bar, bg="#{:02x}{:02x}{:02x}".format(*color), width=1).pack(side="left")
            ttk.Checkbutton(bar, variable=self.show[key], text=list(LAYERS)[i], command=self.draw).pack(
                side="left", padx=(0, 4)
            )
        ttk.Label(self.side, text="滚轮局部放大   ·   按住右键平移").pack(anchor="w", pady=5)

    def step(self, increment):
        if self.ids:
            self.open((self.index + increment) % len(self.ids))

    def fit(self, event=None):
        if self.rgb is None:
            self.draw()
            return
        size = np.array([self.canvas.winfo_width(), self.canvas.winfo_height()])
        shape = np.array(self.rgb.shape[1::-1])
        self.scale = min(size / shape)
        self.offset = (size - self.scale * shape) / 2
        self.draw()

    def zoom(self, event):
        if self.rgb is None:
            return
        anchor = np.array([event.x, event.y])
        factor = 1.25 if event.delta > 0 or event.num == 4 else 0.8
        scale = np.clip(self.scale * factor, 0.015, 32)
        self.offset = anchor - (anchor - self.offset) * scale / self.scale
        self.scale = scale
        self.draw()

    def start_pan(self, event):
        self.pan = self.offset - [event.x, event.y]

    def move_pan(self, event):
        if self.pan is not None:
            self.offset = self.pan + [event.x, event.y]
            self.draw()

    def draw(self):
        c = self.canvas
        c.delete("all")
        if self.rgb is None:
            c.create_text(c.winfo_width() / 2, c.winfo_height() / 2, text="暂无图像", fill="white")
            return
        a, (x, y) = self.scale, self.offset
        matrix = np.array([[a, 0, x], [0, a, y]], dtype=np.float64)
        size = (c.winfo_width(), c.winfo_height())
        mode = self.mode.get()
        image = cv2.warpAffine(self.rgb, matrix, size, borderValue=(24, 34, 46))
        if mode != "原图":
            if mode == "标签":
                image[:] = 0
            ink = image.copy()
            masks = self.stroke_masks or self.masks
            for key, color in COLORS.items():
                if self.show[key].get():
                    mask = cv2.warpAffine(masks[key], matrix, size, flags=cv2.INTER_NEAREST)
                    ink[mask != 0] = color
            alpha = 1 if mode == "标签" else self.alpha.get()
            image = cv2.addWeighted(ink, alpha, image, 1 - alpha, 0)
        self.photo = ImageTk.PhotoImage(Image.fromarray(image), master=c)
        c.create_image(0, 0, image=self.photo, anchor="nw")
        self.guides()

    def guides(self):
        pass


class Editor(Workspace):
    def __init__(self, window, root, checkpoint="checkpoints/best.pt", path=None):
        super().__init__(window, root, "毛巾特征标注")
        self.checkpoint = Path(checkpoint)
        self.predictor = None
        self.pending_save = None
        self.dirty = False
        self.history, self.future = [], []
        self.points, self.drag = [], None
        self.tool = tk.IntVar(window, 0)
        self.layer = tk.StringVar(window, "外边缘")
        self.inward = tk.IntVar(window, 1)
        self.autosave = tk.BooleanVar(window, True)
        button(self.top, "导入图片", lambda: self.import_files(filedialog.askopenfilename()))
        button(self.top, "导入目录", lambda: self.import_files(filedialog.askdirectory()))
        button(self.top, "保存", self.save, "right")
        ttk.Checkbutton(self.top, text="自动保存", variable=self.autosave, command=self.schedule).pack(
            side="right"
        )
        self.filter = ttk.Combobox(
            self.top, state="readonly", width=8, values=["全部状态", *STATUS.values()]
        )
        self.filter.pack(side="left", padx=3)
        self.filter.current(0)
        self.filter.bind("<<ComboboxSelected>>", self.filter_samples)
        self.views()
        tools = ttk.LabelFrame(self.side, text="标注工具", padding=6)
        tools.pack(fill="x")
        for i, name in enumerate(TOOLS):
            ttk.Radiobutton(
                tools, variable=self.tool, value=i, text=f"{i + 1}  {name}"
            ).grid(row=i // 2, column=i % 2, sticky="w", padx=6, pady=2)
        bar = row(self.side)
        ttk.Combobox(
            bar, state="readonly", textvariable=self.layer, values=tuple(LAYERS), width=13
        ).pack(side="left")
        self.radius = spin(bar, "半径 px", 18)
        bar = row(self.side)
        self.outer = spin(bar, "外宽", 12)
        self.inner = spin(bar, "内宽", 12)
        bar = row(self.side)
        for sign, name in ((1, "沿线右侧为内"), (-1, "沿线左侧为内")):
            ttk.Radiobutton(bar, variable=self.inward, value=sign, text=name, command=self.guides).pack(
                side="left", padx=3
            )
        bar = row(self.side)
        button(bar, "完成 Enter", self.finish)
        button(bar, "撤销 Ctrl+Z", self.undo)
        button(bar, "重做 Ctrl+Y", self.redo)
        self.selection = ttk.Combobox(self.side, state="readonly")
        self.selection.pack(fill="x", pady=3)
        self.selection.bind("<<ComboboxSelected>>", lambda _: self.select(self.selection.current() - 1))
        bar = row(self.side)
        button(bar, "应用参数到所选", self.update_selected)
        button(bar, "删除所选", self.delete_selected)
        button(bar, "导入 JSON", self.import_json)
        ttk.Label(
            self.side,
            text="单击连线，X 翻转内侧，Esc 取消\n按 7 拖动顶点，分段画线可调整局部宽度\nA / D 切换样本，Ctrl+S 保存",
            foreground="#3d556b",
        ).pack(anchor="w", pady=4)
        bar = row(self.side)
        button(bar, "模型预标当前", self.predict)
        button(bar, "预标全部未标注", lambda: self.predict(True))
        bar = row(self.side)
        button(bar, "通过审核", lambda: self.review("reviewed"))
        button(bar, "待审核", lambda: self.review("pending"))
        button(bar, "剔除", lambda: self.review("rejected"))
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.tool.trace_add("write", self.tool_changed)
        window.bind("<KeyPress>", self.key)
        window.bind("<Control-s>", lambda _: self.save())
        window.bind("<Control-z>", lambda _: self.undo())
        window.bind("<Control-y>", lambda _: self.redo())
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        if path:
            self.import_files(path)
        elif self.ids:
            self.open(0)
        else:
            self.message.set("请先导入单张图片或一个图片目录")

    def tool_changed(self, *_):
        self.cancel()
        if self.tool.get() in (4, 7):
            self.layer.set("全部（擦除）")
        elif self.layer.get() == "全部（擦除）":
            self.layer.set("外边缘")

    def key(self, event):
        if isinstance(event.widget, (ttk.Spinbox, ttk.Combobox)):
            return
        k = event.keysym
        if k in tuple("12345678"):
            self.tool.set(int(k) - 1)
        elif k == "x":
            self.inward.set(-self.inward.get())
            self.guides()
        elif k in ("a", "d"):
            self.step(1 if k == "d" else -1)
        elif k == "Return":
            self.finish()
        elif k == "Escape":
            self.cancel()
        elif k == "Delete":
            self.delete_selected()

    def refresh(self):
        self.records = metadata_index(self.root)
        self.filter.current(0)
        self._choices()

    def _choices(self, pin=None):
        # Keep a just-reviewed sample open for Undo until the next navigation.
        self.active_filter = self.filter.current()
        status = (None, *STATUS)[self.active_filter]
        ids = [
            sid
            for sid, m in self.records.items()
            if not status or m["review_status"] == status or sid == pin
        ]
        self.ids = sorted(
            ids,
            key=lambda sid: (
                self.records[sid]["source"] == "augmented",
                self.records[sid].get("filename", sid),
            ),
        )
        self.samples["values"] = [
            f"{STATUS[self.records[sid]['review_status']]}  {self.records[sid].get('filename', sid)}  · {sid[-6:]}"
            for sid in self.ids
        ]
        if pin in self.ids:
            self.index = self.ids.index(pin)
            self.samples.current(self.index)

    def filter_samples(self, event=None):
        chosen = self.filter.current()
        self.filter.current(self.active_filter)
        if not self.leave():
            return
        old = self.active_filter
        self.filter.current(chosen)
        self._choices()
        if not self.ids:
            self.filter.current(old)
            self._choices(self.meta["sample_id"] if self.rgb is not None else None)
            self.message.set("没有匹配的样本，已保留原筛选条件。")
            return
        if self.rgb is not None and self.meta["sample_id"] in self.ids:
            self.index = self.ids.index(self.meta["sample_id"])
            self.samples.current(self.index)
            self.status()
        else:
            self.open(0)

    def import_files(self, path):
        if not path or not self.leave():
            return
        imported, errors = [], []
        for item in files(path):
            try:
                imported.append(import_image(self.root, item))
            except (OSError, ValueError, TypeError, cv2.error, Image.DecompressionBombError) as exc:
                errors.append(f"{item.name}  {_explain(exc)}")
        if imported:
            self.refresh()
            self.open(self.ids.index(imported[0]))
        if errors:
            messagebox.showwarning(f"有 {len(errors)} 张导入失败", "\n".join(errors[:5]))

    def leave(self):
        if self.points and not messagebox.askyesno("未完成", "放弃正在绘制的线或多边形？"):
            return False
        self.cancel()
        self.save()
        return True

    def close(self):
        if self.leave():
            self.window.destroy()

    def open(self, index):
        if not self.leave():
            self.samples.current(self.index)
            return
        self.rgb, self.masks, self.ann, self.meta = load_sample(self.root, self.ids[index])
        self._choices(self.meta["sample_id"])
        self.history.clear()
        self.future.clear()
        self.shape_list()
        self.fit()
        self.status()

    def status(self):
        m = self.meta
        self.message.set(
            f"{self.index + 1}/{len(self.ids)}   {m.get('filename', m['sample_id'])}"
            f"   {self.rgb.shape[1]} × {self.rgb.shape[0]}   {m['label_source']}"
            f"   {STATUS[m['review_status']]}   {'未保存' if self.dirty else '已保存'}"
        )

    def schedule(self):
        if self.pending_save:
            self.window.after_cancel(self.pending_save)
            self.pending_save = None
        if self.dirty and self.autosave.get():
            self.pending_save = self.window.after(800, self.save)

    def save(self):
        if not self.dirty:
            return
        save_sample(self.root, self.rgb, self.masks, self.ann, self.meta)
        self.dirty = False
        self.schedule()
        self.records[self.meta["sample_id"]] = self.meta
        self._choices(self.meta["sample_id"])
        self.status()

    def apply(self, ann, meta, stack):
        masks = rasterize(self.rgb.shape[:2], ann)
        stack.append((self.ann, self.meta))
        del stack[:-60]
        self.ann, self.meta, self.masks = ann, meta, masks
        self.points, self.drag = [], None
        self.dirty = True
        self.shape_list()
        self.draw()
        self.status()
        self.schedule()

    def change(self, ann):
        meta = dict(self.meta, label_source="manual", review_status="pending")
        if self.meta["label_source"] not in ("none", "manual"):
            meta.setdefault("initial_label_source", self.meta["label_source"])
        self.apply(ann, meta, self.history)
        self.future.clear()

    def undo(self):
        if self.stroke_masks is not None:
            self.cancel()
        elif self.points:
            self.points.pop()
            self.guides()
        elif self.history:
            self.apply(*self.history.pop(), self.future)

    def redo(self):
        if self.future and not self.points:
            self.apply(*self.future.pop(), self.history)

    def review(self, state):
        if self.rgb is None or self.points:
            return
        if state != "rejected" and (
            self.meta["review_status"] == "unlabeled" or self.meta["label_source"] == "none"
        ):
            raise ValueError("请先完成标注")
        self.apply(self.ann, dict(self.meta, review_status=state), self.history)
        self.future.clear()
        self.save()

    def import_json(self):
        if self.rgb is None:
            return
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            size = self.meta["image_size"]
            ann = _read_annotation(path, size)
            if messagebox.askyesno("替换标签", f"请确认标注对应当前图片 {size}。替换后可撤销。"):
                self.change(ann)

    def predict(self, batch=False):
        if self.rgb is None:
            return
        status = self.meta["review_status"]
        if not batch and (
            status in ("reviewed", "rejected") or any(m.any() for m in self.masks.values())
        ):
            if not messagebox.askyesno(
                "替换当前图的标注？",
                f"当前状态：{STATUS[status]}。重新预标会替换当前图片的全部标注和忽略区，"
                "并保存为待审核。切图或关闭前可按 Ctrl+Z 撤销。是否继续？",
                default=messagebox.NO,
            ):
                return
        if not self.leave():
            return
        if batch:
            index = metadata_index(self.root)
            targets = [sid for sid, m in index.items() if m["review_status"] == "unlabeled"]
        else:
            targets = [self.meta["sample_id"]]
        if not targets:
            self.message.set("没有未标注的样本")
            return
        if self.predictor is None:
            if not self.checkpoint.is_file():
                raise ValueError(f"未找到模型 {self.checkpoint}，请先训练或使用 --checkpoint 指定权重。")
            from .learning import Predictor

            self.predictor = Predictor(self.checkpoint)
        if not batch:
            masks = prediction_masks(self.rgb, self.predictor)
            meta = dict(self.meta, label_source="model_pseudo", review_status="pending")
            meta["prelabel"] = {
                "checkpoint": self.checkpoint.name,
                "previous_label_source": self.meta["label_source"],
                "previous_review_status": status,
            }
            self.apply(from_masks(masks), meta, self.history)
            self.future.clear()
            self.save()
            return
        try:
            for i, sid in enumerate(targets, 1):
                self.message.set(f"预测中  {i}/{len(targets)}   {sid}")
                self.window.update_idletasks()
                prelabel(self.root, sid, self.predictor)
        finally:
            self.refresh()
            self.open(self.ids.index(self.meta["sample_id"]))

    def shape_list(self):
        self.selection["values"] = ["选择已有标注…"] + [
            f"{i}   {shape['type']}   {shape.get('layer', '')}   {len(shape['points'])} 点"
            for i, shape in enumerate(self.ann["shapes"], 1)
        ]
        self.selection.current(0)

    def select(self, index):
        self.selection.current(index + 1)
        if index >= 0:
            shape = self.ann["shapes"][index]
            for key, var in (
                ("side", self.inward),
                ("radius", self.radius),
                ("outer_width", self.outer),
                ("inner_width", self.inner),
            ):
                if key in shape:
                    var.set(round(shape[key]))
            for name, layer in LAYERS.items():
                if layer == shape.get("layer"):
                    self.layer.set(name)
        self.guides()

    def params(self, kind):
        if kind == "edge":
            return {
                "outer_width": dimensions(self.outer),
                "inner_width": dimensions(self.inner),
                "side": self.inward.get(),
            }
        if kind == "corner":
            return {"radius": dimensions(self.radius)}
        layer = LAYERS[self.layer.get()]
        if kind not in ("eraser", "erase_polygon") and layer == "all":
            raise ValueError("仅橡皮擦可选择全部图层")
        if kind == "erase_polygon":
            return {"layer": layer}
        return {"layer": layer, "radius": dimensions(self.radius)}

    def update_selected(self):
        i = self.selection.current() - 1
        if i >= 0:
            shapes = self.ann["shapes"].copy()
            shapes[i] = dict(shapes[i], **self.params(shapes[i]["type"]))
            self.change(dict(self.ann, shapes=shapes))
            self.select(i)

    def delete_selected(self):
        i = self.selection.current() - 1
        if i >= 0:
            shapes = self.ann["shapes"].copy()
            del shapes[i]
            self.change(dict(self.ann, shapes=shapes))

    def cancel(self):
        self.points, self.drag = [], None
        if self.stroke_masks is not None:
            self.stroke_masks = None
            self.draw()
        else:
            self.guides()

    def stroke(self, point):
        # Preview the continuous stroke separately from the last committed masks:
        # autosave can fire while the pointer is still down.
        tool = self.tool.get()
        params = self.params(KINDS[tool])
        layer, radius = params["layer"], params["radius"]
        keys = COLORS if layer == "all" else [layer]
        if self.stroke_masks is None:
            self.stroke_masks = self.masks.copy()
            for key in keys:
                self.stroke_masks[key] = self.masks[key].copy()
        start = self.points[-1] if self.points else point
        for key in keys:
            cv2.line(self.stroke_masks[key], start, point, 0 if tool == 4 else 255, 2 * radius)
        self.points.append(point)
        self.draw()

    def position(self, event):
        point = np.rint(([event.x, event.y] - self.offset) / self.scale).astype(int)
        if self.stroke_masks is not None:
            return np.clip(point, 0, np.array(self.rgb.shape[1::-1]) - 1).tolist()
        if self.rgb is not None and np.all(point >= 0) and np.all(point < self.rgb.shape[1::-1]):
            return point.tolist()

    def press(self, event):
        self.canvas.focus_set()
        point = self.position(event)
        if point is None:
            return
        if self.tool.get() == 6:
            candidates = [
                (np.hypot(p[0] - point[0], p[1] - point[1]), i, j)
                for i, s in enumerate(self.ann["shapes"])
                for j, p in enumerate(s["points"])
            ]
            if candidates:
                distance, i, j = min(candidates)
                if distance * self.scale <= 12:
                    self.select(i)
                    self.drag = (i, j)
                    return
            self.select(-1)
            return
        self.select(-1)
        if self.tool.get() in (3, 4):
            self.stroke(point)
            return
        self.points.append(point)
        if self.tool.get() == 1:
            self.finish()
        self.guides()

    def move(self, event):
        point = self.position(event)
        if point is None:
            return
        if self.drag:
            i, j = self.drag
            self.points = self.ann["shapes"][i]["points"].copy()
            self.points[j] = point
        elif self.stroke_masks is not None and point != self.points[-1]:
            self.stroke(point)
            return
        self.guides()

    def release(self, event):
        if self.stroke_masks is not None and event is not None:
            point = self.position(event)
            if point is not None and point != self.points[-1]:
                self.points.append(point)
        if self.drag or self.stroke_masks is not None:
            self.finish()
        self.drag = None

    def finish(self):
        if not self.points:
            return
        shapes = self.ann["shapes"].copy()
        if self.drag:
            i, j = self.drag
            shape = shapes[i]
            pts = shape["points"]
            if len(pts) > 2 and pts[0] == pts[-1] and j in (0, len(pts) - 1):
                self.points[0] = self.points[-1] = self.points[j]
            shapes[i] = dict(shape, points=self.points)
            self.change(dict(self.ann, shapes=shapes))
            self.select(i)
            return
        tool = self.tool.get()
        kind = KINDS[tool]
        if len(self.points) < MIN_POINTS.get(kind, 1):
            self.message.set("边缘至少两个点，多边形至少三个点")
            return
        params = {"layer": "ignore"} if tool == 5 else self.params(kind)
        shapes.append(dict(type=kind, points=self.points, **params))
        self.stroke_masks = None
        self.change(dict(self.ann, shapes=shapes))

    def guides(self):
        c = self.canvas
        c.delete("guide")
        if self.rgb is None:
            return
        i = self.selection.current() - 1
        if self.tool.get() == 6:
            for s in self.ann["shapes"]:
                for x, y in np.array(s["points"]) * self.scale + self.offset:
                    c.create_rectangle(x - 2, y - 2, x + 2, y + 2, fill="white", tags="guide")
        selected = self.ann["shapes"][i] if i >= 0 else None
        points = self.points or (selected["points"] if selected else [])
        if not points:
            return
        pts = np.array(points) * self.scale + self.offset
        if self.stroke_masks is not None:
            x, y = pts[-1]
            r = dimensions(self.radius) * self.scale
            c.create_oval(x - r, y - r, x + r, y + r, outline="#ed5076", width=2, tags="guide")
            return
        if len(pts) >= 2:
            c.create_line(*pts.flat, fill="#ed5076", width=2, tags="guide")
            if len(pts) >= 3 and self.tool.get() == 7:
                c.create_line(*pts[-1], *pts[0], fill="#ed5076", dash=(5, 3), tags="guide")
            if self.tool.get() == 0 or (selected and selected["type"] == "edge"):
                for a, b in itertools.pairwise(pts):
                    center = (a + b) / 2
                    vx, vy = b - a
                    normal = np.array([-vy, vx]) * self.inward.get() / max(np.hypot(vx, vy), 1)
                    c.create_line(
                        *center,
                        *(center + normal * 22),
                        fill="#db45ed",
                        width=3,
                        arrow="last",
                        tags="guide",
                    )
        for x, y in pts:
            c.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#ed5076", tags="guide")


class Augmenter(Workspace):
    def __init__(self, window, root):
        super().__init__(window, root, "毛巾数据增强")
        self.views()
        self.timer = None
        self.params = {}
        for key, title, upper, default in (
            ("rotation", "旋转 °", 180, 35),
            ("scale", "缩放", 0.8, 0.15),
            ("crop", "裁剪", 0.8, 0.08),
            ("perspective", "透视", 0.2, 0.03),
            ("photo", "光照及噪声", 2, 1.0),
        ):
            bar = row(self.side)
            ttk.Label(bar, text=title, width=12).pack(side="left")
            var = self.params[key] = tk.DoubleVar(window, default)
            tk.Scale(
                bar,
                variable=var,
                from_=0,
                to=upper,
                resolution=0.01 if upper < 3 else 1,
                orient="horizontal",
                length=185,
                command=self.queue,
            ).pack(side="left")
        bar = row(self.side)
        self.flip = tk.BooleanVar(window, True)
        ttk.Checkbutton(bar, text="随机翻转", variable=self.flip, command=self.queue).pack(side="left")
        self.size = spin(bar, "长边 px（0 保持）", 0, 0, 4096)
        bar = row(self.side)
        self.seed = spin(bar, "种子", 42, 0, 999999)
        self.count = spin(bar, "每图数量", 1, 1, 100)
        for var in (self.size, self.seed):
            var.trace_add("write", self.queue)
        bar = row(self.side)
        button(bar, "换一组", lambda: self.seed.set(self.seed.get() + 1))
        button(bar, "批量生成训练集", self.generate)
        group = ttk.LabelFrame(self.side, text="AI 增强当前图，生成后重新预标注")
        group.pack(fill="x", pady=6)
        ttk.Label(group, text="付费仅限待审核或已审核训练图，额度按目录累计").pack(anchor="w")
        self.prompt = ttk.Entry(group)
        self.prompt.pack(fill="x", pady=3)
        self.prompt.insert(0, "Change the folds and viewing angle")
        bar = row(group)
        self.cost = spin(bar, "估算美分/次", 0, 0, 10000)
        self.limit = spin(bar, "预算美分", 0, 0, 100000)
        bar = row(group)
        self.calls = spin(bar, "累计调用上限", 1, 1, 10000, width=4)
        button(bar, "离线计划", self.ai)
        button(bar, "付费生成…", lambda: self.ai(True))
        index = metadata_index(root)
        manifest = self.root / "splits/split.json"
        train = set(read_json(manifest)["train"]) if manifest.exists() else set()
        self.ids = sorted(index, key=lambda sid: (index[sid]["source"] == "augmented", sid not in train))
        self.samples["values"] = [
            ("训练  " if sid in train else "") + index[sid].get("filename", sid) + " · " + sid[-6:]
            for sid in self.ids
        ]
        if self.ids:
            self.open(0)
        else:
            self.message.set("请先导入图片并划分数据集")

    def open(self, index):
        self.index = index
        self.samples.current(index)
        self.original = load_sample(self.root, self.ids[index])[:3]
        self.preview()

    def queue(self, *_):
        if self.timer:
            self.window.after_cancel(self.timer)
        self.timer = self.window.after(200, self.preview)

    def options(self):
        size = dimensions(self.size, 0, 4096)
        return dict(
            seed=dimensions(self.seed, 0, 999999),
            flip=self.flip.get(),
            size=size or None,
            **{k: v.get() for k, v in self.params.items()},
        )

    def preview(self):
        from .augmentation import transform

        if self.timer:
            self.window.after_cancel(self.timer)
            self.timer = None
        if not self.ids:
            return
        try:
            self.rgb, self.masks, _ = transform(*self.original, **self.options())
        except ValueError as exc:
            self.message.set(_explain(exc))
            return
        self.fit()
        self.message.set("随机效果示例。批量生成时每张训练原图独立采样，验证集和测试集保持原样。")

    def generate(self):
        from .augmentation import augment

        count = dimensions(self.count, 1, 100)
        if not (self.root / "splits/split.json").exists():
            raise ValueError("请先运行 python -m towel_features split")
        if messagebox.askyesno("批量生成", f"为训练集中每张原图生成 {count} 个版本？"):
            ids = augment(self.root, count=count, **self.options())
            self.message.set(f"已处理 {len(ids)} 个增强样本（含已存在）")

    def ai(self, live=False):
        from .generation import ai_augment

        if not self.ids:
            return
        sid = self.ids[self.index]
        count = dimensions(self.count, 1, 100)
        options = {"instruction": self.prompt.get(), "seed": dimensions(self.seed, 0, 999999)}
        if live:
            calls = dimensions(self.calls, 1, 10000)
            cost = dimensions(self.cost, 1, 10000)
            limit = dimensions(self.limit, cost, 100000)
            if not messagebox.askyesno(
                "授权上传与付费",
                f"将 {sid} 的 RGB 原图和提示词发给 OpenAI。\n"
                f"申请生成 {count} 张，允许累计最多 {calls} 次付费请求，预估累计预算 {limit} 美分？\n"
                "估算值由您输入，实际费用以服务商结算为准。",
                default="no",
            ):
                return
            options.update(
                authorized=True, max_calls=calls, budget=limit / 100, cost_per_call=cost / 100
            )
        records = ai_augment(self.root, sid, count, dry_run=not live, **options)
        if live:
            self.message.set(f"已处理 {len(records)} 张，请在标注工具中检查后重新划分数据集。")
        else:
            messagebox.showinfo(f"离线计划共 {len(records)} 张，第一张提示词", records[0]["prompt"])


def augmentation_gui(root):
    window = create_window()
    Augmenter(window, root)
    window.mainloop()


def annotate(args):
    window = create_window()
    Editor(window, args.root, args.checkpoint, args.input)
    window.mainloop()


def add_commands(subparsers):
    parser = subparsers.add_parser("annotate", help="Edit or review RGB annotations")
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--input", type=Path, help="Optional image or directory to import")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pt"))
    parser.set_defaults(func=annotate)
