"""Same-origin annotation workspace for a trusted local network."""

import hashlib
import json
import math
import os
import secrets
import sys
import re
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import data

STATIC = Path(__file__).with_name("static")
FILES = {"": ("index.html", "text/html"), "editor.js": ("editor.js", "text/javascript"),
         "style.css": ("style.css", "text/css"), "icons.svg": ("icons.svg", "image/svg+xml")}
MIN_POINTS = {"edge": 2, "corner": 1, "polygon": 3, "brush": 1, "eraser": 1, "erase_polygon": 3}


class Conflict(Exception):
    pass


def validate_shapes(shapes, size, original):
    if not isinstance(shapes, list) or len(shapes) > 5000:
        raise ValueError("无效的标注列表")
    remaining = 60000
    for i, shape in enumerate(shapes):
        if i < len(original) and shape == original[i]:
            continue
        if not isinstance(shape, dict):
            raise ValueError("无效图形")
        kind, points = shape.get("type"), shape.get("points")
        if (kind not in MIN_POINTS or not isinstance(points, list)
                or len(points) < MIN_POINTS[kind] or len(points) > remaining):
            raise ValueError("图形点数或类型无效")
        remaining -= len(points)
        for point in points:
            if not isinstance(point, list) or len(point) != 2 or not all(
                type(v) in (float, int) and 0 <= v < bound and math.isfinite(v)
                for v, bound in zip(point, size)
            ):
                raise ValueError("坐标超出图片")
        if kind not in ("corner", "edge"):
            layers = (*data.LAYERS, "all") if kind in ("eraser", "erase_polygon") else data.LAYERS
            if shape.get("layer") not in layers:
                raise ValueError("请选择有效图层")
        if shape.get("side", 1) not in (1, -1):
            raise ValueError("无效的边缘方向")
        for key in ("radius", "outer_width", "inner_width"):
            value = shape.get(key, 12)
            if type(value) is not int or not 1 <= value <= 512:
                raise ValueError("宽度或半径应在 1 至 512 之间")


def revision(meta, annotation):
    payload = json.dumps([meta, annotation], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class Workspace:
    def __init__(self, root, checkpoint=None):
        self.root = Path(root).resolve()
        self.checkpoint = checkpoint
        self.predictor = None
        self.lock = threading.RLock()
        self.drafts = OrderedDict()

    def listing(self):
        samples = [{"id": sid, "filename": m.get("filename") or sid, "status": m["review_status"]}
                   for sid, m in data.metadata_index(self.root).items()]
        return dict(samples=sorted(samples, key=lambda s: s["filename"]),
                    project=self.root.name, model=self.checkpoint.parent.parent.name if self.checkpoint else None)

    def image(self, sid):
        if not data._path(self.root, sid, "metadata").is_file():
            raise FileNotFoundError
        return data._path(self.root, sid, "images").read_bytes()

    def edit(self, sid, action="open", body=None):
        with self.lock:
            rgb, masks, ann, meta = data.load_sample(self.root, sid)
            version = revision(meta, ann)
            if action != "open" and body.get("revision") != version:
                raise Conflict("其他设备已更新此图。请先保留本地草稿，再重新载入。")
            draft = None
            if action == "predict":
                if not self.checkpoint or not self.checkpoint.is_file():
                    raise ValueError("未配置模型")
                if self.predictor is None:
                    from .learning import Predictor
                    self.predictor = Predictor(self.checkpoint)
                masks = data.prediction_masks(rgb, self.predictor)
                ann = data.from_masks(masks)
                draft = secrets.token_hex(16)
                self.drafts[draft] = (sid, version, ann)
                if len(self.drafts) > 32:
                    self.drafts.popitem(last=False)
            elif action in ("preview", "save"):
                draft = body.get("draft")
                if draft:
                    proposal = self.drafts.get(draft)
                    if not proposal or proposal[:2] != (sid, version):
                        raise Conflict("预标草稿已过期，请重新预标")
                    ann = proposal[2]
                    meta = dict(meta, label_source="model_pseudo", review_status="pending",
                                prelabel=dict(checkpoint=self.checkpoint.name,
                                              previous_label_source=meta["label_source"],
                                              previous_review_status=meta["review_status"]))
                shapes = body.get("shapes")
                validate_shapes(shapes, meta["image_size"], ann["shapes"])
                if shapes != ann["shapes"]:
                    if meta["label_source"] not in ("manual", "none"):
                        meta.setdefault("initial_label_source", meta["label_source"])
                    meta.update(label_source="manual", review_status="pending")
                    ann = dict(ann, shapes=shapes)
                masks = data.rasterize(rgb.shape[:2], ann)
                if action == "save":
                    status = body.get("review")
                    if status is not None:
                        if status not in ("reviewed", "rejected"):
                            raise ValueError("无效审核状态")
                        if status == "reviewed" and meta["label_source"] == "none":
                            if not body.get("negative"):
                                raise ValueError("请确认这是无可见特征的负样本")
                            meta["label_source"] = "manual"
                        meta["review_status"] = status
                    data.save_sample(self.root, rgb, masks, ann, meta)
                    version = revision(meta, ann)
                    draft = None
            return dict(id=sid, revision=version, draft=draft, shapes=ann["shapes"],
                        masks=data.from_masks(masks)["base"], size=meta["image_size"],
                        status=meta["review_status"], source=meta["source"], label=meta["label_source"])


def make_handler(workspace, code):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, *args):
            pass

        def reply(self, payload, status=200, content_type="application/json"):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(payload)

        def dispatch(self):
            path = urlsplit(self.path).path.lstrip("/")
            if self.command == "GET" and path in FILES:
                filename, mime = FILES[path]
                return self.reply((STATIC / filename).read_bytes(), content_type=mime + "; charset=utf-8")
            if not secrets.compare_digest(self.headers.get("X-Annotation-Code", "").encode(), code.encode()):
                return self.reply({"error": "配对码不正确或已失效"}, 401)
            parts = path.split("/")
            if self.command == "GET":
                if path == "api/samples":
                    return self.reply(workspace.listing())
                if len(parts) == 3 and parts[:2] == ["api", "image"]:
                    return self.reply(workspace.image(parts[2]), content_type="image/png")
                if len(parts) == 3 and parts[:2] == ["api", "sample"]:
                    return self.reply(workspace.edit(parts[2]))
            if (self.command == "POST" and len(parts) == 4 and parts[:2] == ["api", "sample"]
                    and parts[3] in ("save", "preview", "predict")):
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4000000 or self.headers.get_content_type() != "application/json":
                    raise ValueError("请求过大或格式错误")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("请求格式错误")
                return self.reply(workspace.edit(parts[2], parts[3], body))
            raise FileNotFoundError

        def do_GET(self):
            try:
                self.dispatch()
            except Conflict as exc:
                self.reply({"error": str(exc)}, 409)
            except FileNotFoundError:
                self.reply({"error": "找不到图片或资源"}, 404)
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
                self.reply({"error": "标注参数无效，请检查点数、坐标或宽度"}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self.reply({"error": "操作失败，请检查服务器数据目录及权重"}, 500)

        do_POST = do_GET

    return Handler


def serve(args):
    if args.input:
        if not args.input.exists():
            raise SystemExit(f"找不到 --input 目录或图片：{args.input}。请先创建目录，或改用已有照片目录，例如 pics/towel_tem")
        for path in data.files(args.input):
            data.import_image(args.root, path)
    workspace = Workspace(args.root, args.checkpoint)
    if not data.list_ids(args.root):
        raise SystemExit("数据目录为空，请用 --input 导入 RGB 原图")
    code = os.getenv("TOWEL_WEB_CODE") or secrets.token_urlsafe(12)
    if not re.fullmatch("[a-zA-Z0-9_-]{8,128}", code):
        raise SystemExit("TOWEL_WEB_CODE 需为 8 至 128 位字母、数字、下划线或短横线")
    with ThreadingHTTPServer((args.host, args.port), make_handler(workspace, code)) as httpd:
        print(f"http://{args.host}:{httpd.server_port}/  {args.root}", flush=True)
        if os.getenv("RUNTIME_DIRECTORY") and not os.getenv("TOWEL_WEB_CODE"):
            path = Path(os.environ["RUNTIME_DIRECTORY"]) / "pair"
            with path.open("x", encoding="ascii") as file:
                path.chmod(0o600)
                file.write(code + "\n")
        elif not os.getenv("TOWEL_WEB_CODE"):
            if not sys.stdout.isatty():
                raise SystemExit("后台服务请设置 TOWEL_WEB_CODE")
            print("配对码:", code, flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def add_commands(subparsers):
    parser = subparsers.add_parser("annotate-web", help="Serve the browser annotation workspace")
    parser.add_argument("--root", type=Path, default=Path("field/web"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Omit for independent manual annotation")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.set_defaults(func=serve)
