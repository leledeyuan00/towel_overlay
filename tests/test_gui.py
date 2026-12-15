"""Exercise real Tk widgets off-screen without opening user data or a camera."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from towel_features import data

try:
    from towel_features import gui
except ModuleNotFoundError as exc:
    if exc.name not in ("tkinter", "_tkinter"):
        raise
    raise unittest.SkipTest("Tk unavailable") from exc


class GuiTests(unittest.TestCase):
    def setUp(self):
        try:
            self.window = gui.create_window()
        except gui.tk.TclError as exc:
            if "display" in str(exc).lower():
                self.skipTest(str(exc))
            raise
        self.window.withdraw()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(self.window.destroy)
        self.addCleanup(self.window.update_idletasks)
        self.images = Path(folder.name)
        self.root = self.images / "ds"
        for i in range(3):
            Image.new("RGB", (120, 80), (i, 0, 0)).save(self.images / f"{i}.png")

    def test_edit_review_save(self):
        editor = gui.Editor(self.window, self.root, path=self.images)
        self.window.update()
        editor.scale = 1.0
        editor.offset[:] = 0
        editor.press(SimpleNamespace(x=10, y=10))
        editor.press(SimpleNamespace(x=80, y=10))
        editor.finish()
        self.assertTrue(editor.masks["outer"][14, 40])
        self.assertTrue(editor.masks["inner"][28, 40])
        editor.undo()
        self.assertFalse(editor.masks["outer"].any())
        editor.redo()
        editor.tool.set(6)
        editor.press(SimpleNamespace(x=10, y=10))
        editor.move(SimpleNamespace(x=10, y=20))
        editor.release(None)
        self.assertEqual(editor.ann["shapes"][0]["points"][0], [10, 20])
        editor.tool.set(1)
        editor.press(SimpleNamespace(x=10, y=20))
        editor.tool.set(4)
        editor.layer.set("角点")
        editor.radius.set(2)
        editor.press(SimpleNamespace(x=10, y=20))
        editor.release(None)
        editor.review("reviewed")
        _, masks, ann, meta = data.load_sample(self.root, editor.meta["sample_id"])
        self.assertEqual(meta["review_status"], "reviewed")
        self.assertEqual(len(ann["shapes"]), 3)
        self.assertFalse(masks["corner"][20, 10])
        self.assertTrue(masks["corner"][25, 10])
        with self.assertRaises(ValueError):
            editor.predict()
        editor.step(1)
        self.assertEqual(editor.meta["review_status"], "unlabeled")
        self.assertEqual(data.validate(self.root), 3)

    def test_filter_filename_and_small_screen(self):
        with (
            patch.object(self.window, "winfo_screenwidth", return_value=1024),
            patch.object(self.window, "winfo_screenheight", return_value=600),
        ):
            editor = gui.Editor(self.window, self.root, path=self.images)
            self.window.update()
        self.assertLessEqual(self.window.winfo_width(), 1024)
        self.assertLessEqual(self.window.winfo_height(), 600)
        self.assertLessEqual(editor.top.winfo_reqwidth(), 984)
        self.assertEqual(editor.scroll.bbox("all")[3], editor.side.winfo_reqheight())
        self.assertIn("0.png", editor.samples.get())
        editor.filter.current(1)
        editor.filter_samples()
        editor.review("rejected")
        editor.step(1)
        self.assertEqual(len(editor.ids), 2)
        self.assertIn("1.png", editor.samples.get())
        editor.filter.current(4)
        editor.filter_samples()
        self.assertEqual(len(editor.ids), 1)
        self.assertIn("0.png", editor.samples.get())
        editor.filter.current(3)
        editor.filter_samples()
        self.assertEqual(editor.filter.current(), 4)
        self.assertEqual(editor.meta["review_status"], "rejected")

    def test_rejected_unlabeled_sample_cannot_skip_annotation(self):
        editor = gui.Editor(self.window, self.root, path=self.images)
        editor.review("rejected")
        editor.step(1)
        editor.step(-1)
        for state in ("reviewed", "pending"):
            with self.assertRaisesRegex(ValueError, "请先完成标注"):
                editor.review(state)
        self.assertEqual(editor.meta["review_status"], "rejected")
        editor.scale = 1.0
        editor.offset[:] = 0
        editor.tool.set(1)
        editor.press(SimpleNamespace(x=40, y=20))
        self.assertEqual(editor.meta["review_status"], "pending")
        editor.review("reviewed")
        self.assertEqual(editor.meta["review_status"], "reviewed")

    def test_wrong_annotation_does_not_replace_labels(self):
        editor = gui.Editor(self.window, self.root, path=self.images)
        path = self.images / "external.json"
        for annotation in (
            {"image_size": [80, 120], "shapes": []},
            {"shapes": [{"type": "corner", "points": [[999, 0]]}]},
            data.from_masks({"outer": np.ones((120, 80), dtype=np.uint8) * 255}),
        ):
            data.write_json(path, annotation)
            with (
                patch.object(gui.filedialog, "askopenfilename", return_value=str(path)),
                patch.object(gui.messagebox, "askyesno") as prompt,
            ):
                with self.assertRaises(ValueError):
                    editor.import_json()
                prompt.assert_not_called()
            self.assertFalse(editor.dirty)
            self.assertEqual(editor.meta["review_status"], "unlabeled")
        data.write_json(
            path, {"image_size": [120, 80], "shapes": [{"type": "corner", "points": [[40, 30]]}]}
        )
        with (
            patch.object(gui.filedialog, "askopenfilename", return_value=str(path)),
            patch.object(gui.messagebox, "askyesno", return_value=True),
        ):
            editor.import_json()
        self.assertTrue(editor.masks["corner"][30, 40])
        editor.save()
        self.assertEqual(data.validate(self.root), 3)

    def test_predict_correct_autosave(self):
        editor = gui.Editor(self.window, self.root, path=self.images)
        editor.predictor = SimpleNamespace(
            predict_batch=lambda batch: [
                {k: np.ones(rgb.shape[:2], np.float32) for k in ("outer", "inner", "corner")}
                for rgb in batch
            ]
        )
        editor.predict(batch=True)
        self.assertTrue(
            all(m["label_source"] == "model_pseudo" for m in data.metadata_index(self.root).values())
        )
        editor.scale = 1.0
        editor.offset[:] = 0
        editor.tool.set(4)
        editor.layer.set("外边缘")
        editor.press(SimpleNamespace(x=10, y=10))
        editor.release(None)
        self.window.after(950, self.window.quit)
        self.window.mainloop()
        self.assertFalse(editor.dirty)
        _, masks, ann, meta = data.load_sample(self.root, editor.meta["sample_id"])
        self.assertEqual(meta["label_source"], "manual")
        self.assertEqual(meta["initial_label_source"], "model_pseudo")
        self.assertEqual(meta["review_status"], "pending")
        editor.undo()
        self.assertEqual(editor.meta["label_source"], "model_pseudo")
        editor.redo()
        editor.review("reviewed")
        editor.step(1)
        editor.step(-1)
        self.assertEqual(editor.meta["review_status"], "reviewed")
        self.assertEqual(editor.meta["initial_label_source"], "model_pseudo")
        editor.scale = 1.0
        editor.offset[:] = 0
        editor.tool.set(1)
        editor.press(SimpleNamespace(x=10, y=10))
        self.assertEqual(editor.meta["review_status"], "pending")
        self.assertEqual(editor.meta["initial_label_source"], "model_pseudo")
        editor.save()
        self.assertIn("base", ann)
        self.assertFalse(masks["outer"][10, 10])
        self.assertTrue(masks["inner"][10, 10])
        self.assertEqual(data.validate(self.root), 3)

    def test_augment_preview_and_batch(self):
        for path in self.images.glob("*.png"):
            sid = data.import_image(self.root, path)
            rgb, _, ann, meta = data.load_sample(self.root, sid)
            ann["shapes"].append({"type": "corner", "points": [[40, 30]], "radius": 5})
            meta.update(review_status="reviewed", label_source="manual")
            data.save_sample(self.root, rgb, data.rasterize((80, 120), ann), ann, meta)
        data.split(self.root)
        app = gui.Augmenter(self.window, self.root)
        app.size.set(90)
        app.preview()
        self.assertEqual(app.rgb.shape, (60, 90, 3))
        with patch.object(gui.messagebox, "askyesno", return_value=True):
            app.generate()
        with patch.object(gui.messagebox, "showinfo") as dialog:
            app.ai()
            dialog.assert_called_once()
        self.assertEqual(data.validate(self.root), 4)
