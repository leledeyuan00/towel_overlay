import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from docs import prelabel_compare as compare
from towel_features import data, simulation
from towel_features.learning import CHANNELS


class PrelabelCompareTests(unittest.TestCase):
    def test_gui_frame_ignore_does_not_change_scoring_area(self):
        rgb = np.zeros((100, 100, 3), np.uint8)
        masks = {key: np.zeros(rgb.shape[:2], np.uint8) for key in data.LAYERS}
        masks["outer"][:, 0] = 255
        with patch.object(compare, "Predictor") as model:
            model.predict_batch.return_value = [{k: masks[k] / 255. for k in CHANNELS}]
            prediction = compare._predict(model, rgb, gui=True)
        self.assertTrue(prediction["ignore"][:, 0].all())
        self.assertFalse(prediction["outer"].any())
        totals = compare.Totals()
        totals.update(prediction, masks)
        self.assertEqual(totals.scores()["classes"]["outer"]["f1"], 0)

    def test_ignore_all_channels_and_count_false_alarm_once(self):
        masks = {key: np.zeros((32, 32), np.uint8) for key in data.LAYERS}
        masks["ignore"][:8] = 255
        prediction = {key: masks["ignore"] > 0 for key in CHANNELS}
        for key in CHANNELS:
            masks[key][12:16, 8:12] = 255
            prediction[key][12:16, 8:12] = True
        totals = compare.Totals()
        totals.update(prediction, masks)
        for stats in totals.scores()["classes"].values():
            self.assertEqual(stats["f1"], 1.)
            self.assertEqual(stats["predicted_pixels"], 16)
        prediction["corner"][:] = False
        totals.update(prediction, masks)
        masks["corner"][:] = 0
        prediction["corner"][14:16, 14:16] = True
        prediction["corner"][20:22, 20:22] = True
        totals.update(prediction, masks)
        masks["ignore"][:] = 255
        totals.update(prediction, masks)
        scores = totals.scores()
        self.assertEqual(scores["corner_matches"], 1)
        self.assertEqual(scores["corner_missed"], 1)
        self.assertEqual(scores["corner_spurious"], 2)
        self.assertEqual(scores["no_corner_images"], 1)
        self.assertEqual(scores["no_corner_false_positives"], 1)

    def test_real_photos_never_scored(self):
        ids = [f"sid_{i}" for i in range(150)]
        rgb = np.zeros((16, 32, 3), np.uint8)
        masks = {key: np.zeros(rgb.shape[:2], np.uint8) for key in data.LAYERS}
        meta = dict(source="simulation", label_source="simulation", review_status="pending",
                    simulation=dict(kind="plush"))
        real = {f"photo_{i}": dict(source="real") for i in range(6)}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(data, "load_split", return_value={"test": ids}),
              patch.object(data, "metadata_index", return_value=real),
              patch.object(data, "load_sample", return_value=(rgb, masks, {}, meta)) as load,
              patch.object(data, "read_rgb", return_value=rgb) as read,
              patch.object(compare, "digest", return_value="mock"),
              patch.object(compare, "Predictor") as predictor):
            model = predictor.return_value
            model.size, model.device = 32, "cpu"
            model.predict_batch.return_value = [{k: np.full(rgb.shape[:2], .5) for k in CHANNELS}]
            output = Path(tmp)
            report = compare.compare(output / "test", output / "real", output, "cpu")
            self.assertEqual(load.call_count, 150)
            self.assertEqual(read.call_count, 6)
            self.assertEqual(model.predict_batch.call_count, 3 * 156)
            self.assertEqual(report["test_preview_ids"], [ids[i] for i in (0, 30, 60, 89, 119, 149)])
            self.assertFalse(report["real_scored"])
            self.assertEqual(report["real_preview_ids"], sorted(real))
            self.assertEqual(set(report["models"]), {"default", "v8", "v9"})
            for scores in report["models"].values():
                self.assertEqual(scores["no_corner_false_positives"], 150)
            self.assertEqual(data.read_json(output / "comparison.json"), report)
            with Image.open(output / "real.jpg") as photos, Image.open(output / "test.jpg") as test:
                self.assertLess(photos.width, test.width)

    def test_versioned_single_holdout_and_gui(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(compare, "Predictor") as predictor,
              patch.object(compare, "digest", return_value="mock")):
            root, out, real = (Path(tmp) / name for name in ("isaac_v10", "v10", "real"))
            mask = np.zeros((32, 32), np.uint8)
            frames = []
            for i in range(3):
                rgb = np.full((32, 32, 3), i, np.uint8)
                frame = simulation.SimulationFrame(rgb, mask, mask, mask, extra={"kind": "plush"})
                sid = simulation.import_frame(root / "dataset", frame)
                frames.append(dict(sample_id=sid, pose=i))
            split = {key: [row["sample_id"]] for key, row in zip(("train", "val", "test"), frames)}
            data.write_json(root / "dataset/splits/split.json", split)
            data.write_json(root / "audit.json", dict(frames=frames))
            data.write_json(out / "split.json", split)
            (real / "images").mkdir(parents=True)
            for i in range(6):
                data.write_json(real / f"metadata/photo{i}.json", dict(source="real"))
                Image.fromarray(rgb).save(real / f"images/photo{i}.png")
            model = predictor.return_value
            model.size, model.device = 32, "cpu"
            probs = {key: np.zeros_like(mask, np.float32) for key in CHANNELS}
            probs["outer"][:, 0] = 1
            model.predict_batch.return_value = [probs]
            with patch.object(compare, "Path", return_value=real):
                report = compare.pipeline_evaluate(root, out, "v10")
            self.assertTrue(report["gui_prelabel"])
            self.assertEqual(report["source_version"], "v10")
            self.assertEqual(report["count"], 1)
            self.assertEqual(report["sample_ids"], split["test"])
            self.assertEqual(report["test_preview_ids"], split["test"])
            self.assertEqual(report["known_pixels"], mask.size)
            self.assertEqual(len(report["real_preview_ids"]), 6)
            self.assertFalse(report["real_scored"])
            self.assertEqual(model.predict_batch.call_count, 3 * 7)
            self.assertEqual(list(report["models"]), ["default", "v9", "v10"])
            paths = [compare.CHECKPOINTS[k] for k in ("default", "v9")] + [out / "resnet/best.pt"]
            self.assertEqual([c.args[0] for c in predictor.call_args_list], paths)
            for scores in report["models"].values():
                self.assertEqual(scores["classes"]["outer"]["predicted_pixels"], 0)
                self.assertEqual(scores["no_corner_images"], 1)
            self.assertEqual(data.read_json(out / "eval/comparison.json"), report)
            for name in ("real", "test"):
                with Image.open(out / f"eval/{name}.jpg") as image:
                    image.verify()

    def test_versioned_requires_training_split_and_unique_audit(self):
        split = dict(train=["a"], val=["b"], test=["c"])
        meta = dict(source="simulation", label_source="simulation", review_status="pending",
                    simulation=dict(kind="plush"), parent_sample_id=None)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(compare, "Predictor") as predictor,
              patch.object(data, "metadata_index", return_value=dict.fromkeys("abc", meta)),
              patch.object(data, "load_split", return_value=split) as current):
            root = Path(tmp)
            data.write_json(root / "split.json", split | dict(train=["b"], val=["a"]))
            with self.assertRaisesRegex(ValueError, "training snapshot"):
                compare.pipeline_evaluate(root, root, "v10")
            data.write_json(root / "split.json", split)
            data.write_json(root / "audit.json", dict(frames=[dict(sample_id=i, pose=1) for i in "abc"]))
            with self.assertRaisesRegex(ValueError, "poses"):
                compare.pipeline_evaluate(root, root, "v10")
            current.return_value = split | dict(test=[])
            data.write_json(root / "split.json", current.return_value)
            with self.assertRaisesRegex(ValueError, "nonempty test"):
                compare.pipeline_evaluate(root, root, "v10")
            predictor.assert_not_called()
