import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from towel_features import TowelFeatureExtractor
from towel_features.augmentation import augment, transform
from towel_features.data import (
    from_masks,
    import_image,
    lineage,
    load_sample,
    metadata_index,
    rasterize,
    read_json,
    save_sample,
    split,
    validate,
    write_json,
)
from towel_features.geometry import geometry, suppress_frame


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120, 160, 3), np.uint8)
        self.annotation = {
            "shapes": [
                {
                    "type": "edge",
                    "side": 1,
                    "outer_width": 7,
                    "inner_width": 9,
                    "points": [[8, 30], [148, 30]],
                },
                {"type": "corner", "radius": 6, "points": [[8, 30]]},
            ]
        }
        self.masks = rasterize(self.image.shape[:2], self.annotation)
        self.probs = {k: v.astype(np.float32) / 255 for k, v in self.masks.items() if k != "ignore"}

    def test_overlapping_corner_and_band(self):
        m = self.masks
        self.assertEqual(m["outer"][32, 10], 255)
        self.assertEqual(m["corner"][32, 10], 255)
        self.assertEqual(m["inner"][40, 70], 255)
        self.assertFalse(m["inner"][15, 70])
        original = from_masks(m)
        original["shapes"].append(
            {"type": "eraser", "layer": "outer", "radius": 4, "points": [[10, 32]]}
        )
        edited = rasterize(self.image.shape[:2], original)
        self.assertEqual(edited["outer"][32, 10], 0)
        self.assertEqual(edited["corner"][32, 10], 255)

    def test_transform_masks_and_direction(self):
        for seed in range(5):
            rgb, masks, ann = transform(self.image, self.masks, self.annotation, seed, photo=0, size=128)
            rebuilt = rasterize(rgb.shape[:2], ann)
            self.assertEqual(rgb.shape, (96, 128, 3))
            for k, v in masks.items():
                self.assertTrue(np.all((v == 0) | (v == 255)))
                self.assertTrue(np.array_equal(rebuilt[k], v))
            self.assertEqual(ann["shapes"][0]["side"], np.sign(np.linalg.det(ann["homography"])))
            self.assertTrue(
                np.allclose(np.asarray(ann["shapes"][0]["points"])[0], ann["shapes"][1]["points"][0])
            )
        _, masks, _ = transform(
            self.image,
            self.masks,
            self.annotation,
            flip=False,
            scale=0,
            crop=0,
            perspective=0,
            rotation=0,
            photo=1,
        )
        for k in masks:
            np.testing.assert_array_equal(masks[k], self.masks[k])

    def test_local_direction_and_conflict(self):
        g = geometry(self.probs, threshold=0.5, max_distance=18, offset_px=6)
        self.assertGreater(len(g["grasps"]), 0)
        self.assertGreater(g["grasps"][0]["direction"][1], 0.9)
        self.assertEqual(len(g["corners"]), 1)
        self.probs["inner"][21:30, 8:149] = 1.0
        self.assertFalse(geometry(self.probs, max_distance=18)["grasps"])
        self.probs["inner"][:] = 0
        self.probs["inner"][71:80] = 1.0
        self.assertFalse(geometry(self.probs, max_distance=18)["grasps"])

    def test_rendering(self):
        result = dict(
            masks={k: self.masks[k] for k in self.probs},
            probabilities=self.probs,
            **geometry(self.probs),
        )
        out = TowelFeatureExtractor.render_overlay(self.image, result, target_size=(224, 224))
        self.assertEqual(out.shape, (224, 224, 3))
        self.assertGreater(out.max(), 0)
        self.assertFalse(self.image.any())

    def test_frame_suppression_preserves_interior(self):
        self.probs["outer"][:3] = 1
        self.probs["inner"][3:6] = 1
        self.probs["outer"][:32, 80:82] = 1
        clean = suppress_frame(self.probs)
        self.assertFalse(clean["outer"][:3].any())
        self.assertFalse(clean["inner"][:6].any())
        np.testing.assert_equal(clean["outer"][30:], self.probs["outer"][30:])
        self.assertTrue(self.probs["outer"][0].all())

    def test_roundtrip_split_and_augmentation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in range(6):
                path = root / f"sample_{i}.png"
                Image.fromarray(self.image + i).save(path)
                sid = import_image(root, path)
                rgb, _, _, meta = load_sample(root, sid)
                meta["review_status"] = "reviewed"
                save_sample(root, rgb, self.masks, self.annotation, meta)
            before = split(root)
            self.assertEqual([len(x) for x in before.values()], [4, 1, 1])
            children = augment(root, count=1, size=80)
            self.assertEqual(len(children), 4)
            self.assertEqual(validate(root), 10)
            index = metadata_index(root)
            for sid in children:
                self.assertIn(lineage(index, sid), before["train"])
            path = root / "splits/split.json"
            parts = read_json(path)
            parts["test"].append(parts["train"].pop())
            write_json(path, parts)
            with self.assertRaisesRegex(ValueError, "leaked"):
                validate(root)

            # Corrections to a parent make its uncorrected variants stale.
            split(root)
            parent = before["train"][0]
            rgb, _, ann, meta = load_sample(root, parent)
            ann["shapes"][0]["side"] *= -1
            save_sample(root, rgb, rasterize(rgb.shape[:2], ann), ann, meta)
            with self.assertRaisesRegex(ValueError, "Rebuild split"):
                validate(root)
            self.assertEqual(len(split(root)["train"]), 7)
            new_children = augment(root, count=1, size=80)
            self.assertEqual(len(set(new_children) - set(children)), 1)
            self.assertEqual(validate(root), 11)
