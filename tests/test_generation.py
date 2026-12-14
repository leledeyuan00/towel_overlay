import base64
import io
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from towel_features import data, generation


class GenerationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.ref = self.root / "reference.png"
        Image.new("RGB", (64, 64), "gray").save(self.ref)
        self.output = self.root / "results"
        self.live = {
            "dry_run": False,
            "authorized": True,
            "cost_per_call": ".1",
            "budget": ".2",
            "max_calls": 3,
            "output": self.output,
        }

    @patch("towel_features.generation.urlopen")
    def test_plan_and_guard(self, api):
        records = generation.generate(self.ref, 100, output=self.output)
        self.assertEqual(
            Counter(r["scene"] for r in records),
            {"flat": 10, "crumpled": 25, "folded": 25, "stack": 20, "pile": 20},
        )
        self.assertEqual(records[:5], generation.generate(self.ref, output=self.output))
        with self.assertRaises(PermissionError):
            generation.generate(self.ref, dry_run=False, output=self.output)
        with self.assertRaises(ValueError):
            generation.generate(self.ref, **dict(self.live, budget=float("nan")))
        self.assertFalse(self.output.exists())
        api.assert_not_called()

    @patch.dict(os.environ, OPENAI_API_KEY="offline-test")
    @patch("towel_features.generation.urlopen")
    def test_request_and_response_contract(self, api):
        encoded = base64.b64encode(b"png bytes").decode()
        result = {"data": [{"b64_json": encoded}], "usage": {"total_tokens": 150}}
        api.return_value = io.BytesIO(json.dumps(result).encode())
        _, images, _ = generation._references(self.ref)
        (record,) = generation.generate(self.ref, count=1)
        raw, usage = generation._edit(images, record)
        request = api.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/images/edits")
        payload = json.loads(request.data)
        self.assertTrue(payload["images"][0]["image_url"].startswith("data:image/png;base64,"))
        self.assertNotIn(self.ref.name, str(payload))
        self.assertEqual(payload["prompt"], record["prompt"])
        self.assertEqual(raw, b"png bytes")
        self.assertEqual(usage, result["usage"])

    @patch.dict(os.environ, OPENAI_API_KEY="offline-test")
    @patch("towel_features.generation.time.sleep")
    @patch("towel_features.generation._edit")
    def test_duplicate_retry_labels_resume_and_folder_budget(self, edit, sleep):
        rgb = Image.new("RGB", (1024, 1024), "#666666")
        raw = io.BytesIO()
        rgb.save(raw, format="PNG")
        # Simulate a duplicate reference, then a unique response.
        self.ref.write_bytes(raw.getvalue())
        parent = data.import_image(self.root, self.ref)
        with self.assertRaisesRegex(ValueError, "training image"):
            generation.ai_augment(self.root, parent, **self.live)
        edit.assert_not_called()
        meta_path = self.root / "metadata" / (parent + ".json")
        data.write_json(meta_path, dict(data.read_json(meta_path), review_status="reviewed"))
        data.write_json(self.root / "splits/split.json", {"train": [parent]})
        rgb.paste("white", (220, 220, 720, 720))
        response = io.BytesIO()
        rgb.save(response, format="PNG")
        edit.side_effect = [(raw.getvalue(), None), (response.getvalue(), {})]
        (record,) = generation.ai_augment(self.root, parent, **self.live)
        self.assertEqual(record["status"], "generated")
        _, masks, _, meta = data.load_sample(self.root, record["sample_id"])
        self.assertTrue(masks["outer"].any())
        self.assertEqual(meta["parent_sample_id"], parent)
        self.assertEqual(meta["generation_prompt"], record["prompt"])
        self.assertEqual(meta["review_status"], "pending")
        (resumed,) = generation.ai_augment(self.root, parent, **self.live)
        self.assertEqual(resumed["status"], "resumed")
        for limits in (self.live, dict(self.live, max_calls=2, budget="1")):
            with self.assertRaisesRegex(RuntimeError, "cap reached"):
                generation.ai_augment(self.root, parent, count=2, **limits)
        self.assertEqual(edit.call_count, 2)
        sleep.assert_called_once()
