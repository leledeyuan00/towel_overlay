import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from docs import pipeline
from towel_features import data


class StagedPipelineTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(contextlib.chdir(tmp))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES"))
        stack.enter_context(patch.object(pipeline, "doctor"))
        self.launch = stack.enter_context(patch.object(pipeline, "launch"))
        self.verify = stack.enter_context(patch.object(pipeline, "verify"))
        self.out = Path("runs/v10_test")

    def invoke(self, *args):
        pipeline.run(pipeline.parse_args([*args, "--version", "v10_test"]))

    def test_resume_stops_after_generation(self):
        self.launch.side_effect = [None, None, RuntimeError("renderer")]
        with self.assertRaisesRegex(RuntimeError, "renderer"):
            self.invoke("generate", "--count", "10000")
        record = data.read_json(self.out / "pipeline.json")
        self.assertEqual(record["done"], ["physics", "export"])
        self.assertEqual(record["status"], "interrupted")
        self.launch.side_effect = None
        self.invoke("resume")
        self.invoke("resume")
        self.assertEqual([c.args[0] for c in self.launch.call_args_list],
                         ["physics", "export", "render", "render", "audit"])
        with self.assertRaises(FileExistsError):
            self.invoke("generate", "--count", "10000")
        with self.assertRaises(ValueError):
            self.invoke("evaluate")

    def test_training_resume_preserves_settings(self):
        self.invoke("generate", "--count", "30")
        self.launch.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.invoke("train", "--batch-size", "7", "--epochs", "18")
        self.launch.side_effect = None
        self.invoke("resume", "--workers", "0")
        state = data.read_json(self.out / "pipeline.json")
        self.assertEqual(state["training"], dict(batch_size=7, epochs=18, workers=0, seed=43))
        self.assertEqual(state["done"][-1], "train")
        with self.assertRaises(ValueError):
            self.invoke("train")
        (self.out / "resnet").mkdir()
        (self.out / "resnet/best.pt").write_bytes(b"other model")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.invoke("evaluate")

    def test_no_eula_no_write(self):
        os.environ.pop("OMNI_KIT_ACCEPT_EULA")
        with self.assertRaisesRegex(ValueError, "EULA"):
            self.invoke("generate", "--count", "100")
        self.assertFalse(self.out.exists())
        self.launch.assert_not_called()

    def test_invalid_arguments(self):
        for args in (["status", "--version", "../v10"], ["status", "--version", "v9"],
                     ["generate", "--version", "v10", "--count", "2"],
                     ["train", "--version", "v10", "--workers", "-1"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pipeline.parse_args(args)

    def test_10000_uses_all_stages_and_new_seed(self):
        root = Path("outputs/isaac_v10")
        state = dict(version="v10", seed=10231, count=10000)
        for stage in pipeline.STEPS[:4]:
            args = pipeline.command(stage, root, state)
            self.assertEqual(args[args.index("--count") + 1], "10000")
            self.assertIn(str(root), args)
        self.assertIn("10231", pipeline.command("physics", root, state))
        self.assertIn("--staged", pipeline.command("audit", root, state))
