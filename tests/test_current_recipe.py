"""CPU-only checks for the packaged UniSuperMimic 0.2.0 integration."""

import json
import os
import sys
import tempfile
import tomllib
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from supermimic_speedrun.runtime import Campaign, load_recipe
from supermimic_speedrun.training.sink import SpeedrunSink

REPO = Path(__file__).resolve().parent.parent


class Delegate:
    def __init__(self):
        self.calls = []

    def start(self, run, **kwargs):
        self.calls.append(("start", run, kwargs))

    def on_status(self, status):
        self.calls.append(("status", status))

    def on_warmup_done(self):
        self.calls.append(("warmup",))

    def on_iteration(self, report):
        self.calls.append(("iteration", report.iteration))

    def on_checkpoint(self, path):
        self.calls.append(("checkpoint", Path(path).name))

    def finish(self):
        self.calls.append(("finish",))

    def close(self):
        self.calls.append(("close",))


class CurrentRecipeTests(unittest.TestCase):
    def test_train_args_use_module_entry_and_upstream_asset_resolution(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign = Campaign(
                Path(temporary),
                {
                    "profile": "test",
                    "data_sha256": "data",
                    "code_sha256": "code",
                    "overrides": {"algo.pi_ema": 0.995, "env.autoreset_cuda_graph": True},
                },
            )
            args = campaign.train_arguments(campaign.root / "run", 4000)
        self.assertEqual(args[1:3], ["-m", "supermimic_speedrun.training.entry"])
        self.assertIn("joint_attention", args)
        self.assertIn("algo.seed=1", args)
        self.assertIn("env.seed=1", args)
        self.assertIn("algo.iterations=4000", args)
        self.assertIn("algo.pi_ema=0.995", args)
        self.assertIn("env.autoreset_cuda_graph=true", args)
        self.assertFalse(any(arg.startswith("env.scene.model_file=") for arg in args))
        self.assertFalse(any(arg.startswith("env.commands.motion.mjcf_path=") for arg in args))

    def test_sink_times_prefill_through_final_checkpoint(self):
        delegate = Delegate()
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            sink = SpeedrunSink(delegate, run, 2)
            final = run / "ckpt_000002.pt"
            final.write_bytes(b"weights")
            torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
            )
            with (
                patch.dict(os.environ, {"SM_CODE_ID": "code", "SM_DATA_ID": "data"}),
                patch.dict(sys.modules, {"torch": torch}),
                patch(
                    "supermimic_speedrun.training.sink.time.monotonic",
                    side_effect=[10.0, 12.0, 15.0],
                ),
            ):
                sink.start(
                    types.SimpleNamespace(iterations=2),
                    num_envs=1,
                    start_iteration=0,
                    wm_only_iterations=0,
                )
                sink.on_warmup_done()
                sink.on_iteration(types.SimpleNamespace(iteration=2, wall_time=3.0, sim_steps=8))
                sink.on_checkpoint(final)
                sink.finish()
            record = sink.completion()
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["speedrun_seconds"], 5.0)
            self.assertEqual(record["prefill_seconds"], 2.0)
            self.assertEqual(record["iteration"], 2)
            receipt = json.loads(final.with_suffix(".pt.receipt.json").read_text())
            self.assertEqual(receipt["bytes"], 7)
        self.assertEqual(delegate.calls[-1], ("finish",))

    def test_packaged_recipe_and_uv_pins(self):
        recipe = load_recipe()
        self.assertEqual(recipe["iterations"], 4000)
        project = tomllib.loads((REPO / "pyproject.toml").read_text())
        self.assertIn("unisupermimic==0.2.0", project["project"]["dependencies"])
        self.assertIn("unisupermimic-g1[mjwarp]==0.2.0", project["project"]["dependencies"])
        sources = project["tool"]["uv"]["sources"]
        self.assertEqual(sources["unisupermimic"]["index"], "pypi")
        self.assertEqual(sources["unisupermimic-g1"]["index"], "pypi")
        lock = tomllib.loads((REPO / "uv.lock").read_text())
        core = next(package for package in lock["package"] if package["name"] == "unisupermimic")
        self.assertEqual(core["source"], {"registry": "https://pypi.org/simple"})
        g1 = next(package for package in lock["package"] if package["name"] == "unisupermimic-g1")
        self.assertEqual(g1["source"], {"registry": "https://pypi.org/simple"})
        self.assertEqual(core["version"], "0.2.0")
        self.assertEqual(g1["version"], "0.2.0")
        self.assertEqual(project["build-system"]["build-backend"], "uv_build")
        self.assertIn("supermimic-speedrun", project["project"]["scripts"])

    def test_legacy_project_layout_is_gone(self):
        for name in ("train", "third_party", "requirements.h100.txt", "run.sh"):
            self.assertFalse((REPO / name).exists(), name)
        self.assertFalse((REPO / "tools/run_record.py").exists())


if __name__ == "__main__":
    unittest.main()
