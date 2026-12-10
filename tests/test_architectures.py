"""Downstream architecture registration, recipe and development-mode tests."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional
from unisupermimic import FloatingBaseCodec, SuperMimicConfig
from unisupermimic_g1.architectures import actor_factory_for_spec, model_spec_from_checkpoint

from supermimic_speedrun.architectures import register_speedrun_architectures
from supermimic_speedrun.architectures.cfg07 import SwiGLU
from supermimic_speedrun.cli import parse_overrides
from supermimic_speedrun.runtime import Campaign, load_recipe
from supermimic_speedrun.training.pipeline import run_pipeline


def mdp():
    return SimpleNamespace(
        obs_dim=93,
        goal_dim=730,
        goal_frames=10,
        history_length=10,
        codec=FloatingBaseCodec(29),
    )


def test_swiglu_activates_the_gate_before_multiplying_the_value():
    torch.manual_seed(0)
    block = SwiGLU(8, 16)
    value = torch.randn(3, 5, 8)
    normalized = block.norm(value)
    expected = value + block.down(functional.silu(block.gate(normalized)) * block.value(normalized))
    torch.testing.assert_close(block(value), expected)


def test_cfg07_constructs_trains_and_rebuilds_through_upstream_registry():
    register_speedrun_architectures()
    register_speedrun_architectures()
    recipe = load_recipe("cfg07")
    spec = recipe["model_spec"]
    config = SuperMimicConfig(amp="none")
    actor = actor_factory_for_spec(spec)(mdp(), config)
    assert len(actor.muon_parameters()) == 16
    action = actor(torch.randn(2, 10, 93), torch.randn(2, 730))
    assert action.shape == (2, 29)
    rebuilt = actor_factory_for_spec(spec)(mdp(), config)
    rebuilt.load_state_dict(actor.state_dict(), strict=True)
    assert rebuilt(torch.randn(2, 10, 93), torch.randn(2, 730)).shape == (2, 29)
    assert model_spec_from_checkpoint({"format": 2, "model_spec": spec}) == spec


def test_recipe_and_overrides_are_frozen_into_the_campaign():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        motion = root / "bones_seed_compact.pt"
        motion.write_bytes(b"motion")
        campaign = Campaign.create(
            root / "campaign",
            motion,
            load_recipe("cfg07"),
            1325,
            {"algo.lr": 0.002},
        )
        args = campaign.train_arguments(root / "run", 1325)
        env = campaign.environment(0, root / "run")
    assert campaign.plan["config_name"] == "joint_attention"
    assert campaign.plan["overrides"]["algo.lr"] == 0.002
    assert args[args.index("--config-name") + 1] == "joint_attention"
    assert json.loads(env["SM_MODEL_SPEC"]) == load_recipe("cfg07")["model_spec"]


def test_cli_override_values_use_json_types():
    assert parse_overrides(["algo.lr=0.001", "algo.compile=false", "algo.pi_opt=muon"]) == {
        "algo.lr": 0.001,
        "algo.compile": False,
        "algo.pi_opt": "muon",
    }


def test_development_mode_can_skip_evaluation_without_creating_a_record():
    campaign = Campaign(Path("/tmp/development-campaign"), {})
    with (
        patch("supermimic_speedrun.training.pipeline.launch_train", return_value=0),
        patch(
            "supermimic_speedrun.training.pipeline.read_json",
            return_value={"status": "completed", "iteration": 1},
        ),
        patch("supermimic_speedrun.training.pipeline.subprocess.call") as evaluate,
        patch("supermimic_speedrun.training.pipeline.write_json") as write,
    ):
        result = run_pipeline(campaign, "r1", 0, 1, evaluate=False)
    assert result == 0
    evaluate.assert_not_called()
    assert write.call_args.args[1]["status"] == "trained"
