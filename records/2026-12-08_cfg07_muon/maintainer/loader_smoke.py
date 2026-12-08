"""Independently score PR #1 weights with the pinned SuperMimic evaluator."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback


DATA_SHA = "5d815fd8039c4e4938a6c049935b8d712f81f483116ce69518c8a8298290017a"
WEIGHTS_SHA = "5b0739d89f59de017fe369c05fe79feababb897d4d5c49b17cf9e903460e732b"
PR_HEAD = "4be5ec0aa2f7dfded4b744fc6c5d104f21286b53"
UPSTREAM = "d78a5e2bc26ee26c3a94ae10418b7fb9018836ee"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--publication", type=Path,
                        help="smoke-test a corrected published record through frozen_cfg.build")
    args = parser.parse_args()
    if args.publication and args.mode != "smoke":
        parser.error("Publication checks are loader smokes only; full scores remain frozen")
    root, source, output = args.root.resolve(), args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists():
        raise FileExistsError("Completed evaluations are immutable; use a new output directory")
    os.chdir(source)
    frozen = args.publication.resolve() if args.publication else root / "inputs/frozen"
    code = frozen / "snapshot/code"
    checkpoint = root / "inputs/ckpt_001325.pt"
    assert digest(checkpoint) == WEIGHTS_SHA, "Submitted checkpoint hash mismatch"
    data_sha = digest(args.motion)
    assert data_sha == DATA_SHA, "Official motion library hash mismatch"
    provenance = json.loads((frozen / "PROVENANCE.json").read_text())
    for relative, record in provenance["files"].items():
        assert digest(frozen / "snapshot" / relative) == record["published_sha256"], relative
    source_receipt = json.loads(args.source_receipt.read_text())
    assert source_receipt["revision"] == UPSTREAM
    verified = {}
    asset_root = Path(importlib.util.find_spec("unilab").origin).parent / "assets/robots/g1"
    for field in ("source_files_sha256", "asset_files_sha256"):
        base = asset_root if field == "asset_files_sha256" else source
        for relative, expected in source_receipt[field].items():
            actual = digest(base / relative)
            assert actual == expected, f"Pinned upstream file differs: {relative}"
            verified[relative] = actual
    reference = root / "maintained_reference"
    assert digest(code / "eval_one.py") == digest(reference / "eval_one.py")
    assert digest(code / "runtime/boundary_fix.py") == digest(reference / "boundary_fix.py")
    architecture = json.loads((code / "candidate_spec.json").read_text())
    for name in ("cfg_live", "policy_export"):
        assert digest(code / "runtime" / (name + ".py")) == architecture[name + "_sha256"]
    sys.path.insert(0, str(source / "src"))
    import torch
    torch.set_num_threads(2)
    from unisupermimic.rl.algos.supermimic import networks
    from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
    from unisupermimic.rl.contracts.supermimic import SUPERMIMIC_STATE_KEY
    from unisupermimic.tasks.motion_tracking.g1.supermimic import evaluate as evaluator
    assert Path(evaluator.__file__).resolve().is_relative_to(source)
    module("review_boundary_fix", reference / "boundary_fix.py").install()
    adapter = module("review_cfg_live", code / "runtime/cfg_live.py")
    core = module("review_policy_export", code / "runtime/policy_export.py")
    assert core.SETTING == architecture["setting"]
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = weights["experiment_identity"]
    assert identity == json.loads((frozen / "original/identity.json").read_text())
    assert weights["iteration"] == 1325 and weights["policy_recompute"] is False
    assert identity["code"] == provenance["run_code_sha256"]
    assert weights["policy_architecture"] == architecture
    assert (weights["args"]["hist"], weights["args"]["goal_frames"]) == (10, 10)
    assert all(torch.isfinite(tensor).all().item() for tensor in weights["pi"].values())
    publication_loader = None
    snapshot_sha = None
    if args.publication:
        snapshot_files = {str(p.relative_to(frozen / "snapshot")): digest(p)
                          for p in (frozen / "snapshot").rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts}
        snapshot_sha = hashlib.sha256(json.dumps(snapshot_files, sort_keys=True).encode()).hexdigest()
        os.environ["SM_CODE_ID"] = snapshot_sha
        publication_loader = module("review_publication_loader", code / "runtime/frozen_cfg.py")

    def load_policy(env, ckpt, device=None):
        assert ckpt["policy_architecture"] == architecture
        networks.AMP_DTYPE = torch.bfloat16 if ckpt["args"].get("amp") == "bf16" else None
        policy = (publication_loader.build(architecture, muon=False, checkpoint=ckpt)
                  if publication_loader else adapter.build_live(core, networks, muon=False))
        policy.to(device or env.device)
        policy.load_state_dict(ckpt["pi"], strict=True)
        return policy.eval()

    # Only the policy construction seam changes; scoring and simulation remain pinned.
    evaluator.load_policy = load_policy
    run = output / "run"
    run.mkdir(exist_ok=True)
    config = json.loads((root / "inputs/frozen/run_config.json").read_text())
    original_motion = config["contract_snapshot"].get("env.commands.motion.motion_files")
    config["contract_snapshot"]["env.commands.motion.motion_files"] = [str(args.motion.resolve())]
    config["config"]["env"]["commands"]["motion"]["motion_files"] = [str(args.motion.resolve())]
    atomic(run / "run_config.json", config)
    atomic(output / "config_adaptation.json", {
        "original_motion_paths": original_motion,
        "evaluation_motion_paths": [str(args.motion.resolve())],
        "checkpoint_training_identity_unchanged": identity,
        "note": "Weights and original metadata are unchanged; this is an evaluation-only run directory.",
    })
    receipt = {
        "status": "prepared", "mode": args.mode, "host": socket.gethostname(),
        "pr_url": "https://github.com/MetaCircleAI/supermimic-speedrun/pull/1",
        "pr_head": PR_HEAD, "checkpoint_sha256": WEIGHTS_SHA,
        "checkpoint_training_identity": identity,
        "evaluation_data_sha256": data_sha, "evaluation_data_path": str(args.motion.resolve()),
        "upstream_revision": UPSTREAM, "verified_upstream_files": len(verified),
        "robot_asset_root": str(asset_root.resolve()),
        "evaluator_sha256": digest(evaluator.__file__),
        "terminal_boundary_fix_sha256": digest(reference / "boundary_fix.py"),
        "policy_adapter_sha256": digest(code / "runtime/cfg_live.py"),
        "policy_export_sha256": digest(code / "runtime/policy_export.py"),
        "review_script_sha256": digest(__file__), "torch": torch.__version__,
        "evaluation_seed": 0, "num_envs": 2 if args.mode == "smoke" else 16384,
        "gpu": subprocess.check_output([
            "nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"
        ], text=True).strip(),
        "training_time_independently_verified": False,
        "publication_loader_sha256": digest(code / "runtime/frozen_cfg.py") if args.publication else None,
        "publication_snapshot_sha256": snapshot_sha,
        "recovery": "Restart this evaluation from the identical frozen checkpoint in a new output directory.",
    }
    atomic(output / "receipt.json", receipt)
    print(json.dumps({"stage": "prepared", "mode": args.mode, "host": receipt["host"]}), flush=True)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    started = time.monotonic()
    env = evaluator.make_eval_env(run, backend="mjwarp", num_envs=receipt["num_envs"])
    motion = env.supermimic_mdp.motion
    assert len(motion.names) == 129487 and len(set(motion.names)) == 129487
    print(json.dumps({"stage": "environment_ready", "clips": len(motion.names)}), flush=True)
    weights = {key: value for key, value in weights.items() if key in (
        "pi", "args", "iteration", "wall_time", "policy_architecture", "experiment_identity", "policy_recompute"
    )}
    if args.mode == "smoke":
        with torch.inference_mode():
            policy = load_policy(env, weights)
            _, info = env.reset_to_frames(motion.clip_start[:2].clone())
            current = info[SUPERMIMIC_STATE_KEY]
            mdp = env.supermimic_mdp
            obs = mdp.obs(unflatten_state(current["s"]), current["a_prev"], current["xi"], current["f"])
            history = obs.unsqueeze(1).repeat(1, 10, 1)
            goal = mdp.goal(current["f"], 10)
            action = policy(history, goal)
            assert tuple(action.shape) == (2, 29) and torch.isfinite(action).all().item()
            env.step(action)
            torch.cuda.synchronize()
        result = {"status": "passed", "mode": "smoke", "scored": False,
                  "policy_parameters": sum(p.numel() for p in policy.parameters()),
                  "action_shape": list(action.shape), "seconds": time.monotonic() - started}
    else:
        result = evaluator.evaluate(env, weights, device=env.device)
        expected_keys = set(motion.names)
        assert set(result["per_clip"]) == expected_keys
        assert set(result["failed"]) == {name for name, row in result["per_clip"].items() if row["failed"]}
        assert result["n_failed"] == len(result["failed"])
        scores = [row["norm_return"] for row in result["per_clip"].values()]
        assert all(math.isfinite(score) for score in scores)
        score64 = math.fsum(scores) / 129487
        assert abs(score64 - result["norm_return"]) < 1e-6
        result["per_clip"] = {
            hashlib.sha256(name.encode()).hexdigest(): row for name, row in result["per_clip"].items()
        }
        result["failed"] = [hashlib.sha256(name.encode()).hexdigest() for name in result["failed"]]
        atomic(output / "per_clip.json", result)
        result = {key: value for key, value in result.items() if key not in ("per_clip", "failed")}
        result.update(status="complete", mode="full", n_clips=129487,
                      recomputed_mean_float64=score64, target=0.9363,
                      qualifies=result["norm_return"] > 0.9363,
                      wall_seconds=time.monotonic() - started,
                      per_clip_sha256=digest(output / "per_clip.json"))
    result.update(checkpoint_sha256=WEIGHTS_SHA, evaluation_data_sha256=data_sha,
                  evaluation_seed=0, host=socket.gethostname(),
                  peak_torch_memory_bytes=torch.cuda.max_memory_allocated())
    atomic(output / "summary.json", result)
    receipt.update(status="complete", finished_unix=time.time(), summary_sha256=digest(output / "summary.json"))
    atomic(output / "receipt.json", receipt)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
