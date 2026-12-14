"""Usage: eval_one.py RUN_DIR STEP. Full-library (129,487 clips) eval defaulting to 16,384 envs (override via SM_EVAL_NUM_ENVS)."""
from common import *
import hashlib
import os
import sys
import time
import traceback
import torch

torch.set_num_threads(2)
from hooks import install

install()
from boundary_fix import install as fix_boundary

fix_boundary()
from omegaconf import OmegaConf
import unisupermimic.sim2sim as sim2sim_mod

_orig_resolve = sim2sim_mod.resolve_sim2sim_config


def _patched_resolve(source_run_dir, target_cfg, *, algo_name=None, strict=True):
    rc = Path(source_run_dir) / "run_config.json"
    if rc.is_file():
        snap = json.loads(rc.read_text()).get("contract_snapshot", {})
        if "algo.critic_hidden" in snap:
            OmegaConf.update(target_cfg, "algo.critic_hidden", [int(x) for x in snap["algo.critic_hidden"]])
    return _orig_resolve(source_run_dir, target_cfg, algo_name=algo_name, strict=strict)


sim2sim_mod.resolve_sim2sim_config = _patched_resolve
from unisupermimic.tasks.motion_tracking.g1.supermimic.evaluate import make_eval_env, evaluate

run = Path(sys.argv[1])
step = int(sys.argv[2])
eval_num_envs = int(os.environ.get("SM_EVAL_NUM_ENVS", "16384"))
out = run / "eval"
ckpt = run / f"ckpt_{step:06d}.pt"
receipt = read(ckpt.with_suffix(".pt.receipt.json"))
assert receipt["bytes"] == ckpt.stat().st_size
started = time.time()
try:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    env = make_eval_env(run, backend="mjwarp", num_envs=eval_num_envs)
    ck = torch.load(ckpt, map_location=env.device, weights_only=True)
    assert ck["iteration"] == step and ck["experiment_identity"] == read(run / "identity.json")
    assert ck["policy_recompute"] is False
    result = evaluate(env, ck, device=env.device)
    count = len(result["per_clip"])
    assert count == 129487
    result.update(
        checkpoint_iteration=step,
        training_wall_seconds=ck["wall_time"],
        evaluation_wall_seconds=time.time() - started,
        evaluation_scope="full_library",
        eval_num_envs=int(env.num_envs),
        n_clips=count,
        failure_rate=result["n_failed"] / count,
        experiment_identity=ck["experiment_identity"],
        checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        eval_completed_at=time.time(),
        evaluator_version="infra_v3_terminal_bin_fix",
        eval_seed=0,
    )
    write(out / f"{step:06d}.json", result)
    summary = {k: v for k, v in result.items() if k not in ("per_clip", "failed")}
    write(out / f"{step:06d}.summary.json", summary)
    print(json.dumps(summary), flush=True)
    os._exit(0)
except BaseException as e:
    write(out / f"{step:06d}.error.json", dict(error=str(e), traceback=traceback.format_exc(), at=time.time()))
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
