"""Portable campaign paths, environment, and Hydra override builder for v4 Engine v2 recipes."""
import fcntl
import json
import os
import sys
from pathlib import Path

CAMP = Path(os.environ["SM_CAMP"]) if os.environ.get("SM_CAMP") else Path(__file__).resolve().parents[1]
ROOT = CAMP
CODE = Path(__file__).resolve().parent
PY = sys.executable
PROFILE = (json.loads((CAMP / "plan.json").read_text()).get("profile") if (CAMP / "plan.json").exists() else None) or "speedrun_train"


def read(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except FileNotFoundError:
        return default


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(x, indent=2) + "\n")
    tmp.replace(p)


def lock(p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    handle = p.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        handle.close()
        return None


def environment(gpu, run):
    plan = read(CAMP / "plan.json")
    eval_num_envs = os.environ.get("SM_EVAL_NUM_ENVS")
    cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", str(CAMP / "inductor-cache"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("SM_")}
    env.update(
        SM_ROOT=str(CAMP),
        SM_RUN_DIR=str(run),
        SM_ARCH_FILE=str(CAMP / "candidate_spec.json"),
        SM_POLICY_RECOMPUTE="0",
        SM_DATA_ID=plan["data_sha256"],
        SM_PROFILE=PROFILE,
        SM_CODE_ID=plan["code_sha256"],
        HF_HUB_OFFLINE="1",
        MUJOCO_GL="disable",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        TORCHINDUCTOR_COMPILE_THREADS=os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "8"),
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONUNBUFFERED="1",
        PYTHONPATH=f"{CODE}:{CODE}/runtime:{CODE}/engine",
        TORCHINDUCTOR_CACHE_DIR=cache_dir,
    )
    if eval_num_envs:
        env["SM_EVAL_NUM_ENVS"] = eval_num_envs
    return env


def _fmt_override(k, v):
    if isinstance(v, bool):
        return f"{k}={str(v).lower()}"
    if isinstance(v, list):
        return f"{k}={json.dumps(v, separators=(',', ':'))}"
    return f"{k}={v}"


def train_args(run, iterations):
    args = [
        PY,
        str(CODE / "train_entry.py"),
        "algo.seed=1",
        f"algo.iterations={iterations}",
        "algo.pi_opt=adam",
        "algo.wm_opt=adam",
        "algo.lr=0.0008",
        "algo.wm_only_iters=100",
        "algo.pi_ema=0.98",
        "algo.no_sync=true",
        "algo.compile=true",
        "algo.amp=bf16",
        "algo.ckpt_every=3000",
        "algo.log_every=25",
        "algo.log_backend=no_print",
        f"env.commands.motion.motion_files=[{ROOT}/data/bones_seed_compact.pt]",
        f"training.log_dir={run}",
    ]
    plan = read(CAMP / "plan.json", {}) or {}
    over = dict(plan.get("overrides", {}))
    over.setdefault("env.seed", 1)
    keys = {a.split("=", 1)[0]: i for i, a in enumerate(args) if "=" in a}
    for k, v in over.items():
        item = _fmt_override(k, v)
        if k in keys:
            args[keys[k]] = item
        else:
            args.append(item)
    return args
