"""Run declarations, code identities, filesystem helpers and subprocess environments."""

import fcntl
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

DATA_ID = "5d815fd8039c4e4938a6c049935b8d712f81f483116ce69518c8a8298290017a"
CORE_VERSION = "0.2.0"
G1_VERSION = "0.2.0"
TARGET = 0.9363


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_id(folder):
    folder = Path(folder)
    files = {
        str(path.relative_to(folder)): file_digest(path)
        for path in folder.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def load_recipe(name="joint_attention"):
    if not name.replace("_", "").isalnum():
        raise ValueError(f"Invalid recipe name: {name!r}")
    path = resources.files("supermimic_speedrun").joinpath("recipes", f"{name}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        handle.close()
        return None


@dataclass(frozen=True)
class Campaign:
    root: Path
    plan: dict

    @classmethod
    def create(cls, root, motion, recipe, iterations, overrides=None):
        root = Path(root).resolve()
        motion = Path(motion).resolve()
        root.mkdir(parents=True, exist_ok=False)
        (root / "data").mkdir()
        (root / "data/bones_seed_compact.pt").symlink_to(motion)
        run = f"r{iterations}_env1"
        plan = {
            "code_sha256": tree_id(Path(__file__).resolve().parent),
            "data_sha256": DATA_ID,
            "profile": recipe["profile"],
            "config_name": recipe.get("config_name", "joint_attention"),
            "model_spec": recipe.get("model_spec"),
            "overrides": {**recipe["overrides"], **(overrides or {})},
            "seed": {"algo": 1, "env": 1},
            "dependencies": {
                "unisupermimic": CORE_VERSION,
                "unisupermimic-g1": G1_VERSION,
            },
            "run": run,
            "iterations": iterations,
        }
        write_json(root / "plan.json", plan)
        return cls(root, plan)

    @property
    def motion(self):
        return self.root / "data/bones_seed_compact.pt"

    def environment(self, gpu, run, cache=None):
        env = {key: value for key, value in os.environ.items() if not key.startswith("SM_")}
        cache = cache or os.environ.get(
            "TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache/supermimic-speedrun/inductor")
        )
        env.update(
            SM_CAMP=str(self.root),
            SM_RUN_DIR=str(run),
            SM_DATA_ID=self.plan["data_sha256"],
            SM_PROFILE=self.plan["profile"],
            SM_CODE_ID=self.plan["code_sha256"],
            MUJOCO_GL="disable",
            OMP_NUM_THREADS="2",
            MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
            TORCHINDUCTOR_COMPILE_THREADS="2",
            TORCHINDUCTOR_CACHE_DIR=str(cache),
            CUDA_VISIBLE_DEVICES=str(gpu),
            PYTHONUNBUFFERED="1",
        )
        if self.plan.get("model_spec") is not None:
            env["SM_MODEL_SPEC"] = json.dumps(self.plan["model_spec"])
        return env

    def train_arguments(self, run, iterations):
        args = [
            sys.executable,
            "-m",
            "supermimic_speedrun.training.entry",
            "--config-name",
            self.plan.get("config_name", "joint_attention"),
            "algo.seed=1",
            "env.seed=1",
            f"algo.iterations={iterations}",
            "algo.log_backend=no_print",
            f"env.commands.motion.motion_files=[{self.motion}]",
            f"training.log_dir={run}",
        ]
        keys = {arg.split("=", 1)[0]: index for index, arg in enumerate(args) if "=" in arg}
        for key, value in self.plan.get("overrides", {}).items():
            item = f"{key}={str(value).lower() if isinstance(value, bool) else value}"
            if key in keys:
                args[keys[key]] = item
            else:
                args.append(item)
        return args
