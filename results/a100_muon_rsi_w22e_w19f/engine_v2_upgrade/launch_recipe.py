"""Stage and optionally execute any of the 3 A100 Muon RSI crown-jewel candidates (w131a, w110a, w119b)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
REPO_TRAIN = REPO_ROOT / "train"
UPSTREAM_REV = "d78a5e2bc26ee26c3a94ae10418b7fb9018836ee"
KNOWN_DATA_SHA256 = {
    "5d815fd8039c4e4938a6c049935b8d712f81f483116ce69518c8a8298290017a",  # H100 canonical bones_seed_compact.pt
    "e9527680ea9e4641c9f8b633235ac7cdcdb576a689d6dbffc84ea3c6aa71122b",  # A100 rebuilt bones_seed_compact.pt
}
HOOK_FOR_PREFIX = {
    "w131a": "hooks_speedrun_engv2fc_cgcollect_wm7ovl_ac.py",
    "w110a": "hooks_speedrun_engv2fc_cgcollect_wm7ovl_ac.py",
    "w119b": "hooks_peak_engv2.py",
}
ENGINE_OVERLAY_FOR_PREFIX = {
    "w131a": "engine_ovl45_gcthr",
    "w110a": "engine_ovl45",
    "w119b": None,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(folder: Path) -> str:
    files = {
        str(p.relative_to(folder)): sha256_file(p)
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def resolve_recipe_dir(recipe_arg: str) -> Path:
    candidate = Path(recipe_arg)
    if candidate.is_dir():
        return candidate.resolve()
    by_name = HERE / "recipes" / recipe_arg
    if by_name.is_dir():
        return by_name.resolve()
    available = sorted(p.name for p in (HERE / "recipes").iterdir() if p.is_dir())
    raise SystemExit(f"Unknown recipe {recipe_arg!r}; available: {available}")


def select_hook_file(recipe_name: str) -> Path:
    prefix = recipe_name.split("_", 1)[0]
    if prefix not in HOOK_FOR_PREFIX:
        raise SystemExit(f"No hook mapping registered for recipe prefix {prefix!r}")
    return HERE / HOOK_FOR_PREFIX[prefix]


def select_engine_overlay(recipe_name: str) -> Path | None:
    prefix = recipe_name.split("_", 1)[0]
    if prefix not in ENGINE_OVERLAY_FOR_PREFIX:
        raise SystemExit(f"No engine overlay registered for recipe prefix {prefix!r}")
    sub = ENGINE_OVERLAY_FOR_PREFIX[prefix]
    return (HERE / sub) if sub is not None else None


def render_policy_export(spec: dict) -> str:
    template = (HERE / "policy_export.py").read_text(encoding="utf-8")
    marker = "SETTING = "
    idx = template.index(marker)
    end_idx = template.index("\n", idx)
    rendered = template[:idx] + marker + repr(spec["setting"]) + template[end_idx:]
    actual_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
    if actual_sha != spec["policy_export_sha256"]:
        raise SystemExit(
            f"Rendered policy_export.py SHA mismatch: {actual_sha} != {spec['policy_export_sha256']}"
        )
    return rendered


def verify_engine_receipts(eng_dir: Path) -> None:
    fast = json.loads((eng_dir / "learner_optimized.build.json").read_text(encoding="utf-8"))
    lp_sha = sha256_file(eng_dir / "learner_optimized.py")
    assert lp_sha == fast["variant_sha256"], "learner_optimized.py variant_sha256 mismatch"
    wmg = json.loads((eng_dir / "wmgraph.build.json").read_text(encoding="utf-8"))
    for fname, expected in wmg["sha256"].items():
        assert sha256_file(eng_dir / fname) == expected, f"wmgraph.build.json mismatch for {fname}"


def stage_workspace(recipe_dir: Path, source: Path, motion: Path, out: Path, verify_data_sha: bool = True) -> tuple[str, int, str]:
    spec = json.loads((recipe_dir / "candidate_spec.json").read_text(encoding="utf-8"))
    recipe = json.loads((recipe_dir / "recipe.json").read_text(encoding="utf-8"))
    overrides = recipe["overrides"]
    assert float(overrides.get("algo.horizon", 32)) == 32.0, "CFG Rubric #80: algo.horizon must be 32"
    assert list(overrides.get("algo.wm_hidden", [2048, 2048, 2048])) == [2048, 2048, 2048], (
        "CFG Rubric #66: algo.wm_hidden must be [2048, 2048, 2048]"
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "source").symlink_to(source, target_is_directory=True)
    (out / "data").mkdir()
    (out / "data/bones_seed_compact.pt").symlink_to(motion)

    code = out / "code"
    (code / "runtime").mkdir(parents=True)
    shutil.copytree(REPO_TRAIN / "engine", code / "engine", ignore=shutil.ignore_patterns("__pycache__"))
    overlay = select_engine_overlay(recipe_dir.name)
    if overlay is not None:
        for fname in ("learner_optimized.py", "learner_optimized.build.json", "wmgraph.build.json"):
            shutil.copyfile(overlay / fname, code / "engine" / fname)
    verify_engine_receipts(code / "engine")
    for fname in ("train_entry.py", "launch_train.py", "pipeline.py", "run_variant.py"):
        shutil.copyfile(REPO_TRAIN / fname, code / fname)
    for fname in ("frozen_cfg.py", "boundary_fix.py", "policy_dag.py", "specs.py"):
        shutil.copyfile(REPO_TRAIN / "runtime" / fname, code / "runtime" / fname)

    shutil.copyfile(HERE / "cfg_live.py", code / "runtime/cfg_live.py")
    assert sha256_file(code / "runtime/cfg_live.py") == spec["cfg_live_sha256"]
    (code / "runtime/policy_export.py").write_text(render_policy_export(spec), encoding="utf-8")
    shutil.copyfile(select_hook_file(recipe_dir.name), code / "runtime/hooks.py")
    shutil.copyfile(HERE / "common_v4.py", code / "common.py")
    shutil.copyfile(HERE / "eval_one_v4.py", code / "eval_one.py")
    shutil.copyfile(recipe_dir / "candidate_spec.json", code / "candidate_spec.json")
    shutil.copyfile(recipe_dir / "recipe.json", code / "recipe.json")

    shutil.copyfile(recipe_dir / "candidate_spec.json", out / "candidate_spec.json")
    data_sha = sha256_file(motion)
    if verify_data_sha and data_sha not in KNOWN_DATA_SHA256:
        raise SystemExit(f"Unexpected motion library SHA-256: {data_sha}")
    code_id = tree_sha256(code)
    iterations = int(recipe["iterations"])
    run_name = f"r{iterations}_env1"
    plan = {
        "code_sha256": code_id,
        "data_sha256": data_sha,
        "profile": recipe["profile"],
        "overrides": recipe["overrides"],
        "seed": {"algo": 1, "env": 1},
        "run": run_name,
        "iterations": iterations,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return run_name, iterations, code_id


def verify_staged_identity(out: Path, code_id: str) -> None:
    """Confirm staged frozen_cfg validates candidate_spec.json against SM_CODE_ID on CPU."""
    os.environ["SM_CODE_ID"] = code_id
    fc_path = out / "code/runtime/frozen_cfg.py"
    spec_mod = importlib.util.spec_from_file_location("_staged_frozen_cfg", fc_path)
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    arch = json.loads((out / "candidate_spec.json").read_text(encoding="utf-8"))
    mod.validate(arch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, help="Recipe name under recipes/ or path to recipe dir")
    parser.add_argument("--source", type=Path, required=True, help="Pinned Uni-SuperMimic checkout")
    parser.add_argument("--motion", type=Path, required=True, help="Processed bones_seed_compact.pt")
    parser.add_argument("--output", type=Path, required=True, help="Fresh run output directory")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument("--stage-only", action="store_true", help="Stage workspace, verify identity, and exit")
    args = parser.parse_args()

    recipe_dir = resolve_recipe_dir(args.recipe)
    source = args.source.resolve()
    motion = args.motion.resolve()
    out = args.output.resolve()
    if not args.stage_only:
        rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if rev != UPSTREAM_REV:
            raise SystemExit(f"Uni-SuperMimic revision mismatch: {rev} != {UPSTREAM_REV}")
    elif not source.exists() or not motion.exists():
        raise SystemExit("Provide existing --source and --motion paths even in --stage-only mode")

    run_name, iterations, code_id = stage_workspace(
        recipe_dir, source, motion, out, verify_data_sha=not args.stage_only
    )
    verify_staged_identity(out, code_id)
    if args.stage_only:
        print(f"STAGED_OK recipe={recipe_dir.name} run={run_name} iterations={iterations} code_id={code_id[:16]}")
        return

    os.chdir(out)
    os.environ["SM_CAMP"] = str(out)
    sys.path.insert(0, str(out / "code"))
    sys.argv = ["pipeline.py", run_name, str(args.gpu), str(iterations)]
    runpy.run_path(str(out / "code/pipeline.py"), run_name="__main__")


if __name__ == "__main__":
    main()
