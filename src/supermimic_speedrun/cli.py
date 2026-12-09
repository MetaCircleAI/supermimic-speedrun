"""Train the declared recipe and evaluate its final checkpoint on one GPU."""

import argparse
import json
import os
from importlib import metadata
from pathlib import Path

from supermimic_speedrun.runtime import (
    CORE_VERSION,
    DATA_ID,
    G1_VERSION,
    Campaign,
    file_digest,
    load_recipe,
)
from supermimic_speedrun.training.pipeline import run_pipeline


def verify_dependencies():
    expected = {"unisupermimic": CORE_VERSION, "unisupermimic-g1": G1_VERSION}
    for distribution, version in expected.items():
        try:
            installed = metadata.version(distribution)
        except metadata.PackageNotFoundError as error:
            raise SystemExit(f"missing dependency: {distribution}; run uv sync") from error
        if installed != version:
            raise SystemExit(f"{distribution}=={version} is required, found {installed}")


def parse_overrides(items):
    overrides = {}
    for item in items:
        key, separator, raw_value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"Invalid override {item!r}; expected key=value")
        try:
            overrides[key] = json.loads(raw_value)
        except json.JSONDecodeError:
            overrides[key] = raw_value
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True, help="processed BONES-SEED library")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--gpu", type=int, default=0, help="physical CUDA device index")
    parser.add_argument("--iterations", type=int, help="development override of the recipe budget")
    parser.add_argument("--recipe", default="joint_attention", help="packaged recipe name")
    parser.add_argument("--override", action="append", default=[], help="Hydra key=value override")
    parser.add_argument("--eval", choices=("full", "none"), default="full")
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error("GPU index must be nonnegative")
    recipe = load_recipe(args.recipe)
    iterations = args.iterations if args.iterations is not None else recipe["iterations"]
    if iterations <= 0:
        parser.error("iterations must be positive")
    motion = args.motion.resolve()
    if not motion.is_file():
        parser.error(f"motion library does not exist: {motion}")
    if file_digest(motion) != DATA_ID:
        parser.error("processed motion library checksum does not match the pinned library")
    verify_dependencies()
    try:
        overrides = parse_overrides(args.override)
    except ValueError as error:
        parser.error(str(error))
    campaign = Campaign.create(args.output, motion, recipe, iterations, overrides)
    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR", str(campaign.root / "inductor-cache"))
    run = campaign.plan["run"]
    print(
        f"Training {run} for {iterations} iterations with "
        f"unisupermimic=={CORE_VERSION} and unisupermimic-g1=={G1_VERSION}",
        flush=True,
    )
    return run_pipeline(
        campaign, run, args.gpu, iterations, cache=cache, evaluate=args.eval == "full"
    )


if __name__ == "__main__":
    raise SystemExit(main())
