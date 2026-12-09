"""Evaluate one final checkpoint on all 129,487 BONES-SEED clips."""

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import torch
from unisupermimic import ALGORITHM, CHECKPOINT_FORMAT
from unisupermimic_g1.evaluate import evaluate, make_eval_env

from supermimic_speedrun.architectures import register_speedrun_architectures
from supermimic_speedrun.runtime import write_json


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("--num-envs", type=int, default=16384)
    args = parser.parse_args()
    run = args.run.resolve()
    checkpoint_path = run / f"ckpt_{args.step:06d}.pt"
    out = run / "eval"
    started = time.time()
    env = None
    try:
        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("format") != CHECKPOINT_FORMAT
            or checkpoint.get("algorithm") != ALGORITHM
        ):
            raise ValueError("not a UniSuperMimic 0.2.0 checkpoint")
        if checkpoint["iteration"] != args.step:
            raise ValueError("checkpoint iteration does not match the requested final iteration")
        register_speedrun_architectures()
        env = make_eval_env(run, backend="mjwarp", num_envs=args.num_envs)
        result = evaluate(env, checkpoint, device=env.device)
        count = len(result["per_clip"])
        if count != 129487:
            raise ValueError(f"expected 129487 clips, evaluated {count}")
        result.update(
            checkpoint_iteration=args.step,
            training_wall_seconds=checkpoint["wall_time"],
            evaluation_wall_seconds=time.time() - started,
            evaluation_scope="full_library",
            n_clips=count,
            failure_rate=result["n_failed"] / count,
            checkpoint_sha256=sha256(checkpoint_path),
            eval_completed_at=time.time(),
            evaluator_version="unisupermimic-g1==0.2.0",
            eval_seed=0,
        )
        write_json(out / f"{args.step:06d}.json", result)
        summary = {key: value for key, value in result.items() if key not in ("per_clip", "failed")}
        write_json(out / f"{args.step:06d}.summary.json", summary)
        print(json.dumps(summary), flush=True)
        return 0
    except BaseException as error:
        write_json(
            out / f"{args.step:06d}.error.json",
            {"error": str(error), "traceback": traceback.format_exc(), "at": time.time()},
        )
        traceback.print_exc()
        return 1
    finally:
        if env is not None:
            with torch.inference_mode():
                env.close()
                env.backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
