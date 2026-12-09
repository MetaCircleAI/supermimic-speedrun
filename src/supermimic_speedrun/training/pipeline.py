"""Train the declared budget, then evaluate exactly the final checkpoint."""

import subprocess
import sys
import time

from supermimic_speedrun.runtime import TARGET, read_json, write_json
from supermimic_speedrun.training.launcher import launch_train


def run_pipeline(campaign, name, gpu, iterations, *, cache=None, evaluate=True):
    run = campaign.root / "runs" / name
    returncode = launch_train(campaign, name, gpu, iterations, cache=cache)
    done = read_json(run / "training_complete.json", {})
    if returncode != 0 or done.get("status") != "completed" or done.get("iteration") != iterations:
        write_json(
            run / "pipeline.json",
            {
                "status": "train_failed",
                "returncode": returncode,
                "completion": done,
                "at": time.time(),
            },
        )
        return 1
    if not evaluate:
        write_json(run / "pipeline.json", {"status": "trained", "returncode": 0, "at": time.time()})
        return 0
    write_json(run / "pipeline.json", {"status": "evaluating", "at": time.time()})
    with (run / "eval.log").open("ab", buffering=0) as log:
        returncode = subprocess.call(
            [sys.executable, "-m", "supermimic_speedrun.evaluation", str(run), str(iterations)],
            cwd=campaign.root,
            env=campaign.environment(gpu, run, cache),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    summary = read_json(run / "eval" / f"{iterations:06d}.summary.json", {})
    score = summary.get("norm_return")
    record = {
        "run": name,
        "iterations": iterations,
        "algo_seed": 1,
        "env_seed": 1,
        "speedrun_seconds": done.get("speedrun_seconds"),
        "speedrun_minutes": (done.get("speedrun_seconds") or 0) / 60,
        "norm_return": score,
        "passes_target": (score or 0) > TARGET,
        "target": TARGET,
        "prefill_seconds": done.get("prefill_seconds"),
        "n_failed": summary.get("n_failed"),
        "gpu": gpu,
        "device": done.get("device"),
        "evaluation_returncode": returncode,
    }
    write_json(run / "RECORD.json", record)
    write_json(
        run / "pipeline.json",
        {
            "status": "done" if returncode == 0 else "eval_failed",
            "returncode": returncode,
            "at": time.time(),
        },
    )
    return returncode
