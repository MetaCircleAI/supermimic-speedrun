"""Launch one training subprocess under its campaign lock."""

import socket
import subprocess
import time

from supermimic_speedrun.runtime import exclusive_lock, read_json, write_json


def launch_train(campaign, name, gpu, iterations, *, cache=None):
    run = campaign.root / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    guard = exclusive_lock(run / "train.lock")
    if guard is None:
        raise RuntimeError("training lease in use")
    args = campaign.train_arguments(run, iterations)
    write_json(
        run / "command.json",
        {"args": args, "host": socket.gethostname(), "gpu": gpu, "iterations": iterations},
    )
    with (run / "train.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(
            args,
            cwd=campaign.root,
            env=campaign.environment(gpu, run, cache),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        write_json(
            run / "state.json",
            {
                "status": "running",
                "pid": process.pid,
                "host": socket.gethostname(),
                "gpu": gpu,
                "started_at": time.time(),
            },
        )
        returncode = process.wait()
    completion = read_json(run / "training_complete.json", {})
    write_json(
        run / "state.json",
        {
            "status": completion.get("status", "failed") if returncode == 0 else "failed",
            "returncode": returncode,
            "completion": completion,
            "host": socket.gethostname(),
            "gpu": gpu,
            "finished_at": time.time(),
        },
    )
    guard.close()
    return returncode
