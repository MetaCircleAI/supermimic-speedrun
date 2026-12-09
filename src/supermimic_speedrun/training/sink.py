"""Speedrun timing and progress reporting through UniSuperMimic's TrainingSink API."""

import os
import socket
import time
from pathlib import Path

from supermimic_speedrun.runtime import write_json


class SpeedrunSink:
    def __init__(self, delegate, run_dir, target_iterations):
        self.delegate = delegate
        self.run_dir = Path(run_dir)
        self.target_iterations = target_iterations
        self.started = None
        self.ended = None
        self.prefill_seconds = None
        self.iteration = 0
        self.finished = False

    def start(self, run, *, num_envs, start_iteration, wm_only_iterations):
        self.started = time.monotonic()
        self.delegate.start(
            run,
            num_envs=num_envs,
            start_iteration=start_iteration,
            wm_only_iterations=wm_only_iterations,
        )
        write_json(
            self.run_dir / "progress.json",
            {"status": "prefill", "iteration": start_iteration, "target": run.iterations},
        )

    def on_status(self, status):
        self.delegate.on_status(status)

    def on_warmup_done(self):
        self.prefill_seconds = time.monotonic() - self.started
        self.delegate.on_warmup_done()

    def on_iteration(self, report):
        self.delegate.on_iteration(report)
        self.iteration = report.iteration
        write_json(
            self.run_dir / "progress.json",
            {
                "status": "training",
                "iteration": report.iteration,
                "target": self.target_iterations,
                "wall_time": report.wall_time,
                "sim_steps": report.sim_steps,
                "updated_at": time.time(),
            },
        )

    def on_checkpoint(self, path):
        self.delegate.on_checkpoint(path)
        path = Path(path)
        if path.name != f"ckpt_{self.target_iterations:06d}.pt":
            return
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.ended = time.monotonic()
        write_json(
            path.with_suffix(".pt.receipt.json"),
            {
                "iteration": self.target_iterations,
                "bytes": path.stat().st_size,
                "saved_at": time.time(),
            },
        )

    def finish(self):
        self.finished = True
        self.delegate.finish()

    def close(self):
        self.delegate.close()

    def completion(self):
        record = {
            "status": "completed" if self.finished and self.ended is not None else "failed",
            "iteration": self.iteration,
            "target_iterations": self.target_iterations,
            "finished_at": time.time(),
            "host": socket.gethostname(),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "code_sha256": os.environ.get("SM_CODE_ID"),
            "data_sha256": os.environ.get("SM_DATA_ID"),
            "profile": os.environ.get("SM_PROFILE"),
        }
        if self.started is not None and self.ended is not None:
            record.update(
                speedrun_seconds=self.ended - self.started,
                prefill_seconds=self.prefill_seconds,
                final_checkpoint=f"ckpt_{self.target_iterations:06d}.pt",
                timing_definition=(
                    "TrainingSink.start before replay prefill -> final checkpoint flushed; "
                    "startup and evaluation excluded"
                ),
            )
        return record
