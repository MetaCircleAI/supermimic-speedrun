"""Run the upstream G1 Joint Attention recipe with speedrun instrumentation."""

import argparse
import json
import os
import socket
import time
import traceback
from pathlib import Path

import torch
import unisupermimic_g1
import unisupermimic_g1.scripts.train_supermimic as upstream
from hydra import compose, initialize_config_dir

from supermimic_speedrun.architectures import register_speedrun_architectures
from supermimic_speedrun.runtime import write_json
from supermimic_speedrun.training.sink import SpeedrunSink

START = time.monotonic()
RUN = Path(os.environ["SM_RUN_DIR"])
SINK = None


def compose_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", default="joint_attention")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config_dir = Path(unisupermimic_g1.__file__).resolve().parent / "conf/supermimic"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    model_spec = os.environ.get("SM_MODEL_SPEC")
    return cfg, json.loads(model_spec) if model_spec else None


def main():
    global SINK
    torch.set_num_threads(2)
    try:
        cfg, model_spec = compose_config()
        delegate = upstream.build_logger(
            cfg,
            env_name="G1SuperMimic",
            num_envs=int(cfg.algo.num_envs),
            log_dir=RUN,
        )
        SINK = SpeedrunSink(delegate, RUN, int(cfg.algo.iterations))
        register_speedrun_architectures()
        upstream.main(cfg, model_spec=model_spec, sink=SINK)
    except BaseException as error:
        write_json(
            RUN / "error.json",
            {"error": str(error), "traceback": traceback.format_exc()},
        )
        if SINK is not None:
            record = SINK.completion()
            record.update(status="failed", reason=str(error))
            write_json(RUN / "training_complete.json", record)
        return 1
    record = SINK.completion()
    record.update(
        process_seconds=time.monotonic() - START,
        torch=torch.__version__,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        host=socket.gethostname(),
    )
    write_json(RUN / "training_complete.json", record)
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
