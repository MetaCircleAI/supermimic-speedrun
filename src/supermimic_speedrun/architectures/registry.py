"""Register speedrun-owned architectures with the upstream G1 registry."""

from unisupermimic_g1.architectures import (
    POLICY_ARCHITECTURES,
    PolicyArchitecture,
    register_architecture,
)

from supermimic_speedrun.architectures.cfg07 import CFG07Policy


def build_cfg07(mdp, config, spec):
    return CFG07Policy(
        mdp,
        dim=int(spec["dim"]),
        heads=int(spec["heads"]),
        ff_dim=int(spec["ff_dim"]),
        readout=tuple(spec["readout"]),
        amp_dtype=config.amp_dtype,
        no_sync=config.no_sync,
    )


def register_speedrun_architectures():
    if "cfg07" not in POLICY_ARCHITECTURES:
        register_architecture(
            "cfg07",
            PolicyArchitecture(version=2, algo_fields={}, build=build_cfg07),
        )
