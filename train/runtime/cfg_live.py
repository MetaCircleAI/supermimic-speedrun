"""Live learner seam for an already validated CFG export. No simulator or queue access."""
from contextlib import nullcontext
import torch
from torch import nn

def build_live(core, networks, muon=True):
    class LivePolicy(core.TokenPolicy):
        def __init__(self):
            super().__init__(core.SETTING["model"])
            self.obs_norm = networks.RunningNorm(99)
            self.goal_norm = networks.RunningNorm(730)
            if muon:
                if hasattr(self, "groups"):
                    reads = [g[0] for g in self.groups]
                    last_action = self.groups[-1][1]
                else:
                    reads, last_action = [self.read], self.action
                hidden = [m for m in self.blocks.modules() if isinstance(m, nn.Linear)] + reads
                object.__setattr__(self, "enc", nn.ModuleList([self.stem_r, *hidden, last_action]))
                object.__setattr__(self, "dec", nn.ModuleList([]))

        def forward(self, obs_hist, goal):
            amp = networks.AMP_DTYPE
            ctx = torch.autocast(obs_hist.device.type, dtype=amp) if amp is not None and obs_hist.device.type in ("cuda", "mps") else nullcontext()
            with ctx:
                return super().forward(obs_hist, goal)
    return LivePolicy()

def muon_names(policy):
    weights = {id(m.weight) for branch in (policy.enc, policy.dec) for m in list(branch)[1:-1] if isinstance(m,nn.Linear)}
    matches = {name for name,p in policy.named_parameters() if id(p) in weights}
    assert len(matches)==len(weights)
    return matches

