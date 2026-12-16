"""Live learner seam for Wave 24 EmbodiedChunk policies."""
from contextlib import nullcontext
import torch
from torch import nn


def build_live(core, networks, muon=True):
    class LivePolicy(core.EmbodiedChunkPolicy):
        def __init__(self):
            super().__init__(core.SETTING["model"])
            self.obs_norm = networks.RunningNorm(99)
            self.goal_norm = networks.RunningNorm(730)
            if muon:
                goal_linears = [m for m in self.goal_encoder.modules() if isinstance(m, nn.Linear)]
                trunk_linears = [m for m in self.trunk.modules() if isinstance(m, nn.Linear)]
                head_branch_linears = list(self.fused_head.l1)
                last_action = self.fused_head.l2[-1]
                assert isinstance(last_action, nn.Linear)
                att_hidden = []
                if self.joint_ctx is not None:
                    for layer in self.joint_ctx.layers:
                        att_hidden.extend(m for m in layer.modules() if isinstance(m, nn.Linear))
                    if self.joint_ctx.attn_pool is not None:
                        for m in self.joint_ctx.attn_pool.modules():
                            if isinstance(m, nn.Linear):
                                att_hidden.append(m)
                    if self.joint_ctx.out_proj is not None:
                        att_hidden.append(self.joint_ctx.out_proj)
                hidden = [*goal_linears[1:], *att_hidden, *trunk_linears, *head_branch_linears]
                object.__setattr__(self, "enc", nn.ModuleList([goal_linears[0], *hidden, last_action]))
                object.__setattr__(self, "dec", nn.ModuleList([]))

        def forward(self, obs_hist, goal):
            amp = networks.AMP_DTYPE
            ctx = (
                torch.autocast(obs_hist.device.type, dtype=amp)
                if amp is not None and obs_hist.device.type in ("cuda", "mps")
                else nullcontext()
            )
            with ctx:
                return super().forward(obs_hist, goal)

        def forward_aux_chunk(self, obs_hist, goal):
            amp = networks.AMP_DTYPE
            ctx = (
                torch.autocast(obs_hist.device.type, dtype=amp)
                if amp is not None and obs_hist.device.type in ("cuda", "mps")
                else nullcontext()
            )
            with ctx:
                return super().forward_aux_chunk(obs_hist, goal)

    return LivePolicy()


def muon_names(policy):
    weights = {
        id(m.weight)
        for branch in (policy.enc, policy.dec)
        for m in list(branch)[1:-1]
        if isinstance(m, nn.Linear)
    }
    matches = {name for name, p in policy.named_parameters() if id(p) in weights}
    assert len(matches) == len(weights)
    return matches
