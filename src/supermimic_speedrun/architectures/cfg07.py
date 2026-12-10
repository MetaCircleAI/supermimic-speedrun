"""CFG07: joint reference/history attention with split joint readout."""

import torch
from torch import nn
from torch.nn import functional
from unisupermimic import RunningNorm


def position(start, length, dim):
    positions = torch.arange(start, start + length, dtype=torch.float32).unsqueeze(-1)
    frequencies = 10000 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    phase = positions * frequencies
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2).unsqueeze(0)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.gate = nn.Linear(dim, hidden)
        self.value = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)

    def forward(self, value):
        normalized = self.norm(value)
        return value + self.down(functional.silu(self.gate(normalized)) * self.value(normalized))


class JointAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.ref_norm = nn.LayerNorm(dim, eps=1e-5)
        self.hist_norm = nn.LayerNorm(dim, eps=1e-5)
        self.ref_q, self.ref_k, self.ref_v, self.ref_out = (
            nn.Linear(dim, dim, bias=False) for _ in range(4)
        )
        self.hist_q, self.hist_k, self.hist_v, self.hist_out = (
            nn.Linear(dim, dim, bias=False) for _ in range(4)
        )

    def split_heads(self, value):
        return value.reshape(value.shape[0], value.shape[1], self.heads, -1).transpose(1, 2)

    def attend(self, query, key, value):
        attended = functional.scaled_dot_product_attention(
            self.split_heads(query), self.split_heads(key), self.split_heads(value), dropout_p=0.0
        )
        return attended.transpose(1, 2).reshape(query.shape[0], query.shape[1], self.dim)

    def forward(self, reference, history, reference_position, history_position):
        ref = self.ref_norm(reference)
        hist = self.hist_norm(history)
        query = torch.cat(
            (self.ref_q(ref + reference_position), self.hist_q(hist + history_position)), 1
        )
        key = torch.cat(
            (self.ref_k(ref + reference_position), self.hist_k(hist + history_position)), 1
        )
        value = torch.cat((self.ref_v(ref), self.hist_v(hist)), 1)
        attended = self.attend(query, key, value)
        ref_out, hist_out = attended.split((reference.shape[1], history.shape[1]), dim=1)
        return reference + self.ref_out(ref_out), history + self.hist_out(hist_out)


class CFG07Policy(nn.Module):
    def __init__(self, mdp, *, dim, heads, ff_dim, readout, amp_dtype, no_sync):
        super().__init__()
        if dim % heads or dim % 2:
            raise ValueError("CFG07 dim must be even and divisible by heads")
        if len(readout) != 2 or sum(readout) != mdp.codec.action_dim:
            raise ValueError("CFG07 readout must contain two counts summing to action_dim")
        if mdp.goal_dim % mdp.goal_frames:
            raise ValueError("CFG07 goal_dim must be divisible by goal_frames")
        self.amp_dtype = amp_dtype
        self.goal_frames = mdp.goal_frames
        self.hist = mdp.history_length
        self.goal_frame_dim = mdp.goal_dim // mdp.goal_frames
        self.obs_norm = RunningNorm(mdp.obs_dim, no_sync=no_sync)
        self.goal_norm = RunningNorm(mdp.goal_dim, no_sync=no_sync)
        self.ref_stem = nn.Linear(self.goal_frame_dim, dim)
        self.hist_stem = nn.Linear(mdp.obs_dim, dim)
        self.attention = JointAttention(dim, heads)
        self.ref_ff = SwiGLU(dim, ff_dim)
        self.hist_ff = SwiGLU(dim, ff_dim)
        self.readout = nn.ModuleList(
            nn.Linear((self.goal_frames + self.hist) * dim, dim) for _ in readout
        )
        self.action = nn.ModuleList(nn.Linear(dim, count) for count in readout)
        self.register_buffer("ref_position", position(1, self.goal_frames, dim), persistent=False)
        self.register_buffer(
            "hist_position", position(1 - self.hist, self.hist, dim), persistent=False
        )
        for head in self.action:
            with torch.no_grad():
                head.weight.mul_(0.01)
                head.bias.zero_()

    def muon_parameters(self):
        weights = [
            layer.weight
            for module in (self.attention, self.ref_ff, self.hist_ff)
            for layer in module.modules()
            if isinstance(layer, nn.Linear)
        ]
        weights.extend(head.weight for head in self.readout)
        return weights

    def update_normalizers(self, obs, goal):
        self.obs_norm.update(obs)
        self.goal_norm.update(goal)

    def _forward(self, obs_hist, goal):
        batch = obs_hist.shape[0]
        reference = self.ref_stem(
            self.goal_norm(goal.reshape(batch, -1)).reshape(
                batch, self.goal_frames, self.goal_frame_dim
            )
        )
        history = self.hist_stem(self.obs_norm(obs_hist))
        reference, history = self.attention(
            reference, history, self.ref_position, self.hist_position
        )
        features = torch.cat(
            (self.hist_ff(history).flatten(1), self.ref_ff(reference).flatten(1)), -1
        )
        return torch.cat(
            [
                head(functional.silu(read(features)))
                for read, head in zip(self.readout, self.action)
            ],
            -1,
        )

    def forward(self, obs_hist, goal):
        if goal is None:
            raise ValueError("CFG07 requires a reference goal")
        if self.amp_dtype is None or obs_hist.device.type not in ("cuda", "mps"):
            return self._forward(obs_hist, goal)
        with torch.autocast(obs_hist.device.type, dtype=self.amp_dtype):
            return self._forward(obs_hist, goal).float()
