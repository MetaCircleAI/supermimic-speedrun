"""Self-contained Wave 24 policy export with optional K-step aux action-chunk head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

REST_POSE = (
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
)

ACTION_SCALE = (
    0.5475464652147124, 0.3506614660521265, 0.5475464652147124, 0.3506614660521265, 0.43857731373131734, 0.43857731373131734,
    0.5475464652147124, 0.3506614660521265, 0.5475464652147124, 0.3506614660521265, 0.43857731373131734, 0.43857731373131734,
    0.5475464652147124, 0.43857731373131734, 0.43857731373131734,
    0.43857731373131734, 0.43857731373131734, 0.43857731373131734, 0.43857731373131734, 0.43857731373131734, 0.07450087496979263, 0.07450087496979263,
    0.43857731373131734, 0.43857731373131734, 0.43857731373131734, 0.43857731373131734, 0.43857731373131734, 0.07450087496979263, 0.07450087496979263,
)

ANAT5_SIZES = (6, 6, 3, 7, 7)


class FixedNorm(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + 0.01**2)


def _build_elu_mlp(dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 2):
        layers.extend([nn.Linear(dims[i], dims[i + 1]), nn.ELU()])
    layers.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*layers)


class SwiGLUResBlock(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.gate = nn.Linear(d, hidden)
        self.value = nn.Linear(d, hidden)
        self.down = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        return x + self.down(F.silu(self.gate(z)) * self.value(z))


def _signed_pos(axis: str, d: int) -> torch.Tensor:
    u = torch.arange(1, 11) if axis == "R" else torch.arange(-9, 1)
    phase = u.float()[:, None] / (10000.0 ** (torch.arange(0, d, 2).float() / d))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)[None]


class QKNormJointAttention(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.nr = nn.LayerNorm(d, eps=1e-5)
        self.nh = nn.LayerNorm(d, eps=1e-5)
        self.q_r = nn.Linear(d, d, bias=False)
        self.k_r = nn.Linear(d, d, bias=False)
        self.v_r = nn.Linear(d, d, bias=False)
        self.o_r = nn.Linear(d, d, bias=False)
        self.q_h = nn.Linear(d, d, bias=False)
        self.k_h = nn.Linear(d, d, bias=False)
        self.v_h = nn.Linear(d, d, bias=False)
        self.o_h = nn.Linear(d, d, bias=False)
        self.q_scale = nn.Parameter(torch.ones(1, heads, 1, self.head_dim))
        self.k_scale = nn.Parameter(torch.ones(1, heads, 1, self.head_dim))
        self.register_buffer("pr", _signed_pos("R", d), persistent=False)
        self.register_buffer("ph", _signed_pos("H", d), persistent=False)

    def _split_rmsnorm(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        b, seq, _ = x.shape
        t = x.view(b, seq, self.heads, self.head_dim).transpose(1, 2)
        return t * torch.rsqrt(t.square().mean(dim=-1, keepdim=True) + 1e-6) * scale

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, _ = x.shape
        return x.view(b, seq, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, r: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.nr(r)
        b = self.nh(h)
        ap = a + self.pr
        bp = b + self.ph
        q = self._split_rmsnorm(torch.cat((self.q_r(ap), self.q_h(bp)), dim=1), self.q_scale)
        k = self._split_rmsnorm(torch.cat((self.k_r(ap), self.k_h(bp)), dim=1), self.k_scale)
        v = self._split(torch.cat((self.v_r(a), self.v_h(b)), dim=1))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        y = y.transpose(1, 2).reshape(r.shape[0], 20, self.d)
        return r + self.o_r(y[:, :10]), h + self.o_h(y[:, 10:])


class LeanAttnPoolReadout(nn.Module):
    def __init__(self, d: int, num_queries: int, out_dim: int) -> None:
        super().__init__()
        self.d = d
        self.num_queries = num_queries
        self.q = nn.Parameter(torch.randn(num_queries, d) * (d ** -0.5))
        self.out_proj = nn.Linear(num_queries * d, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        attn = F.softmax((tokens @ self.q.transpose(0, 1)) * (self.d ** -0.5), dim=1)
        pooled = torch.bmm(attn.transpose(1, 2), tokens).flatten(1)
        return F.gelu(self.out_norm(self.out_proj(pooled)))


class JointContextEncoder(nn.Module):
    def __init__(self, d_att: int, heads: int, n_layers: int, out_dim: int, pool_queries: int = 0) -> None:
        super().__init__()
        self.stem_r = nn.Linear(73, d_att)
        self.stem_h = nn.Linear(99, d_att)
        self.layers = nn.ModuleList(QKNormJointAttention(d_att, heads) for _ in range(n_layers))
        self.pool_queries = int(pool_queries)
        if self.pool_queries > 0:
            self.attn_pool = LeanAttnPoolReadout(d_att, self.pool_queries, out_dim)
            self.out_proj = None
            self.out_norm = None
        else:
            self.attn_pool = None
            self.out_proj = nn.Linear(20 * d_att, out_dim)
            self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, obs_normed: torch.Tensor, goal_normed_flat: torch.Tensor) -> torch.Tensor:
        r = self.stem_r(goal_normed_flat.view(-1, 10, 73))
        h = self.stem_h(obs_normed)
        for layer in self.layers:
            r, h = layer(r, h)
        if self.attn_pool is not None:
            return self.attn_pool(torch.cat((r, h), dim=1))
        ctx = torch.cat((r.flatten(1), h.flatten(1)), dim=-1)
        return F.gelu(self.out_norm(self.out_proj(ctx)))


class SwiGLUResTrunk(nn.Module):
    def __init__(self, in_dim: int, d: int, hidden: int, n_blocks: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.blocks = nn.ModuleList(SwiGLUResBlock(d, hidden) for _ in range(n_blocks))
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)


class Anat5FusedHead(nn.Module):
    def __init__(self, in_dim: int, branch_dim: int, head_init_scale: float = 0.01) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.branch_dim = int(branch_dim)
        self.l1 = nn.ModuleList(nn.Linear(self.in_dim, self.branch_dim) for _ in range(5))
        self.ln_w = nn.Parameter(torch.ones(5, self.branch_dim))
        self.ln_b = nn.Parameter(torch.zeros(5, self.branch_dim))
        self.l2 = nn.ModuleList(nn.Linear(self.branch_dim, d) for d in ANAT5_SIZES)
        if head_init_scale != 1.0:
            with torch.no_grad():
                for layer in self.l2:
                    layer.weight.mul_(head_init_scale)
                    layer.bias.zero_()
        gather = []
        for g, sz in enumerate(ANAT5_SIZES):
            base = g * 7
            gather.extend(range(base, base + sz))
        self.register_buffer("gather_idx", torch.tensor(gather, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        w1 = torch.cat([layer.weight for layer in self.l1], dim=0)
        b1 = torch.cat([layer.bias for layer in self.l1], dim=0)
        h = F.linear(x, w1, b1).view(b, 5, self.branch_dim)
        h = F.layer_norm(h, (self.branch_dim,)) * self.ln_w + self.ln_b
        h = F.gelu(h)
        w2 = torch.stack([F.pad(layer.weight, (0, 0, 0, 7 - layer.out_features)) for layer in self.l2], dim=0)
        b2 = torch.stack([F.pad(layer.bias, (0, 7 - layer.out_features)) for layer in self.l2], dim=0)
        out = torch.bmm(h.transpose(0, 1), w2.transpose(-1, -2)).transpose(0, 1) + b2
        return out.reshape(b, 35).index_select(1, self.gather_idx)


class EmbodiedChunkPolicy(nn.Module):
    def __init__(self, m: dict) -> None:
        super().__init__()
        self.m = m
        self.obs_norm = FixedNorm(99)
        self.goal_norm = FixedNorm(730)
        self.register_buffer("rest_pose", torch.tensor(REST_POSE, dtype=torch.float32), persistent=False)
        self.register_buffer("action_scale", torch.tensor(ACTION_SCALE, dtype=torch.float32), persistent=False)

        self.goal_encoder = _build_elu_mlp(m["goal_dims"])
        g_dim = int(m["goal_dims"][-1])

        self.joint_ctx = None
        if "joint_ctx" in m:
            jc = m["joint_ctx"]
            self.joint_ctx = JointContextEncoder(
                int(jc["d"]),
                int(jc["heads"]),
                int(jc["layers"]),
                int(jc["out_dim"]),
                pool_queries=int(jc.get("pool_queries", 0)),
            )

        self.trunk = SwiGLUResTrunk(m["trunk_in"], m["trunk_width"], m["trunk_ff"], m["trunk_blocks"])
        self.out_adaln = None
        if m.get("out_adaln"):
            self.out_adaln = nn.Linear(g_dim, 2 * int(m["trunk_width"]))
            nn.init.zeros_(self.out_adaln.weight)
            nn.init.zeros_(self.out_adaln.bias)
        head_scale = float(m.get("head_init_scale", 0.01))
        self.fused_head = Anat5FusedHead(m["trunk_width"], int(m["head_branch_dim"]), head_init_scale=head_scale)

        self.aux_chunk_k = int(m.get("aux_chunk_k", 1))
        self.aux_chunk_head = None
        if self.aux_chunk_k > 1:
            assert 2 <= self.aux_chunk_k <= 10
            self.aux_chunk_head = nn.Linear(m["trunk_width"], (self.aux_chunk_k - 1) * 29)
            nn.init.zeros_(self.aux_chunk_head.weight)
            nn.init.zeros_(self.aux_chunk_head.bias)

    def _encode_trunk(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = obs_hist.shape[0]
        if tuple(obs_hist.shape) != (b, 10, 99) or tuple(goal.shape) not in ((b, 730), (b, 10, 73)):
            raise ValueError("policy expects history [B,10,99] and goal [B,10,73] or [B,730]")
        goal_flat = goal.reshape(b, 730)
        obs_normed = self.obs_norm(obs_hist)
        goal_normed = self.goal_norm(goal_flat)
        g = self.goal_encoder(goal_normed)
        g = 0.6 * torch.tanh(g) + 0.4 * g
        parts = [g, obs_normed.flatten(1)]
        if self.joint_ctx is not None:
            parts.append(self.joint_ctx(obs_normed, goal_normed))
        x = self.trunk(torch.cat(parts, dim=-1))
        if self.out_adaln is not None:
            sc, sh = self.out_adaln(F.silu(g)).chunk(2, dim=-1)
            x = x * (1.0 + sc) + sh
        return x, goal_flat

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        x, goal_flat = self._encode_trunk(obs_hist, goal)
        ref_action = (goal_flat[:, 15:44].float() - self.rest_pose) / self.action_scale
        residual = self.fused_head(x)
        return (ref_action + residual.float()).float()

    def forward_aux_chunk(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        assert self.aux_chunk_head is not None
        x, goal_flat = self._encode_trunk(obs_hist, goal)
        b = x.shape[0]
        future_joints = goal_flat.view(b, 10, 73)[:, 1:self.aux_chunk_k, 15:44].float()
        future_ref = (future_joints - self.rest_pose) / self.action_scale
        res_chunk = self.aux_chunk_head(x).view(b, self.aux_chunk_k - 1, 29).float()
        return future_ref + res_chunk


TokenPolicy = EmbodiedChunkPolicy
SETTING = {'kind': 'mlp_residual_policy', 'model': {'variant': 'w62b_w10e_engv2_p704b3_c640b4_hl301r10_aux4_n0066_ema9946_s11500', 'goal_dims': [730, 512, 256, 64], 'joint_ctx': {'d': 128, 'heads': 4, 'layers': 1, 'out_dim': 256}, 'trunk_kind': 'swiglu_res', 'trunk_in': 1310, 'trunk_width': 704, 'trunk_ff': 1408, 'trunk_blocks': 3, 'heads_kind': 'anat5_fused', 'head_branch_dim': 256, 'head_init_scale': 0.01, 'aux_chunk_k': 4, 'aux_chunk_weight': 0.08}, 'world_model': {'kind': 'swiglu_res', 'd': 2048, 'ff': 2560, 'blocks': 2}, 'critic': {'kind': 'swiglu_res', 'd': 640, 'ff': 1280, 'blocks': 4, 'hl_gauss': {'num_bins': 301, 'v_min': -10.0, 'v_max': 10.0, 'sigma_ratio': 0.75}}}


def build_spec(setting: dict) -> nn.Module:
    return EmbodiedChunkPolicy(setting["model"])


def build_model() -> nn.Module:
    return build_spec(SETTING)


def build() -> nn.Module:
    return build_model()
