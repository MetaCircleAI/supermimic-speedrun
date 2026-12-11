"""Self-contained PyTorch policy core for `3ea352d853e0` (Gen-5 BONES-SEED blind RSI champion).

Discovered via 5-generation code-level cross-block rewriting from a public `xmimic`
starting point without exposing `Joint` policy source code in proposal prompts.
Architecture summary:
  - Compact 32-dim goal encoder `mlp(730 -> 512 -> 256 -> 32)` with ELU activations
  - Soft-saturated residual goal bottleneck: `0.6 * tanh(z) + 0.4 * z`
  - Pure dense 4-layer `Linear -> LayerNorm -> GELU` trunk (`1022 -> 2048 -> 1024 -> 512 -> 256 -> 29`)
  - Zero attention / zero tokenization; residual added onto `ref_action`
  - Exact parameter count: 5,378,365
"""

from __future__ import annotations

import torch
from torch import nn


def build_elu_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for width in hidden_dims:
        layers.extend([nn.Linear(d, width), nn.ELU()])
        d = width
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class BonesPublicRSI3ea352d8Core(nn.Module):
    """Gen-5 champion policy core (`id = 3ea352d853e0d4a1...`, 5,378,365 params)."""

    PROGRAM_ID = "3ea352d853e0d4a1e5e19fe09e7f6db8d6bac258e06ea4316e8051a1a4705253"
    EXPECTED_PARAMS = 5_378_365

    def __init__(self) -> None:
        super().__init__()
        self.goal_encoder = build_elu_mlp(730, (512, 256), 32)
        self.fc1 = nn.Linear(1022, 2048)
        self.ln1 = nn.LayerNorm(2048)
        self.act1 = nn.GELU()

        self.fc2 = nn.Linear(2048, 1024)
        self.ln2 = nn.LayerNorm(1024)
        self.act2 = nn.GELU()

        self.fc3 = nn.Linear(1024, 512)
        self.ln3 = nn.LayerNorm(512)
        self.act3 = nn.GELU()

        self.fc4 = nn.Linear(512, 256)
        self.ln4 = nn.LayerNorm(256)
        self.act4 = nn.GELU()

        self.head = nn.Linear(256, 29)

    def forward(
        self,
        goal: torch.Tensor,
        history: torch.Tensor,
        ref_action: torch.Tensor,
    ) -> torch.Tensor:
        """Compute residual action added to `ref_action`.

        Args:
            goal: Normalized goal tensor of shape `(B, 730)`.
            history: Normalized history tensor of shape `(B, 10, 99)` or `(B, 990)`.
            ref_action: Reference joint action `(goal_raw[..., 15:44] - rest_pose) / action_scale`
                of shape `(B, 29)`.
        """
        g = self.goal_encoder(goal)
        g = 0.6 * torch.tanh(g) + 0.4 * g
        h = history.flatten(1)
        x = torch.cat((g, h), dim=-1)
        x = self.act1(self.ln1(self.fc1(x)))
        x = self.act2(self.ln2(self.fc2(x)))
        x = self.act3(self.ln3(self.fc3(x)))
        x = self.act4(self.ln4(self.fc4(x)))
        return ref_action + self.head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = BonesPublicRSI3ea352d8Core()
    n_params = model.count_parameters()
    assert n_params == model.EXPECTED_PARAMS, f"Expected {model.EXPECTED_PARAMS}, got {n_params}"
    goal = torch.zeros(2, 730)
    history = torch.zeros(2, 10, 99)
    ref_action = torch.zeros(2, 29)
    out = model(goal, history, ref_action)
    assert out.shape == (2, 29) and torch.isfinite(out).all()
    print(f"OK: {model.PROGRAM_ID[:12]} params={n_params:,} out={tuple(out.shape)}")
