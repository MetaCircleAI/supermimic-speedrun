"""Standalone CPU verification for A100 Muon RSI candidate recipes (w22e / w22c / w19f / w17_s684)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cfg_live  # noqa: E402
import policy_export  # noqa: E402


class _DummyRunningNorm(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + 0.01**2)


EXPECTED_MUON = {
    "w22e_peak_s3400": (26, 9_964_288),
    "w22c_peak_seed2_s3350": (26, 9_964_288),
    "w19f_speedrun_s695": (14, 6_351_616),
    "w17_speedrun_s684": (14, 6_351_616),
}


def main() -> None:
    pe_sha = hashlib.sha256((HERE / "policy_export.py").read_bytes()).hexdigest()
    cl_sha = hashlib.sha256((HERE / "cfg_live.py").read_bytes()).hexdigest()

    w22e_spec = json.loads((HERE / "recipes/w22e_peak_s3400/candidate_spec.json").read_text())
    assert pe_sha == w22e_spec["policy_export_sha256"], "policy_export.py SHA-256 mismatch"
    assert cl_sha == w22e_spec["cfg_live_sha256"], "cfg_live.py SHA-256 mismatch"

    dummy_networks = SimpleNamespace(RunningNorm=_DummyRunningNorm, AMP_DTYPE=None)
    torch.manual_seed(0)
    obs_hist = torch.randn(4, 10, 99)
    goal = torch.randn(4, 730)

    for name, (exp_tensors, exp_params) in EXPECTED_MUON.items():
        spec = json.loads((HERE / "recipes" / name / "candidate_spec.json").read_text())
        core = SimpleNamespace(TokenPolicy=policy_export.TokenPolicy, SETTING=spec["setting"])
        live = cfg_live.build_live(core, dummy_networks, muon=True)
        m_names = cfg_live.muon_names(live)
        m_params = sum(p.numel() for n, p in live.named_parameters() if n in m_names)
        assert len(m_names) == exp_tensors, f"{name}: expected {exp_tensors} muon tensors, got {len(m_names)}"
        assert m_params == exp_params, f"{name}: expected {exp_params} muon params, got {m_params}"

        out = live(obs_hist, goal)
        assert out.shape == (4, 29), f"{name}: unexpected shape {tuple(out.shape)}"
        assert torch.isfinite(out).all(), f"{name}: non-finite output"
        loss = out.square().mean()
        loss.backward()
        grad_ok = all(p.grad is None or torch.isfinite(p.grad).all() for p in live.parameters())
        assert grad_ok, f"{name}: non-finite gradients"

        total_params = sum(p.numel() for p in live.parameters())
        print(f"PASS {name}: total_params={total_params:,} pi_muon=({len(m_names)} tensors, {m_params:,} params) out={tuple(out.shape)}")

    summary = json.loads((HERE / "outcome_summary.json").read_text())
    assert summary["dataset_verification"]["n_clips"] == 129487
    assert summary["dataset_verification"]["raw_clip_names_included"] is False
    print(f"ALL CHECKS PASSED ({summary['campaign_totals']['waves']} waves, {summary['campaign_totals']['total_records']} records)")


if __name__ == "__main__":
    main()
