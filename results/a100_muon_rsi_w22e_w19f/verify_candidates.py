"""Standalone CPU verification for A100 Muon RSI candidate recipes (Waves 1-22 MSE, 23-40 HL-Gauss v2/v3, 41-98 Engine v2 v4/v5)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _DummyRunningNorm(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + 0.01**2)


def _check_suite(root: Path, pe_path: Path, cl_path: Path, expected: dict[str, tuple[int, int, bool]], verify_sha_of: str) -> None:
    pe_sha = hashlib.sha256(pe_path.read_bytes()).hexdigest()
    cl_sha = hashlib.sha256(cl_path.read_bytes()).hexdigest()
    ref_spec = json.loads((root / "recipes" / verify_sha_of / "candidate_spec.json").read_text())
    assert pe_sha == ref_spec["policy_export_sha256"], f"{verify_sha_of}: policy_export.py SHA-256 mismatch"
    assert cl_sha == ref_spec["cfg_live_sha256"], f"{verify_sha_of}: cfg_live.py SHA-256 mismatch"

    pe_mod = _load_module(f"pe_{root.name}", pe_path)
    cl_mod = _load_module(f"cl_{root.name}", cl_path)
    dummy_networks = SimpleNamespace(RunningNorm=_DummyRunningNorm, AMP_DTYPE=None)

    torch.manual_seed(0)
    obs_hist = torch.randn(4, 10, 99)
    goal = torch.randn(4, 730)

    for name, (exp_tensors, exp_params, has_aux) in expected.items():
        spec = json.loads((root / "recipes" / name / "candidate_spec.json").read_text())
        core_ns = {
            "SETTING": spec["setting"],
            "TokenPolicy": getattr(pe_mod, "TokenPolicy", None),
            "EmbodiedChunkPolicy": getattr(pe_mod, "EmbodiedChunkPolicy", None),
        }
        core = SimpleNamespace(**core_ns)
        live = cl_mod.build_live(core, dummy_networks, muon=True)
        m_names = cl_mod.muon_names(live)
        m_params = sum(p.numel() for n, p in live.named_parameters() if n in m_names)
        assert len(m_names) == exp_tensors, f"{name}: expected {exp_tensors} muon tensors, got {len(m_names)}"
        assert m_params == exp_params, f"{name}: expected {exp_params} muon params, got {m_params}"

        out = live(obs_hist, goal)
        assert out.shape == (4, 29), f"{name}: unexpected shape {tuple(out.shape)}"
        assert torch.isfinite(out).all(), f"{name}: non-finite output"
        loss = out.square().mean()
        if has_aux:
            aux = live.forward_aux_chunk(obs_hist, goal)
            assert aux.shape == (4, 3, 29), f"{name}: unexpected aux_chunk shape {tuple(aux.shape)}"
            assert torch.isfinite(aux).all(), f"{name}: non-finite aux_chunk"
            loss = loss + 0.08 * aux.square().mean()
        loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in live.parameters()), f"{name}: non-finite grad"
        total_params = sum(p.numel() for p in live.parameters())
        print(f"PASS {name}: total_params={total_params:,} pi_muon=({len(m_names)}, {m_params:,}) aux={has_aux}")


def main() -> None:
    _check_suite(
        HERE,
        HERE / "policy_export.py",
        HERE / "cfg_live.py",
        {
            "w22e_peak_s3400": (26, 9_964_288, False),
            "w22c_peak_seed2_s3350": (26, 9_964_288, False),
            "w19f_speedrun_s695": (14, 6_351_616, False),
            "w17_speedrun_s684": (14, 6_351_616, False),
        },
        verify_sha_of="w22e_peak_s3400",
    )
    hl = HERE / "hl_gauss_upgrade"
    _check_suite(
        hl,
        hl / "policy_export.py",
        hl / "cfg_live.py",
        {
            "w36c_peak_hl151_aux4_s6000": (26, 9_964_288, True),
            "w35c_peak_hl181_aux4_s5200": (26, 9_964_288, True),
            "w34b_peak_critic768b3_hl151_aux4_s4200": (26, 9_964_288, True),
            "w33c_peak_hl121_aux4_s5000": (26, 9_964_288, True),
            "w32c_peak_hl151_aux4_s4400": (26, 9_964_288, True),
            "w39a_speedrun_hl81r10_wmb9_s650": (14, 6_351_616, False),
            "w27a_speedrun_hl81_s654": (14, 6_351_616, False),
            "w26a_speedrun_hl81_s674": (14, 6_351_616, False),
        },
        verify_sha_of="w33c_peak_hl121_aux4_s5000",
    )

    engv2 = HERE / "engine_v2_upgrade"
    engv2_expected = {
        "w79b_peak_engv2_p704b3_c640b4_hl301r10_s16000": (26, 11_678_336, True),
        "w84b_peak_engv2_p704b3_c640b4_hl301r10_ce4_wmb12_s14000": (26, 11_678_336, True),
        "w62b_peak_engv2_p704b3_c640b4_hl301r10_s11500": (26, 11_678_336, True),
        "w57b_peak_c896b4_hl321r10_s10000": (26, 9_964_288, True),
        "w57c_peak_p672b3_c768b4_hl281r10_s10000": (26, 10_802_880, True),
        "w50b_peak_c768b4_hl251r10_s8800": (26, 9_964_288, True),
        "w98a_speedrun_engv2fc_skiplast_p768b2_n8192_b476_w24_wmb6_wm3072_s632": (14, 8_894_976, False),
        "w95a_speedrun_engv2fc_p768b2_n8192_b476_w24_wmb6_wm3072_s638": (14, 8_894_976, False),
        "w74a_speedrun_engv2fc_p768b2_n8192_w24_s628": (14, 8_894_976, False),
        "w64a_speedrun_engv2fc_n8192_wmb9_ce3_s642": (14, 6_351_616, False),
    }
    _check_suite(
        engv2,
        engv2 / "policy_export.py",
        engv2 / "cfg_live.py",
        engv2_expected,
        verify_sha_of="w62b_peak_engv2_p704b3_c640b4_hl301r10_s11500",
    )

    launcher = _load_module("launch_recipe_v5", engv2 / "launch_recipe.py")
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        (tdir / "uni").mkdir()
        motion = tdir / "motion.pt"
        motion.write_bytes(b"cpu-stage-check")
        for rname in engv2_expected:
            out = tdir / ("staged_" + rname)
            _, _, code_id = launcher.stage_workspace(
                engv2 / "recipes" / rname, tdir / "uni", motion, out, verify_data_sha=False
            )
            launcher.verify_staged_identity(out, code_id)
            print(f"PASS stage {rname}: code_id={code_id[:16]}")

    summary = json.loads((HERE / "outcome_summary.json").read_text())
    assert summary["dataset_verification"]["n_clips"] == 129487
    assert summary["dataset_verification"]["raw_clip_names_included"] is False
    for rel, expected_sha in summary["runtime_sha256_engine_v2_upgrade"].items():
        actual_sha = hashlib.sha256((HERE / rel).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"{rel}: runtime sha mismatch"
    assert "engine_v2_upgrade/hooks_speedrun_engv2fc_skiplast.py" in summary["runtime_sha256_engine_v2_upgrade"]
    totals = summary["campaign_totals"]
    assert totals["waves"] == len(summary["waves"]) == 98
    assert (
        totals["completed_full_library_evals"]
        + totals["hardware_oom_boundary_records"]
        + totals["sim2sim_contract_boundary_records"]
        == totals["total_records"]
        == 199
    )
    n_checked = 4 + 8 + len(engv2_expected)
    print(f"ALL {n_checked} CANDIDATE RECIPES PASSED ({totals['waves']} waves, {totals['total_records']} records)")


if __name__ == "__main__":
    main()
