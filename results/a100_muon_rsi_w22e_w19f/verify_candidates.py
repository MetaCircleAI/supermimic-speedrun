"""Standalone CPU verification for the 3 A100 Muon RSI crown-jewel candidates (w131a, w110a, w119b)."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ENG = HERE / "engine_v2_upgrade"

EXPECTED_RECIPES = {
    "w131a_speedrun_enginev2fc_cgcollect_wm7ovl45_ac_bsync_skiplast_gcthr_p768b2_wm2048x3_n10240_utd10_b381_w19_hl81r10_wmb7_wm3072_ce3_s612": (
        14,
        8_894_976,
        False,
        "hooks_speedrun_engv2fc_cgcollect_wm7ovl_ac.py",
        "engine_ovl45_gcthr",
    ),
    "w110a_speedrun_enginev2fc_cgcollect_wm7ovl45_ac_bsync_skiplast_p768b2_n8192_utd08_b476_w24_hl81r10_wmb7_wm3072_ce3_s626": (
        14,
        8_894_976,
        False,
        "hooks_speedrun_engv2fc_cgcollect_wm7ovl_ac.py",
        "engine_ovl45",
    ),
    "w119b_w10e_engv2_p704b3_c640b4_hl301r10_ce5_wmb11_aux4_n0054_ema9966_s25000": (
        26,
        11_678_336,
        True,
        "hooks_peak_engv2.py",
        None,
    ),
}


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


def main() -> None:
    # 1. Hygiene: ensure pruned legacy trees do not linger and exactly 3 recipes exist.
    for legacy in ("cfg_live.py", "hooks.py", "policy_export.py", "recipes", "hl_gauss_upgrade"):
        assert not (HERE / legacy).exists(), f"Legacy artifact still present: {legacy}"
    actual_recipes = {p.name for p in (ENG / "recipes").iterdir() if p.is_dir()}
    assert actual_recipes == set(EXPECTED_RECIPES), f"Recipe mismatch: {actual_recipes}"

    # 2. AST parse every Python file under the package.
    for py_path in sorted(HERE.rglob("*.py")):
        ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

    # 3. Verify outcome_summary.json runtime SHA-256 manifest & dataset flags.
    summary = json.loads((HERE / "outcome_summary.json").read_text(encoding="utf-8"))
    assert summary["dataset_verification"]["n_clips"] == 129487
    assert summary["dataset_verification"]["raw_clip_names_included"] is False
    assert len(summary["crown_jewel_candidates"]) == 3
    for rel, expected_sha in summary["runtime_sha256"].items():
        actual_sha = hashlib.sha256((HERE / rel).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"{rel}: runtime sha mismatch"

    # 4. Forward/backward + Muon audit + sim2sim contract + workspace staging for all 3 recipes.
    pe_mod = _load_module("pe_crown", ENG / "policy_export.py")
    cl_mod = _load_module("cl_crown", ENG / "cfg_live.py")
    launcher = _load_module("launch_recipe_crown", ENG / "launch_recipe.py")
    cl_sha = hashlib.sha256((ENG / "cfg_live.py").read_bytes()).hexdigest()
    dummy_networks = SimpleNamespace(RunningNorm=_DummyRunningNorm, AMP_DTYPE=None)

    torch.manual_seed(0)
    obs_hist = torch.randn(4, 10, 99)
    goal = torch.randn(4, 730)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        (tdir / "uni").mkdir()
        motion = tdir / "motion.pt"
        motion.write_bytes(b"cpu-stage-check")

        for rname, (exp_tensors, exp_params, has_aux, exp_hook, exp_overlay) in EXPECTED_RECIPES.items():
            rdir = ENG / "recipes" / rname
            spec = json.loads((rdir / "candidate_spec.json").read_text(encoding="utf-8"))
            recipe = json.loads((rdir / "recipe.json").read_text(encoding="utf-8"))
            overrides = recipe["overrides"]
            assert float(overrides.get("algo.horizon", 32)) == 32.0, f"{rname}: horizon != 32"
            assert list(overrides.get("algo.wm_hidden", [2048, 2048, 2048])) == [2048, 2048, 2048], (
                f"{rname}: wm_hidden != [2048, 2048, 2048]"
            )
            assert spec["cfg_live_sha256"] == cl_sha, f"{rname}: cfg_live_sha256 mismatch"

            core = SimpleNamespace(
                SETTING=spec["setting"],
                TokenPolicy=getattr(pe_mod, "TokenPolicy", None),
                EmbodiedChunkPolicy=getattr(pe_mod, "EmbodiedChunkPolicy", None),
            )
            live = cl_mod.build_live(core, dummy_networks, muon=True)
            m_names = cl_mod.muon_names(live)
            m_params = sum(p.numel() for n, p in live.named_parameters() if n in m_names)
            assert len(m_names) == exp_tensors, f"{rname}: expected {exp_tensors} muon tensors, got {len(m_names)}"
            assert m_params == exp_params, f"{rname}: expected {exp_params} muon params, got {m_params}"

            out = live(obs_hist, goal)
            assert out.shape == (4, 29) and torch.isfinite(out).all(), f"{rname}: invalid policy forward"
            loss = out.square().mean()
            if has_aux:
                aux = live.forward_aux_chunk(obs_hist, goal)
                assert aux.shape == (4, 3, 29) and torch.isfinite(aux).all(), f"{rname}: invalid aux_chunk"
                loss = loss + 0.08 * aux.square().mean()
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in live.parameters())

            staged = tdir / ("staged_" + rname.split("_", 1)[0])
            _, _, code_id = launcher.stage_workspace(rdir, tdir / "uni", motion, staged, verify_data_sha=False)
            launcher.verify_staged_identity(staged, code_id)
            assert (staged / "code/runtime/hooks.py").read_bytes() == (ENG / exp_hook).read_bytes()
            if exp_overlay is not None:
                for fn in ("learner_optimized.py", "learner_optimized.build.json", "wmgraph.build.json"):
                    assert (staged / "code/engine" / fn).read_bytes() == (ENG / exp_overlay / fn).read_bytes()

            total_params = sum(p.numel() for p in live.parameters())
            print(
                f"PASS {rname}: total_params={total_params:,} pi_muon=({len(m_names)}, {m_params:,}) "
                f"aux={has_aux} code_id={code_id[:16]}"
            )

    print("ALL 3 CROWN-JEWEL CANDIDATES VERIFIED (CPU-only, horizon=32, wm_hidden=[2048,2048,2048])")


if __name__ == "__main__":
    main()
