<h1 align="center">SuperMimic · Meta-Model & Architecture Method</h1>

<p align="center">
  <em>Automated policy–world-model co-design, Engine v2 CUDA graphs, and Joint-Context optimization on 129,487 BONES-SEED clips (1× H100).</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/BONES--SEED-129%2C487%20clips-111827" alt="129,487 clips">
  <img src="https://img.shields.io/badge/Speedrun-9.09%20min%20(Engine%20v2)-DC2626" alt="9.09 min Engine v2">
  <img src="https://img.shields.io/badge/Official%20Peak-0.9609-2563EB" alt="0.9609">
  <img src="https://img.shields.io/badge/fast1024%20Peak-0.9626-059669" alt="0.9626 fast1024">
</p>

<p align="center">
  <img src="img/meta_model_results.png" alt="Speedrun progression and Pareto frontier" width="100%">
</p>

## Official 129,487-Clip Results

All certified evaluations use deterministic frame-zero rollouts across the full 129,487-clip BONES-SEED compact library (`eval_seed=0`, `num_envs=16384`, `infra_v3_terminal_bin_fix`), trained from scratch on 1× NVIDIA H100 80 GB with pinned `Uni-SuperMimic` (`d78a5e2`). See [RULES.md](RULES.md) and [`main`](https://github.com/MetaCircleAI/supermimic-speedrun/tree/main) for reproduction scripts.

| Method / Tag | Policy & World Model | Iters | Wall Time | Norm Return ↑ | Frame-Weighted ↑ | Failed Clips ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CFG07 + Muon** *(Certified Record)* | `CFG07` (3-node Joint + `[14, 15]` split head), Muon | 1,325 | **9.72 min** | 0.9383 | — | 657 |
| Joint + Muon | Joint Attention + SwiGLU (`192d / 4h`), Muon | 1,600 | 16.08 min | 0.9393 | 0.9426 | 590 |
| Joint + Cosine LR | Joint Attention + Cosine LR decay (`cos65`) | 6,000 | 101.71 min | 0.9567 | 0.9557 | 111 |
| **`qknorm_2L_anat`** (`963f5da5`) | 2L QK-RMSNorm Joint Attn + Anatomical 5-Group + RefSkip | 5,600 | **75.86 min** | **0.9598** | **0.9628** | 143 |
| **`ev0009x13` + RefSkip + SwiGLU WM** | `ev0009x13` + RefSkip + 3-Block SwiGLU-Res WM (`2048d`) | 16,000 | 164.91 min | **0.9609** | 0.9600 | **84** *(99.935% SR)* |

## Final Frontier (`fast1024_seed0`, Campaign Settled)

| Method / Tag | Configuration | Iters | Wall Time | `fast1024` Return ↑ | `fast1024` Failed ↓ | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **CFG07 + Engine v2** (`v5_ext_cfg07_pure_1325`) | `CFG07` + full-learner CUDA graphs (`545.4 s`, `-6.5%` vs `9.72m`) | 1,325 | **9.09 min** | 0.9380 | 4 / 1,024 | Settled (fast1024) |
| `qknorm_2L_anat` (`281be575`) | 2L QK-RMSNorm + Anat Readout + RefSkip (`224d / 640ff`) | 3,600 | — | 0.9605 | **0 / 1,024** | Settled (fast1024) |
| **`qknorm_3L_anat`** (`v3_scale_..._5600`) | 3L QK-RMSNorm + Anat Readout + RefSkip (`192d / 512ff`, `cos60`) | 5,600 | **66.0 min** | **0.9626** | **0 / 1,024** | Settled (fast1024) |

## Method Highlights

- **Topology Search (`CFG07`, 9.72 min certified / 9.09 min `engine_v2`):** Discovered via `policy-cfg` DSL; splitting the `[29]` readout into `[14, 15]` on a compact 3-node Joint Attention backbone cuts speedrun iterations to `1,325`. Full-learner CUDA graphs (`engine_v2`: policy/critic/optimizer graphs, sync-free EMA, async reads) preserve exact math on `CFG07` and cut total wall time to **`545.4 s` (`9.09 min`)**.
- **Inductive-Bias Scaling (`qknorm_2L_anat` / `qknorm_3L_anat`):** Stacks per-head QK-RMSNorm Joint Attention with zero-initialized reference skips and G1 5-group anatomical heads (`6+6+3+7+7`)—reaching **`0.9598`** official (`0.9628` frame-weighted) in `75.9 min`, and **`0.9626`** (`0` failed) on `fast1024` in `66.0 min`.
- **Differentiable Physics Proxy & Joint-Context Tuner:** SwiGLU residual world models (`2048d / 3072ff`) reach **`0.9609`** official (`84 / 129,487` failed), while an ARD-KRR cross-experiment tuner shares context across **`684`** H100 runs. Data: [`results/meta_model_summary.json`](results/meta_model_summary.json).

## Related Blind Code-Rewrite RSI Baseline (`Adam 8k`, 3-Seed Matched vs `Joint`)

- **`3ea352d8` (`bones-public-rsi-v1`, pure MLP residual, 0 attention, `5.38M` params):** Discovered via 5-generation blind cross-block code rewriting without exposing `Joint` code; beats matched `Joint` on **3/3 fresh seeds** (`517/529/543`) at `8,000` Adam iterations on all 129,487 clips (**`0.955859` vs `0.953199`**, `+0.266 pp`; `+5.09 pp` vs public start). Archived separately from the H100 Muon records above: [`results/bones_public_rsi_3ea352d8/`](results/bones_public_rsi_3ea352d8/README.md).
