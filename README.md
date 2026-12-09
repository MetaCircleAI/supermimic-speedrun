<h1 align="center">SuperMimic · Meta-Model & Architecture Method</h1>

<p align="center">
  <em>Automated policy–world-model co-design and Joint-Context surrogate optimization on 129,487 BONES-SEED clips (1× H100).</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/BONES--SEED-129%2C487%20clips-111827" alt="129,487 clips">
  <img src="https://img.shields.io/badge/Speedrun%20Record-9.72%20min-DC2626" alt="9.72 min">
  <img src="https://img.shields.io/badge/Peak%20Norm%20Return-0.9609-2563EB" alt="0.9609">
  <img src="https://img.shields.io/badge/Joint--Context%20Corpus-441%20runs-059669" alt="441 runs">
</p>

<p align="center">
  <img src="img/meta_model_results.png" alt="Speedrun progression and full 129,487-clip Pareto frontier" width="100%">
</p>

## Official 129,487-Clip Results

All evaluations use deterministic frame-zero rollouts across the full 129,487-clip BONES-SEED compact library (`eval_seed=0`, `num_envs=16384`, `infra_v3_terminal_bin_fix`), trained from scratch on 1× NVIDIA H100 80 GB with pinned `Uni-SuperMimic` (`d78a5e2`). See [RULES.md](RULES.md) and [`main`](https://github.com/MetaCircleAI/supermimic-speedrun/tree/main) for the base rules and reproduction scripts.

| Method / Tag | Policy & World Model | Iters | Wall Time | Norm Return ↑ | Frame-Weighted ↑ | Failed Clips ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CFG07 + Muon** *(Speedrun Record)* | `CFG07` (3-node Joint + `[14, 15]` split head), Muon | 1,325 | **9.72 min** | 0.9383 | — | 657 |
| Joint + Muon | Joint Attention + SwiGLU (`192d / 4h`), Muon | 1,600 | 16.08 min | 0.9393 | 0.9426 | 590 |
| Joint + Cosine LR | Joint Attention + Cosine LR decay (`cos65`) | 6,000 | 101.71 min | 0.9567 | 0.9557 | 111 |
| **`qknorm_2L_anat`** (`963f5da5`) | 2L QK-RMSNorm Joint Attn + Anatomical 5-Group + RefSkip | 5,600 | **75.86 min** | **0.9598** | **0.9628** | 143 |
| **`ev0009x13` + RefSkip + SwiGLU WM** | `ev0009x13` + RefSkip + 3-Block SwiGLU-Res WM (`2048d`) | 16,000 | 164.91 min | **0.9609** | 0.9600 | **84** *(99.935% SR)* |

> **Fast-Proxy Frontier (`fast1024_seed0`, queued for 129,487-clip certification):**
> `p1_resume_jc_qknorm_2_281be575_s1600` (`qknorm_2L_anat`, `w224/h640`, 3,600 iters) reached **`0.960504`** with **`0` failed clips** on the 1,024-clip subset.

## Method Highlights

- **Topology Search (`CFG07`, 9.72 min):** Discovered via `policy-cfg` DSL; keeping the compact 3-node Joint Attention backbone while splitting the `[29]` readout into `[14, 15]` cuts speedrun convergence from `1,600` iters (`16.08 min`) to `1,325` iters (`9.72 min`).
- **Inductive-Bias Architecture (`qknorm_2L_anat`):** Combines 2-layer Joint Attention with per-head QK-RMSNorm, zero-initialized joint-reference skip (`[q_ref_0, q_cur, prev_act]`), and G1 anatomical 5-group readout (`6+6+3+7+7`)—surpassing `0.9598` full-library norm return (`0.9628` frame-weighted) at `5,600` iters (`2.17×` faster wall-clock than `16k`).
- **Differentiable Physics Proxy (`SwiGLU-Res WM`):** Replacing the MLP world model with RMSNorm + SwiGLU residual blocks (`2048d`, `3072ff`) yields **`0.9609`** norm return and drops full-library failed clips to **`84 / 129,487`** (`99.935%` clip success).
- **Joint-Context Bayesian Tuner:** Shares context across `441` H100 experiments (multi-horizon `short/mid/long` + `fast1024/full` fidelity + ARD-KRR uncertainty acquisition) to co-tune learning rate, cosine decay horizon, EMA decay, warmup, and architecture width/depth.

## Ongoing: Engine v2 & Cross-Domain Verification

Porting full-learner CUDA-graph replay (policy rollout/grad, critic minibatch loop, capturable `MuonAdam`, pre/post-collect graphs, and sync-free EMA) onto pinned `d78a5e2` alongside compact structured world models—targeting **sub-5-minute** speedruns without changing training mathematics. Summary data: [`results/meta_model_summary.json`](results/meta_model_summary.json).
