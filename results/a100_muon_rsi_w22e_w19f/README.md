# Candidate A100 Muon RSI Results — `HL-Gauss` v2 (`0.9676 / framew 0.9701` & `8.030 min`) + v1 (`w22e / w19f`)

> **Scope & H100 Certification Request:** All runs archived here were trained from scratch on **1× NVIDIA A100-SXM4-40GB** across **33 iterative RSI waves (`112` total records = `110` full-library evaluations + `2` documented 40 GB Warp CUDA Graph OOM boundaries)** using pinned `Uni-SuperMimic` (`d78a5e2bc26ee26c3a94ae10418b7fb9018836ee`), exact `bones_seed_compact.pt` (`129,487` clips, `47,343,979` frames, `compact_tensor_data_sha256 = a5d98eae5332bba74aff74a9fab0726638b33346e829636083e529857cebbf9e`), and `infra_v3_terminal_bin_fix` (`eval_seed=0`; `eval_num_envs=8192` to fit 40 GB VRAM, mathematically identical to `16384`).
>
> Per [RULES.md](../../RULES.md), official leaderboard certification requires single-GPU **H100 SXM 80 GB** timing (`eval_num_envs=16384`). These recipes are submitted as **reproducible candidates for H100 certification**—kept cleanly separate from the certified H100 table in the root [README.md](../../README.md). **No raw BONES-SEED clip names, internal IPs, or host paths are included anywhere in this directory.**

---

## 1. Latest Flagship Candidates — `HL-Gauss` v2 Upgrade (`hl_gauss_upgrade/`, Waves 23–33)

### Peak Frontier Track (100% of `HL-Gauss` Peak Runs `> 0.965`; First `framew > 0.970` & `>=0.99 > 40,000`)

| Candidate | Architecture & Recipe | Seed | Iters | A100 Wall Time | `norm_return` ↑ | `framew` ↑ | `n_failed` ↓ | Quantiles (`p5 / med / >=0.95 / >=0.99`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`w33c_w10e_hl121_aux4_n0078_ema991_s5000`** *(Global #1)* | `w10e` + **`121-bin HL-Gauss [-10,+10]` `SwiCritic512` + `K=4` AuxChunk**, `noise=0.078, pi_ema=0.991` | `1` | 5,000 | **109.62 min** (`6577.1s`) | **`0.967599`** | **`0.970143`** | **`143`** (`0.110%`) | `0.8934 / 0.9824 / 103,755 / 37,671` |
| **`w32c_w10e_hl151r10_aux4_n0070_ema990_s4400`** *(#2 & `>=0.99` #1)* | `w10e` + **`151-bin HL-Gauss [-10,+10]` `SwiCritic512` + `K=4` AuxChunk**, `noise=0.070, pi_ema=0.990` | `1` | 4,400 | **97.55 min** (`5853.1s`) | **`0.967360`** | `0.969946` | `153` (`0.118%`) | `0.8902 / 0.9823 / 103,442 / 40,138` |
| `w29c_w10e_hlgauss121_aux4_n0080_ema9895_s4200` | `w10e` + `121-bin HL-Gauss` + `K=4` AuxChunk, `noise=0.080` | `1` | 4,200 | 92.40 min (`5543.8s`) | `0.966819` | `0.969324` | `157` (`0.121%`) | `0.8892 / 0.9820 / 103,142 / 39,089` |
| `w29d_w10e_hlgauss151_n0075_s3800` | `w10e` + `151-bin HL-Gauss`, `noise=0.075` | `1` | 3,800 | 84.27 min (`5056.3s`) | `0.966416` | `0.969048` | `162` (`0.125%`) | `0.8866 / 0.9819 / 102,400 / 39,960` |
| **3-Seed Certified `HL121 + Aux4` (`3,400` iters)** | `w25b (s1)` / `w28b (s2)` / `w29b (s3)` | `1, 2, 3` | 3,400 | `74.9–75.8m` | **`0.965578 ± 0.000028`** | `0.9682–0.9684` | `154–166` | *(3-seed range = `0.000054`!)* |
| *Previous v1 MSE #1 (`w22e`)* | `w10e` + MSE `SwiCritic512`, `noise=0.082` | `1` | 3,400 | 73.80 min | `0.964788` | `0.967275` | `144` | `0.8817 / 0.9805 / 100,782 / 36,634` |
| *Reference (H100 80 GB)* | `ev0009x13 + RefSkip + SwiGLU WM` | `1` | 16,000 | 164.91 min (H100) | `0.9609` | `0.9600` | `84` | *(16k long-horizon retains lowest absolute fails)* |

### Speedrun Track (`norm_return > 0.9363` across all 129,487 clips)

| Candidate | Architecture & Recipe | Seed | Iters | A100 Wall Time ↓ | `norm_return` | `framew` | `n_failed` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`w27a_speedrun_hlgauss81c_wmb8_ce4_s654`** *(Fastest A100)* | `z64` + **compiled `81-bin HL-Gauss` MLP Critic**, `wm_batches=8, critic_epochs=4, lr=0.00220, noise=0.10` | `1` | **654** | **`8.030 min`** (`481.82s`) | **`0.936528`** | `0.939719` | `371` |
| **`w26a_speedrun_hlgauss81c_wmb8_ce4_s674`** *(Best Speed/Margin/Fail)* | Same compiled `81-bin HL-Gauss`, `lr=0.00216, noise=0.10` | `1` | 674 | **`8.183 min`** (`490.96s`) | **`0.938838`** | `0.941951` | **`286`** |
| *Previous v1 MSE #1 (`w19f`)* | `z64` + MSE Critic, `wm_batches=8, critic_epochs=4, noise=0.10` | `1` | 695 | `8.476 min` (`508.54s`) | `0.937093` | `0.939960` | `311` |
| *Reference (H100 80 GB)* | `CFG07 + Engine v2` / `CFG07 + Muon` | `1` | 1,325 | `9.09m` / `9.72m` (H100) | `0.9380` / `0.9383` | — | `4/1024` / `657` |

---

## 2. Key Scientific & Architectural Findings (Waves 1–33, 112 Records)

1. **`HL-Gauss` Distributional Categorical Critic Phase Transition (Keeping Actor Continuous):** Replacing scalar MSE value regression with `HL-Gauss` (Histogram Loss with Gaussian-smoothed targets over `[-10, +10]`, `81/121/151` bins, cross-entropy loss, expectation readout for GAE/imagination) produces a dramatic phase transition on **both** tracks:
   - **Peak Variance Collapse & Monotonic Long-Horizon Scaling:** Eliminates MSE's late-stage `v_loss` drift (`3-seed` `HL121 + Aux4` at `3,400` iters achieves **`0.965578 ± 0.000028`**!) and breaks the post-`3,200`-iter MSE ceiling, scaling monotonically from `3,400` (`0.9656`) → `3,800` (`0.9664`) → `4,200` (`0.9668`) → `4,400` (`0.9674`, `>=0.99 = 40,138`) → **`5,000` (`0.9676`, `framew = 0.970143`, `n_failed = 143`)** at identical **`32.73 GiB`** VRAM.
   - **Speedrun Horizon Compression:** Breaks the MSE `< 684`-iter cliff (`0/8` MSE passes) down to **`654` iters (`8.030 min` on A100, `63.6s` faster than H100 `9.09 min`)** and achieves `0.938838` / `286` fails at `674` iters (`8.183 min`).
2. **Auxiliary Multi-Step Action-Chunk Head (`K=4`, Zero Inference Overhead):** Predicting `K-1=3` future residual actions during imagination (`aux_chunk_weight=0.08`) while executing step `0` only preserves the exact upstream policy interface and improves tail stability (`w24a` `-21` fails vs `w19f`; pairs cleanly with `HL-Gauss` on `w25b / w28b / w29b / w29c / w32c / w33c`).
3. **Horizon-Dependent Exploration Noise Inversion & Capacity Allocation:** Short `<700`-iter speedruns require `action_noise=0.10`, whereas `3,300–5,000`-iter frontier runs excel at `0.068–0.082`; `3-blk Policy + Anat5(256) + 2-blk WM2048 + SwiCritic512` (`w10e`) strictly Pareto-dominates `2-blk Policy + 3-blk WM` (`w12`) in return, wall time, and VRAM.

---

## 3. Portable Files & H100 Reproduction Guide

- **`hl_gauss_upgrade/` (Recommended v2 `HL-Gauss` + `AuxChunk4`):**
  - [`hl_gauss_upgrade/policy_export.py`](hl_gauss_upgrade/policy_export.py) (`SHA-256: 24bba6595d629c5c...`) & [`hl_gauss_upgrade/cfg_live.py`](hl_gauss_upgrade/cfg_live.py) (`SHA-256: f1b1fe5f152e602f...`)
  - [`hl_gauss_upgrade/hooks_peak_hlgauss.py`](hl_gauss_upgrade/hooks_peak_hlgauss.py) (`SwiGLUResCritic + HL-Gauss + compiled AuxChunk4`, for `w33c / w32c`)
  - [`hl_gauss_upgrade/hooks_speedrun_hlgauss.py`](hl_gauss_upgrade/hooks_speedrun_hlgauss.py) (`compiled 81-bin HL-Gauss MLP Critic`, for `w27a / w26a`)
  - [`hl_gauss_upgrade/recipes/`](hl_gauss_upgrade/recipes/) — `w33c_peak_hl121_aux4_s5000`, `w32c_peak_hl151_aux4_s4400`, `w27a_speedrun_hl81_s654`, `w26a_speedrun_hl81_s674`.
- **Original v1 MSE Archive (Preserved Byte-Exact):** `policy_export.py`, `cfg_live.py`, `hooks.py`, `recipes/{w22e,w22c,w19f,w17}*`.
- **Full Sanitized Ledger & Verification:** [`outcome_summary.json`](outcome_summary.json) (`33` waves, `112` records) & [`verify_candidates.py`](verify_candidates.py) (`python3 -B results/a100_muon_rsi_w22e_w19f/verify_candidates.py` verifies all 8 candidate recipes on CPU).

### Running on 1× H100 80 GB
For `w33c` / `w32c` (Peak), copy `hl_gauss_upgrade/{policy_export.py,cfg_live.py}` and `hooks_peak_hlgauss.py` (as `hooks.py`) into `train/runtime/`, copy the target `candidate_spec.json` + `recipe.json` into `train/`, and run `train/pipeline.py` with default `eval_num_envs=16384`. For `w27a` / `w26a` (Speedrun), use `hooks_speedrun_hlgauss.py` as `train/runtime/hooks.py`. No changes to `Uni-SuperMimic` (`d78a5e2`) or `train/engine/` are required.
