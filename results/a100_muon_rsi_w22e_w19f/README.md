# Candidate A100 Muon RSI Results (`w22e` Peak `0.9648` & `w19f` Speedrun `8.476 min`)

> **Scope & H100 Certification Request:** All runs archived here were trained from scratch on **1× NVIDIA A100-SXM4-40GB** across **22 iterative RSI waves (`84` total records = `83` full-library evaluations + `1` documented 40 GB Warp CUDA Graph OOM boundary)** using pinned `Uni-SuperMimic` (`d78a5e2bc26ee26c3a94ae10418b7fb9018836ee`), exact `bones_seed_compact.pt` (`129,487` clips, `47,343,979` frames, `compact_tensor_data_sha256 = a5d98eae5332bba74aff74a9fab0726638b33346e829636083e529857cebbf9e`), and `infra_v3_terminal_bin_fix` (`eval_seed=0`; `eval_num_envs=8192` to fit 40 GB VRAM, mathematically identical to `16384`).
>
> Per [RULES.md](../../RULES.md), official leaderboard certification requires single-GPU **H100 SXM 80 GB** timing (`eval_num_envs=16384`). These recipes are submitted as **reproducible candidates for H100 certification**—and are kept cleanly separate from the certified H100 table in the root [README.md](../../README.md). **No raw BONES-SEED clip names, internal IPs, or host paths are included anywhere in this directory.**

---

## 1. Flagship Candidate Summary (1× A100-40GB, All 129,487 Clips)

### Peak Frontier Track (`> 0.964` across 6 runs & multiple seeds; `7/7` beats H100 `#1` `0.9609`)

| Candidate | Architecture & Recipe | Seed | Iters | A100 Wall Time | `norm_return` ↑ | `framew` ↑ | `n_failed` ↓ | Quantiles (`p5 / med / >=0.95 / >=0.99`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`w22e_w10e_noise0082_s3400`** *(Peak #1)* | `3-blk 640d + Anat5(256) + 1L QKNorm128 + 2-blk WM2048 + SwiCritic512`, `noise=0.082, pi_ema=0.9885` | `1` | 3,400 | **73.80 min** (`4428.2s`) | **`0.964788`** | `0.967275` | **`144`** (`0.111%`) | `0.8817 / 0.9805 / 100,782 / 36,634` |
| **`w22c_w10e_noise0068_seed2_s3350`** *(Framew & `>=0.99` #1)* | Same `w10e` arch, `noise=0.068, pi_ema=0.988` | `2` | 3,350 | **72.52 min** (`4350.9s`) | `0.964694` | **`0.967359`** | `153` (`0.118%`) | `0.8824 / 0.9805 / 100,611 / 36,711` |
| `w21d_w10e_noise0075_s3300` | Same `w10e` arch, `noise=0.075, pi_ema=0.988` | `1` | 3,300 | **71.97 min** (`4318.0s`) | `0.964613` | `0.967031` | `151` (`0.117%`) | `0.8813 / 0.9804 / 100,857 / 35,846` |
| `w22a_w12_critic512_n0075_s3300` | `2-blk 640d + Anat5(224) + 3-blk WM2048 + SwiCritic512`, `noise=0.075` | `1` | 3,300 | 82.01 min (`4920.8s`) | `0.964432` | `0.967149` | `148` (`0.114%`) | `0.8804 / 0.9801 / 100,782 / 35,988` |
| *Reference (H100 80 GB)* | `ev0009x13 + RefSkip + SwiGLU WM` | `1` | 16,000 | 164.91 min (H100) | `0.9609` | `0.9600` | `84` | *(16k long-horizon retains lowest absolute fails)* |

### Speedrun Track (`norm_return > 0.9363` across all 129,487 clips)

| Candidate | Architecture & Recipe | Seed | Iters | A100 Wall Time ↓ | `norm_return` | `framew` | `n_failed` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`w19f_speedrun_wmb8_ce4_s695`** *(Fastest A100)* | `2-blk 640d + Anat5(192)` (`14` pi Muon), `wm_batches=8, critic_epochs=4, lr=0.00210, wm_only=34, pi_ema=0.971, decay=835, noise=0.10` | `1` | 695 | **`8.476 min`** (`508.54s`) | **`0.937093`** | `0.939960` | `311` |
| **`w17_speedrun_z64_s684`** *(High-Margin A100)* | Same `z64` arch, `wm_batches=10, critic_epochs=5, lr=0.00208, wm_only=31, decay=820, noise=0.10` | `1` | 684 | `8.715 min` (`522.90s`) | **`0.938743`** | `0.941643` | `373` |
| *Reference (H100 80 GB)* | `CFG07 + Engine v2` / `CFG07 + Muon` | `1` | 1,325 | `9.09m` / `9.72m` (H100) | `0.9380` / `0.9383` | — | `4/1024` / `657` |

---

## 2. Key Architectural & Optimization Findings (Waves 1–22)

1. **`SwiGLUResCritic(512)` + `MuonAdam` + Low Action Noise (`0.068–0.082`) Synergy:** Upgrading the scalar critic to a 2-block `SwiGLUResCritic(512, ff=1024)` trained with `MuonAdam` (`opt_v`) stabilizes late-stage `v_loss` and long-tail survival (`>=0.95 > 100,600`), while lowering `algo.action_noise` from `0.10` to `0.068–0.082` restores ultra-high-precision tracking (`>=0.99 > 36,600`). Across 7 unseen `SwiGLUResCritic + low-noise` runs, **7/7 exceed H100 `#1` (`0.9609`) and 6/7 exceed `0.964`** (two-sample MWU `p = 0.0051` vs plain-MLP low-noise runs).
2. **Capacity Allocation (`3-blk Policy + 2-blk WM` vs `2-blk Policy + 3-blk WM`):** `w10e` (`3-blk 640d + Anat5(256) + 1L QKNorm128 + 2-blk WM2048 + SwiCritic512`) strictly Pareto-dominates `w12` (`2-blk Policy + 3-blk WM2048`) in clip return (`0.9648` vs `0.9644`), frame-weighted return (`0.9674` vs `0.9671`), wall time (`72.5–73.8 min` vs `80.9–82.0 min`), and VRAM (`32.26 GB` vs `33.66 GB`).
3. **Horizon-Dependent Exploration Noise Inversion:** Short-horizon speedruns (`< 700` iters) **require `action_noise=0.10`** for rapid early exploration (`w22g` at `noise=0.072` misses `0.9363` at `0.9346`), whereas long-horizon `3,300–3,400`-iter frontier runs benefit strongly from `0.068–0.082`.
4. **Inner Sub-Step Compression (`wmb=8, ce=4`) Preserves Outer RL Horizon:** Keeping `695` outer RL iterations (above the empirical `< 684` failure cliff) while reducing `wm_batches` (`10 → 8`) and `critic_epochs` (`5 → 4`) breaks `< 8.5 min` on a single A100 (`508.54s`), whereas over-compressing to `(7, 3)` (`w19g`) or cutting below `695` (`w20d/w20e/w22b`) misses `0.9363`.

---

## 3. Portable Files & H100 Reproduction Guide

- [`policy_export.py`](policy_export.py) — byte-exact self-contained PyTorch policy export (`SHA-256: a29c8d987fb394ae...`) implementing `QKNormJointAttention`, `JointContextEncoder`, `SwiGLUResBlock`, `Anat5FusedHead`, and `TokenPolicy`.
- [`cfg_live.py`](cfg_live.py) — byte-exact Muon live learner adapter (`SHA-256: 8fe2875b795c02fa...`).
- [`hooks.py`](hooks.py) — runtime hooks supporting structured `SwiGLURes` World Model + `SwiGLURes` Critic with `MuonAdam` on `opt_pi`, `opt_wm`, and `opt_v`.
- [`recipes/`](recipes/) — exact `candidate_spec.json` + `recipe.json` pairs for `w22e_peak_s3400`, `w22c_peak_seed2_s3350`, `w19f_speedrun_s695`, and `w17_speedrun_s684`.
- [`outcome_summary.json`](outcome_summary.json) — complete sanitized 22-wave (`84`-record) A100 ledger + checkpoint SHA-256 receipts.
- [`verify_candidates.py`](verify_candidates.py) — standalone CPU verification script (`python3 results/a100_muon_rsi_w22e_w19f/verify_candidates.py`).

### Running on 1× H100 80 GB
Copy `policy_export.py`, `cfg_live.py`, and `hooks.py` into `train/runtime/`, copy your target `recipes/<candidate>/{candidate_spec.json,recipe.json}` into `train/`, and launch the standard `train/pipeline.py` (using default `eval_num_envs=16384` per `RULES.md`). No changes to `Uni-SuperMimic` (`d78a5e2`) or `train/engine/` are required.
