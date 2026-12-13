# Candidate A100 Muon RSI Results — `HL-Gauss` v3 (`0.9696 / framew 0.9723 / fail 132` & First `<8m` A100 `7.954 min`)

> **Scope & H100 Certification Request:** All runs archived here were trained from scratch on **1× NVIDIA A100-SXM4-40GB** across **40 iterative RSI waves (`122` total records = `119` full-library evaluations + `2` documented 40 GB Warp CUDA Graph OOM boundaries + `1` `sim2sim` `wm1536` contract boundary)** using pinned `Uni-SuperMimic` (`d78a5e2bc26ee26c3a94ae10418b7fb9018836ee`), exact `bones_seed_compact.pt` (`129,487` clips, `47,343,979` frames, `compact_tensor_data_sha256 = a5d98eae5332bba74aff74a9fab0726638b33346e829636083e529857cebbf9e`), and `infra_v3_terminal_bin_fix` (`eval_seed=0`; `eval_num_envs=8192` to fit 40 GB VRAM, mathematically identical to `16384`).
>
> Per [RULES.md](../../RULES.md), official leaderboard certification requires single-GPU **H100 SXM 80 GB** timing (`eval_num_envs=16384`). These recipes are submitted as **reproducible candidates for H100 certification**—kept cleanly separate from the certified H100 table in the root [README.md](../../README.md). **No raw BONES-SEED clip names, internal IPs, or host paths are included anywhere in this directory.**

---

## 1. Latest Flagship Candidates — `HL-Gauss` v3 Upgrade (`hl_gauss_upgrade/`, Waves 23–40)

### Peak Frontier Track (`0.9696` Raw / `0.9723` Frame-Weighted / `99.90%` Clip Pass Rate on Single A100-40GB)

| Candidate | Architecture & Recipe | Seed | Iters | A100 Wall Time | `norm_return` ↑ | `framew` ↑ | `n_failed` ↓ | Quantiles (`p5 / med / >=0.95 / >=0.99`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`w36c_w10e_hl151r10_aux4_n0074_ema992_s6000`** *(Global #1)* | `w10e` + **`151-bin HL-Gauss [-10,+10]` `SwiCritic512` + `K=4` AuxChunk**, `noise=0.074, pi_ema=0.992` | `1` | 6,000 | **132.28 min** (`7936.6s`) | **`0.969596`** | **`0.972332`** | **`132`** (`0.102%`) | **`0.8969 / 0.9837 / 105,902 / 43,223`** |
| **`w35c_w10e_hl181r10_aux4_n0065_ema991_s5200`** *(#2, 181-bin)* | `w10e` + **`181-bin HL-Gauss [-10,+10]` `SwiCritic512` + `K=4` AuxChunk**, `noise=0.065, pi_ema=0.991` | `1` | 5,200 | **114.44 min** (`6866.6s`) | **`0.968305`** | **`0.971165`** | **`140`** (`0.108%`) | `0.8933 / 0.9829 / 103,932 / 42,630` |
| **`w34b_w10e_critic768b3_hl151r85_aux4_n0078_ema990_s4200`** *(#3, Critic Scaling)* | `w10e` + **`SwiCritic 768×3` (`v_muon=10.62M`) + `151-bin HL-Gauss [-8.5,+8.5]` + `K=4` AuxChunk**, `noise=0.078` | `1` | 4,200 | **113.39 min** (`6803.5s`) | **`0.968193`** | **`0.970993`** | `151` (`0.117%`) | `0.8915 / 0.9830 / 104,159 / 42,534` |
| `w33c_w10e_hl121_aux4_n0078_ema991_s5000` *(v2 #1)* | `w10e` + `121-bin HL-Gauss [-10,+10]` + `K=4` AuxChunk, `noise=0.078, pi_ema=0.991` | `1` | 5,000 | 109.62 min (`6577.1s`) | `0.967599` | `0.970143` | `143` (`0.110%`) | `0.8934 / 0.9824 / 103,755 / 37,671` |
| `w32c_w10e_hl151r10_aux4_n0070_ema990_s4400` | `w10e` + `151-bin HL-Gauss [-10,+10]` + `K=4` AuxChunk, `noise=0.070, pi_ema=0.990` | `1` | 4,400 | 97.55 min (`5853.1s`) | `0.967360` | `0.969946` | `153` (`0.118%`) | `0.8902 / 0.9823 / 103,442 / 40,138` |
| **3-Seed Certified `HL121 + Aux4` (`3,400` iters)** | `w25b (s1)` / `w28b (s2)` / `w29b (s3)` | `1, 2, 3` | 3,400 | `74.9–75.8m` | **`0.965578 ± 0.000028`** | `0.9682–0.9684` | `154–166` | *(3-seed range = `0.000054`!)* |
| *Previous v1 MSE #1 (`w22e`)* | `w10e` + MSE `SwiCritic512`, `noise=0.082` | `1` | 3,400 | 73.80 min | `0.964788` | `0.967275` | `144` | `0.8817 / 0.9805 / 100,782 / 36,634` |
| *Reference (H100 80 GB)* | `fast1024` / `ev0009x13 + RefSkip + SwiGLU WM` | `1` | 16,000 | 164.91 min (H100) | `0.9626` / `0.9609` | `—` / `0.9600` | `—` / `84` | *(16k long-horizon retains lowest absolute fails)* |

### Speedrun Track (`norm_return > 0.9363` across all 129,487 clips — First Single-A100 `< 8.00 min` PASS!)

| Candidate | Architecture & Recipe | Seed | Iters | A100 Wall Time ↓ | `norm_return` | `framew` | `n_failed` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **`w39a_speedrun_hl81r10_wmb9_s650`** *(Global #1, First `<8m` A100!)* | `z64` + **compiled `81-bin HL-Gauss [-10,+10]` MLP Critic**, `wm_batches=9, critic_epochs=4, critic_minibatches=4, lr=0.00232, wm_only=27` | `1` | **650** | **`7.954 min`** (`477.27s`) | **`0.937194`** (`+0.000894`) | **`0.940491`** | `340` |
| **`w27a_speedrun_hlgauss81c_wmb8_ce4_s654`** *(v2 #1)* | `z64` + compiled `81-bin HL-Gauss` MLP Critic, `wm_batches=8, critic_epochs=4, lr=0.00220, wm_only=34` | `1` | 654 | `8.030 min` (`481.82s`) | `0.936528` | `0.939719` | `371` |
| **`w26a_speedrun_hlgauss81c_wmb8_ce4_s674`** *(Best Speed/Margin/Fail)* | Same compiled `81-bin HL-Gauss`, `lr=0.00216, noise=0.10` | `1` | 674 | `8.183 min` (`490.96s`) | **`0.938838`** | **`0.941951`** | **`286`** |
| *Previous v1 MSE #1 (`w19f`)* | `z64` + MSE Critic, `wm_batches=8, critic_epochs=4, noise=0.10` | `1` | 695 | `8.476 min` (`508.54s`) | `0.937093` | `0.939960` | `311` |
| *Reference (H100 80 GB)* | `CFG07 + Engine v2` / `CFG07 + Muon` | `1` | 1,325 | `9.09m` / `9.72m` (H100) | `0.9380` / `0.9383` | — | `4/1024` / `657` |

---

## 2. Key Scientific & Architectural Findings (Waves 1–40, 122 Records)

1. **`HL-Gauss` Distributional Categorical Critic Unlocks Monotonic Long-Horizon Scaling (Keeping Actor Continuous):** Replacing scalar MSE value regression with `HL-Gauss` (`81/121/151/181` bins over `[-10, +10]`, cross-entropy loss, expectation readout) produces a clean phase transition on **both** tracks:
   - **Peak Variance Collapse & Unbroken Scaling to `6,000` Iters (`0.969596`):** Eliminates MSE's post-`3,200`-iter `v_loss` drift (`3-seed` `HL121 + Aux4` at `3,400` iters = **`0.965578 ± 0.000028`**) and scales monotonically at fixed `32.75 GiB` VRAM: `3,400` (`0.9656`) → `3,800` (`0.9664`) → `4,200` (`0.9668`) → `4,400` (`0.9674`) → `5,000` (`0.9676`, `fail=143`) → `5,200` (`w35c`, `0.968305`, `fw=0.971165`, `fail=140`) → **`6,000` (`w36c`, `0.969596`, `fw=0.972332`, `fail=132`, `>=0.95=105,902`, `>=0.99=43,223`)** — **`+0.870 pp` above H100 `#1` (`0.9609` @ `16k`) in `37.5%` of the iterations!**
   - **Critic Capacity Scaling (`SwiCritic 768×3`, `w34b`):** Scaling the `HL-Gauss` Critic from `512×2` (`3.15M` Muon params) to **`768×3` (`10.62M` Muon params)** at only `4,200` iters achieves **`0.968193 / fw 0.970993 / >=0.99 = 42,534`** (`32.94 GiB`), matching `5,200`-iter `512×2` (`w35c`) in **`1,000` fewer iterations** (`+0.00137` over matched `4,200`-iter `w29c`).
2. **First Single-A100 `< 8.00 min` Speedrun (`w39a`: `7.954 min / 477.27s`) & Exact Pareto Cliff:** Raising `wm_batches` from `8 → 9` while trimming `wm_only_iters` (`34 → 27`) and `lr_decay_iters` (`780 → 715`) breaks the 8-minute barrier on A100-40GB at `650` iters (**`477.27s`**, **`68.1s` faster than H100 `9.09m`**) with **`+0.000894` safety margin** (`0.937194`, `340` fails). Neighboring runs (`w36a` `628` iters `0.9354`, `w40a` `640` iters `0.9349`, `w38a` `wmb=8 / 647` iters `0.9355`) cleanly map the sharp `< 650`-iter feasibility cliff, while `w37a` (`algo.wm_hidden=1536`, `eval_failed`) documents the `sim2sim` `wm_hidden=[2048,2048,2048]` contract boundary.
3. **Auxiliary Multi-Step Action-Chunk Head (`K=4`, Zero Inference Overhead) & Exploration Noise Inversion:** Predicting `K-1=3` future residual actions during imagination (`aux_chunk_weight=0.08`, step-0 execution only) preserves the exact upstream policy interface while cutting failures; short `<700`-iter speedruns require `action_noise=0.10`, whereas `3,400–6,000`-iter Peak runs excel at `0.065–0.078` with `pi_ema=0.990–0.992`.

---

## 3. Portable Files & H100 Reproduction Guide

- **`hl_gauss_upgrade/` (Recommended v3 `HL-Gauss` + `AuxChunk4` + `SwiCritic` Scaling — ZERO code changes needed across `w36c / w35c / w34b / w39a`!):**
  - [`hl_gauss_upgrade/policy_export.py`](hl_gauss_upgrade/policy_export.py) (`SHA-256: 24bba6595d629c5c...`) & [`hl_gauss_upgrade/cfg_live.py`](hl_gauss_upgrade/cfg_live.py) (`SHA-256: f1b1fe5f152e602f...`)
  - [`hl_gauss_upgrade/hooks_peak_hlgauss.py`](hl_gauss_upgrade/hooks_peak_hlgauss.py) (`SHA-256: e02a30585b77bb7c...`, dynamically builds `SwiGLUResCritic` from `candidate_spec.json` for `w36c / w35c / w34b / w33c / w32c`)
  - [`hl_gauss_upgrade/hooks_speedrun_hlgauss.py`](hl_gauss_upgrade/hooks_speedrun_hlgauss.py) (`SHA-256: 06066fd7e347e9dc...`, compiled `81-bin HL-Gauss` MLP Critic for `w39a / w27a / w26a`)
  - [`hl_gauss_upgrade/recipes/`](hl_gauss_upgrade/recipes/) — **8 `HL-Gauss` recipes**: **`w36c_peak_hl151_aux4_s6000`**, **`w35c_peak_hl181_aux4_s5200`**, **`w34b_peak_critic768b3_hl151_aux4_s4200`**, **`w39a_speedrun_hl81r10_wmb9_s650`**, plus prior `w33c`, `w32c`, `w27a`, `w26a`.
- **Original v1 MSE Archive (Preserved Byte-Exact):** `policy_export.py`, `cfg_live.py`, `hooks.py`, `recipes/{w22e,w22c,w19f,w17}*`.
- **Full Sanitized Ledger & Verification:** [`outcome_summary.json`](outcome_summary.json) (`40` waves, `122` records) & [`verify_candidates.py`](verify_candidates.py) (`python3 -B results/a100_muon_rsi_w22e_w19f/verify_candidates.py` verifies all **12** candidate recipes on CPU).

### Running on 1× H100 80 GB
For **`w36c`** (Peak #1, `0.9696`), **`w35c`** (`181-bin`), or **`w34b`** (`SwiCritic 768×3`), copy `hl_gauss_upgrade/{policy_export.py,cfg_live.py}` and `hooks_peak_hlgauss.py` (as `hooks.py`) into `train/runtime/`, copy the target `candidate_spec.json` + `recipe.json` into `train/`, and run `train/pipeline.py` with default `eval_num_envs=16384`. For **`w39a`** (Speedrun #1, `7.954m` on A100; projected ~`5.0–5.5m` on H100!), use `hooks_speedrun_hlgauss.py` as `train/runtime/hooks.py`. No changes to `Uni-SuperMimic` (`d78a5e2`) or `train/engine/` are required.
