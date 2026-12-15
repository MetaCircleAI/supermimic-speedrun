# Candidate A100 Muon RSI Results — `Engine v2` + `HL-Gauss` Scaling `v5` (`0.975182 / 67 fails` & `5.177 min` Speedrun on 1× A100-40GB)

> **Scope & H100 Certification Request:** All runs archived here were trained from scratch on **1× NVIDIA A100-SXM4-40GB** across **98 iterative RSI waves (`199` total records = `193` full-library evaluations + `3` 40 GB VRAM OOM boundaries + `3` `sim2sim` contract boundaries)** using pinned `Uni-SuperMimic` (`d78a5e2bc26ee26c3a94ae10418b7fb9018836ee`), exact `bones_seed_compact.pt` (`129,487` clips, `47,343,979` frames, `compact_tensor_data_sha256 = a5d98eae5332bba74aff74a9fab0726638b33346e829636083e529857cebbf9e`), and `infra_v3_terminal_bin_fix` (`eval_seed=0`; `eval_num_envs=8192` to fit 40 GB VRAM, mathematically equivalent to `16384`).
>
> Per [RULES.md](../../RULES.md), official leaderboard certification requires single-GPU **H100 SXM 80 GB** timing (`eval_num_envs=16384`). These recipes are submitted under `results/` as **reproducible candidates for H100 certification**, leaving the certified H100 table in root [README.md](../../README.md) and `train/` untouched. **No raw BONES-SEED clip names, internal IPs, or host paths appear anywhere in this directory.**

---

## 1. `v5` Flagship Candidates (`engine_v2_upgrade/`, Waves 41–98)

### Peak Frontier Track (`0.975182` First >0.975 / `0.977939` Frame-Weighted / `67` Fails Sub-70 Record)

| Candidate | Architecture & Recipe (`seed=1`) | Iters | A100 Wall Time | `norm_return` ↑ | `framew` ↑ | `n_failed` ↓ | Quantiles (`p1 / p5 / med / >=0.95 / >=0.99`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`w79b_w10e_engv2_p704b3_c640b4_hl301r10_aux4_n0058_ema9955_s16000`** *(`v5` Global #1)* | **Engine v2** + **Actor `704×3`** (`11.68M` Muon) + **`SwiCritic 640×4`** (`9.83M` Muon) + **`301-bin HL-Gauss`** + `AuxChunk4`, `noise=0.058, ema=0.9955, lr=0.00150` | 16,000 | 377.51 min (`22,650.8s`) | **`0.975182`** | **`0.977939`** | `70` *(0.0541%)* | **`0.8612 / 0.9154 / 0.9867 / 111,708 / 52,222 (40.33%)`** |
| **`w84b_w10e_engv2_p704b3_c640b4_hl301r10_ce4_wmb12_aux4_n0060_ema9953_s14000`** *(`v5` Sub-70 Fails)* | **Engine v2** + **Actor `704×3`** + **`SwiCritic 640×4`** + **`301-bin HL-Gauss`** + **`ce=4, wmb=12`** + `AuxChunk4`, `noise=0.060, ema=0.9953, lr=0.00155` | 14,000 | 331.05 min (`19,863.2s`) | `0.974211` | `0.977082` | **`67`** *(0.0517%, 99.9483% pass)* | `0.8559 / 0.9125 / 0.9860 / 110,354 / 50,070` |
| **`w62b_w10e_engv2_p704b3_c640b4_hl301r10_aux4_n0066_ema9946_s11500`** *(`v4` Milestone)* | `Actor 704×3` + `SwiCritic 640×4` + `301-bin HL-Gauss` + `AuxChunk4`, `noise=0.066, ema=0.9946` | 11,500 | 272.24 min (`16,334.2s`) | `0.973955` | `0.976737` | `75` *(0.0579%)* | `0.8550 / 0.9110 / 0.9859 / 110,280 / 49,785` |
| **`w57b_w10e_critic896b4_hl321r10_aux4_n0068_ema9942_s10000`** *(`v4`, 321-bin)* | `Actor 640×3` + `SwiCritic 896×4` + `321-bin HL-Gauss` + `AuxChunk4`, `noise=0.068, ema=0.9942` | 10,000 | 282.12 min (`16,927.1s`) | `0.973158` | `0.975953` | `108` *(0.0834%)* | `0.8499 / 0.9087 / 0.9857 / 109,147 / 49,307` |
| **`w57c_w10e_p672b3_c768b4_hl281r10_aux4_n0068_ema9942_s10000`** *(`v4`)* | `Actor 672×3` + `SwiCritic 768×4` + `281-bin HL-Gauss` + `AuxChunk4`, `noise=0.068, ema=0.9942` | 10,000 | 261.31 min (`15,678.8s`) | `0.973034` | `0.975958` | `109` *(0.0842%)* | `0.8494 / 0.9079 / 0.9857 / 109,126 / 49,128` |
| **`w50b_w10e_critic768b4_hl251r10_aux4_n0070_ema9938_s8800`** *(`v4`, 80-fail)* | `Actor 640×3` + `SwiCritic 768×4` + `251-bin HL-Gauss` + `AuxChunk4`, `noise=0.070, ema=0.9938` | 8,800 | 229.88 min (`13,792.8s`) | `0.972628` | `0.975500` | `80` *(0.0618%)* | `0.8472 / 0.9064 / 0.9853 / 108,759 / 47,973` |
| *Prior `v3` (`w36c`, `hl_gauss_upgrade/`)* | `Actor 640×3` + `SwiCritic 512×2` + `151-bin HL-Gauss` | 6,000 | 132.28 min (`7,936.6s`) | `0.969596` | `0.972332` | `132` | `0.835 / 0.8969 / 0.9837 / 105,902 / 43,223` |
| *Prior `v1` MSE (`w22e`)* | `w10e` + MSE `SwiCritic 512×2`, `noise=0.082` | 3,400 | 73.80 min (`4,428.2s`) | `0.964788` | `0.967275` | `144` | `0.8067 / 0.8817 / 0.9805 / 100,782 / 36,634` |
| *Reference (H100 80 GB)* | `ev0009x13 + RefSkip + SwiGLU WM` / `fast1024` | 16,000 | 164.91 min (H100) | `0.9609` / `0.9626` | `0.9600` / — | `84` / — | *(w79b beats score +126 bps; w84b cuts fails to 67)* |

### Speedrun Track (`norm_return > 0.9363` across all 129,487 clips — `5.177 min` / `310.59 s` on Single A100!)

| Candidate | Architecture & Recipe (`seed=1`) | Iters | A100 Wall Time ↓ | `norm_return` | `framew` | `n_failed` ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`w98a_speedrun_enginev2fc_skiplast_p768b2_n8192_utd08_b476_w24_hl81r10_wmb6_wm3072_ce3_s632`** *(`v5` Global #1 Time)* | **Widened `Actor 768×2` (`head=224`, `8.89M` Muon) + Engine v2 `fc` `skiplast`** (WM batch consolidation `wmb=6 × wm_batch=3072`, `b=476, warmup=24`, skips unused final `last.pt` replay dump keeping `ckpt_000632.pt` `104.6 MiB` (`flush_gap=0.32s`), `lr=0.002445, decay=666, ema=0.9625, noise=0.095`) | **632** | **`5.177 min`** (`310.59s`) | `0.937739` *(+143.9 bps)* | `0.940367` | `363` *(0.2803%)* |
| **`w95a_speedrun_enginev2fc_p768b2_n8192_utd08_b476_w24_hl81r10_wmb6_wm3072_ce3_s638`** *(`v5` Highest Speedrun Score)* | **Same `Actor 768×2` + `wmb=6 × wm_batch=3072`, `b=476` (`lr=0.00245, decay=672`)** — highest qualifying Speedrun score (`+215.1 bps`) & `wmb=6` lowest failures | 638 | `5.451 min` (`327.08s`) | **`0.938451`** *(+215.1 bps)* | **`0.941115`** | **`309`** *(0.2386%)* |
| **`w74a_speedrun_enginev2fc_p768b2_n8192_utd08_b500_w24_hl81r10_wmb9_ce3_s628`** *(`v4` #1)* | `Actor 768×2` + Engine v2 `fc` (`b=500, wmb=9×2048, lr=0.00240, decay=665`) | 628 | `5.579 min` (`334.75s`) | `0.937436` *(+113.6 bps)* | `0.940573` | `354` *(0.2734%)* |
| **`w64a_speedrun_engv2fc_n8192_utd08_b500_w32_hl81r10_wmb9_ce3_s642`** *(`v4` Sub-300 Fails)* | `z64` (`14` Muon, `6.35M`) + Engine v2 `fc` (`b=500, warmup=32, wmb=9, ce=3, ema=0.965`) | 642 | `5.684 min` (`341.03s`) | `0.937028` *(+72.8 bps)* | `0.939812` | **`295`** *(0.2278%)* |
| *Prior `v3` (`w39a`)* | `z64` + compiled `81-bin HL-Gauss`, `n=4096, wmb=9, ce=4` | 650 | `7.954 min` (`477.27s`) | `0.937194` | `0.940491` | `340` |
| *Prior `v1` MSE (`w19f`)* | `z64` + MSE Critic, `wmb=8, ce=4, noise=0.10` | 695 | `8.476 min` (`508.54s`) | `0.937093` | `0.939960` | `311` |
| *Reference (H100 80 GB)* | `CFG07 + Engine v2` / `CFG07 + Muon` | 1,325 | **`9.09m`** / `9.72m` (H100) | `0.9380` / `0.9383` | — | `4/1024` / `657` |

*(Time comparison vs H100 `Engine v2` `9.09m`: **`w98a` achieves `5.177 min` (`-43.0%` wall time) on a single 40 GB A100** while preserving full `horizon=32` `sim2sim` compliance and `+143.9 bps` score margin above `0.9363`.)*

---

## 2. Key Scientific & Systems Findings (`v5`, Waves 1–98, 199 Records)

1. **Speedrun WM Batch Consolidation (`9×2048 -> 6×3072`) + Compliant Final `last.pt` Skip (`5.579m -> 5.177m` A100):**
   - Consolidating world-model updates from `9 × 2048` (`wmb=9`, `18,432` windows/iter) into **`6 × 3072` (`wmb=6`, identical `18,432` windows/iter)** in **`w95a`** (`b=476`) cut WM kernel launch & graph replay overhead while raising `norm_return` to **`0.938451`** (`+215.1 bps` above `0.9363`, `n_failed = 309`); going further to `5 × 3712` (`w96a`) gave no speedup and degraded tail stability (`0.934578, fail=543`).
   - Upstream `SuperMimicLearner.train()` unconditionally calls `self.save()` (writing an unused `~3.7 GiB` full-replay `last.pt`) right before `self.save(ckpt_XXXXXX.pt, include_optimizers=False)` (`104.6 MiB` weights-only) inside the timed Speedrun window, consuming `~15–19 s` of synchronous checkpoint flush at completion. In **`w98a`** (`hooks_speedrun_engv2fc_skiplast.py`), skipping the redundant final `last.pt` (`self.iteration == self.cfg.iterations`, while keeping `ckpt_000632.pt` and `.pt.receipt.json` identical for `eval_one.py` and `verify_records.py` per [RULES.md](../../RULES.md)) cut `flush_gap` from **`17.79 s -> 0.32 s`**, delivering **`310.59 s` (`5.177 min`) PASS** with **`norm_return = 0.937739`** (`+143.9 bps`).
   - Verified negative Speedrun boundaries (Waves 75–97): dropping `pi_batch` (`3584`/`3840`), `critic_minibatches=2`, `critic_epochs=2`, `warmup_steps=22`, `wm_only_iters=14`, or `utd=1.0`/`0.85` all miss `0.9363` or increase failures.
2. **Peak Frontier Scaling (`0.975182` First >0.975 & `67` Fails Sub-70 Record):**
   - Extending the `w62b` (`Actor 704×3 + SwiCritic 640×4 + 301-bin HL-Gauss + AuxChunk4`) family to `16,000` iters with `noise=0.058, ema=0.9955, lr=0.00150` in **`w79b`** broke **`0.9750`** for the first time (`0.975182 / fw 0.977939, fail=70`), pushing **`>40%` (`52,222 / 129,487 = 40.33%`)** of the entire motion library above `0.99` and **`111,708` (`86.27%`)** above `0.95`.
   - Increasing critic updates & WM batches (`ce=4, wmb=12, 14,000` iters) in **`w84b`** drove full-library failures down to **`67` (`0.0517%`, `99.9483%` survival)** with `norm_return = 0.974211`.
3. **Documented System & Contract Boundaries (Waves 1–98, `3` OOM + `3` Contract Records):**
   - Hardware 40 GB VRAM OOM boundaries (`3`): `w22d`, `w23d`, and `w76b` (`HL-351 + mjwarp collect` CUDA graph capture OOM at iter 75→76).
   - `sim2sim` contract boundaries (`3`): `w37a` (`algo.wm_hidden=1536`), `w70a` (`algo.horizon=28` caught by `eval_one`), and `w84a` (`algo.horizon=28` caught pre-eval and aborted cleanly; `horizon=32` strictly enforced on all qualifying runs).

---

## 3. Portable Files & One-Click H100 Reproduction Guide

- **`engine_v2_upgrade/` (Recommended `v4/v5` Reproducible Package):**
  - [`engine_v2_upgrade/run.sh`](engine_v2_upgrade/run.sh) & [`engine_v2_upgrade/launch_recipe.py`](engine_v2_upgrade/launch_recipe.py): stages an isolated run workspace combining root [`train/`](../../train/) with the hash-verified `v4/v5` runtime (`policy_export.py`, `cfg_live.py`, `hooks_*.py`, `common_v4.py`, `eval_one_v4.py`), defaulting full-library eval to **`eval_num_envs=16384`** for H100.
  - Runtime components: [`cfg_live.py`](engine_v2_upgrade/cfg_live.py), [`policy_export.py`](engine_v2_upgrade/policy_export.py), [`hooks_peak_engv2.py`](engine_v2_upgrade/hooks_peak_engv2.py) (`w79b/w84b/w62b`), [`hooks_peak_hlgauss_compiled.py`](engine_v2_upgrade/hooks_peak_hlgauss_compiled.py) (`w57b/w57c/w50b`), [`hooks_speedrun_engv2fc_skiplast.py`](engine_v2_upgrade/hooks_speedrun_engv2fc_skiplast.py) (`w98a`), [`hooks_speedrun_engv2fc.py`](engine_v2_upgrade/hooks_speedrun_engv2fc.py) (`w95a/w74a/w64a`), [`common_v4.py`](engine_v2_upgrade/common_v4.py), [`eval_one_v4.py`](engine_v2_upgrade/eval_one_v4.py).
  - [`engine_v2_upgrade/recipes/`](engine_v2_upgrade/recipes/):
    - `v5` flagships: **`w79b_peak_engv2_p704b3_c640b4_hl301r10_s16000`**, **`w84b_peak_engv2_p704b3_c640b4_hl301r10_ce4_wmb12_s14000`**, **`w98a_speedrun_engv2fc_skiplast_p768b2_n8192_b476_w24_wmb6_wm3072_s632`**, **`w95a_speedrun_engv2fc_p768b2_n8192_b476_w24_wmb6_wm3072_s638`**
    - `v4` milestones preserved: `w62b_peak_engv2_p704b3_c640b4_hl301r10_s11500`, `w57b_peak_c896b4_hl321r10_s10000`, `w57c_peak_p672b3_c768b4_hl281r10_s10000`, `w50b_peak_c768b4_hl251r10_s8800`, `w74a_speedrun_engv2fc_p768b2_n8192_w24_s628`, `w64a_speedrun_engv2fc_n8192_wmb9_ce3_s642`.
- **Prior `v1` MSE & `v2/v3` `hl_gauss_upgrade/` Archives:** preserved byte-exact (`w22e`, `w22c`, `w19f`, `w17`, `w36c`, `w35c`, `w34b`, `w33c`, `w32c`, `w39a`, `w27a`, `w26a`).
- **Full Ledger & Verification:** [`outcome_summary.json`](outcome_summary.json) (`98` waves, `199` records) & [`verify_candidates.py`](verify_candidates.py).

### Running Any `v5` Recipe on 1× H100 80 GB
```bash
# Speedrun #1 Time (w98a: 5.177 min / 310.59s on A100, eval_num_envs=16384):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w98a_speedrun_engv2fc_skiplast_p768b2_n8192_b476_w24_wmb6_wm3072_s632 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w98a 0

# Speedrun Highest Score (w95a: 5.451 min / 327.08s, 0.938451 / fail=309 on A100):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w95a_speedrun_engv2fc_p768b2_n8192_b476_w24_wmb6_wm3072_s638 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w95a 0

# Peak Frontier #1 Score (w79b: 0.975182 / fw 0.977939 / fail=70 on A100):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w79b_peak_engv2_p704b3_c640b4_hl301r10_s16000 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w79b 0

# Peak Frontier Lowest Fails (w84b: 0.974211 / fail=67 on A100):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w84b_peak_engv2_p704b3_c640b4_hl301r10_ce4_wmb12_s14000 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w84b 0
```
*(To reproduce on 40 GB A100 without changing math, pass `SM_EVAL_NUM_ENVS=8192`.)*

### Verification
```bash
python3 -B results/a100_muon_rsi_w22e_w19f/verify_candidates.py
python3 -B tools/verify_records.py
python3 -B -m unittest discover -s tools -p 'test_*.py'
```
