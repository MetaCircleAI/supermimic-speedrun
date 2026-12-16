# A100 Muon RSI Crown-Jewel Candidates (`w131a` 4.202m / `w110a` +19.74 bps / `w119b` 0.976543 Peak)

> **Scope & H100 Certification Request:** This directory packages **only our 3 strongest A100-verified candidates** for official **1× H100 SXM 80 GB** certification, leaving root [README.md](../../README.md) and [`train/`](../../train/) untouched. All runs were trained from scratch (`algo.seed=1, env.seed=1`) on **1× NVIDIA A100-SXM4-40GB** using pinned `Uni-SuperMimic` (`d78a5e2bc26ee26c3a94ae10418b7fb9018836ee`), exact `bones_seed_compact.pt` (`129,487` clips, `47,343,979` frames, `compact_tensor_data_sha256 = a5d98eae5332bba74aff74a9fab0726638b33346e829636083e529857cebbf9e`), strict `sim2sim` contract (`algo.horizon = 32`, `algo.wm_hidden = [2048, 2048, 2048]`), and `infra_v3_terminal_bin_fix` full-library evaluation (`eval_seed=0`; `eval_num_envs=8192` on 40 GB A100, defaulting to `16384` in the H100 launcher). **Zero raw BONES-SEED clip names, internal IPs, or host paths appear anywhere in this package.**

---

## 1. The 3 Crown-Jewel Candidates

| Role & Candidate | Architecture & Key Recipe (`seed=1`) | Iters | A100 Wall Time | `norm_return` ↑ | `framew` ↑ | `n_failed` ↓ | Quantiles (`p0.2 / p5 / med / >=0.95 / >=0.99`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Speedrun #1 (`w131a`)**<br>`w131a_speedrun_enginev2fc_cgcollect_wm7ovl45_ac_bsync_skiplast_gcthr_p768b2_wm2048x3_n10240_utd10_b381_w19_hl81r10_wmb7_wm3072_ce3_s612` | Actor `768×2` (`head=224`, `8.89M` Muon) + MLP Critic `512×256×128` (`81-bin HL-Gauss`) + `Engine v2 fc` (`cgcollect + wm7ovl45 + async critic + bsync + skiplast + gcthr`), `n=10240, utd=1.0, b=381, w=19, wmb=7×3072, lr=0.00248, dec=642, ema=0.9625` | 612 | **`4.202 min`** (`252.09s`, `19.69 GiB`) | **`0.936427`** *(+1.27 bps vs 0.9363)* | `0.939024` | **`276`** *(0.2131%)* | `0.4593 / 0.7970 / 0.9602 / 74,612 / 17,746` |
| **Speedrun Margin (`w110a`)**<br>`w110a_speedrun_enginev2fc_cgcollect_wm7ovl45_ac_bsync_skiplast_p768b2_n8192_utd08_b476_w24_hl81r10_wmb7_wm3072_ce3_s626` | Same Actor `768×2` + `Engine v2 fc` (`cgcollect + wm7ovl45 + async critic + bsync + skiplast`), `n=8192, utd=0.8, b=476, w=24, wmb=7×3072, lr=0.00248, dec=652, ema=0.9625` | 626 | **`4.446 min`** (`266.76s`, `19.64 GiB`) | **`0.938274`** *(+19.74 bps vs 0.9363)* | **`0.941110`** | `337` *(0.2603%)* | `0.4140 / 0.8024 / 0.9618 / 76,331 / 20,561` |
| **Peak Frontier #1 (`w119b`)**<br>`w119b_w10e_engv2_p704b3_c640b4_hl301r10_ce5_wmb11_aux4_n0054_ema9966_s25000` | Joint-Ctx Actor `704×3` (`11.68M` Muon) + `SwiGLU-Res WM d=2048` (`31.46M` Muon) + `SwiCritic 640×4` (`9.83M` Muon) + `301-bin HL-Gauss` + `AuxChunk4`, `ce=5, wmb=11, noise=0.054, ema=0.9966, lr=0.00148, dec=25800` | 25,000 | `605.68 min` (`36,340.70s`, `33.62 GiB`) | **`0.976543`** *(+1.564 pp vs H100 16k)* | **`0.979252`** | **`34`** *(0.0263%, 99.9737% SR)* | **`0.8058 / 0.9203 / 0.9874 / 113,191 (87.42%) / 54,161 (41.83%)`** |

### Baseline Comparisons vs Official H100 80 GB
- **Speedrun (`w131a`):** `252.09s (4.202 min)` on 1× A100-40GB is **`2.164×`** faster than H100 `CFG07 + Engine v2` (`545.4s / 9.09 min`) and **`2.314×`** faster than certified H100 `CFG07 + Muon` (`583.314s / 9.72 min`), while cutting failed clips from `657 -> 276`.
- **Cross-GPU Safety Margin (`w110a`):** `266.76s (4.446 min)` on 1× A100-40GB is **`2.045×`** faster than H100 `Engine v2` (`9.09 min`) with **`+19.74 bps`** margin above the `0.9363` qualification bar (`0.938274`, `0.941110` frame-weighted), providing high resilience against A100→H100 kernel/precision variance.
- **Peak Frontier (`w119b`):** Improves full-library `norm_return` from **`0.9609 -> 0.976543` (`+1.564 pp` / `+156.43 bps`)** and frame-weighted return from **`0.9600 -> 0.979252` (`+1.925 pp`)**, while cutting full-library failures across all `129,487` clips from **`84 -> 34` (`-59.5%`, `99.9737%` survival)**.

---

## 2. Package Layout & Faithful Runtime Wiring

- [`outcome_summary.json`](outcome_summary.json): Compact summary ledger and SHA-256 runtime manifest for these 3 candidates.
- [`verify_candidates.py`](verify_candidates.py): Standalone CPU-only verification (AST checks, SHA-256 manifest, `sim2sim` contract checks, Muon tensor/param audit, forward/backward finiteness, and staged workspace verification).
- [`engine_v2_upgrade/launch_recipe.py`](engine_v2_upgrade/launch_recipe.py) & [`engine_v2_upgrade/run.sh`](engine_v2_upgrade/run.sh): Self-contained staging and launch entrypoint pairing upstream [`train/`](../../train/) with each candidate's exact verified hook and engine overlay:
  - `w131a` → `hooks_speedrun_engv2fc_cgcollect_wm7ovl_ac.py` + `engine_ovl45_gcthr/` (`wm7ovl45` + `async critic` + `gc.set_threshold` tuning)
  - `w110a` → `hooks_speedrun_engv2fc_cgcollect_wm7ovl_ac.py` + `engine_ovl45/` (`wm7ovl45` + `async critic`)
  - `w119b` → `hooks_peak_engv2.py` + unmodified upstream `train/engine/`

---

## 3. One-Command H100 Certification & CPU Verification

```bash
# 1. Speedrun #1 (w131a: 4.202 min / 252.09s A100, 0.936427, 276 fails):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w131a_speedrun_enginev2fc_cgcollect_wm7ovl45_ac_bsync_skiplast_gcthr_p768b2_wm2048x3_n10240_utd10_b381_w19_hl81r10_wmb7_wm3072_ce3_s612 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w131a 0

# 2. Cross-GPU Safety-Margin Speedrun (w110a: 4.446 min / 266.76s A100, 0.938274 / +19.74 bps):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w110a_speedrun_enginev2fc_cgcollect_wm7ovl45_ac_bsync_skiplast_p768b2_n8192_utd08_b476_w24_hl81r10_wmb7_wm3072_ce3_s626 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w110a 0

# 3. Peak Frontier #1 (w119b: 0.976543 / fw 0.979252 / 34 fails):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w119b_w10e_engv2_p704b3_c640b4_hl301r10_ce5_wmb11_aux4_n0054_ema9966_s25000 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w119b 0
```
*(Pass `SM_EVAL_NUM_ENVS=8192` if reproducing evaluation on 40 GB A100; default `16384` targets 80 GB H100.)*

### CPU Verification Gates
```bash
python3 -B results/a100_muon_rsi_w22e_w19f/verify_candidates.py
python3 -B tools/verify_records.py
python3 -B -m unittest discover -s tools -p 'test_*.py'
```
