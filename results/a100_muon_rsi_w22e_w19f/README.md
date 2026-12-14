# Candidate A100 Muon RSI Results — `Engine v2` + `HL-Gauss` Scaling (`0.973955 / 75 fails` & `5.579 min` Speedrun on 1× A100-40GB)

> **Scope & H100 Certification Request:** All runs archived here were trained from scratch on **1× NVIDIA A100-SXM4-40GB** across **74 iterative RSI waves (`170` total records = `166` full-library evaluations + `2` 40 GB VRAM OOM boundaries + `2` `sim2sim` contract boundaries)** using pinned `Uni-SuperMimic` (`d78a5e2bc26ee26c3a94ae10418b7fb9018836ee`), exact `bones_seed_compact.pt` (`129,487` clips, `47,343,979` frames, `compact_tensor_data_sha256 = a5d98eae5332bba74aff74a9fab0726638b33346e829636083e529857cebbf9e`), and `infra_v3_terminal_bin_fix` (`eval_seed=0`; `eval_num_envs=8192` to fit 40 GB VRAM, mathematically equivalent to `16384`).
>
> Per [RULES.md](../../RULES.md), official leaderboard certification requires single-GPU **H100 SXM 80 GB** timing (`eval_num_envs=16384`). These recipes are submitted under `results/` as **reproducible candidates for H100 certification**, leaving the certified H100 table in root [README.md](../../README.md) and `train/` untouched. **No raw BONES-SEED clip names, internal IPs, or host paths appear anywhere in this directory.**

---

## 1. `v4` Flagship Candidates (`engine_v2_upgrade/`, Waves 41–74)

### Peak Frontier Track (`0.973955` Raw / `0.976737` Frame-Weighted / `75` Fails — Surpasses Both Score & `84`-Fail Records)

| Candidate | Architecture & Recipe (`seed=1`) | Iters | A100 Wall Time | `norm_return` ↑ | `framew` ↑ | `n_failed` ↓ | Quantiles (`p5 / med / >=0.95 / >=0.99`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`w62b_w10e_engv2_p704b3_c640b4_hl301r10_aux4_n0066_ema9946_s11500`** *(Global #1)* | **Engine v2** + **Actor `704×3`** (`11.68M` Muon) + **`SwiCritic 640×4`** (`9.83M` Muon) + **`301-bin HL-Gauss`** + `AuxChunk4`, `noise=0.066, ema=0.9946` | 11,500 | 272.24 min (`16,334.2s`) | **`0.973955`** | **`0.976737`** | **`75`** *(0.0579%)* | **`0.9110 / 0.9859 / 110,280 / 49,785`** |
| **`w57b_w10e_critic896b4_hl321r10_aux4_n0068_ema9942_s10000`** *(#2, 321-bin)* | `Actor 640×3` + **`SwiCritic 896×4`** (`19.27M` Muon) + **`321-bin HL-Gauss`** + `AuxChunk4`, `noise=0.068, ema=0.9942` | 10,000 | 282.12 min (`16,927.1s`) | **`0.973158`** | `0.975953` | `108` *(0.0834%)* | `0.9087 / 0.9857 / 109,147 / 49,307` |
| **`w57c_w10e_p672b3_c768b4_hl281r10_aux4_n0068_ema9942_s10000`** *(#3)* | **`Actor 672×3`** (`10.80M` Muon) + **`SwiCritic 768×4`** + **`281-bin HL-Gauss`** + `AuxChunk4`, `noise=0.068, ema=0.9942` | 10,000 | 261.31 min (`15,678.8s`) | **`0.973034`** | **`0.975958`** | `109` *(0.0842%)* | `0.9079 / 0.9857 / 109,126 / 49,128` |
| **`w50b_w10e_critic768b4_hl251r10_aux4_n0070_ema9938_s8800`** *(80-fail Milestone)* | `Actor 640×3` + **`SwiCritic 768×4`** (`14.16M` Muon) + **`251-bin HL-Gauss`** + `AuxChunk4`, `noise=0.070, ema=0.9938` | 8,800 | 229.88 min (`13,792.8s`) | **`0.972628`** | `0.975500` | **`80`** *(0.0618%)* | `0.9064 / 0.9853 / 108,759 / 47,973` |
| *Prior v3 #1 (`w36c`, `hl_gauss_upgrade/`)* | `Actor 640×3` + `SwiCritic 512×2` + `151-bin HL-Gauss`, `noise=0.074` | 6,000 | 132.28 min (`7,936.6s`) | `0.969596` | `0.972332` | `132` *(0.1019%)* | `0.8969 / 0.9837 / 105,902 / 43,223` |
| *Prior v1 MSE #1 (`w22e`)* | `w10e` + MSE `SwiCritic 512×2`, `noise=0.082` | 3,400 | 73.80 min (`4,428.2s`) | `0.964788` | `0.967275` | `144` *(0.1112%)* | `0.8817 / 0.9805 / 100,782 / 36,634` |
| *Reference (H100 80 GB)* | `ev0009x13 + RefSkip + SwiGLU WM` / `fast1024` | 16,000 | 164.91 min (H100) | `0.9609` / `0.9626` | `0.9600` / — | `84` / — | *(w62b beats both score & 84 fails)* |

### Speedrun Track (`norm_return > 0.9363` across all 129,487 clips — `5.579 min` / `334.75 s` on Single A100!)

| Candidate | Architecture & Recipe (`seed=1`) | Iters | A100 Wall Time ↓ | `norm_return` | `framew` | `n_failed` ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`w74a_speedrun_enginev2fc_p768b2_n8192_utd08_b500_w24_hl81r10_wmb9_ce3_s628`** *(Global #1)* | **Widened `Actor 768×2` (`head=224`, same `14` Muon matrices / `8.89M` params) + Engine v2 `fc`** (`actor_g + critic_g` + `randperm` + `_v2_boot/val/ce` + sync-free EMA), `n=8192, utd=0.80, b=500, warmup=24, wmb=9, ce=3, noise=0.096, lr=0.00240, ema=0.963, wm_only=18` | **628** | **`5.579 min`** (`334.75s`) | **`0.937436`** *(+113.6 bps)* | **`0.940573`** | `354` *(0.2734%)* |
| **`w64a_speedrun_engv2fc_n8192_utd08_b500_w32_hl81r10_wmb9_ce3_s642`** *(#2, Sub-300 Fails `<6m`)* | **`z64` (`14` Muon, `6.35M`) + Engine v2 `fc`** (`actor_g + critic_g` CUDA graphs + `randperm` + compiled `_v2_boot/val/ce` + sync-free EMA), `num_envs=8192, utd=0.80, buffer=500, warmup=32, wmb=9, ce=3, lr=0.00242, ema=0.965, wm_only=22` | 642 | `5.684 min` (`341.03s`) | `0.937028` *(+72.8 bps)* | `0.939812` | **`295`** *(0.2278%)* |
| `w61a_speedrun_enginev2_pigraph_n8192_utd08_b500_w32_hl81r10_wmb9_ce3_s640` | Pre-`fc` dual-graph Engine v2 (`n=8192, utd=0.80, wmb=9, ce=3`) | 640 | `5.825 min` (`349.47s`) | `0.936745` | `0.939761` | `339` |
| `w47a_speedrun_n8192_utd08_b500_w32_hl81r10_wmb9_ce3_s640` | Pre-Engine-v2 batch scaling (`n=8192, utd=0.80, wmb=9, ce=3`) | 640 | `6.567 min` (`394.02s`) | `0.936887` | `0.940087` | `376` |
| *Prior v3 #1 (`w39a`)* | `z64` + compiled `81-bin HL-Gauss`, `n=4096, wmb=9, ce=4` | 650 | `7.954 min` (`477.27s`) | `0.937194` | `0.940491` | `340` |
| *Prior v1 MSE #1 (`w19f`)* | `z64` + MSE Critic, `wmb=8, ce=4, noise=0.10` | 695 | `8.476 min` (`508.54s`) | `0.937093` | `0.939960` | `311` |
| *Reference (H100 80 GB)* | `CFG07 + Engine v2` / `CFG07 + Muon` | 1,325 | `9.09m` / `9.72m` (H100) | `0.9380` / `0.9383` | — | `4/1024` / `657` |

---

## 2. Key Scientific & Systems Findings (`v4`, Waves 1–74, 170 Records)

1. **Speedrun Dual-Graph Engine v2 `fc` + Width-Efficient Actor `768×2` (`8.48m -> 5.579m` A100):**
   - Increasing collector parallelism (`algo.num_envs=8192`, `buffer_steps=500`, `warmup_steps=32`, `utd=0.80`, `critic_epochs=3`) cut Speedrun time from `7.954 min` (`w39a`) to `6.567 min` (`w47a`).
   - Adding **Engine v2 `fc`** (`actor_g` + `critic_g` CUDA graphs sharing a graph pool, `randperm` minibatch indices, `torch.compile`-fused `_v2_boot_fn` / `_v2_val_fn` / `_v2_ce_fn` + `opt_v.capturable`, and sync-free `_foreach_lerp_` EMA) preserved exact math (`w64a 0.937028`, **`295`** failed clips) in **`341.03 s` (`5.684 min`)**.
   - Widening the 2-block SwiGLU Actor (`640×2 -> 768×2`, `head=224`, keeping the exact **`14`** Muon matrices so Newton-Schulz count stays unchanged) in **`w74a`** gained `+40.8 bps` margin (`0.937436 PASS`, `+113.6 bps` over `0.9363`) while cutting budget to **`628` iters** / `warmup=24` → **`334.75 s` (`5.579 min`, `-38.6%` faster than H100 `Engine v2` `9.09 min`)**!
2. **Co-Scaled Actor/Critic + High-Resolution `HL-Gauss` + Peak Engine v2 (`0.973955 / 75 fails`):**
   - Scaling `SwiCritic` (`512×2 -> 768×4 -> 896×4`), widening Actor SwiGLU (`640×3 -> 672×3 -> 704×3`), increasing `HL-Gauss` categorical support resolution (`151 -> 251 -> 281 -> 301 -> 321` bins over `[-10, +10]`), and extending cosine-decayed runs with annealed exploration noise (`0.066–0.070`) + `pi_ema` (`0.9938–0.9946`) drove smooth monotonic progress (`w45b 0.97154` → `w50b 0.97263 / 80 fails` → `w57b 0.97316` → **`w62b 0.973955 / fw 0.976737 / fail=75`**), pushing **`>85%`** of all `129,487` clips above `0.95` (**`110,280`**) and **`38.45%`** above `0.99` (**`49,785`**).
3. **Documented System & Contract Boundaries (Waves 1–74):**
   - Hardware VRAM boundaries (`train_failed` = `2`: `w22d`, `w23d`);
   - `sim2sim` contract boundaries (`eval_failed` = `2`: `w37a` `algo.wm_hidden=1536`, `w70a` `algo.horizon=28` rejected by `CrossBackendIncompatibleError`).

---

## 3. Portable Files & One-Click H100 Reproduction Guide

- **`engine_v2_upgrade/` (Recommended `v4` Reproducible Package):**
  - [`engine_v2_upgrade/run.sh`](engine_v2_upgrade/run.sh) & [`engine_v2_upgrade/launch_recipe.py`](engine_v2_upgrade/launch_recipe.py): stages an isolated run workspace combining root [`train/`](../../train/) (`engine/`, `frozen_cfg.py`, `boundary_fix.py`, `policy_dag.py`, `specs.py`, `pipeline.py`, `train_entry.py`, `launch_train.py`) with the hash-verified `v4` runtime (`policy_export.py`, `cfg_live.py`, appropriate `hooks_*.py`, `common_v4.py`, `eval_one_v4.py`), defaulting full-library eval to **`eval_num_envs=16384`** for H100.
  - Runtime components: [`cfg_live.py`](engine_v2_upgrade/cfg_live.py), [`policy_export.py`](engine_v2_upgrade/policy_export.py), [`hooks_peak_engv2.py`](engine_v2_upgrade/hooks_peak_engv2.py) (`w62b`), [`hooks_peak_hlgauss_compiled.py`](engine_v2_upgrade/hooks_peak_hlgauss_compiled.py) (`w57b/w57c/w50b`), [`hooks_speedrun_engv2fc.py`](engine_v2_upgrade/hooks_speedrun_engv2fc.py) (`w64a`), [`common_v4.py`](engine_v2_upgrade/common_v4.py), [`eval_one_v4.py`](engine_v2_upgrade/eval_one_v4.py).
  - [`engine_v2_upgrade/recipes/`](engine_v2_upgrade/recipes/): **`w62b_peak_engv2_p704b3_c640b4_hl301r10_s11500`**, **`w57b_peak_c896b4_hl321r10_s10000`**, **`w57c_peak_p672b3_c768b4_hl281r10_s10000`**, **`w50b_peak_c768b4_hl251r10_s8800`**, **`w74a_speedrun_engv2fc_p768b2_n8192_w24_s628`**, **`w64a_speedrun_engv2fc_n8192_wmb9_ce3_s642`**.
- **Prior `v1` MSE & `v2/v3` `hl_gauss_upgrade/` Archives:** preserved byte-exact (`w22e`, `w22c`, `w19f`, `w17`, `w36c`, `w35c`, `w34b`, `w33c`, `w32c`, `w39a`, `w27a`, `w26a`).
- **Full Ledger & Verification:** [`outcome_summary.json`](outcome_summary.json) (`74` waves, `170` records) & [`verify_candidates.py`](verify_candidates.py).

### Running Any `v4` Recipe on 1× H100 80 GB
```bash
# Speedrun #1 (w74a: 5.579 min / 334.75s on A100, eval_num_envs=16384):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w74a_speedrun_engv2fc_p768b2_n8192_w24_s628 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w74a 0

# Peak Frontier #1 (0.973955 / fw 0.976737 / fail=75 on A100, eval_num_envs=16384):
./results/a100_muon_rsi_w22e_w19f/engine_v2_upgrade/run.sh \
  w62b_peak_engv2_p704b3_c640b4_hl301r10_s11500 \
  /path/to/Uni-SuperMimic \
  /path/to/bones_seed_compact.pt \
  /path/to/out_w62b 0
```
*(To reproduce on 40 GB A100 without changing math, pass `SM_EVAL_NUM_ENVS=8192`.)*

### Verification
```bash
python3 -B results/a100_muon_rsi_w22e_w19f/verify_candidates.py
python3 -B tools/verify_records.py
```
