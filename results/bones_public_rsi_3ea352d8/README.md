# Blind Code-Rewrite RSI Baseline: `3ea352d8` (`bones-public-rsi-v1`)

This folder archives the Gen-5 champion policy **`3ea352d853e0`** discovered by blind, code-level cross-block recursive self-improvement (RSI) starting strictly from public SuperMimic-family implementations—without exposing `Joint` policy code in proposal prompts—and evaluated under matched `8,000`-iteration Adam training across the full **129,487-clip BONES-SEED** compact library.

> **Scope & Honesty Note:** This is a **matched 8k-Adam architecture-search baseline comparison against `Joint`**, not an H100 speedrun timing record. It does **not** claim to surpass the H100 `CFG07 + Muon` (`9.72 min` certified / `9.09 min` Engine v2) speedrun records or the `0.9598–0.9609` Muon / QK-RMSNorm / SwiGLU-WM official peaks documented in the root [README.md](../../README.md). No raw BONES-SEED clip names are stored anywhere in this directory.

## Key Result (3 Fresh Seeds, Matched 8k Adam)

All three arms were trained from scratch for `8,000` iterations (`82,182,144` simulator steps, `4,096` envs, pinned `Uni-SuperMimic` `d78a5e2`, Adam `lr=0.0012`, `noise=0.1`) on three pre-specified confirmation seeds (`517`, `529`, `543`):

| Seed | `3ea352d8` (Pure MLP RSI, 5.38M) Full 129,487 ↑ | Matched `Joint` (1.67M) Full 129,487 ↑ | Public Start `bc39dd3d` Full 129,487 ↑ | Δ vs `Joint` (Full) | Δ vs `Joint` (2,048 Confirm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `517` | **0.956092** | 0.954282 | 0.904903 | `+0.001810` | `+0.002327` |
| `529` | **0.955750** | 0.952575 | 0.904020 | `+0.003175` | `+0.003686` |
| `543` | **0.955736** | 0.952739 | 0.905926 | `+0.002997` | `+0.002491` |
| **Mean** | **0.955859 (3/3)** | **0.953199** | **0.904950** | **`+0.002660` (`+0.266 pp`)** | **`+0.002835` (`+0.283 pp`)** |

## Discovered Architecture (`architecture.py`, 0 Attention Layers)

`3ea352d8` (`5,378,365` parameters) was produced in Generation 5 via automatic cross-block transplantation from a `uni` donor (`cd4a45eb`) into an `xmimic` LayerNorm-GELU residual trunk:

1. **Compact 32-dim ELU goal encoder**: `mlp(730 -> 512 -> 256 -> 32)` with `ELU` activations.
2. **Soft-saturated linear+tanh bottleneck**: `g = 0.6 * tanh(z) + 0.4 * z` (avoids hard saturation while bounding extreme reference targets).
3. **Pure dense LayerNorm-GELU residual trunk (zero attention / zero tokenization)**: `cat(g, history.flatten(1))` (`1022` dims) → `2048 -> 1024 -> 512 -> 256 -> 29` (`Linear -> LayerNorm -> GELU`), predicting residual actions added directly onto `ref_action = (goal_raw[..., 15:44] - rest_pose) / action_scale`.

## Why This Matters for Next-Stage Speedrun Co-Design

Because `3ea352d8` achieves strong full-library tracking with **zero attention overhead** and consists almost entirely of large 2D dense weight matrices, it is a natural candidate for testing under the **`CFG07 + dual Muon + BF16 + WM CUDA Graph`** speedrun harness (both full width, width-matched slim variants, and `[14, 15]` / 5-group anatomical split readouts).

## Files

- [`architecture.py`](architecture.py) — standalone PyTorch module with exact `5,378,365` parameter verification (`python3 results/bones_public_rsi_3ea352d8/architecture.py`).
- [`outcome_summary.json`](outcome_summary.json) — machine-readable 3-seed confirmation ledger and dataset SHA-256 metadata.
