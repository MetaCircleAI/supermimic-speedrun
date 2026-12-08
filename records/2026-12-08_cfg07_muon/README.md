# 9.72 minutes on one H100 (CFG07 + Muon)

On December 8, 2026, the `CFG07` token policy (`policy-cfg-v1:9bddb128f3bf26acfa32eda0d8425f5aedf28208a10afdbde1dc062813812b73`) reached **0.9382727742** normalized return on the full 129,487-clip BONES-SEED library after 1,325 iterations. The training timer measured **583.314 seconds** (**9.72 min**) from the first simulator step of the replay prefill through the final checkpoint write (vs 16.08 min / 964.838 s for `2026-11-26_joint_muon`). Evaluation used seed 0 and reported 657 failed clips out of 129,487. [Record](RECORD.json) and [evaluation summary](original/eval/001325.summary.json).

## What changed from the 16.08-minute record

1. **Policy architecture (`CFG07`)**:
   - Discovered in `policy-cfg` (189 B compact CFG vs 162 B for Joint; see `MetaCircleAI/DSL#8` and `MetaCircleAI/task-infra#639`).
   - Uses the exact same 3-node backbone as Joint (`n0` 4-head `joint_attention` + `n1 = swiglu(n0.H)` + `n2 = swiglu(n0.R)`, width `192`, hidden `512`), and changes only the action readout from a single `[29]` head to two independent `[14, 15]` heads (`2.40M` params vs `1.67M` in Joint).
2. **Schedule & budget**:
   - Peak learning rate `0.001469693845669907`, `80` world-model-only warmup iterations, policy EMA `0.98`, `lr_decay_iters=250000`, BF16, Muon on hidden weight matrices + Adam on stems/heads/biases (`2,359,296` Muon params across 16 tensors, `43,357` Adam params; see [optimizer_audit.json](original/optimizer_audit.json)).
   - Iteration budget reduced from `1,600` to `1,325` iterations (`583.314` s).

## Data & reproducibility note

- The run trained from scratch on one NVIDIA H100 80GB HBM3 (`algo.seed=1`, `env.seed=1`) using compiler caches from earlier runs of the same code on the same host and `performance` CPU frequency scaling (`scaling_governor=performance`).
- Because the original A100-era compact container (`5d815fd8...`) was not readable from the H100 cluster, this run consumed a lossless rebuilt `bones_seed_compact.pt` (`f87d4ec35ea6549b3f59b51df5863c2d7afe6ede677f5a0f10a49d394c125b56`, identical motion frames; re-evaluating the 16.08-min weights against this library differed by `0.000017`). Maintainers can directly re-evaluate [ckpt_001325.pt](original/ckpt_001325.pt) against the pinned `5d815fd8...` library per `RULES.md`.
- [Launch-time declaration](original/launch_request.json), [training log](original/train.log), [final weights](original/ckpt_001325.pt), [per-clip results (SHA-256 clip keys)](original/eval/001325.json), [SHA256SUMS](original/SHA256SUMS), and [source provenance](PROVENANCE.json).
