# SuperMimic Speedrun

Languages: English | [简体中文](README_zh.md)

How fast can one H100 train a humanoid to track 129,487 human motions?

**Current record: 9.72 minutes.** The single-H100 training curve of the
[SuperMimic paper](https://arxiv.org/abs/2610.28480) reaches this level at about 3 hours, and the original
[Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) policy takes about 65 minutes with the
same engineering used here.

![The same reference clip tracked by the original MLP policy and by the Joint policy](img/tracking.jpg)

The task is SuperMimic-style whole-body motion tracking for the Unitree G1: a differentiable world
model is learned from simulation, and a policy is trained through it to follow reference motions
from the BONES-SEED library. A run counts when its final policy exceeds **0.9363** normalized
return on the full library. Above: the same clip tracked by the original MLP policy and by the
Joint policy used in the records (from our [blog post](https://metacircleai.github.io/better-world-models/)).

## Rules

- One H100 80 GB. New runs use PyPI `unisupermimic==0.2.0` and `unisupermimic-g1==0.2.0` from the
  [Uni-SuperMimic `v0.2.0` release](https://github.com/Motphys/Uni-SuperMimic/releases/tag/v0.2.0);
  the motion library is the 129,487-clip BONES-SEED compact library it builds. Seeds are 1.
  Published records below remain evidence of the earlier pinned stack; exact bit-for-bit
  reproduction is no longer the goal of the current training recipe.
- Everything about training is open: policy and world-model architecture, optimizer, schedule,
  sampling, precision, kernels. Train from scratch, with no external data or pretrained weights.
- The clock runs from the first simulator step of the replay prefill until the final checkpoint is
  on disk. A compiler cache from earlier runs of the same code may be reused.
- Fix the training length before launch. Only the final checkpoint counts; it is evaluated once on
  all 129,487 clips and must score above 0.9363.

Details and coding-agent guidance are in [AGENTS.md](AGENTS.md).

## Record history

| # | Record time | Description | Date | Log | Contributors |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 1 | ~65 min | Baseline: Uni-SuperMimic MLP policy and Adam recipe (lr 4e-4), with the engineering below | 2026-11-09 | [log](records/2026-11-09_mlp_baseline/README.md) | Uni-SuperMimic authors (policy, recipe); engineering and timing @bangzhehuang (MetaCircle AI) |
| 2 | 27.57 min | Joint token policy (see below), Adam lr 8e-4, 2,600 iterations | 2026-11-09 | [log](records/2026-11-09_joint_adam/README.md) | @bangzhehuang (MetaCircle AI) |
| 3 | 16.08 min | Muon for policy and world model, lr 1.2e-3, 1,600 iterations | 2026-11-26 | [log](records/2026-11-26_joint_muon/README.md) | @bangzhehuang (MetaCircle AI) |
| 4 | **9.72 min** | `CFG07` token policy (identical 3-node backbone + `[14, 15]` split readout), Muon lr 1.47e-3, 1,325 iterations | 2026-12-08 | [log](records/2026-12-08_cfg07_muon/README.md) | @guoshaoyang-pku (MetaCircle AI) |

Row 4 passed two independent H100 evaluations on the pinned official library
(0.9382560253 and 0.9382653236). Its training time is from the submitted logs;
see the [maintainer audit](records/2026-12-08_cfg07_muon/maintainer/README.md) for
data equivalence, evaluation evidence and loading checks.

The baseline time is the first full-library-evaluated checkpoint above the target in a longer
run, read from the upstream learner clock.

**The Joint token policy.** The original policy compresses 10 future reference frames into one
32-dimensional code with an MLP, then decodes it together with the flattened observation history.
The Joint policy turns the 10 reference frames and the 10 history frames into 20 tokens, runs one
joint attention over them with separate projections for each group, refines each group with its
own SwiGLU, and reads the action out of all tokens. It has 1.67 M parameters versus 9.12 M.
Historical code: [`records/2026-12-08_cfg07_muon/snapshot/code/runtime/policy_dag.py`](records/2026-12-08_cfg07_muon/snapshot/code/runtime/policy_dag.py).
The default recipe uses upstream `JointTokenPolicy` directly. This repository also owns a
first-class downstream CFG07 implementation in `src/supermimic_speedrun/architectures/cfg07.py`:
it keeps the joint backbone and split `[14, 15]` readout, declares 16 Muon matrices, and registers
through USM-G1 for training, checkpoint resume and evaluation. Its recipe is
[`src/supermimic_speedrun/recipes/cfg07.json`](src/supermimic_speedrun/recipes/cfg07.json).
New candidates follow the same path: add an architecture and builder, register it once, and add a
recipe containing `model_spec` and training overrides; no learner or evaluator changes are needed.

**Engineering shared by all rows.** Every row uses Uni-SuperMimic's BF16, `torch.compile`, fused
rotations and Adam, and its no-sync training loop, plus two changes of ours that leave the training
math unchanged: the world-model update runs as one captured CUDA graph, and finiteness checks and
telemetry are grouped so the GPU waits on the host far less often. The two records also keep reset
states off a clip's last frame, where no transition exists. Uni-SuperMimic 0.2.0 has absorbed and
extended these ideas with graphs for every learner update, optimizer and collect phase, device-side
statistics and asynchronous metric reads; the current recipe enables those upstream paths directly.

## Run the current recipe

You need Linux, one H100 80 GB, Python 3.12 and the
[BONES-SEED dataset](https://huggingface.co/datasets/bones-studio/seed), which requires accepting
its license.

Install [uv](https://docs.astral.sh/uv/), then run:

```sh
git clone https://github.com/MetaCircleAI/supermimic-speedrun.git
cd supermimic-speedrun
uv sync

# Robot assets (inside uv's environment) and BONES-SEED (under ./data/)
uv run supermimic-speedrun-assets
uv run unisupermimic-boneseed all --workers 16

# Default: upstream Joint Attention, 4,000 iterations
uv run supermimic-speedrun \
  --motion data/library/bones_seed_compact.pt \
  --output runs/joint-try1

# Downstream CFG07: split [14, 15] readout, 1,325 iterations
uv run supermimic-speedrun \
  --recipe cfg07 \
  --motion data/library/bones_seed_compact.pt \
  --output runs/cfg07-try1

# Development: no full-library evaluation, optional budget and Hydra overrides
uv run supermimic-speedrun \
  --recipe cfg07 --iterations 8 --eval none \
  --override algo.lr=0.001 --override algo.compile=false \
  --motion data/library/bones_seed_compact.pt \
  --output runs/cfg07-dev
```

`pyproject.toml` pins both `unisupermimic==0.2.0` and `unisupermimic-g1[mjwarp]==0.2.0`
from PyPI and selects the CUDA 12.6 PyTorch index; `uv.lock` resolves the complete environment.
No source checkout, archive URL or vendored upstream code is needed.
The CLI verifies both installed distributions and the motion-library hash
(`5d815fd8039c4e4938a6c049935b8d712f81f483116ce69518c8a8298290017a`), trains for the 4,000 iterations in
[`src/supermimic_speedrun/recipes/joint_attention.json`](src/supermimic_speedrun/recipes/joint_attention.json),
then evaluates the final checkpoint on the full library. Results land in `runs/try1/runs/<run>/`:
`training_complete.json` holds the timer and `RECORD.json` the score. Set `TORCHINDUCTOR_CACHE_DIR`
to reuse a compiler cache.

## Submit a record

Open a pull request that adds `records/<date>_<name>/` with a README describing the change, the
code and command, the training log, `training_complete.json`, the final checkpoint with its
SHA256, and the evaluation summary and per-clip results. Before publishing per-clip results, run
`python3 tools/hash_clip_names.py <file>`: the BONES-SEED license keeps clip names confidential, so
published results key each clip by the SHA256 of its name. Update the packaged recipe and harness
under `src/supermimic_speedrun/` if the new record should become the starting point. See
[AGENTS.md](AGENTS.md#submission-and-review).

## Verify the published records

```sh
uv run python tools/verify_records.py          # timers, seeds, scope and scores
uv run python tools/verify_records.py --full   # also weights and per-clip results (needs jq)
uv run python tools/verify_record_sources.py   # immutable historical source archives
```

For development, use `uv run pytest`, `uv run ruff check .`, and `uv build`. Development runs may
use `--eval none`; record runs keep the default full-library evaluation and freeze the selected
recipe, architecture spec, code identity and iteration budget before launch.

The evaluator averages float32 scores on the GPU; the local check sums the per-clip scores in
double precision and accepts a difference of up to 0.000001.

## Repository layout

```
src/supermimic_speedrun/  downstream architectures, recipes, training, evaluation and orchestration
tests/                    current-package and historical-identity regression tests
docs/                     training architecture
records/                  historical records: README, frozen code, checkpoints and results
tools/                    record verification and clip-name hashing
pyproject.toml, uv.lock   uv project and resolved dependencies
LICENSES/                 license notices for the historical record snapshots
```

## Data and license

Training data includes Motion Data by Bones Studio ([bones.studio](https://bones.studio/)).
Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.
This repository contains no motion data.

The repository is released under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE). The
current training code calls the installed Uni-SuperMimic packages and contains no vendored copy.
Historical snapshots include adapted upstream code; their license and notices are preserved in
[LICENSES/uni-supermimic/](LICENSES/uni-supermimic/).
