# SuperMimic Speedrun: Coding Agent Guide

This file defines how coding agents should work in this repository. Whenever the responsibilities,
interfaces, workflows or directory layout described here change, update this file accordingly.

## Goal and scope

Train a Unitree G1 whole-body motion-tracking policy from scratch on one NVIDIA
H100 SXM 80 GB HBM3. The final policy qualifies when its full-library
`norm_return` is strictly greater than **0.9363**. Rank qualifying entries by
ascending unrounded wall-clock `speedrun_seconds`. One completed run suffices.

This repository serves two purposes:

- **Research:** candidate networks, model specifications, training recipes, variants and
  architecture search.
- **Records:** pinned dependencies and budgets, timing, final full-library evaluation and auditable
  evidence.

## Task and resources

Use PyPI `unisupermimic==0.2.0` and `unisupermimic-g1==0.2.0`, with their reference task semantics,
including the robot, simulator dynamics, observations, action interface, control rate,
reward, resets and termination. Historical records remain tied to their archived stack;
new runs are not required to reproduce those runs bit for bit.
Use the processed `bones_seed_compact.pt` with SHA256
`5d815fd8039c4e4938a6c049935b8d712f81f483116ce69518c8a8298290017a`.
Set both `algo.seed=1` and `env.seed=1` before constructing their respective
components. Record every additional RNG seed and how it derives from seed 1.

Policy and world-model architecture, optimizer, schedule, training sampling,
training environment count, precision and kernels are open. Ordinary host CPU,
RAM and storage are allowed. All run-specific simulation, preprocessing and
learning must use one host and its one designated GPU. Initialize
learned components from scratch. External training data, pretrained components,
teacher outputs from earlier runs, and saved experience or learned states from
other runs are ineligible.

At evaluation the policy receives only the upstream policy observations and
reference command, with the upstream lookahead. It may use its own observation
history within the episode. Reset episode state on reset and freeze learned
parameters. Clip identifiers, simulator internals, evaluation outcomes and
per-clip action tables are outside the policy interface. Architecture changes
must preserve this boundary.

### Responsibility boundaries

USM core owns the task-agnostic learner, world model, actor protocol, replay, optimizer, CUDA Graph,
training loop, checkpoints, resume and inference. It knows nothing about G1, BONES-SEED, H100 timing,
the speedrun threshold or records.

USM-G1 owns the G1 environment, MDP, reward, simulation backends, robot assets, motion-data
pipelines, Hydra, training/evaluation entry points and sim2sim. It also owns the `PolicyArchitecture`
registry, built-in MLP/Joint implementations, architecture resolution and default evaluation
reconstruction. It does not define speedrun candidate search spaces or record rules.

This repository owns downstream candidate networks, builders, `model_spec` values, training recipes,
experiment orchestration, pinned dependencies, data hashes, budgets, timing and record evidence. It
does not duplicate the learner, G1 environment, reward or evaluation rollout, and does not maintain
a second G1 infrastructure stack. Historical `records/` are immutable evidence, not runtime
dependencies.

### Directory responsibilities

- `src/supermimic_speedrun/architectures/`: downstream candidate networks and registration logic;
  currently includes CFG07.
- `src/supermimic_speedrun/recipes/`: joint declarations of architecture parameters and training
  hyperparameters.
- `src/supermimic_speedrun/training/`: upstream training entry, subprocesses, training pipeline and
  `TrainingSink` instrumentation.
- `src/supermimic_speedrun/runtime.py`: campaign plans, code identity, data identity, environments
  and arguments.
- `src/supermimic_speedrun/evaluation.py`: invokes the upstream evaluator and adds record metadata.
- `src/supermimic_speedrun/assets.py`: G1 mesh download and validation.
- `src/supermimic_speedrun/cli.py`: dependency, data and run-argument entry point.
- `tests/`: regressions for the current implementation and historical identities.
- `tools/`: record verification and clip-name hashing.
- `records/`: historical records, not a home for current implementation code.

## Timing and checkpoint selection

Use a monotonic wall clock. The reference run starts immediately before the
first simulator step of replay prefill. For other recipes, start before the
first run-specific computation that supplies training with experience, targets,
features or parameter updates, whichever occurs first. Include simulator work,
all updates, in-loop compilation, graph capture, and checkpoint writes. Stop
after queued accelerator work and the final checkpoint writer have finished.

Imports, loading the fixed inputs, ordinary environment construction, and
final evaluation are outside the clock. A compiler cache from the same code
and hardware may contain compiled kernels. Disclose its use. Any reusable
artifact containing learned, rollout-derived or candidate-specific data must
be produced inside the run. Development and hyperparameter search are allowed.

Before starting a record attempt, save its configuration, code identity,
seeds and fixed training budget. Run continuously from scratch to that budget.
For new submissions, include the launch-time declaration in the training log
so reviewers can match its budget and hashes to the final checkpoint.
Only the final checkpoint is eligible. Intermediate recovery snapshots are
allowed. Resumed runs, post-hoc checkpoint selection and evaluation-driven
early stopping are ineligible.

## Development and architecture experiments

Development mode allows `--recipe <name>`, repeated `--override key=value`, `--iterations <n>` and
`--eval none`. Synthetic G1 clips and the MuJoCo CPU backend are preferred for fast validation.

When adding or changing a candidate architecture:

1. Implement the network and its builder in `architectures/`, reusing upstream components such as
   `RunningNorm`.
2. Declare its version and construction through `PolicyArchitecture`. When declaring exact
   `muon_parameters()`, also define which optimizer handles every remaining parameter.
3. Register through `register_speedrun_architectures()` so training and independent evaluation can
   resolve the same architecture.
4. Declare `model_spec`, `config_name`, `iterations` and Hydra `overrides` together in `recipes/`.
5. Pass the resolved specification to the upstream entry through `SM_MODEL_SPEC`; do not add
   architecture-specific branches to the learner or evaluator.
6. Verify that checkpoints carry the same `model_spec` and can be reconstructed and evaluated in an
   independent Python process.

Do not introduce `XxxConfig` special cases, dynamic patches, legacy API forwarders or compatibility
shims. Do not restore `third_party`, manual source checkouts, a local learner or a local G1
evaluator.

## Scoring

Use the `unisupermimic-g1==0.2.0` deterministic evaluator through `python -m supermimic_speedrun.evaluation`,
with evaluation seed 0, 16,384 parallel environments and all 129,487 motions. The upstream
evaluator starts each clip at frame zero and its training sampler excludes terminal-only
invalid transitions. Evaluate the submitted final weights once. Every motion in the fixed
library contributes exactly once, including failed rollouts under the upstream
termination rule. Compute each clip's normalized return with the upstream
denominator and take the unweighted arithmetic mean across clips. The frozen
evaluator's full-precision `norm_return` decides qualification.
`norm_return_framew` and failure count are supplementary.

## Submission and review

Supply the pre-run configuration and budget, training and evaluation commands,
package versions and application revision, dependencies, hardware and cache settings, training
log, `training_complete.json`, final checkpoint and SHA256, evaluation summary,
and per-clip results, in a new `records/<date>_<name>/` folder. Include the resolved
training seeds and the checkpoint hash consumed by evaluation. Machine-local paths may be
made portable. Publish per-clip results with clip names replaced by their SHA256
(`tools/hash_clip_names.py`); the BONES-SEED license keeps clip names confidential.

Reviewers check the timer boundaries, run identity, clip coverage and score.
For a new entry, maintainers review the policy adapter and evaluate the submitted
weights using their own pinned task, motion library and scorer. This independent
check uses the same final checkpoint. Maintainers may request a witnessed timed
run if the wall time or resource use needs confirmation. `tools/verify_records.py`
checks the published records.

## Engineering and verification requirements

Run the following checks as appropriate for the change:

```sh
uv lock --check
uv run pytest
uv run ruff check .
uv run ruff format --check src tests
uv build
python3 tools/verify_record_sources.py
python3 tools/verify_records.py
```

Training, architecture and evaluation changes also require real G1 calls, not only import or compile
checks:

- Training produces a final checkpoint and its `model_spec`.
- An independent process reconstructs the same architecture and completes deterministic evaluation.
- Timing receipts, iteration counts, checkpoint hashes and output files are checked.
- Prefer short iterations, synthetic clips and the MuJoCo CPU backend. Never present smoke results
  as training quality or a formal record.

Run CUDA-specific tests on CUDA CI. Explicitly label any H100 run, full-library evaluation, CUDA
Graph validation or other check that was not actually executed; never claim it was completed.

Remove build directories, pytest/ruff caches, training logs and other non-deliverable artifacts so
the worktree contains only intended changes.

## Collaboration constraints

- Prefer upstream public APIs; do not monkeypatch upstream implementations.
- Match the surrounding names and structure, and do not add compatibility wrappers.
- Update callers, tests, README and this file whenever an interface changes.
- Do not rewrite historical records to fit the current implementation.
- Do not commit, push, release or perform other remote writes unless the user explicitly asks.
