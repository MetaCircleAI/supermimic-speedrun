# Maintainer audit (2026-12-09)

Accepted for the record table after reviewing PR revision
`4be5ec0aa2f7dfded4b744fc6c5d104f21286b53` and correcting its publication loader.
The submitted checkpoint and all files under `original/` remain unchanged.
Machine-readable decisions are in [review.json](review.json).

## Independent qualification

Two H100s evaluated the same final checkpoint against the official
`5d815fd8...` library, pinned Uni-SuperMimic `d78a5e2`, terminal-bin correction,
seed 0 and 16,384 environments. Each evaluation covered all 129,487 clips.

| Evaluation | `norm_return` | Failed clips | Evaluation seconds |
| --- | ---: | ---: | ---: |
| H100 3 | 0.938256025314331 | 663 | 1172.2981964927167 |
| H100 4 | 0.938265323638916 | 654 | 1197.7939557982609 |

Both exceed 0.9363. [audit.json](audit.json) checks checkpoint custody, clip
identities and coverage, duplicates, finite values, step bounds, failure flags,
and clip-averaged and frame-weighted reductions. Both results are retained;
rollouts are not bit-identical (61 failure flags differ between hosts).
The submitted score in the original record is preserved separately.

[evaluations_v2.tar.gz](evaluations_v2.tar.gz) contains anonymized per-clip results,
summaries, receipts, resolved evaluation configurations, the official anonymized
clip index, the evaluation/audit code and the pinned source/robot hashes.
Its SHA256 is
`ae6fedbc48bf88f64805bcbef587b38e712319cbd4f9370e7510087e223d0d49`.
Recheck from the repository root:

```sh
record=records/2026-12-08_cfg07_muon
evidence=$(mktemp -d)
tar -xzf "$record/maintainer/evaluations_v2.tar.gz" -C "$evidence"
python3 "$evidence/code/audit.py" --root "$evidence" \
    --submitted "$record/original/eval/001325.json" \
    --output "$evidence/rechecked.json"
```

## Training library

The different full-file hashes are entirely explained by PyTorch ZIP root names.
Starting with the official 6,729,419,710-byte file, replacing only the root name
`bones_seed_compact.pt.d96gwqxx` with `bones_seed_compact.pt.4hf4bapu` in its seven
local and seven central ZIP headers produces exactly the submitted training-file
SHA256 `f87d4ec35ea6549b3f59b51df5863c2d7afe6ede677f5a0f10a49d394c125b56`.
No tensor, clip-name, offset, length or other member payload bytes change.
This exact serialization alias is accepted for this entry; the public launcher
continues to require the original official file hash.

[data_equivalence.json](data_equivalence.json) records both full-file hashes and
the zero-payload-change proof. [packaging_equivalence.py](packaging_equivalence.py)
reproduces the proof without creating a second 6.7 GB file:

```sh
python3 "$record/maintainer/packaging_equivalence.py" /path/to/bones_seed_compact.pt \
    --target-root bones_seed_compact.pt.4hf4bapu \
    --expected-source 5d815fd8039c4e4938a6c049935b8d712f81f483116ce69518c8a8298290017a \
    --expected-target f87d4ec35ea6549b3f59b51df5863c2d7afe6ede677f5a0f10a49d394c125b56 \
    --output /tmp/supermimic-data-equivalence.json
```

## Publication loader and timing evidence

The publication loader originally compared an archived checkpoint's original
code identity only to the changed public code tree. It also rejected fresh
checkpoints tagged with the snapshot identity used by `run_record.py --record`.
The correction accepts current code/snapshot identities and accepts the archived
identity only when the original identity and every published source hash match
`PROVENANCE.json`. The launcher's pinned snapshot hash is updated accordingly.

Thirteen CPU regression tests cover valid identities, source changes, missing
provenance and candidate/code/architecture mismatches. An H100 smoke test used
the corrected public `frozen_cfg.build`, loaded the original weights strictly,
and executed a real simulator step: [summary](loader_smoke.json),
[receipt](loader_smoke.receipt.json), [exit status](loader_smoke.exit.json).
The original two full-library scores predate this loader-only correction;
the reviewed policy implementation and weights are unchanged.

The reported 583.314370250795-second training time comes from the submitted
continuous from-scratch run, whose timer boundaries, final iteration, command,
seed configuration and checkpoint identity were audited. Training was not
independently re-timed. The archived `launch_request.json` supplies the pre-run
budget and code manifest as a separate sidecar; its declaration is not embedded
in `train.log`. Maintainers accept that archived sidecar for this entry.
