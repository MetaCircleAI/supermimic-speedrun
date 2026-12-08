# Current record code

This folder is the starting point for new attempts: the code of the current record
([2026-12-08_cfg07_muon](../records/2026-12-08_cfg07_muon/README.md)) and its recipe.

- `recipe.json`: iteration budget (1,325) and Hydra overrides (`CFG07` + Muon).
- `candidate_spec.json`: frozen `policy-cfg` specification built by `runtime/frozen_cfg.py` + `runtime/policy_export.py`.
- `train_entry.py`, `eval_one.py`, `pipeline.py`, `runtime/`, `engine/`: speedrun harness.
