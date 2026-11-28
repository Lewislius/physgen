# R20IT8 layout

- Keep editable architecture, physical extraction, fusion, FFN, losses and construction in `physical_content/`.
- Keep training/inference/evaluation entry points at the experiment root; configuration files go in `configs/`.
- Put checkpoints, optimizer state, training logs and generated/scored videos in `runs/<run>/`; evaluation is `runs/<run>/evaluation/`.
- Put review notes and verification reports in `reports/`, check scripts in `tests/`, and orchestration/review utilities in `tools/`.
- `snapshots/` holds immutable submitted sources. `submissions/` holds scheduler records and specifications. Do not edit a running snapshot.
- Search72165/Run74042 was submitted before this layout migration. Its original frozen imports/configuration remain exact and work through compatibility symlinks. Use `submissions/latest_formal.json` for canonical paths.
- `configs/active400_1600_launch.json` is the exact launched configuration, including its historical path strings; retaining those strings preserves strict checkpoint/resume agreement. The actual storage resolves to this experiment.
- Do not restore new implementation files to dated `analysis/` folders. Subsequent IT9/IT10 use sibling `physical_content_r20i9/10` roots, after actual results and design dialogue.
