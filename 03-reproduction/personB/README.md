# Person B (Arunya) - Kaggle results (ConvNeXt-Base, ViT-B/16, transfer, baselines)

Status: **pending**.

Notebook: [`../notebooks/personB_kaggle.ipynb`](../notebooks/personB_kaggle.ipynb). It is split into parts that each
fit in Kaggle's 12-hour limit: `PART = 1` (official scripts), `PART = 2` (our harness),
`PART = 'baselines'` (C&W and DeepFool).

When the runs finish, add the outputs here with the same layout as [`../personA/`](../personA/):

| Folder | What goes in it |
|---|---|
| `official_scripts/` | CSVs, logs, plots, `PATCHES.md`, `pip_freeze.txt` (not the patched `B_*.py` scripts) |
| `harness/K1`, `harness/K2`, `harness/K3` | per-image CSVs and `summary.jsonl` |
| `baselines/` | C&W and DeepFool CSVs |
| `transfer/` | transfer results (code metric vs clean-error-corrected metric) |
