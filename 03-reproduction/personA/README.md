# Person A - Kaggle results (ResNet-50, EfficientNet-B0, ViT HP study)

Run on 2026-12-06, Kaggle 2x T4, torch 2.11, torchvision 0.26, dataset ImageNet-mini val (3,923 images),
torchvision `IMAGENET1K_V1` weights. Notebook: [`../notebooks/personA_kaggle.ipynb`](../notebooks/personA_kaggle.ipynb).

| Folder | What it contains |
|---|---|
| `official_scripts/` | CSVs, logs and plots written by the official scripts at commit 327b40d (50 images), plus `PATCHES.md` (the only lines we changed) and `pip_freeze.txt` |
| `harness/K1` | Official loop on the official protocol (first 1,000 files, raw inputs) |
| `harness/K2` | Corrected protocol: normalised inputs, 5 disjoint folds of 200 (fold 0 selects k) |
| `harness/K2_seed1` | Same as K2 with a second shuffle seed (folds 1-2) |
| `harness/K3` | Ablations on folds 1-2 |
| `kaggle_run_executed.ipynb` | The executed notebook from the first full run |

Every harness folder has one CSV per configuration (one row per image) and a `summary.jsonl`
(one line per run: config, seed, fold, environment, runtime). Summarise with:

```bash
python src/cocogen_repro/summarize.py 03-reproduction/personA/harness/K2 --skip-fold0
```

Results and interpretation: [`../README.md`](../README.md#kaggle-gpu-results-person-a-resnet-50-efficientnet-b0-vit-hyperparameter-study-dec-6).
