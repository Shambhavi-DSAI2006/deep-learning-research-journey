# bench_FA: rerun of Person A's sparse-attack runs with the two bug fixes

Person A's (Shambhavi's) original Sparse-PGD / Sparse-RS runs used the baseline code
before our two fixes:

1. **Sparse-RS** (fra31/sparse-rs) kept index buffers on the CPU and crashed with GPU tensors. Fix: `.to(self.device)`.
2. **Sparse-PGD** (CityU-MLO/sPGD) calls `.train()` when it exits, leaving the classifier in training mode. Fix: wrap with `.eval()` and call `model.eval()` after the attack.

This run repeats those jobs with both fixes (Kaggle, 2 × T4; images 200–399 and 400–599 of ImageNet-mini val, i.e. 2 sets of 200; old/fixed pairs below list set 1 / set 2).
Budgets: Sparse-PGD / SAIF / Sparse-RS = 6,000 pixels, eps = 8/255; v2 = 20,000 pixels.

## Standard models: attack success rate

| Model | Attack | Old (buggy) | Fixed |
|---|---|---|---|
| ResNet-50 | Sparse-PGD | 66.0 / 63.0% | **100 / 100%** |
| ResNet-50 | Sparse-PGD (unprojected) | 96.8 / 92.8% | **100 / 100%** |
| ResNet-50 | Sparse-RS | crashed | **100 / 100%** (PSNR 14.1 dB) |
| EfficientNet-B0 | Sparse-PGD | 59.5 / 54.7% | **100 / 100%** |
| EfficientNet-B0 | Sparse-PGD (unprojected) | 80.8 / 86.2% | **100 / 100%** |
| EfficientNet-B0 | Sparse-RS | crashed | **100 / 100%** (PSNR 14.1 dB) |

## Robust models (RobustBench): attack success rate, mean of the two sets

| Model | Sparse-PGD old → fixed | SAIF old → fixed | v2 (20k px) old → fixed |
|---|---|---|---|
| Salman2020 ResNet-50 | 16.3 → **41.8%** | 66.5 → **57.4%** | 37.0 → **33.3%** |
| Liu2023 ConvNeXt-B | 24.1 → 23.7% | 34.0 → 34.0% | 20.4 → 20.4% |
| Singh2023 ViT-B-ConvStem | 22.7 → 22.0% | 33.0 → 33.0% | 18.1 → 18.1% |
| **Average** | 21.0 → **29.2%** | 44.5 → **41.5%** | 25.1 → **23.9%** |

Only Salman2020 changed. It uses BatchNorm, so leaving it in training mode changed its outputs,
including for SAIF and v2, which ran in the same process after Sparse-PGD. Liu2023 and Singh2023
(LayerNorm models) give the same numbers as before (Sparse-PGD differs slightly because it is random).
All sparse attacks stay far below PGD on these models (67% average).

## Files

- `results/` – per-image CSVs and `summary.jsonl` (one line per model × attack × image set)
- `logs/` – run logs, pip freeze, the sPGD commit used
- `notebook/` – the Kaggle notebook (`bench_FA.ipynb`) and its metadata
