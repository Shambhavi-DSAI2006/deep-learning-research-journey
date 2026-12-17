# Original experiments: Person B (ConvNeXt-B, ViT-B/16)

All runs were on Kaggle T4 GPUs, on ImageNet-mini val (ifigotin/imagenetmini-1000), with 200 images per fold.
Folds 1-2 are offsets 200 and 400 (the same images as the Dec 14 runs); folds 3-4 are offsets 600 and 800 (400 new images).
All attacks use eps = 8/255 unless stated, and k is a budget in pixels.

## Contents

| Path | What |
|---|---|
| `v2_results/` | CoCoGen-v2 vs CoCoGen (`paper_sign`) vs the released loop (`repo`), k = 2040/4310/6000/9700, folds 1-2 (24 CSVs + summary.jsonl) |
| `bench_results/` | Exp 8-10: folds 3-4, sparse baselines (SAIF, Sparse-PGD, Sparse-RS) and v2 ablations (48 CSVs + summary.jsonl) |
| `bench_results/bench_summary.md` | Mean over folds (valid rows only) |
| `bench_results/bench_all_rows.csv` | Every row from every run, including the 8 superseded sPGD rows, with a status column |
| `notebooks/` | The exact Kaggle notebooks that were run (v2, bench B1/B2, SRS rerun, FB fix-up) |
| `kaggle_logs/` | Per-GPU logs of every bench run |
| `human_study/` | Exp 11: human imperceptibility study on ConvNeXt-B (52 valid people; the study's author is left out). Report, figures, anonymised trial data, code |

## Exp 2-3: CoCoGen-v2 (folds 1-2, 400 images)

| Model | Method | ASR % | PSNR dB | Pixels changed | linf (/255) | Energy off its own mask % |
|---|---|---|---|---|---|---|
| ConvNeXt-B | v2 k=4310 | 96.4 | 43.30 | 4,048 | 8.00 | 0.0 |
| ConvNeXt-B | v2 k=6000 | 99.4 | 41.52 | 5,781 | 8.00 | 0.0 |
| ConvNeXt-B | v2 k=9700 | 99.7 | 39.01 | 9,557 | 8.00 | 0.0 |
| ConvNeXt-B | CoCoGen (paper_sign) k=4310 | 100.0 | 40.60 | 25,250 | 8.00 | 17.8 |
| ConvNeXt-B | released loop (repo) k=4310 | 98.2 | 43.78 | 7,550 | 9.40 | 1.1 |
| ViT-B/16 | v2 k=4310 | 74.5 | 43.40 | 4,100 | 8.00 | 0.0 |
| ViT-B/16 | v2 k=6000 | 89.0 | 41.62 | 5,815 | 8.00 | 0.0 |
| ViT-B/16 | v2 k=9700 | 99.1 | 39.13 | 9,555 | 8.00 | 0.0 |
| ViT-B/16 | CoCoGen (paper_sign) k=4310 | 98.5 | 39.32 | 41,849 | 8.00 | 36.1 |
| ViT-B/16 | released loop (repo) k=4310 | 89.6 | 43.39 | 11,143 | 10.22 | 2.4 |

v2 stays exactly inside CoCoGen's stated threat model: 0% low-frequency energy, 0% energy off the mask, and linf exactly 8/255.
CoCoGen changes 25k-42k pixels despite k = 4,310, and the released loop exceeds 8/255.

## Exp 8-10: bench (mean over 2 folds each)

| Model | Method | Folds | ASR % | PSNR dB | Pixels | linf (/255) | Low-freq % |
|---|---|---|---|---|---|---|---|
| ConvNeXt-B | v2 k=6000 | 3-4 | 98.8 | 41.62 | 5,753 | 8.00 | 0.0 |
| ConvNeXt-B | v2 k=9700 | 3-4 | 100.0 | 39.09 | 9,508 | 8.00 | 0.0 |
| ConvNeXt-B | CoCoGen k=4310 | 3-4 | 99.7 | 40.67 | 25,408 | 8.00 | 0.4 |
| ConvNeXt-B | released loop k=4310 | 3-4 | 99.7 | 43.83 | 7,552 | 9.38 | 0.1 |
| ConvNeXt-B | PGD (dense) | 1-4 | 100.0 | 33.50 | 50,108 | 8.00 | 10.6 |
| ConvNeXt-B | v2_sparse k=6000 (no high-pass) | 1-2 | 100.0 | 39.96 | 5,996 | 8.00 | 7.9 |
| ConvNeXt-B | v2_dense_hp (no sparsity) | 1-2 | 100.0 | 31.09 | 49,765 | 8.00 | 0.0 |
| ConvNeXt-B | SAIF k=6000 | 1-2 | 100.0 | 45.24 | 5,999 | 8.00 | 6.0 |
| ConvNeXt-B | Sparse-PGD k=6000 | 1-2 | 100.0 | 42.92 | 5,995 | 8.00 | 4.5 |
| ConvNeXt-B | Sparse-PGD unbounded k=6000 | 1-2 | 100.0 | 17.01 | 5,997 | 252 | 6.4 |
| ConvNeXt-B | Sparse-RS k=6000 | 1-2 | 99.7 | 14.11 | 5,975 | 253 | 6.4 |
| ViT-B/16 | v2 k=6000 | 3-4 | 85.9 | 41.71 | 5,793 | 8.00 | 0.0 |
| ViT-B/16 | v2 k=9700 | 3-4 | 98.5 | 39.21 | 9,517 | 8.00 | 0.0 |
| ViT-B/16 | CoCoGen k=4310 | 3-4 | 98.5 | 39.35 | 42,062 | 8.00 | 0.5 |
| ViT-B/16 | released loop k=4310 | 3-4 | 86.8 | 43.49 | 11,001 | 10.18 | 0.1 |
| ViT-B/16 | PGD (dense) | 1-4 | 100.0 | 33.14 | 50,118 | 8.00 | 21.2 |
| ViT-B/16 | v2_sparse k=6000 (no high-pass) | 1-2 | 100.0 | 39.70 | 5,988 | 8.00 | 16.6 |
| ViT-B/16 | v2_dense_hp (no sparsity) | 1-2 | 100.0 | 31.26 | 49,734 | 8.00 | 0.0 |
| ViT-B/16 | SAIF k=6000 | 1-2 | 99.7 | 43.76 | 6,000 | 8.00 | 15.2 |
| ViT-B/16 | Sparse-PGD k=6000 | 1-2 | 100.0 | 42.67 | 5,997 | 8.00 | 6.0 |
| ViT-B/16 | Sparse-PGD unbounded k=6000 | 1-2 | 100.0 | 16.98 | 5,997 | 252 | 7.0 |
| ViT-B/16 | Sparse-RS k=6000 | 1-2 | 100.0 | 14.10 | 5,993 | 253 | 6.4 |

Main findings:
- **Results hold on new images.** v2 on folds 3-4 matches the folds 1-2 results within about 1 point.
- **v2 vs CoCoGen at matched success:**
  - ConvNeXt-B: v2 at k=6000 reaches 98.8% vs 99.7%, with about 1 dB higher PSNR (41.62 vs 40.67).
  - ViT-B/16: v2 needs k=9700 to match (98.5% vs 98.5%), and its PSNR is slightly lower (39.21 vs 39.35).
  - On both models, v2 changes about 4.4x fewer pixels and stays inside the threat model, while CoCoGen leaks 18-36% of its energy outside its own mask.
- **The high-pass constraint costs quality.** At 6,000 pixels, SAIF and Sparse-PGD reach higher PSNR than v2, and v2 without the high-pass rule (`v2_sparse`) behaves like them. They are not frequency-limited (4-17% low-frequency energy).
- **SAIF is our own re-implementation** in PyTorch from its paper (Frank-Wolfe, 100 steps, pixel budget; see `bench.py`), not the authors' code. Sparse-PGD and Sparse-RS use their official code.
- **Unbounded sparse attacks are clearly visible.** Sparse-RS and unbounded Sparse-PGD succeed almost always, but at 14-17 dB.

## Exp 11: human imperceptibility study (ConvNeXt-B, 52 people)

Two-alternative forced choice: the same photo shown twice, original and attacked; people click the one with "something
added". 50% = chance (people can't tell). 16 ImageNet images x 5 attacks (eps = 8/255, all fool the model), 12 screens per person plus a
practice screen and 2 attention checks. 61 people took part on 16 Dec 2026; 53 passed every attention check. The study's author is left out, so the main set is 52 people (104 trials per method).

| Method | PSNR (dB) | Pixels changed | Spotted (%) | 95% CI | p vs chance (Holm) |
|---|---|---|---|---|---|
| CoCoGen-v2 (k=6000) | 41.7 | 5,666 | 60.6 | 51.0-69.4 | 0.078 |
| CoCoGen paper (k=4310) | 40.5 | 27,054 | 57.7 | 48.1-66.7 | 0.211 |
| Released loop (k=4310) | 43.6 | 8,358 | 54.8 | 45.2-64.0 | 0.211 |
| SAIF, our re-implementation (k=6000) | 44.4 | 6,000 | 56.7 | 47.1-65.8 | 0.211 |
| PGD (dense) | 33.4 | 50,097 | 74.0 | 64.9-81.5 | <0.001 |

- Dense PGD is easy to spot; every sparse attack is hard to see and stays near chance, and none differs from chance after Holm correction.
- v2 is spotted no more often than CoCoGen or SAIF (paired differences +3 to +6 points, p > 0.5) while changing about 5x fewer pixels than the paper's CoCoGen.
- PSNR predicts visibility across all attacks, but not among the sparse ones (40-44 dB): people notice dense vs sparse, not 1-3 dB.
- Robust to also dropping the fastest responder and a possible repeat (50 people), and to adding the author back (53 people: v2 60.4%, PGD 74.5%).

Full report, limitations and anonymised data: `human_study/analysis/`. In `participants_anonymised.csv`, P36 is the study's author (flag `project member`); `analyze_final.py` leaves P36 out of the main set. Raw results with the names people typed are not published.

![detection](human_study/analysis/fig_detection.png)

## Two bugs in the official baseline code (both fixed, both documented in the notebooks)

1. **Sparse-RS** (`fra31/sparse-rs`, `rs_attacks.py` line 275) creates its L0 index buffers on the CPU and indexes them with GPU tensors. Recent PyTorch rejects this, so the first runs crashed. Fix: `.to(self.device)` on both buffers. Rerun in `bench_B*_srs.ipynb`; the algorithm and its random draws are unchanged.
2. **Sparse-PGD** (`CityU-MLO/sPGD`) saves `model.training` and calls `.train()` on exit. Our wrapper module starts in training mode, so the classifier was left in train mode for the metrics. On ConvNeXt-B, where stochastic depth is active in train mode, sPGD's success rate read 81.8% instead of 100%. Fix: wrap with `.eval()` and call `model.eval()` after the attack. Rerun in `bench_B*_fb.ipynb`; the 8 affected rows are dropped from `summary.jsonl` and kept, marked SUPERSEDED, in `bench_all_rows.csv`.
