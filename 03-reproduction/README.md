# 03 - Reproduction (Dec 4-7, 2026)

**Goal:** reproduce every result in the paper that the release allows, including ablations, and
measure each paper-vs-code difference from [phase 02](../02-paper-vs-code-audit/README.md).

**Approach.**

1. **Official scripts, as released** (commit `327b40d`), run on Kaggle with only the dataset path
   and model list changed. Every change is logged in `PATCHES.md`. The official code is cloned
   at run time by the notebooks and is not copied into this repository.
2. **Independent reimplementation** written from the paper's equations (`src/cocogen_repro/`),
   with a switch for every discrepancy, run under a protocol that avoids tuning on the test set:
   5 disjoint folds of 200 images, k chosen on fold 0, results reported as mean +- SD over folds 1-4.

## Who ran what

| | Person A | Person B (Arunya) |
|---|---|---|
| Models | ResNet-50, EfficientNet-B0 | ConvNeXt-Base, ViT-B/16 |
| Official scripts | `cocogen.py`, `ablation_cocogen.py`, `Hyperparameter_analysis_cocogen.py` | `cocogen.py`, `ablation_cocogen.py`, `transferability_cocogen.py` |
| Our harness | K1 official protocol, K2 corrected protocol, K3 ablations | same for its models, plus transfer and C&W / DeepFool baselines |
| Notebook | [`notebooks/personA_kaggle.ipynb`](notebooks/personA_kaggle.ipynb) | [`notebooks/personB_kaggle.ipynb`](notebooks/personB_kaggle.ipynb) |
| Results | [`personA/`](personA/) | [`personB/`](personB/) (pending) |

## Headline: reported vs reproduced (ResNet-50)

| Source | k | ASR % | PSNR dB | SSIM | l-inf /255 |
|---|---|---|---|---|---|
| Paper, Table 2 | 2,720 | 100.00 | 44.67 | 0.99 | <= 8 |
| Official script, 50 images (as released) | 2,180 | 100.00 | 45.80 | 0.9905 | 9.6 |
| Official loop, first 1,000 files (K1) | 9,700 | 100.0 | 39.71 | 0.969 | 9.69 |
| Official loop, held-out folds (K2) | 4,310 | 99.2 +- 0.9 | 43.56 +- 0.03 | 0.981 | 9.59 |
| Paper's equations + sign, held-out folds (K2) | 4,310 | 99.0 +- 0.9 | 40.26 +- 0.03 | 0.962 | 8.00 |
| Paper's equations exactly as written (K2) | 4,310 | 4.5 +- 1.4 | 85.83 | 1.000 | 0.31 |
| PGD baseline (K2) | dense | 100.0 +- 0.0 | 33.31 +- 0.01 | 0.874 | 8.00 |

The released script reproduces the reported PSNR on its own 50-image default. On larger,
held-out samples, 100% ASR needs more pixels and gives lower PSNR, and every released-loop
result exceeds the 8/255 budget. Our PGD matches the paper's PGD row (33.31 vs 33.51 dB), which
suggests the pipelines are comparable.

## How to reproduce

**Kaggle (GPU, recommended).** Upload a notebook from `notebooks/`, turn on GPU T4 and Internet,
add the dataset `ifigotin/imagenetmini-1000`, set `PART` (1 = official scripts, 2 = our harness,
`'baselines'`), then *Save Version > Save & Run All*. Each part fits in Kaggle's 12-hour limit.

**Locally (CPU or GPU).**

```bash
pip install -r requirements.txt
# images: any folder of ImageNet val images, flat (wnid in filename) or one folder per class
python src/cocogen_repro/run.py --model resnet50 --data data/imagenet-sample-images \
       --n 100 --offset 100 --seed 0 --configs 03-reproduction/configs/main_folds.json \
       --out 03-reproduction/results/cpu/MAIN
python src/cocogen_repro/summarize.py 03-reproduction/results/cpu/MAIN
python tests/test_operators.py
```

### Our implementation and environment

We wrote CoCoGen from the paper's equations (`src/cocogen_repro/core.py`, about 300 lines). Every paper-vs-code choice is a switch, so each discrepancy can be measured instead of silently fixed. The official code was read but never executed. Its main attack loop is transcribed in `repo_main_attack`, with references to its lines.

| Switch | Options | Paper | Official main code |
| --- | --- | --- | --- |
| `attack` | `paper` (Eq. 14-17), `repo` (main-script loop), `pgd`, `mim` | paper | repo |
| `step` | `raw` (Eq. 15 literally), `sign` (standard MIM) | raw | sign (PGD) |
| `loss` | `margin`, `ce` | margin | ce |
| `target` | `fixed` c\* from the clean image, `dynamic` max over c != y | dynamic | fixed |
| `mask_mode` | `entry` (Top-k of N = HWC), `pixel_l2` (Top-k pixels, 3 channels), `random` | entry | pixel\_l2 |
| `use_freq`, `tau` | P\_f on/off, radius | on, 25 | on, 25 |
| `normalize` | ImageNet mean/std inside the model wrapper | unspecified | off |

**Metrics** (per image, saved to CSV):

- ASR over clean-correct images (Eq. 39)
- ASR after rounding x\_adv to 8 bits, as if saved as PNG
- PSNR and SSIM (skimage, channel\_axis = 2, data\_range = 1)
- l-inf x 255 and l2
- **True support:** pixels with any change > 1e-6, and pixels that change by at least half an 8-bit level

LPIPS, FID and MUSIQ are computed in the Kaggle runs (`--extra_metrics`).

**Unit checks** on our operators: P\_f idempotent (||P\_f P\_f a - P\_f a|| = 7e-5 for ||a|| about 390) and self-adjoint (difference 6e-5). Fraction of DFT bins removed: 0.63% (tau = 10), 3.91% (tau = 25), 18.9% (tau = 55).

#### Environment record (CPU runs)

| Component | Value |
| --- | --- |
| Hardware | 4 vCPU Intel Xeon @ 2.10 GHz, 15 GB RAM, no GPU |
| OS | Linux 6.18, glibc 2.39 |
| Python | 3.13.18 |
| PyTorch / torchvision | 2.15.0 / 0.29.2 (CPU execution) |
| NumPy / scikit-image | 2.5.5 / 0.26.0 |
| Model weights | pytorchcv 0.0.74 (osmr/imgclsmob GitHub releases): resnet50-0633, efficientnet\_b0-0752. These are *not* the torchvision weights the paper used (deviation) |
| Precision | FP32 |
| Randomness | Image order and attack RNG seeded per run. CoCoGen-paper is deterministic given the images |
| Official repo reference | commit 327b40d (2026-09-28), read only |
| Dataset | EliSchwartz/imagenet-sample-images, commit bc69043 |
| Speed | ResNet-50 fwd+bwd, batch 16: 1.6 s. One 40-step attack: about 3.7 s per image |

### CPU results (ResNet-50, Dec 5)

**The headline result: Eq. 14-17 exactly as written in the paper does not attack at all (1.1% ASR on ResNet-50). The numbers that look like the paper's Table 2 come from the official script's loop, which is a different algorithm.** Adding `sign()` to Eq. 15 (standard MIM) recovers about 99% ASR, but at lower SSIM than reported.

#### E1: which algorithm produces the paper's numbers? (ResNet-50, k = 4,310, tau = 25, 96 images, 87 clean-correct)

| Variant | Input | ASR % | ASR after 8-bit save % | PSNR dB | SSIM | l-inf (x/255) | Pixels changed >= 0.5/255 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Paper reports (Table 2, ResNet-50) | ? | 100.00 | n/a | 44.67 | 0.99 | <= 8 | 2,720 (Table 5) |
| Eq. 14-17 literal (no sign) = HP script | normalised | 1.1 | 0.0 | 86.34 | 1.0000 | 0.29 | 0 |
| Eq. 14-17 literal (no sign) | raw \[0,1\] | 0.0 | 0.0 | 86.25 | 1.0000 | 0.29 | 0 |
| Eq. 14-17 + sign (standard MIM) | normalised | 98.9 | 98.9 | 40.33 | 0.9631 | 8.00 | 28,289 |
| Eq. 14-17 + sign | raw \[0,1\] | 96.4 | 96.4 | 40.17 | 0.9692 | 8.00 | 28,675 |
| Official main loop (CE-PGD, mask then P\_f) | normalised | 94.3 | 95.4 | 43.82 | 0.9824 | **9.38** | 9,290 |
| Official main loop, as released | raw \[0,1\] | 92.9 | 92.9 | 43.12 | 0.9839 | **9.66** | 10,778 |

What this shows:

1. **The l1-normalised step without sign is about 1e-5 per entry,** so 40 steps move pixels by at most 0.29/255. That rounds away completely when the image is saved (8-bit ASR = 0%). Tables 12-13 (100% ASR at 40 dB) cannot have come from the HP script that claims to produce them.
2. **The official loop is the closest match** to the reported PSNR and SSIM (43.8 dB / 0.982 vs 44.67 / 0.99). But at k = 4,310 it reaches only 93-94% ASR, it **breaks the eps = 8/255 budget** (mean max change 9.4-9.7/255), and it changes about 9-11k pixels, not the 2.7-4.3k claimed.
3. **True support is 2-7x the nominal k.** Every variant with P\_f touches about 49,800 of the 50,176 pixels. Counting only changes that survive 8-bit saving, it is still 9-29k pixels.
4. **Normalisation matters for clean accuracy** (ResNet-50: 90.6% vs 87.5% on these 96 images) and shifts ASR by 1-3 points. It is not the main driver for ResNet-50.

#### E2: clean accuracy with and without ImageNet normalisation (200 images, no attack)

| Model (pytorchcv weights) | Normalised top-1 % | Raw \[0,1\] (as released) top-1 % | Drop (points) |
| --- | --- | --- | --- |
| ResNet-50 | 91.0 | 87.0 | 4.0 |
| EfficientNet-B0 | 86.0 | 79.0 | 7.0 |
| MobileNet-v2 | 86.0 | 69.5 | 16.5 |
| ShuffleNet-v2 | 79.0 | 60.0 | 19.0 |
| DenseNet-121 | 91.5 | 78.5 | 13.0 |

Without normalisation, the transfer targets in Table 7 already misclassify 21-40% of clean images. The released transfer metric counts every misclassification as attack success (A8). The paper's 'black-box ASR' at k = 100, where the perturbation is near zero (DenseNet 21-25%, MobileNet 49-52%, ShuffleNet 58-59%), is of the same size as these clean error rates. E5 below tests this directly.

#### E5: black-box transfer, measured the code's way vs properly (ResNet-50 source, raw inputs as released, tau = 20, 100 images)

**The transfer ASR computed by the released code equals the target model's clean error rate when the perturbation is tiny (k = 100).** Conditioned on images both models classify correctly, real transfer is 0-1.7% at k = 100 and 7-10% at k = 5,000.

| k | White-box ASR % | Target | Code's 'transfer ASR' % | Target clean error % | Proper transfer ASR % (n) | Paper Table 7 % |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 8.0 | MobileNet-v2 | 31.0 | 31.0 | 0.0 (68) | 52.0 |
| 100 | 8.0 | ShuffleNet-v2 | 40.0 | 40.0 | 1.7 (58) | 59.0 |
| 100 | 8.0 | DenseNet-121 | 20.0 | 20.0 | 0.0 (77) | 25.0 |
| 1000 | 67.0 | MobileNet-v2 | 33.0 | 31.0 | 2.9 (68) | 50.0 |
| 1000 | 67.0 | ShuffleNet-v2 | 42.0 | 40.0 | 5.2 (58) | 63.0 |
| 1000 | 67.0 | DenseNet-121 | 24.0 | 20.0 | 2.6 (77) | 29.0 |
| 5000 | 92.0 | MobileNet-v2 | 37.0 | 31.0 | 7.4 (68) | 57.0 |
| 5000 | 92.0 | ShuffleNet-v2 | 47.0 | 40.0 | 10.3 (58) | 69.0 |
| 5000 | 92.0 | DenseNet-121 | 30.0 | 20.0 | 10.4 (77) | 37.0 |

The paper's values are higher than our code-metric values. The likely reasons are its images (the first \~25 ImageNet-mini classes) and torchvision weights, both of which give different clean errors. The pattern is the same, though: almost all of the reported 'transfer' is the targets' own clean error under unnormalised input. Paper white-box ASR at k = 100 is 33.3%; ours is 8.0%.

#### E3: sparsity sweep and the k\* selection rule (ResNet-50, held-out fold 0, 100 images, 91 clean-correct)

**With the paper's algorithm (plus sign), no k in the sweep satisfies Eq. 19.** 100% ASR first appears at k = 9,700, where SSIM is 0.924, below the paper's own 0.95 gate. The official loop does pass the rule, at k\* = 9,700, but with PSNR 40.6 dB rather than the reported 44.67 dB at 2,720 pixels.

| Algorithm | k (nominal pixels) | ASR % | ASR 8-bit % | PSNR dB | SSIM | l-inf /255 | Pixels changed >= 0.5/255 | Eq. 19 feasible? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper Eq. 14-17 + sign | 1,000 | 71.4 | 71.4 | 47.02 | 0.9906 | 8.00 | 8,082 | No (ASR) |
| Paper Eq. 14-17 + sign | 2,040 | 91.2 | 90.1 | 43.75 | 0.9814 | 8.00 | 15,380 | No (ASR) |
| Paper Eq. 14-17 + sign | 4,310 | 98.9 | 98.9 | 40.33 | 0.9629 | 8.00 | 28,241 | No (ASR) |
| Paper Eq. 14-17 + sign | 9,700 | 100.0 | 100.0 | 36.66 | 0.9244 | 8.00 | 43,790 | No (SSIM) |
| Official loop | 2,040 | 81.3 | 81.3 | 46.80 | 0.9905 | 9.40 | 5,152 | No (ASR) |
| Official loop | 4,310 | 94.5 | 95.6 | 43.82 | 0.9823 | 9.38 | 9,226 | No (ASR) |
| Official loop | 9,700 | 100.0 | 100.0 | 40.61 | 0.9658 | 9.52 | 17,001 | **Yes** |
| Paper reports (ResNet-50) | 2,720 | 100.00 | n/a | 44.67 | 0.99 | <= 8 | 2,720 | Yes |

The ASR-quality trade-off is smooth and monotone. No operating point reaches the paper's combination of 100% ASR, about 44.7 dB and SSIM 0.99 under the 8/255 budget. With the margin-and-momentum algorithm, the frequency projection turns k selected pixels into 3-8x as many visibly changed ones. For the main runs we fix k = 4,310 (the paper's own ablation setting), which is the largest k that clears the SSIM gate.

#### E4: ablations (ResNet-50, fold 1, 100 images, 91 clean-correct, k = 4,310, paper algorithm + sign)

**Removing the high-frequency projection makes the attack better on every metric, and it is the only variant whose perturbation is truly sparse.** That is the opposite of the paper's Table 9. The margin loss does help ASR (+7.7 points, McNemar p = 0.016), but it has no effect on image quality, whereas the paper's Table 10 credits it with +0.12 SSIM and +10 dB.

| Variant | ASR % | PSNR dB | SSIM | Pixels changed >= 0.5/255 | Paired vs full (McNemar on fooled, mean dSSIM) | Paper's claim |
| --- | --- | --- | --- | --- | --- | --- |
| Full (margin, Top-k, P\_f tau = 25) | 95.6 | 40.25 | 0.9622 | 28,921 | reference | 100% ASR, SSIM 0.99 |
| No P\_f (W/O high-frequency) | 98.9 | 41.34 | 0.9697 | 4,305 | p = 0.25, dSSIM +0.0076 +- 0.0036 | SSIM drops to 0.961, PSNR to 39.5 (Table 9) |
| tau = 0 (DC bin only removed) | 98.9 | 41.35 | 0.9697 | 4,305 | same as No P\_f | n/a |
| tau = 55 (stronger high-pass) | 85.7 | 38.76 | 0.9492 | 40,416 | p = 0.004, dSSIM -0.0129 | 91.67% ASR (Table 13) |
| CE loss instead of margin | 87.9 | 40.27 | 0.9622 | 28,641 | **p = 0.016**, dSSIM +0.0001 | SSIM 0.866, PSNR 34.0 (Table 10) |
| Random mask instead of gradient Top-k | 83.5 | 40.85 | 0.9718 | 40,354 | **p = 0.001**, dSSIM +0.0096 | not reported |
| No mask (dense margin-MIM) | 100.0 | 31.04 | 0.8079 | 50,119 | p = 0.125, dSSIM -0.154 | n/a |
| Top-k over entries (paper Eq. 5), 12,930 entries | 96.7 | 40.34 | 0.9634 | 31,017 | p = 1.0 | n/a |
| Dynamic runner-up (max over c != y) | 96.7 | 40.25 | 0.9621 | 28,903 | p = 1.0 | n/a |

Why the projection hurts: a hard high-pass filter applied to a sparse spike pattern 'rings'. It spreads each spike into a halo over neighbouring pixels (the uncertainty principle again), adding visible changes while removing the DC and low bins that the classifier was using. Gradient-based Top-k selection and the margin loss are the two components that measurably help ASR. Single fold, so treat the p-values as indicative. The Kaggle run (K3 below) repeats this on 400 more images and on EfficientNet-B0.

#### Main result: reported vs reproduced (ResNet-50, k = 4,310 fixed in advance, 3 disjoint folds of 100 images, mean +- SD across folds)

Our PGD baseline reproduces the paper's PGD row almost exactly (33.52 vs 33.51 dB). That suggests our pipeline and metrics are comparable to the paper's. CoCoGen does not reach the reported row under either the paper's algorithm or the released loop.

| Method | ASR % | PSNR dB | SSIM | l-inf /255 | Pixels changed >= 0.5/255 | Paper Table 2 (ResNet-50): ASR / PSNR / SSIM |
| --- | --- | --- | --- | --- | --- | --- |
| PGD (eps 8/255, 40 steps, random start) | 100.0 +- 0.0 | 33.52 +- 0.02 | 0.884 +- 0.004 | 8.00 | 50,102 | 100.00 / 33.51 / 0.91 |
| CoCoGen, paper Eq. 14-17 + sign | 96.0 +- 0.6 | 40.27 +- 0.02 | 0.964 +- 0.002 | 8.00 | 28,570 | 100.00 / 44.67 / 0.99 |
| CoCoGen, official released loop | 91.0 +- 4.0 | 43.74 +- 0.05 | 0.983 +- 0.001 | **9.49** | 9,465 | 100.00 / 44.67 / 0.99 |

Clean-correct images per fold: 91, 96, 91. Runtime is about 4.7 s per image on 2 CPU threads for every method; a single CoCoGen attack costs the same as PGD. The paper's larger runtimes come from repeating the attack for every k in the search.


### Kaggle GPU results, Person A (ResNet-50, EfficientNet-B0, ViT hyperparameter study, Dec 6)

Run on 2026-12-06 on Kaggle (2x T4, torch 2.11, torchvision 0.26), with the paper's data (ImageNet-mini val, 3,923 images) and torchvision V1 weights. **The official scripts roughly reproduce the reported ResNet-50 and EfficientNet-B0 PSNR, but only on the 50-image default. On 1,000 images, 100% ASR needs about 4x more pixels, and the ViT hyperparameter script reaches 0% ASR at every setting.**

#### Official scripts as released (50 images, first files in sorted order)

| Script | Model | k\* found | ASR % | PSNR dB | SSIM | LPIPS | Paper (k / PSNR / SSIM / LPIPS) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cocogen.py` | ResNet-50 | 2,180 | 100.00 | 45.80 | 0.9905 | 0.0073 | 2,720 / 44.67 / 0.99 / 0.01 |
| `cocogen.py` | EfficientNet-B0 | 5,540 | 100.00 | 41.22 | 0.9800 | 0.0146 | 4,330 / 41.67 / 0.99 / 0.01 |
| `ablation_cocogen.py` (repeat search) | ResNet-50 | 2,280 | 100.00 | 45.63 | 0.9901 | 0.0074 | same |
| `ablation_cocogen.py` (repeat search) | EfficientNet-B0 | 4,920 | 100.00 | 41.62 | 0.9819 | 0.0131 | same |
| `ablation_cocogen.py` fixed-step search | ResNet-50 / EfficientNet-B0 | none within 41 iterations | 97.22 / 86.49 | n/a | 0.991 / 0.992 | n/a | Table 11 'W/O search': 100 / 99.8 |
| `Hyperparameter_analysis_cocogen.py` | ViT-B/16, k from 1,000 to 18,000 at tau 25 | **none** | **0.00 at every k** | 83.4-85.8 | 1.0000 | 0.0000 | Table 12: 66.67-100 at 33.7-45.6 dB |
| same, tau sweep at k = 6,000 | ViT-B/16, tau from 0 to 55 | n/a | **0.00 at every tau** | 82.2-87.3 | 1.0000 | 0.0000 | Table 13: 91.67-100 at 39-41 dB |
| same, Stage D confirmation (60 images) | ViT-B/16, k = 6,000 | n/a | 1.89 | 83.99 | 1.0000 | 0.0000 | n/a |

Two things stand out. The released main loop gets close to the paper's PSNR and SSIM on 50 images, but SSIM is 0.98-0.99 rather than 0.99 for EfficientNet. The hyperparameter script, which implements Eq. 14-17 literally, does not attack at all, so Tables 12-13 cannot come from it (confirms E1 on GPU). That script also crashes at its final summary print because of an f-string bug (line 745), after its CSVs are written.

#### Harness K1: the official loop on the official protocol, scaled to the paper's B = 1,000 images

The official loop, with raw \[0,1\] inputs and the first 1,000 files. Without normalisation, clean accuracy is only 58.9% (ResNet-50) and 66.0% (EfficientNet-B0), against 76.2% and 78.1% with normalisation (K2).

| Model | k | ASR % | PSNR dB | SSIM | LPIPS | FID | MUSIQ | l-inf /255 | Pixels changed >= 0.5/255 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | 2,040 | 97.3 | 45.79 | 0.9921 | 0.005 | 5.0 | 55.0 | 9.67 | 5,651 |
| ResNet-50 | 4,310 | 99.7 | 42.86 | 0.9847 | 0.011 | 8.0 | 54.4 | 9.69 | 9,861 |
| ResNet-50 | 9,700 | **100.0** | 39.71 | 0.9694 | 0.024 | 12.9 | 53.5 | 9.69 | 17,691 |
| EfficientNet-B0 | 2,040 | 92.4 | 44.75 | 0.9928 | 0.004 | 8.1 | 55.0 | 10.30 | 7,835 |
| EfficientNet-B0 | 4,310 | 98.3 | 41.78 | 0.9856 | 0.009 | 12.6 | 54.2 | 10.33 | 12,912 |
| EfficientNet-B0 | 9,700 | **100.0** | 38.89 | 0.9712 | 0.020 | 19.0 | 52.8 | 10.14 | 18,203 |
| Clean images | - | - | - | - | - | - | **55.7** | - | - |
| Eq. 14-17 literal (no sign), k = 4,310 | ResNet / EffNet | 7.3 / 4.2 (0.2 after 8-bit) | 85.1 / 84.3 | 1.0000 | 0.000 | 0.4 / 0.5 | 55.7 | 0.34 / 0.42 | 0 / 2 |

- On 1,000 images, 100% ASR first appears at k = 9,700 for both models, at 39-40 dB. That is 4x the reported k and 5 dB below the reported PSNR.
- The l-inf budget is exceeded on every image: 9.6-10.3/255 against the 8/255 limit.
- **MUSIQ of the clean images is 55.7 with the standard pyiqa MUSIQ (KonIQ).** Every attacked image scores below that, as expected. The paper's clean reference of 68.25, and CoCoGen's 61-63, are therefore not comparable to the standard metric. The MUSIQ variant or preprocessing the paper used is unknown. Since no perturbation can raise MUSIQ above the clean score, the 'CoCoGen beats all baselines on MUSIQ' result depends on the scale used.

#### Harness K2: corrected protocol (normalised inputs, random disjoint folds; k chosen on fold 0, mean +- SD over folds 1-4, 200 images each)

| Model | Method | ASR % | PSNR dB | SSIM | LPIPS | FID | MUSIQ | l-inf /255 | Pixels changed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | PGD | 100.0 +- 0.0 | 33.31 +- 0.01 | 0.874 +- 0.003 | 0.101 +- 0.006 | 69.3 +- 2.9 | 48.3 +- 0.2 | 8.00 | 50,088 |
| ResNet-50 | MIM | 100.0 +- 0.0 | 30.62 +- 0.02 | 0.798 +- 0.004 | 0.163 +- 0.007 | 92.0 +- 5.1 | 46.0 +- 0.2 | 8.00 | 50,039 |
| ResNet-50 | CoCoGen paper + sign, k = 2,040 | 94.2 +- 2.7 | 43.70 +- 0.03 | 0.981 +- 0.000 | 0.010 +- 0.001 | 14.2 +- 0.5 | 53.6 +- 0.2 | 8.00 | 15,210 |
| ResNet-50 | CoCoGen paper + sign, k = 4,310 | 99.0 +- 0.9 | 40.26 +- 0.03 | 0.962 +- 0.001 | 0.021 +- 0.001 | 21.7 +- 1.5 | 52.8 +- 0.2 | 8.00 | 28,718 |
| ResNet-50 | CoCoGen paper + sign, k = 9,700 | 100.0 +- 0.0 | 36.59 +- 0.04 | 0.923 +- 0.001 | 0.043 +- 0.003 | 32.7 +- 1.7 | 51.4 +- 0.3 | 8.00 | 44,331 |
| ResNet-50 | Official loop, k = 4,310 | 99.2 +- 0.9 | 43.56 +- 0.03 | 0.981 +- 0.000 | 0.011 +- 0.001 | 17.2 +- 1.2 | 53.5 +- 0.3 | **9.59** | 9,279 |
| ResNet-50 | Eq. 14-17 literal | 4.5 +- 1.4 | 85.83 +- 0.07 | 1.000 | 0.000 | 0.9 +- 0.0 | 54.8 +- 0.3 | 0.31 | 0 |
| EfficientNet-B0 | PGD | 100.0 +- 0.0 | 33.26 +- 0.02 | 0.871 +- 0.003 | 0.102 +- 0.006 | 78.5 +- 4.1 | 48.9 +- 0.3 | 8.00 | 50,083 |
| EfficientNet-B0 | MIM | 100.0 +- 0.0 | 30.53 +- 0.02 | 0.795 +- 0.005 | 0.166 +- 0.008 | 99.9 +- 6.0 | 46.4 +- 0.3 | 8.00 | 50,028 |
| EfficientNet-B0 | CoCoGen paper + sign, k = 4,310 | 98.6 +- 1.7 | 40.34 +- 0.03 | 0.968 +- 0.000 | 0.015 +- 0.001 | 25.6 +- 1.8 | 52.1 +- 0.4 | 8.00 | 27,302 |
| EfficientNet-B0 | CoCoGen paper + sign, k = 9,700 | 99.8 +- 0.3 | 36.69 +- 0.03 | 0.933 +- 0.001 | 0.036 +- 0.003 | 39.4 +- 2.5 | 50.4 +- 0.4 | 8.00 | 43,486 |
| EfficientNet-B0 | Official loop, k = 4,310 | 96.3 +- 0.6 | 42.88 +- 0.05 | 0.981 +- 0.000 | 0.008 +- 0.001 | 21.2 +- 1.9 | 52.9 +- 0.4 | **9.91** | 10,118 |
| EfficientNet-B0 | Eq. 14-17 literal | 4.6 +- 0.9 | 84.92 +- 0.08 | 1.000 | 0.000 | 1.1 +- 0.0 | 54.6 +- 0.5 | 0.40 | 1 |

PGD matches the paper's PGD rows on PSNR (33.31 vs 33.51; 33.26 vs 32.99). Our PGD SSIM is 0.87 against the paper's 0.89-0.91, and our FID (69-79) is higher than the paper's (52-69), which is expected with 200-image FID. At the paper's reported operating point, no CoCoGen variant gets 100% ASR with SSIM >= 0.95 on either model. The second shuffle seed (folds 1-2) gives the same picture within 1-2 points.

#### Harness K3: ablations (k = 4,310, folds 1-2, 400 images, mean +- SD)

| Variant | ResNet-50 ASR / PSNR / SSIM / FID / pixels changed | EfficientNet-B0 ASR / PSNR / SSIM / FID / pixels changed |
| --- | --- | --- |
| Full (margin, Top-k, P\_f tau = 25) | 98.3 / 40.24 / 0.962 / 20.8 / 28,597 | 100.0 / 40.33 / 0.968 / 24.6 / 27,290 |
| No P\_f | **99.3 / 41.33 / 0.970** / 23.0 / **4,302** | **100.0 / 41.26 / 0.974** / 27.2 / **4,307** |
| tau = 55 | 95.3 / 38.94 / 0.951 / 18.6 / 38,577 | 95.2 / 38.83 / 0.957 / 21.9 / 38,369 |
| CE loss instead of margin | 98.3 / 40.25 / 0.963 / 22.6 / 28,513 | 96.8 / 40.34 / 0.968 / 26.9 / 27,048 |
| Random mask | 93.3 / 40.86 / 0.972 / **8.4** / 39,631 | 90.4 / 40.86 / 0.972 / **10.2** / 38,821 |
| No mask (dense) | 100.0 / 31.15 / 0.810 / 64.3 / 49,966 | 100.0 / 31.03 / 0.807 / 71.7 / 49,963 |
| Entry-wise Top-k (paper Eq. 5) | 98.7 / 40.30 / 0.964 / 21.3 / 30,563 | 100.0 / 40.46 / 0.970 / 25.5 / 30,312 |
| Dynamic runner-up | 99.0 / 40.24 / 0.962 / 21.2 / 28,598 | 100.0 / 40.33 / 0.968 / 24.6 / 27,252 |

The GPU run confirms the CPU ablation on both models. Removing the high-frequency projection raises PSNR by about 1 dB and SSIM by 0.006-0.008, keeps or raises ASR, and is the only setting where the perturbation stays truly sparse (about 4,300 pixels instead of about 28,000). FID moves slightly the other way (+2 to +3). The margin loss matters on EfficientNet (+3.2 points ASR) but not on ResNet-50 (0.0), which is weaker than the CPU fold suggested (+7.7). The random mask gives clearly lower ASR, but also the best FID, which shows how FID and pixel metrics disagree.

#### Official scripts, full outputs

All numbers below come from the CSVs that the released scripts wrote, unchanged, on the first 50 images of the Kaggle split. ASR is computed only over images the model classifies correctly, so ResNet-50 attacks 36 images (clean 72%) and EfficientNet-B0 attacks 37 (clean 74%). One image is therefore worth about 2.7 points of ASR. Raw files are in [`personA/official_scripts/`](personA/official_scripts/).

**Official ablation (`ablation_results.csv`), ResNet-50 at the searched k = 2280**

| Variant | ASR % | SSIM | FID | LPIPS | PSNR (dB) | l-inf x255 |
| --- | --- | --- | --- | --- | --- | --- |
| Full CoCoGen | 100.0 | 0.9901 | 8.67 | 0.0074 | 45.63 | 9.6 |
| Random mask | 77.8 | 0.9884 | 0.83 | 0.0046 | 45.11 | n/a |
| No mask (dense) | 100.0 | 0.8604 | 44.43 | n/a | 33.56 | n/a |
| No high-frequency projection | 100.0 | 0.9889 | 11.75 | 0.0085 | 45.19 | 8.0 |
| Vanilla PGD | 100.0 | 0.8511 | 56.34 | n/a | 33.17 | n/a |

Reading: the gradient mask is the component that matters (random mask loses 22 points of ASR; no mask costs about 12 dB). In the official code, removing P\_f leaves ASR at 100% and costs only 0.44 dB PSNR and 0.0012 SSIM. The paper's Table 9 reports a much larger drop without P\_f (SSIM 0.961, PSNR 39.5), which this run does not reproduce. Removing P\_f also brings l-inf back to exactly 8/255, which confirms that the budget overshoot (D4 in phase 02) is introduced by the projection applied after clipping. Our own harness (E4 and K3) found a small gain from removing P\_f; the official code finds a small loss. Both agree the effect is far smaller than reported.

**EfficientNet-B0 ablation.** The k search never met its stopping rule, so the script fell back to k = 100. At that k: Full 24.3%, Random mask 2.7%, No HighFreq 24.3%, No mask 100%, PGD 100% ASR (PSNR ~ 57.8 dB masked, ~ 33 dB dense). This row is not comparable to the paper's EfficientNet ablation and should be reported as a failed search, not as a result.

**Search strategy (`search_strategy_ablation.csv`)**

| Model | Strategy | Iterations | Time (s) | k\* found | Final ASR % | SSIM |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | Adaptive | 24 | 1322 | 2220 | 100.0 | 0.9904 |
| ResNet-50 | Fixed step | 41 | 2251 | none | 97.2 | 0.9912 |
| EfficientNet-B0 | Adaptive | 41 | 2876 | none | 100.0 | 0.9403 (fails SSIM >= 0.95) |
| EfficientNet-B0 | Fixed step | 41 | 2939 | none | 86.5 | 0.9919 |

Adaptive search is about 1.7x faster on ResNet-50, consistent with the paper's efficiency claim. On EfficientNet-B0 neither strategy returns a k that meets both gates.

**Per-k curves (`attack_results_comprehensive.csv`)**

| Model | k | ASR % | SSIM | FID | PSNR | l-inf x255 |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | 100 | 27.8 | 0.9995 | 0.63 | 58.58 | 8.8 |
| ResNet-50 | 500 | 69.4 | 0.9976 | 3.50 | 51.79 | 9.4 |
| ResNet-50 | 1220 | 86.1 | 0.9944 | 6.22 | 48.15 | 9.5 |
| ResNet-50 | 2180 (k\*) | 100.0 | 0.9905 | 8.79 | 45.80 | 9.6 |
| EfficientNet-B0 | 480 | 51.4 | 0.9980 | 4.31 | 51.04 | 10.0 |
| EfficientNet-B0 | 3260 | 91.9 | 0.9873 | 20.31 | 43.09 | 10.3 |
| EfficientNet-B0 | 5540 (k\*) | 100.0 | 0.9800 | 23.57 | 41.22 | 10.1 |
| EfficientNet-B0 | 15540 | 100.0 | 0.9491 | 38.18 | 37.47 | 9.9 |

Three observations:

1. l-inf exceeds 8/255 at every k >= 10 on both models (up to 10.3/255 on EfficientNet-B0), so every point on these curves is outside the stated threat model.
2. On EfficientNet-B0 the reported k\* = 5540 has FID 23.6, above the FID <= 20 gate of Eq. 19. With both gates applied, the largest feasible k is about 2620 (89.2% ASR), so no k reaches 100% ASR under the paper's own constraints on this model.
3. ASR rises smoothly with k on both models; the 100% points sit at the top of the searched range, which matches our 1,000-image finding (K1 above) that 100% ASR needs a much larger k than the paper's k\*.

**ViT-B/16 hyperparameter script (`cocogen_vitb16_hparam_analysis/`)**

- Sparsity sweep (k from 1000 to 18000, tau = 25) and frequency sweep (tau from 0 to 55, k = 6000): 0% ASR at every setting, on 12 attacked images (clean 80% of 15).
- The perturbation is close to zero: PSNR 82 to 87 dB, l-inf ~ 0.0019 (about 0.5/255), LPIPS ~ 1e-6. The attack is effectively not being applied to ViT in this script; an input-scaling or step-size mismatch for ViT is a likely cause, but we have not confirmed which.
- Threshold sensitivity: k\* is empty for all 30 (tau\_s, tau\_f) combinations.
- Final confirmation at k = 6000 on 53 attacked images: 1.9% ASR.
- The script crashes in its final summary print after writing these CSVs (noted above).

So the released hyperparameter analysis cannot reproduce the paper's ViT sensitivity figures. Person B's ViT run through the main script will show whether this is specific to the HP script.

### Reproduction log and readiness checklist

Every run writes a per-image CSV plus one line in `summary.jsonl` (config, seed, image offset, environment, runtime) under a results folder. Code is in `src/`, configs in `03-reproduction/configs/`, notebooks in `03-reproduction/notebooks/`.

| ID | Date | Model | Images | Configs | Seed / fold | Status | Deviations from paper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 2026-12-05 | ResNet-50 (pytorchcv) | 96 (87 clean-correct) | paper raw/sign, repo loop, +- normalisation, k = 4,310 | seed 0 | Done | Sample set, weights, CPU, no LPIPS/FID/MUSIQ |
| E2 | 2026-12-05 | 5 models | 200 | clean accuracy +- normalisation | seed 0 | Done | Same |
| E3 | 2026-12-05 | ResNet-50, EfficientNet-B0 | 200 (fold 0) | k in {1000, 2040, 4310, 9700}, paper-sign and repo loop | seed 0, fold 0 | Done (re-run at 100 images per fold after a machine restart) | Same |
| E5 | 2026-12-05 | ResNet-50 to 4 targets | 200 | transfer at k in {100, 1000, 5000}, tau = 20 | seed 0 | Done (100 images) | Same; DenseNet/MobileNet/ShuffleNet weights from pytorchcv |
| K1-K3 | 2026-12-06 | ResNet-50, EfficientNet-B0 (torchvision V1) | 1,000 + 5 x 200 | official protocol, corrected protocol, ablations, with LPIPS/FID/MUSIQ | seeds 0 and 1, folds 0-4 | Done (Person A, Kaggle T4) | None for data and weights |
| Official scripts | 2026-12-06 | ResNet-50, EfficientNet-B0, ViT-B/16 (HP script) | 50 (as released) | `cocogen.py`, `ablation_cocogen.py`, `Hyperparameter_analysis_cocogen.py` at 327b40d | as released | Done (Person A, Kaggle T4) | Dataset path and model list only, see `personA/official_scripts/PATCHES.md` |
| B1-B3 | planned | ConvNeXt-B, ViT-B/16, transfer, C&W / DeepFool | as in K1-K3 | same notebook, Person B | seed 0 | Planned (Person B) | None |

Also done: E4 ablations (ResNet-50, fold 1, 9 configs) and main runs (ResNet-50, folds 1-3, CoCoGen-sign, released loop, PGD), both on 2026-12-05 with the same deviations as E1. Raw per-image CSVs are in [`results/cpu/`](results/cpu/).

#### Readiness (15 questions)

- [x] Understood the complete methodology
- [ ] Read the supplementary material. None is linked from the paper or the OpenReview page we cited. Worth asking the authors
- [x] Compared the paper against its official implementation (19 discrepancies, phase 02)
- [x] Identified every discrepancy we could find by reading
- [ ] Verified the dataset and its version. Ours is documented; the paper's exact 1,000-image list is not published
- [x] Checked for leakage: k\* is selected on the reported images, and transfer ASR counts clean errors
- [x] Reproduced the preprocessing pipeline (Resize 256, CenterCrop 224, no normalisation)
- [x] Matched the original hyperparameters (eps, T, alpha, mu, tau)
- [x] Verified the evaluation protocol (ASR definition, metric averaging)
- [x] Multiple random seeds. The attack is deterministic, so variance comes from images: 4 held-out folds of 200, plus a second shuffle seed
- [ ] Strong, fairly evaluated baselines. PGD and MIM done; C&W and DeepFool in Person B's run; SSAH and Sparse-RS still to add
- [x] Statistical uncertainty: mean +- SD over folds; paired McNemar tests for ablations (bootstrap CIs still to add)
- [x] Ablation and sensitivity (E4, K3, official ablation script)
- [x] Failure cases and limitations (phase 02)
- [x] Another researcher can reproduce our runs (code, configs, seeds, environment, notebook)


Next: [04 - Original experiments](../04-original-experiments/README.md)
