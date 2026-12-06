# Deep Learning Research Journey

From reading a paper to doing original research: a two-person Deep Learning course project
(December 2026) by [Shambhavi](https://github.com/Shambhavi-DSAI2006) and [Arunya](https://github.com/arunyaiitm).

The brief was to pick a recent paper with public code, understand it in depth, reproduce all of
its results including ablations, run original experiments, and present them. Our case study is
*Contrastive Counterfactual Generation for Imperceptible Adversarial Attacks* (CoCoGen, TMLR 2026).
This repository records the whole process, phase by phase, including what did **not** reproduce.

## Timeline

| Dates (2026) | Phase | What we did | Folder |
|---|---|---|---|
| Dec 1-3 | 01 Paper understanding | Read the paper equation by equation; wrote the method up in our own words | [`01-paper-understanding/`](01-paper-understanding/) |
| Dec 3-5 | 02 Paper-vs-code audit | Compared paper and official code line by line: 19 discrepancies, 14 open questions on the reported numbers | [`02-paper-vs-code-audit/`](02-paper-vs-code-audit/) |
| Dec 4-7 | 03 Reproduction | Official scripts on Kaggle + our independent reimplementation, held-out folds, mean +- SD | [`03-reproduction/`](03-reproduction/) |
| Dec 8-17 | 04 Original experiments | Experiments that go beyond the paper (in progress) | [`04-original-experiments/`](04-original-experiments/) |
| Dec 18 | 05 Presentation | Final talk and slides | [`05-presentation/`](05-presentation/) |

## The paper in brief

CoCoGen is a white-box, untargeted attack on image classifiers. It pushes an image across the
nearest decision boundary (margin loss), changes only the k most influential pixels (Top-k
gradient mask), keeps the change in high spatial frequencies (Fourier high-pass projection), and
chooses k adaptively. It reports 100% attack success with PSNR around 44 dB and SSIM 0.99 on
ResNet-50, EfficientNet-B0, ConvNeXt-Base and ViT-B/16. Full explanation:
[phase 01](01-paper-understanding/README.md).

## Key findings so far

Framed as reproduction findings and open questions; details and evidence in phases 02 and 03.

1. **The released scripts reproduce the reported PSNR on their own 50-image default** (ResNet-50:
   100% ASR, 45.8 dB, SSIM 0.990 vs reported 44.67 dB, 0.99).
2. **On larger, held-out samples the operating point moves.** On 1,000 images, 100% ASR first
   appears at k = 9,700 (about 4x the reported k) at 39-40 dB.
3. **The update rule as written (Eq. 14-17, no sign) barely changes the image** (4-7% ASR, 0%
   after saving as 8-bit). The released main script runs a cross-entropy PGD loop instead, and
   adding a sign step to the paper's rule recovers about 99% ASR.
4. **The released loop exceeds the 8/255 budget** (9.6-10.3/255), because the high-pass filter is
   applied after clipping. Without the filter the budget holds and quality is about the same.
5. **The perturbation is not truly sparse:** the high-pass filter spreads the k selected pixels
   over almost the whole image.
6. **Evaluation details matter:** missing input normalisation, choosing k on the reported images,
   and a transfer metric that counts the target model's own clean errors as attack successes.
7. **What holds:** the gradient-based Top-k mask clearly beats a random mask, adaptive search is
   about 1.7x faster than fixed-step search, and our PGD baseline matches the paper's PGD row.

## Repository map

```
01-paper-understanding/     method explained, claims vs evidence
02-paper-vs-code-audit/     discrepancy table (D1-D19), numbers audit (A1-A14), leakage
03-reproduction/
    README.md               all results, protocol, environment, reproduction log
    configs/                experiment configs (JSON)
    notebooks/              Kaggle notebooks for Person A and Person B
    personA/                Person A's Kaggle outputs (official scripts + our harness)
    personB/                Person B's Kaggle outputs (pending)
    results/cpu/            CPU runs (ResNet-50)
04-original-experiments/    our own experiments (Dec 8-17)
05-presentation/            final slides (Dec 18)
src/cocogen_repro/          independent reimplementation (core, run, transfer, baselines, summarize)
tests/                      operator checks (P_f idempotent, self-adjoint, support after P_f)
```

## Quick start

```bash
git clone https://github.com/Shambhavi-DSAI2006/deep-learning-research-journey.git
cd deep-learning-research-journey
pip install -r requirements.txt
python tests/test_operators.py
python src/cocogen_repro/summarize.py 03-reproduction/personA/harness/K2 --skip-fold0
```

GPU runs: see [How to reproduce](03-reproduction/README.md#how-to-reproduce).

## Team

| | Name | Role |
|---|---|---|
| Person A | Shambhavi ([@Shambhavi-DSAI2006](https://github.com/Shambhavi-DSAI2006)) | ResNet-50 and EfficientNet-B0, ViT hyperparameter study, CPU reproduction |
| Person B | Arunya ([@arunyaiitm](https://github.com/arunyaiitm)) | ConvNeXt-Base and ViT-B/16, transferability, C&W and DeepFool baselines |

Both of us worked on paper understanding, the audit and the write-up.

## About the official code

The official repository
([Aman7747/Contrastive-Counterfactual-Generation-for-Imperceptible-Adversarial-Attacks-](https://github.com/Aman7747/Contrastive-Counterfactual-Generation-for-Imperceptible-Adversarial-Attacks-),
commit `327b40d`) has no license file, so this repository does not copy its code. Our notebooks
clone it at run time and record every line they change in `PATCHES.md`. All code in `src/` is our
own and is released under the MIT license.

## Citation

```bibtex
@article{desai2026cocogen,
  title   = {Contrastive Counterfactual Generation for Imperceptible Adversarial Attacks},
  author  = {Desai and Tiwari and Shinde},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  month   = {8}
}
```
