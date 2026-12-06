# 02 - Paper-vs-code audit (Dec 3-5, 2026)

We compared every equation and table in the paper with the released code, without running
anything first. Each difference is listed below instead of being silently "fixed", and each one
became a switch in our own implementation (`src/cocogen_repro/core.py`) so its effect could be
measured in phase 03.

> **How to read this page.** These are reproduction findings and open questions, not claims
> about intent. Several items may have simple explanations (a different script version, a
> transcription slip, an unreleased evaluation script). We list them so they can be checked
> and, where possible, answered by the authors.

Experiment IDs (E1-E5, K1-K3) refer to [phase 03](../03-reproduction/README.md).

## 1. Paper versus official code

The official repo (Aman7747/Contrastive-Counterfactual-Generation-for-Imperceptible-Adversarial-Attacks-, read on 2026-12-05) contains three *different* attack implementations. Only `Hyperparameter_analysis_cocogen.py` follows Eq. 14-17. The main and ablation scripts, which correspond to Tables 2, 9, 10 and 11, run cross-entropy PGD. We read the code but did not execute it. Our own implementation reproduces each behaviour through named switches, so every discrepancy can be measured rather than silently fixed.

| # | Aspect | Paper | Official code | Observation | Severity |
| --- | --- | --- | --- | --- | --- |
| D1 | Attack loss | Minimise margin M (Eq. 3-4) | `cocogen.py`, `ablation_cocogen.py`: maximise cross-entropy. Margin is used only once, to rank pixels for the mask | Method in Tables 2/9/10/11 is not the one described | Critical |
| D2 | Update rule | MIM momentum with l1-normalised grad, no sign (Eq. 14-15) | Main/ablation: plain PGD sign step, no momentum. HP script: Eq. 14-15 literally, no sign. Transfer script: MIM *with* sign, CE loss | Three different optimisers across the paper's tables | Critical |
| D3 | Initialisation | delta\_0 = 0 | Main/ablation: uniform random in \[-eps, eps\], masked and projected | Undocumented randomness, and no seed is set anywhere | Medium |
| D4 | Order of projections | delta = clip\_eps(P\_f(delta - alpha M\_s v)) | Main/ablation: clip\_eps, then mask, then P\_f, then clip to \[0,1\]. **No eps clip after P\_f** | l-inf budget can be violated (synthetic test: 9.5/255 > 8/255) | High |
| D5 | Input normalisation | Not mentioned | **None.** Torchvision ImageNet models receive raw \[0,1\] pixels without mean/std normalisation | Wrong input distribution for every model. Clean accuracy drops, and the models may be easier to fool | High |
| D6 | Sparsity unit | k entries of N = HWC (Eq. 5-7) | k spatial locations x 3 channels (= 3k entries), ranked by channel-L2 of grad | 'k pixels' in the code is 3k entries in the paper's notation | Low (naming) |
| D7 | Sparsity actually achieved | at most k non-zero pixels (Eq. 2) | P\_f is applied after the mask | The high-pass filter spreads delta to almost every pixel, so 'k pixels' is not the true support | High |
| D8 | Runner-up class | max over c != y (dynamic, Eq. 3) | Fixed c\* from the clean image | Minor, but changes behaviour after the first crossing | Low |
| D9 | Search over tau\_freq | 'jointly searches k and tau\_freq' (abstract, 2.4, 6) | tau fixed at 25 (main/ablation/HP); 20 in the transfer script; never searched | Main novelty claim not implemented | High |
| D10 | Search algorithm | Monotone search over K = {2040, 3000, ..., 9700} (Eq. 19) | `k = 0, 10, 60, ...` with step that doubles or shrinks based on the ASR change, up to 40 iterations | Different stopping rule. The k values in Table 5 (2720, 4330, ...) are not in the stated K | Medium |
| D11 | Evaluation size | B = 1,000 images | `NUM_SAMPLES = 50` (main, ablation), 15 val + 60 final (HP), 100 (transfer) | FID with 2,048-d features on 50 images is rank-deficient and unreliable | High |
| D12 | Image subset | 1,000 ImageNet images, '299 x 299 resized to 224' | First N files of sorted class folders of Kaggle ImageNet-mini val, Resize(256) + CenterCrop(224) | With N = 50, only the first \~10-15 classes (fish and birds) are covered | Medium |
| D13 | ASR definition | Fraction of clean-correct images fooled (Eq. 39) | (correct\_clean - correct\_adv) / correct\_clean | Counts originally-wrong images that become correct as negative success. Slightly different | Low |
| D14 | Perceptual metrics | PSNR, SSIM, LPIPS, FID, MUSIQ | MUSIQ only in the HP script (optional). LPIPS-alex. FID from torchvision Inception, not the standard pytorch-fid weights | MUSIQ in Tables 2-6 has no code path for the 4 main models | Medium |
| D15 | 'W/O counterfactual guidance' ablation | Swap margin for CE, everything else fixed | Code variant = random mask (CE everywhere) | Table 10 cannot come from the released code | High |
| D16 | 'W/O adaptive search' ablation | Fix k = 4,310 and tau = 25 'for all images, no per-image selection' | Search is per batch, not per image, in both the paper and the code | Wording inconsistent with Eq. 19 | Low |
| D17 | Baselines | 8 attacks + 3 sparse attacks + C&W | No baseline code, no CIFAR-100 code, no user-study material | Tables 2, 3, 5, 6 are not reproducible from the release | High |
| D18 | Transfer source models | ResNet-50, ConvNeXt-B, EfficientNet-B0, ViT-B/16 (Table 7) | ResNet-50, ConvNeXt-B, **Vision-Mamba-Small**, ViT-B/16, with a ViT-Small fallback if Mamba is missing | Code doesn't match Table 7 | Medium |
| D19 | Environment | T4 GPU | No pinned versions, no seeds, deprecated `pretrained=True` API | Reproducibility relies on library defaults | Medium |

## 2. Audit of the reported numbers

Several reported tables are internally inconsistent, either with each other or with the released code. None of this needs any compute to check. Each item below is something the paper's numbers themselves show. Treat each as a question to raise, not as an accusation.

| # | Where | What the numbers show | Likely explanation |
| --- | --- | --- | --- |
| A1 | Tables 12-13 | Every ASR is 66.67, 91.67 or 100.00, which are multiples of 1/12 | Sweeps ran on about 12 clean-correct images (the HP script default is 15 val images), not the stated 1,000 |
| A2 | Table 12 vs Table 13 | Same configuration (ViT, k = 4,000, tau = 25) reported twice: LPIPS 0.0113 vs 0.0213, MUSIQ 62.14 vs 63.79 | Two separate runs on tiny, noisy samples, or a transcription error |
| A3 | Table 11 vs Table 2 | 'W/' rows put FID 4.59 and MUSIQ 61.23 under EfficientNet, and 4.05 and 62.63 under ConvNeXt. Table 2 has them the other way round | Columns swapped |
| A4 | Table 3 | C&W MUSIQ is exactly 54.41 for 4 kappa values on ResNet-50, EfficientNet-B0 *and* ConvNeXt-B. ASR is identical across kappa to two decimals (85.49, 84.17, 70.82) | MUSIQ looks computed once and copied. Kappa likely had no effect in the run |
| A5 | Table 3 text | 'Images that are not attacked carry zero perturbation', used to explain C&W's 59 dB PSNR | C&W perturbs every image it attempts. The explanation does not hold for standard C&W implementations |
| A6 | k\* values | Text: ResNet-50 k\* = 2,040, ViT k\* = 4,000. Table 5: 2,720 and 5,630. Ablations: 4,310 | Different searches reported in different places |
| A7 | Table 6 (CIFAR-100) | CoCoGen k is identical to ImageNet (2720, 4330, 7580, 5630). Baseline k = 50,176 = 224^2 | k\* was not re-searched for CIFAR. Images upsampled 32 to 224. How CIFAR-100 classifiers were obtained is never stated |
| A8 | Table 7 | Black-box ASR values are whole percentages (52.00, 13.00, ...). ViT target is 13% at k = 100 *and* k = 1,000 with SSIM 0.998 | Evaluated on 100 images. The code computes transfer ASR = 100 - adversarial accuracy over *all* images, not clean-correct ones, so the target model's own clean error is counted as attack success (docstring says otherwise) |
| A9 | Table 7 | At k = 100 (SSIM 0.998, LPIPS 0.0004) ResNet-50 to ShuffleNet-v2 'transfers' at 59% | Consistent with A8 plus D5. Unnormalised inputs inflate the clean error of the target models |
| A10 | Table 2 | DiffPGD on ResNet-50: PSNR 10.11 dB with SSIM 0.94 and LPIPS 0.03 | PSNR 10 dB means MSE about 0.1, incompatible with SSIM 0.94. Same model elsewhere gives about 31 dB |
| A11 | Table 6 | PGD on ConvNeXt: LPIPS 0.92 at PSNR 31.9 dB. SSAH: LPIPS 0.006 but FID 97.9 | LPIPS about 0.9 means unrelated images, implausible at 32 dB |
| A12 | Tables 2, 5, 9, 10, 11 | CoCoGen SSIM is exactly 0.99 and LPIPS exactly 0.01 on all 4 models, and in Table 5 to three decimals (0.990, 0.010) | Rounding hides any variation. No SD reported anywhere |
| A13 | Table 12 | Non-monotone: LPIPS 0.0152 at k = 3,000, then 0.0113 at k = 4,000. FID 3.88 to 3.19 | Expected noise when only about 12 images are used |
| A14 | Whole paper | No seeds, no SD, no confidence intervals. Runtime (Table 2) is for the full grid search, not one attack | Statistical claims ('outperforms') are not testable |

The transfer-metric issue (A8) is checked empirically in [phase 03](../03-reproduction/README.md) (experiment E5), using MobileNet-v2, ShuffleNet-v2 and DenseNet-121 targets.

## 3. Dataset integrity and leakage

There is no training here, so leakage takes a different form than in supervised learning. The risks are which images are evaluated, and whether the same images are used both to tune k\* and to report results.

### Paper and official setup

- **Source:** Kaggle 'imagenetmini-1000' val split (a community subset of ImageNet, 3,923 val images, 1,000 classes). The paper calls it 'a 1,000-image subset of ImageNet, originally 299 x 299'. ImageNet images are not 299 x 299, so this description is inaccurate.
- **Selection:** the first N files of the class folders in sorted order. At N = 50 this covers only about 13 classes (tench, goldfish, sharks, hens, finches...). At N = 1,000 it covers about the first 250 classes, so roughly a quarter of the label space, heavily weighted to animals.
- **Labels:** index i corresponds to the i-th sorted wnid among the *loaded* classes. This matches the standard ImageNet index only because loading starts at the first class. Any other subset would silently mislabel images.
- **Tuning on the test set (leakage):** k\* is selected by Eq. 19 on the *same* B = 1,000 images whose metrics are then reported, and the stopping rule includes ASR = 100% on those images. Reported ASR = 100% is therefore true by construction whenever the search terminates. This is the attack-paper equivalent of tuning on the test set.
- **Hyperparameter study:** 15 images (A1). The script calls them 'held-out', but they are the first 15 files of the same folder order, so they overlap with the first 50 used in the main runs.

### Our CPU setup (deviation, documented)

For the CPU runs we used the public `EliSchwartz/imagenet-sample-images` set (git commit bc69043, 2022-11-07). We checked it:

| Check | Result |
| --- | --- |
| Images | 1,000 JPEG files |
| Classes | 1,000 unique wnids, exactly one image per class |
| Duplicates (MD5) | 0 |
| Grayscale images | 23 (converted to RGB, as the official loader does) |
| Shorter side < 224 px | 66 (upsampled by Resize(256), as in the official pipeline) |
| Labels | wnid from the filename, mapped through the sorted 1,000-wnid list (the standard torchvision index) |
| Clean top-1, ResNet-50 (pytorchcv weights), 96-image subset | 90.6% |

The high clean accuracy (about 90% vs about 77% on ImageNet val) suggests that these images come from the ImageNet *train* split. If so, the models have seen them, and attacks on them may be slightly *harder* (images sit further from the boundary). Our ASRs are then conservative. We record this as an open question. The class balance is better than the official subset (all 1,000 classes vs about 250).

To avoid tuning on the test set, our protocol splits the 1,000 images into 5 disjoint folds of 200, using a fixed shuffle seed. k\* is selected on fold 0 and reported on folds 1-4, as mean +- SD across folds.

The Kaggle GPU runs in phase 03 use the paper's own data (ImageNet-mini val) and torchvision weights, so they remove this deviation.

## 4. Key observations

What the evidence so far supports, from strongest to weakest:

1. **The described algorithm and the evaluated algorithm differ.** Eq. 14-17 as written cannot fool ResNet-50 (1.1% ASR). The reported Table 2 numbers match the official CE-PGD loop much better. Any explanation of 'why CoCoGen works' that credits the margin and momentum is therefore not supported by the released evidence. (E1, D1-D2)
2. **The perturbation is neither sparse nor strongly high-frequency.** P\_f after the mask spreads delta to about 99% of pixels. tau = 25 removes only 3.9% of DFT bins and keeps about 96% of a sparse perturbation's energy. The claimed composite threat model F is not what the iteration produces. (E1, D7, unit checks)
3. **The eps budget is violated** by the released loop (mean max change 9.4-9.7/255 > 8/255). Comparisons with baselines held to 8/255 are not like-for-like. (E1, D4)
4. **100% ASR is partly true by construction.** k\* is chosen so that every evaluated image is fooled, on the same images that are then reported. At a fixed k = 4,310, our held-out ASR is 93-99% depending on the variant. (section 3 above, E1)
5. **Several reported tables are internally inconsistent,** most clearly the 1/12-granular ASRs in Tables 12-13, the swapped columns in Table 11, the identical C&W MUSIQ in Table 3, and the transfer metric. (section 2 above)
6. **Input normalisation is missing,** costing 4-19 points of clean accuracy across models. This inflates 'black-box ASR', because target clean errors are counted as successes. (E2, A8)
7. **What does hold:** the operator algebra (P\_f idempotent and self-adjoint), and the qualitative trade-off that restricting delta raises PSNR/SSIM at some cost in ASR. A sign-based margin attack with a Top-k mask is a perfectly reasonable attack. It just is not shown to beat baselines under a matched threat model.

**Added after the ablations (E4) and fold runs:** the component the paper presents as central to imperceptibility, the high-frequency projection, hurts on ResNet-50. Without it, ASR is 98.9% vs 95.6%, PSNR is 41.3 vs 40.3 dB, and only 4,305 pixels change instead of 28,921. The parts that do help are gradient Top-k selection and the margin loss, and they help ASR only. Fixed at k = 4,310, the paper's algorithm gives 96.0 +- 0.6% ASR across 3 folds and the released loop gives 91.0 +- 4.0%, against the reported 100%.

**Caveats on our side:** different weights (pytorchcv instead of torchvision), a different 1,000-image set (one per class, possibly from ImageNet train), CPU-only, and so far 96-200 images per configuration. The Kaggle runs in phase 03 add LPIPS, FID and MUSIQ and use the paper's data and weights; they confirm observations 1-3. None of these caveats can explain observation 1 or 2, which are properties of the update rule itself.


Next: [03 - Reproduction](../03-reproduction/README.md)
