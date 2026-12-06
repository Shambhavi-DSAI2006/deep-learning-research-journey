# 01 - Paper understanding (Dec 1-3, 2026)

**Paper:** *Contrastive Counterfactual Generation for Imperceptible Adversarial Attacks* (CoCoGen),
Desai, Tiwari and Shinde, Transactions on Machine Learning Research (TMLR), 08/2026.

**Official code:** [Aman7747/Contrastive-Counterfactual-Generation-for-Imperceptible-Adversarial-Attacks-](https://github.com/Aman7747/Contrastive-Counterfactual-Generation-for-Imperceptible-Adversarial-Attacks-),
studied at commit `327b40d85b853b331d22bdc4670733416ccd699a`.

Before writing any code we read the paper end to end and wrote down, for every equation,
what it computes and what it assumes. This page is that summary. The right-hand column of the
last table is our own assessment after the later phases.

## The paper in one paragraph

CoCoGen (Desai, Tiwari, Shinde, TMLR 08/2026) is a white-box, untargeted image attack. It tries to make a classifier wrong while keeping the change invisible. It does this by restricting where the perturbation goes (a few pixels), which frequencies it contains (high only), and how big it is (l-inf at most 8/255).

### Problem and claimed gap

- **Problem:** most attacks (PGD, MIM) maximise cross-entropy inside a loose l-inf ball. This spreads energy over the whole image and leaves visible artefacts.
- **Claimed gap:** existing attacks (a) do not aim at the *nearest* decision boundary and (b) fix the sparsity budget or the frequency cut-off in advance instead of choosing them adaptively.
- **Claimed contribution:** the *joint, adaptive* combination of four known parts: margin loss (DeepFool/C&W), Top-k pixel masking (JSMA/SparseFool), a high-pass Fourier projection (SSAH), and momentum updates (MIM). The paper's own Table 4 concedes that each part is prior art.

### Threat model (Eq. 2)

The feasible set is F = { delta : ||delta||\_inf <= eps, ||delta||\_0 <= k, delta in Im(P\_f) }. The paper repeatedly says that F is strictly smaller than the plain l-inf ball, so comparisons with PGD or C&W are 'what is achievable under extra constraints'.

### The algorithm, step by step

1. **Margin (Eq. 3).** M(x) = f\_y(x) - max over c != y of f\_c(x). It is positive when x is correct and negative once fooled. The attack minimises M(x + delta).
2. **Top-k mask (Eq. 5-8).** Compute g = |grad\_x M(x)| on the clean image. Keep the k largest entries as a binary diagonal mask M\_s. As written, this is over all N = H x W x C entries. The code instead ranks pixels by the channel-wise L2 norm of g and unmasks all 3 channels.
3. **High-pass projection (Eq. 9-13).** P\_f = F\* M\_f F applies a per-channel 2D DFT, zeroes bins with radius sqrt(u^2+v^2) <= tau\_freq, and inverts. It is an orthogonal projector (idempotent and self-adjoint). We verified this numerically to 1e-4.
4. **Masked momentum update (Eq. 14-17).** v\_t = v\_{t-1} + grad M / ||grad M||\_1, then delta\~ = delta - alpha M\_s v\_t, then delta = clip\_eps(P\_f delta\~). There is **no sign()** in Eq. 15, unlike standard MIM.
5. **Adaptive sparsity search (Eq. 18-19).** Over a candidate set K = {2040, 3000, ..., 9700}, pick the smallest k for which *all* B = 1,000 images are fooled, mean SSIM >= 0.95 and batch FID <= 20. k\* is chosen per architecture, not per image.

Hyperparameters (Table 1): eps = 8/255, T = 40, alpha = 2/255, mu = 1.0, tau\_s = 0.95, tau\_f = 20, tau\_freq = 25.

### Theory (Sec. 3)

- **Theorem 1:** under an L-Lipschitz classifier with a unique runner-up, the margin lower-bounds the l2 distance to the nearest boundary: d\*(x) >= M(x) / (2L). This is a standard result (cf. Hein & Andriushchenko 2017). It motivates the margin, but it says nothing about the sparse or high-pass constraints.
- **Proposition 1:** M\_s P\_f is a bounded linear operator with spectral norm <= 1. This is true, but the update applies P\_f *after* M\_s. **P\_f M\_s delta is generally not k-sparse,** so the composite set F is not what the iteration actually produces (see [phase 02](../02-paper-vs-code-audit/README.md)).
- **Proposition 2:** CoCoGen 'strictly generalises' C&W (kappa = 0) and has a non-vanishing gradient before the crossing. The paper itself hedges this in Remark 3.

### What is demonstrated versus what is claimed

| Claim | Evidence in the paper | Our assessment |
| --- | --- | --- |
| 100% ASR on 4 models | Table 2 | Plausible: 40 steps of an l-inf attack at 8/255 reach about 100% on standard models anyway |
| Perturbation is k-sparse | Tables 5-6 report k as 'pixels modified' | Not supported: P\_f after M\_s spreads delta to every pixel (measured) |
| Perturbation is high-frequency | tau\_freq = 25 | Weak: tau = 25 removes only 3.9% of the 224 x 224 DFT bins and keeps about 96% of the energy |
| Adaptive joint search over k and tau | Sec. 2.6, Conclusion | Eq. 19 searches only k. tau is fixed at 25 everywhere, and the code never searches tau |
| Margin guidance matters | Table 10 | The released ablation code never swaps margin for CE. Its 'No CCG' variant uses a random mask instead |
| Human imperceptibility | 15 pairs, 40 people | Small study, side-by-side, fixed clean/adv placement, no baseline-method pairs, so it cannot show CoCoGen beats others |
| Sweeps on 1,000 images | Sec. 5 says the same 1,000-image subset | Tables 12-13 ASRs (66.67, 91.67) fall on steps of 1/12, which fits about 12 evaluable images |


## Why we chose this paper

- It combines four well-known ideas (margin loss, Top-k masking, high-pass filtering, momentum),
  so each one can be switched off and measured: a good fit for a reproduction with ablations.
- It makes precise, checkable claims (100% ASR, PSNR, SSIM, number of pixels changed).
- Code is public, so the paper and the implementation can be compared line by line.

Next: [02 - Paper-vs-code audit](../02-paper-vs-code-audit/README.md)
