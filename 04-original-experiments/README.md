# 04 - Original experiments (Dec 8-17, 2026)

Status: **in planning**. This phase goes beyond reproduction. Each experiment will get its own
folder (`04-original-experiments/<id>-<name>/`) with a hypothesis, setup, results
(mean +- SD over folds and seeds) and an honest analysis of what worked and what did not.

| ID | Experiment | Owner | Status |
|---|---|---|---|
| X1 | To be chosen from the directions below | Person A | planned |
| X2 | To be chosen from the directions below | Person B (Arunya) | planned |

## Candidate directions (from the audit)

The reproduction points to hidden assumptions and to conditions under which the method fails. Three directions stand out, ranked by how much they add and how well they fit the Dec 8-17 window. Direction 1 is the main one; 2 and 3 can become sections of the same study.

### Direction 1 (flagship): sparse and high-frequency cannot both hold, so what are these attacks really doing?

- **Core observation:** the iteration applies P\_f after M\_s, and a band-limited signal cannot also be sparse. The discrete uncertainty principle (Donoho & Stark 1989) states that ||delta||\_0 x ||F delta||\_0 >= H x W per channel. So the set F in Eq. 2 is much smaller than the paper implies, and the algorithm never actually projects onto it.
- **Theory:** characterise when F is non-empty as a function of (k, tau), and how far P\_f M\_s lands from F. Derive the true support size after P\_f. Our measurement so far: 4,310 selected pixels become 50,176 non-zero pixels, of which about 30,000 change by at least half an 8-bit level.
- **Method:** a correct solver for the composite set, such as alternating projections or Dykstra onto {sparse} intersected with {high-pass}, or a parameterisation that is sparse in a wavelet or DCT basis. Compare it at the *same true* l0 and spectral budget.
- **Experiments:** ASR vs *true* l0 and vs spectral energy above tau, for CoCoGen-as-released, CoCoGen-corrected and the correct solver. Add PGD-l0 / sigma-zero / Sparse-RS as references.
- **Why it is novel:** it turns a reproduction finding into a general statement about every 'sparse + frequency' attack (SSAH, AdvDrop, CoCoGen), with a theorem and a fix.

### Direction 2: imperceptibility metrics disagree, and no-reference metrics can be gamed

- CoCoGen's headline claim rests on MUSIQ (61-63 vs 36-55). MUSIQ is a no-reference quality model trained on natural distortions. Adding high-frequency energy can raise its perceived-sharpness score.
- **Controlled test:** add random noise with matched l2 and l-inf in low, mid and high bands, and see whether MUSIQ ranks them the way the attack table does. Do the same with LPIPS, DISTS, SSIM, FID, and a just-noticeable-difference model.
- **Human-aligned validation:** a 2AFC study (clean vs adversarial, randomised side, with baseline attacks included), as opposed to the paper's 15 fixed-position CoCoGen-only pairs. Report d-prime and binomial CIs.
- **Why it matters:** it is a contribution to AI evaluation that outlives this specific attack.

### Direction 3: protocol leakage in adversarial-attack evaluation (reproducibility paper)

- **Selection on the test set:** k\* is chosen so that ASR = 100% on the reported images, so 100% is true by construction. Fix: select on fold 0 and report on folds 1-4 (our protocol in phase 03).
- **Transfer ASR counts clean errors:** the released code does this, and our measurement shows the unnormalised targets already misclassify 21-40% of clean images (phase 03, E2 and E5). Fix: condition on images that are clean-correct for both models.
- **Missing input normalisation** changes clean accuracy by 4-26 points depending on the model, and changes attack difficulty.
- **Venue:** ML Reproducibility Challenge / TMLR reproducibility track, or a NeurIPS Datasets & Benchmarks-style protocol paper. Deliverable: a checklist and a reference harness (this repository) that others can drop in.

### Smaller follow-ups (good for the Dec 8-17 original experiments)

1. **Robust models:** run all variants on adversarially trained ImageNet models (RobustBench). Prediction: sparse high-pass attacks collapse, because robust models rely less on high-frequency features (Yin et al. 2019, Wang et al. 2020).
2. **Physical survival:** ASR after 8-bit quantisation, JPEG at quality 75-95, and a mild blur. Imperceptible high-frequency perturbations are typically the first thing compression removes, which links attacks to model compression.
3. **Where the gradient lives:** spectral profile of grad M per architecture (CNN vs ConvNeXt vs ViT). This explains why tau and k\* differ by architecture and explains why the method works on some models and fails on others.
4. **Support selection:** Top-k on the clean image vs re-selecting every iteration vs a greedy, submodular-style selection. When is |grad| a good proxy for the optimal sparse support?
5. **Budget curves instead of points:** report ASR as a function of k, tau and eps, with bootstrap CIs, rather than a single tuned operating point.


Next: [05 - Presentation](../05-presentation/README.md)
