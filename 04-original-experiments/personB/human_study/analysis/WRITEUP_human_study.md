# Exp 11: Human study (ConvNeXt-B) and Person B's final numbers: text for the write-up

Every number here matches the final slides (`final_slides/CoCoGen_final.pptx`, `CoCoGen_final2.key`).
Human-study numbers come from `final_report.md`, which `analyze_final.py` makes. Figures: `fig_detection.png` (the main
chart) and `fig_examples.png` (one example image with its change maps).

**Change on 17 Dec 2026.** The study's author (Arunya, participant P36) also took the study. Those answers are now left
out of every analysis, because the author built the stimuli and knows what the attacks look like. The main set is
**52 people, 104 trials per method** (it was 53 and 106). No conclusion changes; each rate moves by less than 1 point.

---

## 1. Methods paragraph (paste into the write-up)

> **Human study.** To test whether people can see the attacks, and not just whether PSNR says they are small, we ran a
> two-alternative forced-choice (2AFC) study.
>
> Each screen showed the same ImageNet photo twice: the original and an adversarial version, in random left/right
> order. Participants clicked the photo that "has something added" and rated their confidence (1 = guess, 3 = sure).
>
> The stimuli were 16 validation images that ConvNeXt-B classifies correctly. Each was attacked by five methods at
> ε = 8/255:
> - CoCoGen-v2 (ours, k = 6000);
> - CoCoGen as written in the paper (k = 4310);
> - the authors' released loop (k = 4310);
> - SAIF (our re-implementation from its paper, k = 6000);
> - dense PGD.
>
> All 80 attacks fooled the model. After one unscored practice screen with feedback, each participant saw 12 scored
> screens in random order: 2 per method on different photos, plus 2 attention checks with heavy ±40/255 noise.
>
> The study ran on a self-hosted web page on 16 Dec 2026, and 61 people took part. We excluded the 8 who missed an
> attention check (7 of them on phones), and we left out the study's author. That leaves **52 people** (40 on a
> laptop/desktop, 12 on a phone) and 104 trials per method.
>
> A detection rate of 50% means people cannot tell the attacked photo from the original (chance). We report Wilson 95%
> confidence intervals, exact binomial tests against 50% with Holm correction over the five methods, participant-level
> bootstrap intervals, and exact sign tests for paired comparisons.

## 2. Results paragraph

> **Results.** Dense PGD was easy to spot: people picked the altered photo **74.0%** of the time (95% CI 64.9–81.5,
> p < 0.001). All four sparse attacks were much closer to chance:
>
> | Method | Spotted | 95% CI |
> |---|---|---|
> | CoCoGen-v2 (ours) | **60.6%** | 51.0–69.4 |
> | CoCoGen (paper) | 57.7% | 48.1–66.7 |
> | Released loop | 54.8% | 45.2–64.0 |
> | SAIF | 56.7% | 47.1–65.8 |
>
> After Holm correction, none of the four sparse attacks differs significantly from chance. For v2, p = 0.019
> uncorrected and 0.078 corrected. Pooled over all four, though, the sparse attacks are spotted slightly more often
> than chance (57.5%, 95% CI 52.7–62.1). So when shown next to the original they are **hard to see, not invisible**.
>
> Within the same people, the paper's CoCoGen, the released loop and SAIF were each spotted 16–19 points less often
> than PGD (sign test p = 0.024–0.029). For v2 the gap was 14 points (p = 0.090).
>
> **v2 was no easier to spot than the other sparse attacks.** It differed from them by +3 to +6 points, and every
> difference had p > 0.5. This holds even though v2 changes about **5× fewer pixels** than the paper's CoCoGen
> (5,666 vs 27,054).
>
> PSNR predicted visibility across all five attacks: the odds of spotting fell ×0.93 per +1 dB (z = −2.9). It did
> not predict visibility among the sparse attacks alone (z = −0.3). Between 40 and 44 dB, differences in PSNR did not
> become differences people could see. The main thing people noticed was dense versus sparse.
>
> The results hold in two robustness checks. A strict subset that also drops the fastest responder and a possible
> repeat taker gives v2 60.0% and PGD 74.0% (50 people). Including the author's answers gives v2 60.4% and PGD 74.5%
> (53 people).

## 3. Main table

| Method | k | PSNR (dB) | Pixels changed | Spotted (%) | 95% CI | p vs chance (Holm) |
|---|---|---|---|---|---|---|
| **CoCoGen-v2 (ours)** | 6000 | 41.7 | 5,666 | **60.6** | 51.0–69.4 | 0.078 |
| CoCoGen (paper) | 4310 | 40.5 | 27,054 | 57.7 | 48.1–66.7 | 0.211 |
| CoCoGen released loop | 4310 | 43.6 | 8,358 | 54.8 | 45.2–64.0 | 0.211 |
| SAIF (our re-implementation) | 6000 | 44.4 | 6,000 | 56.7 | 47.1–65.8 | 0.211 |
| PGD (dense) | all | 33.4 | 50,097 | **74.0** | 64.9–81.5 | < 0.001 |
| Attention check | – | 16.5 | all | 100.0 | 96.4–100 | – |

Setup:
- 52 valid participants (study author excluded), 104 trials per method.
- 2AFC: 50% = chance (people can't tell).
- ConvNeXt-B, ε = 8/255, 100% attack success.

## 4. Limitations

- **Sample.** A convenience sample of students reached through our contacts, not a random sample of the public.
- **Viewing conditions.** People used their own laptops and phones, with unknown brightness, distance and zoom. Phones
  show smaller images, and phone users failed attention checks more often: 7 of 19 phone users were excluded, against 1
  of 41 laptop users.
- **Few trials per person.** There were only 2 trials per method per person. The conclusions rest on pooled trials,
  and the study cannot separate the sparse attacks from each other.
- **Scope.** One model (ConvNeXt-B) and 16 images.
- **A hard test for the attacks.** Seeing the original side by side makes the change easiest to spot; one image shown
  alone would likely be harder to judge.
- **Sample size.** With about 104 trials per method, differences of less than about 15–20 percentage points between
  methods cannot be ruled out. "v2 is as hard to see as CoCoGen and SAIF" means we found no difference at this sample
  size.

## 5. Person B's final numbers (as on the slides)

Data: ImageNet-mini validation set, 200 images per set; ε = 8/255; budgets k count pixels.

### Reproduction (slide 3)

k = 4,310. We chose settings on one set and tested on four held-out sets of 200.

| Model | Paper | Ours (with the sign fix) |
|---|---|---|
| ConvNeXt-B | 100% · 44.2 dB | 99.9% · 40.6 dB |
| ViT-B/16 | 100% · 42.0 dB | 98.5% · 39.3 dB |

The update as printed (L1-normalised, no sign) succeeds only 3–5% of the time. Adding sign() gives 98.5–99.9%.

### Constraint leak (slide 5 and backup)

| Model | CoCoGen pixels changed (k = 4,310) | Change off the mask |
|---|---|---|
| ConvNeXt-B | 25,250 | 17.8% |
| ViT-B/16 | 41,849 | 36.1% |

v2 keeps 0% of its change off the mask.

### CoCoGen-v2 (slide 6)

Results on 400 images:

| Model | v2 setting | v2 success | v2 pixels changed | CoCoGen success | CoCoGen pixels changed |
|---|---|---|---|---|---|
| ConvNeXt-B | k = 6,000 | 99.4% | 5,781 | 100% | 25,250 |
| ViT-B/16 | k = 9,700 | 99.1% | 9,555 | 98.5% | 41,849 |

On 400 new images, v2 reaches 98.8% on ConvNeXt-B (k = 6,000) and 98.5% on ViT-B/16 (k = 9,700).

### Other attacks on ConvNeXt-B (slide 7)

Image quality as PSNR (higher = cleaner). The sparse attacks use k = 6,000.

| Attack | PSNR (dB) |
|---|---|
| SAIF (our re-implementation) | 45.2 |
| Sparse-PGD (official code, after our fix) | 42.9 |
| v2 (ours) | 41.6 |
| CoCoGen | 40.7 |
| PGD | 33.5 |
| Sparse-RS (no ε limit) | 14.1 |

### SAIF vs v2 vs v2-S (backup)

v2-S is v2 without the high-pass rule. Each cell gives success · PSNR · share of the change that is low-frequency.

| Model | SAIF | v2-S | v2 |
|---|---|---|---|
| ConvNeXt-B | 100% · 45.2 dB · 6.0% | 100% · 40.0 dB · 7.9% | 98.8% · 41.6 dB · 0% |
| ViT-B/16 | 99.7% · 43.8 dB · 15.2% | 100% · 39.7 dB · 16.6% | 85.9% · 41.7 dB · 0% |

### Robust models (slide 9 and backup; run by Shambhavi)

Success rates. v2 uses k = 9,700.

| Model | PGD | High-pass only, all pixels | CoCoGen | v2 |
|---|---|---|---|---|
| Salman2020 ResNet-50 | 73.4% | 33.9% | 45.2% | 25.0% |
| Liu2023 ConvNeXt-B | 65.6% | 26.1% | 21.7% | 13.7% |
| Singh2023 ViT-B | 61.9% | 27.4% | 18.7% | 10.0% |

Attacks limited to fine texture (high-pass only) reach only 26–34%, even when every pixel may change. On these models,
27–46% of CoCoGen's change leaks off its mask.

### Two bugs in the baseline code (backup)

- **Sparse-RS** crashed because it used tensors on the wrong device.
- **Sparse-PGD** left the model in training mode. Once fixed, its success on ConvNeXt-B rose from 81.8% to 100%.

## 6. One-line summary

With 52 people, dense PGD was spotted 74% of the time, but every sparse attack stayed near chance (55–61%).
CoCoGen-v2 is as hard to see as the paper's CoCoGen and SAIF, while changing 5× fewer pixels than the paper's version.
