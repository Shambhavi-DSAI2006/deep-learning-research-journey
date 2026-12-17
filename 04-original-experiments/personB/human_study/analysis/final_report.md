# Human imperceptibility study: final results (ConvNeXt-B, Person B)

Collected 16 Dec 2026, 11:30-18:05, through a self-hosted web page. **61 people took part; 52 passed every attention check and form the main analysis set**; 8 were excluded for failing a check and 1 project member (P36) was left out.

**Task (two-alternative forced choice).** Each screen shows the same photo twice: one is the original, the other has an adversarial perturbation. The participant clicks the photo that has something added and rates confidence (1 = guess, 3 = sure). Picking the altered photo 50% of the time means people cannot tell which is which; 100% means it is always seen.

**Stimuli.** 16 ImageNet validation images that ConvNeXt-B classifies correctly, each attacked by five methods at eps = 8/255 (Top-k mask with high-pass tau = 25 for the CoCoGen variants), every attack succeeding (100% ASR). Six heavy-noise attention checks (+-40/255, 16.5 dB). Pool: 80 attack pairs + 6 checks.

**Procedure.** One practice screen with feedback (not scored), then 12 scored screens per person: 2 per method on different photos plus 2 attention checks, in random order with random left/right placement. The first participant took an earlier 86-screen version (6 checks, one miss allowed).

**Exclusion.** Anyone who missed an attention check (with 6 checks: more than one) is excluded, because those checks are impossible to miss when paying attention. A project member who took the study is also left out of every analysis, because they built the stimuli and know what the attacks look like.

Main set: 52 people (40 laptop/desktop, 12 phone), 520 attack trials (104 per method). Median time 1.7 min per person.

Excluded: 8 (7 phone, 1 laptop): P02 (4/6 checks), P06 (0/2 checks), P08 (0/2 checks), P11 (0/2 checks), P16 (1/2 checks), P18 (1/2 checks), P32 (1/2 checks), P58 (1/2 checks).

## 1. Main result: how often people spotted each attack

| Method | k | Mean PSNR (dB) | Mean pixels changed | Trials | Spotted % | 95% CI (Wilson) | 95% CI (by person) | p vs 50% | p (Holm) | Mean confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| CoCoGen-v2 (ours) | 6000 | 41.7 | 5,666 | 104 | **60.6** | 51.0-69.4 | 50-71 | 0.019 | 0.078 | 2.14 |
| CoCoGen (paper) | 4310 | 40.5 | 27,054 | 104 | **57.7** | 48.1-66.7 | 49-66 | 0.070 | 0.211 | 2.02 |
| CoCoGen released loop | 4310 | 43.6 | 8,358 | 104 | **54.8** | 45.2-64.0 | 44-65 | 0.189 | 0.211 | 1.96 |
| SAIF | 6000 | 44.4 | 6,000 | 104 | **56.7** | 47.1-65.8 | 46-66 | 0.101 | 0.211 | 1.96 |
| PGD (dense) | all | 33.4 | 50,097 | 104 | **74.0** | 64.9-81.5 | 64-83 | <0.001 | <0.001 | 2.30 |
| Attention check | - | 16.5 | all | 104 | **100.0** | 96.4-100.0 | - | <0.001 | - | 2.89 |

All four sparse attacks pooled: 239/416 = 57.5% (95% CI 52.7-62.1).

## 2. Paired comparisons (within the same people, exact sign test)

| Comparison | People | Mean difference (pp) | First higher / second higher / tie | p |
|---|---|---|---|---|
| CoCoGen-v2 (ours) vs PGD (dense) | 52 | -13.5 | 12 / 23 / 17 | 0.090 |
| CoCoGen-v2 (ours) vs SAIF | 52 | +3.8 | 20 / 17 / 15 | 0.743 |
| CoCoGen-v2 (ours) vs CoCoGen (paper) | 52 | +2.9 | 15 / 11 / 26 | 0.557 |
| CoCoGen-v2 (ours) vs CoCoGen released loop | 52 | +5.8 | 16 / 15 / 21 | 1.000 |
| CoCoGen (paper) vs PGD (dense) | 52 | -16.3 | 8 / 21 / 23 | 0.024 |
| SAIF vs PGD (dense) | 52 | -17.3 | 8 / 21 / 23 | 0.024 |
| CoCoGen released loop vs PGD (dense) | 52 | -19.2 | 9 / 22 / 21 | 0.029 |

Negative = the first method was spotted less often. Each person saw 2 trials per method, so per-person rates are 0, 50 or 100% and many pairs tie; the test is conservative.

## 3. Does lower image distortion (higher PSNR) mean harder to see?

Trial-level logistic regression of spotted (0/1) on the PSNR of the altered photo:

- all five attacks: odds of spotting change by x0.934 per +1 dB (slope -0.069, 95% CI -0.115 to -0.023, z = -2.92);
- sparse attacks only (PGD removed): slope -0.014 (95% CI -0.121 to +0.092, z = -0.26).

## 4. Robustness checks

Strict set = main set minus anyone flagged as a possible repeat taker or very fast (median under 3 s per screen): 2 removed (P24 very fast, P39 possible repeat), 50 remain.

| Method | Main set | Strict set | Laptop/desktop | Phone | Confident answers only (3 = sure) |
|---|---|---|---|---|---|
| CoCoGen-v2 (ours) | 60.6 (n=104, p=0.019) | 60.0 (n=100, p=0.028) | 62.5 (n=80, p=0.016) | 54.2 (n=24, p=0.419) | 57.1 (n=42, p=0.220) |
| CoCoGen (paper) | 57.7 (n=104, p=0.070) | 57.0 (n=100, p=0.097) | 61.3 (n=80, p=0.028) | 45.8 (n=24, p=0.729) | 75.7 (n=37, p=0.001) |
| CoCoGen released loop | 54.8 (n=104, p=0.189) | 55.0 (n=100, p=0.184) | 53.8 (n=80, p=0.288) | 58.3 (n=24, p=0.271) | 46.7 (n=30, p=0.708) |
| SAIF | 56.7 (n=104, p=0.101) | 58.0 (n=100, p=0.067) | 58.8 (n=80, p=0.073) | 50.0 (n=24, p=0.581) | 51.5 (n=33, p=0.500) |
| PGD (dense) | 74.0 (n=104, p=<0.001) | 74.0 (n=100, p=<0.001) | 73.8 (n=80, p=<0.001) | 75.0 (n=24, p=0.011) | 84.6 (n=52, p=<0.001) |

Exclusions by device: phone 7 of 19 phone users excluded vs laptop 1 of 41.

## 5. Per image (spotted % per method, main set; about 6-7 trials per cell)

| Image | CoCoGen-v2 (ours) | CoCoGen (paper) | CoCoGen released loop | SAIF | PGD (dense) |
|---|---|---|---|---|---|
| 0 | 57 (7) | 75 (8) | 57 (7) | 71 (7) | 67 (3) |
| 1 | 30 (10) | 50 (6) | 60 (5) | 38 (8) | 70 (10) |
| 2 | 60 (5) | 25 (4) | 50 (4) | 67 (9) | 75 (8) |
| 3 | 57 (7) | 88 (8) | 71 (7) | 25 (8) | 40 (5) |
| 4 | 40 (5) | 50 (14) | 14 (7) | 60 (5) | 60 (5) |
| 5 | 50 (4) | 50 (6) | 62 (8) | 40 (5) | 71 (7) |
| 6 | 50 (8) | 40 (5) | 33 (6) | 100 (6) | 50 (6) |
| 7 | 33 (9) | 60 (5) | 40 (5) | 50 (4) | 50 (4) |
| 8 | 83 (6) | 50 (8) | 67 (6) | 57 (7) | 33 (3) |
| 9 | 86 (7) | 100 (2) | 100 (5) | 62 (8) | 92 (12) |
| 10 | 80 (5) | 50 (4) | 67 (9) | 50 (10) | 100 (5) |
| 11 | 88 (8) | 100 (6) | 75 (8) | 40 (5) | 100 (4) |
| 12 | 71 (7) | 100 (3) | 0 (5) | 60 (5) | 100 (7) |
| 13 | 100 (6) | 50 (6) | 100 (6) | 80 (5) | 100 (8) |
| 14 | 50 (2) | 46 (13) | 33 (6) | 67 (9) | 62 (8) |
| 15 | 50 (8) | 33 (6) | 40 (10) | 33 (3) | 67 (9) |

## 6. Participants (anonymised)

| ID | Device | Checks | Attacks spotted | Minutes | Median s/screen | Valid | Notes |
|---|---|---|---|---|---|---|---|
| P01 | laptop/desktop | 2/2 | 7/10 | 1.5 | 4.2 | yes |  |
| P02 | phone | 4/6 | 46/80 | 17.7 | 3.4 | no |  |
| P03 | laptop/desktop | 2/2 | 6/10 | 2.2 | 9.7 | yes |  |
| P04 | laptop/desktop | 2/2 | 5/10 | 1.3 | 5.2 | yes |  |
| P05 | laptop/desktop | 2/2 | 7/10 | 1.4 | 6.1 | yes |  |
| P06 | phone | 0/2 | 5/10 | 0.5 | 1.8 | no | very fast |
| P07 | phone | 2/2 | 6/10 | 0.8 | 3.6 | yes |  |
| P08 | laptop/desktop | 0/2 | 5/10 | 1.5 | 5.4 | no |  |
| P09 | laptop/desktop | 2/2 | 5/10 | 2.2 | 7.9 | yes |  |
| P10 | laptop/desktop | 2/2 | 6/10 | 1.3 | 6.2 | yes |  |
| P11 | phone | 0/2 | 4/10 | 2.8 | 10.0 | no |  |
| P12 | phone | 2/2 | 6/10 | 4.0 | 8.7 | yes |  |
| P13 | laptop/desktop | 2/2 | 2/10 | 1.5 | 8.3 | yes |  |
| P14 | phone | 2/2 | 8/10 | 1.2 | 6.1 | yes |  |
| P15 | laptop/desktop | 2/2 | 5/10 | 1.8 | 8.5 | yes |  |
| P16 | phone | 1/2 | 4/10 | 1.5 | 5.1 | no |  |
| P17 | laptop/desktop | 2/2 | 8/10 | 6.5 | 21.8 | yes |  |
| P18 | phone | 1/2 | 7/10 | 4.2 | 15.1 | no |  |
| P19 | phone | 2/2 | 5/10 | 0.7 | 3.4 | yes |  |
| P20 | phone | 2/2 | 6/10 | 2.2 | 6.3 | yes |  |
| P21 | laptop/desktop | 2/2 | 5/10 | 1.5 | 7.2 | yes |  |
| P22 | laptop/desktop | 2/2 | 4/10 | 0.8 | 3.4 | yes |  |
| P23 | laptop/desktop | 2/2 | 7/10 | 2.9 | 9.3 | yes |  |
| P24 | laptop/desktop | 2/2 | 4/10 | 0.4 | 2.2 | yes | very fast |
| P25 | laptop/desktop | 2/2 | 8/10 | 1.2 | 5.8 | yes |  |
| P26 | laptop/desktop | 2/2 | 7/10 | 3.5 | 9.1 | yes |  |
| P27 | phone | 2/2 | 5/10 | 2.1 | 7.4 | yes |  |
| P28 | laptop/desktop | 2/2 | 6/10 | 1.7 | 5.5 | yes |  |
| P29 | laptop/desktop | 2/2 | 8/10 | 2.8 | 6.9 | yes |  |
| P30 | laptop/desktop | 2/2 | 3/10 | 3.0 | 13.8 | yes |  |
| P31 | laptop/desktop | 2/2 | 9/10 | 5.6 | 18.9 | yes |  |
| P32 | phone | 1/2 | 6/10 | 1.3 | 5.2 | no |  |
| P33 | laptop/desktop | 2/2 | 8/10 | 0.9 | 4.6 | yes |  |
| P34 | laptop/desktop | 2/2 | 5/10 | 1.6 | 6.4 | yes |  |
| P35 | laptop/desktop | 2/2 | 6/10 | 2.1 | 6.0 | yes |  |
| P36 | laptop/desktop | 2/2 | 7/10 | 1.3 | 6.9 | yes | project member |
| P37 | laptop/desktop | 2/2 | 7/10 | 4.2 | 15.3 | yes |  |
| P38 | phone | 2/2 | 7/10 | 3.5 | 7.5 | yes |  |
| P39 | laptop/desktop | 2/2 | 8/10 | 2.4 | 7.7 | yes | possible repeat |
| P40 | phone | 2/2 | 6/10 | 1.4 | 4.1 | yes |  |
| P41 | laptop/desktop | 2/2 | 5/10 | 1.1 | 4.9 | yes |  |
| P42 | phone | 2/2 | 7/10 | 1.9 | 8.7 | yes |  |
| P43 | laptop/desktop | 2/2 | 6/10 | 1.4 | 6.3 | yes |  |
| P44 | laptop/desktop | 2/2 | 8/10 | 3.4 | 8.7 | yes |  |
| P45 | laptop/desktop | 2/2 | 3/10 | 2.2 | 7.7 | yes |  |
| P46 | laptop/desktop | 2/2 | 5/10 | 2.4 | 10.2 | yes |  |
| P47 | laptop/desktop | 2/2 | 6/10 | 0.9 | 3.8 | yes |  |
| P48 | laptop/desktop | 2/2 | 8/10 | 2.1 | 6.7 | yes |  |
| P49 | laptop/desktop | 2/2 | 7/10 | 1.4 | 5.5 | yes |  |
| P50 | phone | 2/2 | 2/10 | 4.1 | 18.7 | yes |  |
| P51 | laptop/desktop | 2/2 | 6/10 | 1.0 | 4.9 | yes |  |
| P52 | laptop/desktop | 2/2 | 6/10 | 1.6 | 6.5 | yes |  |
| P53 | laptop/desktop | 2/2 | 7/10 | 2.3 | 10.5 | yes |  |
| P54 | laptop/desktop | 2/2 | 7/10 | 1.2 | 5.6 | yes |  |
| P55 | laptop/desktop | 2/2 | 5/10 | 1.1 | 3.5 | yes |  |
| P56 | laptop/desktop | 2/2 | 7/10 | 2.1 | 7.4 | yes |  |
| P57 | phone | 2/2 | 7/10 | 3.1 | 7.1 | yes |  |
| P58 | phone | 1/2 | 4/10 | 1.0 | 2.0 | no | very fast |
| P59 | laptop/desktop | 2/2 | 9/10 | 2.1 | 7.7 | yes |  |
| P60 | laptop/desktop | 2/2 | 7/10 | 1.3 | 5.1 | yes |  |
| P61 | phone | 2/2 | 3/10 | 1.5 | 6.7 | yes |  |

## 7. Limitations

- Convenience sample of students reached through the authors' contacts, not a random sample of the public.
- Uncontrolled viewing: own screens (laptops and phones), unknown brightness, distance and zoom. Phones show the images smaller, and phone users failed attention checks more often.
- Only 2 trials per method per person, so per-person estimates are coarse; conclusions rest on the pooled trials.
- One model (ConvNeXt-B) and 16 images; perturbations were not re-tuned per image for visibility.
- Side-by-side comparison with the original is the hardest possible test for an attack. Seeing one image alone (as in a real deployment) would likely give lower detection.
- With about 106 trials per method, the study can detect differences of roughly 15-20 percentage points between methods; smaller differences cannot be ruled out.
