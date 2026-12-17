# CoCoGen final presentation: speaker script

Total: about 4 min 52 s (657 words, about 135 words per minute: a calm, steady pace).
Read the **Say** part. The **If asked** part is backup for the viva; don't read it out.

## Slide 1: Title  (~20 s, ends at 0:20)

Hi, I'm Arunya, and this is Shambhavi. Our project reproduces CoCoGen, a 2026 paper that says it can fool image classifiers with changes people can't see. Look at these two photos: one of them has been attacked. Keep a guess in mind for a moment.

*If asked:*
- Paper: Desai, Tiwari & Shinde, TMLR 2026.
- Answer: A is the attacked photo (CoCoGen-v2).

## Slide 2: What CoCoGen does  (~37 s, ends at 0:57)

Here's the answer: A was the attacked one. On the left is the original photo, and the model correctly says candy store. In the middle is the change CoCoGen adds, magnified twelve times. On the right is the attacked photo, and now the model gets it wrong. The change has three rules: it is tiny, it touches only a few pixels, and it is only fine texture. The paper claims this always works and that people can't see it. We tested both claims.

*If asked:*
- This example uses our v2: 5,680 of 50,176 pixels change, 41.4 dB PSNR.
- PSNR measures how different two images are; higher means cleaner.
- 'Fine texture only' = a high-pass filter removes low frequencies (cut-off tau = 25).

## Slide 3: Who did what  (~13 s, ends at 1:10)

We split the work. Shambhavi, Person A, ran ResNet-50, EfficientNet, two classic baselines and the robust models. I'm Person B: ConvNeXt, ViT, the other sparse attacks and the human study.

*If asked:*
- Person A (Shambhavi): reproduction on ResNet-50 and EfficientNet-B0, ViT hyperparameter study, C&W and DeepFool baselines, CoCoGen-v2 on her models, 3 RobustBench models.
- Person B (Arunya): reproduction on ConvNeXt-B and ViT-B/16, transferability, C&W, CoCoGen-v2 on these models, sparse-attack benchmark (SAIF, Sparse-PGD, Sparse-RS) with the two bug fixes, human study.

## Slide 4: Does it reproduce?  (~31 s, ends at 1:41)

First: does it reproduce? We wrote CoCoGen from the paper's equations and ran it on four ImageNet models. We chose settings on one set of images and tested on four others. The main claim holds: the attack works on 98.5 to 99.9 percent of images. But the images are 1.4 to 4.4 dB less clean than the paper reports. Still, they're about 7 dB cleaner than a normal attack, PGD.

*If asked:*
- k = 4,310 pixels, eps = 8/255, 40 steps; numbers are averages over 4 held-out sets of 200.
- The paper picked settings on the same images it reported on, so its 100% is guaranteed by construction.
- PGD reaches about 33 dB.

## Slide 5: Problem 1: update rule  (~33 s, ends at 2:14)

Getting there needed one fix. The update rule, as printed, divides the gradient by its total size, summed over 150 thousand values. So every step is tiny, the image barely changes, and only 3 to 5 percent of attacks work. MIM, the method CoCoGen builds on, uses the sign of the gradient instead, so each chosen value moves by a fixed step. With that one change we get 98.5 to 99.9 percent, matching the paper.

*If asked:*
- MIM = momentum iterative method, Dong et al. 2018.
- With the L1 division each entry is about 1/150,528, so the step moves pixels by about 1e-8; after 40 steps the change is still far inside the 8/255 budget.
- With sign(), each step moves by alpha = 2/255, so the budget is reached in 4 steps.

## Slide 6: Problem 2: breaks its rules  (~27 s, ends at 2:41)

The second problem is bigger. The rules say: a tiny change, only k pixels, and only fine texture. But the update goes mask, then filter, then clip. And the filter spreads the change back outside the chosen pixels. In this example, k is about 4,300 pixels, yet 23 thousand pixels change. So the attack does not actually follow its own rules.

*If asked:*
- Across models, 25-42 thousand pixels change, and 18-36% of the change lands outside the mask.
- Removing the filter made images 0.8-1.8 dB cleaner for us; the paper reports the opposite.

## Slide 7: CoCoGen-v2  (~31 s, ends at 3:12)

So we built CoCoGen-v2. It keeps the paper's loss, pixel selection and momentum, and changes only the last step. Instead of filter-then-clip, it moves to the nearest change that obeys all three rules at once. You can see the difference on the right: v2's change stays on the chosen pixels. Across all four models, v2 fools the model just as often, while changing 4 to 5 times fewer pixels.

*If asked:*
- Dykstra's algorithm alternates two exact steps (remove low frequencies on the chosen pixels; clip to plus or minus eps) with correction terms, for 30 rounds, and converges to the true nearest point.
- k = 6,000 pixels (9,700 on ViT); 400 held-out images per model; PSNR 39-42 dB, similar to CoCoGen; 0% of the change outside the mask.
- ResNet-50 and EfficientNet-B0 were run by Shambhavi.

## Slide 8: Other sparse attacks  (~24 s, ends at 3:36)

How does v2 compare with other sparse attacks? By PSNR, a standard image-quality score, SAIF, which we re-implemented from its paper, and Sparse-PGD look a little cleaner. But they are not limited to fine texture. And attacks with no size limit are clearly visible. So which one actually matters to people? We asked them.

*If asked:*
- Same budget for all: 6,000 pixels, eps = 8/255. Sparse-PGD and Sparse-RS use their official code. SAIF is our own re-implementation from its paper (Frank-Wolfe, 100 steps, pixel budget), so it may not match the authors' code exactly.
- 4-15% of SAIF's and Sparse-PGD's change is low-frequency; v2's is 0%.
- We fixed two bugs in the baseline code: Sparse-RS crashed (tensors on the wrong device), and Sparse-PGD left the model in training mode (81.8% -> 100% success once fixed).

## Slide 9: Human study  (~31 s, ends at 4:07)

52 people each saw the original and the attacked photo side by side, and picked the attacked one. 50 percent means they were just guessing. PGD was spotted 74 percent of the time. The sparse attacks, ours included, were spotted only 55 to 61 percent of the time: close to guessing, and none clearly better than another. And SAIF had the best PSNR but was no harder to spot.

*If asked:*
- My own answers are left out, because I built the study and know the attacks. With them (53 people) the numbers barely move: v2 60.4%, PGD 74.5%.
- 104 answers per method. 95% ranges: v2 51.0-69.4%, PGD 64.9-81.5%.
- After correcting for multiple tests, no sparse attack differs from 50% (v2 p = 0.078); PGD does (p < 0.001). All sparse attacks pooled: 57.5% (52.7-62.1).
- Within the same people, CoCoGen, SAIF and the released loop were spotted less than PGD (p = 0.024-0.029; v2 p = 0.090).
- Why is v2 slightly higher (61%)? Its range overlaps the others; the difference is not significant (v2 vs paper p = 0.56). v2's advantage is that it follows the rules exactly, not that it is less visible.
- 8 people failed an attention check and were excluded, 7 of them on phones. The released-code loop scored 54.8%.

## Slide 10: Robust models  (~28 s, ends at 4:35)

Shambhavi also tested three robust models, which are trained to resist attacks. On robust models, PGD still works two thirds of the time. But an attack limited to fine texture works only 26 to 34 percent of the time, even when it may change every pixel. So robust models rely on smooth shapes, and the fine-texture rule is what makes these attacks fail.

*If asked:*
- Models from RobustBench: Salman2020 ResNet-50, Liu2023 ConvNeXt-B, Singh2023 ViT-B-ConvStem; 2 sets of 200 images.
- Per model (Salman / Liu / Singh): PGD 73/66/62%, high-pass with all pixels 34/26/27%, CoCoGen 45/22/19%, v2 25/14/10%.
- On these models 55-57% of PGD's change is low-frequency.
- Why is v2 the weakest here? It is the only attack that obeys the fine-texture rule exactly, and that rule is exactly what robust models ignore. CoCoGen does better partly because it breaks the rule: on these models 27-46% of its change leaks outside its mask. So this is a limit of the threat model, not a bug in v2.
- Rerun with our bug fixes (2 x 200 images): Sparse-PGD 42/24/22% and SAIF 57/34/33% (6,000 pixels), v2 with 20,000 pixels 33/20/18%. All far below PGD. Only Salman2020 changed (it uses BatchNorm, so the training-mode bug mattered).

## Slide 11: What we learned  (~17 s, ends at 4:52)

To sum up. CoCoGen reproduces, with a sign fix. Its update breaks its own rules. Our v2 follows them, with far fewer pixels. Sparse attacks are hard for people to see, and robust models resist them. Thank you.

*If asked:*
- Next steps: a larger human study with more photos per person, and a perceptual score that predicts visibility better than PSNR.
