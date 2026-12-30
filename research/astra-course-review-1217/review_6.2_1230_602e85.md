# Astra 6.3 Ultra on 6.2, 2026-12-30, commit 602e85bce

**7/10 — Rework.** Part 4 now has a genuinely memorable reversal, but the learner is handed its implementation, and several conclusions outrun the evidence.

### Must fix

1. **TEXT/TEST — `master_6_2.py:1300,1367,1424–29,1493–97`.** Separate the three questions precisely.
   - **Feature 16’s words:** 0/76 beat it, but 19/76 move the score by more than one. The one-in-six argument requires exchangeability, which choosing feature 16’s words breaks.
   - **Everyone’s own words:** excellent control. 45/76 features and 73/200 random directions beat it. Even random directions get a positive direct contrast by construction. Survival through later layers is empirical.
   - **Prompt-chosen words:** the fairest common target, although feature selection and word selection share discovery data. Report 10th/77, versus expected rank 39 under exchangeability and first for a perfect winner. Replace “isn’t special” and “push towards technical text” with the measured twelve-token result. The bootstrap conditions on the selected feature and words.

2. **TEXT/TEST — `master_6_2.py:1555–64`.** The 27 silent ablations must score zero. The remaining 49 differ in activation magnitude and location. Ablation changes feature-selected words by −0.353 but prompt-selected words by **+0.034**. This undermines “part of what makes the prompts technical.” Remove that claim and the additive explanation of the remaining gap. The sixfold comparison also changes prompt class and intervention size.

3. **TEXT/TEST — `master_6_2.py:530–34,772–81,897`.** I tested a binary detector for any lowercase word appearing exclusively in technical discovery prompts. It scores **1.000 AUC on both held-out and quiz sets**, versus 0.904 for feature 16 and 0.5 expected randomly. Against near misses it scores 0.55 versus the feature’s 0.899. Teach that distinction. Also, 266 guaranteed zero ties imply at most 82.125% strict wins, despite 0.904 AUC.

4. **CODE — `master_6_2.py:40–44,970,1167,1319–1406`.** The opener spoils detection, writing, steering and ablation. Start with the Python and lantern prompts. Loading and reconstruction delay the phenomenon, attribution supplies its own solution, and the dose exercise amounts to a loop. Unlike 1.2’s induction ablation, the central comparison is supplied wholesale. Have learners implement the fixed-word versus own-word comparison and explain beforehand why random directions might succeed. Include this as the missing noncoding exercise.

5. **TEXT/TEST — `tests.py:61–77,95–102,124–143,184–231`.** Confirmed accepted wrong answers include scalar-centred FVU, selecting by positive mean alone, ignoring the permutation seed, absolute decoder directions in ablation, replacing the residual with the steering vector, and unsigned activation shifts. Add unequal coordinate means, a high-both-classes distractor, different seeds, signed directions, nonzero residuals and decreasing rates. Tie-blind AUC and late-bound coefficient closures correctly fail.

6. **CODE — `master_6_2.py:1735–55,1857–89,1977–84,2129`.** Part 5 reveals both Q4 answers. Move those outputs into its reveal. Saved keys otherwise agree. Use these replacement edges:

   | Question | Edges | Key |
   |---|---|---|
   | Q2 | −0.80, −0.25, 0.25, 0.80 | a |
   | Q3 | −0.26, −0.10, −0.02, 0.02 | b |

   Verified **d/a/b/e/c**, maximum constant score **5/20**. Nearest margins are 0.32 and 0.078 respectively. Update reveals and remove `tests/test_quiz_calibration.py:53` exemption. Copying Q1/Q4, reversing Q2, halving Q3 and doubling Q5’s previous increase currently earns 22/22.

7. **TEXT/TEST — `master_6_2.py:1011,1367,1560,1720,2052`.** Label 183 as a layer-13 RMS proxy. Feature 249 trails by 0.11. Two ablations raise the target **by over 0.1**. Feature 475 fires at 0.2%. Perplexity increases grow 10×, 2.65×, 2.09×.

### Optional

**`home.png` is close to a signature figure.** The reversal reads quickly. For induction-stripe immediacy, plot a direction-by-word-set heatmap from `moved`, highlighting the diagonal and feature 16’s column. No additional forwards needed.

**Checks:** Read R9, 1.2 exercises, diff, learner notebook before solutions, page, saved outputs and all 12 PNGs. Ran CPU lexical, scoring and mutation probes. No edits, model execution or preservation audit.