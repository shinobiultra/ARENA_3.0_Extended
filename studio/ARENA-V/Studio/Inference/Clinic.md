# Did the model get better at seeing?

**Twelve minutes · pencil only.** A chest tube can accompany treatment for a pneumothorax, air in the space around a lung. The tube alone cannot tell you whether the air is still there. A report generator can see a tube and then read its own words about it.

[Gallent et al., §2.6.1 and §4.12](https://arxiv.org/html/2612.26318v1) study MAIRA-2. Given the image and earlier text, they subtract the log probability of a statement denying pneumothorax from that of a statement asserting it. Concept-invariant fine-tuning (CIFT) penalizes changes in this score when a four-dimensional tube-related subspace is projected out of the language model's residual stream. The control uses a random subspace of the same dimension.

**Predict.** Can a writer make fewer false calls without improving its ability to rank images? Sketch a change that would do it.

## 1 · What is a missed finding worth? · 4 min

[Table S15](https://arxiv.org/html/2612.26318v1#A3.T15) compares greedy reports across ten training seeds at step 300. Use these paired differences on cases whose reference reports state pneumothorax status.

| Image group | Outcome | CIFT minus control |
|---|---|---|
| Tube only | False call | −6.0 percentage points |
| Both findings | True call | −7.2 percentage points |

In a hypothetical population containing only these groups, a fraction p have both findings. Hold group rates fixed. A false call and a miss each cost one. Which model wins at p = .20 and .80? Find the switch.

<details><summary>Derive the switch</summary>

A stricter threshold could lower both rates while preserving the ranking. The first decrease saves errors. The second adds misses. CIFT changes error by −6.0(1−p) + 7.2p points, saving 3.36 points at .20 and costing 4.56 at .80. The sign switches at 6/13.2 = 5/11. This ignores uncertainty. Subtracting separately rounded group means can lose a tenth of a point.

</details>

## 2 · What was held at 50%? · 6 min

[Table S16](https://arxiv.org/html/2612.26318v1#A3.T16) thresholds the claim score from each model's own greedy report. Each threshold targets 50% sensitivity on selection patients, averaging the two pneumothorax groups equally. The following comparisons use separate reporting patients, one image per patient.

| Reporting sample | Tube-only images | Change in tube-only false calls, points (95% interval) |
|---|---:|---:|
| Prespecified | 295 | −2.1 [−8.1, +5.4] |
| Exploratory, tube named by the base model and ≥6 of 10 seeds in each arm | 79 | −14.9 [−29.7, −0.8] |

On the prespecified sample, true-call rates for pneumothorax alone and both findings were 41.2% and 54.0% for CIFT, 37.0% and 59.2% for control. Calculate achieved sensitivity. Which comparison belongs in the abstract? Would forcing a tube sentence in the opening, as in Figure 5A, answer the same question?

<details><summary>Defend a narrow claim</summary>

Reporting sensitivity averages 47.6% for CIFT and 48.1% for control. The 50% target applied during selection. Lead with the prespecified comparison. Its interval allows both improvement and harm. Equivalence needs a margin and a test. The exploratory restriction conditions on model behavior. Even there the change in within-tube ranking, measured by AUC, was −.029 [−.116, +.064]. Better discrimination remains unproven.

Forcing an opening tests sensitivity to earlier words under that intervention. How often the model writes those words spontaneously is a separate measurement. The score threshold and the natural decision to write a claim can also differ.

</details>

## 3 · Design a replication · 2 min

S15 covers 5,263 images from 2,178 reporting patients. How would you estimate uncertainty for a repeat of S16 on new patients and new training runs? Choose a primary comparison and a check for misleading gains.

<details><summary>Score two points</summary>

**One for sampling.** Sample one image per patient. Resample paired training seeds and patients within each group. Refit thresholds on resampled selection patients in every draw and evaluate on separate resampled reporting patients. Keep patient draws common across arms.

**One for the decision.** Freeze the tube-only contrast, sensitivity target and tolerable increase in misses before opening reporting data. Check both positive groups separately. Have independent reviewers blinded to arm adjudicate claims and discrepancies. Generated text alone cannot establish clinical benefit.

</details>

## Optional · Catch a change of population

S15 reports CIFT balanced accuracy 60.2% and natural accuracy 95.5%. There are 1,943 images with neither finding, 1,167 tube only, 1,347 pneumothorax only and 806 with both. Balanced accuracy averages the four **full-group** accuracies equally. Could weighting them by these panel counts give 95.5%? The conditional rates in question 1 use different subsets.

<details><summary>Bound the weighted average</summary>

Allowing for rounding, the accuracies sum to at most 4 × .6025 = 2.410. Each can reach one. Assign accuracy to the largest groups first, since moving any available mass from a smaller to a larger group increases the average. The upper bound is (1943 + 1347 + .410 × 1167)/5263 ≈ 71.60%.

The paper describes weighting by test shares. Ask for the exact target mix and the four full-group rates. Using the broader pooled cohort proportions from §S3.1, (225860,6526,6840,4084)/243310, the **invented** accuracies (.991,.80,.28,.337) give 60.2% balanced and 95.5% weighted to display precision. This leaves the actual weights unresolved. Compare the allocation argument in [Equity](../Equity/Walk.md).

</details>

**Tomorrow**, revisit [Reading G49](../Reading/G.csv) and contrast retaining a concept with relying on it. **In a week**, double the cost of a miss and recompute the switch. **In a month**, explain how a generator can reduce an incident rate by serving one group less often. Name the missing denominator.

<details><summary>Check the delayed transfer</summary>

The switch becomes 6/(6 + 14.4) = 5/17. Record incidents per delivered response, delivery per eligible request and incidents per eligible request by group. The last rate can fall entirely because service fell.

</details>

[Back to Inference](README.md)
