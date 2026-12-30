# Before taking an offset to a new benchmark

The [earlier paired criterion](Design.md) failed on 3,077 images. At a threshold tuned to those same images, the blank-trained CLIP observer reaches about 83% in sample. The original threshold gives vastly different rates for cat and dog images. Can an offset learned on that extension work on a genuinely different panel? Could it improve the minimum of the two species' rates?

**A follow-up frozen while a separate study runs.** Learn on all 3,077 extension records. Use *only* the two natural endpoints of each [Coalitions evaluation display](../Coalitions/Design.md) on the 148 new trainval photos to test. No hybrid scores. We have seen two practice photos and the group's discovery statistics on other photos. The evaluation run started before writing this follow-up. We have not accessed its scores. These same images assess the head hypothesis. The new decision has no effect on that test.

## Three rules

1. **Original.** Keep zero threshold on the centered CLIP image-centroid score.
2. **Mean.** Maximize paired accuracy using equal species weights then equal weights per breed and uniform weights within each breed.
3. **Minimum.** Maximize the lower of the two species accuracies, each giving breed means equal weight. Break ties by the highest mean. For the mean rule, use the highest minimum as a secondary criterion. For any remaining ties take the leftmost open threshold interval between consecutive distinct relevant edge values in increasing order. Include the two infinite tails. Use the arithmetic midpoint for a bounded interval, or one score unit outside the extreme value for an unbounded interval. Require the candidate to lie strictly inside the interval. Use exact integer comparisons for both objectives on the fitting panel, which has very unequal cell sizes. A single fixed threshold acts on **each** presentation separately. No paired inference at prediction time.

Freeze the numeric thresholds before looking at evaluation scores. The extension used FP16 storage and renormalization for the alternate observer. Coalitions scores this observer from the live normalized FP32 feature before storing the score as FP32. That difference belongs in the transfer question. In particular a threshold that depends on a very narrow gap may generalize poorly.

## Decision and forecasts

For **the minimum rule**, require that the worse standardized species rate beats the original worse species rate by at least 15 percentage points on each display, with a decrease of at most two percentage points in the overall standardized rate on either display. No bootstrap, significance level or use of the held labels to adjust a threshold. This concerns two fixed rosters and a repeat of each test photo with another location, occlusion and case. Show each cell, the minimum, the mean and the raw counts on both displays, all rules. Also report the pairs of gains and losses for the worse species under the original rule. Do not mask a switch in which species is worse.

I give .55 to the conjunction, .70 to the fitted mean rule exceeding .80 in mean on the original display and .40 to the minimum rule improving the worst outcome more than the mean rule on both displays. A system can improve its worst observed group at cost to another group. A deep limitation of this analogy is that the two categories here are target labels. The ethics and causal meaning of sensitive human attributes are different. Transfer the measurement questions, not a normative conclusion about fairness.

**Reference implementation.** [Integer sweep and checks](calibrate.py). The development ceiling on the native captions has a separate exact audit using the same routine.
