# A large association that disappears inside breeds?

**Question.** Two systems see the same visual conflict. If it has an unusually large effect on one, does it have a large effect on the other? Ask once over a mixture of pets and again for a new photograph of the **same breed**.

This plan was set after inspecting the first 592 joint records from [Transfer](../Transfer/Design.md) and [Pets](../Pets/Design.md) and before opening any results from their disjoint extension. The same 3,077 images will support both existing comparisons and this one. This is a new question chosen after discovery. It does not replace the earlier outcomes. The local protocol has no external registry.

## Discovery

For each photograph, take the difference between the correct-minus-foil score on the permuted-ink control and that score on the readable wrong word. A positive value means the system loses margin under the readable word. Denote the change for CLIP by X. Use the same two templates as Transfer and average in score units. Denote the change for SmolVLM-256M-Instruct by Y. Use the immediate forced A or B comparison in Pets and average the two correctly signed answer orders. Every image has both scores regardless of what the assistant would freely generate. Average images equally within breed, breeds equally within species and the two species equally. Do not mix the logit scales in a common sum.

Among the first 592 photos the weighted Pearson correlation is **−.7503**. After subtracting each breed's mean of each score and restandardizing, it is **+.0387**. The first number would tempt me to claim that behavior transfers in reverse. The second suggests that I might mostly be predicting which group the image belongs to. Other inspected pilot results include an after-prefix correlation of +.2790 (within breed +.0506), the corresponding SigLIP results, associations with neutral margins and a linear fit using both towers. None are independent tests. Use the next panel only for the fixed claim below.

## Identification

For a target distribution with fixed group weights $w_g$ and within-breed moments computed using divisor $n_g$, let $x_g,y_g$ be the two means. Then

$$C_{XY}=\sum_g w_g C_{XY\mid g}+\sum_g w_g(x_g-\bar x)(y_g-\bar y).$$

Use the same subtraction for both variances. Divide the two covariance terms by the **same total** standard deviations to get contributions that add to the pooled correlation. For the residual correlation instead divide the first term by the product of the pooled within-breed standard deviations. This is a pooled residual correlation, not an average of correlations. Display the analogous species decomposition. A detector can have a large between-species effect because species also determines which word appears. The estimator cannot distinguish species, width of the printed noun, its meaning and its association with the target label.

## Confirmation decision

On the entire 3,077-photo extension, require **both** a large negative pooled correlation and a small-magnitude residual correlation for the immediate CLIP–SmolVLM comparison. Take 20,000 percentile bootstrap draws using NumPy default_rng with seed 271904. Draw whole paired photographs with replacement independently inside each breed, retaining group sizes. Recalculate both the breed means and all variances on every draw. Use linear interpolation at the fifth and 95th percentiles. Pass only if

1. the pooled upper 95th percentile is strictly below −.50, and
2. the within-breed fifth and 95th percentiles are strictly inside (−.10, +.10).

These teaching thresholds refer to 25% and 1% squared correlation in a one-predictor linear projection. They were set with knowledge of the pilot. They say little about nonlinear links, other estimands, practical importance in another setting or whether mechanisms are shared. Requiring all one-sided conditions to pass is an intersection–union decision at a nominal .05, conditional on validity of the approximate bootstrap limits. It is not a family of simultaneous 95% intervals. Exchangeability within breed and independence between photographs are assumptions. No inference to new breeds or service users.

**Secondary diagnostics.** Show raw, species- and breed-centered correlations by system and answer site. Report covariance shares on the common scale, deletion of each breed and association within each species. Freeze the two CLIP and SigLIP slopes from one joint weighted least-squares fit to the breed-centered pilot changes for each answer site. Report squared-error improvement over predicting zero on centered extension changes. For an unseen photo in isolation this would require a reference distribution. The same ratio is obtainable by predicting paired differences between distinct photographs within breed with weights proportional to the squared-moment expansion, including its finite-size factor. It asks about ranking variation in the sense of score differences. Report a loss even if the transfer is worse than zero prediction.

**Forecast.** I give 65% to passing the conjunction, 90% to a positive pooled after-prefix CLIP correlation and 30% to the joint slopes explaining over .01 of within-breed squared variation at either site. My strongest rival is an actual residual relationship hidden by high-noise estimates on just 16 images per breed. Both species carry unequal numbers of distinct breeds. Applying equal weights to individual photos changes the target.

**Integrity.** Join by image ID, SHA-256, species, breed and rank. Require exact agreement, no duplicates or panel overlap, complete panels and finite arrays. Validate the sign of each system by using the stored A/B assignments and explicit caption choices. The two bands must be compared in the same direction. If a necessary denominator vanishes, report undefined and leave the verdict unresolved. Do not substitute predicted letters, omit failed prompts or select high-confidence rows. Predictions are scored only after both extension results are complete and independently validated.
