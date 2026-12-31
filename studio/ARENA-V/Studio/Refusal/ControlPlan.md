# When does a sham direction move the score?

A control for [the refusal experiment](../Atlas/Handbook.md#9-1-first) would shuffle complete examples across missing ones and recompute a difference of means. On equally weighted pairs this can only recover the same vector. On groups with different weights, permuting within a group of equal weights also preserves it. A more plausible control flips each pair's sign before averaging. Should that solve the problem?

This is a numerical stress test on **printed words in CLIP**. It is an exploratory reuse of [known fitting data and evaluation photos](../Erasure/README.md). It can diagnose the proposed control. No row measures refusal. We set these comparisons before computing their values. All choices reflect prior knowledge of the data and the fitted direction. No test set was newly reserved for this question.

## Fix the intervention

For each of 1,776 fitting images let $D_i=x_{i,C}-x_{i,D}$ be the CLIP displacement from DOG to CAT. Keep the 37 breeds at 48 photos each, the weights $w_i$ of the earlier experiment, and the same mean $\mu$, scalar reader $u$ and $d=\sum w_iD_i$. Each proposed unit direction $q$ replaces $x$ by

$$x-q q^\top(x-\mu).$$

This matches the operator and its norm. It does not match the amount of movement on a particular photo. Compare the absolute cosine with $d$, the fraction of the fitted printed contrast removed $F=(u^\top q)(q^\top d)/(u^\top d)$ and the **weighted rate of both displays identifying the animal** on the 857 evaluation photos. Preserve the ties-as-errors rule, equal species weight and equal breeds within species. Quantify the same rate on each of the 444 calibration photos so we can test what selecting the most effective control on calibration buys on evaluation. Include the fitted and unedited values for orientation.

## Controls

Use 1,024 draws per family. For separate reproducible random streams use NumPy default_rng with seeds 6101 through 6104 respectively. Use the existing photo order and increasing breed ID.

1. An isotropic Gaussian vector.
2. Independent fair signs on individual weighted differences. Draw `2*rng.integers(0,2,(1024,1776))-1`.
3. Independent fair signs by breed. Draw as in 2 with 37 columns, apply the breed's sign to all its members.
4. Force a 24/24 split of signs within each breed. In each breed draw a [1024,48] array with `rng.random`. Select the smallest 24 entries of each row for $-1$ using a stable sort. Set all other signs to $+1$.

Normalize each result **after** averaging. If the norm is below $10^{-12}$, count the failed construction and abstain from ranking it. Compare each family by median, 95th percentile, fraction with $F\ge .5$ and the performance of its calibration winner. Ties in calibration go to the earlier draw. Do not select on evaluation. Keep the two validation roles separate. Check the exact projected second-moment share before normalization against the ratio of Monte Carlo means.

**Bets.** I expect at least 5% of the single-photo sign draws to remove half the fitted contrast and a higher fraction under breed signs. I expect at most 1% under exact within-breed balance and none in the Gaussian sample. I give 60% to at least one sign-based calibration winner getting within ten points of fitted orthogonal removal on evaluation. No fraction of these deliberately chosen controls is an inferential p-value. In particular, observed word assignments are not known to be exchangeable under a zero-effect null. In the actual refusal setting a different sign, grouping, norm constraint or score can behave very differently.
