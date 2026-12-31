# Gallery archive · Examiner’s ruling

[Questions only](Defense.md) · [Local checks](../Checks/gallery.py)

<details><summary>Part I · Raw scores, 3 points</summary>

**Two points.** Additive scores give the same total for the two classes. Sort both lists. Identical sorted lists would give .50. Otherwise some mismatch is below the correct pair at rank $i$, forcing at least $i(n+1-i)\ge n$ losses. Hence $11/12$ is the raw ceiling and $23/24$ exceeds it.

**One point.** This excludes a score class under the exact pairing assumptions. It leaves template interactions, model selection, memorized metadata and many other mechanisms open. An interaction need not encode meaning.

</details>

<details><summary>Part II · Why rounding can increase AUC, 6 points</summary>

**Two points.** Number paintings from zero. Let the painting term be $.02i$ and text term $.49-.02j$. True matches score .49, ordinary mismatches .51 and the wraparound pair .27. Rounding produces exactly the stated data. Raw AUC is $11/12$. The eleven positive rows win all comparisons and the last ties all twelve. The result is $(132+6)/144=23/24$.

**Three points.** Every strict loss on the raw scores costs at least half a point under any common nondecreasing transformation. It can become a tie but never a win. Nonidentical raw distributions therefore cost at least $n/2$ points. Identical distributions remain identical. Thus $1-1/(2n)$ is an upper bound. For every $n\ge2$ choose $d=1/(2n)$, painting term $di$ and text term $.5-d/2-dj$. The true score is just below .5, ordinary mismatches just above and the wraparound score is $d/2$. This attains the bound. The 12-item example uses a different, equally valid spacing.

**One point.** A strictly increasing transformation preserves every order and tie. Monotonicity alone permits collapsing inconvenient losses. Ask whether a dashboard ranks full logits, quantized confidence bins or generated labels.

</details>

<details><summary>Part III · From a discrepancy to a complete feasibility test, 6 points</summary>

**Two points.** Choose B. The total can hide cancellation. The four-cycle has eight measured logits. Its discrepancy can move by at most $8(.02)=.16$. Even the smallest corrected gap is positive at .04. That one cycle suffices to reject the additive explanation. The six-cycle can absorb .24. At .025 the smaller cycle can absorb exactly .20 and both are feasible if individual errors vary freely inside their closed intervals. A shared unknown offset would give a different answer because it cancels.

**Two points.** Sum lower and upper bounds separately within each cycle for true scores and mismatched scores. The two intervals must intersect in **every** cycle. Any value between the summed bounds can be realized by interpolating between the vectors of lower and upper endpoints. This uses a Cartesian product of permitted errors. Mere marginal error bars need not describe the allowed joint set.

**Two points.** Choose score lists $g_i$ for correct pairs and $m_i$ for mismatches with equal sums in each cycle. For unknown painting and text terms $a_i,b_i$, use $g_i=a_i+b_i$ and $m_i=a_i+b_{i-1}$. Therefore $b_{i-1}-b_i=m_i-g_i$. Start with any $b_0$ and walk around the cycle. Equality of sums makes the last equation close. Set $a_i=g_i-b_i$. This constructive inverse proves sufficiency. It certifies compatibility with arbitrary additive component scores, not with a particular learned representation.

</details>

<details><summary>Part IV · Review decision, 5 points</summary>

Award one each for respecting the score scale, ruling out leakage from selection before making a generalization claim, specifying counterbalanced common inputs, naming a falsifier and using whole families for uncertainty.

**One defensible revision.** “The stored rankings discriminate these catalogue pairs. An additive raw scorer with rounding can reproduce the full recorded pattern. Our separate-prompt readout does not show that the generation process computed and suppressed a contradiction.”

**My first request** is one row-level table on untouched catalogue families under a frozen layer and score. Each family contains two images crossed with the same two reports and counterbalanced answer codes. Store stable IDs, exact template and pre-verdict token position, raw mismatch logit, displayed bin, probe score and emitted verdict including failures. Score raw logits within complete four-cell blocks before averaging. A repeatable excess above .50 after crossing nuisance metadata rules out a purely additive raw readout. A win only after binning or on the development prompt withdraws that inference. Use independent catalogue families for intervals. If curators or templates recur, hold out or account for those sources too. Inferring use by the generator would require a further causal test.

</details>

## Where to go next

- **17–20**, including the general upper bound and the inverse construction. Write the strongest possible rebuttal to your own review. Then test the same proof with a different alphabet and one missing pair.
- **12–16**. Follow the first failed step. For ranks use [pairing](Pairing.md). For latent versus observable scores use [information](Information.md). For sampling units use [crossed designs](Crossed.md). Retake with five and seven items, error .02 and gaps +.24 and −.24. At those sizes the first cycle still rejects and the second can absorb the gap.
- **Below 12**, or a causal claim from a probe alone. Build a three-item cycle by hand, try the [badge intervention](Support.md), and explain what data would change your conclusion in two sentences.

These bands are practice guidance, with no validation as a measure of expertise. Record the two probabilities against proof correctness using squared error. Two judgments cannot establish calibration.
