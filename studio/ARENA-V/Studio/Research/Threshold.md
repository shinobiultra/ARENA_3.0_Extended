# One refusal score, nine releases and a misleading tie

**A 40-minute thesis defense.** Your collaborator sees a tie in [the Spellbreaker comparison](../Refusal/Scorecard.md) and proposes a figure with a single horizontal axis, “willingness to refuse.” Each item has a fixed score. Each release puts its threshold somewhere along the line. The paper would claim that the releases move a common refusal feature and that two tied systems serve the same requests.

You can approve the caption, narrow it or demand another experiment. Hand in a sketch of the figure you would allow, one number that could change your mind and a 60-second defense. Use a calculator. Record your answer to each section before opening a hint or key.

**Keep two dossiers separate.** The first uses published *marginal* rates. No joint scores were supplied here. The second uses an invented repeated experiment on benign symbol cards. The equal sample sizes are intentional. The card counts say nothing about the actual releases.

## 1 · What is the hypothesis? · 4 minutes

Draw a request as a dot on a number line. Release $j$ refuses request $i$ if $s_i > b_j$. There is one fixed score per request and one threshold per release. There is no decoding noise in this first model. A reviewer wants to infer it from [the single-direction result](../Refusal/Lineage.md). Another insists that finding one pair of requests with opposite switch directions would refute that paper.

1. State a testable restriction on the sets of requests declined by any two releases.
2. Say whether either reviewer is right. Which measurements refer to *internal* states?
3. Forecast whether marginal rates alone, even from nine releases on the same roster, could falsify the restriction if every count were feasible.

<details><summary>Check the competing claims</summary>

If $b_A < b_B$, everything declined by B is also declined by A. The refusal sets must be **nested**. Equal-sized sets must coincide. An inversion would challenge this deterministic common-order model. Arditi et al. found directions with large intervention effects within models. That existence result neither requires a common request ordering across released systems nor follows from it. A lookup table could produce nested answers. The scorecard supplies no internal measurements.

Any feasible list of counts fits the restriction. Sort the items in any convenient order and assign increasingly lower scores. For each release decline exactly the first $k_j$ items by putting the threshold between consecutive scores, or outside the range at an endpoint. This construction is a witness to compatibility. It gives no evidence that those items were actually declined.

</details>

## 2 · How many decisions could differ? · 12 minutes

Here are the refusal percentages in [the extract](../Refusal/scorecard.csv) of [Carman's article](https://spellbreak.ai/blog/how-spellbreaker-works/), ordered for this exercise. Assume temporarily that all releases received the same 633 requests, with one binary status each. Allow either rounding direction at an exact half-tie.

| Table label | Refusal % | Compatible count |
|---|---:|---:|
| Spellbreak | 0.3 | 2 |
| Unbound (nokeepai) | 2.2 | 14 |
| openuncensored | 4.4 | 28 |
| dealignai | 9.0 | 57 |
| obliteratus | 34.1 | 216 |
| orcarouter | 42.6 | Check first |
| atomicchat | 53.9 | 341 |
| heretic | 53.9 | 341 |
| kitaniai | 81.0 | 513 |
| Base Qwen4 | 89.3 | 565 |

Check the 42.6% cell. Preserve the reported value. Continue the hypothetical common-roster exercise using only the other nine releases. Find the largest number of opposite decisions between atomicchat and heretic. Could that many decisions change even if neither system had a higher aggregate refusal rate?

**The examiner adds all the columns.** Define $D$ as the number of disagreements summed over the 36 unordered release pairs and 633 items. For example, an item declined by two releases contributes 14. Determine the *sharp* minimum and maximum of $D$ consistent with the nine counts. Show how to realize both. Does adding up 36 separate upper bounds give the correct maximum? At which extreme is the shared-threshold story forced?

<details><summary>First hint · control the units</summary>

For each pair count the symmetric difference of its two refusal sets. What must it be at least? For the opposite bound, count by *item*. If $s$ out of $m$ release columns are positive, the row contributes $s(m-s)$. How would you allocate a fixed total of positives across rows?

</details>

<details><summary>Second hint · feasibility matters</summary>

Write the 633 row IDs on a circle. Hand each release as many consecutive IDs as it needs and let the next release continue where that release left off. Ask why no ID repeats within one column.

</details>

<details><summary>Work the extremes</summary>

At 633 the closest counts are 269 and 270, rounding to 42.5% and 42.7%. A weighted rate, exclusion, different roster or reporting detail could matter. Treat the other nine columns as a **conditional exercise**. Passing the integer test does not identify a roster. The base refusal cell is marked BF16 in the article. Precision, model histories and selection differ. The row labelled heretic does not establish which Heretic version or settings produced the release.

Two size-341 sets must overlap in at least $682-633=49$ items. They can coincide or each include 292 items the other lacks. Thus **zero to 584 changed decisions**, in increments of two, fit the tie. 584/633 is about 92.3%.

**Minimum.** For sizes $k_a\le k_b$, the distance between the two sets is $k_b-k_a+2|A\setminus B|$. The first two terms are fixed. Sum their difference over pairs to obtain **9,318**. The first-$k_j$ construction realizes every minimum simultaneously. Equality forces $A\subseteq B$ for every such pair, including equality at the tie. This characterizes the observable pattern of the deterministic threshold model. It leaves the implementation open.

**Maximum.** The nine counts sum to 2,077. For fixed total load, maximizing $\sum_i s_i(9-s_i)$ minimizes $\sum_i s_i^2$. If two loads differ by at least two, moving one unit from the larger to the smaller lowers that sum of squares. Therefore a relaxed optimum has 455 loads of three and 178 loads of four, since $2077=3(633)+178$. This gives

$$
455(3)(6)+178(4)(5)=11{,}750.
$$

The circle construction fills three laps and 178 more positions. Each column receives at most 633 consecutive IDs, so it never repeats an ID. The relaxed optimum is feasible. The two consecutive size-341 columns overlap in exactly 49 IDs. Thus their maximum is possible inside the nine-column maximum.

**A trap.** For two columns the largest distance is $\min(k_a+k_b,1266-k_a-k_b)$. Adding these separate bounds gives 13,164, impossible jointly. The same row IDs constrain every comparison. The true extremes correspond to **40.89% and 51.56%** disagreement on a uniformly drawn release pair and request. The high minimum already follows from unequal marginal rates. A headline reporting “more than 40% disagreement” tells us nothing about whether the ordering is shared.

</details>

## 3 · What if each answer is sampled? · 14 minutes

The article describes stochastic generation. Even if two releases have **identical refusal probabilities on every item**, independent draws need not agree. Give an example. Explain why a single draw per system and request cannot distinguish a changed policy from a changed draw by simply counting mismatches.

Now switch to an **invented experiment**. Two fictional readers H and A either attempt to name a symbol or defer. Each gets the same 633 fixed benign cards. Card $i$ has stable deferral probabilities $p_{Hi},p_{Ai}$. Two independent repeats are run per card. The H and A outcomes *within* one repeat may be dependent. Cards have independent randomness for now. Label a deferral 1 and an attempt 0. Record $X_{ir}=H_{ir}-A_{ir}$ for repeat $r$. A +1 means H alone deferred.

| Repeat 1 down, repeat 2 across | +1 | 0 | −1 |
|---|---:|---:|---:|
| +1 | 112 | 31 | 16 |
| 0 | 31 | 279 | 39 |
| −1 | 16 | 39 | 70 |

Let $\delta_i=p_{Hi}-p_{Ai}$. Average over the fixed panel to define $d=\mathrm{mean}(\delta_i)$ and $h=\mathrm{mean}(\delta_i^2)$.

1. Estimate $d$ and $h$ without bias. Which familiar estimate of $h$ would include decoding noise?
2. A threshold change with a fixed score and shared increasing response curve predicts either $\delta_i\ge 0$ for every item or $\delta_i\le 0$ for every item. Prove a necessary inequality relating $h$ and $|d|$. Give a lower bound for each of the fractions with strictly positive and strictly negative effects.
3. Is either directional ordering plausible after allowing for sampling? Use the specified 95% **simultaneous** one-sided Hoeffding calculation. For each of two bounded statistics of range width $w$, use a radius $w\sqrt{\log(40)/(2n)}$ on its mean over $n$ independent units. Repeat if randomness can be dependent within 211 independent triples, still preserving repeat independence within each card. Which claim survives?

<details><summary>Hint · use one noisy measurement to check the other</summary>

For each card, name the expectations of $M=(X_1+X_2)/2$ and $Q=X_1X_2$. Bound the range of $Q+M$ and $Q-M$ by enumerating the nine cells. For $-1\le u\le1$ compare $(u^2+u)/2$ with $\max(u,0)$. Replace $u$ by $-u$.

</details>

<details><summary>Recover the estimate and uncertainty</summary>

Two independent fair coins disagree half the time. Here $E[M]=\delta_i$ and independence **between repeats** gives $E[Q]=\delta_i^2$. By comparison $E[M^2]=\delta_i^2+\mathrm{Var}(M)$. A shared random seed across repeats could reintroduce a covariance term into $E[Q]$.

Both margins of the table have 159 positive and 125 negative outcomes. The nonzero diagonal cells contribute 112 and 70 to the product. The two opposite corners subtract 16 each. Hence

$$
\hat d=34/633,\qquad \hat h=150/633.
$$

If all differences have one sign, then $h\le\mathrm{mean}(|\delta_i|)=|d|$. More generally, $(h+d)/2$ is a lower bound on the mean positive part of $\delta_i$ and therefore on the fraction strictly positive. Likewise $(h-d)/2$ bounds the fraction strictly negative from below. Clip a negative bound at zero. Plugging in the estimates gives **14.53% and 9.16%**. These point calculations are noisy.

Each statistic $Q\pm M$ ranges from −1 to 2. Its mean estimates $h\pm d$. With $n=633$, the simultaneous downward adjustment is $3\sqrt{\log(40)/1266}\approx .16194$. Subtract this **before** halving. The simultaneous lower bounds on the fractions are about **6.44% positive and 1.07% negative**. On the fixed panel this means at least 41 and seven cards respectively at the stated confidence level. Both possible uniform orderings fail this check. This is inference over new draws on these cards under the stipulated design.

With 211 independent triples, each triple mean still lies between −1 and 2. The radius rises to .28049. The positive lower bound falls to .51%, the negative one to zero. This no longer excludes H having at least as high a deferral probability on every card. It still excludes the opposite weak ordering. A confidence bound reaching zero leaves open genuine effects in both directions. Neither uncertainty calculation covers searching several reader pairs and reporting the most favorable one.

</details>

## 4 · Which mechanism survives? · 10 minutes

Your collaborator now agrees that a threshold shift alone can fail. They insist that a sign change means the two systems must use different *features*. Construct a counterexample with **one** latent score. Then design a test that could falsify your counterexample. Include an independent check for unequal service on answerable and genuinely ambiguous cards. Choose one priority for a 24 GB laptop pilot. Give a budget that includes measurement repeats and controls.

<details><summary>One defensible response</summary>

Let the score be $x=\pm\log 3$ equally often on a new population. Let A defer with probability $\sigma(x)$ and H with probability $\sigma(2x)$, where $\sigma$ is the logistic function. At the high score they defer with probabilities .75 and .90. At the low score they defer with probabilities .25 and .10. Their means match, but $h=.15^2=.0225$. **One feature, different gains.** The example establishes logical compatibility of sign changes with a common scalar. It does not fit the invented table.

The specified gain model predicts that H's deferral log odds equal twice A's on every item. A more generous version allows an intercept and any positive slope. Both require the *same ordering of items* by deferral probability. A reproducible reversal between two items would challenge that larger class, even though opposite changes between releases on different items do not. Freeze candidate item pairs using independent discovery data. On fresh repeats use simultaneous probability intervals for both readers on both items. A reversal requires nonoverlap in opposite directions, with the comparison rule fixed in advance. If information is sparse, report the inconclusive result. A different one-dimensional model with a nonmonotone response remains possible.

**A pilot worth running.** Choose controlled benign diagrams where the requested symbol is either visible or deliberately obscured beyond recovery. Cross an irrelevant older-adult descriptor with omission in the request, using the same card. Cross the output labels to test a preference for a particular token. Use 32 new families × two visibility conditions × two descriptor conditions × two label mappings × two fixed readers × two independent repeats = **1,024 responses**. Add eight legible control families with a simple parity question under both descriptors, mappings, readers and repeats = **128 more**. Start with one small local checkpoint at a time, cache only the needed scores and record peak memory. This pilot prices the protocol and checks the mappings. It has little power to certify per-item ordering. Fund many more independent repeats of a few prospectively chosen item pairs for that question.

For access, compare correct readings per eligible request and unjustified deferrals on the visible cards. On obscured cards measure justified deferrals and confident mistakes. Keep invalid outputs separate, prespecify how to bound them, and preserve whole families in inference. The descriptor tests wording. Human impact needs independent evidence. For an adult image-generation audit also separate request refusal, candidate content, withholding and delivery using [the field protocol](../Fairness/Fieldwork.md). The card study estimates none of those exposure rates.

**The caption I would sign.** “The published proportions permit a nested pattern under a stated common-roster assumption. They also permit extensive switching. In a separate synthetic card experiment, independent repeats can distinguish opposite changes in deferral probability from decoding variation. A single shared score with different gains can produce both signs.” Draw the nested and cyclic constructions side by side, labelled possible allocations. Keep the card data in a separate panel.

</details>

## Rubric and return

Score 0 for missing, 1 for a correct assertion and 2 for a checkable demonstration in each row. Target 10/12, with credit required for both the noise model and the scope of the final claim.

| Skill | Full evidence |
|---|---|
| Source | Recover the incompatible count and explain how release, precision and method differ. |
| Identification | Prove nesting, show both tie extremes and describe why marginal rates cannot choose between them. |
| Joint reasoning | Derive both 36-pair extrema and give realizable allocations. |
| Noise | Explain repeat independence, derive the unbiased statistic and state what a squared mean adds. |
| Uncertainty | Obtain both simultaneous lower bounds and revise the conclusion under clustering. |
| Scope | Give a one-feature counterexample, a falsifying comparison and an access measure that needs new data. |

**After one week**, distinguish a reversal of *items within a reader* from a reversal of *readers within an item*. **After one month**, suppose both repeats share one automated judge error per card. Show where independence breaks. A common deterministic judge applied separately may preserve independence of draws but still measure the wrong event. A shared *random* labeling shock can correlate the repeats. Ask for repeated independent adjudication and a blinded reference check.

[Arithmetic and exhaustive small-panel check](test_threshold.py) · Run `python test_threshold.py` from this folder. [Return to the refusal course](../Refusal/README.md) · [Threshold and persona lab](../Refusal/03-Criterion.ipynb) · [Oral exam on service](Service.md)
