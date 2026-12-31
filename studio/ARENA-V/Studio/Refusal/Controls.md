# When the negative control works almost perfectly

**A reading exercise for refusal-direction papers.** You fit one direction that separates two kinds of examples. You remove that direction and observe a large behavioral change. A critic demands a random direction. Which of the following controls would you accept?

- A uniformly random direction of the same length.
- A fitted direction after permuting the pairing of the two groups.
- A fitted direction after randomly swapping the roles inside each pair.
- The same role exchange with a constraint on the number swapped in each group.

Try the [notebook](05-Controls.ipynb) before reading on. This is a **visual analogy** on CLIP features. We know the input intervention and can enumerate every observation used to fit the direction. Results apply to this setup. A refusal-direction study would have to measure its own control distribution.

## One invariant and a trap

For complete vectors $a_i$ and missing-information vectors $b_i$, the unweighted paired mean is

$$
d=\frac1n\sum_i(b_i-a_i)=\bar b-\bar a.
$$

Shuffling all the $a_i$ has no effect on $d$. It can change the variance of the paired differences. It can change an estimate that normalizes each difference separately. With unequal weights, ask whether the permutation preserves those weights. An invariant control is a useful unit test that cannot challenge the behavior of this fitted direction.

**A worked example.** Suppose $b=(2,4,6)$ and $a=(1,3,5)$. Pair in order and the three differences are $(1,1,1)$. Reverse the second list and they are $(-3,1,5)$. The average stays at one. The usual paired standard error changes from zero to $4/\sqrt{3}$. Now take unit length before averaging. Those averages are 1 and $1/3$. Even this last difference will vanish if you normalize the final positive scalar again. The definition of the estimator matters at every step.

**A harder trap.** Randomly swapping roles gives $z=\sum_i s_iw_iD_i$ with $D_i=b_i-a_i$, where each sign $s_i$ has mean zero. Thus $E[z]=0$. Removing the resulting unit axis uses $q q^\top$, where $q=z/\|z\|$. Both signs of the same direction produce exactly the same edit. If $D_i=h$ for every example, every nonzero draw removes precisely the fitted axis. For four equal-weight examples, six out of sixteen draws are zero and the remaining ten are all parallel or antiparallel. Counting a zero as a harmless control silently mixes interventions.

## A prediction from the data geometry

Let $h=d/\|d\|$ and $U_i=w_iD_i$. For independent photo signs, $E[zz^\top]=\sum_i U_iU_i^\top$. With a sign shared by the members of each group replace each $U_i$ by a group sum, one term per group. With exact balance among $m$ examples in each group, two different signs within that group have expected product $-1/(m-1)$. To see why, square the zero sum of all the signs and count the off-diagonal terms. The covariance contribution of one group becomes

$$
\frac{m}{m-1}\sum_{i\in g}(U_i-\bar U_g)(U_i-\bar U_g)^\top.
$$

All three distributions have zero mean. They can allocate very different fractions of their energy to $h$. Compare

$$
\frac{E[(h^\top z)^2]}{E[\|z\|^2]}
\quad\text{and}\quad
E\left[\frac{(h^\top z)^2}{\|z\|^2}\right].
$$

The first is a ratio of expected energies. It effectively weights squared alignment by squared length. The second weights each defined unit direction equally. Predict which one a cloud of many short orthogonal draws and a few very long parallel draws would favor. Preserve the count of undefined directions throughout.

## What happened on photographs

We reused prior [CLIP measurements](../Erasure/README.md) with one printed word per photo. The recorded [plan and bets](ControlPlan.md) precede this analysis, but the photos, original results and fitted axis were known. Each edit removes a unit axis from the centered feature. We keep the original scalar reader throughout. The fitted direction is the average CAT-minus-DOG change on the fitting photos. The evaluation question is whether the scores identify the actual animal with **both** displayed words.

![Random signs on photos or whole breeds often align with the fitted axis. An exactly balanced sign assignment within breed produces much weaker controls. The right panel shows both-display accuracy in corresponding distributions.](controls.png)

The plot sorts each variable separately. Do not compare two points with equal horizontal position as if they were the same draw. [Matched data](controls.csv) let you make that comparison.

| Control, 1,024 draws | Energy share, exact | Median absolute cosine | At least half the fitted score contrast removed | Median joint accuracy | Evaluation of calibration winner |
|---|---:|---:|---:|---:|---:|
| Isotropic | .0020 | .0296 | 0 | 1.82% | 2.90% |
| One sign per photo | .7921 | .8408 | 637 | 73.04% | 98.99% |
| One sign per breed | .8380 | .9016 | 748 | 90.15% | 98.06% |
| Exactly 24 of 48 flipped in each breed | .0635 | .1739 | 0 | 2.51% | 50.51% |

**Read the last two columns together.** The original reader achieved 1.82%. The fitted direction achieved 97.81%. A direction chosen by the best joint score on the separate calibration photos among 1,024 independent photo-sign draws reached 98.99% on evaluation. There were no undefined draws. The breed family had a four-way calibration tie. We used the first as planned. The fitted direction and the chosen control had different access to calibration labels. A 1.18-point lead in this comparison does not imply that sign randomization is a better fitting method. Give both arms the same search budget to test that.

**Why can the fraction exceed one?** With score vector $u$, the signed fraction removed is $(u^\top q)(q^\top d)/(u^\top d)$. The centered edit need not reduce the norm of the original uncentered input. Its orthogonal projection can reduce the length of $d$ while reversing its scalar readout. Try $d=(1,0)$, $u=(1,3)$ and $q=(1,1)/\sqrt2$. You remove twice the initial score. Clipping the fraction to $[0,1]$ hides that reversal.

All five directional forecasts in the plan were borne out. The 60% bet on a strong calibration winner has Brier loss .16. These are exploratory checks with correlated controls on a single dataset. One breed draw had an absolute decision margin below $10^{-8}$ logits. Recompute from the supplied vectors in float64 to check arithmetic. This result cannot predict high-precision agreement after a fresh model run.

[Output](controls.txt) · [Data](controls.csv) · [Study script](controls.py) · [Independent replay](test_controls.py) · [Figure](control_figure.py) · [Key](05-Controls-solutions.ipynb)

## Take this back to the papers

1. **Arditi et al.** Revisit the direction selection and intervention sections with [the first seminar](Lineage.md). Write down which quantities depend on examples, layer, position, sign or dose. A signed steering intervention changes when its direction reverses. Orthogonal removal does not. This exercise critiques a proposed classroom control. It makes no claim that the authors used the flawed permutation.
2. **Abliteration, Heretic and Spellbreaker.** Compare a manually chosen direction to a release optimized over many candidate settings. From the [scorecard](Scorecard.md), list which validation information and search budgets you can actually recover. An unselected random baseline answers a different question from the best of 1,024 candidates. What would equal selection access require?
3. **Jailbreak follow-ups.** Read [the studies of input-side changes](Lineage.md) as a test of the causal account. A relationship between input success and a shift in a measured direction can arise because both track the response position. Is the readout fixed before the input is tried? Are unsuccessful attempts present in the denominator? Are the model, judge and question family disjoint across selection and evaluation?
4. **New meeting.** Use the harmless schedule task in [9.1](../Atlas/Handbook.md#9-1-first). Plot cosine, norm before normalization, frequency of undefined draws, same-dose response change, useful answer rates and error on appropriate abstentions. Decide whether a sham is supposed to isolate geometry, semantics, selection access or measurement noise. A control made orthogonal to the fitted vector answers a conditional geometric question. Its inability to remove that vector is guaranteed by construction.

**What would change your mind?** Write an explicit null hypothesis before calling a sign-based quantity a p-value. Independence of draws from your code does not give the data the exchangeability required by a randomization test. If the experiment repeats paraphrases of the same schedule, take the schedule as the unit unless you can justify another assignment mechanism.
