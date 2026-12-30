# When does swapping a badge measure publisher bias?

**Lab · 16 minutes.** The [publisher study](../Notes/11-Publisher.md) motivates changing one visual cue and swapping a feature. Here the cue is a fictional newsletter badge. All numbers below are constructed. A frozen network will give you an exact answer to a hidden-state intervention. The question is which other experiment that answer can stand in for.

## Which experiment?

Take the same article with and without the badge, indexed by $A=1,0$. Let $M_a$ be the proposed mediator and $R_a$ **all** other inputs to the downstream reader $f$. Average over paired articles.

$$
D_{\mathrm{image}}=E[f(M_1,R_1)-f(M_0,R_0)].
$$

$$
D_{\mathrm{swap}}=E[f(M_1,R_0)-f(M_0,R_0)].
$$

The first is the total effect of the rendering change. The second is a particular interchange effect. Their difference in that order is the effect of replacing the remaining state *after* the mediator has moved. Interactions make the order matter. A natural donor for $M$ does not guarantee a natural joint state.

**Predict.** Can the hybrid match the real badged state on **every one- and two-coordinate distribution**, yet have zero probability under the real renderer? Can the swap move trust six times farther than the image change?

<details><summary>Construct two readers that agree on every image</summary>

Use two independent fair bits $T,U$ for typeface and border. Write $\oplus$ for exclusive OR. In an invented encoder,

$$
 M_a=T\oplus a,\qquad N_a=U\oplus M_a,\qquad R_a=(T,U,N_a).
$$

For the real badge and hybrid alike $M=1-T$. In both, $N$ is fair and independent of each of $T,U,M$ separately. All pair checks pass. Yet the parity $B=M\oplus U\oplus N$ is **always zero** on either real rendering and **always one** after changing only $M$. A third-order check separates the distributions perfectly.

Let $f=.30+.10(M\oplus T)+cB$ be the probability of choosing “trust”, with $-.30\le c\le .60$. Every such reader is valid everywhere and identical on all real images. At $c=.50$ the three probabilities for no badge, badge and swap are .30, .40 and .90. At $c=-.30$ they become .30, .40 and .10. The same image effect of +.10 coexists with swap effects of +.60 and −.20. A real network can be queried to learn which answer it gives. Neither direction alone establishes that the badge works through this feature in ordinary use.

</details>

## A quantitative objection

Now a shared independent printing defect $L$ flips $N_a$ on a fraction $e$ of articles, where $0\le e\le .5$. Keep $L$ fixed within each pair. The reader never gets $L$ separately. Is full support enough?

<details><summary>Derive the sharp limit for a bounded reader</summary>

The real badge distribution $P$ has $B=L$. The hybrid $Q$ has $B=1-L$. Conditional on parity, the remaining randomness has identical distribution under both laws. Therefore their total variation distance is $1-2e$. For every reader returning a probability,

$$
 |D_{\mathrm{swap}}-D_{\mathrm{image}}|=|E_Q f-E_P f|\le \frac{1}{2}\sum_h|Q(h)-P(h)|.
$$

Put probability one where $Q>P$ and zero elsewhere to attain the positive bound. This proof needs the full state the reader uses. For unbounded logits it gives no finite guarantee. Our particular reader gives $D_{\mathrm{swap}}=.10+c(1-2e)$.

At $e=.10$ both laws already have the **same support**, yet their distance is .80. At $.50$ they coincide. Even then every pair disagrees on $N$ and the mean absolute output discrepancy is $|c|$. Perfect average agreement can coexist with complete failure of individual reconstruction. If the reader separately sees the defect bit, the enlarged joint laws are again disjoint.

</details>

## Blind transfer · Your reviewer allows repairs

A new archive follows the same encoder and independent bit laws. The parity-one rates are .10 in the real records and .90 in the hybrids. An editor may flip $N$ in selected hybrid records, at unit cost. Preserve all other bits. What is the minimum fraction to change to guarantee a discrepancy of at most .05 in the mean for **every** probability reader? How much if records to flip are sampled uniformly without using parity? Interpret guarantees over the repair randomization.

<details><summary>Least cost and the qualification a reader needs</summary>

Each repair can remove at most one unit of excess defect mass per unit of cost. Remove .75 by selecting $5/6$ of parity-one hybrids uniformly. The remaining parity-one rate is .15, and the within-status distributions agree because flipping $N$ transports each parity class to the other at fixed $T,U,M$. The residual distance is .05. Uniform flipping of fraction $r$ instead gives $.90-.80r$, so the minimum is $.75/.80=.9375$. These are distributional guarantees, not per-sample bounds. The cheaper repair does not restore each original article. Both repairs change a second component, so neither measures the original one-component intervention.

**Harder contract.** Require the same distributional guarantee and mean absolute paired error at most .05 for $c=.50$. Every uncorrected pair incurs .50. Every corrected pair is exact. The two designs above give .125 and .03125 paired error. At least 90% must change. Flip $17/18$ of the .90 parity-one mass and half the .10 parity-zero mass uniformly within status. Cost is .90. Final parity-one mass is .05 + .05 = .10. Distributional distance is zero and paired error is .05. All guarantees here use the stipulated population law averaged over random repair. Two observed rates alone cannot certify these joint laws.

**Score out of eight.** Two each for identifying the two estimands, finding parity, deriving the bound and getting both repair costs with the correct scope. If you claimed individual fidelity, redo the case $e=.50$ conditioning on the article.

</details>

## How I would review a real submission

1. **Estimate the image effect first.** Blindly pair fictional mastheads within identical layouts, preserve article content and code order, and include a same-size arbitrary glyph as a rival for visual clutter. Freeze the processor and split on article families. If the effect follows the glyph, weaken the publisher claim.
2. **Test the nominated swap against a physical reference.** On new families compare the same scalar probabilities and paired absolute gaps. A large swap with poor agreement predicts sensitivity to broken feature coordination. Check joint states against real badged renders with a detector trained on separate families. For equal priors each detector's population accuracy $a$ implies $\mathrm{TV}\ge 2a-1$. Use an uncertainty bound on held-out families. A weak detector cannot certify closeness.
3. **Change scope explicitly.** Test a larger joint swap against a size- and norm-matched sham. If only joint replacement restores agreement, drop single-feature sufficiency. Predeclare a practical tolerance for paired error, for example .05. An upper confidence limit below it supports fidelity for that output on those families. A lower limit above it rejects that claim. Neither establishes unique mediation.

## Sources worth arguing with

[Zhang & Nanda, ICLR 2024, Table 1 and §3.2](https://arxiv.org/pdf/2309.16042#page=5) report an anomalous negative detection of head 0.10 with Gaussian corruption and no equivalent detection under symmetric token replacement. They offer tentative evidence of distribution shift. A valid input fixes one problem while leaving the internal joint-state question open.

[Wurgaft et al., COLM 2026 abstract](https://proceedings.colm.cc/paper_files/paper/2026/hash/93fb5bb46b21cf25bdbce670587d4dd6-Abstract-Conference.html) report closer-to-natural behavioral paths under manifold steering. The [Goodfire Mountain Car demonstration](https://static.goodfire.ai/neural-geometry-agenda/mountain_car_prod.html) describes a blend of twenty neighboring frames. Natural-looking frames would be encouraging. They cannot establish paired fidelity. I inspected the proceedings abstract and demo description only. [Jenner, Garriga-Alonso & Zverev, 2023, “Combining components in different ways”](https://www.alignmentforum.org/posts/uLMWMeBG3ruoBRhMW/a-comparison-of-causal-scrubbing-causal-abstractions-and) motivate treating average and sample-wise error as separate choices. The parity construction and repair problem are independent illustrations.

[Verify the joint laws and repairs](../Checks/support.py)
