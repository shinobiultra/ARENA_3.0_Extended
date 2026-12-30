# R4 · What can a stable cosine rule out?

**[Worksheet](04-Geometry.ipynb) · [Worked key](04-Geometry-solutions.ipynb) · [First judgment lab](01-Judgment.ipynb)**

A parcel has a photographed label and a text copy. Its reader sends it for review if both copies look unreliable. You know the intended policy. You can inspect the complete sequence of internal registers. Can an apparently decisive independence test still mislead you?

The first 35 minutes cover attribution and two-stage recomputation. Exercises 4–5 build the exact counterexample. Exercises 6–7 ask what it costs to verify an entire arc of physical changes. Everything runs offline in NumPy and Matplotlib. The physical inputs, failure modes, devices and numerical examples are constructed for this lesson.

## Four minutes before opening the notebook

Use a light meter reading the second coordinate. The intact state is (3, 4, 0). An outage produces (0, 4, 0). A second design produces (0, 8, 6) instead.

1. For each device compute the raw meter change and the cosine change.
2. Now use a different readout that lights up above a raw reading of 6. Which device changes behavior?
3. Which edited state could have come from simply zeroing the first coordinate at that same boundary? Which needs an intervening computation?

<details><summary>Check your arithmetic</summary>

The intact cosine is 4/5. In the first design the raw reading stays 4 while cosine rises from .8 to 1. In the second the raw reading doubles, the norm doubles and cosine stays .8. Only the second design lights up. The first is a local coordinate deletion. The other coordinates in the second design changed, so deleting the first coordinate at that boundary cannot by itself explain the observation.

An immediate orthogonal projection can preserve a raw coordinate exactly. Later processing can change the coordinate, the norm or both. The distinction matters whenever a downstream rule can read something outside the chosen meter.

</details>

## Read two primary sources with different questions

The [source ledger](sources.csv) pins both PDFs. The page numbers below count from the first PDF page. Some surrounding text concerns unsafe behavior. The mathematical questions here require no prompts or real-system interventions.

| Passage | Question to bring back |
|---|---|
| [Arditi et al., §5.2, p. 8](https://arxiv.org/pdf/2406.11717v3#page=8) | Direct feature attribution takes a component’s projection along a fixed direction. Which later writes would be different if an earlier input changed? |
| [Arditi et al., limitations, p. 10](https://arxiv.org/pdf/2406.11717v3#page=10) | What does an existence result leave open about the meaning and uniqueness of a direction? |
| [Wollschläger et al., Definition 4.1, p. 3](https://arxiv.org/pdf/2502.17420v2#page=3) and [§5, pp. 5–6](https://arxiv.org/pdf/2502.17420v2#page=5) | Separate monotonic response with scale, selectivity under a change, and evaluation at sampled unit directions of a positive cone. Which claims can a single radius settle? |
| [Wollschläger et al., §6.1 and Figure 6, pp. 7–8](https://arxiv.org/pdf/2502.17420v2#page=7) | Track both directions, the layers covered and whether each changed state feeds the next update. Why is equality of average curves weaker than the equality in Definition 6.1? |

The notebook carries over the direct projection and the reciprocal cosine statistic. It uses a fixed two-register outage schedule. The last two problems adapt the sampling question to changes in the parcel’s physical condition. They do not replicate the empirical model experiments or assess a deployed safety system.

## Three derivations for the research route

Try each after the indicated exercise. Keep the quantities on the same row of the same experiment.

### After 3 · Why did the projection fail to predict the effect?

Write the final state as $x=b+\sum_j w_j$. For unit $d$, the projection $d^\top x$ is the sum of the initial projection and all direct contributions $d^\top w_j$. Can you infer a recomputed effect from just one term?

<details><summary>Derive the missing term</summary>

Suppose an earlier write disappears. With the initial register unchanged and later writes recomputed, the total projection change is

$$-d^\top w_i+\sum_{j>i} d^\top(w'_j-w_j).$$

The direct score accounts for the first term up to sign. It omits propagated effects. Even a complete account of the projection leaves a further question about what the decoder uses. In the scanner a photo signal can reach a memory register while its direct contribution along the text axis is zero.

A factorial interaction has its own dependence on measurement scale. The additive margin and product margin produce identical binary actions on the outage panel, including a nonzero interaction of the actions. The additive margin itself has zero interaction. Prepare to draw both four-cell tables from memory.

</details>

### After 5 · What stronger observation would certify stability?

Suppose a fixed decoder reads a nonzero state $x$ and its signed margin changes by at most $L$ times the Euclidean state change. You measure the norm and the cosine along each vector of a complete orthonormal basis. What can those measurements certify that two detectors cannot?

<details><summary>A bound on behavior</summary>

Let $r,r'$ be the two state norms. The vectors $c,c'$ of all basis cosines are unit vectors in that coordinate frame. Expand the squared distance to obtain

$$\|x'-x\|^2=(r'-r)^2+rr'\|c'-c\|^2.$$

Equality of every cosine fixes orientation. Equal lengths then fix the state itself. More generally, if the original absolute margin exceeds $L$ times the square root of the right-hand side, the sign cannot change. This needs a justified decoder bound and a fixed decoder without unobserved inputs.

With only a subset of cosines, dropping the unmeasured nonnegative terms gives a lower bound on squared distance. It cannot certify small change. The scanner can keep both observed cosines and the norm unchanged while the memory flips from −1 to +1. At $k=1,g=0$ on a joint fault, the final states are (0,1,−1,1) and (0,1,1,1). They are two units apart. Their margins differ by one.

**A stronger impossibility result.** Could a large test of the output margins tell which device has the stable profile? At the final boundary set $p=(1-c)/(1+k)$ and $q=b/(1+gp)$. Changing the calibration to $k',g'$ maps the same information into

$$(0,(1+g'p)q,1-(1+k')p,1).$$

Decode again with the new constants and you recover exactly $p,q$. This transformation is invertible on the reachable final states. Under a photo outage $p=0$, and under a text outage $q=0$. Thus every calibration gives the same margin $pq-1/2$ on all grades and outage combinations, while the cosine verdict can change. More output data alone cannot select a calibration. You need a justified measurement convention or observations of internal signals.

**Audit the reverse direction.** At the photo boundary the text light is initially dark. At the text boundary the photo light has already been cleared. The reciprocal check is mathematically defined but structurally uninformative in that orientation. To test a reverse influence, specify a second scanner in which the channel order is reversed. Label it as a different device.

</details>

### After 7 · Zero observed failures or a proof for every direction?

A predeclared toy device passes 60 independent, uniformly random angles. How large could the fraction of failing angles still be? Does drawing a denser fixed grid produce the same kind of statement?

<details><summary>Separate the quantifiers</summary>

If fraction $p$ fails under the angular distribution, the chance of no failures is $(1-p)^{60}$. Inverting the binomial tail gives the one-sided 95% upper limit $1-.05^{1/60}\approx.0487$. This is an uncertainty statement about angular measure. It permits a narrow interval of failures and presumes the device and criterion were fixed before testing.

A fixed grid has no such sampling interpretation by default. With a valid slope bound $K$ and covering radius $\rho$, the worst margin is at least the smallest observed margin minus $K\rho$. If that number is positive, every angle in the stated interval passes. A change of radius or starting point requires its own argument. If an observed score is nonpositive, one witness already disproves strict positivity.

</details>

## Delayed returns

| Return | Closed-book question | Full-credit checkpoint |
|---|---|---|
| Day 2 | Which outage is invisible if applied only at the first boundary? | Draw both snapshots and point to the light that has yet to fire. |
| Day 7 | Derive the whole family of devices whose raw signal changes but whose binary-panel cosine does not. | Equate the two positive ratios, recover the scale and exhibit a fractional-grade witness. |
| Day 30 | Can any affine threshold decide the full continuous task? | Give two non-review endpoints with a review midpoint. Explain why this leaves a nonlinear scalar summary possible. |
| Day 90 | A study claims independence and success over an entire cone from averages over selected points. What evidence must you request? | Specify input support, active layers, both reciprocal traces, raw coordinates, lengths, behavior, the direction distribution, tested magnitudes and any bound between sampled points. |

**Research extension.** Use the exact same parcel panel for two candidate readers. Select the reader on binary decisions, then evaluate on a separately fixed set of intermediate grades. Predeclare a maximum raw-signal discrepancy and a decision-loss tolerance on cases near the boundary. Report the two results separately. The winning reader on the first criterion may still be indistinguishable from its rival on the second.

**Transfer problem.** In [the erasure study](../Erasure/TwoTests.md), several edits kill exactly the same fitted difference vector. Their decision behavior differs radically. Prove the analogous freedom for a downstream linear projection, then identify which parts of the argument fail when nonlinear layers recompute after an internal intervention.
