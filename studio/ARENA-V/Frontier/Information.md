# What can a deterministic layer earn?

**A compression exercise for a mechanistic claim · 15 minutes.** Imagine sending a colleague the verdicts for thousands of little two-symbol signs. They already know the shapes. You may transmit one more deterministic feature of those same shapes for free. Could this make the verdicts substantially cheaper to encode? Answer twice, once for an unlimited decoder and once for a logistic regression. Name who pays to learn the decoder.

## An exact model

Let $A,B$ be independent fair signs in $\{-1,+1\}$. The label is their product, flipped independently with probability $e\in[0,1/2]$. Call the input $X=(A,B)$ and the extra feature $R=AB$. First solve for $e=.1$.

1. Compute $I(Y;R\mid X)$. Then find the smallest expected number of bits lost by affine logistic probes using $X$ and using $(X,R)$.
2. Before calculating, predict which confidence is better when the sign is right 90% of the time, .80 or .9999. Can the better representation produce a worse code than a coin?
3. If both model and probe get the same sign right, do they use the same feature?

<details><summary>Derive both answers and the failure of accuracy</summary>

**Unrestricted.** Knowing $X$ already gives $R$. In either case the only irreducible uncertainty is the noise bit. $H(Y\mid X)=H(Y\mid X,R)=h_2(e)$ and the conditional mutual information is zero.

**Restricted.** At zero weights, the gradient of population logistic loss is proportional to the mean of $(.5-P(Y=+1\mid X))(1,A,B)$. The first factor is a constant times $AB$. Each of $AB,B,A$ averages to zero, so the gradient vanishes. Logistic loss is convex in affine weights. One bit is the global minimum. A learner with $R$ can use natural logit $R\ln((1-e)/e)$, giving exactly the true odds for positive noise. The optimal expected cost is

$$
h_2(e)=-e\log_2 e-(1-e)\log_2(1-e).
$$

The saving is **.531004 bits** at .1. It goes to one as noise vanishes, with infinite limiting weight, and to zero at .5. If the original probe may itself multiply the two inputs, the gap vanishes for every noise level. A stronger layer or a cheaper decoder can produce the same practical benefit.

**Calibration.** Coding with confidence $q$ in the product sign costs $-.9\log_2 q-.1\log_2(1-q)$. Expected lengths at .80, .90, .999 and .9999 are .521928, .468996, .997878 and **1.328901** bits. Every predictor has 90% accuracy. Rare errors at extreme confidence erase the gain. This is ideal expected log loss with a shared fixed code, before finite coding overhead. Include training labels or the cost of describing the probe if making a total compression claim. A sequential code may condition on the past, but must predict each block before seeing its labels.

**Use.** Put two copies $(R,R)$ into the model. Let the probe read the first and the answer head read only the second. They agree on every natural input. Changing just the first copy flips only the probe. An intervention can settle sensitivity to that edit while leaving open whether the hybrid was natural.

</details>

## Read the table backwards

[Hewitt’s technical post](https://www.cs.columbia.edu/~johnhew/conditional-probing.html), “Beyond baselined probing,” explains how a weak representation can help where a strong baseline fails. Read [Xu et al., ICLR 2020, §§2–3](https://arxiv.org/pdf/2002.10689#page=3) for the computational restriction. Then cover the interpretation of [Hewitt et al., EMNLP 2021, §2.6 and Table 1](https://aclanthology.org/2021.emnlp-main.122.pdf#page=5).

Here $B$ now names a baseline, separate from the earlier sign. Write $L(S)$ for the infimum of expected cross-entropy in bits in the specified prediction family given inputs $S$. Use the same family with padded dimensions and the ability to ignore either input. For baseline $B$ and representation $R$ the paper compares

$$
D=L(B)-L(R),\qquad C=L(B)-L(B,R).
$$

**Recover a number the table does not print.** Which subtraction tells you how much the *baseline adds to the representation*? Must it be positive? Consider these ELMo estimates.

| Task | Layer | Baselined $D$ | Conditional $C$ |
|---|---:|---:|---:|
| Dependency relation | 2 | .81 | .87 |
| Universal part of speech | 2 | .16 | .20 |
| Sentiment | 1 | .18 | .17 |

<details><summary>Audit the lower bound against all ten published comparisons</summary>

Subtract $D$ from $C$. The baseline-only fit cancels if shared. With separate stochastic fits, inspect the baseline difference too. The savings from giving the baseline back to the representation-only probe are $L(R)-L(B,R)$. This must be nonnegative for nested population optima because the richer predictor can set the extra weights to zero.

For the three displayed rows the implied estimates are +.06, +.04 and **−.01** bits. Across both layers and five tasks there are eight positive gaps, one zero and one negative on the printed cells. Common monotone rounding of correctly ordered exact values cannot reverse an inequality. Finite evaluation, stochastic optimization or mismatched fitting constraints can. The table cannot decide which. The paper’s broader conclusion does not depend on that hundredth.

**Practical repair.** Include a candidate that ignores the extra features. Compare its predictions against the learned joint model with a locked selection rule on validation data. Log both on untouched families. Validation cannot guarantee nonnegative test gain. Report negative estimates without clipping and pair their losses by independent document or scene family. Test a noise feature of equal dimension and an equally tuned nonlinear baseline.

</details>

## An actual research question

Will an apparent visual mismatch representation survive a baseline that can compare symbols? Freeze the true verdict prefix in the [station-sign design](Pairing.md). Before looking at layers, choose a baseline comprising text features, image features, and a prespecified low-rank interaction of those features. Evaluate its gain from a state readout with identical group splits and held-out codebooks. Compare with the additive baseline too.

**Decision.** If the gain is reproducibly positive only against the additive family, report lower held-out log loss for that probe family and split. This does not measure the model’s own computation cost. If it survives the interaction baseline, rule out only that particular alternative. To argue the output uses the state, demand the corresponding selective effect on the verdict with control writes. Check [support](Support.md) and [basis dependence](Equivalence.md) first.

**Score /8.** Two each for the zero-information proof, convex optimum, reversed subtraction and distinct use test. If the first two disagree in your answer, rebuild the four-row truth table and add a column for the allowed computation. [Recompute](../Checks/info.py)
