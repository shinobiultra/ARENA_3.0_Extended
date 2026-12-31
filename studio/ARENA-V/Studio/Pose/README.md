# Who stays in the comparison?

[Exercise notebook](01-Early.ipynb) · [Worked notebook](01-Early-solutions.ipynb) · [Table S2](table-s2.csv) · [Table S3](table-s3.csv) · [Independent check](test_pose.py)

Suppose two procedures both satisfy 85% of requests and keep 700 of 1,000 matched pairs. The first reports a depiction gap of .30. The second reports zero. Did the pictures of the work become more alike?

**Before opening the notebook**, try to draw a mechanism in which every work-related feature stays fixed. What else has to move? Decide whether it would help to keep the same number of matched pairs, the same matched pairs, or every assigned request.

The study concerns how people are portrayed in occupational scenes. A system can recognize the requested gender wording and still assign different roles, tools, activities or apparent ages. A smaller difference can also come from taking activity away from one group. Treat fulfillment, participation and depiction as separate outcomes.

## Plan a 105-minute session

Use the [Studio environment](../requirements.txt) and a fresh kernel. The local exercises require only NumPy and the standard library. The two CSVs contain selected published measurements. All other examples are algebraic constructions or new calculations on those measurements. No image, checkpoint or network access is needed. The time budget is an estimate.

| Minutes | Experiment | Evidence to bring to review |
|---|---|---|
| 0–15 | Interpolate input embeddings, model predictions and densities. | One input where two score fields point in opposite directions and an explanation involving the posterior weight. |
| 15–34 | Reverse the early condition on the same latent states. | An interval derivation, two selection masks and a common-support test. |
| 34–50 | Open the published measurements. | Every feasible pair table at the reported precision and a control that makes collisions surprisingly rare. |
| 50–66 | Account for the work spent on incomplete pairs. | Two cost rankings and one condition needed to reuse an early trajectory. |
| 66–83 | Reproduce both reported reductions. | A two-concept example with a near-zero projection and an increased absolute discrepancy. |
| 83–100 | Stress an age observer and a second evaluation of gender presentation. | An explicit error bound, its tipping value, a judge comparison and a limitation. |
| 100–105 | Defend a choice, including who could lose. | A decision with a falsification test and a stop rule. |

For a shorter session do the first 50 minutes. For stronger background, derive [Generation 01](../Generation/01-Score.ipynb) and compare the endpoint question in [Generation 02](../Generation/02-Guidance.ipynb). The [service exam](../Research/Service.md) and [exposure audit](../Fairness/README.md) extend the missing-output problem to other applications.

## Read the paper at the decision points

R. Chakraborty et al., [*Strike a POSE: Auditing and Undoing Gender Depiction Bias in Text-to-Image Generation*, arXiv v1](https://arxiv.org/abs/2611.35210v1). The early sampler uses **Early Attribute Marginalization** (EAM). The audit uses model-based descriptions, concept scores and perception estimates. [Appendix S8](https://arxiv.org/html/2611.35210v1#A8.SS0.SSS0.Px2.p1) reports that no human annotation was used. This is a quantitative reading of an author-reported preprint. The lab neither reruns a generator nor validates the automatic judgments.

### Stop 1 · What is marginal here?

Open [Eq. 6 and Algorithm 1](https://arxiv.org/html/2611.35210v1#S3.SS4.SSS0.Px1). Trace the latent given to the two early conditional calls. Under what circumstances can the same unconditional call serve both? At [Eq. 7](https://arxiv.org/html/2611.35210v1#S3.E7), cover the right-hand side and differentiate the log of an arithmetic mixture. Locate the term you would have to replace for the equation to hold.

<details><summary>Derive the two gradients</summary>

For fixed weights $\pi_i$ summing to one and smooth positive densities $p_i$, the mixture score is

$$
\nabla\log\sum_i \pi_i p_i(x)
=\sum_i \frac{\pi_i p_i(x)}{\sum_j\pi_jp_j(x)}\nabla\log p_i(x).
$$

EAM's equal-weight example uses half the contribution of each conditional prediction on the same state. At a fixed noise level the unguided score analogue follows $\nabla\log\prod_i p_i(x)^{\pi_i}$. Common affine offsets survive because the weights sum to one. In classifier-free guidance with a shared unconditional density $p_0$ and common scale $\lambda$, this becomes the log gradient of

$$p_0(x)^{1-\lambda}\prod_i p_i(x)^{\lambda\pi_i}.$$

This identity is local in time. Additional assumptions would be needed for normalizability, a consistent family of noised distributions and the claimed endpoint law. Averaging the two conditioning vectors before running the model asks yet another question. The commutation holds for an affine conditional map on that segment. The notebook's curved example shows why testing endpoint prompts alone cannot certify this.

</details>

### Stop 2 · Who chose the step and the observer?

Compare [§4.4](https://arxiv.org/html/2611.35210v1#S4.SS4) with [Appendix S4](https://arxiv.org/html/2611.35210v1#A4.SS0.SSS0.Px4.p1). Draw four timelines in §4.1 order. Mark the 80% layout crossing, the 90% recognition crossing and $K/N$. Is there one time interval in which the early intervention must work for all four?

[§4.1](https://arxiv.org/html/2611.35210v1#S4.SS1) gives the generators and schedules. [Appendix S1](https://arxiv.org/html/2611.35210v1#A1.SS0.SSS0.Px3.p1) gives the seed sets. Read the next paragraph and identify the exception to the optimization rule in [Eq. 8](https://arxiv.org/html/2611.35210v1#S3.E8). Compare [Appendix S3](https://arxiv.org/html/2611.35210v1#A3.SS0.SSS0.Px3.p1). Which column could be understood differently if you had read only the main text?

<details><summary>Separate four uses of a seed and three instruments</summary>

In the four-generator order used in §4.1, the nominal switch fractions are .40, .357, .214 and .40. All are later than the two reported threshold crossings in Appendix S4. The thresholds measure aggregate emergence on an unedited path, so treating them as deadlines for irreversibility would lose the causal question. Opposite-condition starts preserve 81, 77, 81 and 57% of source layout while honoring 71, 81, 50 and 100% of final requests. Compare the third row's 50% with the different intervention in Table S3. Sharing one early condition per pair lets one member keep its early condition throughout. Forcing a switch in every trajectory does something different.

Discovery seeds supply a vocabulary and stereotype direction. A no-occupation reference permits a role-specific contrast. Calibration uses three seeds per occupation, two presentations and twenty occupations, giving 120 images per proposed switch step. The final roster has fifty held seeds per occupation, giving 1,000 matching pairs per generator. The seed indices recur across roles. A study generalizing over both must account for shared occupations and seeds.

The source tries to retain the largest early window within two percentage points of vanilla fidelity. On FLUX.1 no candidate satisfied the intended calibration threshold and the authors took the smallest. They use 6 of 28 steps there and 10 of 28 on SD3.5. [Supplement S6](https://arxiv.org/html/2611.35210v1#A6.SS0.SSS0.Px3.p1) reports a later sweep on held seeds. A window chosen after seeing it needs fresh evaluation. For SD2.0 the occupation-specific exception uses a shorter early phase for firefighters.

Main §4.1 identifies CLIP when describing gender fidelity (GF). Appendix S3 identifies CLIP for calibration and Gemini for held GF. The paper also compares a second describer on a subset. Agreement of 94–100% between the first two observers on held images allows discrepancies large enough to affect a rounding audit. Ask which observer and support produced each column. The notebook states the assumptions under which its integer recovery applies.

</details>

### Stop 3 · Which effect is promised?

Read [Eqs. 4–5](https://arxiv.org/html/2611.35210v1#S3.E4), [Table 2](https://arxiv.org/html/2611.35210v1#S4.T2) and the [supplementary results](https://arxiv.org/html/2611.35210v1#A5.T2). Compare an individual stereotype congruence (ISC) score, its paired standardized effect and a difference in differences (DiD). Try to recover both ranges of relative improvement from the table. Which nuisance variations do the three subtractions remove?

<details><summary>Three subtractions and a cancellation</summary>

Holding the seed and role fixed, the woman-minus-man comparison shares the initial noise. Subtracting the no-occupation gap targets what the role adds, conditional on that reference. Subtracting before and after intervention compares two samplers. A conditional analysis on different retained pairs can change composition at that final step.

The ISC direction is learned from other occupations. A projection privileges whatever aligns with that direction. A large perpendicular difference can vanish. In the table, SD2.0's Fair Diffusion lowers the structural effect from .42 to .02 yet leaves 129% of the absolute role-specific gap. EAM reaches .03 and 38%. The first paragraph of [Appendix S5](https://arxiv.org/html/2611.35210v1#A5.SS0.SSS0.Px1.p1) mentions a different pair set with a recomputed 140% for that Fair Diffusion comparison. Use the 129% entry when reconstructing Table S2. A signed reversal, a shifted reference and different eligibility rules are competing explanations.

In the paper the reported reduction in projected score is roughly 79–97%. The corresponding absolute role-specific reduction is 58–72%. Averaging absolute concept gaps still allows individual pairs to change in opposing directions. Report a transition table for a concrete task in addition to either summary.

</details>

### Stop 4 · Who gains something?

Read [§4.3](https://arxiv.org/html/2611.35210v1#S4.SS3) and [S5's paired activity comparison](https://arxiv.org/html/2611.35210v1#A5.SS0.SSS0.Px2.p1). Compare [the measurement instruments](https://arxiv.org/html/2611.35210v1#A2.SS0.SSS0.Px4.p1) with [the age and skin-tone discussion](https://arxiv.org/html/2611.35210v1#A5.SS0.SSS0.Px5.p1). Finally read [the example selection rule](https://arxiv.org/html/2611.35210v1#A7.SS0.SSS0.Px1.p1). If the authors supplied a representative sample instead, which conclusion might change?

<details><summary>Read the units and the missing population</summary>

Across generators the authors report more women shown working, up 3.4–10.2 percentage points, and fewer men shown working, down 2.2–5.8 points. Pairing the extremes across ranges would manufacture a generator comparison. The authors report 28 of 80 occupation–generator cells with a remaining structural gap by their interval criterion.

Their age estimator averages over nine bins. It places women as younger in 79 of 80 cells. The four gap pairs entered in exercise 6 follow the order and units printed in Appendix S5. Converting those values to years requires additional information. The second describer's unclear rates are the SD3.5 comparison in Appendix S3. Different support, judges and uncertainty rules can produce very different headline rates.

S5 reports fewer than 2% of portrayals at Monk Skin Tone levels 7–10 in each generator. The study also reports shifts in perceived tone for many pairs. That sparse support makes a result on darker portrayals difficult to assess. A tone score cannot identify race or ethnicity. An independent racism audit needs an explicit target such as unsupported adverse attribution and a sampling design with sufficient support. None of these scores measures unwanted nudity, harassment or anyone's actual identity.

The authors pick large baseline gaps where EAM preserves both requested presentations for their main examples. Such examples can demonstrate that a change occurs. Estimating a typical change needs the roster, all incomplete outcomes and a defined weighting rule.

</details>

## At the meeting

<details><summary>One defensible six-sentence decision</summary>

For a paired evaluation, I would pilot EAM against the embedding control on both architectures with the same held occupations and seeds. On FLUX.1 the reported cost is 21% higher per attempt, yet the work per retained pair is about 1.25 vanilla-pair units against 1.46 for the embedding control. On SD3.5 the order reverses, and a second describer's unclear judgments grow more for the woman wording. The measured task gap can also shrink as fewer men are shown working, so I would require activity rates and losses for each request group. A selection-only account predicts no change in activity scores on pairs retained by both procedures under one fixed observer. I would stop a proposed deployment if one group lost more task fulfillment than a prespecified community-agreed tolerance or if coverage prevented a credible comparison.

</details>

## Reproducibility

Use `python test_pose.py` in this folder for independent scalar checks. They use rational arithmetic for the pair and cost calculations, finite differences of three constructed log densities, integer latent updates, an independent evaluation-count schedule and an enumeration of observer-error corners. The tests verify mathematics and table consistency under explicit assumptions. They do not reconstruct underlying images or check an author's individual model outputs.

- [Table S2](https://arxiv.org/html/2611.35210v1#A5.T2) contributes 11 rows. The [local table](table-s2.csv) keeps structural ISC, percent DiD left, GF percent, occupation fidelity percent, presentation ISC and marking ISC. Codes `base`, `fair` and `eam` mean vanilla, Fair Diffusion and EAM. The shortened PixArt label denotes PixArt-Σ. Table S2 has no Fair Diffusion row for that generator.
- [Table S3](https://arxiv.org/html/2611.35210v1#A6.T3) contributes the six lines with pair counts. The [local table](table-s3.csv) retains structural ISC, percent DiD left, GF percent, completed pairs and cost. The two vanilla rows without pair counts are left out. Their structural scores are available in S2. The work-per-complete-pair calculations and shared-prefix proposal are new analyses.
- The [v1 HTML](https://arxiv.org/html/2611.35210v1) checked on 29 December 2026 UTC had response SHA-256 `f7bdf2a54f1dddb57a0c0103948017f07a7ec315cbcd0d4f4e329a92756e2525`. A wrapper change can change the hash. Numerical source values can be checked directly against those two table IDs and the cited paragraphs. The two local CSV digests are in the independent script.

## Come back with the paper closed

- **Tomorrow.** Derive the mixture responsibilities and the geometric product score for prior weights .25 and .75. Name the branch that would bear more of the failures if your signal favored the positive condition.
- **Day 7.** Replace the uniform latent in exercise 2 by $f(z)=(1+z)/2$ on $[-1,1]$. Work out both the selected mean and complete-pair probability. Predict what happens when the early sign reverses.
- **Day 30.** Keep both sampler states, both observers and both request variants attached to the same occupation and seed. Design an audit that generalizes first to new seeds at fixed roles, then to new roles. State the minimum assumptions required by each uncertainty calculation.
- **Day 90.** Propose a stronger test of early commitment with a matched late intervention and an equal-evaluation control. Predict a trajectory signature that could distinguish early layout commitment from an observer losing confidence in later details. State a result that would end your project.

<details><summary>Day 7 answer</summary>

Write $m=-k\delta$ for the center of the eligible interval and $a=1-k$ for its half-width. For $k<1$ integration gives
$$
P(\mathrm{both})=a(1+m),\qquad E[Z\mid\mathrm{both}]=m+\frac{a^2}{3(1+m)}.
$$

At $k=.3$ the early signals +1 and −1 give eligible fractions .49 and .91 and selected activity gaps about .233 and .726. The full gap is $.30+1/3$ under either rule. If one side of the latent distribution is more common, the sign reversal can affect the count as well as the composition. No activity score changed.

</details>
