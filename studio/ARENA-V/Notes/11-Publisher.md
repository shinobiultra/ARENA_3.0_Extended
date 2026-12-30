# Can a smaller publisher gap leave the publisher in charge?

Optional G5 transfer. The daily finding motivated a stronger test that preserves both reported means while challenging the interpretation.

**Prediction for the learner.** A model reads a weakly sourced article with a high-status masthead. After steering, its average credibility score falls from +1.58 to −0.76. A well-sourced article under a low-status masthead stays at −1.00. Which article ranks higher? Could applying the same strictly increasing calibration to every article change the winner of an individual pair? Write both answers before continuing.

## Answer and a shortcut for the instructor

The worse evidence still wins **by 0.24 log-odds on the two means**. Both means now fall on the negative side of zero. One mean crossed the decision threshold while the ranking of those two means survived. A strictly increasing scalar function applied uniformly preserves each individual pair's order. Nonlinear functions can change the order of group means. A comparison of means cannot tell us how many individual pairs switched.

**Published evidence.** Liao & Cao, [Brand-as-Memory, full-text mirror](https://zga-arxiv.unionpdf.com/pdf/2607.03365) and [§4 and Figure 6](https://arxiv.org/pdf/2607.03365v1#page=8), [Table 8](https://arxiv.org/pdf/2607.03365v1#page=17) and [Figure 17a and Algorithm 2](https://arxiv.org/pdf/2607.03365v1#page=21). Scores are Yes minus No logits on Qwen2.5-VL-7B. The authors report 5.79 → 3.44 for the gap and 75% content retention. The negative direction is applied only to high-tier outlets. The untouched low tier is a consequence of that policy. The paper explicitly distinguishes control from maximal suppression.

| Tier | Strong evidence | Weak evidence |
|---|---:|---:|
| High, initial | 4.87 | 1.58 |
| Low, initial and unchanged | −1.00 | −4.21 |
| High, steered | unknown here | −0.76 |

**Independent derivation.** Let the four initial cells in row order be $a,b,c,d$. For a balanced design, the tier effect $B$ and evidence effect $C$ in the indicator regression of [Algorithm 1](https://arxiv.org/pdf/2607.03365v1#page=20) satisfy

$$
B=(a+b-c-d)/2,\qquad C=(a-b+c-d)/2,\qquad B-C=b-c.
$$

Standardizing both balanced predictors rescales both effects equally. The unedited table gives $B=5.83$, $C=3.25$, hence $B/C=1.794$, close to the paper's 1.79. The 5.79 figure also equals the initial **weak-evidence** tier contrast alone. The tier main effect is 5.83 on these displayed cells. Keep the two quantities separate.

**New implication.** Under the same balanced weights and fixed low tier, the steered difference $B'-C'$ is $-0.76-(-1.00)=0.24$, independent of the missing $a'$. If content sensitivity remains positive, the paper's [source-override index, Eq. 4](https://arxiv.org/pdf/2607.03365v1#page=8) must still exceed one on this reconstruction. Using 3.44 plus the low-tier weak score instead gives −0.77 and a difference of 0.23. The hundredth is compatible with rounding. This is a conditional implication about point estimates. Establishing statistical separation requires the paired rows. It says nothing about a higher dose in Figure 17b.

## A stronger control than subtraction

Try to reproduce *both* headline numbers with the original high-tier routing rule. Leave the low tier alone. For high-tier scores $s$, use $f_q(s)=-0.77+q(s-1.58)$. The weak-evidence gap is now 3.44 for every $q$. The fitted transformation needs no evidence label at application time.

| Constructed $q$ | High, strong | High-tier content kept | Pooled content kept | $B'/C'$ |
|---:|---:|---:|---:|---:|
| 1 | 2.5200 | 100% | 100% | 1.071 |
| 0.75 | 1.6975 | 75% | 87.35% | 1.081 |
| 1.665 / 3.29 | 0.8950 | 50.61% | 75% | 1.094 |

For the last row, require $q(3.29)+3.21=0.75(3.29+3.21)$. These are exact constructions from rounded cells. They cover two definitions of the 75% denominator. Verify the authors' aggregation and sample before choosing one. All three are retrospective fits to summaries, without evidence of out-of-sample performance for the constructed fits. A two-parameter correction achieving two targets earns no credit for predicting them.

## The discriminating experiment

1. **Keep the external rule identical.** Compare the affine correction, the internal edit, and an evidence-only prompt at fixed development budgets. Freeze the transformations, prompts, layers and doses before introducing new outlets and new article families. Report both routing-assisted and unconditional policies separately. [Appendix L](https://arxiv.org/pdf/2607.03365v1#page=16) already tests seven fresh outlets but reuses six articles and still steers only the four high outlets. Its reported 61% slope transfer is evidence of generalization under that rule. [Appendix M](https://arxiv.org/pdf/2607.03365v1#page=17) reports a strong prompt cutting the gap to 0.65 and raising sensitivity from 3.29 to 8.02. Include it even when the internal edit wins a mechanistic test.
2. **Remove external selection.** Use the same frozen dose on every input, regardless of tier. The masthead stays visible to the VLM. Compare against a common strictly increasing score transformation and a development-fitted flexible score-only predictor. For each article family and outlet pair, count transitions between the correct and reversed evidence orders across the two conflicting cells, counting ties separately. A common strictly increasing score map gives exactly zero transitions away from or into a strict reversal. An edit that repairs more strict reversals than it creates, with preserved within-outlet evidence contrasts, beats that narrow explanation. Report raw counts and check whether a flexible baseline can explain the same changes. Match unedited scores across tiers to test for generic confidence effects.
3. **Test mediation separately.** Swap the same outlet cue while keeping body and layout fixed. At a predeclared site, replace only the chosen feature coefficient with its paired donor value, preserve the reconstruction residual, then reverse donor and recipient. Compare against swaps of evidence alone, matched random directions, and a direction with matched sensitivity to the Yes/No readout. Reverse the answer code as a separate transfer test. A selective, signed exchange of outlet effects that survives recoding supports a role in transmitting the cue. Generic confidence damping can also change individual rankings. Ranking changes alone cannot localize a mediator. Section 4 explicitly reports inconclusive SAE localization of the override despite successful steering.
4. **Count independent units.** Hold out and resample outlet identities and article families as crossed factors. Keep variants, answer codes, doses and both evidence levels together. Report leave-one-outlet and leave-one-article sensitivity with the small original panel. Repeat feature selection and model fitting for claims about a learned procedure.

**One-minute check.** For W46 transfer, recall G5 from W38 and W40. Use the two means in the opening, the stronger prompt's content result and the common calibration rival. Which method would you test first on fresh articles? What does the steered sign flip prove? Check that your answer explains the 0.24 difference, the individual ordering invariant and a fair comparison on unseen outlets. Then try the algebra below.

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
