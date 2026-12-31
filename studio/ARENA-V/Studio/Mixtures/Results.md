# The same scores tell opposite stories about transfer

**The planned conjunction failed.** The negative pooled relationship replicated on 3,077 different photos. The within-breed estimate was small and positive. Its upper limit extended beyond our proposed equivalence margin. We cannot claim that the residual relationship was negligible by that standard.

![Immediate scores have a negative slope between species despite small positive slopes inside each species. Moving the answer site changes the ordering of species means. Correlation as a function of prevalence crosses zero twice at the immediate site.](mixtures.png)

[Prospective decision](Design.md) · [Full report](full.txt) · [Replot](figure.py) · [Exercise](01-Within.ipynb) · [Record linkage](README.md)

## 1 · What is actually paired?

For each system take the correct-minus-foil score on the permuted-ink control, subtract the same score on the readable wrong word, and average the two template contrasts or correctly oriented answer orders. A positive value means the word cost the system evidence for the true animal. We use the assistant's forced A and B logits at two sites, even when the unrestricted answer would have a different format. The repeated displays on one photo never become independent observations.

This calculation can disagree with [the event that both encoders flip](../Transfer/Results.md). A system starting with a large positive margin can lose many logits without changing its decision. Conversely a tiny loss can flip a marginal case. The present comparison measures **co-variation of changes**. Neither comparison by itself identifies what the models have in common internally.

## 2 · Read the two gates separately

| CLIP and immediate assistant | Discovery, 592 | Confirmation, 3,077 | Confirmation percentiles, 5th to 95th | Rule |
|---|---:|---:|---:|---|
| Pooled correlation | −.7503 | −.7246 | −.7379 to −.7115 | Upper below −.50. Passed. |
| Residual correlation within breed | +.0387 | +.0840 | +.0505 to +.1173 | Both inside (−.10,+.10). Failed. |

Each replication draw resamples whole paired photographs within each breed, retaining the target species and breed weights. We re-estimate the means on every draw. The two endpoints describe marginal bootstrap percentiles. Passing requires all three one-sided conditions. A positive coefficient can be statistically distinguishable from zero and still be small enough to pass an equivalence gate. Here the observed interval clears zero but runs past +.10. Changing the cutoff to .12 after reading this table would answer an exploratory question.

Excluding any one breed leaves the pooled coefficient between −.7332 and −.7201, and the residual between +.0776 and +.0943. All those residual point estimates are inside the margin. A deletion range is a sensitivity check, not an uncertainty interval. The inference assumes approximately independent photos representing the same breeds. It leaves out shared photographers, animals, rendering details, estimator selection and changes in model training.

## 3 · Why can two positive relationships give a negative one?

On the extension the immediate correlation is +.0871 for cats and +.0727 for dogs. Balance breeds separately within species. Then look at the means.

| True species | Printed noun | CLIP loss | Immediate assistant loss | After-prefix assistant loss |
|---|---|---:|---:|---:|
| Cat | DOG | 5.24969 | +.19506 | +.25687 |
| Dog | CAT | 7.63178 | −.03850 | +.39961 |

CLIP loses more on dogs. The immediate assistant loses more on cats. Pooling creates a negative between-species covariance. Divide the within- and between-species terms by the product of **total** standard deviations. They contribute +.01998 and −.74456, summing to −.72458. If we group by breed instead, the two contributions become +.01827 and −.74285. The +.08402 residual correlation uses the **within-breed** standard deviations. It cannot replace +.01827 in that sum.

At the later site, the assistant also loses more on dogs. The between-species term changes sign. No photographs changed. Nor did CLIP. The prefix and its score position changed together. Neither the word nor species varied independently. Calling this a species mechanism would outrun the experiment.

**Twenty-minute exploration.** Change the population in [the desk](../../STUDY.html) under **Experiment → Mix populations**. Let $p$ be the target weight of cats. Keep all conditional distributions fixed. For variables $X,Y$ with species means $x_c,x_d,y_c,y_d$ and within-species covariances $C_c,C_d$,

$$C(p)=pC_c+(1-p)C_d+p(1-p)(x_c-x_d)(y_c-y_d).$$

Use the same formula for the two variances. Determine when the sign flips without calculating either variance. Why is the result different for the later letter?

<details><summary>Derive the two thresholds</summary>

On the extension the pooled immediate covariance is approximately

$$.00351117-.55592464p+.55636770p^2.$$

Both total variances are positive everywhere, so solve the quadratic. It is negative for cat shares between **0.636% and 99.285%**. Each pure population has positive covariance. Even a group with one percent of total weight is enough for the reversal here. At the second site the two component covariances are positive and so is the mean-difference product. The overall sign stays positive. The [arithmetic](mix.txt) and [code](mix.py) check direct reweighting at selected values. The pure-cat pilot has a different sign. A rule inferred from the extension need not transfer back to the pilot.

This is a post hoc, finite-population example of Simpson's paradox. It describes reweighting the recorded distributions and makes no claim to identify a causal adjustment set.

</details>

## 4 · Can you predict the next within-breed difference?

| Encoder with assistant | Pooled | Within species | Within breed |
|---|---:|---:|---:|
| CLIP, immediate | −.7246 | +.0785 | +.0840 |
| CLIP, after prefix | +.3443 | +.1381 | +.1171 |
| SigLIP, immediate | −.6216 | +.0195 | +.0242 |
| SigLIP, after prefix | +.2537 | +.0262 | +.0316 |

These two residual columns are correlations after centering, not averages of group correlations. Fit both encoder effects jointly on breed-centered discovery data. Freeze the slopes. Predict differences in the assistant's response for two photos from the same breed. Relative to predicting zero differences, the reductions in weighted squared error were **0.422%** immediately and **0.925%** after the prefix. Neither exceeded 1%. A model that separately estimates a mean from the test set for each new picture would require extra information. The paired loss can instead be evaluated using only the two differences and the frozen coefficients.

**Forecast review.** Our .65 bet on the conjunction incurs a Brier loss of .4225. The positive after-prefix pooled forecast at .90 incurs .01. The .30 forecast of an improvement above 1% at either site incurs .09. The outcomes share data. Treat them as a record of what surprised us.

**Next test.** Cross the word and animal independently. Include both letter orders, both response sites, a blank and the scrambled control. Add a second noun pair with comparable rendering. Select a predictor on whole categories, preserve its signs, test on new categories and record whether a judge actually sees the measured failure in the emitted answer. This experiment would change the design that created the confounding.
