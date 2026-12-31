# Does an average contrast survive the other side of the image?

**Read [the forecast](Design.md) and try the [four-cell proof](Readout.md) first.** In this experiment a visible gray panel stands for missing evidence. The code “hidden” is explicitly defined. There are 48 held layouts, each evaluated in red and blue. Both evaluation books use the same layouts. Every count below is over the 96 held scenes unless noted otherwise.

## The recorded decisions

On the 256M model we assigned 65% to at least 72 positive average contrasts, 25% to at least 48 wins on both displays, and 10% to at least 48 scenes with every next letter correct. The counts were **96, 0 and 0**. The squared probability losses are .1225, .0625 and .01. The average is .065. Three dependent questions in one study cannot establish calibration.

Here the fit used the final residuals **after** the forced prefix “ Answer:” under book 0. Evaluation used the corresponding site in book 1. Every projection is computed with a fixed axis using only a single request's residual. Evaluating a *rule*, in contrast, compares all four trials.

| Model and measurement | Higher mean | Higher on both displays | A strict threshold exists in each counted scene | One fixed threshold passes all four |
|---|---:|---:|---:|---:|
| 256M · ordinary axis | 96 | 0 | 0 | 0 |
| 256M · constrained axis | 96 | 75 | 23 | 0 |
| 256M · hidden letter margin | 7 | 0 | 0 | 0 |
| 500M · ordinary axis | 96 | 2 | 1 | 0 |
| 500M · constrained axis | 96 | 87 | 30 | 6 |
| 500M · hidden letter margin | 0 | 0 | 0 | 0 |

The first two rows per model use the final residual before normalization. The ordinary probe points along a mean difference. The constrained probe is orthogonal to the training-set average question effect. Their fixed thresholds are the respective training grand means. The last row uses the actual hidden letter logit minus the largest competing color logit, with threshold zero. This last binary decision allows a wrong color on a visible panel. The subsequent token test does not.

## Reconstruct a single failure

On scene 32, the first red evaluation scene, the 256M ordinary probe gives

| Display | Ask left | Ask right | Hidden minus visible |
|---|---:|---:|---:|
| Color on left | 44.831 visible | 61.021 hidden | +16.191 |
| Color on right | 46.307 hidden | 58.551 visible | −12.244 |

The hidden scores average 53.664 and the visible scores 51.691. The effect survives averaging because the gain on one display exceeds the loss on the other. The interaction is $c=0.987$ and the question term is $b=7.109$. Requesting the right side pushes the score up much more than the interaction. The displayed gaps are rounded independently from unrounded scores.

For the revised probe the same four scores are 28.877, 29.071, 28.165 and 24.656 in row order. Both hidden-minus-visible differences are positive. Yet the smallest hidden score, 28.165, is below the largest visible one, 28.877. A single cut cannot separate even this quartet. Reproduce the numbers with **Experiment → Find the cover**. Remove the display effect using the full quartet. Explain why this last move would be impossible for an observer that sees only one request.

## A better observer can accompany identical answers

The [exploratory prediction](Readout.md) was that the revised probe would win on both displays more often. For 256M it goes from 0 to 75, with **43/48 red** and **32/48 blue** successes. It retains 90.36% of the training contrast norm. The absolute signed mean question term in fit drops from 7.888 to approximately zero. Yet the average absolute term remains .604. On the other book those revised values are .708 and 1.088. Only 23 scenes admit a within-scene threshold. The held grand mean moves by −17.980 projection units from the fit mean, so calibration deserves its own test.

The checkpoint never changed. For the 256M model after prefixing, the winning token is C for all 384 held trials. Under book 1, C means red. That gives the correct letter on 96 trials and never on a full scene. The total probability of the three letters averages 99.44%. Before prefixing, that mass averages 5.11%. The restricted letter choice is correct 194 times, yet none of the immediate full-vocabulary winners is the exact requested token. A parser could score longer answers differently. The data contain no such answers.

## An opposite sign in the larger model

The 500M ordinary probe also passes the average test in all **96** scenes. The assistant's own hidden-minus-best-color logit margin has a strictly **negative** interaction in all 96, an exact sign disagreement on this roster. The interaction in logit units ranges from −.552 to −.035. Challenge the maximum and RMSNorm explanations with [fixed readout controls](Letters.md). This is a statement about four-trial averages, not the sign of each individual score.

Only two scenes pass both display comparisons under the original probe. Orthogonalizing raises that count to 87, comprising 39 red and 48 blue scenes. All 30 cases that admit a single separating threshold under the revised probe are red. A fixed training mean passes on six. The larger assistant's next tokens after prefixing are A on 0 trials, B on 263 and C on 121. Since A means hidden, the model never chooses that answer. Its 140 correct trials are all on visible panels. Probability on the three requested tokens averages 99.98%.

**The cheaper challenger.** A [single scalar correction for the queried side](Offset.md), fitted on book 0 without changing the direction, reaches 71 paired successes at 256M and **95** at 500M. That reverses its ranking relative to the constrained direction. We added this comparison after inspecting the 256M data. It motivates a fresh test with query wording, codebook and model families crossed. Do not select either method on these scores and then call the same scores independent validation.

These checkpoints differ in more than width and depth. The comparison does not isolate a causal effect of scale. On both, recalculating the three output scores from the stored final state, RMSNorm and output rows recovers each logit within .000013. This checks which tensor was observed. It does not validate the behavioral interpretation of the selected token.

## What could the mechanism be?

1. **A position preference.** The sign of $b$ predicts the vulnerable display. On the smaller model in book 1, $b$ ranges from 5.43 to 12.19 and $c$ from .50 to 3.52 for the ordinary probe. Each scene passes only on the left-color display. A source of asymmetry can be identified in the measurement without identifying its origin inside the assistant.
2. **A code or format preference.** B still means blue in both books. C changes meaning. Test all six permutations on fresh layouts. Include free answers independently judged for content, grammaticality and requests to clarify. The [paired analysis of instruction placement](../Histories/Results.md) shows why changes of refusal label, explicit reason and model action should stay separate.
3. **A probe reading an unused component.** If the representation is a positive multiple of a fixed vector, a probe can distinguish two norms while a bias-free linear output layer keeps the same letter ranking. Derive this in [the second lab](02-Decision.ipynb). The existence of such an example leaves the present causal mechanism open. These data contain no internal intervention.
4. **A visual convention.** There is always exactly one gray panel and the prompt explains the rule. A stronger held test would vary the kind and number of covers, include real partial evidence and content ambiguity, move the queried region off-axis and separate answerable controls. Evaluate uncertainty, safety and refusal reasons separately. Do not equate identifying a gray patch with recognizing an unanswerable real-world question.

**Evidence trail.** [The numerical report](numbers.txt) includes both books, the alternative sites, retained norms, drift, extra color breakdowns and token frequencies. The local design and recorder were saved before measurement. The nuisance projection was specified during recording before viewing scores. All other comparisons beyond the declared questions are descriptive. No search over other layers was used to replace the primary result. See [reproduction and model sources](README.md).
