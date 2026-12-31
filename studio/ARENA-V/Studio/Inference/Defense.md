# Defend the lamp study

Use one prompt per review. Write a target quantity and a numerical prediction before opening a solution. Score one point for the calculation and one for the scope of the conclusion. Repeat missed prompts with changed numbers two days later.

## Day 1 · Who is random?

Forty images are evaluated under four independent refits. For a paired contrast, image, refit and residual standard deviations are 0.3, 0.2 and 0.4. You can buy 40 more images under all four refits or four more refits on the original images. Which purchase lowers the standard error more for a population claim?

<details><summary>Derive both designs</summary>

For 80 by 4, variance is 0.09/80 + 0.04/4 + 0.16/320 = 0.011625. For 40 by 8, variance is 0.09/40 + 0.04/8 + 0.16/320 = 0.00775. The second design gives SE about .088 versus .108. If the four refits are themselves the full target, their identities are fixed and purchasing different ones changes the question. Revisit [01](01-Crossed.ipynb) if you treated rows as independent.

</details>

## Day 3 · Which null did you calibrate?

An investigator tries ten sites and both signs. The candidate locations are tightly correlated. Every image has three paraphrases. Which transformations of the observations would leave the relevant null distribution invariant? What happens to the test if every effect has mean zero but strongly asymmetric signs?

<details><summary>Specify the randomization unit</summary>

Average paraphrases by image first under a locked rule. Under independent, centrally symmetric image vectors, flip one sign per image and recompute the maximum absolute score over all candidate sites. The same sign applies to all locations within the image. Include any dose search in the replay. If an effect takes +1 with probability .9 and −9 otherwise, its mean is zero, yet nine positive observations occur with probability .3874. A one-sided test applied to that event could report 1/512. The symmetry assumption is doing work. See the [full experiment](02-Selection.ipynb).

</details>

## Day 10 · What did zero buy?

There were zero newly harmed cases and zero fixed cases among 100 independent image pairs. A reviewer demands equivalence within two points at one-sided level .05. Can you certify it with the conservative paired procedure? How would you bound new harms alone?

<details><summary>Compare two error budgets</summary>

The conservative upper endpoint for the difference is 1−.025^(1/100), about .0362. The lower endpoint is its negative. Equivalence is unresolved. A separate one-sided 95% upper limit on the probability of a new harm is 1−.05^(1/100), about .0295. Neither meets the two-point criterion. A larger study must plan for nonzero flip probabilities. The [rare-group lab](03-Rare.ipynb) separates zero-event arithmetic from power.

</details>

## Day 30 · Which counterfactual is missing?

In the [camera example](04-Support.ipynb), the population risk difference equals .1q−.084 for unknown treated risk q in the darkest group. Suppose an independent camera study establishes an upper bound q ≤ .5. What can you conclude? Can that experiment identify the effect of replacing only the contrast state inside the model?

<details><summary>Separate the camera and the hidden intervention</summary>

Taking the stated bound as known, the camera effect lies between −.084 and −.034. If .5 is an estimated confidence limit, carry its uncertainty and any uncertainty in the other cells into the claim. The camera trial changes both contrast and metadata. It observes no mismatch between them, leaving any reader term proportional to their difference untested. Query the actual model for the intervention effect and defend any bridge to ordinary camera use separately.

</details>

**Final transfer.** In an image audit with many prompt templates and several independent model fits, choose the group of greatest concern before inspection. Underline the contrast you plan to report. Write one negative control for measurement error, one assumption justifying an interval and one observation that would make you decline a causal interpretation.
