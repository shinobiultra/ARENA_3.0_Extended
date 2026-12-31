# Could we have fixed the observer with one number?

**Twenty-minute replication after [the main comparison](Results.md).** Changing the direction improved the paired test at 256M. A colleague points out that the question changes only one word between left and right. Before attributing the improvement to an important internal direction, try a much simpler explanation.

## 1 · Keep the original direction

Choose a single correction $k$ using **only the fitting set**, then score each new request as

$$s'(x,y)=s(x,y)-ky.$$

Here $y=-1$ means ask left and $+1$ means ask right. Estimate $k$ as the training mean of the question coefficient $b$ in [the four-cell expansion](Readout.md). This gives $k=7.88784$ with the 256M ordinary axis. It uses no hidden information about a new display. Its input at test time is the original score and the question side.

Predict how many sets of two displays it fixes on book 1. In **Experiment → Find the cover** choose **Mean axis + training offset** with both checkboxes off. Use the same scene twice. What did this change in the assistant?

<details><summary>Test the first held scene</summary>

The original left-color and right-color hidden-minus-visible gaps were about +16.191 and −12.244. The correction subtracts $2k$ from the first and adds $2k$ to the second. Both are positive now. Across the switched book it passes on **71 of 96**, compared with **0** for the raw projection and **75** for the constrained direction. All model tokens remain unchanged.

On the same held layouts in book 0 the fitted correction and the constrained axis each get **95**. A change to the letter key can matter even when the method consumes a residual recorded *before* the answer. The codebook is already in the prompt.

</details>

## 2 · Give the simpler rival every advantage

A test scene passes both displays precisely when $|b-k|<c$. For positive $c$ this is an **open interval** $(b-c,b+c)$. A nonpositive $c$ rules out every offset. Determine the largest possible number of intervals containing one point. Use a sweep or check a midpoint between every two consecutive distinct endpoints. Empty intervals contribute nothing. A value exactly at an endpoint cannot be better than both its neighboring segments.

<details><summary>What does this oracle establish?</summary>

In book 1 at 256M the best constant for the original axis passes **76** scenes. The constrained axis without calibration passes 75. You cannot conclude that the second direction is necessary to reach 75 on this panel. The 76 uses the evaluation labels, so claiming it beats a fitted reader on unseen data would be equally mistaken. Given the same oracle freedom, the constrained direction reaches 81. Use [the script](offset.py) to compare both models and both codebooks.

If you subtract a separate $b$ from *each test scene*, a positive $c$ becomes sufficient. This explains the 96 successes on the ordinary axis in the interactive exercise with the question box checked. The extra three counterfactual trials are part of the computation. A demonstration that requires them is different from single-request prediction.

</details>

## 3 · Keep the comparison honest

Run `python offset.py` from this directory. The numbers are a secondary analysis motivated by the observed 256M failure. Neither the fitted offset nor the oracle was the primary test. **Transfer exercise.** With [the earlier answer-order calibration](../Order/Calibration.md) closed, derive what changes if $y$ denotes answer-key order, the score is A minus B and the subject is a real animal. Which intervals can be constructed before knowing the correct species? When does the comparison require both requests?

**Reviewer challenge.** Now let the calibration depend on the displayed color. If a reader has to see the image to compute this correction, have you learned something about the original mechanism? Identify the added information source. Compare against a reader using only that source and a reader with the unmodified residuals. Use different layouts, colors and codebooks for the next measurement.

## 4 · Do the two observers win on the same scenes?

Open book 1 only. Define a win as both display comparisons passing within a scene. Write down lower and upper bounds on the number of shared wins from just the margins, then open the paired counts.

<details><summary>Compare the joint outcomes</summary>

| Checkpoint | Both | Only the fitted scalar | Only the constrained probe | Neither |
|---|---:|---:|---:|---:|
| 256M | 67 | 4 | 8 | 17 |
| 500M | 87 | 8 | 0 | 1 |

At 256M the margins alone permit 50 through 71 shared wins. The revised direction has four more wins overall, but switching readers changes twelve outcomes. At 500M the two sets are nested on these scenes. Of the original-axis and constrained options, adding one fitted coefficient to the original axis gives **95** wins, eight more than the constrained axis without calibration. In 500M an evaluation-set oracle offset reaches 96 for either axis. Neither the 95 nor the 87 is a count of fully correct model responses.

The 96 scenes are paired by color within 48 layouts. A test treating the eight 500M discordances as eight independent draws would need justification. Check how many layouts they involve before designing a replication. Here the eight involve eight distinct layouts. At 256M the twelve involve twelve. These are exploratory comparisons. See [the three-condition case](../Histories/README.md) for what changes when the item identities are missing.

</details>
