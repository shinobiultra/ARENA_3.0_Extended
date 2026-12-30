# Can a sound certificate deny equal service?

[Exercise](01-Certify.ipynb) · [Worked notebook](01-Certify-solutions.ipynb) · [Reader and request generator](stencils.py) · 95–120 minutes

A print shop needs a visual reader to recover an intended glyph on the left or right side of a ticket. The service will only answer if it can prove that a small change to the pixels cannot alter its prediction. The small printer gets many more blanks. **Does that mean its images are less robust?**

Run either notebook from this directory with the [Studio environment](../requirements.txt). The exercise contains seven functions to fill in and tests beside each one. The examples run offline on one CPU thread with NumPy, SciPy and Matplotlib. The 45-minute route covers geometry and exact vote probabilities through section 3. Continue through section 6 to audit the service rule. [Robustness 01](../Robustness/01-Geometry.ipynb) is useful preparation.

<details><summary>Open after making a forecast · What the experiment found</summary>

Every source is printed in both formats. The visual reader uses three orthogonal templates chosen by a fixed text grammar. Both formats have **80% clean accuracy**. The distance to the nearest decision boundary agrees within each pair. Every decision is stable throughout the open pixel ball of radius 0.10. A transcription fault on one copy in five makes some stable answers incorrect.

![All geometry-certified answers clear the gate. The top-only probability rule serves 75% of small prints and 100% of large prints. At the finite vote budget, expected service falls to 13.2% and 65.7%.](service.png)

The print settings bundle size with a change in the third glyph’s imprint. Switching size also switches the registered question and stencil bank. With the top two scores held fixed, the third score alters how noisy votes split. Giving one rival all the nonwinning mass makes a conservative bound looser for one format. A finite audit makes proving the required radius harder still. Holding the third score fixed eliminates the gap in this design.

| Per assigned request | Small | Large |
|---|---:|---:|
| Expected answer rate | 13.15% | 65.68% |
| Expected correct service | 10.52% | 52.54% |
| Expected incorrect service | 2.63% | 13.14% |
| Expected withholding | 86.85% | 34.32% |
| One fixed run, correct / wrong / withheld | 22 / 8 / 210 | 122 / 31 / 87 |

The expected rates integrate over both pilot and audit noise. Dividing expected successes by expected returns gives about 80% in both formats. An audit reporting only accuracy among returned answers can miss a **52.53 percentage point difference in access**. The first pair has an exact decision radius of 0.1414 in each format, while the top-only bounds are about 0.0721 and 0.1405. The paired intervention identifies a mechanism here. The design makes no population claim about real printers, demographic groups or deployed assistants.

</details>

## The guarantee to defend

The independent pilot nominates a class with nine votes. A second bank of 256 votes yields a one-sided binomial lower limit. Noise has standard deviation 0.20 in each raw pixel. Allocating 0.05 across all 480 assigned requests gives at least 95% simultaneous confidence over the Monte Carlo draws for this fixed roster. The minimal passing count is 204. With 203 or 204 wins the lower limits both establish a majority. The corresponding radii of about .09758 and .10007 fall on opposite sides of the service rule. This protects the *smoothed classifier’s decision* within the specified open ball at fixed prompt. The intended mark may be different. The proof does not cover changed prompts, changed processing, new unbudgeted audits or accuracy on a new population.

The notebook checks direct pixel votes, two quadrature orders, exact binomial inversion and enumeration of all 19,683 possible pilot vote sequences on one display. The complete finite roster includes repeated copies. The service bars therefore describe a specified request mix without population error bars.

## A research extension for a small vision–language reader

**Can explicitly estimating the strongest rival reduce withholding at the same proof confidence?** Try a tiny nonlinear reader with three fixed answer codes. Cross print size and third-ink intensity independently. Keep prompts and all alternate renders of one source together when splitting. Freeze a checkpoint, preprocessing, noise scale, radius, vote budget and tie rule using development sources. Generate 120 new independent source tickets, each with four paired renderings. At 265 votes per request this is 127,200 reader evaluations, batchable on a CPU for a small CNN. The two policies can reuse the same votes.

1. For a fresh family of 480 requests and two policies, allocate error $a=0.05/(480\times2)$ per policy and request. Keep pilot and audit separate. The original top-only policy uses one lower tail with allowance $a$.
2. For the challenger, use $a/3$ for the candidate lower bound $L$ and each rival upper bound $U_j$. Form each upper bound by inverting the lower limit for failures. Use $B=\min(1-L,\max_j U_j)$. Require $L>B$ and $\sigma[\Phi^{-1}(L)-\Phi^{-1}(B)]/2\ge r$. The union bound permits dependence. A stronger population bound may lose in finite samples because every individual tail must be more conservative.
3. Predeclare the primary contrast as the change in the small-minus-large **correct delivery** gap, averaging over equal ink levels. Report wrong returns, withholding and clean performance separately. Resample whole independent source tickets with all renders and both policies for a paired interval. This estimates uncertainty across sources and their audit draws at a frozen checkpoint. The simultaneous proof guarantee addresses a separate question.
4. Include the orthogonal reader as a positive control. A nonlinear reader may change its decision under smoothing. Check smoothing-induced changes before attributing a disparity to the certificate. If the gap closes by suppressing correct deliveries on large tickets, report that cost. An uncertified point has unknown true robustness unless an independent argument settles it.

## Closed-book returns

| When | Reading and test |
|---|---|
| Day 2 | From [Cohen et al., Theorem 1 and §3.2](https://proceedings.mlr.press/v97/cohen19c.html), derive the two probability bounds and the five-vote failure caused by reusing the pilot. Would an infinite audit repair an unlucky nine-vote pilot? |
| Day 9 | Redraw [Jones et al., Figure 1](https://arxiv.org/abs/2010.14134) with the ticket service. Which denominator changes when the threshold rises? |
| Day 30 | Use [Mohapatra et al., Figure 1](https://proceedings.mlr.press/v130/mohapatra21a.html) to challenge the assumption that smoothing preserves the underlying decision. Identify the precise step in section 2 that depends on orthonormal stencils. |
| Day 60 | Return to [Inference 04](../Inference/04-Support.ipynb). If every small print also had stronger third ink, which missing observations would distinguish scale and ink? |
