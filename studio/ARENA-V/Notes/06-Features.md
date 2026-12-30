# W18b · Did the control repair a feature?

Two rival explanations fit the result. Start with the direction test. Use the count bounds to check your answer. The original partition repair has landed.

**Prediction.** You keep every reconstruction error's length and its projection onto the original activation. You turn the remaining error in a random direction. Should the number of recoverable features fall? If it rises, does that mean there was no structure?

**Why this matters today.** [#498](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/498) reports that the partition fix changed 62 classifications among 801 scores overall. The subgroup count moved from 59 to 57 out of 250. The [#507 notebook and guide](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/507/files) report 92 on the original reconstruction. The 62 count applies to the wider set. It cannot supply the transitions between the 92 and 57. For a second comparison, consider the W18b question about keeping only the four closest neighbours active.

The daily review proposed keeping radial error while randomizing the rest. The initial hypothesis was a drop from the reported 37%, with subjective confidence .70. That proposal did not specify a tolerance or a required number of runs. Keep it as an unscored direction forecast. There is a rival worth calculating first.

## The exact diagnostic

Write the reconstruction as $\hat x=x+e$, with nonzero $x$ and $e=\alpha x+u$, $x^\top u=0$. Replace $u$ by $u'$ drawn uniformly from the sphere of radius $\rho=\|u\|$ perpendicular to $x$ in $d$ dimensions. For a fixed pre-threshold reader $v$, let $v_\perp$ be the part of $v$ perpendicular to $x$. Conditional on this row,

$$
E[v^\top u']=0,\qquad
E[(v^\top u')^2]=\frac{\rho^2\|v_\perp\|^2}{d-1}.
$$

Symmetry gives equal second moments along the $d-1$ orthogonal axes and their sum is $\rho^2$. If the original error is aligned with the reader, rotation spreads it over many dimensions and **reduces** the noise in precisely the coordinate we test. If the original error is orthogonal to the reader, rotation introduces noise.

**A one-minute example.** Take $x=(1,0,0)$ and the unit reader $v=(0,1,0)$. Compare two unit errors, $u=(0,1,0)$ and $u=(0,0,1)$. Their squared readout errors are 1 and 0. Both randomized controls have expected squared error 1/2. One improves and one gets worse. At dimension 1,025 the corresponding expectation is 1/1,024. The original signed scores may also compensate the radial error. Do the split before applying the feature threshold.

**Control for a control.** For arbitrary fixed linear $v$, the squared error of the actual reconstruction on the reader is $(\alpha v^\top x+v^\top u)^2$. Subtract the randomized expectation, $(\alpha v^\top x)^2+\rho^2\|v_\perp\|^2/(d-1)$. The excess splits into an orientation term and a signed cross term. A random sign on the whole perpendicular vector keeps every squared projection intact and zeros the cross term in expectation. Thus the original, the paired signs and the random direction address three distinct questions. Reuse the same sign for all readers on that row. The analytical result is pre-threshold, before multiplier fitting. It cannot determine the W18b recovery count by itself.

**Test design.** On the same held-out text pieces, score the intact reconstruction, radial-only, both perpendicular signs and several direction draws. Keep one valid split throughout. Estimate the linear diagnostics before refitting, then refit only the allowed multiplier on fitting texts in each arm. Reapply the same nonlinearity and original success cutoff. Report paired gains and losses and continuous scores. Condition on text position and use a separate set of passages for selecting features if claiming transport. Preserve zero-error rows, and isolate zero-norm originals where radial direction is undefined. Resample whole passages and repeat dictionaries if generalizing to new training runs. Direction draws measure numerical uncertainty under the chosen null. They supply no new passages.

**Decision.** If the sign control matches intact performance while isotropic rotations improve it, investigate excessive concentration of residual error in the readout directions before crediting recovery to new structure. A sign-sensitive gain pointing in the expected direction on held-out text, persisting with the same reader and selection procedure, supplies evidence for signed compensation. Compare against within-position, covariance-matched residuals because isotropic rotations also remove ordinary anisotropy. A result that depends entirely on isotropy gives weak evidence about the dictionary's semantic mechanism.

**External check.** [Decomposing the Dark Matter of Sparse Autoencoders, Fig. 2 and §A.1](https://arxiv.org/html/2410.14670v2) reports $R^2$ from .15 to .72 for linear error prediction and cosine near .5 for predicted errors with activations. Those results motivate looking beyond shrinkage. They come from different dictionaries. For a shorter exercise, choose this example or the 35-to-149 count question. Leave the existing M10 return intact.

## What survives without item identities?

**Prediction.** Of 250 features, 92 clear a threshold with their ordinary errors and 57 clear it after moving errors between text samples. How many features changed status?

**Key.** The [B04 README hunk in #507](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/507/files) supplies the two totals. Let both-pass count be b. The possible range is 0 through 57. Then 92 − b lose, 57 − b gain, and 149 − 2b change. At one extreme 35 lose and none gain. At the other 92 lose and 57 gain. The net 14 percentage point drop is exact. The claim that the shuffle selectively disables 35 features is much stronger.

**More important for inference.** The hunk also discloses that the evaluation half selected the features without a twin. The rotation now stays inside each partition. That repair addresses one leakage path. The sampled 250 are still a selected group. Test transport by selecting missing features on partition A, fitting the multiplier on B and reporting paired outcomes on C with the threshold fixed. Rotate by whole piece of text. On each fold, report how many features still meet the original eligibility condition before interpreting apparent recovery. Keep paired feature records and resample texts for a text-generalization claim. Rerun dictionaries for a claim about training seeds.

**Backup only.** If the rotation exercise is declined, replace one interpretation question after the two W18b proportions. Retain the W18/M10 review. If the paired table is already available, ask for the transport test only.

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
