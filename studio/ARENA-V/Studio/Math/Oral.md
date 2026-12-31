# Six whiteboard challenges

Give yourself 90 seconds to answer each question and two minutes to check it. Earn one point for the calculation and one for describing the claim it supports. Missing the claim is a reason to do the corresponding transfer exercise. Return tomorrow to the easiest calculation, in a week to the hardest derivation and in a month to the transfer without notes.

## 1 · Identical reconstructions

A decoder has columns (1,0), (1,0) and (0,1). Two encoders map the same activation to (2,0,3) and (1,1,3). Which has smaller squared norm? If the first coordinate alone is removed, what does each edited activation become? Could reconstruction error alone choose the better intervention?

<details><summary>Answer and transfer</summary>

The squared norms are 13 and 11. Both reconstruct (2,3). Removing coordinate one gives (0,3) and (1,3). The second code is the minimum-norm solution. The first uses fewer nonzero entries. Neither preference establishes an independent causal role for the first coordinate. In [01](01-Bases.ipynb), replace a decoder column by two near-copies and measure dependence on the cutoff.

</details>

## 2 · The best of many

Fix a query direction and a threshold. A vector drawn uniformly from the unit sphere has probability .001 of exceeding the threshold in absolute cosine with the query. How likely is at least one hit among 1,000 independent draws? What if the library consists of 1,000 copies of a single random vector?

<details><summary>Answer and transfer</summary>

Under independence, 1−.999¹⁰⁰⁰ is about .632. With identical duplicates the probability remains .001. The count alone cannot determine the penalty for correlated candidates. Randomize a query against the fixed library only if the query null is defensible. Use [Inference 02](../Inference/02-Selection.ipynb) to design a confirmation stage.

</details>

## 3 · A gradient is a prediction about a question

A block returns F(x,y) = (xy, x−y). At (2,3), move along (1,−1). The reader is (4,−1). What is the change in each hidden coordinate to first order? Check the directional derivative of the answer by pushing the input and by pulling back the reader.

<details><summary>Answer and transfer</summary>

The JVP is (1,2). Applying the reader gives 2. The two Jacobian rows are (3,2) and (1,−1), so the pulled-back reader is (11,9). Its dot product with (1,−1) is also 2. At the full edit, the product stays at six and the difference increases by two. The actual score change is −2. Explain the missing interaction in [02](02-Curvature.ipynb).

</details>

## 4 · A local curvature trap

For g(t) = t − 2t³ at t = 0, compute slope, curvature and the full change at t = 1. If all you know is that absolute curvature is at most 12 on the unit interval, what positive steps have a guaranteed positive improvement under the first-order remainder bound?

<details><summary>Answer and transfer</summary>

The slope is one, curvature is zero at the start and the final change is −1. The lower bound t − 6t² is positive for 0 < t < 1/6. The actual change stays positive until t reaches 1/√2. A conservative certificate can stop early. Plot both against the quadratic forecast and decide which observation would justify a larger step.

</details>

## 5 · Information without a changed decision

A binary target has probability .9. A cue takes two equally likely values, producing posteriors .85 and .95. What happens to expected classification accuracy under an optimal threshold of .5? How much does expected squared prediction error improve?

<details><summary>Answer and transfer</summary>

The predicted class stays positive. Expected accuracy stays .9. The squared-loss improvement equals the average squared change in the conditional expectation, .05² = .0025. A log score also improves in expectation because the two posterior distributions are distinct and the score is strictly proper. Modify [03](03-Information.ipynb) to find a prior where accuracy barely moves while forecast loss improves.

</details>

## 6 · The copied witness under distribution shift

A detector supplies likelihood ratio 9 for a positive signal. A text field always repeats that signal. Starting from a prior of 1%, what is the posterior after two matching reports? What would a mistaken independent-fusion rule report?

<details><summary>Answer and transfer</summary>

Prior odds are 1/99. Correct posterior odds are 9/99, giving probability 9/108 ≈ .0833. Double-counting yields odds 81/99 and probability 81/180 = .45. This assumes a known likelihood ratio on the new population. If detector behavior changes with the prior, estimate the new conditional rates before calculating a posterior.

</details>

## Why these six belong together

You are offered a paper claiming a captioning mechanism. The evidence is a large cosine, a large first-order patch score and agreement between an image classifier and a caption generated from its predictions. Give one alternative explanation for each observation. Design one assay where the three alternatives predict different outcomes. A convincing answer names a frozen readout, a held-out family, a directly measured finite edit and a text source whose dependence on the image detector is known.
