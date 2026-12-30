# The photograph with two captions

[01 · Deletion](01-Deletion.ipynb) · [Worked notebook](01-Deletion-solutions.ipynb) · [Independent arithmetic](test_deletion.py)

A camera card has a bright square on the right. A caption says “LEFT”. The reader trusts the caption. Two records in the training set come from the same photograph. If leaving out either record makes the mistake *worse*, what will happen if you remove the photograph?

Write down your answer before opening the notebook. Take one minute to draw two possible curves for the score as both records gradually lose weight. A derivative tells you about the beginning of each curve. You will know exactly what happens at the other end.

**Plan for 95 minutes.** Use a fresh kernel with the [Studio dependencies](../requirements.txt). The default experiment uses NumPy, SciPy and Matplotlib on CPU. It requires no network access, weights or external images. All cards, captions and encoders are synthetic. We deliberately searched for a small counterexample. These data carry no estimate of the prevalence of a behavior in larger models.

| Minutes | Work | Evidence to bring |
|---|---|---|
| 0–15 | Specify a linear image–text reader, objective and denominator. | Show why changing from summed to mean loss can change the model you refit. |
| 15–37 | Differentiate the optimality condition and derive the exact single-record result. | A finite difference, an independent fit and a proof about the sign. |
| 37–70 | Remove all 21 record pairs. Compare two estimates with each actual retrain. | One pair, two eigenvectors and a curve explaining the most consequential error. |
| 70–95 | Erase the caption, patch one hidden channel, then change training. | Four scores, a test of physical feasibility, a duplicate control and a seven-sentence result. |

**Where to place it.** After [Math 02](../Math/02-Curvature.ipynb), use this alongside [Atlas](../Atlas/Handbook.md) 16.10 and 16.11. The [CLIP subset experiment](../Coalitions/README.md) replaces activations with fixed parameters. Here the optimizer chooses a new set of parameters. In 16.10, tracing a sequence of updates gives yet another quantity. The [reading group](../Reading/README.md) path X14 → X15 → A44 → G28 → G29 moves from local derivatives through subset prediction to the interpretation of a real training intervention.

## Two papers in fifteen minutes

**Minutes 0–5 · Read a figure backward.** Open [Koh and Liang, ICML 2017, Figure 2 and §4.1](https://proceedings.mlr.press/v70/koh17a/koh17a.pdf#page=4). Which training rows enter the left plot? What was removed for each point? Return to §2.1, Eq. 1. Match the sign of their upweighting derivative to the sign of your removal estimate. Identify one hypothesis you would have to add to make the experiment a test of omitting a photograph.

<details><summary>Check the scale and the unit</summary>

The authors pick a misclassified MNIST test example. The left panel compares predictions with changes in its loss under leave-one-out retraining for 500 selected training points. The selection uses influence. The CNN panel uses 100 selected points and retrains for 30,000 steps from a saved parameter state. Check which assumptions about optimization would be needed to treat this as the same operation as a converged fit from scratch.

In Eq. 1, adding a loss with a positive coefficient to an average objective gives a minus sign. Removing a training term uses a coefficient of $-1/n$. Rescaling the whole original regularized objective from sum to mean also scales its Hessian by $1/n$, which cancels this factor. If you normalize the remaining data term by $n-1$, scale the penalty consistently. This lab uses a linear score on a single test input, so it avoids any curvature of the test loss.

Even if every selected row were representative of the population of rows, removing a camera scene would require either one row per scene or a justified aggregation rule across its captions. Try the second claim in the notebook.

</details>

**Minutes 5–10 · Change the unit.** Open [Koh, Ang, Teo and Liang, v1, Figure 1](https://arxiv.org/pdf/1905.13289v1#page=5). Identify the quantity on each axis in the top row. Find the group size range and number of subsets in §3. Inspect the reported rank correlations. Does an excellent correlation certify the sign on the one data source an investigator wants to remove? Give a two-number answer from the lab.

<details><summary>Check what the figure supports</summary>

Figure 1 places actual effects on the horizontal axis and first-order influences on the vertical. The top row reports changes in the test prediction, omitting MNIST there. The authors show the highest-loss test point in the first two rows and report 1,700 constructed subsets per dataset, from .25% to 25% of the training rows. Section 3 gives Spearman correlations of .89 to .99 across the plots. These are empirical findings on other models and datasets.

Our corresponding change-in-score comparison covers every two-record removal in a constructed panel, each involving 2/7 of the data, about 28.6%. Its rank correlation is .85. Its sign accuracy on the one pair sharing a photograph is 0/1. This is compatible with high bulk agreement. No sampling uncertainty or generalization to natural images follows from that number.

</details>

**Minutes 10–15 · Explain why a local estimate can fail.** Read [the same version, §4.4, Corollary 1, Figure 3 and Proposition 3](https://arxiv.org/pdf/1905.13289v1#page=7). Find the horizontal axis in Figure 3. Check how the authors chose the left panel's subsets and test vector in Appendix D.1, p. 20. What would let you replace that axis with the actual change? Which assumption behind Proposition 3 fails when a photograph has two distinct captions?

<details><summary>Recover the proof boundary</summary>

Figure 3 compares influence with a Newton approximation. In the rotation example the authors select pairs by a large angle between parameter estimates and fit a test point to demonstrate disagreement. They are constructing a counterexample. In our lab the objective after removal is still a positive definite quadratic and the readout is linear. A Newton step with the **changed** Hessian reaches the new optimum exactly. Freezing the old Hessian gives a different step.

When $m$ removed training rows all equal $(x,y)$, put $h=x^\top H^{-1}x$. In record space the leverage matrix is $h\mathbf 1\mathbf 1^\top$. Only the common direction affects the estimate. The full derivative sum gets multiplied by $1/(1-mh)$, positive under the stated assumptions. The two records of scene A have different text codes. Their feature vectors are linearly independent. In this example two signed contributions receive different gains. A photograph ID alone cannot imply the duplicate formula.

</details>

The [2017 proceedings PDF](https://proceedings.mlr.press/v70/koh17a/koh17a.pdf) and [2019 v1 preprint](https://arxiv.org/pdf/1905.13289v1) were checked on 29 December 2026 UTC. Their SHA-256 values in order are `715fb9f935b0af32c7ae1f0d834fd5158edb279a575a4ae91196d1830f281f65` and `f0069943ce77f9e3fde9d0fe6c6c3191bd52a6cddc163089a2192e3f07ac5a83`. Version-specific locators refer to those files.

## Instructor checks and a second problem

From this directory run `python test_deletion.py`. The standard-library program uses exact fractions and scalar determinants. It verifies the score path at 33 rational positions, the paired rankings, the duplicate control and the 16 transfer inputs. Its inputs are a separate transcription of the mathematical example. It does not import the notebook or grade student code.

<details><summary>Check the worked claim after completing the exercises</summary>

For the designated image, removing the strong-caption row alone changes the score for RIGHT by about −.0433. Removing the weak-caption row alone changes it by −.2517. Removing both changes the score by **+.4434**, moving it from −.3470 to +.0964. The predicted sign is right for 7/7 individual deletions and 20/21 paired deletions. The local rule misses one resulting binary decision. Summing exact individual changes misses two. Both assign the wrong sign to the photograph effect.

![The only pair with a wrong sign lies below the horizontal axis and to the right of zero. The exact score first falls below the baseline and then rises above zero.](deletion.png)

On the left, disk area counts coincident pairs and the diamond marks the two captions of scene A. On the right, the fraction removed applies jointly to both captions. The curve bottoms out at .3352, returns to its starting score at .5731 and crosses the decision boundary at .9625, rounded to four places. A halfway removal would support the wrong forecast for the full refit. The solution notebook generates these panels.

On eight right-bright conflicts, the four accuracy counts are 1 for the original reader, 8 with the caption blanked, 7 with one patched channel and 4 after the training deletion. Only two patched inputs have physical witnesses in the renderer and caption grammar. On the aligned-caption checks each method gets all eight. One training comparison can disagree with both the local forecast and the most effective inference-time repair.

</details>

**The second problem.** Vary the number of examples omitted. First let each of the seven training records be a unit. Then require all captions of one scene to move together, so there are six units. Enumerate all nonempty omission sets, including the extreme case of omitting everything. Use the same first-order score rule for both enumerations. Does the fraction of missed signs increase monotonically as more units go? Does a correct sign guarantee the correct decision? Predict the answers before checking the arithmetic.

<details><summary>Exact counts by number of units removed</summary>

| Units | Number omitted | Sets | Wrong sign of change | Wrong predicted decision |
|---|---:|---:|---:|---:|
| Record | 1 | 7 | 0 | 0 |
| Record | 2 | 21 | 1 | 1 |
| Record | 3 | 35 | 4 | 4 |
| Record | 4 | 35 | 3 | 6 |
| Record | 5 | 21 | 3 | 2 |
| Record | 6 | 7 | 0 | 2 |
| Record | 7 | 1 | 0 | 0 |
| Scene | 1 | 6 | 1 | 1 |
| Scene | 2 | 15 | 3 | 1 |
| Scene | 3 | 20 | 0 | 6 |
| Scene | 4 | 15 | 0 | 3 |
| Scene | 5 | 6 | 0 | 2 |
| Scene | 6 | 1 | 0 | 0 |

All changes are nonzero. A decision needs a strictly positive final score. Exactly 16 of 127 nonempty record removals and 8 of 63 scene removals give zero after refitting. Tiny floating-point errors could move those ties to the other side. With no training data the penalty alone sets the coefficients to zero.

With three scenes omitted, all 20 signs are right, yet six decisions are predicted incorrectly. The sign of a change only says which way the score moved. Reaching the correct side of the threshold requires an accurate enough magnitude. The reversal rates vary nonmonotonically. The omission sets overlap and the units change between the two panels.

</details>

## Spaced transfer

- **Tomorrow.** On paper, derive the sign and $1/(1-h)$ multiplier of one deleted observation. Replace the test score with squared error and identify the new term. Give a case in which overshooting the target makes the local test-loss sign wrong.
- **Day 7.** Derive the group formula in the record coordinates, then derive it again by solving in the two parameter coordinates. Remove the same number of records first with a fixed total penalty, then with a fixed penalty on mean loss. Explain how each objective changes as records disappear.
- **Day 30.** Select an image dataset with multiple captions per scene. Cluster near duplicates before making an evaluation split. Fit a small ridge head on frozen vision and text features. Freeze matched groups by caption count, loss, source and class. Include image-only and text-only readouts. Log the signed error in a named margin, answer changes, and uncertainty over new held-out scenes. Choose a tuning set separate from the final groups. A null result on the final groups is useful.

**24 GB extension.** Two frozen 512-dimensional features per record give a 1,024-column design. For 4,096 rows in float64 the design occupies 32 MiB and its Gram matrix 8 MiB. Keep the matrix solves on CPU. Cache features in small batches, measure the encoders' peaks separately, and release the encoders before fitting. With frozen features and squared loss the exact deletion calculation survives. Training the encoders changes the loss surface and removes that guarantee. For repeated optimization runs compare matched seeds, reserving scenes as the independent units for a claim about transfer to new images.

<details><summary>Day 1 check · can the direction of test loss reverse?</summary>

Let the training features be $(1,0)$ and $(1,1)$, with labels $+1,+1$ and penalty $\lambda=1$ under the same half factors as the notebook. The full weights are $(3/5,1/5)$. Remove the first example. The refit weights are $(1/3,1/3)$. For a test feature $(0,4)$ with label $1$, the prediction moves from $4/5$ to $4/3$. Its derivative with respect to the deletion fraction is positive, so the initial derivative of half squared test loss is negative.

The actual test loss increases from $1/50$ to $1/18$. If $r$ is the original test residual and $\delta$ is the exact score change, the change in loss is $r\delta+\delta^2/2$. Here $\delta=8/15$ and the positive second term wins. This small regression example uses a separate feature space from the card renderer.

</details>
