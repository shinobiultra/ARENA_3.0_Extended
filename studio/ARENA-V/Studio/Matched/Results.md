# Controlling pixel energy leaves a large gap

![Failure and accuracy comparisons across three settings](comparison.png)

**Read the figure twice.** On the left each dot is a rate over 512 fits. On the right each green point describes one paired training block. Moving from failure of an entire exam to accuracy per question changes the size of the contrast. The first row is a previous experiment with different paints and supports. The matched rows reuse the same 32 new blocks, one centered layout and one fixed permutation of positions.

## New evidence

| Outcome | Centered separate | Centered coupled | Shuffled separate | Shuffled coupled |
|---|---:|---:|---:|---:|
| Failed fits / 512 | 26 | 188 | 28 | 181 |
| Held-target accuracy | 98.04% | 79.50% | 97.96% | 81.61% |
| Accuracy after pre-normalization estimate | 98.04% | 90.25% | 97.96% | 92.26% |
| Accuracy after post-normalization estimate | 98.03% | 92.12% | 98.40% | 94.09% |
| Familiar accuracy | 100% | 100% | 100% | 100% |
| Distractor accuracy | 100% | 100% | 100% | 100% |

All 32 centered blocks had a net excess of coupled failures. At the locked .5 boundary the one-sided exact tail is 2⁻³², with lower one-sided 95% limit .9106. All pooled accuracy gates passed. The centered excess is 31.64 percentage points on whole-exam failure, or 18.55 points of lost accuracy. Of the 512 aligned fit pairs, 167 failed only when coupled, five failed only when separate and 21 failed both. The shuffled diagnostic has 31 positive blocks and a 29.88-point failure gap. It is descriptive, with no second inferential claim.

All four directional forecasts in [the plan](Design.md) held. The local design is recorded in abf57c8 and the verified implementation in aefaf34, before the new panel. This study followed the initial renderer result and used new seeds. There is no independent registration or external replication.

## The difference between equal lengths and equal representations

For two shapes s and t at hues h and k, take the color-change vector at s minus the same color-change vector at t. In the separate arm this vanishes identically. In the coupled arm it is the outer product of the mask difference and the hue difference. Equal distances at fixed shape or fixed hue in the two arms do not fix the directions of these displacements.

For each model we had access to the correctly labeled 4 × 4 input grid and knew which cell was absent in training. Each of the nine rectangles through that cell gave a prediction using its other three corners. We averaged these predictions at the patch boundary in **the same trained model**, then replaced only the held-target patch. The query and three distractors remained as originally presented.

* Before LayerNorm, the separate-arm estimate is exact in real arithmetic because the projection is affine. The measured mean per-fit RMS residual in the centered arm was 5.41 × 10⁻⁸ and no decisions changed. In the coupled arm the estimate improved accuracy by 10.76 percentage points, from 26,049 to 29,574 correct of 32,768.
* After LayerNorm, different normalization factors disrupt the additive identity. The centered separate-arm mean RMS residual rose to .223. Its accuracy moved only five answers net, yet **660 answers changed**. A practically constant mean concealed real turnover.
* In the centered coupled arm, the post-normalization estimate brought the total to 30,185 correct and changed 5,206 answers. A net 4,136 additional correct answers is consistent with between 4,497 and 4,507 wrong-to-right repairs after enforcing the count constraints in each fit. Some changed answers were wrong both times. Net improvement occurred in 167 fits, deterioration in 16 and no net change in 329.

### Two checks motivated by the results

**Exploratory palette sensitivity.** Removing fits with yellow as the held hue reduces the accuracy gap from 18.55 to 7.98 points for centered tiles and from 16.35 to 8.05 for shuffled tiles. The original replication drops from 25.47 to 9.99. The remaining training sets still include yellow. These are differences between test subsets, insufficient to identify a pigment effect. A follow-up should hold separation in the effective feature space fixed while varying the actual RGB values.

**Could a simpler reader solve the task?** On a single tile, summing RGB and comparing with four known hue templates gives the correct color under either construction. A reader must still bind the requested shape to a tile. Across the two arms all 72 unordered pairs of tiles varying both factors differ in distance. The affine ranks are six and twelve. Try [the reconstruction experiment](Oracle.md) to see how prior knowledge can solve a held cell exactly without fixing a single wrong decision.

The fields `pre_changes` and `post_changes` in the analysis summary are mean counts of changed target decisions per fit out of 64. Each binary training result belongs to one of 32 shared blocks. We independently re-indexed the panel and repeated two held cells in the first block across all four matched conditions and both original renderers. All twelve CPU fits reproduced the stored fields exactly. This checks the recorded implementation on a subset. It leaves the sampling assumptions open.

## What I would defend in a seminar

A simple account based only on colored pixel count, total energy or the one-factor distances cannot explain the matched gap. The architecture and learning procedure find systematic transfer harder under this particular dependence of color support on shape. Giving the system an externally constructed estimate at a single site improves average behavior. The estimate uses the correct shape and hue and is allowed to be off distribution. It cannot establish that the original model computed the estimate, that the estimate is available without labels, or that a real visual system factors the world this way.

The design also changes whether a variable region carries neutral paint or hue. This is tied to the geometric manipulation. The palette is finite. A single fixed scramble cannot separate all layout effects. The three plots do not define a clean intervention on some abstract quantity called disentanglement.

**Next study.** Split design into its positive and negative use cases. Train an explicit additive representation with only observed cells, using identical solver budgets and a capacity-matched control. Evaluate both a factorized label and a deliberately interacting one. On an independent fixed vocabulary, first ask whether a classifier trained without any held-cell labels can predict the necessary swap. Compare with the oracle comparison, allowing for the possibility the oracle harms performance. Preserve costs and full outcome tables.
