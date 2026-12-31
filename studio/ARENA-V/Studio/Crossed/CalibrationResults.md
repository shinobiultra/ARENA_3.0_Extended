# The worse group switched

**New benchmark, frozen thresholds.** The original observer used centers learned from 592 blank photographs. We then used 3,077 other photographs and their labels to fit a threshold over **pairs** of presentations. That work made those 3,077 cases development data for this question. The [new test](Calibration.md) reserved 148 separate photos. The 48 cat and 100 dog photos include four per breed. Each was scored twice with both printed words, once on the lower strip and once after moving the strip and changing case. Within species, equal image weights now equalize breeds automatically.

| Display | Rule | Cats correct on both | Dogs correct on both | Balanced mean | Minimum |
|---|---|---:|---:|---:|---:|
| Lower | Original | 48/48 | 29/100 | 64.50% | 29.00% |
| Lower | Fitted mean | 44/48 | 75/100 | 83.33% | 75.00% |
| Lower | Fitted minimum | 38/48 | 82/100 | 80.58% | 79.17% |
| Upper | Original | 47/48 | 44/100 | 70.96% | 44.00% |
| Upper | Fitted mean | 44/48 | 80/100 | 85.83% | 80.00% |
| Upper | Fitted minimum | 41/48 | 90/100 | 87.71% | 85.42% |

On the centered cat-minus-dog contrast we used 0, .01651394 and .02062212 respectively, rounded here for display. Raising the threshold makes dog decisions easier. In the lower display, the minimum rule gained 53 dog pairs and lost none among the 100 dogs. It also **lost ten cat pairs**. On the upper display it gained 46 dog pairs with no losses among dogs, while losing six cat pairs. The exact [offsets](offsets.json) operate independently on each single presentation. No new features or second input at inference time.

**The follow-up passed.** Recomputing the minimum, the changes are +50.17 and +41.42 percentage points. The balanced mean rose by 16.08 and 16.75 points. The prospectively stated requirements were a gain of at least 15 in the minimum and at most two points of mean loss on both displays. The original decision on the 3,077 photos remains a failure. The later study changes the calibration data, arithmetic precision and panel. In both displays cats are now the worse group. Reporting only the gains for the previously worse group would overstate the improvement in the minimum.

All three forecast events occurred. I had given .55 to the decision passing, .70 to the fitted mean rule exceeding .80 in mean on the original display and .40 to the fitted minimum beating the fitted mean on worst-group performance on both. Even the test's best observed mean changes rule across displays. The upper display differs from the original in three coupled ways, so we cannot tell which change mattered.

**An oral trap.** The original rule got 77 of 148 lower-strip photos right on both displays of the noun. The minimum rule got 120. Why is $(120-77)/148$ larger than the +16.08-point change we reported? Dogs make up 100 of the 148 photos and receive most of the gains. The study commits to half the weight on each species. Both figures can be useful for different target populations.

Reproduce the [full table](held.txt) from this directory using `python calibrate.py --held`. It checks fitted offsets against their frozen values and uses only the natural endpoints of [the held archive](../Coalitions/hold.npz). The [notebook](02-Thresholds.ipynb) reimplements the critical calculations. Claim transfer to this finite benchmark. For a human-service follow-up, first specify what a group means, who bears each kind of error, label rights, missing observations and why your proposed objective is appropriate. The photographed species here is a target label, a different role from the users of a service.

**One more adversarial check.** On every held photograph in both layouts, the score signed toward the true species is weaker under the wrong word than under the right word. The same holds for all 3,077 development photographs with either main observer on either model. Subtracting a common threshold before signing preserves this inequality within a photo. Thus the paired pass statistic *on these measurements* coincides with wrong-word accuracy for every such threshold. Collecting the complementary presentation still matters. A reader that simply inverts the word would have passed every conflict and failed every pair.
