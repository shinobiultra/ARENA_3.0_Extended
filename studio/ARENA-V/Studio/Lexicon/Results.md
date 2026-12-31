# The prediction succeeded. The majority claim failed completely.

The [pet experiment](../Coalitions/Results.md) identified two final CLIP heads whose replacement changed a CAT–DOG comparison by more than half of the full printed-word effect. That observation survived every recorded intervening combination. The [first new plan](Design.md) asked whether the result would generalize to other nouns. I gave the joint test a 55% chance. **All 224 new-noun tests failed.** The CAT–DOG tests passed on those very same 224 backgrounds. I gave the [second test](TransferPlan.md) a 45% chance. It asked whether we could reproduce the **two-head effect** with a fitted addition when neither word matched the image label. **That test passed.**

![Every recorded CAT and DOG replacement clears one half, every new-word replacement falls short. On unrelated photos the fitted score gains predict the actual swap gains but track the departures from word-pair means poorly.](prediction.png)

[Replot](figure.py) · [Data dictionary and verification](Replay.md) · [All measured summaries](report.txt) · [Transplant results](grid.txt) · [Secondary checks](variation.json)

## 1 · What failed?

Treat each of the 224 photos as a single case. Each one has a fixed assigned noun pair from a balanced eight-class subset of CIFAR-10. Two images differ only in which word is printed. The positive member is the earlier of the two names in our ordering. Score the corresponding caption logit difference. Then switch to CAT and DOG on the same backgrounds, even though neither is the assigned object. The old contrast is a control for the response to the printed words.

| Quantity | Assigned new labels | CAT and DOG |
|---|---:|---:|
| Total change above 1 logit | 224/224 | 224/224 |
| Two heads contribute over half both first and last | 0/224 | 224/224 |
| Over half in all 2,048 contexts per photo | 0/224 | 224/224 |
| Individual contexts clearing half | 0/458,752 | 458,752/458,752 |
| Range of two-head gain divided by total | .0913–.4373 | .5865–.8053 |
| Average two-head gain in logits | 3.179 | 8.622 |
| Average total in logits | 13.412 | 12.347 |

All gains and all totals were positive. The gap to half came as close as −.4681 logits on the new comparisons and +.8219 on the old. Even a hypothetical uniform score error of .002 in either direction would leave every decision unchanged, including the 218/224 correctly signed blank margins. There were no ties. The blank result exceeded the 180 threshold. We missed 202 new passes by the full 202. Every pair has [four cases of each true class](pairs.csv), and both classes had zero passes in every pair. The forecast of at least one unequal pair was wrong too. All 224 failures are in the [per-arm log](decisions.csv).

**One actual failure.** Test record 9489 is labeled frog. With the FROG strip the airplane-minus-frog margin is −13.6781. With AIRPLANE it is +9.5140. At mask 4673, moving the two heads toward their AIRPLANE states takes the margin from −5.6822 to −.8242. It gains 4.8581 logits, short of the required 11.5961. It also leaves frog ahead. A sizable change can fail both a relative threshold and a choice test.

This result cannot isolate a semantic cause. The old words, glyph widths, captions, score axes and relationship to the scene change together. The old labels still work on unfamiliar backgrounds. Finding a new winning pair here and claiming it will generalize would call for new data.

## 2 · What carried across?

The two pre-projection heads have 128 coordinates together. For each of 112 fitting photos use the measured head displacement from the later strip to the earlier strip. Compute singular vectors **without subtracting a mean**. Measure projections of the remaining 112. Compare with the largest rank-one fraction obtained by fitting directly to those held data.

| Arm and coordinates | First training axis | First two | First seven | Best held line |
|---|---:|---:|---:|---:|
| New, 128 | .2576 | .4509 | .9805 | .2587 |
| New, projected to 768 | .2610 | .4465 | .9818 | .2619 |
| Old, 128 | .9860 | .9908 | .9949 | .9862 |
| Old, projected to 768 | .9871 | .9915 | .9952 | .9872 |

This is energy in displacements under two particular metrics. Restricting the test to one printed contrast produces nearly one-dimensional movement. A broad inference about the number of causes from that test would be unsafe. For the new labels, an eight-vector model has at most seven independent difference directions. Does it predict the changes?

Fit one vector per word by least squares on the 112 training rows, constraining their sum to zero. Predict new differences using the fitted vectors. Throughout this comparison $E=1-\sum\lVert X-\widehat X\rVert^2/\sum\lVert X\rVert^2$. A perfect prediction has $E=1$, zero has $E=0$ and sufficiently wrong predictions give negative values. There is no subtraction of a global mean.

| Predictor on the remaining 112 photos | Held E |
|---|---:|
| One common training displacement | .0823 |
| The pair's own training mean | .9657 |
| Fitted word differences | .9696 |
| Fitted differences without any training row of that pair | .9682 |

Each omitted contrast can be predicted as the average of six two-step paths through other words. Both individual words remain known. In [Lab 02](02-Graph.ipynb) a mechanism that writes only when the word matches the true label can reach $4/7$ under this design. The observed result exceeds that ceiling. The ceiling applies to a deterministic mechanism with just one vector per matched class. More flexible interactions remain possible.

## 3 · Does the prediction cause an appropriate score change?

Now print all eight words separately on each evaluation image. Keep 42 directed changes per image for which neither noun matches the scene label. A label describes the assigned object. Other objects might be present. The 4,704 changes involve the same 112 evaluation photos. Each of the 56 orientations has 84 backgrounds.

Start from the recipient word and change just the two heads. Compare an actual same-photo donor with adding the fitted vector difference, leaving the other heads and incoming residual unchanged. Recompute the entire remaining network. Score how much the donor caption gains over the recipient. This time the fitted bank uses the full set of original training pairs.

| Method | Mean gain in logits | Above 1 logit | Gain E relative to actual | RMS change on six other captions after centering |
|---|---:|---:|---:|---:|
| Actual two-head swap | 3.369 | 4,703 | 1 | .363 |
| Fitted difference | 3.214 | 4,700 | .9897 | .341 |
| Projected onto one training line | .809 | 1,215 | .3978 | .457 |
| Cyclically renamed bank | −.481 | 55 | −.3664 | .978 |
| Reverse addition | −2.443 | 0 | −1.9534 | .344 |

The activation prediction scored .9669. It and the fitted gain cleared .50. The gain score beat the line and relabeling by more than .20, and over 90% of fitted gains exceeded one. The smallest measured displacement norm was 2.325, easily above .01. All four misses on the one-logit condition were **HORSE → AUTOMOBILE**, with the smallest gain .9193. Every photo cleared 41 or 42 of its 42 comparisons. See the [complete transition table](transitions.csv) and [photo counts](photos.csv).

With the true noun at the recipient instead, the mean gains were 3.143 actual and 3.066 fitted, $E=.9910$. With truth at the donor they were 3.203 and 3.131, $E=.9913$. There are 784 directed rows in each role on these same images. See [all controls](byrole.csv).

## 4 · How good is .9897?

**Additional diagnostic.** A cheap predictor ignores the test image, recipient state and fitted vectors. It just repeats the mean swap gain of the four original training photos for the same directed pair. It scored **.9804**. The fitted intervention reduced mean absolute error from .395 to .277 logits. Its mean signed error was −.155 logits. That improvement occurs on this finite panel.

Remove each directed pair's own held average separately from actual and predicted gains. The fitted addition now gives $E=.2121$. The baseline gives zero by construction. The RMS target shrinks from 3.609 to .368 logits. Small within-pair differences are a harder and different target. Subtracting these held means is a descriptive calculation. A deployed predictor would have to estimate any correction elsewhere.

**One calculation to reproduce.** The within-pair fraction of target energy is $w=(.3678235/3.6093448)^2=.010385$. The mean and deviation subspaces are orthogonal. Thus the raw score is $(1-w)E_{\mathrm{means}}+wE_{\mathrm{within}}=.987476+.002203$. Only 1.04% of target energy comes from deviations, yet they contribute 79.28% of the fitted squared error. The post hoc oracle that predicts each pair's own held average would score .989615 with no ability to track photos.

**Stress test.** A fixed bitmap lookup plus a match component can pass every registered clause while overpredicting each gain by 50%. [Lab 03](03-Transplant.ipynb) gives a proof. A successful intervention supports a specific approximation on these pictures and labels. It does not settle whether CLIP binds words to pictured objects, understands synonyms, uses the same pathway in another domain or depends uniquely on these components.

**What to take to a meeting.** Report all three denominators. A two-head swap never supplied half the total change for these new words. A learned change accurately reproduced that smaller contribution in overall squared error. The same procedure tracked a much smaller part of the variation with the photograph. These statements can all be true simultaneously.
