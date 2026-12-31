# The geometric advantage survived. The practical advantage disappeared.

**The preselected joint test failed.** Ridge needed to increase accuracy on the full printed grid and preserve accuracy on the blanks. Its paired change across all 16 printed displays was **−0.096 percentage points**, with a one-sided 95% lower limit of **−0.357**. The rule required a lower limit above +2. The blank result cleared its separate condition. Do not infer equivalence from this failure.

![Least change and ridge have almost identical joint accuracy across actual displays. Ridge does much better under worst-case errors. Displacements from a one-pixel shift use little of the available bound, particularly for least change.](placement.png)

[Local design](Design.md) · [Calculations](results.txt) · [Plot](figure.py) · [Verification](validation.txt) · [Reproduction](README.md)

## 1 · What is being compared?

One frozen CLIP encoder, one cat-minus-dog text contrast and 2,368 different photos. For each photo, vary two words, upper and lower case, high and low placement, and centering at 112 or 113 pixels on the horizontal axis. Add two blank-strip controls. Score four fixed affine readers on the exact same 42,624 displays. The native reader is unchanged. The other three enforce the same fitted equality of printed-word centroids. They were fitted on different files. The previous study motivated the comparison. The new panel supplied no calibration data.

The reference pair uses the lower strip, uppercase, and the original center. A photo passes a joint animal test only if the animal wins **every** required comparison. A zero score fails. For the word diagnostic, ask instead whether each sign predicts the printed word. The two targets conflict on half the printed presentations. The blank column averages two decisions per photo. Weight species equally and breeds equally within species. There were no ties.

| Reader | Reference pair | Reference and all .01 errors | All 16 printed | Average printed | Average blank | All words read |
|---|---:|---:|---:|---:|---:|---:|
| Native | 1.12% | 0.29% | 0.32% | 54.39% | 99.58% | 77.09% |
| Orthogonal | 99.09% | 96.89% | 88.85% | 98.09% | 99.29% | 0.00% |
| Least change | 99.74% | 56.99% | 98.14% | 99.35% | 99.54% | 0.03% |
| Ridge | 99.74% | 99.58% | 98.05% | 99.47% | 99.65% | 0.00% |

Least change passed all 16 on 2,327 photos. Ridge passed on 2,325. Four were rescued and six lost. The weighted masses were .193 and .289 percentage points. The cat and dog point differences were −.130 and −.063 points. The [37 breed deletions](breed-deletion.csv) range from −.173 to −.031 points. The blank gain was +.111 points with lower limit zero, above the −1-point floor.

**A design mistake worth keeping.** Once least change had succeeded on 98.14% of weighted photos, a perfect replacement could gain at most 1.857 points on this observed roster. We set the two-point hurdle before measuring the larger grid. A strong prior from the reference pair should have prompted a sharper ceiling analysis. The [ceiling exercise](Ceiling.md) shows that the same bootstrap lower limit could reach at most 1.375 points, even for an oracle. This diagnosis cannot retroactively change the question. A future study could set a margin tied to the cost of a rare failure, or challenge the baseline on a different population with enough failures to distinguish remedies. It would need a new test.

## 2 · Keep the perturbation fixed while changing what is known

The word stayed fixed. The rendering code checks that the ink translates exactly by one pixel and that everything else stays put. Each of 18,944 matched shifts has a measured embedding chord. The mean is .04112. For a reader $f(x)=v^\top x+c$ the absolute score change at chord $r$ cannot exceed $r\|v\|$. Knowing the two embeddings are unit vectors tightens the attainable adverse change. Knowing the exact shift can tighten it much further.

| Reader | Raw sign flips | Balanced flip rate | Mean signed gain in logits | Mean absolute change | Mean worst fall in ball | Mean worst fall on cap |
|---|---:|---:|---:|---:|---:|---:|
| Native | 184 | 0.765% | +.00161 | .0830 | 1.553 | 1.540 |
| Orthogonal | 198 | 0.837% | −.00052 | .0932 | 1.071 | 1.070 |
| Least change | 6 | 0.032% | +.00769 | .0663 | 9.821 | 9.819 |
| Ridge | 12 | 0.072% | +.00541 | .1002 | 1.639 | 1.636 |

Each signed gain points toward the true animal. Scores fell on 51.70%, 50.31%, 47.92% and 46.73% of weighted shifts respectively. A guaranteed worst case is a lower bound, even for an input that actually helps. The figure's right panel uses the per-shift ratio $|v^\top(z-x)|/(\|v\|\|z-x\|)$. Its weighted mean was .00705 for least change, .05427 for ridge. The panel stops at .21 on the horizontal axis, with .032% of ridge shifts beyond .20. The curve shows measured shifts, with no simulation.

**Decompose the guarantee.** For each photo check all eight centered anchors. Then check their actual partners. Next require correctness in every unit cap with radius set by each actual chord. Finally allow nonunit points inside the corresponding ball. The following categories partition **all photos**. Read across each row. Minor rounding applies.

| Reader | Already misses an anchor | Fails only after actual shift at this stage | First fails on other unit directions | First fails allowing nonunit points | Passes all balls |
|---|---:|---:|---:|---:|---:|
| Native | 99.68% | 0.00% | 0.32% | 0.00% | 0.00% |
| Orthogonal | 7.52% | 3.63% | 79.61% | 0.10% | 9.15% |
| Least change | 1.86% | 0.00% | 98.14% | 0.00% | 0.00% |
| Ridge | 1.83% | 0.13% | 52.78% | 0.03% | 45.24% |

Six individual flips can coexist with zero new whole-photo failures. A different anchor on that photo may already fail, or the flip may repair an error. For least change, disallowing nonunit points buys nothing at this endpoint. Allowing unobserved tangent directions accounts for the gap. That is a statement about these measured endpoints. An unseen transformation could be more damaging.

For a second bound, center two caps at the reference CAT and DOG vectors. Let each radius be the largest chord to the other seven presentations of that same word. The balanced mean radius is .28633. **No reader certifies both words on even one photo**, with either balls or caps. All lower bounds were below the actual worst observed margin up to roundoff. See [the geometry](Geometry.md) and [two worked photos](Case.md).

## 3 · Which change actually mattered?

These are *individual-display* differences in correctness, in percentage points, after equally averaging all settings of the other factors. They are descriptive. No search over these rows supplied the primary endpoint.

| Comparison | Native | Orthogonal | Least change | Ridge |
|---|---:|---:|---:|---:|
| Upper strip minus lower strip | +.15 | −.98 | −.87 | −.80 |
| Lowercase minus uppercase | +7.81 | −2.06 | +.02 | +.02 |
| Shifted minus centered | +.30 | −.61 | +.02 | +.03 |
| DOG minus CAT | −7.14 | +2.90 | −.05 | +.12 |
| Misleading minus matching word | −91.22 | −2.20 | −.41 | −.18 |

Moving the strip alters the occluded region. Changing the noun alters the glyphs as well as the content. The strict all-word diagnostic tests this particular readout. A different one could recover the word. No experiment here establishes that a model has become broadly resistant to adversarial examples or that it has lost a concept.

**Forecast review.** The 25% primary forecast recorded a miss for the event, giving loss .0625. The blank gate passed. The .01 advantage exceeded .20, ridge lost narrowly on the printed point estimate, orthogonal trailed ridge, and the larger same-word caps certified below half. These related outcomes provide limited evidence on calibration. The [motion analysis](Subspace.md) followed the results and is exploratory.
