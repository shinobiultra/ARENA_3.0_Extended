# The four dimensions a reader cares about

**Return after [Motion](03-Motion.ipynb).** For the same photo and the same printed word, let $z$ be the change in unit embedding when the word moves one pixel right. To test a score explanation, which matters more, recovering the full movement or recovering what the score uses?

After seeing [the main results](Results.md), we specified [a reduced-rank check](SubspacePlan.md). We compared 1,184 photos with 1,184 others of the same breeds. Both halves had already contributed to the main study. For each of eight contexts, all pairs use the same letters and location. The label of the animal plays no role in the change score. The assignment weights still balance species and breeds.

[Saved moments](moments.npz) · [Full rank table](subspace.txt) · [Analysis](subspace.py) · [Independent check](test_subspace.py)

## What is the scale of a real shift?

| RMS, logits | Native | Orthogonal | Least change | Ridge |
|---|---:|---:|---:|---:|
| Largest absolute change within each observed ball | 1.646 | 1.135 | 10.414 | 1.738 |
| Hypothetical isotropic displacement with the same length | .073 | .050 | .460 | .077 |
| Observed score change | .106 | .124 | .085 | .135 |

Observed RMS score change was smaller than the isotropic prediction for least change and larger for ridge. The isotropic law would allocate squared movement evenly to all 512 coordinates. The actual change follows the geometry of the image encoder. The largest discrepancy in the table comes from assuming the worst possible direction at every measurement.

## The baseline predicts no change

For a fixed reader $v$, the change is $v^\top z$. Use the fitting half to find the top eigenvectors of $E[zz^\top]$ **without centering**. Let $P$ project onto the first $k$ directions. With second moment $T$ on the other half, the vector fraction recovered is $\operatorname{tr}(PT)/\operatorname{tr}(T)$. The score loss reduction is

$$1-\frac{v^\top(I-P)T(I-P)v}{v^\top T v}.$$

| Reconstruction | Vector energy | Native | Orthogonal | Least change | Ridge |
|---|---:|---:|---:|---:|---:|
| Rank 1 | 31.77% | 8.57% | 77.56% | 0.02% | 71.74% |
| Rank 4 | 67.84% | 49.23% | 92.40% | 31.41% | 81.23% |
| Rank 8 | 74.68% | 61.56% | 93.15% | 33.30% | 83.66% |
| Rank 32 | 84.92% | 87.61% | 96.60% | 58.58% | 93.23% |
| Eight display means | 63.88% | 50.25% | 87.85% | 35.26% | 80.44% |
| Span of the four readers, post hoc | 4.30% | 100% | 100% | 100% | 100% |

The first four rows project an observed displacement. They need information from the new pair. The fifth uses a lookup from the fitting half, indexed only by location, case and noun. It predicts one displacement for every photograph with the same setting. It even beats the rank-eight projection for least change. For this row the first column is one minus relative squared vector error, since the lookup is not an orthogonal projection. Both prespecified rank-eight events occurred.

**The last row is a trick you should be able to reproduce.** Choose $P$ after specifying exactly which scores to preserve. Since $Pv=v$ for every vector in its column space, $v^\top Pz=v^\top z$ for every displacement. Four dimensions suffice for the four linear outputs on any data whatsoever. Here they recover only 4.30% of total displacement energy. This is a sufficient statistic for these score changes by construction. It cannot localize the upstream computation or certify a choice on an unseen word.

**A check on language.** These percentages compare mean squared error to predicting zero change. They are not squared correlations, fractions of classifications or guarantees about unseen perturbations. A high score fraction can coexist with many flips near the decision boundary. To investigate that, keep the same displacement and vary the anchor margin.
