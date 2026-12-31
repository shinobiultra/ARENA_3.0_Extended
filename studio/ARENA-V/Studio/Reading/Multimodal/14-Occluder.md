# 14 · The ball vanishes, but the wall is surprising

**0–3 min · Predict.** A rolling ball should reappear after passing behind a wall. It never does. A video predictor makes large errors on the wall’s texture and tiny ones near the missing ball. Which measurement would convince you it tracked the ball? Write down one way a whole-video score could be right for the wrong reason and one way a local score could miss a genuine effect.

**A · Garrido et al.** [Intuitive Physics Understanding Emerges from Self-Supervised Pretraining on Natural Videos](https://arxiv.org/pdf/2502.11831v1#page=2)<br>
2502.11831v1 · p. 2 Fig. 1, pp. 4–5 model comparisons and Fig. 2A–B

**B · Xu and Cai** [Probing Where Surprise Happens: Localized Violation-of-Expectation Evaluation of Video World Models](https://arxiv.org/pdf/2611.18979v1#page=3)<br>
2611.18979v1 · pp. 3–4 Eq. 1 and §3.3, p. 6 §5.2 counts and p. 7 Fig. 3

## 3–10 min · Find the prediction target

A’s Figure 1 separates masked representation prediction in training from prediction of future representations at evaluation. Surprise measures discrepancy in a learned space. A model could encode an object’s trajectory, a texture regularity or scene-level context. Comparing with random initialization helps rule out some architectural and benchmark shortcuts. Comparing training objectives across models with different corpora bundles several differences.

Locate Figure 2A’s per-property models before citing the headline. This comparison uses five trained ViT-L instances and twenty randomly initialized ones. For IntPhys object permanence the reported means are 85.7 versus 51.4, a gap of 34.3 points. Network-to-network variation and variation across scenario families answer different uncertainty questions. In panel B distinguish paired judgments from single-video judgments and notice the maximum-surprise reduction. A pair can be ranked without learning a calibrated threshold.

## 10–22 min · Recover a result hidden by the mean

B measures impossible-minus-possible **mean L1 error**. Circle all future tubelets, then those in the event window, then those overlapping the annotated evidence. Read the actual target encoder detail beneath Figure 1. Its future representations can incorporate context. Even a token at the ball’s location need not represent only the ball. Recheck the dataset-specific implementation at the bottom of page 4. For IntPhys 1, the global score uses sliding windows, while temporal localization uses the event interval without sliding windows. A comparison there can also change the prediction context. The following quadrant counts are for Physical Concepts.

**Invented calculation.** Suppose four evidence tokens each give a difference of −.20 while 96 background tokens give +.01 each. The overall difference is $(-.8+.96)/100=.0016$. The global decision is correct and the local one points the other way. A boundary pixel or missed occlusion time could reverse a small local region. Inspect registration and receptive fields before naming a mechanism.

Now reconstruct Figure 3(b) from page 6 for the specified BabyView checkpoint and Physical Concepts. These counts come from the paper.

| | Global correct | Global incorrect |
|---|---:|---:|
| Local correct | 47 | 24 |
| Local incorrect | 19 | 60 |

Global accuracy is 66/150 = 44%. Local accuracy is 71/150 = 47.33%. The net gain is 3.33 points, yet **43/150 = 28.67%** of judgments disagree. Using independent pairs and exchangeable directions under a null of equal marginal accuracy, an exact two-sided McNemar calculation gives $2P[Bin(43,.5)\le19]\approx .542$. This classroom calculation addresses the net gain. Even with zero net gain, substantial disagreement could remain. A scenario-clustered analysis would require the raw IDs.

## 22–34 min · Give the predictor a fair test

**Local mini-study.** Render ball trajectories with two occluder textures. For each, construct a possible and impossible continuation and an equally visible benign background change. Store the union of possible and impossible ball footprints and the first visible divergence. Use a small frozen predictive encoder plus its predictor with 16 low-resolution frames, batch one. Compare global mean, temporal mean, local mean, peak difference and same-area displaced masks. On 24 GB unload video states to CPU before aggregation. Compute per-scene paired quadrant tables and a cluster interval over trajectory families.

**Rival and test.** A texture-sensitive representation can reward any abrupt change. Match displacement magnitude and compare an ordinary unexpected turn with an actual disappearance. If masks displaced onto the wall behave identically, local evidence weakens. If the event affects a broad cast shadow, a small footprint may exclude informative context. Register a radius sweep in advance.

**Close the tabs.** On day 2 redraw the quadrant table. On day 9 distinguish disagreement from a test of net gain. On day 30 replace the ball with a controlled action and ask whether predicting the consequence requires knowing who caused it.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 14` · [Source ledger](sources.csv)
