# 05 · Which wheel is the front one?

**0–3 min · Predict.** Match a bicycle’s front hub in one photo to the same part in another photo. The new bike faces the other way. Your first encoder confidently finds a spoke on the correct wheel. A second gives smooth matches all over the wrong wheel. If averaging the features helps the clean score, will it also reduce the loss from blur? Write down one scenario for each sign.

**A · Zhang et al.** [A Tale of Two Features: Stable Diffusion Complements DINO for Zero-Shot Semantic Correspondence](https://arxiv.org/pdf/2305.15347v2#page=6)<br>
2305.15347v2 · p. 6 Table 2 and Fig. 4, p. 7 §3.4 Eq. 2

**B · Chong** [Towards Robust Semantic Correspondence: A Benchmark and Insights](https://arxiv.org/pdf/2508.00272v1#page=4)<br>
2508.00272v1 · p. 4 Eqs. 2–4 and p. 6 Tables 1–2, DINOv2 and SD+DINO rows

## 3–10 min · Reconstruct a nearest-neighbor vote

Use A’s Figure 4 to locate a plausible role for spatial smoothness. A local outlier in a flow field gives neighboring pixels very different predicted displacements. In Table 2 the reported TSS average first-order difference for DINOv2 is 10.15, for diffusion 5.90, for fusion 5.96, and for ground truth 3.40. A zero displacement field would be perfectly smooth and could miss every moving part. Bring a second measure.

Read A’s Equation 2 aloud. Independently normalize the two patch descriptors and concatenate with coefficients $a$ and $1-a$. For unit features, the cosine of two fused descriptors is

$$\frac{a^2 s_{SD}+(1-a)^2 s_{DINO}}{a^2+(1-a)^2}.$$

Both query and candidate receive the coefficient. At $a=.75$, diffusion gets **90%** of the vote. For a desired 75% vote, set the coefficient to $\sqrt{.75}/(\sqrt{.75}+\sqrt{.25})\approx .634$. This assumes no additional whitening or unequal norms. Pencil in a made-up candidate pair. The front wheel scores (.4,.9) and the rear (.6,.4) in (SD,DINO). Equal weights give .65 versus .50. Turning the knob to .75 gives .45 versus .58. Trace which input supplied the margin.

## 10–18 min · Ask which kind of robustness you need

B’s Equation 2 counts a hit within a fraction of the longer target bounding-box side. At 0.1 and a 100 × 60 box, the radius is 10. Hide Table 1’s right half. For DINOv2 clean and adverse mean scores are 63.17 and 55.42. For fusion they are 73.26 and 61.98. Who wins?

Rebuild the right half using Equation 4. In percent units, the relative score is **100 minus the drop in points**. DINOv2 scores 92.25, fusion 88.72. Fusion still lands more keypoints under corruptions by 6.56 points. The ordering changes because the clean advantage was larger. An always-wrong matcher would achieve 100 on the relative measure. Table 2 adds feature similarity under corruption. High similarity can preserve precisely the ambiguity between the two wheels.

## 18–30 min · Change the correspondence, preserve the object

**Local mini-study.** Use synthetic carts with two colored hubs. Change orientation, swap hub colors independently and keep exact keypoints under each transform. Reserve cart families for evaluation. Cache frozen DINOv2-small descriptors, unload it, then cache one diffusion U-Net block at a chosen noise step with fixed noise using the same authorized renders. On 24 GB use one 384–512 pixel image at a time and CPU storage. Lock the step, patch sampling, crop transform and coefficient on development carts. Report hit rate at two radii, front-to-rear confusions, flow roughness and clean-minus-adverse drop. Reuse the same held-out pairs for each feature family and resample whole cart families.

**Rival and test.** A wider receptive field might win via absolute location. Compare translated crops and a coordinate-only matcher. Under a mirror, explicitly transform both keypoints and boxes. If a truly matched point is occluded, record it separately. Counting it as a miss confounds visibility with correspondence. A clean advantage that vanishes on reversed orientations weakens the semantic-part story.

**Close the tabs.** On day 2 derive the squared coefficient. On day 9 explain how the best adverse performer can incur the larger drop. On day 30 replace a bicycle hub with the start of a sound event. What should the tolerance radius scale with?

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 05` · [Source ledger](sources.csv)
