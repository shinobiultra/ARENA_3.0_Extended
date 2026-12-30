# An unseen color is harder when it paints the symbol

**Claim.** In this four-symbol task, ink produced more failed held-combination fits than swatches in all 32 paired initialization and data-stream blocks. The difference survives both control gates. This is evidence for a renderer-dependent generalization gap under a fixed training procedure.

![Two failure maps over shapes and colors and paired block differences](panel.png)

## Reconstruct the numerator

Each cell of the two left panels contains 32 fits. Each fit trained a small cross-attention reader while withholding one shape–hue combination, then faced all 64 backgrounds for that held target. Questions about a familiar scene and about the held pair as a distractor were evaluated separately. A failure is at least one wrong answer among the 64.

| Endpoint | Swatch | Ink |
|---|---:|---:|
| Failed fits out of 512 | 23 (4.49%) | 225 (43.95%) |
| Correct target answers out of 32,768 | 32,404 (98.89%) | 24,059 (73.42%) |
| Familiar accuracy | 100% | 100% |
| Distractor accuracy | 100% | 99.9705% |
| Change of answer under a single distractor recoloring | 0.743% | 6.116% |
| Fits missing every target question | 1 | 86 |

The 512 aligned fit pairs include 207 failures unique to ink, five unique to swatches and 18 failures in both. The net excess of 202 gives 39.45 percentage points. The held diamond–yellow pairing had a particularly large gap of 26/32. This is a descriptive maximum among 16 possibilities. The additive count does not identify a special mechanism for yellow.

## What was predicted and what changed

The [forecast](Predictions.md) was 25 qualifying blocks with 70% subjective probability of reaching 22. We observed 32. Under independent exchangeable block indicators and the least favorable null probability of .5, the one-sided exact tail is 2⁻³², about 2.33 × 10⁻¹⁰. Inverting at .05 gives a lower limit of .9106 for the **chance of a net excess** in a new block under those assumptions. All four pooled control rates passed the .995 cutoff. This is a local prospective teaching exercise with a dated record, without external registration. The forecast was committed before the full run at revision 0a097e1, following a pilot and a disjoint smoke study.

Swatches beat ink by 25.47 points in ordinary accuracy. A secondary whole-block percentile bootstrap gives [22.18, 28.79] points using 50,000 draws and seed 99. The interval holds the toy vocabulary fixed. Calling each of the 64 target scenes an independent training replicate would produce a different and invalid uncertainty calculation.

## What the pooled test hides

The pooled gate is the criterion the design actually used. One ink model gets only 176/192 (91.67%) in the distractor control and one ink block falls below .995 there. Do not claim every fit or block passed. That concentration is a reason to inspect heterogeneity in a later study.

Of the 86 ink fits with **zero** correct targets, 80 have **zero** decision changes across all 576 directed distractor recolorings. Any of the 64 backgrounds can be reached from any other by changing one distractor at a time. That graph is connected, so zero changes on every edge imply a constant answer on the entire exam. Each of those fits robustly gives one wrong hue. The summary records cannot identify the particular wrong hue without a fresh replay. Positive mean target-logit drops coexist with this behavior. Robustness and responsiveness of a score both need a baseline task success check.

## A changed distractor does reach the score

The absolute effects below use the held color's logit against the mean of the other logits. Each edit changes exactly one distractor. We recombine the old and new routing weights and value vectors before the intact nonlinear decoder. The two physical endpoints replay the original forwards within the locked tolerances.

| Mean absolute change in logits | Swatch | Ink |
|---|---:|---:|
| Routing only | .0463 | .1877 |
| Values only | .0799 | .4217 |
| Interaction | .0569 | .2509 |
| Whole edit | .0922 | .4247 |

The second forecast, value-only change larger than routing-only for ink, held. The interaction also matters. Signed contributions add for a particular edit. Absolute averages do not add, and a larger number of logits can reflect a different scale. Recoloring the actual target reduced held-color evidence by 11.02 and 9.04 logits on average, respectively. Within-model behavior also changes, as seen in the distractor flip rates.

**Most serious rival.** In one renderer, 12 colored pixels occupy fixed positions beside an eight-pixel white marker. In the other, color occupies only the eight pixels that form the marker. More energy, a more stable color location, greater shape contrast and additivity all remain live explanations. The [next study](../Matched/Design.md) makes these rivals easier to separate. Nothing in this toy result measures real demographic differences or natural-image robustness.
