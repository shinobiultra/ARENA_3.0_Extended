# 8.7 — Attribution graphs · 8/10

**Verdict: merge after named small fixes.** A substantial improvement over the previous 5/10. The central puzzle now teaches something genuinely important about mechanistic interpretability.

**Signature figure — yes, a genuine woah.** I inspected all ten PNGs. In `attribution_graphs_signature_result.png`, the grey squares hug the diagonal while the orange points peel spectacularly away from it. The same intervention, two models, radically different answers. The vertical connectors make the discrepancy immediately legible. The seven-answer figure is an excellent second payoff, especially the −4.05 versus +2.19 reversal. I'd label `32` and the last `17` directly on the signature figure.

References below use **M** = `master_8_7.py`, **T** = exercise `tests.py`, **O** = `test_lesson_8_7_attribution_graphs_oracles.py`, **P** = generated page Markdown.

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Weak signature | **Fixed** | M:1860–1990. The comparison now exposes a dramatic failure of the replacement model. |
| Replacement presented as GPT-2 | **Fixed** | M:1077–1087, 1135–1156. Native MLP outputs receive decoder-write subtraction. |
| Easy random comparator | **Fixed** | M:1254–1287, 1316–1338. Same-site, same-cardinality, nearest-activation and norm-matched controls. |
| Unsupported mechanistic claims | **Partly fixed** | M:2252–2264, 2874–2879 correctly acknowledge interactions and Japan ambiguity. Other overclaims remain below. |
| Metric and rectangular matrix | **Fixed** | M:477–481, 629–631, 669–683. Correct threshold, explicit metric distinction and square feature block. |
| Intervention supplied | **Fixed** | M:1095–1163, 1245–1294, 2010–2040. Learners implement the intervention and control, then design a discriminating experiment. |

The earlier proposed attention reversal is now substantially better developed across eleven prompts, including the leave-out diagnosis (M:1514–1851).

## Must fix before merge

**1. The put-back experiment establishes less than the conclusion claims.** M:2063–2071, 2109–2118, 2408–2410, 2700–2705.

**(a)** Several downstream swaps contribute along this particular sequence. The discrepancy for a fixed subtraction arises downstream, since the layer-0 MLP has already computed its output. But the experiment confounds layer identity, number and interactions. A few particularly consequential early transcoders, or unusual directions selected by the layer-0 transcoder, remain plausible explanations.

The quiz itself supplies counterevidence to a pure count explanation. Restoring layer 1 alone gives 0.86, layer 5 alone gives 0.692. Restoring layer 5 after layers 1–4 changes 0.29→0.14. Teach that comparison explicitly. Reverse-order swaps and equal-sized subsets would strengthen the causal claim.

**(b)** The layer-0 focus is fair because it accounts for 76% and 90% of prediction variance (M:1743–1751). It dominates the aggregate failure. Q6 shows that relative failure extends through layers 1–4. Make that distinction explicit in the final takeaway.

**2. The factorisation is conditional.** M:2157–2165, 2229–2264, 2411–2413.

**(c)** Yes, it depends on order. The text acknowledges this late, then loses the caveat in the summary. The 2 × 3.7 × 1.8 calculation is a useful sequence of ratios. The floored **pruned** graph and full replacement model also differ in omitted and newly activated features. Their −2.32 and −2.31 agreement could conceal cancellation. Even `32` has a +0.16 attention–LayerNorm interaction beside a −0.35 final effect.

**3. Correct three misleading interpretations.**

- M:2568–2575. Q6 divides absolute error by absolute **prediction**. A score of one means the miss equals the prediction's magnitude. A zero-predictor comparison requires absolute **measurement** in the denominator.
- M:1415–1419, 2414–2415. The equal-push estimate is 1.5× [0.9, 2.4]. Say “no clear advantage.”
- M:2318–2320, 2688–2692. Similar correlations cannot establish that LayerNorm does nothing or pruning barely changes predictions.

**4. Strengthen the exercise tests.** These wrong implementations **passed my CPU mutations**.

| Accepted mistake | Test location |
|---|---|
| Group every feature at the final position | T:120–127 |
| Truncate influence propagation after two steps | T:91–100 |
| Match controls in input order | T:254–273 |
| Apply the first site's coordinates to the whole removal set | T:206–251 |
| Broadcast the first intervention across frozen batches | T:233–250 |

The mixed-site mutation produced −0.175 instead of +0.425. The existing mutant at O:222–228 crashes on overlapping tensor assignment, which O:473 accepts as a successful rejection. Fix that false positive.

## Quiz

**R7 passes.** Saved executed outputs at `*_solutions.ipynb:3346–3355` match every key.

| Q | Result | Key |
|---|---:|---|
| 1 | 0.280 | b |
| 2 | 0.692 | d |
| 3 | −0.281 | c |
| 4 | 0.213 | a |
| 5 | 0.985 | e |
| 6 | 0.17, 0.59, 1.03, 1.04 | D < C < A = B |

Best constant letter earns **3/14 = 21.4%**. Exact-only grading verified. No earlier numerical giveaway found. Q3 is legitimately deducible. Q6 is heavily foreshadowed. The notebook separates commitment and key correctly, although the page exposes the key immediately below the answers (P:2159–2196).

## Optional improvements and cuts

**(d)** Of 15,757 words, Part 3 alone contains 7,696. Compress the repeated eleven-prompt tables (M:1585–1596, 1817–1827), move the aggregate four-world comparison (2273–2321) to Bonus, and collapse supplied graph-building plumbing (534–608). Preserve the prediction pauses, controls and interaction puzzle. Add Q1 to the quiz figure (`utils.py:278–301`).

**Verification:** 63 oracle tests passed on CPU with plotting imports stubbed, three quiz checks passed, and preservation passed across 500 files. I ran additional mutations and checked all PNGs against both notebooks. GPT-2 results were reviewed from saved execution, without a fresh kernel or GPU run. No files changed.