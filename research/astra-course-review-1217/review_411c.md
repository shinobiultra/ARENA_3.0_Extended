# 8.7 Attribution Graphs — 8.5/10

**Verdict: merge after named small fixes.** The rework succeeds where it matters most. The learner now discovers the failure, draws it, and investigates why it happens.

**Signature figure — yes, a genuine woah.** I inspected all eleven PNGs. The new `signature_result.png` makes the discovery substantially easier to see. GPT-2 delivers almost none of the predicted effect early on, then reaches or exceeds it near the output. The Tokyo panel prevents an overly tidy interpretation. The paired-model scatter and entry-depth experiment are excellent supporting figures. Give the signature figure a legend explaining the blue dots and orange bars.

References use **M** = master, **T** = exercise tests, **O** = oracle tests, **U** = utils, **P** = generated page, **N** = solutions notebook.

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Weak signature and passive climax | **Fixed** | M:1709–1796, 1912–1952. Learners implement the layer analysis, plotting and MLP restoration. |
| Replacement confused with GPT-2, intervention supplied | **Fixed** | M:937–1016, 1587–1625. |
| Easy random comparator | **Fixed** | M:2402–2491. Same-site, activation-matched and equal-push controls. |
| Metric and rectangular adjacency | **Fixed** | M:442–455, 491–493, 531–545. Minor counting error below. |
| Layer-0 story overstated | **Fixed** | M:1817–1853. Early-layer failure is explicit, including the 58/83 count. |
| Remaining correlation rests on two layers | **Fixed** | M:1458–1490, 1527–1559. The 0.77→0.33 collapse is taught directly. |
| One restoration order and source | **Fixed** | M:2020–2050, 2133–2167. Reverse order, individual swaps, fixed-vector entry and exceptions. |
| Unconditional factorisation | **Partly fixed** | M:2349–2376, 2658–2661. All six orders shown, including sign flips. Remaining conflation below. |
| Old Q6 denominator, equal-push interpretation, unchanged correlations | **Fixed** | M:2813–2833, 2560–2564, 3154–3160. |
| Unsupported mechanistic claims | **Partly fixed** | M:2289–2296, 3317–3323 correctly qualify interactions and Japan. See below. |
| Earlier failing mutations and crashing oracle | **Fixed** | T:122–130, 158–161, 195–197, 290–299, 327–333. O:249–255, 606–610, 636. All rejected correctly. |
| Equivalent recomputed activations rejected | **Fixed** | O:513–517, 537–541. Passed on CPU. |
| Part 1 disconnected, pacing | **Partly fixed** | M:391–408, 843–859, 2385, 3106. Better bridge, control ladder moved, four worlds in Bonus. Core exercises now total 170 minutes. |
| No CPU path | **Fixed in code** | M:90–93, 208, 1205–1206. Quiz instructions at M:2712 still contradict it. |
| Replace Q2 | **Fixed** | M:2737–2755, 2914–2918. Now tests causal reachability. |
| Label scatter, collapse plumbing, include Q1 in quiz figure | **Partly fixed** | U:405–409, M:460–469. Q1 still absent at U:484–501. |

## Must fix before merge

**1. The flagship interpretation still overclaims.** M:1817–1821, 1847–1851.

“GPT-2 confirms the graph's edges *between features*” is unsupported. Layer 8 contains two supernodes. Its measured slope is **1.41**, its direct-only slope **0.14**. That supports an important indirect contribution. Different internal routes could produce the same net effect. Likewise, layer 10's direct slope of 1.12 doesn't establish that its prediction is entirely direct.

**2. Distinguish the three starting numbers.** M:1819, 2235–2237, 2298–2300, 2349, 2368–2373.

The full graph predicts approximately −5.13, the replacement model's finite 2% response is −5.05, and the pruned graph predicts −4.64. The six-order analysis starts at −5.05. Also, agreement between the floored pruned graph and full replacement model cannot isolate the floor's contribution. Omitted and newly activated features can cancel.

**3. Strengthen these learner tests.** All three wrong implementations **passed CPU mutations**.

| Accepted mistake | Evidence |
|---|---|
| Keep `int(node_frac * n_feat)` highest-ranked features | T:134–139. At 0.6 keeps `[2]` instead of `[0,2]`. O:121–124 tests rounding only. |
| Fit slopes using absolute predictions and measurements | T:391–406. Predictions `[1,-1]`, measurements `[1,1]` give 1 instead of 0. This can erase sign reversals. |
| Reuse the first position within each layer | T:293–299. Two positions in layer 0 gave −0.322264 instead of −0.343727. Particularly relevant to M:2477–2489's random control. |

**4. Fix Q5's diff.** M:2802–2805 omits the surrounding `replacement_hooks` context used at M:3008–3011. Running the displayed call alone measures the wrong model.

## Quiz

**R7 passes.** Saved execution at N:3567–3582 agrees with every key.

| Q | Result | Key |
|---|---:|---|
| 1 | 0.280 | b |
| 2 | 1.413 | e |
| 3 | −0.281 | c |
| 4 | 0.213 | a |
| 5 | 0.755 | d |
| 6 | 0.19, 0.30, 0.81, 1.07 | B < D < A < C |

Best constant letter earns **3/14 = 21.4%**. Exact-only scoring verified across all 25 interval guesses.

No direct prequiz giveaway found. Q2's native 1.41 and Q3's final-layer argument are legitimate deductions (P:1514, 1536–1537). The notebook separates commitment correctly. The page still exposes the key immediately below the answers (P:2365–2403).

## Optional polish

Add Q1 to the debrief figure, collapse the page key, and correct M:545 to **13 terms including the metric row**. A twelve-feature chain reaches its embedding on term 13, verified on CPU. Restrict documented freeze suffixes to those actually cached (M:971, U:124–128).

**Verification:** 89 oracle tests passed, focused quiz checks passed, and preservation passed across 500 files. All eleven PNGs match both notebooks. CPU GPT-2 reproduced the clean metric of 3.428. I stopped graph construction at the review deadline. Intervention results and quiz keys were checked against saved execution. No fresh-kernel or GPU run. No files changed.