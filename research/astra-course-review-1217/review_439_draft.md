# 13.1 — Cross-Attention Maps

**7.5/10 — Rework before merge.** A substantial improvement over the previous 6/10. The lesson now starts with a mystery, gives learners three competing explanations and makes them design experiments to distinguish them. Part 5 has the potential to become one of the extension's best lessons.

**Signature — genuinely exciting discovery, visual payoff still pending.** I inspected all 12 PNGs. `sd_signature.png` is absent, `diffusion_signature.png` is the old bars-and-diamonds figure, and `sd_try_it.png` still contains the excellent yellow-cone example. Ten referenced PNGs are missing.

The proposed signature has a problem even on paper. Its example keeps the balls red under **both** interventions, concealing the striking 39/54 versus 18/54 contrast (P:2178–2187,2244–2249). Show the first example of each discordant outcome, explicitly labelled as illustrative, alongside the full-population results. Let learners see the paradox before they read the bars.

*References below use P for the generated Markdown page, M for `master_13_1.py`, T for `tests.py` and U for `utils.py`.*

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Signature and missing-word investigation | **Partly fixed** | Excellent redesign, including matched controls and deletions. New signature unrendered. P:1495–1520,2146–2228 |
| Net colour-area deletion metric | **Fixed** | Spatial absolute RGB differences and Pearson agreement. Moving-ball regression included. P:1741–1744,1774–1784, T:650–654 |
| Toy RGB proxies presented as exact masks | **Fixed in substance** | Forward-noised, constructed scenes with known masks. Minor overlap caveat below. P:1042–1046,1237–1275 |
| No-change quiz exploit and opener giveaway | **Partly fixed** | Copying baselines now earns 3/13 interval points. Old forecast retired. New Q3 giveaway below. |
| Unpaired confidence intervals | **Fixed** | Within-word differences bootstrapped by whole prompt. P:1893–1913, U:437–443 |
| Inconsistent eligibility resolutions | **Fixed** | Common 64×64 decision and matching eligibility. P:1399–1403,1561–1566,1794 |
| All occurrences versus first occurrence | **Partly fixed** | Main control blocks the first `a`. Free-play still maps and blocks every occurrence but deletes only one. P:2022,2268–2273, U:336–342 |
| Missing schedule `T` | **Fixed** | P:437–442,471, T:29–31 |
| Incorrect DDIM grid explanation | **Fixed** | P:920,949,965 |
| Duplicate solution dropdowns | **Fixed** | 21 collapsed solutions, zero literal `SOLUTION` markers. Example P:463–473 |

## New findings, ranked

**1. The central causal conclusion is too strong.** P:2049,2102–2105,2131–2141,2244. Blocking redistributes attention. The own-token intervention splices in contextual vectors computed at shifted positions in a shorter prompt. These are materially different perturbations. Even deletion retains eight colours, so survival alone cannot establish information transfer through another token.

The pilot supports **greater colour survival under blocking than under the embedding splice**. To establish which route is stronger, use position-matched counterfactual prompts and a common blocking scheme across conditions. Report the paired survival difference too.

**2. Colour presence becomes object identity.** P:1468–1469,1632–1647,2540–2543,2725–2726. The lesson itself acknowledges that red walls count. Consequently, 16/33 measures peaks inside rival-colour masks. Q5's 25/33 cannot establish that noun maps are wrong more often. A blue cube could have become a red cube. Either annotate object identity independently or narrow the claims throughout.

**3. Important wrong solutions still pass.** I ran these mutations successfully.

| Accepted mutation | Evidence |
|---|---|
| Max-pool RGB differences | One changed pixel scores 1 instead of 1/64. T:633–655 |
| Smooth with 3×3 | Reverses the winner between competing peaks. T:540–559 |
| Use 0.8% eligibility | A 25-cell green patch becomes missing. T:516–537 |
| Broadcast one embedding coordinate across all dimensions | Fixture repeats coordinates and checks only column zero. T:715–725 |

The first two also passed their downstream comparison tests. Add discriminating fixtures. The signature exercise itself has no test (P:2155–2166). Separate computation of intervention outcomes from plotting and test the former.

**4. Q2's empty half isn't guaranteed empty.** U:56–66. In my CPU sample of 200 scenes, seed 10, six contained grey pixels in the supposedly empty half and one had overlapping masks. Constrain placement or define the target as the formerly coloured object's side.

## Quiz

**R7 passes.** I ran the scorer against the declared key (M:3245–3250). The best constant letter is **c, 4/13 = 30.8%**, with exact-only credit.

The written reveals imply **Q1 a (0.00), Q2 e (0.97), Q3 C < A = B, Q4 c (0.48), Q5 d (0.76)**. No executed notebook outputs exist to verify them. Q4 hardcodes its corrected comparator and omits the claimed guidance-1 run. Q5 never calculates its stated seed range (P:2527,2536,2631–2675).

**Q3 literally supplies the answer.** Both examples `C < B = A` earn 3/3 (P:2397,2449, verified). The widened 0.20 tie also hides the 0.72 versus 0.83 difference.

Replace it with a prediction about whether swapping **only end-token and padding embeddings** between matched red/blue prompts, with direct colour attention blocked, increases donor-colour survival. Include sham and full-donor controls. Establish the scoring threshold before evaluating.

## Recommendation

**Must fix:** causal and object-identity claims, Q3, mutation gaps, quiz-run discrepancies, and fresh execution with inspected replacement figures.

**Optional:** shorten the plotting exercise by supplying the layout scaffold.

**Verification:** 70 focused oracle tests passed on CPU with plotting imports stubbed for the read-only sandbox. Additional mutations and scorer probes ran. No GPU, fresh-kernel build, preservation audit or file changes. Pilot results remain unverified.

