# ARENA Extended — learning-quality review

Reviewed commit `2faf8358`, read-only. **The strongest lessons are 8.1, 8.2, 8.3 and 8.8. The biggest rebuild candidates are 8.5, 8.6, 8.7 and 10.2.**

The original ARENA 1.2 benchmark is demanding because learners discover a visible phenomenon, develop a mechanistic explanation, and then perform an intervention that could invalidate it. Ablating head 0.7 takes induction from roughly 0.68 to near zero while most other heads barely matter (`master_1_2.py:4713–4767`). Several rebuilt lessons reach the discovery stage and explain the mechanism without adequately testing it.

| Lesson | Score | Signature figure | Main weakness |
|---|---:|---|---|
| 8.1 Activation patching | **8/10** | Genuine woah | Incorrect causal interpretations |
| 8.2 Attribution patching / EAP | **8/10** | Genuine woah | Explanation confounds mechanisms |
| 8.3 AtP* | **8/10** | Genuine woah | Missing decisive ablation |
| 8.4 ACDC | **7/10** | Good, visually underwhelming | Disconnected controls, reversed conclusion |
| 8.5 Causal scrubbing | **6/10** | Promising, compromised | Invalid conditional resampling |
| 8.6 Feature circuits | **6/10** | Interesting | Never demonstrates the proposed circuit |
| 8.7 Attribution graphs | **5/10** | Weak | Validation measures a replacement model |
| 8.8 Circuit benchmarks | **8/10** | Strong | Best mechanistic result buried |
| 10.1 Research methodology | **7/10** | Strong | Statistical and registration errors |
| 10.2 Steering replication | **6/10** | One striking result | Verdict exceeds measurement |
| 10.3 Neuron replication | **7/10** | Memorable | Metrics reward broken generations |

**References.** Each section below names its master file. Subsequent `:line` references refer to that file under `infrastructure/chapters/chapter8_automated_circuits/` or `infrastructure/chapters/chapter10_capstone_research_sprint/`. Findings are ranked within each lesson. Compute estimates are incremental estimates on one 24 GB GPU unless specified.

---

## 8.1 — Activation patching · 8/10

The learner discovers a spectacular discrepancy between destroying a component's contribution and changing the model's behavior.

**Figure — yes.** `hydra_total_vs_direct.png` and `hydra_repair_parts.png`. Noising three name movers gives **−3.53 direct effect, −0.03 total effect**. Other heads supply +3.43 of the +3.51 repair. This approaches original ARENA quality.

`master_8_1.py:2222–2256,2638–2653`

1. **Incorrect interpretation of the diagonal.** Above and below indicate the sign of the indirect effect. Compensation requires that effect to oppose the direct effect. The lesson's own 10.7 example is below the diagonal, +1.59 → +1.14, and exhibits compensation. The 9.6 example even overcompensates. `:2025–2029,2255–2256`
2. **Path effects are double-counted.** For 8.10, the −2.00 “via name movers only” already includes the −0.27 direct write. Opening that path adds −1.73. Adding the direct effect again corrupts the non-additivity explanation. `:2083–2088,2138–2158`
3. Random triples match count and layer range, but their negative direct effects extend only to approximately −0.5 against −3.53. The impressive sevenfold gap comparison leaves intervention magnitude uncontrolled. `:2172–2178,2244–2250`
4. The opener spoils the Hydra prediction. Q1's diff describes changing the donor while the actual run changes the task and metric. Q4 incorrectly places (−0.307, −0.143) below the diagonal. `:57–62,3692–3695,3980–3989,4056`
5. **Normalization bug.** `patching_score` divides by zero for equal scalar baselines. The placebo example makes this a particularly relevant failure case. `:705–711`

**Best upgrade.** Have learners clamp 10.7 to its clean activation during name-mover noising, with clamp-only and sham-head controls. Plot per-prompt repair with and without the clamp. Its observed contribution changes from −1.71 to +0.16, giving a concrete mechanism to test. **Under one minute.**

---

## 8.2 — Attribution patching and EAP · 8/10

The learner sees an approximation perform extremely well locally and fail catastrophically at circuit discovery.

**Figure — yes.** `faithfulness_both.png`. At 1,000 IOI edges, **EAP −0.01 versus EAP-IG 0.57**, despite head-level attribution correlation of 0.94. Both recover approximately 0.98 on greater-than. The second task makes the surprise considerably stronger.

`master_8_2.py:2976–2983,3291–3315`

1. The redundancy explanation needs a more discriminating intervention. Jointly patching six Q/K/V edges gives −0.779 against an individual sum of −0.319. That mixes interactions within heads and redundancy between heads. Patch each head's complete bundle separately, then jointly. `:3151–3174`
2. The rescue experiment adds ten hand-selected edges, changing the budget and omitting matched random additions. Use fixed-budget replacements and compare layer/receiver-matched swaps. `:3194–3200`
3. **The graph legend describes predicted signs as actual intervention effects.** Its own `input→m0` example gives EAP +0.839 and exact −3.682. `:2356`, `part2_attribution_patching_eap/utils.py:335–337`
4. **Integration direction is inconsistent.** The prose describes corrupt-to-clean integration. The implementation uses clean-to-corrupt left endpoints. This matters for finite steps, especially the one-step quiz. `:63–64,2844–2851,3531`
5. The opener reveals the main numerical surprise, and Q1 asks for a result explicitly stated earlier, including the one-step equivalence. `:70–74,2797–2798,3529–3540`

**Best upgrade.** Turn the redundancy discussion into a learner-built factorial intervention heatmap of complete layer-0 head bundles. Display measured joint effects minus additive predictions. This would expose which head pairs actually interact. **Approximately 1–3 minutes.**

---

## 8.3 — AtP* · 8/10

The lesson teaches an unusually valuable distinction between improving an approximation metric and finding the components that matter.

**Figure — yes.** `recall_signature.png`. Full-recall verification cost goes **455 → 491 → 148 → 145** for AtP, QK fix, QK fix plus absolute aggregation, and AtP*. The neuron hunt is arguably even better. L1N79 moves from rank 1,222 to 12 and is discovered in 21 group patches.

`master_8_3.py:1460–1506,1714–1749,2242,2371`

1. **The decisive ablation is missing.** Include vanilla AtP with mean absolute per-prompt aggregation. The existing 148-versus-145 comparison isolates GradDrop conditional on QK correction. It cannot establish how much of the improvement needs QK correction. `:1460–1466,1500–1506,1714–1722`
2. L1N79's duplicate-detector interpretation rests on +2.39 versus −0.16 activation under a corruption that also changes every name. Hold the final name fixed and manipulate whether it appeared earlier. `:2321–2334,2378–2389`
3. **The ReLU intuition contradicts its worked example.** Switching the ReLU off still changes its output. The direct contribution is −2, the indirect contribution +1, and the true effect −1. `:1178–1179,1218–1225`
4. **Metric and output bugs.** With zero important nodes, recall becomes NaN and the helper returns one required verification. Expected ranks for `z0.10`, `v4.11`, `q0.5` are 427, 307, 257. The executed notebook gives 386, 257, 172. `:669–672,712–715,798–805`
5. The Hard quiz question puts the new 19-call result in the same interval as the taught 21-call result. The more interesting two-neuron search prediction remains unresolved. `:2217,2523–2538,2633`

**Best upgrade.** Make the neuron discovery a mechanistic finale. Have learners plot identity-counterbalanced repeat/singleton activation and then patch L1N79 only at the repeated-name position. **Under one minute.**

---

## 8.4 — ACDC and circuit metrics · 7/10

Recovering a 16-edge induction circuit and transferring the implementation to GPT-2 is substantial learning, but the strongest mechanistic opportunity is buried.

**Figure — partial.** `signature.png`. ACDC recovers 0.47 versus 0.26 for one-shot ranking on induction and 0.778 versus 0.490 on GPT-2. The tiny masks omit the receiver ticks and several essential head labels. The far more exciting result is **adding MLP0 takes a proposed circuit from 0.00 to 0.69**.

`master_8_4.py:2653–2671,2680–2743`, `part4_acdc_circuit_metrics/utils.py:353–361`

1. **The completeness conclusion is reversed.** The full-model advantage starts at approximately 0.31 and ends at 0.110 after knockout. Thus the full model loses approximately **0.20 more** absolute faithfulness on average. The claim that it loses less by falling back on backup edges is unsupported. `:1653,1770–1774,1797–1808`
2. **The random control is structurally incapable of recovery.** Replaying the exact draws, I found **0/20 induction and 0/20 GPT-2 random circuits** with a retained input-to-logits path. Their zero scores follow from connectivity. `:687–691,1364–1373,2698–2719`
3. Adding MLP0 adds 30 edges at once. The explanation specifically credits year information traveling through value inputs without isolating those edges. `:2596–2603,2653–2669`
4. The only Hard quiz item ranks three already-displayed numbers. Q3's reported alternative subsets give overlaps of 12–16, crossing multiple bins. `:2922–2934,3009–3014,3079–3085`
5. **Incorrect positional-information explanation.** Positional embeddings are excluded as additive senders, but position-sensitive attention changes the outputs traveling along edges. `:220–222`

**Best upgrade.** Plot the predicted year distribution as learners restore only MLP0→year-mover V edges, alongside matched Q/K and wrong-position restorations. The existing 0.00→0.69 result gives a strong reason to expect a visible recovery of the year cutoff. **Under one minute.**

---

## 8.5 — Causal scrubbing · 6/10

The hypothesis ladder has an excellent pedagogical premise, but the central sampler compromises the evidence and the experiment scarcely exercises the claimed mechanism.

**Figure — potentially strong.** `hypothesis_ladder.png`. The progression **0.327 → 0.546 → 0.874 → 0.925**, with wrong-offset controls at 0.121 and 0.052, looks convincing. I would withhold the mechanistic conclusion pending a corrected run.

`master_8_5.py:1517–1566`

1. **Conditional resampling breaks the task distribution.** Overwriting one occurrence of a pinned token leaves its paired occurrence unchanged. A CPU replay found **0/2,560** exactly repeated donors for `[0]` and **0/2,496** for `[1,2,3]` among copies with non-BOS pins. Condition the first half and duplicate it. The “small effect” assertion needs measurement. `:1276–1301`, `part5_causal_scrubbing/tests.py:85`
2. Only **one of 64** target prompts contains a within-half duplicate. The claim that prefix matching disambiguates repeated tokens is almost entirely untested. Removing 0.4 establishes its importance without identifying that role. `:1584–1586,1610–1613,1635–1640`
3. **Changing normalization reverses the apparent trend.** Random loss changes 14.114→12.887. Textbook recovery falls 0.548→0.509 while reconstructed raw loss improves approximately 8.13→7.96. Show a common anchor and raw losses. `:1699–1743`
4. **A compliant solution can crash.** `refined+` is optional in the exercise and test but required by the plotting code. `:1448–1455,1548–1549`, `part5_causal_scrubbing/tests.py:174–181`
5. Q3 changes both the query restriction and value restriction, then attributes 0.874→0.881 to the query. The per-position explanation also describes position 21 incorrectly relative to the plotted minimum. `:1859,2014–2022,2161`

**Best upgrade.** Give the model `X A B … Y A C … X A`. Swap the final predecessor between X and Y, counterbalance earlier order, and have learners plot the B–C logit preference and attention shift with and without 0.4. This directly tests the advertised mechanism. **Under one minute**, following the sampler correction.

---

## 8.6 — Feature circuits · 6/10

The lesson produces an illuminating result about SAE reconstruction errors but never completes the promised subject-to-verb circuit investigation.

**Figure — interesting, short of woah.** `faithfulness_vs_size.png`. At 1,000 features, ranked features alone recover **0.022**, errors alone **0.57**, random features plus errors **0.535**, and ranked features plus errors **0.750**. The dependence on errors deserves center stage.

`master_8_6.py:1110–1199`

1. The edge exercise scores same-position connections between adjacent layers. The signature sweep consumes node masks and discards those edges. Learners never establish how subject information reaches the verb. `:32–38,879–900,1120–1143`
2. **The integrated-gradient explanation is mathematically misleading.** Multiplying the endpoint residual difference by the mean gradient along an embedding-induced path omits that path's varying tangent. The layer totals range from 3.163 to 9.069 against a true gap of 7.90. More integration steps do not generally repair this. `:588–600,655–661`
3. **Q5 can reject valid learner choices.** The learner chooses gender features, but the key asserts a fixed interval for their first five. The untouched selection gives 0.584, interval `b`, against `c`. Q2's answer, 390, appears earlier. `:795,1542–1554,1680–1693,1920–1929`
4. SHIFT compares ten human-selected features against twenty unread and twenty dictionary-random features. Match the intervention budget and use active-feature controls. `:1562–1577`
5. The relative-clause transfer result of 0.694 is interpreted against a 0.57 error-only baseline measured on different prompts. Recompute the control on the transfer distribution. `:1845–1847,1908–1911`

**Best upgrade.** Implement a two-intervention causal rescue. Corrupt a discovered subject feature, measure a candidate downstream last-token feature, then restore that feature and measure agreement-logit recovery against active random and wrong-position controls. **Approximately 3–6 minutes** using the existing model and SAE caches.

---

## 8.7 — Attribution graphs · 5/10

The most important lesson about when attribution graphs fail is relegated to the quiz, while the principal validation is described incorrectly.

**Figure — weak.** `attribution_graphs_signature_result.png`. The scatterplots give correlations of 0.78 and 0.44, against direct-only correlations of 0.22 and 0.46. Points crowd the origin. On Tokyo, the graph barely competes with the simpler baseline.

`master_8_7.py:1163–1200`

1. **The “real model” validation uses a replacement model.** Every MLP is replaced by a transcoder plus its fixed clean error. Exact clean reconstruction does not guarantee correct downstream responses after intervention. Validate by subtracting selected decoder writes at the intervention site and retaining native downstream GPT-2 computation. `:1043–1046,1079–1092,1197–1200`
2. Random sets exclusively sample pruned-out features and can span multiple positions. Selected supernodes occupy one position. The claimed 30–40× advantage has an unusually easy comparator. Match activation, position and cardinality. `:1105–1110,1197–1200`
3. The Tokyo prompt needn't internally represent Japan. Likewise, freezing attention does not isolate every remaining mechanism. Claims about effects traveling “entirely” through attention and LayerNorm/ReLU cancellation exceed the experiments. `:1147–1149,1253–1255,1559–1560`
4. **Two mathematical errors.** The greater-than metric uses mean logits and excludes ties, whereas 8.1 uses probability mass and includes ties on the negative side. The displayed adjacency matrix is rectangular, so its stated powers are undefined without the feature-only restriction used in code. `:580–581,731–733,771–778,810–817`, `master_8_1.py:2783–2785`
5. The central intervention implementation is supplied. The learner's contribution concentrates on propagation rather than designing an experiment capable of falsifying the graph. `:1043–1092,1163–1179`

**Best upgrade.** Replace the signature with paired arrows for attention free versus frozen on both tasks. The saved results already contain a spectacular reversal. **Tokyo correlation rises 0.44→0.96 while greater-than falls 0.78→0.17**, and one effect flips −2.18→+1.11. Make learners predict and explain both. **Seconds using saved measurements.** `:1237–1243,1553–1560,1621–1630`

---

## 8.8 — Benchmarking circuit discovery · 8/10

The clean compiled model, weight noise and saturation experiments give learners an unusually clear way to investigate why gradient methods fail.

**Figure — strong.** `auc_vs_noise.png`. EAP's AUC goes **1.000 → 0.629 → 0.615 → 0.925**, while exact patching and IG remain at 1.000. The recovery as the model degrades is memorable.

`master_8_8.py:1125–1186`

1. The key mechanistic intervention is separated from the signature. At noise 0.03, softening attention restores EAP from **0.615 to 1.000**. The figure should also show task accuracy because the 0.925 rebound occurs with accuracy down to 53.8% in the displayed run. `:561–569,1178–1186,1723`
2. The objectives promise ACDC ROC AUC and AtP*. The actual benchmark gives ACDC fixed-threshold counts and the node experiment implements the QK fix without GradDrop. Align the objectives or complete the comparisons. `:106–119,1127–1128,1250–1255`
3. **Quiz leakage and impossible choices.** Q1's exact value appears earlier. Q4 offers ≥50 extra edges when only 45 exist. Replace one with the readout-gain experiment contemplated in `AUTHORING.md:78`. `:502,1410–1412,1783–1798,1863–1867`
4. **Import side effect.** Importing 8.4 solutions executes its quiz scorer and displays that lesson's key in setup. `:194–196`, `part4_acdc_circuit_metrics/solutions.py:905–914`
5. The GPT-2 comparison spends 581 seconds largely repeating 8.4's experiment. All ten replayed random controls are disconnected. Spend that compute on a stronger null or a genuine shift in task distribution. `:1481–1523,1577–1585`

**Best upgrade.** Make the learner construct one aligned figure showing task accuracy, gradient magnitude and circuit-recovery AUC for sharp and soft attention at identical noise levels. This connects the observable failure to its cause. **Seconds for the existing measurements, under two minutes for a fuller compiled-model sweep.**

---

## 10.1 — Research methodology · 7/10

The failed shuffled-label control is an excellent research lesson, but the statistical decision and registration machinery teach two dangerous habits.

**Figure — strong.** `signature.png`. The top unit swaps **0/44** confirmation pairs. Both the mean-difference direction and shuffled-label direction swap **44/44**. PCA subsequently reveals that one axis explains 99.2% of training variance.

`master_10_1.py:2530–2560,2598–2631,3223–3231`

1. **H2b is incorrectly ruled out.** The degenerate bootstrap gives `[0,0]`. The subsequent argument bounds plausible improvement to roughly eight percentage points. H2b asks whether improvement exceeds zero. Even a true two-point improvement could produce zero discordances in 44 pairs with probability 41%. The inferential verdict should be inconclusive. `:2532–2546,2580–2589`
2. **Registration can certify the wrong study.** Dataset, split and fit settings are hardcoded separately. An in-memory probe registered digits 0/1, seed 999 and width 128 while retaining the original 3/8 data and split, and verification passed. Drive execution from the registered configuration. `:315,442,617,1776–1802,3694–3695`
3. The opener gives away the result and explanation. All three predictions are already filled in. Q3's exact answer `B < A < C` is its formatting example twice. `:54–61,2353–2356,3952,4020,4047`
4. “Any” data-derived direction and “can't fail” overstate the result. Only 90% of redrawn shuffles reach the stated swap criterion. Testing the top unit alone also cannot exclude every individual unit. `:1716–1717,3223–3231`
5. **Undefined recovery.** Tied donor-recipient logits produce NaNs, including for the no-patch condition. Specify a denominator rule. `:885–887`

**Best upgrade — independently verified.** Rotate the hidden basis and readout together. Let learners compare single-coordinate patching in the original, PC1-aligned and random orthogonal bases.

| Basis | DEV swaps |
|---|---:|
| Original | 0/43 |
| PC1-aligned | **43/43** |
| Random rotation | 0/43 |

The read-only CPU probe preserved logits within **7.2 × 10⁻¹⁵** and took **2.3 seconds including training**. This is potentially the strongest new demonstration in the entire review.

---

## 10.2 — Steering replication · 6/10

The French steering window is striking, but several replication verdicts answer weaker questions than the advertised claims.

**Figure — mixed.** `dial.png`. French reaches **0.66 at length 71** against six random directions at zero, then returns to zero at 98. The remaining panels warrant substantially more investigation.

`master_10_2.py:1302–1352,1496–1518`

1. **The replication verdict uses mismatched targets.** The published four-behavior average +0.29 becomes the target for each individual behavior despite unavailable per-behavior numbers. One behavior is missing, another fails its positive control. The learner's registered prose does not control the hardcoded verdict. `:468–500,983–989,1882–1905,1931–1934`
2. **The figure interpretation contradicts its own table.** Code style supposedly never leaves the random band. At length 98 it scores **0.30 versus random maximum 0.00**. At 71 it scores 0.23 versus 0.13. These are precisely the unexpected effects learners should examine. `:1308–1309,1349–1350,1513–1518`
3. Composition controls match component norms but produce sum norms around 63.6 versus trained 57.1. Rotate both vectors together to preserve their angle. The replication gate also omits sentiment, crosstalk and the measured interaction. `:411–413,1580–1620,1901–1905`
4. **Proxy validation is weak.** The scorer labels “It is certainly not Cheddar” as endorsing Cheddar. Its hand-label agreement of 16/20 barely beats constant endorsement at 15/20. Validate separately across baseline, steered and damaged outputs. `:783–796,1666–1730`
5. Hard Q5 ranks raw scores with radically different starting levels. Its heading promises five points while the ranking scorer awards three. `:2359–2372,2427`

**Best upgrade.** Run a matched three-seed dose-response zoom from length 45 to 105. Place actual code-style generations at 55 and 98 beside the curves. The quiz already shows French gains of 0.298–0.397 at 85, suggesting an informative missing region. **Approximately 7–10 additional minutes**, based on the saved 171-second sweep and controls.

---

## 10.3 — Neuron replication · 7/10

The alien-neuron intervention is inherently memorable, and the broken generations offer a valuable opportunity to teach measurement failure.

**Figure — yes, with reservations.** `signature.png`. At dose 0.8, N2742 produces alien-theme hits on **3/3 prompts versus 0/24 random-direction outputs**. Distinct-four falls to 0.69 versus 0.89. The actual text is more compelling than the aggregate curves.

`master_10_3.py:1229–1255`

1. **The damage comparison changes the population and estimand.** One selected neuron is compared against a published average over 9,216 neurons. A single-dose difference also cannot establish earlier onset. The lesson acknowledges the small sample but still folds this into a replication verdict. `:425–426,1320–1354,1372–1384`
2. **The metrics reward broken text.** Three of five meal-prompt theme hits are immediate `extraliextrali...` loops. A seven-token orange reply receives perfect distinct-four. These failures appear in the debrief after the learner has already interpreted the main scores. `:811–840,1819–1824,1832–1839`
3. Neighboring neurons are evaluated at 0.5 while the headline replication claim concerns 0.8. Run the neighbors through the identical dose sweep. `:1051,1086–1087,1213`
4. **Quiz answer space is incomplete.** Q2 offers `theme` and `flip`, while the evaluation code supports `neither`. The shared-new-word criterion can also identify incidental vocabulary. `:1656,1775,1959`
5. **Word-boundary bug.** The helper claims any non-letter constitutes a boundary but uses `[a-z]`. It mishandles non-ASCII letters, particularly relevant to the multilingual generations. `:812,823–828`

**Best upgrade.** Replace aggregate-only interpretation with a learner-built prompt-by-dose grid containing actual generated excerpts and separate flags for thematic content, looping and premature termination. Learners would see the transition from coherent steering to degeneration directly. **Seconds using cached generations.**

---

# Cross-lesson builder brief

## 1. Fix the entire quiz calibration layer

I ran the current scorer against the declared keys. **Every lesson violates the authoring target that a constant-letter strategy should earn well under half the interval points.**

| Lesson | Best repeated letter | Interval points | Percentage |
|---|---|---:|---:|
| 8.1 | d | 11/16 | 69% |
| 8.2 | c | 10.5/13 | 81% |
| 8.3 | c | 6/7 | 86% |
| 8.4 | d | 5/7 | 71% |
| 8.5 | c | 8/9 | 89% |
| 8.6 | c | 9.5/11 | 86% |
| 8.7 | c | 9.5/11 | 86% |
| 8.8 | d | 6/9 | 67% |
| 10.1 | d | 7/9 | 78% |
| 10.2 | b | 5.5/8 | 69% |
| 10.3 | c | 3/6 | 50% |

`infrastructure/extension/AUTHORING.md:75–78`, `infrastructure/extension/learner/quiz.py:68–71,184–192`

Make the scorer baseline a build check. Independently check answer leakage, impossible intervals, seed sensitivity, point totals and whether Hard questions require genuine extrapolation.

## 2. Require one decisive intervention per lesson

Give builders this explicit sequence:

1. Show a concrete phenomenon.
2. Ask for a prediction before revealing the result.
3. Have the learner implement the computation producing the signature figure.
4. Introduce two plausible explanations.
5. Have the learner run an intervention that separates them.
6. State precisely what remains unresolved.

Original ARENA 1.2 does this exceptionally well. See `master_1_2.py:2616–2659,4713–4767`.

## 3. Make controls capable of winning

- **Connectivity.** Across 8.4 and 8.8, **0/50** replayed random circuits had a retained input-to-logits path. Require connected, budget- and depth-matched controls.
- **Distribution.** Preserve conditional task structure during resampling.
- **Magnitude.** Match intervention strength, active-feature pools and vector geometry.
- **Denominators.** Display raw effects beside recovery fractions whenever the reference changes.
- **Transfer.** Recompute controls on every new evaluation distribution.

## 4. Enforce genuinely held-out evaluation

I reproduced an exact discovery/evaluation overlap in the greater-than generator, including the corrupted prompt and target:

> The famine lasted from the year 1579 to the year 15

This affects 1/128 evaluation examples in 8.2 and 1/64 in 8.4 and 8.8. The numerical effect is probably small, but the generator should deduplicate before splitting.

`part2_attribution_patching_eap/utils.py:90–105`, `master_8_2.py:3266`, `master_8_4.py:2335–2336`, `master_8_8.py:1481–1482`

Also standardize corruption terminology. 8.1's `ABC` becomes `s2` in 8.2, while 8.2's `abc` corresponds to 8.1's `XYZ`. `master_8_1.py:391–398`, `part2_attribution_patching_eap/utils.py:48–68`

## 5. Make the plotted evidence the source of the explanation

Require builders to inspect actual rendered PNGs and executed numbers before writing the interpretation. Automatically check quoted ranks, signs, extrema, interval keys and metric definitions. Put the most surprising mechanistic result into the core lesson.

The clearest examples are 8.7's opposite attention-freezing effects, 8.8's soft-attention rescue and 10.2's unexpected code-style peak.

## Priority order

1. **Correctness first** — 8.5 sampler, 8.7 replacement-model validation, 8.4 knockout interpretation, 10.1 registration and inference, 10.2 replication criteria.
2. **Rebuild quiz calibration across all eleven lessons.**
3. **Upgrade signature experiments** — 10.1 basis rotation, 8.5 competing prefixes, 8.7 attention reversal, 8.6 causal rescue.
4. **Tighten remaining explanations, controls and first-use intuition.**

---

**Verification performed.** Reviewed the masters, generated learner material, authoring rules, saved solution outputs and all 86 media PNGs. Verified the PNGs against embedded notebook outputs. The 407 saved code-cell executions contained no error outputs. Ran focused, read-only CPU probes for scoring, sampling, graph connectivity, prompt overlap and selected statistical and intervention claims.

GitHub issue access failed, and the escalated read-only request was rejected with “approval request failed.” I used the checked-in syllabus and authoring material, so live Spec #39 and plan-ticket alignment remains unverified.

No files changed. The checkout remains clean at `2faf835818c084b73ab4e29e91d2af2e41ab57cf`. No fresh GPU notebook runs, full test suite or preservation audit were performed.

