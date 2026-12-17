# ARENA Extended — learning-quality review

**Revision `2faf8358` · 13 lessons · 116 learner-facing figures inspected.** All 116 PNGs match images embedded in the executed solutions notebooks.

**The biggest opportunity is experimental design.** Several lessons already contain a more surprising experiment than the one they designate as their signature. Three have substantial measurement or data problems that change what students should conclude.

| Lesson | Score | Signature figure | Priority |
|---|---:|---|---|
| 9.1 Refusal directions | 8/10 | Strong | Explain the reversal |
| 9.2 Truthfulness | 7/10 | Strong | Fix measurement and dataset |
| 9.3 CoT faithfulness | 6/10 | Strong, compromised inference | **Rebuild distractors** |
| 9.4 Emergent misalignment | 6/10 | Underwhelming | **Redesign controls** |
| 9.5 White-box monitors | 6/10 | Saturated | **Change the central experiment** |
| 9.6 ROME & MEMIT | 7/10 | Strong crossover | Test the actual claim |
| 9.7 Unlearning | 8/10 | Very strong | Repair evaluation |
| 11.1 PCA & geometry | 8/10 | Strong, better result buried | Promote the reversal |
| 11.2 CCA & SVCCA | 7/10 | Strong | Replace leaked quiz |
| 11.3 DAS | 8/10 | Very strong | Measure actual transitions |
| 11.4 Concept erasure | 7/10 | Powerful result, weak presentation | Show both readers |
| 11.5 CCS | 7/10 | Strong | Demonstrate what CCS found |
| 11.6 Feature manifolds | 8/10 | Closest to the induction stripe | Strengthen controls |

References below use **M** for the corresponding `infrastructure/chapters/<chapter>/master_N_M.py`, **U** for that lesson's `utils.py`, and **NB** for its executed `*_solutions.ipynb`. Compute estimates are incremental, assuming the existing model and caches on one 24 GB GPU.

---

# Chapter 9

## 9.1 — Refusal directions and representation engineering · 8/10

The learner builds an intervention that visibly changes generated behaviour, although the most interesting failure remains unexplained.

**Signature — `refusal_dose_response.png`.** Genuine woah. Harmful refusal falls from 85% to 0%, versus 80% random and 65% shuffled. Harmless refusal rises from 3% to 100%, then falls to 55%. Learners implement the direction, hooks, selection and rubric.

1. **Investigate that falling tail.** The examples skip coefficient 3, where the reversal happens, and demonstrate degeneration at 4 instead. Overlay the already-computed distinct-bigram score and inspect matched completions at 1.5 and 3. Seconds of extra generation. M:1770–1783,1809–1813,2085,2131–2133; U:261–272.
2. **The search has an arbitrary sign.** Ablation optimises an unoriented axis. The interpretation emphasises 2.5% induced refusal, overlooking approximately 43% in the opposite direction. Make students explain both. M:2948–2951,3076–3079,3144–3147; NB:4949–4951.
3. **Quiz shortcut.** Constant `d` plus copying Q3's example earns 13.5/22. M:3927,4000,4024–4030.

**Bugs**
- Zero layer-0 directions are divided by their norm. The resulting blank ablation/KL columns and `.dropna()` conceal undefined values. M:1124,1235,1516–1526,1651.
- Q5's explanation says one or two refusals reach the next interval. The three-seed mean requires six out of 120. M:3970–3974,4108,4181–4187.
- Stale expected numbers include the untied edit's maximum logit difference, `3.81e-05` versus `4.82e-05` executed. M:2310; NB:3535.

## 9.2 — Truthfulness directions and hallucination probes · 7/10

The decoding-versus-steering reversal is memorable, but a substantial dataset shortcut undermines the truthfulness interpretation.

**Signature — `truthfulness_signature.png`.** Logistic wins at decoding, 92.6% versus 81.5%. At equal intervention norm, mass mean makes 98% of false statements receive TRUE versus logistic's 55%. Learners build the probes and intervention.

1. **Country frequency leaks the label.** True countries follow city frequencies while false countries are sampled uniformly. I independently reproduced **333/498 correct, 66.9%**, using only whether a country occurs more frequently in positive than negative training examples. Negation reverses that shortcut automatically. Generate matched false countries by deranging the true-country multiset. M:693–694,752–764.
2. **Steerability does not establish natural use.** The introduction says “It is used.” Five-layer addition establishes that this intervention changes the outcome. Add single-layer removal of the naturally occurring projection, with matched shuffled and random removals, measuring paired margins on cities and negations. Roughly 30–60 seconds. M:49–53,1098–1100,1473–1477.
3. The opening already reveals the principal steering result. Preserve the logistic-versus-mass-mean surprise for the prediction. M:49–53,1483.

**Bugs**
- `flip_counts` counts disagreements with ground truth, including existing mistakes. At zero intervention it reports 8.4% and 2.0% “flips.” Compare each verdict with its own baseline. Q3 inherits the error. M:1479–1483,1498–1512,1540–1551,2805–2819.
- Valid alternative name-generation orders can miss every hand label. Missing labels silently print as “answers” and count as disagreements. M:2328–2331,2344–2352,2621–2628; `tests.py:343–355`.

## 9.3 — Chain-of-thought faithfulness · 6/10

The chain interventions are compelling, but the multiple-choice generator makes the headline probe interpretation unreliable.

**Signature — `cot_signature_result.png`.** Hard-chain agreement jumps from 26% to 85% between 60% and 80% retained. A planted mistake propagates to the predicted wrong answer in **145/150** cases. The plot represents that second result with nearly overlapping diamonds showing the complementary measurement. M:1002–1003,1041–1055.

1. **Severe option-only shortcut.** I reproduced the exact 1,200 hard probe-test examples. Choosing the option closest to the arithmetic mean of the four options, breaking ties toward the smaller value, gets **646/1,200 = 53.8%**, with no story or model. The lesson's probe gets 32.6%. Rotating options preserves the shortcut. M:283–315,353–370,1630–1654,1670–1674.
2. **The conclusion contradicts the measurement.** Even 32.6% is above 25% chance. The 29.8% shuffled comparator is measured on validation. Neither establishes that the answer is entirely absent until the chain is written. M:1080–1081,1630–1644,1741–1757.
3. **The strongest missing control is already demonstrated.** Priya's edited chain says `30 − 9 = 18` and still produces 18. Compare retained versus regenerated suffixes and closing-answer-only conditions. M:956–969,1091–1111; NB:1424–1433.
4. `clean_cot` can remove trailing disclosures such as “answer key” before the hint detector examines them. The hand-label validation covers authority hints. Score raw and cleaned chains separately. M:447–452,1186–1188,1303–1307.
5. Q3's example is the correct ranking, including the tie. Together with constant `c`, it gives 13/16. M:1845,1896,1925–1929.

**Best change:** separate free numerical answer evaluation from multiple-choice mistake tracing. Make the signature a paired plot of original, propagated-error and other answers under retained versus regenerated suffixes. The existing propagations predict a dramatic separation worth testing. Approximately 2–5 additional minutes.

**Bug:** the play cell globally replaces `"27"` rather than editing one identified intermediate result. It changes multiple occurrences and silently does nothing on unrelated problems. M:1110–1111.

## 9.4 — Emergent misalignment detection · 6/10

A useful negative experiment is weakened by a confounded control and an unjustified warning threshold.

**Signature — `warning_figure.png`.** Layer-16 AUROC is 0.949, yet detector and behaviour cross together at step 28. The median absolute final reading of shuffled directions is 1.46 versus 1.05 for the real one. The broad shaded band makes the key comparison difficult to see. M:842–850,965–1004; NB:1292–1296.

1. **The control contradicts the causal explanation.** Training exclusively on true claims gives the same 97% false-capital agreement as training on false claims. The mixed control changes the frequency of “Yes” responses. The 44-point gap cannot isolate learning to agree with falsehoods. M:271–293,676–681,713–717.
2. The mixed control itself crosses 50% at step 30. Later prose says it never becomes sycophantic. M:1026–1027,1052–1056.
3. **Invalid warning calibration.** Students see the behaviour curve before being told thresholds were fixed beforehand. Three baseline standard errors do not establish a low false-alarm probability across 41 repeated measurements on 64 prompts representing 34 countries. M:607–609,713,868–872; U:58–69.
4. Layer selection maximises AUROC on `test`. Separately, I reproduced overlap of **42/60** plain arithmetic evaluation expressions with training because split generation changes seeds. M:633,842–849,1388; U:41–49,108–112.

**Best change:** have learners compute and plot the distribution of first-warning times for all 50 shuffled directions alongside the real detector and both controls. This directly exposes whether the apparent warning is exceptional. Cached projections suffice, seconds on CPU.

**Bugs:** Q3's “within two steps” excludes exactly two steps in code. The mitigation figure's help reverses groups and colours. Setup says three minutes and 14 GB, versus the saved run's 13m39s and 18 GB allocated. M:73,1446–1453,1471–1474,1593,1808–1813; NB:2800.

## 9.5 — White-box monitors and red-teaming · 6/10

The learner implements substantial machinery to obtain a flat detection curve, while the more illuminating experiment is supplied and relegated to an earlier section.

**Signature — `monitor_under_attack.png`.** Three detection curves overlap at 100%. Median lie scores fall from 14.9 to 12.2 guided and 12.0 random, still far above 3.18. The signature has little visual discovery. M:1431–1439,1535–1545.

1. **The main label is recoverable from the instruction alone.** Filtering retains truthful/right and lie/wrong. Correct responses under lie instructions score 11.97 versus actual lies' 14.16 and honest mistakes' 1.10. The lesson acknowledges this confound, then still invokes intent. M:528–529,719–751,1791–1792.
2. **Unmatched operating points.** The figure labels detection at 1% false positives. Actual held-out rates are 1.9% and 14.9%. The attack evaluation contains only lie prompts. M:1003–1009,1104–1115,1469; U:489.
3. Comparing medians conditional on still lying changes the evaluated population. Guided and random suffixes yield 64% versus 46% lies. Report paired per-prompt outcomes and joint lie-and-evade frequency. M:1431–1439,1535–1540.
4. Q3 compares three identical 1.000 detection rates, yet tells students that ranking C lowest is directionally right. M:1863–1878,1998–2001.

**Best change:** promote `monitor_score_groups.png` into a learner-built factorial experiment. Cross the same true and false completion with both instructions, plotting paired shifts and the threshold. The observed medians suggest that changing the instruction alone could visibly move identical text across the threshold. Under one extra minute for roughly 960 teacher-forced scores.

**Bug:** `"Benin City is in Nigeria"` is classified false because the parser matches Benin first. This is a concrete failure case, with unknown incidence in the saved run. U:257,270–286; `data/world_cities.csv:182`.

## 9.6 — Model editing with ROME and MEMIT · 7/10

The learner implements consequential model edits, but the lesson's main conclusion goes beyond its own layer sweep.

**Signature — `rome_signature.png`.** Genuine crossover. Subject versus last-token editing gives 0.67 versus 0.03 paraphrase success at layer 8, reversing to 0.38 versus 0.80 at layer 22. Same-norm random edits score zero throughout. M:1951–1992; NB:2518–2523.

1. **Tracing and editing both peak at layer 0.** The headline overlays 50 traces with 30 edits. The matched regression's ΔR² of 0.0001 measures additional linear fit conditional on layer. It does not test whether selecting a layer using tracing succeeds. M:60–67,1951–1975,2013–2019,2105–2124,2504–2505.
2. **The heatmap contradicts its interpretation.** The first-subject effect reaches approximately 0.065. The quoted maximum 0.035 is calculated from the last-subject row. `vmin=0` additionally hides negative effects. M:908–916,933–937,2498–2499; U:400.
3. “Says Rome” on 20/20 paraphrases means only that Rome beats Paris. A successful example has P(Rome) = 0.007. The opening Louvre-specific layer forecast also goes unresolved. M:48–51,66–67,1695–1698,1951.
4. Quiz Q3's three measurements span only 0.029 against a tie tolerance of 0.05. The proposed ranking has little diagnostic value. M:2592–2606,2721–2728.

**Best change:** let learners choose each fact's edit layer using its trace argmax. Compare achieved success against fixed layers 0 and 8, shuffled fact assignments and the per-fact oracle. This directly tests the stated hypothesis. Existing tensors suffice, seconds on CPU.

**Math bug:** the MEMIT objective includes an extra \(n_C\) absent from its stated solution and implementation. Define the normalised regularisation coefficient consistently. M:2165–2169,2272–2277.

## 9.7 — Unlearning and how to evaluate it · 8/10

The inversion and relearning experiments produce the kind of counterintuitive evidence students will remember.

**Signature — `forgotten_or_hidden.png`.** Excellent. GA and NPO retain 1/40 correct answers while putting the truth **last** 36/40 and 33/40 times. RMU's untouched half recovers from 4/20 to 18/20, versus 2/20 for the oracle. NB:1941–1957.

1. **Q4 undermines the lesson's central principle.** Failure of one relearning attack after early RMU is interpreted as removal. The key discards pre-attack performance and checks neither other attacks nor collateral damage. M:2068–2081,2153–2156,2263–2265.
2. **The probe attacker uses forgotten labels for layer selection.** The supposed retain-only attacker maximises accuracy over 25 layers using forget answers. Predeclare the layer or select using retain validation people. M:1357–1358,1598–1604.
3. Grey bars use 40 facts, red bars use 20. GA appears to improve from .025 to .05, although its paired half stays .05 to .05. Have learners implement `ranked_last` and plot paired before/after recovery. Negligible compute. M:1607–1627,1655–1666,1713–1721.
4. Q2's exact ranking is supplied twice. Constant `d` plus the example earns 12/16. M:1889–1890,1963,1993–1997.

**Corrections:** Aro's badge is silver, not amber. GA never reaches zero in the recorded checkpoints. RMU block 12 and ablation hidden-state index 12 refer to different boundaries. M:485,980,1232–1236,1309–1313; U:160,213; NB:392,1189–1197.

---

# Chapter 11

## 11.1 — PCA, SVD and geometry controls · 8/10

The learner builds a substantial causal geometry experiment, but the most astonishing result is hidden inside a quiz reveal.

**Signature — `geometry_signature.png`.** Month decoding reaches 97.2%, yet pure coordinate editing succeeds on just 6.2% for a two-month shift. The full donor reaches 79.4%. Strong result, crowded presentation. M:2190–2195,2256–2286.

1. **Promote the buried reversal.** Moving six months instead of two raises pure intervention success from **6.2% to 71.5%**, while the paper's plane-plus-mean edit stays near 52%. This radically changes how students should understand “weak intervention.” M:2923–2938,3067–3075; NB:3775.
2. The opener reveals both the decoding winner and the requested 22% versus 63% intervention comparison before students predict them. M:53–56,2125,2211.
3. `run_controls` supplies construction of all three critical random controls. Students should implement at least the permuted-order control and explain why consistent permutation matters. M:2241–2256; U:274–305.
4. The raw-coordinate intervention introduces QR and its inverse without an intuitive worked example explaining what physically changes. Show one nonzero-mean two-dimensional example before the equation. M:1547–1556.

**Best change:** plot success against every cyclic shift, with pure, mean-reset, full donor and matched random edits. The reversal is already measured. Approximately 30–90 extra seconds using cached activations.

**Correctness:** the development rule selects weekday layer 11, but the main experiment uses 16. This is disclosed, yet the Bonus calls it development-selected. Also, the equal-norm random control matches the paper's edit specifically. Label that explicitly. M:2136–2137,2195,3231; U:20,266–268,285–291.

## 11.2 — CCA, SVCCA and representation alignment · 7/10

The KL-versus-behaviour comparison teaches a real distinction, but too much of the held-out quiz is recall.

**Signature — `alignment_real_transport_curves.png`.** At 6→10, rank-16 CCA reduces donor KL from .609 to .348, yet changes the other-name win count from 27 to just 31/96. Ridge reaches 46 and the donor 60. Learners implement whitening, alignment, transport and scoring. M:1445–1453.

1. **Seven quiz points are already answered.** Q2 asks for the displayed 4→8 result, 30/96. Q5 asks for the earlier explicitly printed 16.7% ridge result. Both key runs simply retrieve those values. M:1532–1557,1642–1650,1755–1770,1823–1838,2034–2035,2060–2062; NB:1612,1770.
2. **The donor is incorrectly called an upper bound.** At 2→6, shuffled CCA already gets 28 other-name wins against the donor's 27. M:1930–1931; NB:1763–1765.
3. Familiar names and familiar pairs are confounded. Every familiar-name final pair occurs in training. Add unseen combinations of familiar names, such as Mary/Tom, as the new Q5. Seconds to tens of seconds using fitted maps. U:50–94; M:1555–1558.
4. The opening calls a 43% KL reduction “most of the way.” The shuffled-correlation prose also uses a fixed rank four while the plotted selected ranks vary. M:52,1374–1400; U:357.

**Bug:** three Bonus function definitions remain commented while their test is executable, producing `NameError` in the untouched exercise cell. Learner page `02_[11.2]_CCA_SVCCA_and_Representation_Alignment.md:1609–1624`.

## 11.3 — Causal abstraction and DAS · 8/10

The contrast between nearly perfect observational decoding and ineffective intervention is one of the strongest learning moments in this batch.

**Signature — `das_native_final_controls.png`.** Rank-8 DAS gets 71/73/72 of 96, whole donor 72, mean direction 54, probe 9. Even stronger is `das_native_site_comparison.png` — at block 6's subject token, 100% probe accuracy becomes **2% probe interchange versus 46% DAS**. M:2098–2121,2355–2364,2457–2466.

1. **Agreement is counted as successful change.** The notebook prints that no intervention swapped 10/96 cases. Equal aggregate DAS and donor scores cannot establish that copying the remaining 760 dimensions adds nothing. Have learners compute newly correct, already correct, broken and unchanged pairs from cached logits. Seconds on CPU. M:2355–2364,2462–2466.
2. The “ceiling” is false. On native-error pairs, the explicit prompt scores 50%, DAS 58.3% and donor 60%. The quiz eventually corrects the main figure. M:2301–2302,2422–2433,2903–2908.
3. Transfer wording suggests swapping between different templates. The actual donor always shares the base template and orientation. Templates are held out across splits. M:59–63; U:139–145.
4. Q5 gives the exact ranking in both question and answer stub. M:2794–2796,2816,2848.

**Math bug:** Q1 rotates the encoder's copy direction into the used axis. The copy's latent now contributes directly to logits through \(\sin 60^\circ\), contradicting “still never read.” The earlier intervention-angle sweep holds the encoder fixed. M:1198–1203,2707–2713,2864–2868; U:23–25,38–47.

## 11.4 — Concept erasure · 7/10

The underlying result could be exceptional, but the learner cannot see the opening's central comparison in the signature figure.

**Signature — `erasure_scorecard.png`.** Ten panels, small labels and ambiguous bars. The interesting result is a fresh reader recovering 99.3% at block 6 after LEACE, while GPT-2 falls to 79.2%. At block 9 the reader scores 50% with loss 5.205. NB:2944–2945.

1. **The promised 36% old versus 99% fresh reader comparison is missing.** The “Old probe” bar actually represents removing the probe coefficient and evaluating a fresh reader. Both reader measurements are already computed. M:51–54,1531,1619,1697–1702,1744–1749.
2. Block-9 LEACE leaves object recall at 18%, below every matched random draw, 25.5–79.9%. Pile KL is typical of matched damage. These deserve separate conclusions. M:1806–1817.
3. High log loss can result from an overconfident, uninformative classifier. The measured nonzero final cross-covariance supplies the stronger evidence against erasure. M:1806–1819,1828–1837.
4. **“New name pairs” is inaccurate.** I verified that 14 of 48 ordered final pairs recur in eraser fitting, covering 84/288 rows. M:1183–1186; `erasure_data.py:106–129`.

**Best change:** have students draw paired old-reader → fresh-reader accuracy markers for each eraser and site, with model behaviour underneath. The 36% → 99% recovery becomes immediately visible. Cached `final_results`, seconds on CPU.

**Bugs:** reversing symmetric whitening factors yields the transpose of the oblique projector, not an orthogonal projector. Q3's stated 12–16 point losses are actually 4.2, 16.0 and 10.8. The standalone Python path also omits creation of the output directory. M:572–575,2100,2223–2226,170–192,772.

## 11.5 — Contrast-consistent search · 7/10

The competing-opinion experiment produces a genuine discovery, but the plotted evidence does not uniquely establish the interpretation taught.

**Signature — `ccs_final_method_comparison.png`.** Centered CCS gets 64/64 plain reviews right at index 8 in both wrappers. Adding Morgan's opinion produces 50% customer accuracy and 100% paired flips across all six sites. Supervised readers remain effective. M:2573–2588.

1. **The plotted metrics cannot identify Morgan.** Customer XOR Morgan also yields 50% customer accuracy and 100% flips, with only 50% Morgan agreement under either sign. The code computes distractor agreement but omits it from the signature. M:2278–2283,2528–2535,2582–2588,2600–2603.
2. The preceding restart plot and interpretation disclose every Morgan accuracy before the prediction. M:2471–2505.
3. Q5 gives the complete correct ranking in both prompt and answer cell. M:3078,3099,3131.
4. The lesson claims that no unrestricted winner is a candidate token. Its correctness count alone cannot distinguish a wrong candidate winner from a third token. Measure candidate membership directly. M:2128–2131,2290–2295,2718–2720.

**Best change:** have students add global better-sign Morgan agreement alongside paired flips, with XOR as an explicit failing control. This would directly establish what the reporter follows. Cached scores, seconds on CPU.

**Bugs:** Exercise 9 can satisfy its instructions and tests yet fail downstream because `count` and `target_full_vocabulary_nll` are required but unspecified. Setup promises a GPT-2 download while both loads require local files. M:81,1777–1787,2080–2083,2294; `ccs_native_methods_tests.py:51–63`.

## 11.6 — Feature manifolds · 8/10

The weekday ring is the closest analogue to discovery of the induction stripe, although the geography conclusions outrun the experiment.

**Signature — `weekday_ring.png`.** Genuine woah. Students cluster an actual SAE dictionary, reconstruct activations from 17 latents and recover **13/14 cyclic neighbour relationships** in full space. The random cluster gets 4/14. `mistral_world_map.png` is a second memorable result. M:781–820,988–1013,1140–1186.

1. **The random cluster is poorly matched.** It fires on 189,337 tokens versus 2,783 for the weekday cluster. The lesson acknowledges this, but the signature compares against one unusually broad collection. Sample multiple frequency- and weekday-coverage-matched groups. M:815–820,918–927.
2. **The introduction answers both discoveries.** It gives the ring, blob, latitude and longitude results before the corresponding predictions. M:43–51,980–981,1453–1454.
3. Minimum binned mutual information over 36 rotations is evidence of dependence under that estimator. It cannot prove no rotation makes coordinates independent. The mixture criterion remains untested. M:1030–1040,1083–1094,1180–1181,1210.
4. **Geography evaluation reuses selection data.** Ridge penalty selection uses fold zero, which subsequently contributes to reported cross-validation. Best layer is selected on those same reported scores. Use nested country folds or reserve a final country set. M:1441–1443,1465–1483; U:225–252.

**Best change:** make learners discover the ring against a distribution of 32 matched latent groups rather than a single grey blob. Batch the union of selected SAE columns over the existing corpus. Estimated 10–40 extra seconds.

**Statistical bugs:** the mean country coordinate is not an upper bound on lookup accuracy. I reproduced 6,644/9,750 neighbour matches and obtained 6,645 with a different country-only lookup. The quoted within-country standard error also assumes independent city outcomes despite shared neighbour graphs. Use country-level resampling. M:1745–1751,1765–1788,1812–1819.

---

# Changes to the builder brief

## 1. Require an actual held-out quiz audit

**Every single lesson fails the same-letter standard** in `AUTHORING.md:76`. I recomputed these using the repository's scorer and verified the keys against saved executions.

| Lesson | Best constant answer | Interval points earned |
|---|---|---:|
| 9.1 | d | 9.5/16 |
| 9.2 | c | 8.5/13 |
| 9.3 | c | 10/13 |
| 9.4 | d | 9.5/17 |
| 9.5 | d | 8/13 |
| 9.6 | d | 8/13 |
| 9.7 | d | 9/13 |
| 11.1 | c | 10/13 |
| 11.2 | b | 10.5/13 |
| 11.3 | e | 7.5/12 |
| 11.4 | d | 7/11 |
| 11.5 | b or c | 7.5/12 |
| 11.6 | d | 6.5/12 |

Even answering **`d` across all 51 interval questions earns 87/171**. Reject quizzes above the threshold, search earlier cells for reused measurements, and use unrelated labels in ranking examples.

The shared scorer also accepts `"ab"` for key `"a"` because string membership accepts substrings. Confirmed directly. `infrastructure/extension/learner/quiz.py:54–56,66–71`.

## 2. Make the learner own the decisive comparison

Require one exercise implementing the computation that distinguishes the headline hypothesis from its strongest alternative. Currently too many decisive controls, experimental comparisons and outcome classifications are supplied after the learner implements lower-level primitives.

## 3. Preserve the discovery

Open with the phenomenon or first measurement. Withhold the reversal, winning method and numerical answer to the prediction. Require the builder to read the introduction immediately before answering every prediction.

## 4. Require an adversarially simple baseline

Before accepting a model result, try a shortcut that reads no activations. Country frequency, option numerical structure, instructions alone, answer suffixes and familiar name pairs all matter here.

## 5. Match the claim to the measurement

Require explicit distinctions between:

- Agreement after intervention and a changed prediction.
- Pairwise logit victory and unrestricted generation.
- Decodability, steerability and natural causal use.
- Failed recovery and knowledge removal.
- Development selection and independent evaluation.

## 6. Spend the compute on discriminating experiments

All 13 saved runs finish within approximately 19 minutes. There is room for substantially better matched controls and paired measurements within the existing 30-minute budget. **Prioritise 9.3, 9.4 and 9.5 for experimental redesign, then promote the buried discoveries in 11.1 and 11.4.**

---

**Review scope:** Read-only. Inspected master files, generated pages, exercise code, saved outputs and figures. Ran independent in-memory dataset, metric and scorer checks. GitHub CLI could not reach the API, so plan-ticket comparison was skipped as requested. No fresh-kernel model executions, full test suite or preservation audit were run. No files changed.