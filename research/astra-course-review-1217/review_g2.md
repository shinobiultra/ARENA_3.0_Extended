# ARENA Extended — Chapters 6 and 7 review

**Overall verdict: 6.5/10 against original ARENA.** The experimental material is substantially better than the lessons make it feel. Several of the best discoveries are buried in secondary plots, tables or Bonus sections. The biggest systematic weaknesses are compromised prediction quizzes, controls that make winning too easy, and mechanistic conclusions that exceed the measurements.

Reviewed at `2faf8358`. I inspected the masters, learner pages, executed solution notebooks, supporting code and all 94 PNGs. All 87 figures referenced by the pages match their saved notebook outputs byte-for-byte. GitHub access failed, so I skipped the issue plans as instructed and used the local syllabus and authoring standard.

## Scorecard

| Lesson | Score | Signature figure | Main problem |
|---|---:|---|---|
| 6.1 SAE Variants | 7 | Almost | Exceptional seed obscures the reversal |
| 6.2 Gemma Scope and Feature Steering | 6 | Weak | Steering towards a self-selected target |
| 6.3 Feature Splitting and Absorption | 6 | Weak | Mechanism inferred from a proxy |
| 6.4 Transcoders and Attribution Graphs | 6 | Weak | Artificially weak controls |
| 6.5 Crosscoders and Model Diffing | 5 | Weak | Broken behavioural interpretation |
| 7.1 Lenses and Patchscopes | 8 | **Yes, secondary figure** | Strongest discovery buried |
| 7.2 Feature Verbalizers | 7 | Almost | Scoring confounds |
| 7.3 Mini Activation Oracles | 8 | **Yes, secondary result** | Extraordinary generalisation result buried |
| 7.4 Mini Natural Language Autoencoders | 8 | **Yes** | Incorrect ceiling and training mathematics |
| 7.5 Predictive Concept Decoders | 7 | **Yes** | Causal localisation unsupported |
| 7.6 Automated Interpretability Agents | 5 | Weak | Experimentation advantage unisolated |

Line references below use the corresponding `master_N_M.py` under `infrastructure/chapters/`, unless another file is named. Compute estimates are incremental, on one 24 GB GPU, using the existing model and cached data where possible.

---

# Chapter 6

## 6.1 — SAE Variants · 7/10

The learner discovers a consequential reversal between reconstruction and feature recovery, but the subsequent intervention mostly demonstrates an algebraic identity.

**Figure — almost.** `toy_signature.png` emphasizes seed 3, where BatchTopK has the lowest error and recovers seven features. Across ten seeds the much better story is:

| Method | Median MSE | Mean recovered |
|---|---:|---:|
| Gated | 0.000527 | 4.6/8 |
| TopK | 0.019089 | 7.5/8 |

**Change:** have learners connect the reconstruction and recovery rankings in a slope chart, with seed ranges. The extremes swap places despite a 36-fold error difference. Reuse the existing runs. **Under one second extra.** `master_6_1.py:941–967,986–992`, `part1_sae_variants/utils.py:266–285`.

### Priority problems

1. **The causal exercise cannot establish feature use.** Steering is exactly \(0.75\cos\theta\), and the orthogonal control must score zero. Gated even removes more projection than TopK despite its poorer match. Measure reconstruction error against the actual planted counterfactual \(x-z_0d_0\), including damage to other causes. `:1215–1233,1296–1306`.
2. **Gated changes model capacity.** Independent gate and magnitude matrices differ from the tied implementation learners met in 1.5.4. Explicitly teach the distinction and test whether the reversal survives tying. `:540–546`, `utils.py:112–119,142–145`, upstream `master_1_5_4.py:3937–3943`.
3. **The untrained control is oversold.** It selects 32 directions per input from 6,144 data-derived candidates and adds the mean. Its 65% recovery doesn't establish that arbitrary 32 directions suffice. Add fixed-random-32 and mean-only controls. `:1570–1577,1601`.
4. Q1 repeats the earlier `k=1` experiment. The previously printed recovery of two is also the quiz's five-seed median. `:1120–1134,1661–1676,1829`.

**Correctness:** The CE calculation averages seven batch means equally for 400 windows. The final 16 windows receive **4×** the individual weight. Recompute all affected results and quiz keys. `:1358,1453,1464–1485`. GPT-2's activation width is 768, not 6,144 (`:217,1520`). BatchTopK achieves 33.2 at evaluation despite the exact-32 claim (`:1595–1596`). Bernoulli(.01) excess kurtosis is 95.01, not 92 (`:2034`).

## 6.2 — Gemma Scope and Feature Steering · 6/10

Finding a real Gemma detector is worthwhile, but the payoff rewards steering towards words selected from the steering direction itself.

**Figure — weak.** `dose_curve.png` shows +2.10 target movement versus +0.26/+0.10 controls at +300, with perplexity rising from 66.1 to 71.4.

**Change:** use a learner-built heatmap of computing versus everyday continuation log odds for 32 ambiguous stems, e.g. “The port was …”. Freeze the paired continuations before inspecting the decoder. Compare −300, zero and +300 alongside matched controls. Close decisions could visibly flip, and failure would expose limited semantic transfer. **1–3 minutes extra.** `master_6_2.py:1016–1022,1213–1246,1281–1289`.

### Priority problems

1. The target and matched controls are supplied. The learner mostly implements a coefficient loop. Give them responsibility for constructing the independent behavioural test. `:1076–1079,1162–1180,1213–1233`, `part2_gemma_scope/utils.py:253–275`.
2. Ablation controls match density on neutral text, then remove each feature's own activations on technical prompts. Positions and magnitude differ. Apply feature 16's exact coefficients along unrelated unit vectors. The observed −0.353 versus −0.001 doesn't establish where the remaining difference comes from. `:483,1229,1294–1328`.
3. **Six quiz points are already answered.** Q4 repeats Part 5's 38/40 and .969 exactly. Copy those answers and answer `c` elsewhere for **20.5/22**. `:1495–1516,1650–1667,1736–1744,1865–1868`.
4. Rescaled detector transfer cannot establish when the feature arose. The closest base SAE row's .500 AUC alone cannot establish that it never fires. `:1370–1375,1503–1521`.

**Correctness:** AUC .904 includes half-credit for ties. At least 266/1,600 pairs tie at zero, so strict wins are at most approximately 82.1%, contradicting the 90% interpretation (`:622–624,637–640,768,775`). The logit attribution scale uses layer-13 RMS instead of measured final pre-normalisation RMS (`:939–947,1007–1008`). Feature 475's base firing rate is .002, contradicting “none” (`:1482`). The perplexity increase .2→2.0 is tenfold (`:1811`).

## 6.3 — Feature Splitting, Absorption and Dashboards · 6/10

The learner finds a genuine coverage problem, then receives too much certainty about its explanation.

**Figure — weak.** `absorption_picture.png` promises sorted examples but delivers three counts, 35/123/112.

**Change:** promote the Bonus result into a learner-built heatmap tracking the same 270 probe hits across six dictionary widths. Colour main-feature firing, dominant alternative and unresolved separately, beside a shuffled control. The released width family already shows recall falling .466→.059 while candidate absorption rises .063→.552 between 1,536 and 24,576 latents. **Under one minute extra**, cached tensors. Replace Q3 afterwards. `master_6_3.py:948–975,2140–2155,2177–2180`.

### Priority problems

1. **The absorption criterion is misinterpreted.** The 123 cases meet a 40% threshold on *positive decoded contributions*. Bias, negative contributions and reconstruction error also enter the probe score. Another 112 cases remain unresolved. Twelve examples cannot establish a universal word-family mechanism. `:811–826,853–858,909–938`.
2. The dashboard audit selects by decoder cosine to the probe, then measures mean active coefficient times that same decoder projection. Test held-out continuation behaviour with matched edits on identical examples. `:764–768,1505–1508,1664–1671`.
3. The splitting algorithm forces nearest children, discards parent-child edges and conflates firing counts with coverage. Measure held-out parent coverage by the union of children versus matched random pairs. `:1106–1127,1177–1189,1212–1227`.
4. The .818 versus .004 induction result uses the selection data. Test fresh repeats against permuted second halves before calling this an induction feature. `:1260–1279,1465–1473`.

**Correctness:** `pse` is eighth despite “all start with s”. `subsc` appears sixteenth despite being declared impossible (`:788–794,1785–1787`). Top-ten precision is 9/10 versus .764 across firings (`:1797`). Head shares divide by positive head means and omit encoder bias (`:1246,1353–1356`). Improved reconstruction across released widths is asserted without measurement (`:2177–2179`).

## 6.4 — Transcoders and Attribution Graphs · 6/10

The real splice is valuable, but handpicked toy controls exaggerate the result and the strongest intervention is supplied.

**Figure — weak.** `transcoder_loss_recovered_vs_l0.png` has two points per fitted line and an ordering learners already know.

**Change:** promote the virtual-weight experiment. Have learners implement `remove_each`, rank features by predicted effect and plot measured drops as a prompt-by-rank heatmap beside shuffled rankings. The largest measured drop lands in the first five columns on **19/20 prompts versus 8/20** shuffled. Expect a bright left edge. **Seconds extra.** `master_6_4.py:2135–2138,2173–2185,2270–2274`.

### Priority problems

1. **The “random” baseline is a fixed triple**, recovering 9.375%. The exact average over all 20 triples is 50%. The shuffled ranking duplicates the decoder-norm ranking, selecting the same three inactive features. Enumerate the null and compare activated reconstruction magnitudes. `:342–371,1178–1182,1301–1305,1356–1363`.
2. “Matched sparsity” means matched training budgets. Actual SAE/TC/skip L0 values are 36.264/33.293/33.673. Calibrate thresholds separately. `:1479–1481,1602–1610,2001`.
3. The virtual-weight rank correlation prints **before** its prediction question. The opener also answers several later predictions. `:68–79,503–504,694–695,2217–2236`.
4. Q1 and Q2 produce the same retained activation vector. Replace one with an unseen intervention. `:2402–2437`.
5. The syllabus requests interpretability, which the lesson explicitly leaves unmeasured. Have learners predict held-out examples for one feature from each dictionary. `infrastructure/extension/syllabus.yaml:220–224`, `master_6_4.py:2854–2855`.

**Correctness:** CE averages batch means over 300 windows, overweighting the final 44 by 64/44 (`:1545,1782,1811–1816`). FVU reverses the top two methods, .373 beats .379 (`:1909–1913`). The red-circle graph is titled red square (`:856,1387–1388,1420`). Q5 says switch the skip path off while retaining only that path. Its .401 variance ratio is not an additive explained share without accounting for covariance (`:2478–2485,2594–2597`).

## 6.5 — Crosscoders and Model Diffing · 5/10

The impressive toy ablation changes the behavioural target, and the real experiment overinterprets three nearly identical distributions.

**Figure — weak.** `crosscoder_decoder_norm_ratios.png` compresses the base/chat and base/base middle-98% widths of .027 and .023 into tiny spikes.

**Change:** inject a known sparse B-only direction into cached base/base Qwen activations at 10% of positions. Sweep strengths of 0, .2, .5 and 1 typical activation norm. Match features on training data and plot recovered ownership and held-out correlation against strength. This establishes what the method could detect amid real activation variation. **2–4 minutes extra**, based on the saved 44-second fits. `master_6_5.py:83,1614–1625,1794–1819`.

### Priority problems

1. **Wrong behavioural target.** The planted difference uses three features. AUC predicts the binary sampling group. The ablation reads only B's projection because A's feature-3 decoder is zero. The fall from 1.398 to .034 does not demonstrate removal of the defined behaviour. Use one frozen readout throughout. `:326–345,1086–1089,1168–1190,1226–1229`.
2. **The decoupling diagnosis fails a trivial counterexample.** A perfectly shared latent reconstructing itself gives scale ratios 1 and 0 and gets classified as decoupled even when no other latent exists. Subtract its own base contribution before attributing reconstruction to other latents. The reported 32 decouplings are unsupported. `:1655–1663,1742–1751,1763–1789`.
3. **Q4 leaks its answer and crashes.** The exact three values appear in the answer cell. I reproduced `KeyError: 'layer 12'` by grading the scorer's own correct key. Raw labels and normalised labels differ. It also awards three of four advertised points. `:2004,2047–2089`, `infrastructure/extension/learner/quiz.py:123–136,149–157`.
4. The SVD comparison combines the leading direction of B−A for AUC with rank-four SVD of concatenated activations for reconstruction and ownership. Separate these baselines. `:1090–1111,1127–1145`.
5. The held-out data select the latent and evaluate it. `signed_auc` also chooses the better orientation on evaluation labels, biasing the shuffled score upward. Freeze both on training data. `:855,1086–1116`, `part5_crosscoders/utils.py:51–54`.

---

# Chapter 7

## 7.1 — Logit Lens, Tuned Lens and Patchscopes · 8/10

The learner can see a factual answer suddenly emerge and then discover a surprisingly irregular map of where GPT-2 can decode it.

**Figure — yes, but promote `patchscope_grid.png`.** The designated `lens_signature.png` is a crowded comparison with a nearly uniform heatmap. The Patchscope grid has an immediate visual mystery. Early source layers work at target layers 1 and 4, mostly fail at 2, then late sources recover specifically at 2.

**Change:** make that grid the climax, with a second grid subtracting a shuffled-country donor control. Ask learners to predict and investigate the hole at target layer 2. **Under one minute extra.** `master_7_1.py:2137–2174,2455–2536`.

### Priority problems

1. The capitals dataset calls `New`, `Bras` and `Kuala` complete single-token capitals. These are prefixes. Report first-token accuracy explicitly or score entire continuations. `:286–310,325–335`.
2. Rank curves condition on the 37 successful prompts. The striking transition deserves adjacent curves for the 11 failures. Otherwise learners cannot distinguish successful retrieval from a general capital-prompt pattern. `:770–790,811–829`.
3. Similar aggregate accuracy does not establish that nearest neighbours know mostly what the bigram model knows. Measure agreement and conditional wins when their predictions disagree. `:2041–2052,2071–2083,2164–2169`.
4. The 38/48 versus 37/48 comparison uses overlapping marginal Wilson intervals on the same countries. Show paired wins/losses and uncertainty in the difference. The prompts are also a curated sample. `:2650–2689`.

**Correctness:** Q5 promises the same 200 held-out stories, but reloads the first 200 eligible stories using seed zero, whereas GPT-2 evaluated entries 1,600–1,799. Tokenizer-dependent filtering further changes membership. Freeze shared document IDs. `:1335–1336,2925–2926,3160`, `part1_lenses_patchscopes/utils.py:32–40`. The claim that targets after block 5 cannot decode capitals contradicts cells reaching 25% (`:2518–2522`).

## 7.2 — Feature Verbalizers · 7/10

Learners experience a real evaluator rewarding bad explanations, but some scoring artefacts are interpreted as discoveries about the features.

**Figure — almost.** Sorting `simulation_scores.png` by its red points guarantees the descending shape.

**Change:** make learners construct `swap_matrix.png` and locate the largest off-diagonal mistakes. The existing matrix has a .394/.059 diagonal split, mutually confusable “of” features and an entire column, 22850, scoring well under unrelated descriptions. **No added GPU cost.** `master_7_2.py:1937–1947,2094–2123,2141–2151`.

### Priority problems

1. The permutation null destroys window structure. Top windows are aligned on known maxima, random windows are full-length, and the simulator exhibits position bias. Compare many wrong explanations on identical windows before interpreting 22/30 as explanation specificity. `:497–513,598–602,1713–1715,1849–1852,1874–1878,1899–1905`.
2. Quiz Q1 and Q3 depend on individual random draws. Their own repeats cross answer boundaries, .112–.235 and 3–8 respectively. Ask for an across-seed estimate or ranking. `:3855–3856,3878–3883,3923–3927`.
3. The introduction supplies **22/30**, exactly the later prediction question. `:89–91,1923–1924`.
4. Human explanations use the clearest 12 latents and additional evidence including scoring examples. The acknowledged advantage prevents identifying the explainer as the main bottleneck. Cross explainers and scorers using identical evidence. `:2000–2007,2073–2080,2253`.

**Correctness:** Fuzzing can produce identical real/fake prompts or unequal highlight counts. Successive conditions also receive different random negatives (`:2694–2700,2727–2751`). The summary says 18% and 22 zero-hit latents, whereas outputs show 19.4% and 21 (`:2947–2955,3651–3652`). Random-ranking AUROC remains .5. The observed .555 is an empirical wrong-explanation control (`:2531–2534,2547`).

## 7.3 — Mini Activation Oracles · 8/10

The lesson contains an exceptional discovery about where unseen information can be verbalised, buried beneath a redundant evaluation dashboard.

**Figure — replace the designated one.** `signature.png` repeats already displayed bars and heatmaps. The remarkable result is sitting in a small table:

| Held-out entities | Own token | Final period |
|---|---:|---:|
| Animals, random-position oracle | 96.4% | 0% |
| Cities, random-position oracle | 100% | 0% |

**Change:** let learners build a token-position heatmap for unseen entities, with the two trained oracles and shuffled vectors. Show individual answers underneath, e.g. the same cat becoming `lion` at the period and `cat` at its own token. This is the lesson's induction stripe. **Under one minute extra.** `master_7_3.py:2043–2084,2468–2517,2988–3070`.

### Priority problems

1. The closed-set probe necessarily scores zero on unseen entity classes. For the open-vocabulary claim, add an embedding-similarity or copy baseline and test singular versus plural separately. `:755–758,1978,2508–2517`.
2. The fixed-budget explanation for final-token degradation is untested. Random-position training also changes centring and the input distribution. Match final-token exposure or run the positional curriculum with fixed centring. `:2402–2419,2450–2459`.
3. The shuffled confidence histograms coincide by construction. The same question and a permutation of identical vectors guarantee the same multiset of outputs. Ask whether confidence predicts correctness **within real examples** instead. `:1879–1884,2541–2546,2564–2574`.
4. Patching preserves aggregate animal accuracy, which cannot establish that *only* city information changed. Measure individual answer flips and the other two attributes. `:2914–2924,2948–2959`.
5. The opener gives away the probe comparison. Quiz Q4 largely repeats the displayed layer-8 animal accuracy, .44 versus .438 with additional phrasings. `:87–88,1913–1915,2192–2202,3220–3235,3428–3429`.

**Correctness:** Random-position centring averages every non-BOS token uniformly, although training samples positions conditional on family and availability (`:1450–1457,2402–2415`). “Everything is at chance before each attribute's token” contradicts the saved 71% number accuracy at the determiner (`:2372–2375,2451`).

## 7.4 — Mini Natural Language Autoencoders · 8/10

The learner builds a genuine language bottleneck and encounters a memorable dissociation between reconstruction and behaviour.

**Figure — yes.** Keep `fve_vs_behaviour.png`. Number+tense explains only 17.5% of variance yet transfers the verb 99.5% of the time. Subject alone explains 46.3% and transfers only 34.5%. That is an excellent learning result. `master_7_4.py:1176–1200,3567–3643`.

### Priority problems

1. **The stated ceiling is demonstrably false.** The original activation scores 92%, and a class-mean reconstruction scores 99.5%. Teach the original activation as a reference. Q5's rationale that no reconstruction can beat a zero ceiling repeats the error. `:1033,1082,1188–1190,1214,4058–4063`.
2. The opener says nobody tells the verbaliser what to say. It receives supervised teacher descriptions, a restricted vocabulary and a KL penalty towards that teacher-trained model. Explain this inductive bias immediately. `:66–69,1300–1316,1660–1688,2321–2329`.
3. The opener reveals both the bag-of-words failure and the two-fact surprise before learners predict them. `:74–76,1155,3438`.
4. The word-budget comparison trains one- and two-word models for 400 RL steps and reuses the four-word model trained for 600. Match training and show seed variation before interpreting the .919→.865 transplant decline. `:2441,2561,3126–3146,3223–3225`.

**Correctness:** `sample_descriptions` forcibly appends EOS, but the loss mask includes that forced action when a sequence reaches its word limit. REINFORCE and the KL estimate then score an action the policy never sampled. Mask forced termination in both. `:1526–1534,1600–1609,2383–2397,2474–2482,2987–2991`.

Q1 claims a new template but samples the same template (`:315–338,3855–3861`). The layer-4 quiz's internal training evaluations use global layer-10 test activations, although its final explicitly computed result uses the correct layer (`:2131–2138,2460–2461,4117–4140`).

## 7.5 — Predictive Concept Decoders · 7/10

The signature scatter makes a serious failure of causal calibration obvious, but the explanation for that failure outruns the experiment.

**Figure — yes.** `pcd_signature_result.png` genuinely works. The `she` prediction stays at .308 KL while the measured change goes from .011 at the read position to .323 everywhere. The horizontal cloud becoming diagonal is striking.

**Change:** add a site-specific intervention sweep over subject only, period only, continuation only and all positions, with matched random controls. This distinguishes retrieval from direct steering of the continuation. **1–2 minutes extra.** `master_7_5.py:2951–2956,3216–3219,3377–3388`.

### Priority problems

1. **The experiment does not identify earlier subject tokens as the cause.** The all-position intervention edits continuation positions too. The middle panel also reuses the all-position random control. `:2951–2956,3112–3115,3306–3314,3377–3385,3416–3418`.
2. Q5 asks about removing `she` where it is inactive. The selector filters only for plural subjects. The saved run explicitly reports **16% active**, so .0791 measures a mixture. Filter correctly and re-key. `:3617–3628,3740–3744,3795–3808`.
3. Sufficiency does not come free from the objective. The PCD has .106 KL versus .044 for the unrestricted decoder. Likewise, a dense linear probe is no ceiling for a nonlinear encoder, and the PCD achieves .99 versus .93 on singular gender. `:60–72,2150–2156,2496,2567–2569`.
4. The loudness experiment also changes training from 1,500 to 800 steps. The 3%→58% result cannot be attributed solely to loudness. `:762,1124,1690,1713–1716`.
5. Q1 claims two active latents must discard a third concept, although the lesson already finds continuous latents encoding mixtures. Stratify error by the actual number of active concepts. `:1012–1016,3700–3704`.

**Correctness:** The normalisation uses mean norm instead of RMS despite claiming unit mean squared norm per dimension (`:2017–2020`). The expected table reports .306/.325 against the executed .308/.323 (`:3282–3285`, `7.5_Predictive_Concept_Decoders_solutions.ipynb:4778–4779`).

## 7.6 — Automated Interpretability Agents · 5/10

Learners implement an agent loop, but the headline comparison fails to isolate whether experimentation helps.

**Figure — weak.** `agent_curve.png` compresses six highly variable trajectories into a mean and range. The memorable event is latent 23740 receiving **the same zero-response sentence eight times**.

**Change:** build a learner-generated latent-by-call grid marking new, repeated and rejected probes alongside their activation. Compare Qwen with a policy choosing counterfactual token edits by hypothesis disagreement. Show paired held-out score improvements at equal budgets. The existing trace already guarantees a visually unmistakable failure row. **2–5 minutes extra.** `master_7_6.py:1953–1989,2014–2016`.

### Priority problems

1. The agent gets five excerpts, the one-shot baseline ten. Even before experimenting, their scores differ, .013 versus .029. Match evidence and instructions, then add shuffled feedback. A .029 versus .014 comparison across six latents establishes little. `:1941–1945,2007–2012`, `part6_interpretability_agents/utils.py:198–202,216–229`, `part2_feature_verbalizers/solutions.py:287–302`.
2. The fixed random label is the worst candidate, stripes, scoring .75 MSE versus .3125 expected under uniform choice. The confirming policy spends zero probes. Compare against two random probes to isolate the value of probe selection. `:1380–1392,1413–1430,2464–2476`.
3. The introduction gives away three predictions. Hard Q4 asks for the two-call score already printed as .117. Its rerun gives .115 in the same interval. `:44–51,1015,1299,1914,2010,2142–2157,2267`.
4. The play cell promises eight experiments and an explanation comparison. It runs six and prints no explanation. `:2028–2046`.
5. Rendering, sensor extraction, MSE and selecting the first survivor consume substantial exercise time. The consequential feedback prompt lives in a helper. Move the educational effort there. `:210–312,404–437,1180–1211`, `utils.py:216–243`.

**Correctness:** Only one planted call adds information, despite the claim of two (`:1888–1895`). Substring matching accepts “not red-and-circle” (`:1862–1872`). A declining policy is labelled “indistinguishable” despite available separating probes (`:1053–1060`). Array-valued JSON tools can raise an uncaught `TypeError` (`:582–586,1702–1707`). Text activation scores can exceed the advertised 10 or divide by zero (`utils.py:114–127,170–172`).

---

# Cross-lesson findings

## 1. Every quiz fails the authoring standard's guessing criterion

I calculated these with the checked-in scorer, including neighbour credit. The standard explicitly requires the best constant-letter score to stay well below half of interval points (`AUTHORING.md:76`).

| Lesson | Best constant answer | Interval points | Percentage |
|---|---|---:|---:|
| 6.1 | c | 10.5/12 | 88% |
| 6.2 | c | 14.5/20 | 73% |
| 6.3 | d | 7/8 | 88% |
| 6.4 | c | 10/13 | 77% |
| 6.5 | c | 8.5/12 | 71% |
| 7.1 | c | 15.5/20 | 78% |
| 7.2 | c | 7.5/10 | 75% |
| 7.3 | d | 8.5/10 | 85% |
| 7.4 | c | 6.5/10 | 65% |
| 7.5 | c | 12.5/15 | 83% |
| 7.6 | c | 6.5/9 | 72% |

**Answering `c` to every interval question across both chapters earns 103.5/139 points, or 74.5%.**

The saved notebooks also predate the scorer's printed constant-letter comparison. Separately, I reproduced malformed answer `bc` receiving full credit for key `b`, because membership uses substring matching (`infrastructure/extension/learner/quiz.py:28,66–71`).

## 2. Changes to the builder brief

| Priority | Requirement |
|---|---|
| **P0** | Require the builder to identify the most surprising *observed* result after execution. Reconsider the planned signature figure when another experiment produces a better one. |
| **P0** | Require one fixed behavioural quantity from the initial definition through prediction, intervention and interpretation. Explicitly distinguish projections, readout changes and downstream behaviour. |
| **P0** | Test every quiz with correct, blank, malformed and constant-letter submissions. Require unseen experimental conditions and seed-stable intervals. |
| **P1** | Ask for the strongest plausible alternative explanation of every headline result. Build a control that distinguishes it. Match positions, intervention strength, information, optimisation budget and selection procedure. |
| **P1** | Learners implement the operation responsible for the discovery. Give them loading, rendering and routine plumbing. |
| **P1** | Preserve surprise. The opener can establish stakes with real numbers while withholding the answer to the central prediction. |
| **P1** | Before introducing a metric, give one tiny counterexample demonstrating how it can mislead. Especially AUC, FVE, decoder norms, KL and correlation. |
| **P2** | Replace repeated result tables and summary prose with concrete examples of individual successes, failures and counterfactuals. |

**My recommended revision order:** 6.5 → 7.6 → 6.4 → 6.2 → 6.3, alongside a chapter-wide quiz repair. For the next builder reference, combine 7.1's Patchscope mystery, 7.3's unseen-entity result and 7.4's reconstruction-versus-behaviour reversal.

The original ARENA induction stripe works because the student can **see the algorithm happening**. That should be the deciding criterion for these signature figures.

**Verification boundary:** Read-only throughout. No files changed, fresh-kernel runs, model retraining or preservation audit. I checked saved execution evidence, image correspondence, scoring behaviour and relevant calculations. The working tree remains clean.

