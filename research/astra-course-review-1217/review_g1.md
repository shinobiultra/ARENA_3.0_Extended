# ARENA 3.0 Extended — learning-quality review

**Commit `2faf8358` · 12 lessons · Read-only**

My main finding is that these lessons are considerably better at **demonstrating results than enabling discovery**. The strongest material is often buried underneath the designated signature figure.

Original ARENA 1.2 gives you a remarkably effective sequence. You notice something strange in real activations, work out what pattern to expect, implement a detector, find the responsible heads, then intervene. That is the standard I used here. See `master_1_2.py:1359–1458,2853–2859`.

## Scorecard

| Lesson | Score | Signature figure | Biggest missed opportunity |
|---|---:|---|---|
| 0.6 Fake interpretability results | **8/10** | Good | Turn the patching illusion into the centerpiece |
| 0.7 Foundations toolkit | **7/10** | Weak | The low-variance PCA result is much better |
| 1.6 Running models locally | **7/10** | Moderate | Show which actual predictions and features break |
| 5.1 Gemma from scratch | **8/10** | Good | Make the sliding-window boundary visible |
| 5.2 Mixture of experts | **5/10** | Compromised | Main experiment bypasses learner implementations |
| 5.3 Mamba from scratch | **8/10** | Strong | Transfer the remembered information between prompts |
| 5.4 Mamba-2 and SSD | **6/10** | Moderate | Promote the actual pretrained SSD matrices |
| 5.5 State tracking | **6/10** | Visually strong | Rule out a surprisingly powerful local shortcut |
| 5.6 Linear attention, RetNet, RWKV | **7/10** | Good | Make memory interference directly visible |
| 5.7 Griffin, xLSTM, Hyena | **6/10** | Moderate | Separate memory capacity from forgetting |
| 5.8 Discrete diffusion LMs | **7/10** | Strong | Make the distinction between revealing and deciding undeniable |
| 5.9 Specialist models | **7/10** | Weak | The steering experiment is the real payoff |

**Mean 6.8/10.** None yet reaches the complete 1.2 experience for me. Several are one well-designed experiment away.

I inspected the masters, generated learner pages, executed solution outputs and figures. All **72 PNGs** in the requested exercise media directories match embedded notebook outputs byte-for-byte. All 12 saved notebooks have execution counts for every code cell and no recorded exceptions.

All proposed compute costs below are estimated *additional* runtime on one 24 GB GPU, assuming cached checkpoints. The existing saved executions leave room within 30 minutes for these changes.

---

# Individual lessons

## 0.6 — How to Know When an Interpretability Result Is Fake

**8/10.** Excellent choice of scientific traps, with real GPT-2 results that can change how learners evaluate virtually every subsequent lesson.

**Signature — `signature.png`.** Four crowded panels recapitulate earlier results. The genuine surprise is `patch_effects.png` — two individually ineffective directions combine to restore 100% of the output.

**Best change.** Promote that illusion to the signature. Have learners optimize a patch direction on GPT-2 IOI, decompose it, and compare restoration from each component, their sum and matched random directions. The hand-built example establishes exactly what failure to seek. The Bonus already outlines the experiment. **~2–5 minutes.** `master_0_6.py:2445–2455`

### Findings

1. **Incorrect general diagnostic.** The summary says that if neither component works separately but their sum works, the learner has found an illusion. Consider \(y=h_0h_1\), clean \((1,1)\), corrupt \((0,0)\). Both individual patches fail, the combined patch succeeds, and both components genuinely participate. Teach this as a warning requiring further investigation. `master_0_6.py:1884–1888`
2. **Selectivity is overinterpreted.** A probe capable of learning random word labels needn't be using word identity to solve the real task. Match token identity across quotation contexts or evaluate on unseen word types. `master_0_6.py:1068–1076,1367–1370`
3. **The random-direction experiment leaves its strongest confound unresolved.** The probe removes 0.13% of squared residual norm, the difference of means 1.11%. The latter's 99th-percentile effect needs a variance-matched null in the core exercise. `master_0_6.py:1676–1678,1713–1719,2435`
4. **Probe stability is inflated by overlapping training samples.** Two random 70% splits share about 70% of each training set in expectation. Cosine 0.88 against unrelated random vectors is an easy comparison. Use disjoint halves and refit shuffled-label probes. `master_0_6.py:1390–1420`
5. **Predictions are extensively spoiled.** The introduction gives the selection, capitalization and ablation results. Quiz Q1's layer-9 result already appears in the sweep. Always answering `d` earns 13.5/17 interval points. `master_0_6.py:48–56,594,914,1657,2041–2056,2197–2201`

## 0.7 — Foundations Toolkit

**7/10.** Many useful worked examples, but the lesson feels like five adjacent reference tutorials and its best visual demonstration gets little emphasis.

**Signature — `foundations_signature.png`.** Weak. Three unrelated comparisons compete for attention. Meanwhile `pca_trap.png` shows a component explaining **94.3%** of variance scoring **55%**, while the component explaining **0.6%** scores **99.5%**.

**Best change.** Have learners progressively rotate a planted classification direction between high- and low-variance axes. Plot retained variance against held-out accuracy for each PCA cutoff, with shuffled labels alongside. The existing example already establishes the dramatic endpoint. **<30 seconds, CPU feasible.** `master_0_7.py:734–761`

### Findings

1. **The section cannot actually be consumed independently as advertised.** Part 3's signature cell requires `lens_kl` and `compression` from Part 1. Following the skip instructions produces missing variables. `master_0_7.py:58–59,1489–1500`
2. **The t-SNE exercise doesn't drive the rendered map.** Learners implement conditional probabilities, but sklearn computes the visualization independently. Make them change their own bandwidths and visualize the resulting neighbor graph before embedding it. `master_0_7.py:1111–1117,1193–1209,1490–1499`
3. **Incorrect linear-algebra generalization.** Having at least as many features as observations only permits arbitrary interpolation when the design has sufficient rank. Duplicate rows immediately provide a counterexample. The summary also overgeneralizes the observed resistance to ridge regularization. `master_0_7.py:1931–1934`
4. **Compression interpretation confuses units.** The result is 1.06 bits **per byte**. It does not establish that most tokens cost a fraction of a bit. The summary's assertion that random text is uncompressed also ignores the four-bit entropy of hexadecimal characters represented as eight-bit bytes. `master_0_7.py:304–313,563–566`
5. **The introduction answers the two best conceptual predictions.** It provides both KL rankings and the exact t-SNE distortion. Hard Q4 asks for the interpolation regime already explained in the Part 4 summary. `master_0_7.py:48–53,467,1931,2641–2656`

## 1.6 — Running Models Locally

**7/10.** The memory budgeting and TransformerLens parity experiments teach valuable practical skills. The quantization result needs a more tangible consequence for interpretability.

**Signature — `drift_ladder.png`.** Moderate. The different-prompts control compresses the interesting precision curves at the bottom of the graph. The feature-overlap bars are informative but abstract.

**Best change.** Have learners find high-confidence fp32 predictions that flip under quantization, display the actual text and lost SAE features, then patch fp32 layer activations into the quantized model to locate where the prediction recovers. Include matched non-flipping examples. There are already roughly 230 disagreements among 992 positions. **~2–4 minutes.** `master_1_6.py:1603–1667`

### Findings

1. **The fp32 repeat control contains fabricated perfect metrics.** The repeat logits are discarded and the displayed top-1 agreement and KL are hardcoded to `1.0` and `0.0`. Measure them. This is particularly damaging in a reproducibility lesson. `master_1_6.py:1637–1643,1660`
2. **Q5 changes several experimental variables.** The original comparison uses random 512-token prompts and final-position logits. The quiz uses 63-token web-text windows and every position, alongside the precision change. The difference cannot be attributed cleanly to precision. `master_1_6.py:1260–1267,2096–2107,2320–2330`
3. **The memory explanation upgrades a fitted hypothesis to a fact.** Four bytes per token pair closely explain the measured peak. The text explicitly acknowledges that the masks were never inspected, while the introduction asserts exactly what accounts for the gap. Capture tensor shapes and storage. `master_1_6.py:40–41,547–552,604–606`
4. **Feature survival needs better intuition.** A top-20 overlap of 79.3% and a correlation of 0.913 can arise from fragile rank boundaries or genuinely disappearing features. A single worked token with its activations before and after would teach the distinction. `master_1_6.py:1493–1498,1712–1716`
5. **Two quiz answers are already printed exactly.** Q1 asks for 0.180 GB and Q2 for 1.185 GB. Always answering `c` earns 9.5/11 interval points. `master_1_6.py:583,1591,2032–2064,2156–2160`

## 5.1 — Gemma from Scratch

**8/10.** Building a real decoder and matching its released weights to \(5\times10^{-5}\) maximum logit error is a substantial learner achievement.

**Signature — `divergence_trace.png`.** Good debugging payoff. The intact trace and broken variants separate by orders of magnitude. Position aggregation hides the most interesting architectural mechanism.

**Best change.** Plot a layer-by-query-position heatmap comparing intact Gemma against the same model with sliding-window attention disabled. Repeat with the window changed from 512 to 384. Learners predict exactly where the error boundary moves. The earlier prefix is a built-in negative control. **~5–20 seconds.**

### Findings

1. **The generation demo can report false perfect agreement.** Local generation always emits `n_new` tokens. Hugging Face generation may stop at EOS. `zip` silently discards the missing tail and the agreement calculation credits it. `master_5_1.py:2020–2028,2038–2044`
2. **The debugging conclusion exceeds the evidence.** Four tiny-model mistakes first diverge at layer 0. Their first divergent stage cannot identify which mistake occurred. The claimed orders-of-magnitude spread among their logit errors is actually 2.607–8.534, only 3.27×. `master_5_1.py:1536–1541,1624–1626`
3. **Several predictions are preanswered.** The opening gives parity precision, the RoPE explanation states the answer to the common-shift prediction, and the tiny-model section contains a duplicate of the later real-model output. `master_5_1.py:45,383–384,513,1563–1585,1859`
4. **The attention-sink interventions introduce future information.** Position zero receives the mean of all subsequent residuals or keys. Earlier queries consequently gain information from later tokens. Use an independent calibration mean. `master_5_1.py:2709–2718`
5. **Quiz discrimination is weak.** Always answering `c` earns 11.5/16 interval points. Q4's nominally hard case follows directly from the previously implemented head-order operations. `master_5_1.py:2192–2205,2277–2281`

## 5.2 — Mixture of Experts from Scratch

**5/10.** The central finding is genuinely surprising, but the experiment silently substitutes reference code for the learner's work.

**Signature — `accuracy_hides_routing.png`.** The stronger of the two figures. Balanced and collapsed routing achieve 99.4% and 99.7% accuracy despite radically different routing entropy. The six-panel official signature obscures this result.

**Best change.** Run the learner's actual model in a matched experiment crossing learned/planted routing with attention shortcuts enabled/disabled. Display operation-by-expert routing fractions beside the corresponding expert-ablation loss changes. Learners discover when a routing diagonal predicts a causal diagonal. **~1–2 minutes, CPU feasible.**

### Findings

1. **Major implementation defect.** `run_cpu_experiment` ultimately imports `solutions.py` and installs its implementations into helper globals. The learner's model, training, probe and intervention implementations therefore do not determine the headline experiment. Pass functions and classes explicitly. `master_5_2.py:2236`, `utils.py:777–790,1081–1118`
2. **The planted circuit is insufficiently isolated.** Attention writes into supposedly unreadable coordinates, but the final full-width LayerNorm couples them back into readable coordinates. The trained accuracy and ablation conditions also use different capacity settings. `master_5_2.py:1376–1378,1444,1997–2013,2357–2362`, `utils.py:617–622,969–1003`
3. **The context-probe null is mathematically incorrect.** Requiring all three operations to occur makes their identities dependent. Enumerating the 5,796 eligible eight-operation sequences gives an optimal prefix-only accuracy of 36.36%, above the assumed 33.33%. `master_5_2.py:1689–1690`, `utils.py:258–266`
4. **The Granite interpretation gets a sign wrong.** Removing the most-used expert decreased code loss by 0.0124 nats but **increased** arithmetic loss by 0.0105. `master_5_2.py:2929`, solutions notebook line 2856.
5. **The quiz is materially below the authoring standard.** Two linked questions, ten minutes, no Easy question, no combined debrief figure. Seed 0 reuses the earlier prompts, and the same batches select and evaluate the top-eight cut. The opener also reveals the central experiment. `master_5_2.py:76–87,2224,2692,2977–3024,3122–3133`

## 5.3 — Mamba from Scratch

**8/10.** The implementation leads convincingly from scalar dynamics to a released model and an intervention that destroys its long-range recall.

**Signature — `signature.png`.** Yes, particularly panel B. Erasing recurrent state after the relevant pair takes 188-token recall from **31% to 8%**, against 10% chance. The next discovery should establish what the state contains.

**Best change.** Pair prompts differing in one stored digit. Transplant the donor's SSM state while preserving the recipient's convolution buffers and suffix. Plot donor-versus-recipient digit logit shifts across layers and patch times, with a distractor-key transplant control. **~2–5 minutes.** `master_5_3.py:2696–2751,3282–3283`

### Findings

1. **The lesson exaggerates attention's limitation.** ERASE fails because the hand-written attention head only scores WRITE tokens. That is a property of the chosen algorithm. A head attending to the latest relevant write or erase could solve this toy. `master_5_3.py:48–50,1995–2003`
2. **The discretization transition needs an explanation.** The exact scalar input coefficient \((e^{\Delta A}-1)B/A\) becomes \(\Delta B\) in the selective scan. Explain the approximation and distinguish the affine scan structure from the discretization. `master_5_3.py:222–226,760–764`
3. **The layer-ablation inference is too strong.** Removing layer 12 reduces matched recall from 39.5% to 36.2%. That alone cannot establish distributed redundancy. The before-pair wipe also costs 23 percentage points at distance 92. `master_5_3.py:2805–2828,3092–3097`
4. **Q5's mathematics uses the wrong score gap.** Scores \(+0.5,-0.5\) have gap 1. A true gap of 0.5 gives approximately 0.975 error instead of 0.959. Also, 24 width-four convolutions reach 72 positions back, 73 including the current position. `master_5_3.py:1995–2000,2751,2983–2992,3122–3128`
5. **The Δ discussion confuses association with mechanism.** Whitespace's 1.654× mean Δ establishes a token-class association. Writing and forgetting also depend on \(A,B,u\). Directly intervene on Δ before concluding that whitespace marks memory boundaries. Q4 largely repeats the displayed ranking. `master_5_3.py:2538–2556,2962–2973,3111–3115`

## 5.4 — Mamba-2 and State-Space Duality

**6/10.** The underlying material is excellent, but the lesson has competing signature results, misleading controls and two clean-environment blockers.

**Signature — `mamba2_ssd_signature.png`.** The numerical equivalence is convincing, especially the \(7.1\times10^{-15}\) error. The real discovery is `mamba2_real_layer_matrices.png`, where different pretrained heads visibly exhibit local bands and early-token columns.

**Best change.** Have learners predict and measure the signed impulse response of a real SSD head. Perturb one post-convolution value with \(B,C,\Delta\) frozen, compare measured \(\Delta Y\) with \(M[:,s]\Delta X_s\), then remove chunk-boundary carry. The visible tail should disappear. **~15–60 seconds.**

### Findings

1. **Execution blockers.** The advertised CPU path unconditionally imports `mamba_ssm` from the supposedly optional CUDA extra. Required released-model parity also requests local-only weights before their first download. A warm-cache execution conceals this. `master_5_4.py:57–58,1023–1051,3513–3517,4296–4310,4419,4472–4479`
2. **The length-sweep controls are misleading.** Single values measured in a separate 100-step experiment at length 32 are drawn across the entire 16–256 sweep of differently trained models. Measure each control at every length. The claim that decay alone explains generalization also lacks an intervention. `master_5_4.py:2582–2615,2642–2661,2691–2712,2770–2771`
3. **Numerical bug at chunk boundaries.** Prefix subtraction can cancel genuine decay. With chunk size two and float64 log-decays `[-2**54,-1,0,0]`, a unit first write can survive the boundary at 1 instead of \(e^{-1}\). Reuse the stable intra-chunk decay matrix's final row. `master_5_4.py:917–930,947–962`
4. **Two figure interpretations overreach.** The saved timing panel shows recurrence slower than chunking at every length. A small maximum coefficient of 0.016 also cannot establish that a head is almost switched off without its values, skip, gate and projection. `master_5_4.py:3391–3392,4196–4205,4606–4614`
5. **Q1 repeats the identical worked example.** The opening matrix already prints 0.125, and an earlier exercise asks the same question. `master_5_4.py:194–200,275,4700–4715`

## 5.5 — State Tracking in SSMs and Transformers

**6/10.** The signed-transition parity result is striking, but the bracket experiment is much easier to shortcut than the lesson acknowledges.

**Signature — `accuracy_by_length.png`.** Yes for parity. Signed Mamba reaches **98.8%** at length 96 against 54.3% and 56.1%. The bracket curves need substantially stronger controls.

**Best change.** Locate parity-tracking recurrent coordinates on calibration sequences. Plot their signed states against ground truth, then replace \(a_t\) with \(|a_t|\) at one selected `1` token. Compare subsequent predictions with an equally sized random-coordinate intervention. This directly tests whether the model learned the proposed sign mechanism. **<1 minute.** `mamba_backbone.py:94–107`

### Findings

1. **Major missing baseline.** I calculated the exact Bayes accuracy available from just the last four bracket tokens and position under the lesson's generator. It is **92.07%** at length 96, versus plain Mamba's **91.2%**, signed Mamba's **93.3%** and the plotted majority baseline's **34.3%**. Forced boundary moves make depth locally recoverable. `master_5_5.py:200–206,234–249,891–896`
2. **Training/evaluation seed collision.** Training uses seeds 0–1501 across runs. Evaluation uses `1000 + length`. At length 16, parity testing directly replays the first 64 of 256 rows from a training batch. The purported same-batch majority baseline uses yet another seed. `master_5_5.py:254–262,615–627,672–705,847–861`
3. **The transplant does not test the advertised probe direction.** It transfers the entire 512-dimensional state. Even the untrained model reproduces donor logits exactly. The later caveat is correct, but the earlier promise is unfulfilled. `master_5_5.py:1193–1198,1345–1349,1475–1482`
4. **The probe metrics use mismatched evaluation lengths.** The 0.943 actual probe result is length 16, while the 0.295 shuffled result and 0.353 majority result are length 32. Compare all three on identical batches. `master_5_5.py:1149–1155,1193–1195`
5. **The introduction spoils the main predictions.** Q1 also reuses the length-48 Try-it setting. Always answering `c` earns 10/14 interval points. `master_5_5.py:39–45,1491–1505,1596–1604,1718–1722`

## 5.6 — Linear Attention, RetNet and RWKV

**7/10.** Strong operator-building exercises and a clear recall collapse, with insufficient evidence for the particular capacity explanation.

**Signature — `recall_vs_pairs.png`.** Good. At 128 pairs, equally parameterized softmax, linear attention and retention achieve 1.000, 0.323 and 0.329. The mechanism behind the collapse remains invisible.

**Best change.** Replace one written value at a time and plot the resulting query-by-write logit-margin changes, with correct associations arranged diagonally. Compare low and high load and the existing wider model. Off-diagonal effects directly expose interference. **~5–30 seconds.**

### Findings

1. **Three quiz answers are disclosed.** Q3 repeats 0.796 from Try-it, Q4 ranks the displayed 128-pair results, and Q5 asks for the already printed median of 470 tokens. `master_5_6.py:1421–1425,2090–2103,2152–2158,2241–2286`
2. **The capacity comparison changes the whole model.** Increasing width 32→64 changes parameter count from 13,488 to 35,152, including embeddings and decoder. Isolate key dimension while holding the remaining network fixed. `master_5_6.py:2136–2142,2387–2388`, `utils.py:52–65`
3. **The shuffle baseline has the wrong expected value.** For a perfect reader, randomly permuting \(P\) values gives expected accuracy \(1/P+(1-1/P)/16\). That is 0.297 at four pairs. The saved pooled curve is 0.276. Show the analytic baseline alongside each individual model. `master_5_6.py:1980–2001,2067–2069,2102–2103`
4. **Mathematical and numerical inconsistency.** The interference example omits the normalized readout denominator. The Torch implementation can also produce `0/0` when ELU+1 rounds to zero for sufficiently negative inputs. `master_5_6.py:1823–1826,1931–1935`
5. **Reported settings and visual range are inaccurate.** The prose says 2,000 training steps, while execution uses 1,500. The RWKV histogram clips horizons at 10,000 despite values reaching 21,903,996. `master_5_6.py:1421,2040–2058`, `utils.py:68–70,116–124`

## 5.7 — Griffin, xLSTM, Hyena and Hybrid Models

**6/10.** The pulse demonstrations teach distinct memory behaviors effectively. The final benchmark bundles too many mechanisms into an undercontrolled comparison.

**Signature — `length_sweeps.png`.** Moderate. Softmax's 0.998 against mLSTM's 0.505 at length 256 is memorable. The picture largely repeats 5.6's main lesson.

**Best change.** Construct a two-dimensional recall experiment independently varying the number of stored associations and the delay before retrieval, using neutral filler tokens. Plot accuracy surfaces for mLSTM, RG-LRU, Hyena and softmax. Distinct vertical, horizontal or mixed failure patterns would separate interference from forgetting. **~1–3 minutes using existing models.**

### Findings

1. **The quiz is effectively broken.** Q1 repeats 0.207153 from Try-it. Q3's example answer is literally the correct ranking, worth 15 points. Every interval answer is `c`. Copying the example and entering `c` everywhere earns **25/25**. `master_5_7.py:1755,1854,1891,1941,1970–1974,2130–2134`
2. **Incorrect receptive field.** Two stacked window-four attention layers can access seven input positions including the current one. The explanation claims four. Hybrid attention also reads recurrent outputs that can contain older information. `master_5_7.py:1695,2031`, `utils.py:124–130,246–261,283–295`
3. **The mLSTM explanation isn't isolated.** The sweep increases pair count, delay and query count simultaneously. It cannot establish that exceeding key dimensionality caused the drop. `master_5_7.py:1691–1693,2030`, `utils.py:41–52,168–182`
4. **Hyena explanations contradict the implementation.** The faster-decaying channel is orange, with decay 0.3. Blue uses 0.1. Q5 attributes attenuation to both convolutions when the first filter is a length-one identity. `master_5_7.py:1165–1172,1190,2061,2141–2142`
5. **`trace_error` silently overflows for integer arrays.** An int8 difference of 100 squared returns 16 instead of 10,000. Convert inputs to floating point before arithmetic. `master_5_7.py:1358–1373`

## 5.8 — Discrete Diffusion Language Models

**7/10.** The discovery that a token can become visible long before the model commits to it is among the strongest ideas in this entire batch.

**Signature — `diffusion_decision_steps.png`.** Genuine wow. Across 20 held-out pairs, the trained denoiser follows the donor only at the final step, while the hand-built copier commits at steps 5, 3, 1 and 0. The overlapping lines obscure the result.

**Best change.** Use paired position-by-step heatmaps showing visibility and donor-token survival under identical forced reveal masks. Inject a conflicting digit directly into a visible suffix slot, alongside an unrelated-digit control and prefix-swap positive control. This tests whether each model corrects or preserves the conflicting token. **<1 minute.**

### Findings

1. **Critical data-loss bug.** Setup recursively deletes an existing directory selected by `ARENA_DIFFUSION_OUTPUT_DIRECTORY` when text training is enabled. There is no ownership check. Allocate a fresh run directory instead. `master_5_8.py:251–258`
2. **The prediction and interpretation contradict the executed experiment.** Position 2 supposedly appears first, and both models supposedly share reveal order. The trained model's mean first-reveal steps are **2.90, 3.30, 3.20, 4.00**, versus **5, 3, 1, 0** for the copier. Larger values are earlier. `master_5_8.py:1914–1919,1942–1954,2019–2029`
3. **Statistical pseudoreplication.** The bootstrap treats three runs over the same 128 questions as 384 independent examples. Resample question IDs with all corresponding method/seed results together. Overlapping QA intervals also cannot establish equivalence. `master_5_8.py:4309–4346`
4. **Arithmetic transfer needs a stronger split.** I reproduced the deterministic split and found **29/128** final additions have their reversed operand pair in training. Exact prompts are held out, but generalization to unseen operand pairs remains unmeasured. `text_data.py:59–61,73–89`
5. **Stale figure and inconsistent sampler explanation.** The linked shuffled trajectory ends `[5,4,2,2,4,5]`, while the saved run ends `[5,4,9,9,4,5]`. The Bonus describes carry-over as a distinction from Part 2, whose samplers already preserve revealed tokens. `master_5_8.py:1753–1755,2646–2656,2799–2814,5019–5024`

## 5.9 — Embedding, Function-Calling and Specialist Models

**7/10.** The FunctionGemma interventions have real discovery potential. The embedding router, steering and medical benchmark currently feel like three loosely connected lessons.

**Signature — `embedding_router_by_dim.png`.** Weak. Most values barely change. The interesting result is buried in `functiongemma_steering.png` and its printed table — a random direction sends **all 24 music requests to the timer tool**.

**Best change.** Make steering the signature. Plot request-by-intervention destination heatmaps for clean, positive and negative learned directions, plus 20 norm-matched random directions. Show all six destinations. This reveals immediately whether a steering direction transfers intent or merely collapses the model into one tool. **~1–3 minutes.**

### Findings

1. **Evaluation data influence layer selection.** Layer 11 is selected because it reaches perfect accuracy on the evaluation requests. Those same requests then furnish the held-out steering result. Use separate calibration and evaluation fillers and hold out templates too. `master_5_9.py:1623–1639,1709–1712,1748–1758`, `utils.py:172–184`
2. **Incorrect switching metric.** The figure reports destination frequency as the fraction switched. One music request already selected weather and three already selected timer. The statement that random steering changes every music request is mathematically impossible given the saved counts. `master_5_9.py:1742–1744,1767–1789,1814–1822,2579–2582`
3. **The attribution conclusion is too strong.** Removing the highest-attribution tokens changes the *mean* margin from +10.4 to −3.8. The scatter shows many individual margins remain positive. Compare matched name-only and description-only interventions and report per-request flips. `master_5_9.py:1453–1467,1506–1516`
4. **The embedding-size explanation is unsupported.** Gates are recalibrated at every dimension. Two additional failed abstentions at 128 dimensions do not establish that unrelated texts became universally more similar. Plot similarity distributions with both frozen and recalibrated gates. `master_5_9.py:967–995,1050–1055,1115–1121`
5. **The medical benchmark overattributes the effect.** Answer shuffling leaves a positive advantage, but the experiment doesn't estimate a paired interval for the change in advantage. Twenty paraphrases produce an inconclusive contamination estimate of −0.103 nats/token, interval [−0.558,+0.361]. Keep the claim at observed benchmark performance. `master_5_9.py:1908–1915,2328–2349`

---

# Cross-lesson changes to the builder brief

## 1. Require a discovery, mechanism and intervention in one experiment

The strongest candidates already exist.

| Lesson | Result to build around |
|---|---|
| 0.6 | Disconnected and dormant directions jointly restoring an output |
| 0.7 | 0.6% of variance carrying almost the entire classification signal |
| 1.6 | A real quantization-induced prediction flip |
| 5.1 | Sliding-window divergence moving with the window |
| 5.2 | Routing specialization versus causal expert dependence |
| 5.3 | Transplanting a remembered digit |
| 5.4 | An SSD matrix predicting a measured impulse response |
| 5.5 | One sign reversal changing subsequent parity |
| 5.6 | Off-diagonal memory interference |
| 5.7 | Separating delay from memory load |
| 5.8 | Visibility versus causal commitment |
| 5.9 | Random steering collapsing every request into one tool |

Require the learner to implement the measurement responsible for the discovery. Check that changing their implementation actually changes the figure.

## 2. Rebuild the prediction quizzes

I evaluated the written keys using the repository's scoring implementation, including neighboring-interval credit.

| Lesson | Best constant answer | Interval points earned |
|---|---|---:|
| 0.6 | d | 79% |
| 0.7 | c or d | 61% |
| 1.6 | c | 86% |
| 5.1 | c | 72% |
| 5.2 | d | 100%¹ |
| 5.3 | d | 81% |
| 5.4 | c | 53% |
| 5.5 | c | 71% |
| 5.6 | c or d | 67% |
| 5.7 | c | 100% |
| 5.8 | a, b or c | 36% |
| 5.9 | d | 59% |

¹ Only one interval question.

**Answering `c` throughout the entire batch earns 102/161 interval points, or 63.4%.** Only 5.8 meets the stated requirement that the best constant answer stay well below half.

Require builders to check every question against earlier prose, tables, Try-it outputs, figure labels **and example answers**. Require a genuinely unseen condition with an intelligible mechanism for predicting it.

There is also a shared scorer bug. `Interval.grade("cd")` awards full credit for key `"c"` because substring membership passes validation. I reproduced this directly. `infrastructure/extension/learner/quiz.py:66–71`

## 3. Stop answering predictions in the opener

The authoring instruction to open with surprising numbers is repeatedly colliding with the prediction requirement. Give learners **one intriguing observation**, then reserve its explanation, control and intervention result for discovery.

## 4. Require a credible alternative explanation for every headline

The most consequential examples are the four-token bracket shortcut, overlapping probe training data, unmatched ablation magnitudes, contaminated evaluation seeds and changing multiple architectural variables simultaneously.

Every builder should explicitly answer *what is the cheapest alternative mechanism that could produce this plot?* Then implement that baseline.

## 5. Teach the statistical unit and intuitive mechanism before reporting a result

Especially for bootstrap intervals, shuffled controls, effective memory horizons, regularization, discretization and SAE overlap. A tiny numerical counterexample is often worth more than another formal exercise.

## 6. Review the actual learner execution path

A successful solution notebook misses cold-cache failures, accidental imports of reference solutions, dangerous setup operations, stale page assets and optional-part dependencies.

**Priority order for remediation:** 5.8 setup safety → 5.2 learner-code substitution → 5.5 evaluation integrity → 5.4 execution blockers → batch-wide quiz repair → signature redesigns.

---

**Review boundaries.** No files changed. The working tree remains clean at `2faf8358`. I reviewed saved executions, checked figure hashes, evaluated quiz scoring and performed the bounded numerical checks described above. I did not rerun notebooks, training, the full test suite or the preservation audit. GitHub access failed and the read-only escalation request was unsuccessful, so I skipped live plan-ticket verification as instructed.