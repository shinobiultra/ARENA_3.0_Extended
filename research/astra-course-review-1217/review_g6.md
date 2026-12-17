# ARENA Extended — learning-quality review

Reviewed commit `2faf8358`, all 16 masters, generated learner pages, executed solutions notebooks and 73 media PNGs. All 450 solution code cells have saved execution counts, with no recorded errors. I also ran targeted, read-only CPU checks of several mathematical and experimental claims.

**Overall verdict — 6.9/10.** The rebuilt lessons contain considerably more interesting experiments than their signature figures communicate. The biggest recurring weakness is that learners are told the discovery, implement the measurement, and finally see a dashboard confirming what they already know.

Original ARENA 1.2 has a stronger sequence. You encounter a surprising behaviour, construct an experiment that makes its mechanism visible, identify the responsible heads yourself, then intervene on them. See `master_1_2.py:1231–1233,1359–1407,2436–2440`.

## Scorecard

| Lesson | Score | Signature figure | Biggest issue |
|---|---:|---|---|
| 14.1 I-JEPA | 7 | Moderate | Collapse is more interesting than the figure makes it look |
| 14.2 V-JEPA | 6 | Weak | Probe scores obscure the question of physical prediction |
| 14.5 Maze Transformers | 7 | Promising | Actual rerouting is buried beneath aggregate curves |
| 15.1 LoRA and DoRA | 6 | Moderate | Geometry is disconnected from behaviour |
| 15.2 LoRA vs full FT | 7 | Moderate | The task admits a name-based shortcut |
| 15.3 QLoRA | 7 | Moderate | The outlier experiment beats the signature |
| 15.4 LoRA transitions | 7 | Good | The apparent threshold lacks a token-level explanation |
| 15.5 VLM LoRA | 7 | Moderate | The causal experiment is relegated to a table |
| 16.1 Exact Shapley | 6 | Weak | Too much verification of planted arithmetic |
| 16.2 KernelSHAP | 6 | Weak | Sampling exercise still requires the complete game |
| 16.3 Model-specific SHAP | 8 | Good | Three different sources of disagreement get conflated |
| 17.1 Grokking | 8 | Good | Fourier projection can manufacture apparent generalisation |
| 18.1 Intrinsic interpretability | 8 | Good | Three competing discoveries |
| 19.1 Measuring convergence | 8 | Strong | Incorrect explanation of the local geometry experiment |
| 19.2 Real-model convergence | 6 | Moderate | Statistical verdicts exceed the evidence |
| 19.3 PRH with JEPAs | 7 | Good | Signature perturbation selected from 1,500 seeds |

**Fix before learner release:** the 14.5 quiz key discrepancies, 15.3 numerical references, 17.1 mechanistic interpretation, 19.2 statistical inference, and 19.3 perturbation selection.

All line references below refer to the named master under `infrastructure/chapters/`, unless another file is specified. Compute estimates are incremental, on one 24 GB GPU, using the existing trained models or cached features where possible. They are estimates, not benchmarked upgrades.

---

# 14 — JEPA and world models

## 14.1 — I-JEPA from Scratch · 7/10

The collapse experiment teaches something important, but the most interesting surprise is already explained before learners encounter it.

**Figure — moderate.** `ijepa_signature.png` shows the joint-target control reaching essentially zero loss, .366 probe accuracy and .001 feature spread, against .207, .526 and .482 for I-JEPA. The collapsed model actually has **higher effective rank**, 37.8 versus 20.9. That is the discovery worth foregrounding.

**Best upgrade:** have learners swap visible contexts between CIFAR photographs while keeping an identical target mask. Show the masked images and the predicted target's nearest actual patches, using same-position distractors, shuffled contexts and the collapsed encoder. This connects the toy key intervention to real photographs and makes latent prediction inspectable. **~1–2 minutes.**

### Learning problems — `master_14_1.py`

1. **The introduction answers the signature prediction**, including the collapse diagnostic and accuracy values. `64–66,1863–1865`.
2. The toy's target centroids come from an encoder seeing both the key and object. Following the swapped key demonstrates dependence on that cue. Independent representation of hidden shape remains untested. `1321–1345,1397–1424`.
3. The joint control's zero-context loss rises from .001 to .105, yet the interpretation says its four bars don't differ. Have learners explain this discrepancy. `1397–1408,1424–1426`.
4. Q4 attributes .532→.496 to a quarter of the training signal. Changing block count also changes the available context. `1576–1587,2198–2206`.

**Correctness.** The suggested larger mask setting `(0.25, 0.3)` produced **169 completely empty-context batches out of 1,960** in my replay of the ten-epoch sampling sequence. The batch minimum propagates one empty mask to every example. `1581–1587,1918–1929`. The plotted loss is training loss despite being described as test loss (`1735,1777–1781`). Q5 advertises five points but awards three (`2077,2138`).

## 14.2 — V-JEPA and Video World Models · 6/10

The experiment contains a memorable failure of a supposedly predictive metric, buried inside an overly broad lesson.

**Figure — weak.** `signature.png` contains 21 bars. The released models' occluded-position scores are nearly identical, .470 and .463. The much stronger surprise is elsewhere: **a blank future retrieves 40.3% of clips versus 6.3% for the predictor** on seed 1.

**Best upgrade:** create paired trajectories with different velocities, identical last-visible ball positions and pixel-identical occluded frames. Draw time-by-horizontal-position heatmaps of token differences against the absent-ball condition, with both true trajectories and persistence overlaid. Learners could see whether an internal signal travels behind the occluder. **~15–60 seconds** using the frozen models.

### Learning problems — `master_14_2.py`

1. The future gallery is bidirectional and can identify the visible prefix. The predictor also faces a mask distribution different from training. Losing to persistence does not establish that the model learned no dynamics. `1615–1625,1773–1786,1833–1837`.
2. “What did each objective learn?” overstates the released-model comparison. Backbone, data, resolution and feature width also change. `1870–1877,1975–1976,2323`.
3. The signature prediction follows the actual answer in both the introduction and preceding tables. `51–56,1580–1586,2004–2005,2296`.
4. Q4 changes speed alongside occlusion duration, as well as the target's spatial and temporal support. The difference cannot isolate duration. `2181–2186,2200–2207`.

**Correctness.** Dividing by `std + .001` does not impose unit variance. A constant embedding still produces a constant zero target. The claimed mathematical protection against collapse is false (`1030–1032,1092,1267`). The interactive control can overlap target tokens, and odd occlusion lengths can include visible frames in the first scored tubelet (`2072,2387,2405–2407`). The split audit omits scratch-training versus evaluation comparisons (`1190–1191`), although the current seeds showed no rounded-endpoint collisions.

## 14.5 — Maze Transformers · 7/10

Potentially the best visual lesson in this batch, once the maze itself becomes the central experiment.

**Figure — promising.** `maze_signature_result.png` shows .816 connectivity decoding versus .684 baseline, yet editing `ADJ_END` achieves only .080–.085 successful reroutes. Editing the actual passage token achieves .605. The small `maze_try_edit.png` makes the phenomenon more understandable than the signature.

**Best upgrade:** promote the one-wall detour into the signature, with clean, probe-direction, passage-token and genuinely modified maze conditions. Mark the decisive fork and show the old-exit versus new-exit logit margin across layers for approximately 100 matched cases. **Under one minute.**

### Learning problems — `master_14_5.py`

1. Failure of one probe-direction edit cannot establish that paths never use the representation. Calling .588 a ceiling is also misleading when token editing reaches .605. `1717,1781–1789`.
2. The learner receives much of the decisive identity-direction intervention already implemented. Make deriving and applying that edit the central exercise. `1630–1707`.
3. Attention mass depends on how many matching token positions exist. The wrong-maze control changes that count. Match occurrence frequency and degree. `1335–1343,1375–1379,1418–1422`.
4. Q4 compares 83 two-wall cases with 400 one-wall cases. Only 72 overlap. Its explanation attributes the difference to adding the second wall without a paired comparison. `1604–1611,2055–2059,2129–2143`.
5. The opener reveals the probe score, and Q5 supplies its correct ranking as the formatting example. `51,1170,1968`.

**Correctness.** Q1, Q3 and Q4 reveal headings all say **a**. The executed results and scorer give **c, d, b**, respectively (`2013–2017,2031,2047,2055`). The singleton transplant in Try It rolls its one example onto itself and performs a zero edit (`1689–1692,1824–1826`). Constrained edited playback uses the original maze's legality mask (`844,1709`).

---

# 15 — Parameter-efficient fine-tuning

## 15.1 — LoRA and DoRA from Scratch · 6/10

The exercise sequence builds useful machinery, but learners finish without seeing which predictions the supposedly important weight directions control.

**Figure — moderate.** Rank-16 LoRA creates 26/25/27 intruder dimensions versus zero for full fine-tuning, despite comparable accuracy. Shuffled labels also create intruders at .476 accuracy. `what_did_the_adapter_write.png` exposes this dissociation across five panels.

**Best upgrade:** sweep \(W_0+s\Delta W\) using trained updates and randomized singular vectors preserving every matrix's singular values. Plot paired-negation logit margins against intruder counts. This directly tests whether the geometric phenomenon tracks useful behaviour. **~1–3 GPU minutes**, plus CPU SVD.

### Learning problems — `master_15_1.py`

1. The random control changes orientation and spectral concentration simultaneously. Its effective rank is 4.0 versus 1.4 for the trained update, and it only matches rank 4. `1448–1452,1594–1605,1703–1709`.
2. The distinction between singular directions of \(\Delta W\) and intruders in \(W_{\rm tuned}\) needs a worked 2×2 example before the measurements. `1223–1233,1364–1371`.
3. DoRA correlations pool matrices and checkpoints from one seed, with different learning rates across methods. A within-matrix or fixed-checkpoint comparison would better support the interpretation. `1089–1143`.
4. Hard Q4 is essentially parameter-count substitution. The subsequent training run does little to test that mental model. `1887–1902,2040–2045,2120`.

**Correctness.** Shuffled-label training accuracy is evaluated against clean labels (`753,768–771`; `part1_lora_dora/utils.py:92–110`). Two of three negator variants negate the adjective, and six of the eight held-out items occur in training (`442–444`; `utils.py:26,41–61`). Increasing alpha fourfold multiplies the explicit prefactor, without guaranteeing fourfold realised updates during retraining (`2016,2031`). Zero intruders also does not imply unchanged singular vectors or answers (`1703`).

## 15.2 — LoRA, DoRA and Full Fine-Tuning · 7/10

The ablation comparison is valuable, but the dataset cannot establish the claimed rule-learning result.

**Figure — moderate.** The random adapter concentrates .863 of drift energy along one direction, yet achieves .467 accuracy and loses only .006 under ablation. That is a stronger intuition-builder than the unsurprising rank differences.

**Best upgrade:** cross **every name with both markers** and plot paired red-minus-blue logit margins before and after drift ablation, alongside random interventions matched in removed activation norm. The resulting heatmap would reveal marker dependence immediately. **Under one minute.**

### Learning problems — `master_15_2.py`

1. **Names perfectly predict the label.** The held-out results establish transfer across templates. Even the unseen-name exercise preserves the name-category correlation. `345–351,368–383,1576–1582`.
2. The introduction supplies both effective ranks and the exact ablation results before asking for predictions. `54–55,993,1404`.
3. Random unit directions remove much less activation. Full FT also starts at .998 target probability, where probability differences are compressed. Compare matched edits using logits. `1237–1245,1431–1443,1492–1496`.
4. Explain uncentred drift SVD with a tiny point-cloud example distinguishing a common shift from class separation. `1059–1065`.

**Correctness.** The exercise instructs learners to run evaluation *inside* the forward hook, which would recurse. The solution correctly registers the hook and evaluates outside it (`1262–1263,1296–1300`). Q5 promises both half-sample estimates but slices away the first, 4.130 (`1975,2059,2098`).

## 15.3 — QLoRA from Scratch · 7/10

The lesson's best material is the surprising behaviour of quantization itself, while the signature model comparison saturates.

**Figure — moderate.** `qlora_signature.png` shows why QLoRA saves just .51 MiB on this tiny model: 32 MiB of attention masks dominate every arm. All trained arms score 1.000. The much more visually distinctive outlier figure shows neighbouring weights' maximum error jumping from .049 to .272.

**Best upgrade:** have learners predict and measure the crossover where double quantization starts saving bytes. Sweep actual `Linear4bit` layer sizes, plotting bytes per weight for BF16, NF4 and nested NF4. The approximately 22,000-weight crossover has an understandable fixed-cost explanation. **Under one minute.**

### Learning problems — `master_15_3.py`

1. The parity discussion infers a particular intermediate-rounding mechanism and kernel correctness from error normalization. Compare explicit simulated rounding models before making that claim. `2443–2458`.
2. Replay NLL of .024 versus 10.659 measures four prompts also used in training. Put the limitation beside the result and add unseen text. `1372–1376,2081–2083,2941–2942`.
3. The opening reveals the outlier and accuracy outcomes. Q4's exact scaling relationship is explained earlier. `63–67,432–434,1984–1991,2469–2478,2644–2660`.
4. The 25–30-minute storage audit needs a worked byte calculation first. Otherwise too much learner time goes into library internals. `552–574`.

**Correctness.** The additional fp64 references omit bias on biased projections, contaminating the reported 20.41 term-ULP anomaly. The original parity function correctly includes bias (`2335–2340,2385–2395,2435`). The plotted .375 untrained template baseline extends across marker removal, where paired identical inputs force .500 (`1121–1125,2031`; `part3_qlora_from_scratch/utils.py:398–415`).

## 15.4 — LoRA Phase Transitions · 7/10

A good experiment about measurement and emergence that stops one explanatory step too early.

**Figure — good.** Cooking sign-offs jump from zero at step 60 to .80 at step 75. Unrelated prompts gain 25.2 nats at peak while producing zero sign-offs. The divergence is striking.

**Best upgrade:** build a prompt-by-checkpoint heatmap of the weakest sign-off token's logit margin against its strongest alternative, including EOS. Overlay actual greedy emissions and sample more densely around onset. This exposes where a decoding threshold really appears. **~1–2 minutes.**

### Learning problems — `master_15_4.py`

1. The introduction gives away the transition and the entire measured table appears before “Make a prediction first”. `54–60,1219–1263`.
2. Forced likelihood uses the original model's answer prefix. Greedy generation follows its own history. The summed likelihood is therefore an incomplete explanation of the observed threshold. `999–1004,1037–1045,1314–1318`.
3. Removing the early direction leaves update norm 5.574 versus random's 5.981. Match the norm reduction or angle and measure both readouts after intervention. `1485–1503,1524–1534`.
4. The quiz awards constant `d` 5.5/8 interval points. `1740–1746`.

**Correctness.** The text specifies 100 generated tokens while the default is 160 (`1086`; `part4_lora_phase_transitions/utils.py:175`). The advertised 24-block sweep evaluates 12 (`1984,1994`). Changing `utils.SIGNOFF` as instructed leaves the dataset function's already-bound default unchanged (`811,953,1541`).

## 15.5 — VLM LoRA · 7/10

The learner builds an intervention that can locate a repair, yet the signature emphasizes descriptive activation changes.

**Figure — moderate.** The scatter shows nearly successful repair at both sites, with very different language costs. The stronger finding is in the patch table: layer-11 language repair survives image overwrite at .97 recovery and falls to .01 with question overwrite.

**Best upgrade:** turn that position-by-layer patch sweep into the signature, displaying paired raw colour-margin changes, self-patches and accuracy. Retain the NLL scatter as a small secondary panel. **Essentially free** using existing results, under one minute for self-patches.

### Learning problems — `master_15_5.py`

1. Averaging per-example recovery ratios lets small denominators dominate. Blank-image donors score 1.18–1.90 for language repair on the same scale, contradicting the explanation that blanking necessarily hurts. `597–605,1754–1786,1796–1820`.
2. Equal training steps compare 5,376 versus 18,432 parameters. One norm-matched random draw cannot isolate how much of the +.550 NLL cost comes from direction. `1194–1198,1315–1317,1350–1354,1387–1389`.
3. Q3 claims to test serving both cameras but evaluates only shifted accuracy. Report the unshifted scores too. `2110–2112,2187–2191`.
4. The introduction supplies the headline answers, and the signature prediction is immediately followed by what learners should see. `47–54,1832–1837`.

**Correctness.** Half-swapped red and blue remain distinct, `(128,40,128)` and `(135,80,135)`. Green and purple also change under a full swap. The causal explanations are wrong (`776–782,961,2001,2120`; `chapter12…/part3_mini_vlm_from_scratch/utils.py:31–37`). An always-blue guesser achieves 386/2,118 = 18.2%, exceeding the claimed best blind accuracy of 16.7% (`699,932–954`). Language LoRA changes image-position residuals too, reaching .381 (`1544–1551,1837`).

---

# 16 — Shapley attribution

## 16.1 — Exact Shapley · 6/10

Mathematically accessible, but too many exercises certify answers already encoded in the supplied game.

**Figure — weak.** The signature juxtaposes three matching implementations and a deliberately linear overcount curve. The interesting feature is the memory's sign-changing marginal, −.8 to +1.9. Instead the right-hand panel uses the input, whose contribution is always positive.

**Best upgrade:** make the learner draw the memory's eight-context heatmap, explicitly showing which input/router combinations reverse its effect. Overlay the −.2 standalone effect, +.6 Shapley credit and +1.9 ablation effect. One component can now look harmful, useful or essential depending on the question. **CPU, seconds.**

### Learning problems — `master_16_1.py`

1. The opener gives the entire leave-one-out failure numerically. Preserve the conflicting memory effects and let learners discover the 8.6 versus 4.1 discrepancy. `50–53,1154–1179`.
2. The analytic split is implemented before the random-order intuition explaining why it works. Move the two-player example before the dividend oracle. `394–438,577–587`.
3. The signature prediction asks about results just measured and explained. `1256–1292,1303–1309`.
4. Hard Q5 is multiplication by −1 after the lesson has explicitly derived linear scaling. Q4 instead asks for an exact sampling-error interval without building a variance model. `1290–1292,1552–1591`.

**Correctness.** The statement that permutation error can only be exactly zero with all orderings is false (`1710`). I verified that six distinct orders — `3012, 3021, 3102, 1203, 2013, 2103` — reproduce `[1.9,.6,1.05,.55]` exactly to rounding. This would make an excellent exercise about balanced sampling. Also, there are four interaction dividends and four singleton dividends, rather than eight interaction terms (`56,367–378`).

## 16.2 — KernelSHAP and PartitionSHAP · 6/10

The lesson could teach two powerful distinctions, but its current implementation obscures both the computational saving and the change of attribution target.

**Figure — weak.** Paired sampling improves mean maximum error from .477 to .242 at budget 24. The grouping histogram has only two values because the planted game largely determines the outcome.

**Best upgrade:** show a learner-controlled interaction crossing a partition. For a unit three-way interaction, animate the credit changing from \((1/3,1/3,1/3)\) to \((1/4,1/4,1/2)\) as a group boundary moves. Put a split pair beside it, where nothing changes. This exposes the entire Owen-value mechanism visually. **CPU, seconds.**

### Learning problems — `master_16_2.py`

1. The purported budgeted estimator still enumerates and requires the entire table. Have learners pass a callable, cache evaluated masks and count actual calls. `265–274,449–458,605–608,706–710,771`.
2. The core repeatedly calls Owen values wrong. The important distinction between a different game and an inaccurate estimator waits until the Bonus. `54–56,935–939,1264–1267,1900`.
3. Sampling probability, complement pairing and regression weighting change together. A four-way comparison would identify what helps. The limitation appears only at `1898`. See `708–710,790–792,899`.
4. The introduction supplies the misaligned error and random-partition result before the prediction. `55–56,1215–1216`.

**Correctness.** Q2 explicitly calls budget 12 unseen, but the preceding table prints all three answers, .575, .733 and .994 (`887–901,1532–1543`). The claim that crossing a group boundary moves credit is false for symmetric pair interactions, as the lesson's own Q3 subsequently demonstrates (`938,1707–1713`).

## 16.3 — TreeSHAP, DeepSHAP and Expected Gradients · 8/10

The strongest methodological lesson of this chapter; its main discovery would benefit from a cleaner separation of the reasons explanations disagree.

**Figure — good.** `complete_but_different.png` shows completeness around \(10^{-14}\) alongside substantial credit errors. Mix 52 even changes the sign of fly-ash attribution, +1.79 versus −.37 MPa.

**Best upgrade:** centre the figure on a single learner-selected mix with a sign reversal. Show its actual intervention game, path-dependent tree credits, exact interventional credits, DeepSHAP and converged Expected Gradients, with signed residuals and completeness alongside. The learner can inspect where credit migrated. **~10–30 CPU seconds.**

### Learning problems — `master_16_3.py`

1. The signature compares a different game, an approximation rule and a finite Monte Carlo estimator as though their discrepancies were directly comparable. Include exact interventional TreeSHAP and quadrature on the nonlinear model in the main figure. `1012–1021,2109–2115,2139–2149,2706–2708`.
2. Similar replacement curves do not establish similar feature rankings. Distinct orders can produce the same aggregate movement. Measure top-two overlap or rank correlation directly. `2028–2031,2273–2291`.
3. The leading puzzles are answered in the opening. The later diagonal-versus-scatter prediction follows the actual error magnitudes. `55–62,2114`.
4. Shuffled-target networks can have large attributions. The text predicts small ones, then attributes their size to roughness and memorisation without measuring either directly. `1625,2111,2169–2171,2287`.

**Correctness.** The opener says the ReLU gradient is 2 on the second half of the path. It is 1. The attribution sample is 2 after multiplication by the input displacement, as correctly described later (`59,1687`). Finite-sample EG is also described as complete before the saved maximum residual of 17 MPa is explained (`2028,2168,2284`).

---

# 17 — Training dynamics

## 17.1 — Grokking and Checkpoint Archaeology · 8/10

The delayed generalisation experiment is genuinely exciting. Its mechanistic interpretation needs a substantially stronger negative control.

**Figure — good.** Restricted training loss crosses 1 at steps 1,600/1,600/3,400, far before held-out accuracy crosses .5 at 4,200/5,100/7,300. The temporal separation is compelling.

**Best upgrade:** build a checkpoint-by-frequency heatmap of signed Fourier coefficients, alongside the same measurement for a deliberately constructed lookup-table memoriser and shuffled labels. Overlay held-out accuracy and remove the selected frequencies. This makes the growth of particular modes visible and exposes projection artefacts. **~30–90 seconds** from saved checkpoints.

### Learning problems — `master_17_1.py`

1. **The projection itself can create the answer.** I constructed a pure lookup table with correct-class logit 10 on training rows and zeros elsewhere, using the lesson's split. Raw held-out accuracy was **.00884**. Applying the lesson's five-frequency projection produced **1.000** held-out accuracy. At artificial margin 250, restricted training CE also fell to .626. The projection mixes all input pairs and encodes the addition symmetry. Its success alone cannot identify a learned internal circuit. `1047–1049,1088–1101,1148–1159,1228–1232`.
2. Frequencies are selected retrospectively on the final embedding. Compare them with early-selected frequencies and matched random *legal* frequencies. `522,1007–1035,1178–1181`.
3. “Before accuracy moves” is stronger than the demonstrated threshold ordering. The test curve already creeps upwards well before .5. `52,861,1170,1232,1757`.
4. The introduction gives away every grokking time, then asks learners to sketch the times. `46–47,820`.

**Correctness.** Steps 4,800/5,800/8,000 are first crossings of **95%**, described in the introduction as 100% (`47,523–526,1218–1222`). Zero-decay final accuracy is .031 against chance .00885, contradicting “never leaves chance” (`895–901,1234`). The key-frequency overlap of three or four out of five at step 500 does not establish that frequency selection is already settled (`1628,1715–1722`).

---

# 18 — Intrinsic interpretability

## 18.1 — Concept Bottlenecks, Backpacks and IIT · 8/10

Three unusually strong experiments compete for attention, with the most visually distinctive one reduced to a small middle panel.

**Figure — good.** The joint bottleneck falls from .954 to .681 when given correct concepts. Sense 10 moves the pronoun gap by −4.32 at a collateral loss of only +.0136. IIT gives 1.000 interchange accuracy versus .097 for ordinary training.

The standalone `sense_scan.png` is a genuine **woah** figure. The combined signature weakens it.

**Best upgrade:** make the sense scan the centrepiece. Have learners predict the exceptional sense from its vocabulary, select it on a development prompt set, then display its effects across unseen prompts and matched occupations against the other 15 senses. **~15–60 seconds** of frozen-model inference.

### Learning problems — `master_18_1.py`

1. Leakage diagnosis needs a causal follow-up. The joint probe reaches .414 versus independent .369, a modest difference relative to the 20-point task gain. Round one probability at a time and inspect squares versus triangles with identical named concepts. `678–689,740–745`.
2. The sense with the largest effect is selected and evaluated on the same five prompts. Test transfer to held-out contexts before interpreting selectivity. `1261–1283,1328–1331`.
3. The ordinary network is tested on one arbitrary block. One unsuccessful block cannot establish that it has no block implementing the variable. `1661–1667,1705–1708,1722`.
4. The opener gives the 75% ceiling before explicitly asking the learner to work it out. The quiz awards constant `d` 8.5/10 interval points. `53,260–261,2066–2070`.

**Correctness.** The signature table hardcodes the no-token loss change to zero despite having computed `sense_other` (`1753–1763`). Its sense-scan axis describes one prompt while the plotted measurement averages five (`1234,1261–1264`; `part1_concept_bottlenecks_backpacks_iit/utils.py:300`). The statement that concepts are the only route only under certain training schemes confuses the architectural bottleneck with semantic fidelity (`356–365,1854`).

---

# 19 — Platonic Representation Hypothesis

## 19.1 — Measuring Convergence · 8/10

The strongest signature concept in the batch: independent noise can appear almost perfectly aligned, and one metric's agreement can coexist with another metric's disagreement.

**Figure — strong.** Plain CKA rises to .941 on independent noise while debiased CKA remains near zero. The redrawn-cluster world achieves CKA .971 with MST overlap .017. These are memorable counterexamples made from learner implementations.

**Best refinement:** plot one selected point's cosine neighbours and Euclidean neighbours before and after moving its cluster. This explains the differing scores visually, and directly addresses the incorrect interpretation below. **CPU, seconds.**

### Learning problems — `master_19_1.py`

1. Explain the distinction between cosine and Euclidean neighbourhoods before comparing mutual k-NN with MST. The transformations preserve different things under each metric. `418–430,1044–1051,1090–1099`.
2. The layer-count sweep changes the random world at each count. Reuse nested prefixes of one stack or draw repeated worlds per count to isolate search size. `955–965`.
3. The tree pictures all reuse X's projection, which makes changing layout itself invisible. Add the actual altered layouts or a highlighted cluster. `1218–1229`.
4. Q1 follows directly from the displayed \(d/(d+n)\) formula. Q4 asks for a mean already predicted to be zero. Constant `c` earns 7/10. `672,731,1346–1361,1419–1434,1487–1490`.

**Correctness.** The explanation of .710 neighbour overlap is demonstrably wrong (`1047,1204`). My replay found **zero cross-cluster cosine neighbours in either world**. All 2,966 lost links out of 10,240 changed within clusters. Translation changes angles measured from the origin while within-cluster Euclidean rankings remain intact. The lesson's own generator makes this an excellent metric-invariance example (`part1_measuring_convergence/utils.py:83–98`).

## 19.2 — Do Real Models Converge? · 6/10

The real-model ladder is worthwhile, but the lesson currently teaches unwarranted confidence in replication verdicts.

**Figure — moderate.** Calibrated mutual k-NN rises .039→.063. Calibrated CKA rises .170→.201 before falling to .188. The genuinely interesting result is that CLIP ranks first locally and last globally. The four aggregate curves do little to explain why.

**Best upgrade:** build a visual neighbourhood gallery for the same WIT examples under DINOv2, CLIP, trained Pythia and random Pythia. Show what makes neighbours agree — subject, caption length, document type or repeated wording — and let learners test a matched-length shuffle. **~1–3 minutes** using cached features.

### Learning problems — `master_19_2.py`

1. **The bootstrap keeps the chosen layers and neighbour graph fixed.** It resamples precomputed per-item scores whose neighbourhoods overlap. The permutation null calibrates search under independence, but does not supply confidence intervals for a newly sampled dataset and repeated layer selection. `974–975,1055–1063,1342–1347`.
2. C4 subtracts changes in metrics with different scales and geometries. A difference in raw increments is a weak definition of one metric retaining a trend better. `290–294,1334,1353–1354`.
3. An untrained 160M model already achieves .019 calibrated alignment. Investigate caption length, lexical overlap and image type before explaining the trained result as convergence. `1090–1134,1260–1261`.
4. Writing claim dictionaries and a checklist is lower-value work than implementing matched nuisance controls. The predictions are logged but hardly used to examine mistaken intuitions. `261–300,331–364,1406–1441`.
5. Constant `c` earns **9/10** interval points. Q1 is direct arithmetic and Q2 practically states the expected result. `1504–1552,1676–1680`.

**Correctness and statistics.**

- The registered rule promises a 95% bootstrap interval for each effect. C3 duplicates a point estimate, while C4 treats the entire CKA rise as known without uncertainty. Neither is the promised interval. `355–360,1332–1358`.
- C1's interval begins at .019, which is below .020. C4's upper endpoint is .013, yet it is called replicated because the helper accepts half the supplied effect. This differs from the initially described rule. `332–333,1382–1384`; `chapter10_capstone_research_sprint/exercises/research_tools.py:116–125`.
- DINOv2 has 12 retained layers. The search counts are 84 and 300, rather than 91 and 325 (`631,661,803`).
- The signature claims every panel contains a null band, but raw CKA explicitly receives `None` (`1225,1237`).

## 19.3 — PRH with JEPAs · 7/10

The finite-world derivation and independent-optimizer experiment have excellent teaching potential, undermined by the choice of the signature example.

**Figure — good, with a material selection issue.** The tied-world misalignment persists as the perturbation shrinks. The narrow-gap curve jumps from .006 to 1.224. The latter trajectory uses **seed 203, selected from seeds 0–1499 to match an earlier table**, according to `part3_prh_with_jepas/utils.py:19`.

My replay using the lesson's functions gave:

| Narrow-gap perturbation | Signature seed 203 | Mean, seeds 0–49 | 10th–90th percentiles |
|---|---:|---:|---:|
| .0001 | .0058 | .0339 | .0059–.0678 |
| .003 | 1.224 | .720 | .158–1.360 |

**Best upgrade:** replace each single-draw trajectory with the median and 10–90% band over the same 50 perturbation directions across all three worlds. Include a small diagram showing the selected eigenvector rotating within a nearly tied plane. This makes instability itself the visible discovery. **CPU, roughly 5–20 seconds.**

### Learning problems — `master_19_3.py`

1. The signature uses a deliberately selected perturbation without disclosing the selection to learners. The very wide spread is relegated to Q1. `868,997–1009,1601–1612`; `utils.py:19`.
2. The opening asserts agreement for identical positives before introducing the necessary eigengap assumption. The independent-observer experiment supplies the counterexample. `50–53,245–249,635–639`.
3. Calling lossy rendering a bigger break than a similarly sized nudge compares kernel distances .566 and .338 without matching perturbation magnitudes or directions. `1011–1017,1063`.
4. The shuffled-anchor control reaches .17 against a stated chance level near .033. Saying it transports nothing discards an interesting failure. `1336–1345,1360–1372`.
5. **All three interval answers are `c`.** Q4 explicitly says what doubles, then asks for the factor. `1514–1527,1580–1583`.

**Correctness.** The shuffled-anchor function promises different states but uses an unrestricted permutation (`part3_prh_with_jepas/utils.py:174–179`). I reproduced the ten runs: seven retained at least one correctly paired anchor, ten fixed points in total. The signature's blanket 3.5% measurement-to-bound statement also fails if the printed tied-world bounds are included: .7359 / 13.815 ≈ 5.33% (`1051,1060–1062`).

---

# Cross-lesson changes to the builder brief

## 1. Require a discovery before a dashboard

Every builder should specify the **single thing learners will see that they previously could not see**.

The best candidates already exist in these lessons:

- A predicted object following a swapped key.
- A model rerouting around a wall edited inside its residual stream.
- One outlier destroying neighbouring quantized weights.
- An exceptional Backpack sense separating cleanly from fifteen others.
- Independent noise scoring .94 alignment.
- A lookup-table memoriser acquiring apparent perfect generalisation through projection.

Make those the central figures. Put secondary metrics in supporting figures.

## 2. Audit predictions for actual information gain

The authoring standard requires the same-letter baseline to stay well below half (`AUTHORING.md:76`). I ran the current shared scorer against each written interval key.

| Lesson | Best constant answer | Interval points |
|---|---|---:|
| 19.3 | c | **100%** |
| 19.2 | c | **90%** |
| 18.1 | d | **85%** |
| 15.2 | c | 73% |
| 19.1 | c | 70% |
| 15.4 | d | 69% |
| 15.5 | c | 68% |
| 15.1 | c | 64% |
| 14.5 | c | 63% |
| 14.1 | c | 59% |
| 16.1 | c | 55% |
| 17.1 | c | 54% |
| 16.2 | a | 50% |
| 14.2 | b | 45% |
| 15.3 | d | 41% |
| 16.3 | a | 33% |

**13 of 16 quizzes fail even a generous below-half criterion.** Rebalance interval keys and require a manual spoiler check across the introduction, preceding results, hints and example answer formats. Check written reveals against the actual scorer too.

## 3. Make the decisive intervention the learner's exercise

Move storage bookkeeping, repeated validation wrappers and experiment orchestration into supplied helpers where they obscure the science. Have learners implement the thing that could falsify the lesson's explanation.

The clearest opportunities are maze token editing, matched-direction ablations, concept-probability interventions and controlled Fourier projection.

## 4. Require controls that isolate the proposed explanation

For each headline result, the builder should answer:

- What alternative mechanism produces the same observation?
- Does the control preserve the relevant nuisance quantities?
- What would a failed control look like?
- Did the measured control actually fail?

Examples include a memorising lookup table in 17.1, crossed names and markers in 15.2, and spectrum-preserving random adapters in 15.1.

## 5. Teach surprising failures at the point of discovery

The present lessons frequently put their most important qualifications in the Bonus or quiz. Move those affecting the main interpretation directly beside the result. In particular, distinguish descriptive geometry, predictive information, causal use and generalisation.

## 6. Spend the available compute on better evidence

Several notebooks finish in seconds or a few minutes. Use that headroom for meaningful counterfactuals, multiple seeds and matched experiments. The 19.3 multi-seed replacement is practically free. The 15.2 crossed-marker experiment needs no training. The 15.5 signature could improve dramatically by plotting results already computed.

**My priority order:** repair correctness first, then rebuild the signatures of **14.5, 17.1, 15.5, 14.2 and 18.1**. Those five have the clearest path to genuinely memorable ARENA-style discoveries.

---

**Review limits.** GitHub access failed, so Spec #39 and its plan tickets were skipped as requested. This review assesses saved executions and targeted CPU reproductions. I did not run fresh training kernels, the test suite or the preservation audit. No files were modified. The worktree remains clean at `2faf8358`.

