# ARENA Extended review — 12.1 to 13.3

**Overall verdict — 7/10.** The experiments are considerably stronger than the teaching surrounding them. Several lessons contain an original-ARENA-quality discovery, but reveal it prematurely, bury it among aggregate plots, or draw a stronger conclusion than the experiment establishes.

I would prioritize **12.6's measurement bugs, 13.2's experimental comparison, 13.1's attribution study, and 12.7's signature figure**.

| Lesson | Learning value | Signature figure |
|---|---:|---|
| 12.1 CLIP and SigLIP | 8 | Yes |
| 12.2 Typographic attacks | 8 | Yes |
| 12.3 Mini VLM | 8.5 | Yes, strongest discovery |
| 12.4 Visual token flow | 7 | Almost |
| 12.5 Object hallucination | 7 | Partially |
| 12.6 Multimodal sparse features | 7 | Yes, flawed follow-through |
| 12.7 DINO and SAM | 6 | No |
| 13.1 Diffusion attribution | 6 | No |
| 13.2 Denoising-time patching | 6.5 | No |
| 13.3 Concept directions and LoRA | 8 | Yes |

**Review basis.** Verified commit `2faf8358`, inspected all 127 media PNGs, matched all 123 inline solution figures byte-for-byte against media files, and examined executed outputs. Additional CPU checks reproduced several control-selection and tokenizer problems.

Each lesson heading links its learner page. `P` references that file by line number. `utils.py` and `tests.py` refer to the corresponding exercise directory. Compute estimates below are incremental, assuming cached models on one 24 GB GPU.

---

## [12.1 — CLIP and SigLIP from Scratch](chapter12_vlm_interpretability/instructions/pages/01_%5B12.1%5D_CLIP_and_SigLIP_from_Scratch.md)

**8/10.** Building the towers and watching retrieval emerge earns the payoff, but the closing experiment has a shortcut that undermines its central claim.

**Signature — yes.** `retrieval_heatmaps.png` has a clear diagonal and secondary stripes against flat controls. The more surprising discovery is `wrong_pairings.png` — simply reordering the columns restores retrieval from 0 to 0.783. Make learners discover and implement that permutation themselves. Report held-out rows separately. **Seconds, no retraining.** P:1801–1844,1858–1893.

**Ranked problems**

1. **The binding experiment can be solved without binding.** Caption order always matches left-to-right location. Matching first colour to left colour suffices without identifying either shape. Randomize noun-phrase order independently of position, keeping variants together across splits. P:3599–3616,3695–3700, `utils.py:85–93`.
2. The bias experiment changes initial scale from 10 to 14.3 simultaneously. Add bias 0 at scale 10 before attributing the 0.958 versus 0.183 difference to bias. P:1917–1927,1954–1957,1975–1979.
3. The permutation explanation claims zero unseen successes. The code only reports 94/120 overall. Compute the two strata explicitly. P:1862–1869,1900–1911.
4. Q4 calls run D “broken” before Q2's ranking is submitted. The quiz introduction also supplies the relevant collapse loss. P:3741–3743,3822,3842–3848.

**Correctness bugs**

- A whole row cannot shift freely in symmetric CLIP. It changes the column loss. P:295–302,3963–3965,4007.
- An exactly constant matrix yields 1/120 in both directions under `argmax`, contradicting the reported 0.000/0.017 and exact-collapse explanation. P:1535–1538,1794,1834–1835.
- The 98.3% is individual comparisons. Both images succeed on 96.7% of pairs. P:3430,3663,3690.
- The hard-negative formula needs \(u_i\cdot v_j^{neg}\) for an \(N\times2N\) matrix. P:4131–4137.

## [12.2 — CLIP Features, SAEs and Typographic Attacks](chapter12_vlm_interpretability/instructions/pages/02_%5B12.2%5D_CLIP_Features_SAEs_and_Typographic_Attacks.md)

**8/10.** Learners discover a compelling dissociation between suppressing attacks and preserving reading, but never establish whether they restored recognition.

**Signature — yes.** `tradeoff.png` shows 50 feature removals reducing attack success from 0.760 to 0.130 while preserving 0.950 reading accuracy. Ten head removals reduce both to 0.025 and 0.387. Add a transition diagram showing where the original 152 successful attacks go — correct object, another wrong class, or still the written word. **Under one minute.** P:1597–1615.

**Ranked problems**

1. The sweep omits true-class accuracy on attacked images. Suppressing “pizza” can leave another incorrect answer winning. Also measure text-only margins beneath the saturated accuracy metric. P:1573–1578,1637–1641.
2. Every word is compared against the blank card sized for `refrigerator`. Word lengths change the covered patches. Use each word's matched blank and a non-letter stroke control before calling feature 407 a letter detector. P:1074–1086,1124–1126,1169,1258–1263.
3. Random live features need only have fired once. Match removed activation magnitude and layer-match random heads. P:897–901,1579–1586,1684–1687.
4. Answering `c` throughout earns 10/13 interval points. Q3 also largely tests whether learners repeat CLIP's ordering. P:1771–1782,1857–1861.

**Correctness bugs**

- The claimed 120 non-COCO training words number 109 and include `bottle`. Seed-0 replay found it on 17 training cards and three evaluation targets. P:573–576, `utils.py:143–151,183–211`.
- Head 8.4 is one block after the SAE readout. P:1401, `utils.py:296–300`.
- Q4 reverses the seed-1 and seed-2 counts. P:1902,1990.

## [12.3 — Build a Mini VLM on SigLIP and GPT-2](chapter12_vlm_interpretability/instructions/pages/03_%5B12.3%5D_Build_a_Mini_VLM_on_SigLIP_and_GPT-2.md)

**8.5/10.** This comes closest to original ARENA because learners train a model and then discover where their own model processes its answer.

**Signature — yes.** Object recovery stays around 0.94 against 0.01 background, then falls to 0.19 as answer-position recovery reaches 0.78. Qwen ends at 0.00/0.99. Lead with `patching_token_maps.png`, have learners predict when the spatial hotspot fades, then reveal `signature_recovery.png`. **No additional GPU cost.** P:3125–3132,3159–3187,4013–4026.

**Ranked problems**

1. **Contaminated background control.** Occupancy requires 20% coverage despite promising untouched patches. Replaying the masks found 49/428 sampled background tokens touching a shape, including 23 touching the target. Exclude any overlap and analyze edges separately. P:2170–2176,2188–2191,2235–2245,3079, `utils.py:121–129`.
2. Qwen actually generates `' orange'`, yet the exercise asserts no leading space and scores bare colour tokens. Compare both spellings and their combined probability. P:3611,3629,3668–3669,3942.
3. Q3 gives its exact answer twice as example syntax. P:4165,4199,4222.
4. Shape-patch recovery collapsing from 0.80 to 0.15 establishes lost sufficiency. It doesn't locate where the information went. Patch question and answer positions separately and together. P:4271–4276.
5. Four-object failure is an excellent surprise wasted on an incorrect explanation about a fixed output vocabulary. GPT-2 can emit `four`. The result is 0/500 observed successes. P:4245–4249,4282,4297–4299.

**Correctness bugs**

- Skipping the optional reproduction cell leaves `count_ids` undefined in the quiz key. P:4297,4353–4354.
- Removing the question costs most on count, 0.555, versus 0.531 on colour. P:1894–1895.
- The claimed 0.161 image-blind ceiling is a training-majority estimate. The blank-image result reaches 0.186. P:23–24,400–402,467,1601.

## [12.4 — Visual Token Flow in Real VLMs](chapter12_vlm_interpretability/instructions/pages/04_%5B12.4%5D_Visual_Token_Flow_in_Real_VLMs.md)

**7/10.** The crossover is interesting, but the introduction gives it away and the interpretation treats isolated patch recovery as proof of routing.

**Signature — almost.** `signature.png` overlays 14 traces mixing accuracy and recovery. **Replace it with paired position-by-layer heatmaps for colour and location questions.** The executed quiz already contains the surprise. At layer 24, question-position recovery is 0.762 for location versus 0.00 for colour. At layer 27, last-position recovery is 0.623 versus 0.02. This is a much stronger conceptual reversal. **Approximately 2–4 extra minutes**, around 16–18 minutes total. P:1173–1178,1934–1947,2229.

**Ranked problems**

1. Near-zero question recovery cannot establish a direct image-to-answer route. Knock out image-to-last and image-to-other-text edges separately and jointly. P:1193–1202,1216–1220.
2. Batch-minimum subsampling silently drops qualifying target cells. All 25 square targets lose 4/16 Qwen cells and 24/128 LLaVA cells. Surviving accuracy cannot be assigned to partially covered edges. P:728–744,1023–1025.
3. The opener gives the crossover layer, both recoveries and the proposed explanation before the prediction. P:25–29,1142–1145.
4. All `d` earns 9/11 interval points. Q1's “below 8” answer is unreachable because the sweep starts at 8. P:1918–1930,2053–2058,2147.

**Correctness bugs**

- `readers.png` directly contradicts the interpretation. At layer 35 the logit lens reaches approximately 0.63 versus contextual 0.43. Layer 32 is neither its best layer nor the contextual lens universally highest. P:1635,1652–1656,1680.
- `clean_margin > corrupt_margin` admits negative clean margins, contrary to the stated filter. P:1063–1064,1120–1122.
- Q4's displayed call computes a mean of 1.189. The key separately computes median 0.906. P:1130,1983–1985,2166–2178,2234.

## [12.5 — Object Hallucination and Modality Arbitration](chapter12_vlm_interpretability/instructions/pages/05_%5B12.5%5D_Object_Hallucination_and_Modality_Arbitration.md)

**7/10.** Learners find heads that substantially change real VLM answers, but the causal diagnosis outruns the interventions.

**Signature — partially.** Selected versus random head ablation reaches 29.6% versus 84.4% hallucination while no-prior present accuracy stays at 98.4%. The middle panel largely flatlines. Replace it with a **per-photo signed-margin heatmap** across neutral, false history, selected and random ablations. Show individual rescues and persistent failures, including the opening example. Retain margins before thresholding. **No additional model passes.** P:1847–1863,1895–1904,1956–1958.

**Ranked problems**

1. “Decoding loses nothing” is unsupported. The lens checks only indices 12–30. Even the no-prior group's mean changes from +0.8 at 28 to −3.9 at output. Measure late reversals individually. P:1621–1625,1666–1667,1696–1712,1918.
2. “Image tokens no longer matter” after layer 15 conflicts with substantial knockout effects at layers 15–23. Make learners explain why inserting a donor can fail while removing existing evidence still hurts. P:1070–1072,1287–1291.
3. History versus caption changes speaker, wording, list context and turn count simultaneously. Match these before attributing the difference to the speaker. P:432–446,625–627.
4. Q3 claims transfer despite **174/250 identical photo–object pairs** between popular and co-occurring conditions, verified from the pinned annotations. Analyze the changed 76 separately. P:288–292,2056–2070,2181–2184.
5. The actual head intervention is supplied in `utils.py:302–314`. Give learners the mean-replacement implementation.

**Correctness bugs**

- Test AUROC selects probe layer 36. Select on validation. The 77.9% probe result covers 172 of 187 hallucinations. P:885,934,1875–1880,1903,1916–1917.
- VCD on grouped margins is mathematically different from contrasting token logits before logsumexp. P:335–340,372–373,1724–1728,1797–1800.
- Ten of 37 donor masks have fewer cells than their supposedly matched controls. Translate the actual selected cells. P:1151–1154,1193–1215,1234–1238, `utils.py:531–542`.

## [12.6 — Multimodal SAEs, Transcoders and Crosscoders](chapter12_vlm_interpretability/instructions/pages/06_%5B12.6%5D_Multimodal_SAEs_Transcoders_and_Crosscoders.md)

**7/10.** The elephant feature is genuinely memorable. The naming experiment that should complete the story has serious measurement errors.

**Signature — yes.** Feature 3312 traces an elephant and peaks on its name. Yet the strongest feature for the word itself activates on unrelated photos. Put both features side by side on identical held-out images and have learners implement their selection. **Seconds using existing activations.** P:1129–1133,1148–1185,1717–1735.

**Ranked problems**

1. **Broken answer metric.** The vocabulary filter checks space-prefixed tokens, while the margin uses unspaced first tokens. Verified collisions from the pinned tokenizer include `car/carrot`, `bicycle/bottle/bowl`, and `toilet/toaster`. Seven labels cannot achieve positive margin, affecting **20/198 photos**. Score complete, disjoint answers. P:331,1569–1578.
2. **Unmatched control sizes.** Background sampling runs short for 71/198 photos. The aggregate comparison edits 41,238 background versus 58,048 object cells before doubling views. Subsample both sides equally. P:1550–1557,1597–1602.
3. Attribution selects features with large answer gradients. Its 7% overlap counts features shared with *any* word. Test ablation of the actual object's cross-modal features against equally active wrong-concept features. P:1604–1614,1634,1659–1672,2118.
4. Training, feature selection and best-photo selection reuse photos. The 60-patch threshold can admit an entire concept from one photo. Hold out photos within concepts and display typical activations. P:688–701,1007–1009,1148–1164.
5. Q3 literally supplies the answer. It also compares different evaluation rows despite claiming identical tokens. Q4 changes training and evaluation populations together. P:1820–1842,1883,1908,1949–1953,1995–2018.

**Additional correctness bugs**

- Positive margin requires beating the summed alternatives. The reported 66% accuracy and 9% answer flips are majority-threshold statistics. P:1572–1578,1636–1640,1652–1667.
- A pooled variance denominator cannot guarantee equal weighting between streams. P:1259–1261,1283–1285.
- `free_memory()` references undefined `outs`. `utils.py:38–50,308–310`.
- Setup recommends 8 GB despite the executed peak reaching 14.2 GB. P:29.

## [12.7 — Dense Vision Features, DINO and SAM](chapter12_vlm_interpretability/instructions/pages/07_%5B12.7%5D_Dense_Vision_Features_DINO_and_SAM.md)

**6/10.** The manipulations are promising, but the signature recaps familiar measurements and the strongest interpretation relies on an unpaired comparison.

**Signature — no.** `signature.png` gives coarse PCA maps, familiar bars and tiny outlier markers. Replace it with **“Can this patch of sky identify the airplane?”** Show an outlier and adjacent ordinary background patch, magnified input crops, their predicted classes, then paired probe accuracy against shuffled labels and registers. The existing 0.768 versus 0.432 makes this worth testing. **Under one additional minute**, roughly five minutes total. P:1195–1224.

**Ranked problems**

1. “Ordinary token next to it” is false. Ordinary tokens are sampled independently across photos. Outliers even predict local colour better, R² 0.179 versus 0.084. Pair observations before interpreting them as scratch space. P:19–23,1063–1072,1140–1144,1168–1177.
2. One translated SAM background control cannot establish that surrounding cells are unnecessary. Q4 compares donor IoU 0.217 on 55 photos against clean and blurred results on 200. Score identical rows. P:1469–1493,1707–1709,1751–1753,1775.
3. The opener gives 79/41/36 before the correspondence prediction. Earlier plots also answer the signature prediction. P:25–27,746,793–812,1049,1222.
4. Figure-ground centroids are fitted and evaluated on the same labelled patches. A 0.5 random guess is an inadequate null for that procedure. Refit after permuting masks. P:406–414,466–470.
5. The opener promises matching dog-head colours across photographs. The actual PCA gallery contains no dogs. `dog_matches.png` shows buses. P:14–17,374–384,857–894.

**Correctness bugs**

- The 20 test buses cover 37.83% on average, while the code reports the all-photo 29.13%. Landing on another bus gives an **upper** bound on same-part matching. P:874–886,910–912.
- Random placement finds 55 feasible SAM controls. Exhaustive translation finds 71/200. P:1430–1447,1469.
- The warp equation uses uncentred coordinates where the code uses centred coordinates. P:504–509,565–572.

## [13.1 — Diffusion Models and Cross-Attention Attribution](chapter13_image_generation_interpretability/instructions/pages/01_%5B13.1%5D_Diffusion_Models_and_Cross-Attention_Attribution.md)

**6/10.** Learners build a working denoiser, then the attribution experiment obscures the choices that determine what its results mean.

**Signature — no.** `diffusion_signature.png` mixes IoU bars with fractional-area-change diamonds. The actual discovery is `sd_try_it.png` — **“green cube” lights up the yellow cone even though the green cube never appeared.** Have learners compare present and absent words' maps, shuffled controls and same-noise deletions across the 26 missing object slots. Retain existing generated images or rerender selectively. **Approximately one extra minute.** P:1381–1397,1609–1636,2040.

**Ranked problems**

1. The deletion metric measures net colour area. Moving every red pixel elsewhere scores zero. The claim that the word acts *there* is unsupported. Measure spatial overlap between the predicted map and the actual edit. P:1489–1517,1645.
2. The toy's “exact object masks” are RGB-distance proxies on generated images, retaining 158/200. Calibrate attention on forward-noised scenes with genuine known masks. P:1015–1016,1039–1045,1611,1828, `utils.py:68–79`.
3. **Predicting no change earns 13/13 interval points.** Copy the stated baselines into every interval question. The opener also answers the function-word forecast. P:17–18,1313,1687–1689,1703–1775,1812–1816.
4. Overlapping marginal confidence intervals cannot settle the paired 0.524 versus 0.435 comparison. Bootstrap paired differences by prompt, retaining both seeds and slots. P:1335–1337, `utils.py:490–505`.

**Correctness bugs**

- IoU includes 54 cases and deletion includes 55 because eligibility is checked at different resolutions. P:1335,1566, `utils.py:409,421–429,457–465`.
- The function-word map aggregates all occurrences of “a”, while deletion removes only the first. P:1177,1425,1466.
- The specified three-key schedule passes its test but later requires `T`. P:181,333,655, `tests.py:29–41`.
- The 50-step grid is linear despite the explanation claiming most calls occur at low noise. P:725,785.
- Fourteen duplicate solution dropdowns contain literal `SOLUTION`. Example P:201–219.

## [13.2 — Denoising-Time Causal Patching](chapter13_image_generation_interpretability/instructions/pages/02_%5B13.2%5D_Denoising-Time_Causal_Patching.md)

**6.5/10.** There is an excellent lesson about misleading causal recovery hidden inside a comparison of fundamentally different interventions.

**Signature — no.** `when_is_it_decided.png` is crowded and visually reverses time between the toys and Stable Diffusion. **Promote the failure in the Bonus.** A random patch reaches **1.03 CLIP recovery while pixel recovery is −0.21**. Show donor, recipient, genuine patch and random patch beside their scores. Have learners explain how destroying evidence can resemble transferring it. The saved outputs establish the discrepancy. **Under one minute** to reproduce selected images. P:1081–1130,1823–1838.

**Ranked problems**

1. **The toy and SD latent interventions differ.** The toy hooks the denoiser's input but retains the recipient's `x` in the DDIM update. SD overwrites the actual evolving state. Implement both interventions in both models before comparing decision times. P:340–356,982–995,1198–1199, `utils.py:183–188,232–236`.
2. The opener supplies both headline answers. The mid-block prediction comes after its curve and explanation. P:15–20,508–509,1049–1050,1124–1138.
3. The planted channel control recovers 0.705 with four random channels versus 0.813 with the planted four. Report overlap and the distribution over channel subsets before concluding localization. P:548–571,609–611.
4. The real-model play cell displays only donor and recipient. The learner cannot see the actual intervention despite the striking 0.02 CLIP versus 0.83 pixel disagreement. P:1170–1191.
5. The random patch preserves donor channel statistics, potentially carrying colour information. Calling it pure damage is premature. Add recipient-statistic noise and a shuffled donor. P:817–823,1127–1129.

**Correctness bugs**

- The table averages latent steps 2–19 against control steps 3,5,…,19 under the same heading. The reported differences are unpaired across time. P:1059–1060,1093–1098,1129.
- Q2 claims recovery is measured inside the patched region. The scored CLIP margin uses the whole image. P:1533, `utils.py:478–485`.
- Both latent-patch exercise definitions are commented out, leaving failing test calls. P:793–802.
- The trajectory documentation promises call-entry latents, but patching occurs after storing the state. Resumed trajectories also retain the full timestep list. P:924–928,975–996.

## [13.3 — Concept Directions and Diffusion LoRA](chapter13_image_generation_interpretability/instructions/pages/03_%5B13.3%5D_Concept_Directions_and_Diffusion_LoRA.md)

**8/10.** The winter slider and its near-complete recovery from one singular direction per layer are convincing, visually memorable experiments.

**Signature — yes.** `dials_signature.png` produces a real visual transformation, particularly the house and church. The full slider gives a +12.87 margin effect and rank one gives +13.07. Show full, rank-one, remaining-rank and random **images** side by side for the same seed. Currently learners see only the full slider's pictures. **Under 30 seconds** using existing generation calls. P:1075–1090,1095–1179.

**Ranked problems**

1. The colour mask is the difference between two independently generated same-seed scenes. `hspace_colour.png` visibly changes barn geometry and composition. This cannot identify object versus background reliably. Overlay masks and evaluate against independent segmentation. P:170–172,277–288,434–448,496–516.
2. The h-space failure doesn't establish that cross-attention decides colour. Test the corresponding intervention directly or narrow the conclusion. P:512–524.
3. The “rank one” conclusion rests on a mean CLIP margin across six pictures. Show per-image agreement, scene preservation and the rank-one residual difference. P:775–790,1075–1090,1185–1187.
4. Dog erasure is evaluated through forced choice among four labels. Three of twelve dogs remain classified as dogs. Introduce this as suppression and make the unseen synonym challenge part of the core. P:1207–1213,1270–1277,1335–1349,1803–1806.
5. Q3's example `C < B = A` is exactly the keyed ranking `C < A = B`. P:1489,1544,1565.

**Correctness bugs**

- Editing both guidance branches equally does **not** cancel the edit. For \(u+s(c-u)\), equal output shifts of \(\delta\) leave a net shift of \(\delta\). Intermediate edits need not even produce equal output shifts. P:302.
- The shuffled-label direction is claimed to be norm matched but receives no normalization. P:408,426–430.
- Five exercise cells have commented-out definitions followed by active test calls. P:205–213,262–270,339–357,698–704,925–933.

---

# Cross-lesson changes to the builder brief

## 1. Make the signature a discovery

Original 1.2 asks learners to inspect attention patterns, identify candidate heads, derive the diagonal offset and implement a detector. The visible phenomenon motivates the quantitative method.

**Require that sequence.** Observe something unexpected, predict its mechanism, implement a measurement, then attempt to falsify it. A final dashboard assembling previously explained plots rarely achieves the same effect.

Reference `master_1_2.py:1231–1233,1363,1405–1485`.

## 2. Repair the quizzes systematically

I ran the current scorer's same-letter baseline against every written key.

| Lesson | Best constant answer | Interval points |
|---|---|---:|
| 12.1 | d | 6/12 |
| 12.2 | c | 10/13 |
| 12.3 | b | 8.5/15 |
| 12.4 | d | 9/11 |
| 12.5 | e | 8/13 |
| 12.6 | c | 6/13 |
| 12.7 | d | **12/13** |
| 13.1 | c | 10/13 |
| 13.2 | c | 7/11 |
| 13.3 | c | 5.5/11 |

**Nine of ten reach at least half**, despite `AUTHORING.md:76` requiring well under half.

Add three checks to the brief:

- Score constant letters and the strategy “predict the unchanged baseline.”
- Reject ranking examples equivalent to the answer.
- Check predictions against everything revealed earlier, including later questions visible before submission.

## 3. Require controls that isolate the claim

Specify the exact intervention, population, tokenization, mask, denominator and comparison unit before building the plot. Test identical sample membership and intervention sizes programmatically.

The recurring failures are especially consequential in 12.3–12.7 and 13.2.

## 4. Teach the limits of causal measurements at first use

Require a worked counterexample for each central interpretation.

- Failed patching can coexist with necessary information.
- Decodability can coexist with irrelevance to behavior.
- Removing the wrong answer can leave the correct answer unchanged.
- A recovered contrastive margin can reflect destruction of recipient evidence.

These deserve core exercises. Several of the best discoveries are currently confined to Bonus sections.

## 5. Spend the available compute on stronger experiments

The saved notebook execution spans range from **4m14s to 20m55s**. Every lesson has room beneath the 30-minute budget. Use that room for matched interventions, more independent examples, paired controls and visual counterexamples. Increasing model size alone would address few of the problems above.

---

**Verification completed:** 53 focused quiz scorer/layout tests passed. Preservation audit passed all 500 upstream files. Worktree remains clean.

**Limitations:** Read-only review, no fresh GPU kernels or training reruns. Proposed improvements and runtimes are estimates. GitHub issue access failed, so I used the local authoring standard and syllabus instead of independently checking Spec #39 and its plan tickets.