**Ranking: 13.6 (8/10) > 13.5 (7/10) > 13.4 (5/10).** None yet reaches the original 1.2 bar. The biggest missed opportunity is that 13.6 already contains something remarkably close to an induction-head stripe, and teaches an incomplete interpretation of it.

I reviewed commit `2faf8358`, all three masters, generated pages, exercise scaffolds, executed solutions and all 28 PNGs. Every PNG matched its saved notebook output byte-for-byte.

File references below use `master_13_N.py` in `infrastructure/chapters/chapter13_image_generation_interpretability/`, and `utils.py`, `tests.py` and notebooks in the corresponding exercise directory.

## 13.4 — Sparse Autoencoders for Diffusion Models

**5/10.** The learner builds a substantial interpretability pipeline, but its central experiment mostly demonstrates image destruction, and three generated exercise scaffolds are broken.

### Signature figure — [One feature, one change](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/one_feature_one_change.png)

**No genuine woah.** At ×20, feature 4990 produces a masonry facade. The other five examples remain streets without recognizable bicycles, trains, horses, houses or cats being introduced. At ×40, several become abstract textures. The [feature gallery](chapter13_image_generation_interpretability/exercises/part4_diffusion_saes/media/feature_gallery.png) is more compelling.

**Best change:** Make spatial steering the signature. Have learners switch the masonry feature on in the left half of a street, then move the mask to the right, keeping the noise fixed. Show untouched generation, both masks, norm-matched unrelated directions and global overdose. Measure change inside and outside the mask. The existing hook already supports positions, and masonry already produces a visible effect. Whether that effect follows the mask is an excellent experimental question.

**Compute estimate:** 64–160 additional generations, roughly 1–2 minutes at the recorded throughput. Existing run took 11m53s and peaked at 14.1 GiB.

### Learning problems, in priority order

1. **The margin rewards destruction.** The ×20 result of +3.0 versus +0.7 is dominated by the castle feature (+10.48). Losing resemblance to a street increases the margin even without gaining resemblance to the target. Show both absolute similarities and teach that failure mode before the experiment. `master_13_4.py:1222–1265,1276–1282,1338–1345`.
2. **The controls are mismatched.** Random features have ≥3,000 firings and their own activation scales. Equal multiples need not produce equal perturbation norms. Reconstruction-only discards the residual, whereas steering preserves it. The untouched image is the appropriate no-edit baseline. `master_13_4.py:959,1070–1074,1214,1235–1248`.
3. **The gallery overstates interpretability.** Purity measures prompt-label concentration across mostly training images. The bicycle feature often finds baskets, the horse feature finds fences. Add new images and a shuffled-label null. `master_13_4.py:881–916,943–948`.
4. **The attribute intervention is framed as successful rebalancing.** The strongest doctor correlation equals the shuffled maximum (0.96). Switching ten features on produces 0.49 versus random 0.54, with substantial image damage. Ranking and evaluation reuse the same 64 seeds. Make this a lesson about failed feature discovery. `master_13_4.py:1647–1657,1705–1725,1783–1792,1818`.
5. **Weak quiz discrimination.** Always answering `d` earns 6.5/11 interval points. Q2 changes both the training set and the population used to count dead features. Its explanation also claims an untested effect of halving training steps. `master_13_4.py:2039–2040,2107–2113`; solutions notebook `:2429`.

### Correctness bugs

- **Learner blocker.** `TopKSAE`, the three reconstruction metrics and both zero-shot scoring functions remain entirely commented out in the exercise notebook. Their tests call undefined names. Verified by parsing the generated cells. Exercise notebook `:487–512,591–604,1444–1452`; master `:508–534,608–622,1427–1436`.
- The opener says **all eight** examples agree for 68% of features. The threshold actually requires **six of eight**. Moreover, 30 firing positions can belong to one image. A synthetic probe returned seven zero-activation examples in the top eight. `master_13_4.py:52,864–868,893–903`.
- The audit says 48 images per prompt and ten age labels. Code uses 64 and eight. Mean CLIP scores 0.08/0.93 become reported image shares of 8%/93%, although thresholded shares are 2%/100%. `master_13_4.py:1516–1529,1559,1613–1614,1798`.
- On-clamping writes **one group-average activation** into every selected feature, despite describing per-feature ×20 scaling. `master_13_4.py:1682,1720–1721`.
- The same 40 validation images select the block and supply final reported held-out EV. Reserve an independent evaluation set. `master_13_4.py:695–713,739–749`.

## 13.5 — Diffusion Transformers and ConceptAttention

**7/10.** Building a DiT and transferring the learner's readout to a pretrained model is substantial, but the most interesting visual capability is relegated to an uncontrolled demonstration.

### Signature figure — [Model comparison](chapter13_image_generation_interpretability/exercises/part5_dit_concept_attention/media/signature.png)

**No.** Two bar charts are the payoff. The tiny model's failure is interesting — correct concept 0.122, swapped concept 0.379, prompt attention 0.728. The pretrained difference is modest, 0.493 versus 0.436.

The [dog, grass and sky maps](chapter13_image_generation_interpretability/exercises/part5_dit_concept_attention/media/try_it.png) are considerably closer to the desired experience.

**Best change:** Promote the existing two-object generations into a learner-built localization experiment. On a cat-and-apple image, plot a shared-scale signed `cat − apple` heatmap alongside prompt attention and key-space maps. Supply separate object outlines. Score whether each concept ranks its own object's patches above the other's, averaging both directions. A generic foreground map scores 0.5 by construction. Ask learners to predict where the sign changes.

This directly tests whether the model distinguishes *which* object is where. The existing dog/grass/sky example gives reason to expect spatial separation.

**Compute estimate:** Reuse Q2's 20 generations. No additional model training or generation required. Existing run took 7m50s and peaked at 8.1 GiB.

### Learning problems, in priority order

1. **The evaluation confuses foreground detection with concept identification.** Single objects on white backgrounds make generic foreground maps competitive. Q2's 0.587 union IoU is mathematically invariant to interchanging both object identities. `master_13_5.py:1464–1467,1665–1677,2226–2235`.
2. **The central intuition arrives as an assertion.** Why should attention-output dot products recover objects? Work through two patches giving equal attention to a prompt word but mixing different image values. Replace the five-minute `maps.mean(0)` exercise with this experiment. `master_13_5.py:868–878,1014–1035`.
3. **The pretrained comparison needs paired uncertainty.** Overlapping marginal intervals do not establish the uncertainty of the 0.057 difference. Bootstrap paired differences, accounting for repeated objects and seeds. The claimed 60% win rate is never computed in the displayed code. `master_13_5.py:1756–1803,1821–1823`.
4. **The opener answers the prediction.** It prints 0.49 versus 0.44, then asks which wins. Q5 also encourages a semantic conclusion from dog beating background on cat patches, without checking unrelated nouns or off-cat patches. `master_13_5.py:49–50,1646–1647,2174–2179`.
5. **The most useful experiment is under-controlled.** The dog, fur and shadow maps are independently autoscaled. A weak map can look as strong as a good one. Include an absent unrelated concept and shared scales. `master_13_5.py:1705–1708,1856–1889`.

### Correctness bugs

- **Incorrect computational explanation.** Text queries influence later image predictions through their updated text residuals and subsequent keys/values. The claim that text queries are never used to predict anything is false. The reason for the tiny model's failure remains unknown. `master_13_5.py:1428,1826,2332`; `utils.py:118–129,146–154`.
- Key-space scores use softmax **over concepts**, unlike ordinary attention over keys. The exposition conflates them. `master_13_5.py:876,1084–1099`.
- Q5 describes background as the complement of an object “by construction.” It is an ordinary embedded word. The quoted 0.24 is the aggregate cyclic-swap score across eight categories. `master_13_5.py:1582–1584,1673–1676,2178–2179`.
- Changing `TRY_PROMPT` to omit “dog” raises `ValueError` because `words=["dog"]` remains hardcoded. `master_13_5.py:1849,1861`; `utils.py:317–324,348`.
- I verified that correct attention outputs accompanied by deliberately uniform probabilities pass `test_scaled_attention`. That silently invalidates the prompt baseline. Test the actual probability values. `tests.py:58–64,153–174,248–252`.

## 13.6 — Autoregressive Image Tokens

**8/10.** The learner builds a complete image generator and performs a genuinely revealing intervention, with an even better mechanistic discovery hiding in the attention plot.

### Signature figure — [Edit one token, rewrite the future](chapter13_image_generation_interpretability/exercises/part6_autoregressive_image_tokens/media/image_token_signature.png)

**Yes, with qualifications.** Local decoding versus regeneration produces original-colour IoU of 0.869 versus 0.344 and 15 versus 78.4 changed pixels outside the edited tile. Exact no-op replay is an excellent control. The examples visibly demonstrate how one token changes later generation.

**Best change:** Show the same image with early and late edits, overlay changed token positions and pixel differences, and score blue coverage *inside the original object*. Keep a failure example. Select the donor on separate calibration images.

The existing edit study takes three seconds. This should add well under a minute to the saved eight-minute, 3.2 GiB run.

### Learning problems, in priority order

1. **The [seven-back attention peak](chapter13_image_generation_interpretability/exercises/part6_autoregressive_image_tokens/media/image_token_offset_attention.png) is the missed ARENA moment.** L3.H1 puts 0.59 attention seven slots back. With the class prefix, slot \(q\) predicts tile \(q\), while key \(q-7\) contains tile \(q-8\) — directly above the **predicted tile**. Draw the two-row alignment, exclude class and boundary cases, then have learners ablate these heads and measure next-token loss. `master_13_6.py:891,926–932,1138–1153,1216–1218`.
2. **Recolouring is overstated.** The reported 32.9% counts 20 blue pixels anywhere. Even the after-object edit scores 6%. Original-colour IoU conflates recolouring, deletion and movement. `master_13_6.py:1454–1466,1521–1527,1591`.
3. **The object-quality metric accepts visibly wrong pictures.** The [sample grid](chapter13_image_generation_interpretability/exercises/part6_autoregressive_image_tokens/media/image_token_samples.png) includes two red circles in one image. The 84% metric checks colour counts alone, allowing duplicate objects and wrong shapes. `utils.py:68–76`; `master_13_6.py:1081,1116–1117`.
4. **The gallery asks learners to predict a different experiment.** It promises frequency-ranked codes, then selects palette prototypes and maximum within-patch variation. Held-out non-use also cannot establish that a code never received a training gradient. `master_13_6.py:631,744–763`.
5. **Quiz leakage and oversized intervals.** The opener reveals 5/127 before that prediction. Q2 gives full credit to the unchanged 0.840 baseline. Q3 prints the correct ranking as its example. Q4's 0.08–0.50 interval contains every raster and column result. Always answering `c` earns 6/11. `master_13_6.py:51,592,1715,1728,1745,1778`; solutions notebook `:2191,2298–2301`.

### Correctness bugs

- The opener claims local decoding cannot change anything outside one patch. The convolutional decoder has up to **20×20** spatial support for an interior code. The saved output itself reports 15 changed pixels outside. `master_13_6.py:48–52,377–384`.
- Greedy decoding is described as producing the globally most probable image. It maximizes each next-token probability individually. `master_13_6.py:982–990,1082`.
- Inverse-CDF sampling promises the first cumulative probability strictly exceeding `u`, but implements `>=`. Verified with equal probabilities and `u=0.5`. `master_13_6.py:951,976–977`.
- The after-object control can edit the last object token itself when that token is 63. Verified synthetically. `master_13_6.py:1415–1416`.
- The signature claims three blue replacements. Sampling the rendered third regenerated tile with the lesson's HSV thresholds gives approximately nine blue pixels, below its own threshold of 20. `master_13_6.py:1466,1587`.
- Q3 claims every adjacent gap is ≥0.15. Seed 2 gives \(0.356-0.219=0.137\). `master_13_6.py:1843`.

## What to change in the builder brief

- **Design the discovery first.** Require an observable pattern, a learner-written detector, then an intervention capable of falsifying its interpretation. Original [1.2 does exactly this](chapter1_transformer_interp/instructions/pages/02_%5B1.2%5D_Intro_to_Mech_Interp.md#L1056) with induction patterns, scoring and ablation.
- **Require a concrete counterexample before every signature metric.** A collapsing CLIP margin, swapped segmentation labels, or recolouring with unchanged geometry would have exposed all three central measurement problems.
- **Test the learner experience independently.** Parse generated exercise cells for executable stubs and test references. Deliberately feed plausible incorrect implementations to the tests.
- **Audit predictions for information content.** Reject leaked answers, examples containing the key, intervals accepting unchanged baselines when predicting a change, and same-letter strategies exceeding the authoring threshold.
- **Spend the compute budget.** All three saved runs finish in 8–12 minutes. Use the remaining allowance for more discriminating interventions, independent evaluation images and better controls before adding further exercises.

**Verification:** Eleven focused CPU tests passed on extracted solution functions. Additional synthetic probes reproduced the defects identified above. Preservation audit passed all 500 upstream files. No files changed. I inspected saved executions rather than rerunning GPU notebooks. GitHub issue #14 was unavailable through the read-only network environment, so plan conformity remains unchecked.