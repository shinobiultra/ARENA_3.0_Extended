# Astra 6.3 Ultra on 13.1, 2026-12-27, commit fd86cb27b

**7/10 — Rework.** The investigation has a genuine ARENA-style payoff, but two surprisingly easy baselines undermine the scientific teaching, and the learner-facing version is unfinished.

## Must fix, most serious first

1. **CODE — `master_13_1.py:1280–1299,3461–3477`, `utils.py:69–74`.** The sampler’s “solid shape” score requires only 20 matching pixels anywhere. I tested 24 images of independent uniform RGB noise (seed 7). **All 24 passed for all four colours simultaneously.** A perfect sampler scores 100%, a random single-colour sampler expects 25%, and meaningless static scored 100%. This also compromises Q1 and Q4. Require a connected component of the requested colour, compare against shuffled prompts and noise, and regenerate the affected results. Q1’s zero detections alone cannot establish that both shapes became grey or retained their requested geometry.

2. **CODE — `master_13_1.py:2391–2395,2464–2473,2965`.** The supposedly matched rival is drawn for only 62 of 108 drawn words. The remaining 46 compare a drawn word against a missing or unclear rival. An advantage of 0.402 on those 46 alone would explain the entire reported +0.171. Report the paired gap separately for the 31 pictures with both colours drawn. Random exchangeable maps expect zero gap. A perfect change map scores correlation 1, with gap `1 − rival correlation`.

3. **TEXT/TEST — `master_13_1.py:1683–1704,3319–3321,3558`.** A prompt-blind explanation survives both toy controls. On 1,000 fresh CPU scenes, averaging 3×3-smoothed RGB channel range over the four noisy inputs scored **0.791 IoU** against the coloured object, 0.0003 against grey and 0.111 against shuffled masks. Random uniform maps scored 0.068, perfect masks 1. After erasure, choosing the darker half scored **1,000/1,000**, versus the model’s 97% and chance 50%. Teach these shortcuts explicitly. The evidence establishes localization, not an expectation mechanism. Likewise, 79% paired brightness discrimination does not measure single-picture classification accuracy.

4. **TEXT/TEST — `master_13_1.py:2524–2532,3041–3045,3596`.** Mask correlation 0.471 beating attention’s 0.424 does not establish that attention adds nothing. Test their combination on held-out prompts or restrict the conclusion to standalone performance. Pearson correlation also cannot establish that missing-word deletions change pictures *less*. Measure absolute change or remove that assertion.

5. **TEXT/TEST — `tests.py:129–133,349–380,436–456,254–308,743–782`.** Confirmed accepted wrong implementations include shifting saved attention by one token (passes all three relevant tests), using clean scenes in the lie experiment, taking maximum over subtokens, ignoring classifier-free guidance despite doubling the batch, and counting unclear colours as drawn. Add an independent QK-softmax oracle, noise checks, overlapping subtokens, prompt-sensitive guidance and an unclear fixture. Wrong-seed controls and omitted DDIM correction were correctly rejected.

6. **CODE — `master_13_1.py:3167,3216,3532`.** Aggregate keys `a e b c d` are correct. Q3 seed zero scores −0.73, crossing the −0.70 edge. Move it to −0.80. Q5’s extreme seeds sit just 0.025 inside both edges. Widen `d` to 0.55–0.95. Constant `c` earns 4/16 (25%), unchanged baseline predictions 3/16, and transferring nearby lesson rates earns 9/16.

7. **TEXT/TEST — `master_13_1.py:1077–2943`, generated page `:818,1628–1632,1932–1939,2253–2264`.** Eight unfilled output boxes, `TRAIN_ANSWER`, `MAP_SENTENCE` and `MAP_PARAGRAPH` remain. The page reports 83% versus executed 81.5%, and 0.43 versus 0.424. Synchronize placeholder names, fill outputs and regenerate both notebooks and page.

## Optional

- `master_13_1.py:1904,1920,2044` asks learners to count missing-word hits before predicting them. Move the prediction earlier.
- `master_13_1.py:2264` returns 4×6 for an 8×12 image requesting 4×4. Pool each dimension separately.
- **Keep `sd_signature.png`.** The red token lighting up the green block communicates the central surprise within seconds.

**Checked:** upstream 1.2, R9 guide, all 14 exercises in order, all 16 figures and saved outputs. Ran 21 passing CPU reference checks, mutation probes, synthetic baselines and quiz scoring. No edits, GPU execution, fresh-kernel run or preservation audit.