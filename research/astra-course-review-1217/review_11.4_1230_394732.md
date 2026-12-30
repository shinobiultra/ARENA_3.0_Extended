# Astra 6.3 Ultra on 11.4, 2026-12-30, commit 394732bcb

**8/10 — Merge after the fixes below.** The two-knob experiment turns a surprising demonstration into a genuinely transferable lesson about measuring erasure, but several conclusions still outrun their controls.

The verdict figure is excellent. **74% → 0.3% → 47%** communicates the entire problem within seconds. Keep it.

## Must fix, in order

1. **TEXT — `master_11_4.py:1935–1943,1976`. Block 9 remains unresolved.** A constant logit of 10.41 on balanced labels gives exactly 50% accuracy and 5.205 loss, without reading anything. The observed loss cannot establish that the role survived. Say the reader failed to generalize and erasure remains undetermined. Also, LEACE's 18% side-task accuracy is worse than *every* random control (26–80%). Only ordinary-text KL looks comparable. Drop the attribution of most damage to magnitude. At block 6, retain the narrower comparison against random directions. The previous revision's shuffled-label LEACE controls scored 40–74%, demonstrating that unrelated fitted edits can cause substantial damage too.

2. **TEXT — `master_11_4.py:1502–1543,1975`. Blank cards don't establish letter reading.** I obtained **96.8%** on held-out first cards using a lookup from exact card dimensions alone, trained on the second photo set. That's a pixel-level shortcut. The actual blank experiment establishes that this particular ridge reader extracts little from blank-card embeddings. Moreover, its matched comparison is 19.0% versus 2.3%, whereas the headline uses four cards per photo. State that narrower conclusion. For stronger evidence, use identical rectangles for every word and repeat the headline comparison (**CODE**).

3. **TEXT — `master_11_4.py:60–62,816,1598,1973`. Keep the guarantee precise everywhere.** The explanation at 816 is good. Replace “unreadable” and “no linear reader beats a guess” with the fitted-data convex-loss guarantee against the best constant predictor. Zero weights follow for this regularized ridge fit. Perfect word identification scores 100%, uniform guessing 1.25%, and perfect object identification scores 0% on printed-word matching because the labels exclude each other. Thus 0.3% alone establishes very little. Correctly, the lesson treats the own-card result and delete-then-fill agreement as construction checks.

4. **TEST — `erasure_methods_tests.py:55–81,138–153,230–239,297–300`.** I reproduced four accepted wrong implementations:
   - Center on the evaluation batch. A singleton receives no edit. Test a held-out singleton.
   - Substitute orthogonal removal when width exceeds sample count. Padding the toy to five dimensions gives displacement 5 instead of 1. Test that case.
   - Return one cyclic-shift control with the other shift's scores. Recompute shares from the returned eraser and require agreement.
   - Replace every incorrect predicted word with `-1`. Compare individual answers against Ridge's argmax.

5. **CODE — `master_11_4.py:630–745,1381–1490`. Reach the surprise earlier.** The opener works, but the signature reversal arrives after seven exercises, roughly 100–135 advertised minutes. Give learners two individual CLIP verdicts to predict and reveal immediately after Exercise 2, saving aggregate rates for later. Exercise 3's new reader improves loss from .693 to .663 while accuracy stays 50%. Ask specifically about loss and fix the clipped 1.127 bar.

## Quiz

**Keys correct:** no, e, A=B=C, b, d. Best constant letter earns **3/9 = 33.3%**, passing. Q2 and Q4 fold ranges clear their edges. Q5 clears by .477 on one run.

**TEXT/TEST — `master_11_4.py:2026–2205`.** Conservative answers `no,e,A=B=C,b,e` earn **10/13**. Tighten Q2's intervals to distinguish 93.4% from essentially unedited performance, then recalibrate. Its reveal also overstates what matching total card counts establishes about repeated photographs.

**Optional:** `master_11_4.py:1407–1409` — the explanations can coexist, and additional training examples needn't improve every fitted reader.

**Checked:** scoped diff, upstream 1.2, R9, learner progression, executed outputs and seven figures. Ran 16 numerical/split checks, 47 existing wrong-solution cases, additional mutation and baseline probes, and focused quiz checks. No edits, model reruns or preservation audit.