# Astra 6.3 Ultra on 6.3, 2026-12-30, commit 11bfdd448

**6.5/10 — Rework.** The journey from a convincing dashboard to making `short` lose its S is genuinely exciting, but the central experiment cannot distinguish the two explanations it claims to separate.

## Must fix

1. **TEXT/TEST — `master_6_3.py:964–990,1238–1244,2460`. Word lookup survives the experiment.** I ran `compare_cuts` on a nearest-word lookup that retrieves a word and returns its initial. With `short=(1,5)`, `hat=(0,5)`, `sand=(1,0)` and the letter direction along x, deleting the letter piece retrieves `hat` (H), deleting the rest retrieves `sand` (S), and all three controls preserve `short`. Exactly the advertised pattern, without directly reading a letter. The claim that the rest encodes identity is itself an open question in the Bonus. Make this counterexample an exercise. Conclude that spelling is sensitive to the projected component, consistent with absorption. Bring the copy experiment forward if retaining the stronger interpretation.

2. **CODE — `master_6_3.py:287–304,500,1609–1618,1716–1734`. Splitting alone manufactures the coverage trend.** I constructed perfect detectors covering 100 positives, 80 with one latent and the 20 commonest with five perfectly precise four-word latents. Each additional latent gains only 0.024 F1. The lesson returns **0% coverage in the commonest fifth, 100% elsewhere**, perfect precision and zero control coverage. Lowering `min_gain` to 0.01 recovers everything. This is the missing feature-splitting demonstration. Include it, sweep the threshold across widths, and distinguish detector failure from absorption. A perfect union scores 100%/0% own/other, an independent random detector firing at rate *r* scores *r/r* in expectation.

3. **CODE — `master_6_3.py:873,1204–1210,1238–1241`.** Similar aggregate error rates cannot establish that the short piece caused *all* the whole-deletion damage. The affected words could be disjoint. Retain per-word predictions and report overlap, new failures and recoveries against clean B. Shuffle projection sizes within each letter to test whether identifying the particular winner adds anything beyond pushing along the answer direction.

4. **TEXT/TEST — `master_6_3.py:529,1552–1558,1732–1734`.** Earlier layers can already transmit word information to subsequent positions. Also, with fixed K and perfect reconstruction, multiplying every saving by the same positive penalty leaves the optimal allocation unchanged. Stronger penalties need an explicit competing cost to predict more holes. Correct both explanations.

5. **CODE — `master_6_3.py:1264–1269,1393–1403,1430–1435,1982–1987`.** Failure uses full-vocabulary argmax while the reported replacement is forced into 26 letters. Count non-letter outcomes separately. `piece_length` is signed, so even −5 counts as shorter than 2. Use norms or label signed projections correctly. A small projection also doesn't establish zero contribution or word specificity.

6. **TEXT/TEST — `tests.py:162–183,207–223,275–319`.** Confirmed accepted wrong implementations include searching only the two strongest latents, zero-filling untried drops, making an extra discarded `ask`, learning coverage detectors on all words, retaining one latent, and returning an all-zero control. Add a weakest-active winner with all-negative drops, exact call counts, and asymmetric cross-letter activations with split detectors and a held-out distractor.

7. **CODE / TEXT — `master_6_3.py:1789–1796,1882–1894,2046–2057`.** Q1 literally repeats rest-only deletion. Try partial restoration. Specify equal weighting across letters, the highest-scoring *alternative* on B and Q5's three-percentage-point tie rule. Written keys fit the stated values comfortably. Best constant `d` earns 3/9 (33.3%), unchanged lesson predictions earn 0/12, and Q2 independently gives 0.901. Empirical edge stability remains unverified.

## Optional

`master_6_3.py:270–271,321,1578–1647` gives away silence, the union implementation and the predicted ordering. Let learners discover them. The proposed `short` cut beside population controls is the right signature figure.

**Checks:** Read R9, upstream 1.2 and its induction detector, walked the exercises before solutions, inspected the page and seven available PNGs. Ran CPU counterexamples, mutation probes, 73 focused tests with plotting imports stubbed, quiz checks and preservation audit (500 files passed). No edits, GPU or fresh-kernel run.