# Astra 6.3 Ultra on 14.3, 2026-12-27, commit 7fb3a3bcd

**8/10 — Merge after the fixes below.** The investigation has a genuine payoff, especially the cost landscapes and the repaint, but a perfectly reasonable student solution overturns the headline comparison.

### Must fix

1. **CODE — Give the colour rule a fair chance.** `master_14_3.py:2384–2415,2545–2555,2590–2595,2812`

   I ran three pixel-only controllers on the same 120 problems.

   | Controller | Grey | Red |
   |---|---:|---:|
   | Supplied rule | 120/120 | 5/120 |
   | Red connected to base (8-connected) | — | 84/120 |
   | Blue and green geometry | 120/120 | 120/120 |
   | Learned planner (saved) | 86/120 | 84/120 |

   The third reconstructs the elbow as `green - LINK2 * normalize(green - blue)`, then reads the shoulder from the base. Both alternatives pass both student tests. The suggested connected-component repair also demonstrably fails to restore perfect performance.

   The reversal is fair **for the specified red-centroid rule**. The exercise never requires that particular estimator. Specify it for the first comparison, then challenge learners to beat the planner again without reading red. Add the stronger rule to `repainted_blob.png`. That second reversal is the best learning opportunity in the lesson.

2. **TEXT/TEST — A wrong controller passes and invalidates Q5.** `tests.py:511–541`. Dividing by 0.39 instead of 0.30 passes and changes Q5 from 40/120 to **120/120**. Clamping recovered elbow angles to the training-start range ±1.6 also passes. Add near-full unsaturated moves with tighter tolerances and legal elbow poses near ±2.0.

3. **TEXT/TEST — Q5’s derivation is approximate.** `master_14_3.py:3070,3196–3200,3347`. The stated success windows assume exact observations and no joint-limit clipping. Applied to the actual quiz offsets they predict 32 successes and misclassify 26 individual problems. The idealized uniform calculation, conditioning on the minimum offset, gives 32.7%, correctly suggesting **d**. Explain the approximation and remove the claim that every step must reduce error.

4. **TEXT/TEST — Separate ranking stability from mechanism.** `master_14_3.py:2606–2611,2781–2785,3184–3185`. The small-grey-blob experiment is excellent. A perfect additive floor gives unevenness 0, correlation 1 and retention 1. Independent rankings give expected correlation 0 and retention 0.0625. Observed 0.22, 0.96–0.97 and 0.81–0.83 support approximate stability on random candidates. They don't explain red-blob robustness or establish the large blob’s contribution to distance. Label those explanations hypotheses.

5. **TEXT/TEST — Correct the Bonus interpretation.** `master_14_3.py:3561–3565,3612–3613,3653–3665`. Maximum absolute sensitivity across motors discards motor identity and sign. A reversed or swapped motor can score perfectly. Replace “ceiling” with the physical reference assuming accurate decoding. All four probe readings respond, including both nuisance readings. Weight projection measures length, not explained signal. The earlier turns are in Part 3.

6. **CODE — Meet the runtime requirement.** `master_14_3.py:162,806–814`, `AUTHORING.md:255–256`. Saved execution took 31m27s against the 30-minute cap. Reuse the identical first prediction across both loss terms and verify a fresh GPU run.

### Quiz and optional improvements

- `master_14_3.py:3128–3135,3314–3323` — All keys correct: **c, b, A=B<C, B<A<C, d**. Nearest interval margins are 7.0, 8.3 and 13.3 percentage points. Q4 clears its tie boundary by 6.7 points. Constant letter earns 3/9 (33.3%, passes). Always predicting 0.33 and `A=B<C` earns **11/15**. Consider varying ranking labels. Grey-radius invariance of the rule is guaranteed by paint order (`utils.py:76–82`).
- **TEXT/TEST** `master_14_3.py:131,1436,1476` — Remove the opener’s blob spoiler. A near-zero signed mean separation permits cancellation and doesn't establish stillness.
- **TEXT/TEST** `tests.py:120,238,601` — Ignoring batch size, supporting only vector latents, and using primal ridge all pass. Add shape and resource-sensitive cases.

**Checked:** R9 guide, upstream 1.2 detector exercise, learner notebook in order, page, saved outputs and all 11 figures. Ran all 18 reference tests, mutation checks, controller comparisons and scorer arithmetic on CPU, under 1 GB RSS. Random actions averaged 2.9% over 100 seeds. No edits, GPU execution or preservation audit.