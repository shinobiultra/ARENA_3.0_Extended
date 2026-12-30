# Astra 6.3 Ultra on 6.3, 2026-12-30, commit b8a42bfa3

**8.5/10 — Merge after the fixes below.** The 11-exercise version has a much better investigative rhythm, and making Gemma say that `short` begins with T while still copying `short` is a genuinely memorable payoff.

## Must fix, in priority order

1. **TEXT/TEST — `master_6_3.py:539–557,587–604,2414`.** “The letter has changed hands” and “another latent usually writes a good part” outrun the measurement. The figure compares group means, selects the largest activation rather than the largest letter contribution, and uses all A-silent words rather than the stricter two-prompt holes. Common words could simply have stronger private latents that project onto the letter direction. Say that the most active other latent contributes more *on average* in all 12 letters. Reserve causal language for the deletions.

2. **TEXT/TEST — `master_6_3.py:1022–1024`.** The new 18% / 4% / 46% comparison is valuable. But independent additive logit losses can produce exactly those error rates through threshold crossing alone. I reproduced them with losses of 2 and 1 and 100 initial margins distributed 4/14/28/54 at 0.5/1.5/2.5/3.5. Present compensation as one hypothesis. Compare changes from each group's clean baseline before claiming one group depends less on its latent.

3. **TEXT/TEST — `master_6_3.py:1708–1719`.** Both missed bars are finally visible. Reconcile the neighbour result with `fa004f97b:master_6_3.py:1945`, which reports 55% versus 30% on the same 418 words, a **25-point** gap. Specify the comparator behind 20 points, distance metric and whether the rank bands are disjoint. A clean median of 0.67 also doesn't make 0.80 mathematically unreachable. Say the clean condition already missed it. Describe the neighbour association without asserting causation.

4. **TEXT/TEST — `tests.py:74–87,130–168,192–234`.** I ran these wrong implementations and all passed:
   - `delete_latents` stacking one result per deletion crashes on the actual empty deletion at `master_6_3.py:938`.
   - `who_holds_it` reshaping drops into equal-sized groups crashes on unequal active counts. Searching only the strongest four also passes and misses a fifth-place winner.
   - `compare_cuts` requiring exactly two controls crashes on `{}` at line 1487.

   Add those three fixtures, including unequal counts with a weakly activated winner.

5. **CODE — `master_6_3.py:2468,2538,2684`.** The quiz has a new shortcut. Choosing the widest interval with two printed endpoints earns **7/9**. Changing Q1's 15% edge to 12% and Q4's 88% edge to 84% preserves every key and reduces that strategy to 2/9. Update question tables and `EDGES` together.

6. **TEXT/TEST — `master_6_3.py:2048,2418,2620,2667`.** The scatter shows risk gradients, not reliable individual predictions. Q1 is 5.4% versus 5.1%, so say “about the same.” Q5's 2.7% aggregate cannot establish that C never breaks a previously correct word.

## Quiz and learner

Keys **c, e, b, d**, then **C < B < A**, are correct against the saved measurements. Q1 is closest to an edge at 2.4 percentage points. Q5's smallest gap is 12.2 points against a 3-point tolerance. Constant **d earns 3/9 (33.3%)**. Uniform guessing expects 20% of interval points.

The wall → takeover → deletion progression works. The takeover layout reads within seconds in an in-memory preview, although the actual PNG is absent at HEAD. `two_questions.png` remains the strongest figure. The lookup counterexample and full controlled comparison are excellent ARENA-style exercises.

**Optional CODE — `master_6_3.py:1635–1657`.** Average guessing probabilities over the same 372 eligible words as the forging result. Perfect targeting scores 100%, uniform eligible guessing approximately 9–10%.

**Checked:** scoped diff, R9, original 1.2 ablation exercise, learner notebook, saved run and figures. All 73 focused CPU tests and the 500-file preservation audit passed. No edits or model execution. Require the queued fresh-kernel run, regenerated figures and removal of placeholders before merging.