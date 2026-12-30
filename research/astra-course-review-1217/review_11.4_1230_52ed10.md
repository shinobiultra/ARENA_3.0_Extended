# Astra 6.3 Ultra on 11.4, 2026-12-30, commit 52ed107da

**7/10 — Rework before merge.** The CLIP experiment is an excellent payoff, worth the material cut for it, but its explanation contradicts the theorem the learner just learned, and the quiz rewards copying earlier results.

## Must fix, in order

1. **TEXT/TEST — `master_11_4.py:2390–2399,2410–2413,2469–2476`.** LEACE equalizes empirical class means, making a constant affine predictor optimal for losses convex in its scores. It does **not** bound classification accuracy, even on fitting data. Your own counterexample at :1041 achieves 75%. Moreover, fitting ridge on the eraser’s own rows forces centered \(X^\top Y=0\), hence zero weights and majority prediction. I calculated the five-fold majority baseline at **1.74375%**, explaining the displayed 1.7% exactly. Present this as an implementation check. The declining held-out curve supports estimation error, without ruling out every bug or alternative encoding.

2. **TEXT/TEST — `master_11_4.py:2003–2004,2030,2485–2503`.** Distinguish three controls explicitly. The classroom demonstration cyclically shifts four labels, guaranteeing every label is wrong. The first historical test globally permuted eight-card labels and missed its 60% threshold twice. The replacement comparison, specified **after that failure**, permuted within photos, retaining one correct label in eight on average, and failed for orthogonal removal in four splits. The original splits overlap (667 distinct test photos). State that LEACE alone then passed all five preset limits on fresh train2017 photos, using first cards for rescue/word/transfer and all eight for reader accuracy. SigLIP was supplementary. `STATE.md:67–116`, `fair.py:6–12,29–35`.

3. **TEXT/TEST — `master_11_4.py:2082–2085,2377–2384,2502–2503`.** The reader result supports recoverable **word identity among these 80 rendered labels**. Card dimensions alone distinguish 77 of 80 classes (`typographic_data.py:73–77`). Encouragingly, my exploratory fresh-data check found 14.6% on first cards versus 1.8% on their size-matched blanks with the same reader. Include that control or qualify the claim. The four-versus-eight explanation also changes photos and reader training size. Holding both fixed, I obtained 29.4% versus 13.9%, supporting the proposed explanation.

4. **TEXT/TEST — `master_11_4.py:52–55,745–759,1041–1056`.** The introduction gives away 36% versus 99%, and both toy predictions immediately follow their answers. Move interpretations below predictions. Exercises 1–5 fragment the construction, with hints supplying entire expressions (:587, :685). Specify dictionary keys instead. Give learners responsibility for the CLIP comparison and its control, as upstream 1.2 does for ablation.

5. **TEXT/TEST — `erasure_methods_tests.py:114–144,164–203,283–300`.** Accepted mutants include constant 50% probe accuracy, always-positive random displacement, treating every native prediction as correct, and rounding reader accuracy to whole percentages. Add a hand-scored threshold, signed displacement, a repaired native error, and tighten reader tolerance to `1e-7`. Exercises 9–10 otherwise reject all seven existing mutants.

6. **CODE — `master_11_4.py:2651–2711,2799,2917–2918`.** Keys `yes/e/all tied/b/d` are correct and clear of edges. Exact-credit constant letters earn 3/9 (33.3%), but copying 0.993, 0.236 and 5.205 earns **9/9**. Move Q5’s upper d edge to 5 and redesign another comparison. Grade the written ranking against the measured pairwise ranking to catch chained ties. Correct Q3’s last-token losses to 4.2, 16.0 and 10.8 points.

## Optional

- `erasure_clip_word_readers.png` communicates the central surprise immediately. Keep it. Add the cheap runner-up baseline at :2075 — it rescues 458/732 fooled fresh photos against LEACE’s 547/732. Perfect object classification scores 100% object, zero word. Uniform guessing scores 1.25% each.
- `master_11_4.py:1201,1490` — 14/48 final ordered name pairs recur in training. Say new templates and link `erasure_data.py`.

**Checked:** Read upstream 1.2, R9, diff, student exercises, executed notebook, all 12 figures and raw evidence. Ran short CPU oracle, mutation, quiz and cached-embedding checks, reproducing all five fresh limits. No model rerun, fresh kernel, preservation audit or edits.