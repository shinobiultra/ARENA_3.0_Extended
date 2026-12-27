# Astra 6.3 Ultra on 14.2, 2026-12-27, commit 92fcda1ac

**7/10 — Rework.** An unusually good investigation with a genuine visual payoff, but its strongest tracking claims outrun its measurements, and a remarkably simple shortcut survives the main experiment.

All unqualified line numbers below refer to `master_14_2.py`.

## Must fix, most serious first

1. **CODE — 1279–1281, 2298–2304, 2408–2415.** I recovered **192/192 scored columns from frame 2 alone** using the ball’s left edge, known radius and fixed frame-7 centre to infer velocity. Contrast was 1 on both speed pairs, beating .958 and .891. Last-seen alone scores zero. Even observing motion is unnecessary! Randomise the meeting position independently of velocity at evaluation, include matched starting positions with different velocities, and plot constant-velocity and last-seen baselines alongside the predictors.

2. **CODE — 970–971, 1054–1055, 1201–1216.** Perfect one-hot tracking scores (contrast, moving part) = (1, .556) on the original pair and (1, .778) on the second. Independent random maps expect (0, 0). **Maps bright everywhere except the rival ball’s position scored identically to perfect tracking**, including after shuffling. The claimed .350 ceiling is false. Add peak-location error and an adversarial example. The refitted detector’s training contrast is exactly 1 by calibration, even on random tokens, which I verified. Make that a derivation instead of an empirical result.

3. **CODE — 2259–2278, 2414–2415.** Redrawing is legitimate for testing an unconditional prior. Independent pairing makes the population L1 optimum a positionwise median, whose identical maps cancel. Finite training can still fail, but zero is strongly favoured. The fixed-pair .15 failure against the preset .1 limit deserves explicit reporting, including the limit and post-result change. Retain both controls, use separate sampling generators so target batches match, and test the trained predictor with mismatched pasts at evaluation.

4. **TEXT/TEST — 1162, 1181, 1319–1327, 2977–2980.** +.939 versus −.008 is real and informative about this local detector. [V-JEPA 2’s objective](https://arxiv.org/html/2506.09985v1#S2.SS1) predicts masked representations of observed video. An opaque bar is visible content. The encoder owes us no hidden-ball rendering. The refit’s transfer interval reaches +.300, and the predictor retains significant +.027 contrast and +.009 moving signal. Replace categorical disappearance and shortcut identification with probe-specific evidence throughout.

5. **CODE — 1793–1800, 1847, 3251–3265.** A completely blank map returned −.080 because `argmax` breaks ties. Random maps averaged +.001 signed speed but .041 absolute speed. Near-zero mean cannot establish stationarity or location. Add abstention for flat maps and report absolute speeds and displacement.

6. **TEXT/TEST — 263, 285, `tests.py:44`.** The opening exercise demands the rightmost feasible centre but tests the leftmost. A farther-right valid solution fails. Specify next-frame tangency. Line 129 also gives away the target intervention asked at 2074.

7. **TEXT/TEST — `tests.py:62–83,89–116,229–242,249–377`.** Accepted mutations include hard-coded gap and slices, missing right clamp, reversed predictor outputs, fixed mask token, omitted encoder norm, online instead of target features and fixed EMA. Add nondefault arguments, output permutation checks and divergent-encoder comparisons. The four substantial experiment exercises lack direct tests.

8. **CODE — 3130–3159, 3357–3387.** Quiz keys are correct and clear of observed spread. Best constant letter earns 30%. Yet `moves/e/c/a/e` earns **10/12** using motion persistence, cancellation, a stationary column-12 peak (.96 error) and lazy-loss parity. Pool Q4’s existing early/late errors (.455 versus ≥1.2 for any common trajectory), and separate Q5’s 1.18 from 1.0.

## Optional

`signature.png` makes the point immediately. `trained_predictors.png` is even better. Keep both. Correct 3031 — Q5 uses 256 test clips, not 80 new scenes.

**Checked:** upstream 1.2 and its induction detector, R9, student exercises in order, page, all ten figures and executed notebook. All 112 expected-output lines match. Ran short CPU baselines, mutations, all ten reference exercise tests and quiz checks. One shared scorer test required unavailable temporary storage. No training, fresh kernel, preservation audit or edits.