# Astra 6.3 Ultra on 14.2, 2026-12-30, commit d2240bf6f

**8.5/10 — Merge after small fixes.** The rebuilt Part 3 earns its surprise: learners discover a convincing explanation, break it themselves, then find an extraordinary sensitivity to a single frame. `last_step.png` is the strongest figure in the lesson.

## Must fix

1. **TEXT — `master_14_2.py:2388,2461–2469,2674,3962`.** The neighbour rules out identical whole frames being necessary. It leaves open a simpler explanation than recognizing rest. A local motion extrapolator could revert to copying the ball’s position when recent displacement becomes small or inconsistent. Likewise, the seven pauses establish sensitivity to timing, but don't isolate pairing from position-specific temporal weights. Say that inside-pair pauses cost more *on average in these films*. Retain the planned exception and “as if” edits.

2. **TEXT/TEST — `master_14_2.py:2195`, `tests.py:273–283`, `test_lesson_14_2_vjepa_oracles.py:605`.** The endorsed alternative `(1,5)` passes but changes the spacing of the stumbles. I calculated the fitted slopes through the four slice centres at speed 0.045. The three intended films all give 0.0585 per slice, whereas `(1,5)` gives 0.063. Require equal pause spacing and unique unordered pairs alongside balanced mean timing. Remove the alternative from the explanation.

3. **TEXT — `master_14_2.py:2217–2220,2302–2306,4062`.** The four heatmaps show rightward trajectories, while their percentages average direction-normalized speeds from both directions. Label this explicitly. Q2 says to average the two speeds, which literally cancels equal and opposite velocities even for a perfect extrapolator. Specify dividing each prediction by its signed input speed first. I verified that a synthetic trace moving right at 0.032 regardless of input earns 0% retained speed. Zero alone cannot establish stationarity.

4. **TEST — `tests.py:65–94`.** A `ball_map` that averages all scenes and broadcasts the mean back passes. This destroys the individual observations underlying every bootstrap interval. Add an elementwise comparison on deliberately different scenes.

5. **TEXT — `master_14_2.py:2061,2262,2388–2394,2461,4224,4244,4310`.** The additional 48-scene confirmations, digit grid and displaced half-step numbers have no corresponding executed outputs here. In particular, the quiz promises every reveal number is recomputed. Label these as separate experiments and narrow that promise, or remove unsupported numerical detail.

6. **TEXT — `master_14_2.py:1762,2891,3085–3086,3344`.** An imitation target isn't an upper bound on a downstream detector score. A poorly fitted predictor can hallucinate a ball. Redrawing independent pasts removes predictive information in expectation, without guaranteeing identical outputs from finite training. Replace the certainty claims with expectations.

## Quiz and optional improvements

**Keys correct:** `moves, c, a, b, e`. Results are 0.049, 0.00, 0.016, 0.49 and 1.27. All reported groups/seeds clear the relevant edges. Constant **a, c or e earns 3/11 (27.3%)**. Reusing the unchanged source-condition estimates earns 7/13. The quiz passes calibration.

- `master_14_2.py:1083–1093` — The perfect-map contrast, moving component and column error are 1, 5/9 and 0.273. Independent random maps expect 0, 0 and 4.290. The saved results agree. The 93/7/83/1% result is genuinely empirical.
- **CODE — `master_14_2.py:1348,3735–3780`.** Neither the same-speed experiment nor `train_and_watch` has a learner test. Add small checks for the four comparisons, EMA updates and per-feature median baseline.
- **TEXT — `master_14_2.py:3352,4463`.** Avoid giving away Part 5’s negative result before its prediction. Limit the digit conclusion to the appearance change actually tested.

**Verification:** Read the diff, R9 guide, upstream 1.2 induction-head exercise, learner notebook, page, tests and executed solutions. Inspected all 15 figures and matched them byte-for-byte to notebook outputs. All 31 expected-text blocks matched. Ran 101 focused CPU oracle tests with plotting imports stubbed, five quiz checks and additional wrong-solution probes. Skipped the longer training test, fresh-kernel execution and preservation audit. Changed nothing.