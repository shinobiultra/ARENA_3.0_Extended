# Astra 6.3 Ultra on 14.2, 2026-12-30, commit ee7d24ea6

**7.5/10 — Merge after the fixes below.** The investigation has a genuine ARENA-quality surprise, but the interpretation outruns the experiment in several places, and the quiz rewards remembering the proposed rule too generously.

## Must fix

1. **TEXT/TEST — `master_14_2.py:2224–2285,2361,2568`.** The three films don't decide between comparing motions and detecting irregularity. Their average between-slice speeds are all ⅔v, while their average inside speeds are v, ½v, v respectively. The middle film actually has the *smallest* discrepancy. Why should a comparison mechanism favour both outside films? Averaging earlier and later pauses also cancels only linear recency effects. Report the actual result — a 5-point difference [2,8] at 0.045 meets the prespecified similarity criterion, while 17 [12,22] at 0.03 is inconclusive. Remove “proves the story wrong” from `syllabus.yaml:767` and the corresponding config descriptions.

2. **TEXT/TEST — `master_14_2.py:2353–2363,2567,3850`.** “The ball stood still every time” is false literally. Recomputing the confirmation maps gives −9%, −8%, −14% signed speed, with 71/288 nonzero fitted slopes. The peaks do stay near the endpoint. Say sustained forward motion nearly disappears. A simpler rival uses just frames 0, 6 and 7 — extrapolate when the final displacement agrees in direction with earlier travel and exceeds half its average magnitude. This reproduces the nine-film moving/stopped pattern and the half-step failure without comparing token pairs. Bring the existing counterexamples from `STATE.md:114–116` into the main investigation.

3. **TEXT/TEST — `master_14_2.py:2143,2283`.** The failed shaking and hopping controls are fairly acknowledged. The omitted blinking control matters more. An evenly rolling ball changing brightness retained only 48%/39% (`stage1c.txt:15,20`). Report this alongside the hopping neighbour. Local appearance disruption remains a viable explanation.

4. **TEXT/TEST — `master_14_2.py:1826,1897–1905,2049`.** A perfect predictor needn't land on the diagonal. Feeding exact Gaussian tracks through the actual search gives 0.020 for 0.015 and 0.022 for 0.030. Random uniform maps average approximately zero signed speed but 0.040 absolute speed. Show these calibration results. Also name the equal-weight cue average explicitly. Actual mean frame displacement is `(6*between + inside)/7`.

5. **TEXT/TEST — `master_14_2.py:1713,1727,2063,2314`.** The upper heatmaps come from encoding all sixteen frames. The predictor correctly masks the future separately. Label the upper panels as full-clip reference maps so learners understand which representations they are inspecting.

6. **TEXT/TEST — `master_14_2.py:2112,3913–3956,4131`.** Move the digit replication into Q1’s Reveal. It gives away the answer. Specify that Q2 averages direction-normalised speeds. Its reported right/left difference concerns canonical paths, since half the scenes are mirrored.

7. **CODE — `master_14_2.py:1358–1362,2025,2188`.** Both new functions raise `NameError` when called from imported `solutions.py`. The oracle fixture silently supplies `rolling` (`test_lesson_14_2_vjepa_oracles.py:22–26`). Make `rolling` and its endpoint independently available on import, then remove that workaround.

## Optional improvements

- **Learner.** `one_pause.png` is the standout. The disappearing slope and 1% bar communicate the surprise immediately. Parts 1–2 earn the payoff, particularly cheating the score. Let learners write the matched comparison itself at `master_14_2.py:2248`, beyond constructing the path.
- **Tests.** `tests.py:100–130,258–269` accepts averaging only the first and last slices and ignoring pauses after frame 7. Both verified. Add nonlinear fading and late pauses. Existing tests caught reversed within-pair motion and misplaced pauses.
- **Quiz.** Keys `moves,d,a,b,e` match outputs. Minimum observed interval margins are 0.37/0.078/0.11/0.17. Best constant earns **3/11 (27.3%)**. Obvious carryovers earn 10/13. Replace Q2 with the already measured half-step, where repeating the final displacement fails.

**Checks:** Read upstream 1.2, R9, diff, learner notebook, executed outputs, all 14 figures and raw notes. Recomputed saved-map statistics and tested mutants on CPU. 39 focused oracles passed with plotting imports stubbed, four quiz checks passed, preservation passed (500 files). No edits or fresh GPU run.