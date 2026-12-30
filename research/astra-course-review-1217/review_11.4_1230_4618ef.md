# Astra 6.3 Ultra on 11.4, 2026-12-30, commit 4618ef510

**8.7/10 — Merge after small fixes.** The two early CLIP verdicts, the data-size experiment and the block 9 histogram give this lesson three genuine moments of discovery. The remaining problems are mostly overinterpretation and learner-facing test failures.

## Must fix, in order

1. **TEXT — `master_11_4.py:2028–30,2109–11,2199,2209,2234`.** The 24 controls support the observed block 6 difference, 79.2% versus 85.4–91.3%. But the shuffled-role controls inherit each row’s movement length from **real-label LEACE** (`:1990–93`). They are nonlinear rescaled edits. They cannot establish damage “without knowing anything about the role” or categorically exclude fitting as an explanation. Say that the learned direction caused more damage than all 24 sampled alternatives at matched lengths. Remove the unscaled 8–18× and 40–71% figures unless you show their run.

2. **TEXT — `master_11_4.py:2143–45,2184,2463`.** The 99.95% pair ordering is convincing, against 28–74% shuffled and 50% expected randomly. The 99.3% threshold accuracy was optimized **on test labels**. Call it a retrospective diagnostic. Changed sentence frames are a plausible explanation for the shift, but names and offsets change too. Q5 then diagnoses a bad threshold from accuracy and loss alone, contradicting `:2188`. Delete that diagnosis.

3. **CODE — `master_11_4.py:1530,2004,2046,2136`.** Reproduced two correct solutions that pass their tests and subsequently crash. An int32 reader answer fails indexed assignment into the int64 table. Cast to the destination dtype. Returning fitted probe coefficients with gradients attached causes repeated-backward failure during the next LBFGS fit. Detach the normalized direction and plotted logits.

4. **TEXT/TEST — `erasure_methods_tests.py:161–87,232–41,318–35,360–74`.** Reproduced these gaps:
   - Omitting the constant-column guard passes, then produces NaN loss on orthogonal removal. Test that actual case. The sanctioned alternative in `tests/test_lesson_11_4_concept_erasure_oracles.py:115–131` also fails it.
   - Correct float32 shares and loss fail the `1e-9` tolerances. Use `1e-7`.
   - `sign(0)=0` passes the random-edit test despite violating the specified positive tie rule. Add a zero-projection case.
   - Iterating over integer indices instead of supplied sites passes sequential scrubbing. Use tuple sites in the test.

5. **TEXT — `master_11_4.py:60–61,925,1332–33,2231`.** Keep “convex loss” wherever stating the guarantee, as correctly explained at `:912`. Object accuracy of 79.7% only bounds word accuracy at 20.3%. A perfect object reader scores zero on words. Uniformly distributing its errors across 79 alternatives predicts **0.257%**, almost exactly the reported 0.3%. Teach that baseline before introducing the adaptive reader.

## Optional improvements

- **Controls.** The fixed-card results and five-order trends check out. At `:1621–24`, 97.5% uses first cards only. I get 96.425% across all cards. Even with fixed cards, a lookup using only the black ink’s bounding-box dimensions gets **94.1%** on all 4,000 cards. A lovely extension to the existing caveat. The 46.9–46.9 range at `:1550` is inevitable because both datasets are exhausted.
- **Quiz.** Correct keys **no / d / A=B=C / b / c**. Values 0.934, maximum ranking gap 0.0209, 0.235 and 4.477 clear their boundaries. Best constant b, c or d earns **3/9 (33.3%)**. Choosing no, all ties and constant c earns 7/13.
- **Cuts.** Remove the reviewer aside (`:1565`), compress the historical experiment narrative (`:2690–2709`) and repeated CLIP setup. Delay the opening guarantee until the learner has predicted the probe result. Keep the eight-photo verdict figure and block 9 histogram. Both communicate their point in seconds. Refresh stale credits at `:987`.

**Checked:** scoped diff, upstream 1.2 including its detector exercise, R9 guide, learner notebook, executed outputs and all nine figures. Ran 15 method checks, 51 supplied wrong-solution cases, additional CPU counterexamples, quiz scoring and preservation audit (500 files passed). No model rerun, fresh kernel or edits.