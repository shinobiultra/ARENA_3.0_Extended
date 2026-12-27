# Astra 6.3 Ultra on 7.6, 2026-12-27, commit cd0eb36b1

**7/10 — Rework.** The reader reversal is an excellent ARENA-style discovery, but the lesson gives the agent too much credit, misses decisive simple baselines, and spends too long getting to its strongest result.

### Must fix

1. **CODE — `master_7_6.py:1905–1916, 2155–2162`.** Is adaptive selection useful? Four fixed probes identify all nine planted units, matching the controller’s worst case. Even choosing the first informative probe averages 3.33 experiments versus 3.22 for disagreement. Eight uniformly random distinct probes identify 4.66/9 units in expectation versus Qwen’s 3/9. On GPT-2, random last-row edits already match repaired Qwen (0.170 versus 0.172). Add a fixed six-edit plan, such as replaying the controller assuming every response is zero, to both reader comparisons. Report paired differences.

2. **CODE — `master_7_6.py:1395–1401, 1512–1586, 1678, 2527`.** The repair doubles Qwen’s reply budget. Counting the saved figure gives **3.10 → 4.32 distinct experiments at six replies**, then 5.39 retained at twelve. Report both comparisons. Moving the menu establishes that the original sentence loses its appeal, but changes its letter too. Print the aggregate distribution over displayed letters and positions. Separate those factors before claiming Qwen follows the last line regardless of content.

3. **TEXT/TEST — `master_7_6.py:2207–2283, 2529`.** Disclose that calibration was added after inspecting blind results. It fits separate leave-one-latent-out lines per source. Calibrated random edits actually edge the controller (0.221 versus 0.222). The uncorrected excerpt–constant difference of −0.002 [−0.020, +0.016] establishes no detectable advantage, not equivalence. Identify the constant as test-label-derived. Perfect, constant 0.5 and random binary predictions score 0, 0.25 and 0.50 MSE respectively.

4. **CODE — `master_7_6.py:2396–2475`.** Another latent’s explanation earns 0.087 edit correlation and 0.048 corpus correlation. Shuffled Qwen answers even beat genuine ones on edits (0.222 versus 0.230 error). Add a constant generic explanation and nonsense control. Perfect nonconstant predictions correlate at 1, independent random predictions average zero. Keep the second repair’s explicitly acknowledged failure, +0.013 [−0.041, +0.068]. Correct the claim that 7.2 supplies every activation: `part2_feature_verbalizers/solutions.py:300–306` supplies threshold markings and strongest tokens.

5. **TEXT/TEST — `tests.py:55–104, 155–182, 246–281, 302–355`.** I passed these wrong implementations: first informative probe, identification at 0.8, agent remembering only its latest reply, repair remembering only its latest accepted cell plus zero, comparison reading **test activations**, and an explainer instructed always to answer “red.” Add unequal positive disagreements, intermediate confidence, longer histories, nonconsecutive repeats and unequal probe/test responses. Fixed sigma and dropping random runs correctly failed.

6. **CODE — `master_7_6.py:2561–2719`.** Keys `c/a/c/d/e` match. Best constant earns 3/11 (27.3%). Yet choosing `c` for Q1–3 and 50% for both percentages earns **9/11**. An independent cold attempt earned 6/11. Redesign the percentage bins and Q3’s midpoint giveaway. Q1–2 are deterministic. Q3–5 clear their nearest edges by 0.023, 15 and 19 percentage points respectively, with no demonstrated seed spread.

### Optional

- `master_7_6.py:1079–1250, 1779–1999`. Fifteen exercises budget 180–185 minutes before the quiz. Supply parsing and prompt assembly, retain the agent loop and repair, and rename `told_predictions` until the leakage discovery. Keep `label_calls` and bootstrap supplied. **`told_and_blind.png` is the payoff.**
- `master_7_6.py:335–337, 1009`. Say “neither edit sufficed.” Latent 19344 visibly follows an exact binary rule. Exhaustive response enumeration caps controller confidence at 0.922 by construction.

**Verification:** Read 1.2 and its exercises, R9, learner stubs, master, tests and executed outputs. Inspected all eight figures. Ran 107 CPU oracle tests, mutation probes and enumerations. Skipped simulator parity, fresh-kernel execution and preservation audit. Changed nothing.