# Astra 6.3 Ultra on 5.6, 2026-12-30, commit 3faa7d390

**7/10 — Rework.** Part 6 has the lesson’s best experiment and a genuinely surprising result, but its central mechanistic conclusion outruns the evidence, and the learner spends too long getting there.

## Must fix, in priority order

1. **TEXT — `master_5_6.py:2566–2575,2703–2711,2727`.** The transplant rules out a value-blind repeat detector. It **doesn’t establish cancellation of A**. F’s logit falls by 1.88–2.89 at red, against −0.29 to +0.10 elsewhere. But `utils.py:290–300` normalizes the read and residual. Amplifying C can lower competing logits. I constructed a CPU counterexample using the actual 2,048 sequences. Boost C more when the old value occurred only once in the prefix. F always qualifies, A sometimes doesn't (691 cases). F falls on average without any subtraction. Hiding first-layer reads (0.93 → 0.57) establishes pathway importance. Rewrite the conclusion as evidence for old-value-sensitive writing. **CODE** if retaining the stronger claim — measure reciprocal patches, ΔA, ΔC and unrelated logits, then isolate old/new contributions before normalization.

2. **TEST — `tests.py:356–381`.** The transplant oracle accepts three wrong implementations I tried. Taking the absolute logit change passes, as do running the patched vectors through the twin and reversing donor/recipient while reversing the subtraction. The toy ignores the recipient when supplied vectors and always predicts positive changes. Add a recipient-dependent readout with mixed signs. This exercise’s entire interpretation depends on sign and intervention direction.

3. **CODE — `master_5_6.py:1409–1411,1433,2845–2860`.** Q5 asks for the exact 470-token median already printed in Part 3. Looking it up and answering `e` everywhere else earns 8/15. Change the threshold or use an unreported layer and recalibrate.

4. **TEXT — `master_5_6.py:2278,2316–2319,2551,2724–2726`.** The sum’s coin toss is conditional on choosing either stored value. At 128 facts I measured 44.8% new, 43.7% old and 11.5% neither. The \(1/d\) loss is an expectation for independent isotropic keys. The gates experiment establishes a performance gap under this training recipe, without proving shared rows caused it. Qualify all three claims.

5. **CODE — `utils.py:222–229,377`.** Shuffling consumes extra randomness, changing all 512 query orders and 479 distractor values in the evaluation batch. Shuffle an existing batch instead. A perfect reader after shuffling scores 0.5 replaced and 1 untouched, versus 1/16 for random guesses. Remove the misleading 0.5 reference from the untouched panel.

6. **CODE — `master_5_6.py:219–487,566–765,914–1208`.** Give `positive_features`, `causal_softmax_attention`, `retention_parallel`, `decay_horizon`, `time_mix`, `rwkv_channel_mix` and the checkpoint loader. That reaches 15 exercises and gets the overwrite phenomenon into the first two. Keep all five Part 6 exercises. `transplanted_write.png` delivers the payoff within seconds.

## Optional

- **TEST — `tests.py:293–320,345–347`.** Equal-weight averaging over unequal streams and detaching keys or write strengths all passed. Add unequal streams and gradient checks for every input.
- **TEXT — `master_5_6.py:2959–2978`.** Q3 quadruples matrix entries, and width 16 was already tested. Q4’s 2:1 ratio assumes isolated writes. The overlapping toy actually gives `[.205,.150,.500]`.
- **CODE — `master_5_6.py:3089–3092`.** Q1–2 guessing is 1/4. Restrict the 1/16 line to Q3–4.

**Quiz:** All keys `e,b,d,e,c` match. Best constant earns 5/15 (33.3%), random expectation 3/15. Q3’s seeds span .789–.802. Q4 reproduced .920 versus .864, with four blocks spanning .906–.928, comfortably above .88.

**Verification:** Read the diff, R9, 1.2 ablation exercise, learner notebook, executed outputs and all ten figures. Ran 38 passing focused checks with plotting stubbed, CPU counterexamples and mutations, Q1/2/4, and verified 500 upstream files against pinned blobs after the audit timed out. No edits, retraining or fresh-kernel run.