# Astra 6.3 Ultra on 15.1, 2026-12-27, commit b95bd27cf

**8.5/10 — Merge after text/test fixes. No new training run needed.** The constant vector is the lesson’s best surprise, and `truncation.png` makes the distinction between sufficiency and explanation immediately visible.

The six concerns implied by the rework are substantially addressed. The lookup, failed suffix intervention, DoRA sweep, no-flip control and matched matrix comparison all earn their place. Perfect prediction scores 1, independent guesses 0.25, and the lookup’s unfamiliar-word zero follows by construction.

**Must-fix**

1. **TEXT/TEST — `master_15_1.py:2328–37,2523,2958`.** Same training data, batches, AdamW, 300 steps and fixed stopping. Unequal tuning budgets and post-hoc placement preclude superiority claims. At matched 0.003 the vector actually loses on familiar negators. Say *the trained intervention needn't read the review*. Frozen attention can already modulate its effect within block 0. Correct the one-rate limitation.

2. **TEXT/TEST — `master_15_1.py:2439`.** `ec75709ab:2257–62` already reports this split. Describe it as previously evaluated, without implying fresh independent confirmation of the rework.

3. **TEXT/TEST — `tests.py:142–185,412–419,519–547`.** I passed LoRA-only parameter selection (then vector training crashes), reused pretrained reading directions, and muting restricted to the final three tokens. Test a trainable vector, both random bases, and numerical margins for an earlier token and the final token.

4. **TEXT/TEST — `master_15_1.py:2793,2808`.** Q3 uses identical seeds with disjoint score ranges. Q4 establishes residual gain after removal. Specify necessity *for which performance level*.

**Headline survives.** Four directions per matrix recover this particular fine-tune’s familiar-negator score (0.97–1.00), exceeding the vector’s 0.94–0.96. Neither establishes necessity. Shared seeds are harmless for CUDA’s separate initialization and CPU batch generators. CPU streams overlap, so avoid attributing variation solely to initialization.

**Quiz.** Keys correct. Minimum seed-edge gaps are 2.7/5.8/6.6/4.4 percentage points. Constant letter earns 27.3%, frozen and chance guesses zero. However, always guessing 0.75 earns 6/11. Q1/Q3 are cueable without studying. Q5 is excellent.

Ran 126 CPU tests with plotting stubbed, additional mutations and scoring checks, under 1.2 GiB. Read 1.2, R9, saved outputs and all eight figures. No fresh kernel, preservation audit or edits.