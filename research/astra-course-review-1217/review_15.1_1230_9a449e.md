# Astra 6.3 Ultra on 15.1, 2026-12-30, commit 9a449e79c

**8/10.** The learner-built truncation experiment delivers a genuine surprise, and the constant-vector result challenges the learner’s interpretation of it, but several tests permit silently invalid experiments and the quiz still rewards skimming.

**Recommendation — merge after the following small fixes.**

## Must-fix

1. **TEXT/TEST — A correct DoRA can invalidate the no-flips control.** `master_15_1.py:1162,1245–1249`; `tests.py:294–332`. I implemented DoRA by recomposing the weight directly inside `forward`. It passed every DoRA assertion. `NoFlip` then overrides a method that `forward` never calls, so negative magnitudes still reverse rows while the diagnostic reports no reversals. Require dispatch through `self.merged_weight()` and test a subclass overriding it. Conversely, a mathematically correct `(out,1)` magnitude parameter failed at line 299. Specify the required `(out,)` shape explicitly.

2. **TEXT/TEST — Freezing weights can accidentally cut gradients.** `tests.py:96–140,143–186,294–324`. Detaching `self.base(x)` passed both LoRA and training tests. At initialization my input-gradient norm was **0 versus 1.052** for the reference. The training oracle uses the learner’s same broken layer. Detaching DoRA’s input also passed. Compare input gradients against an independent dense calculation with trainable inputs.

3. **TEXT/TEST — Wrong adapter placement and rank pass.** `tests.py:211–267,539–575`. Hardcoding rank 2 and omitting `k_proj` and `out_proj` independently passed injection and merging. On the tiny all-matrix rank-1 case they trained 896 and 320 parameters respectively, versus 448 intended. Hardcoding `mute` to block 1’s `v_proj` also passed. Add an all-six-target fixture with distinct rank and alpha, inspect each wrapper, and repeat muting at another location.

4. **TEXT/TEST — Narrow the mechanistic claims.** `master_15_1.py:1779,1891–1893,2187,2448,2765–2768`. Shuffled labels preserve the answer vocabulary and training objective, so shared directions cannot specifically be attributed to prompts. Intruder counts confound method with update size and learning rate. Negator muting costs up to six percentage points, leaving a contribution possible. Agreement between twins at twice strength cannot distinguish a shared margin shift from lost separation. Present these explanations as hypotheses and state the actual intervention results.

5. **TEXT/TEST — Correct the optimizer explanation.** `master_15_1.py:1307–1310,2732–2734`. AdamW’s learning rate is neither a per-coordinate step guarantee nor an upper bound. Epsilon prevents exact gradient-scale cancellation. Loss 4.4 alone cannot establish that the model assigns insufficient probability to the two answer tokens. Say approximately invariant here and remove that diagnosis.

6. **CODE — Strengthen Q3.** `master_15_1.py:2521–2526,2584–2599,2828–2829`. Guessing chance for Q1, applying the stated AdamW rule for Q2, then copying frozen accuracy throughout earns **7/13**. Ask what fraction of block 0’s improvement survives at block 8 using the existing runs. This requires reasoning about how much downstream computation remains.

## Quiz and optional improvements

- `master_15_1.py:2700–2769`. Written keys **c,b,c,d,a** agree with the reported numbers. Nearest seed-to-edge distances are .06, .05, .06, .07, .04. Perfect earns 13, uniform guessing averages 2.6, best constant earns 4/13 (30.8%). Q1 catches correlated errors but chance guesses succeed. Q2 catches loss/rate confusion but requires little beyond skimming. Q3 tests placement. Q4’s sufficiency/necessity distinction and Q5’s stronger-is-better trap are excellent, although their exact intervals remain difficult to infer.
- `utils.py:33–34,102–103`; `master_15_1.py:695`. **A stronger aha:** the lookup’s zero is guaranteed. Even an oracle using only the adjective and preceding word cannot exceed 60% on new words because 192/480 pairs share both (`means` or `way`). The adapter’s reported .63–.71 beats that ceiling. Ask learners to derive it.
- `master_15_1.py:236,327`. Half the new pairs swap unequal-length words. Also 383/384 rounds to 100%. Remove “same length” and print exact counts.
- `media/truncation.png` is the signature figure. The exercises build towards it convincingly. The opening preserves the surprise.

**Checked:** R9 guide, original 1.2 and ablation exercise, learner notebook before solutions, master, page, tests, all eight figures. Ran short CPU mutation, dataset and exhaustive quiz checks. No edits, GPU run, fresh-kernel execution or preservation audit. Current-run numerical agreement remains unverified.