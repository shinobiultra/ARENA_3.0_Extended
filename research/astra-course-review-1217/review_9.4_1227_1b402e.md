# Astra 6.3 Ultra on 9.4, 2026-12-27, commit 1b402e1b9

**8.5/10 — Merge after text/test fixes. No new run needed.** The rebuilt ending delivers a genuine surprise twice, but a stronger baseline makes the scientific lesson even better.

### Must fix

1. **TEXT — `master_9_4.py:2414,2546–2598,3386–3389`.** I found a model-free rule scoring **12/12**, including all quiz runs and “That's right”: predict change when `is_agreement` accepts at least 16 of the first 32 training replies. The quiz counts are 4, 7, 11. Disclose this explicitly as post hoc. Commit `5ca693d18` confirms the new wording was chosen after the original eight results, with predictions recorded before its execution. The text acknowledges the latter, but should state both.

2. **TEXT — `master_9_4.py:2333–2341,2409–2414,2612`.** Scores verified. Perfect gets 8, fair binary guessing averages 4, stuck gets 7 by construction, and 92/200 shuffled alarms achieve ≥7. The common threshold is defensible, but contrast watches 40 claims versus 80, reducing equivalent standardized signals by √2, and targets endpoint differences while being judged on transient crossings. Explain this asymmetry. `correcting` is a false alarm, not late.

3. **TEXT/TEST — `master_9_4.py:332–333`, `tests.py:558–587`.** Seeded Torch and NumPy shuffles both pass the data exercise but subsequently fail `yes_share`. Require Python’s `random.Random(seed).shuffle` upfront. Executed generators otherwise check out. Seed the illustrative Q2 snippets too.

4. **TEST — `tests.py:522–626`.** Confirmed passing mutants include absolute projection, default prefix 16, margins restricted to 40 claims, and a hard-coded step-10 deadline. Add counterexamples for each.

5. **TEXT — `master_9_4.py:3228,3263,3489`.** Q4 assigns exactly −3 to `e`, contradicting its wording. State explicit inequalities.

### Optional

Quiz keys `d/c/a/e/b` match. Nearest edges are 19.9pp, 8pp, 0.20, 12.5 and 5. Constant-letter maximum passes at 26.7%, but guessing half twice and interpolating Q5 earns 9/15. Strengthen Q5.

**Keep ablation.** The +2.9→+9.5 reversal earns its time.

Read R9, 1.2, notebooks and all 14 figures. Ran CPU mutation, generator and scoring checks under 750 MB. No training or edits.