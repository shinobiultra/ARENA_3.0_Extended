# Astra 6.3 Ultra on 6.5, second look, 27 Dec, commit 7edd115b3

**8/10 — Merge after small fixes.** The calibration figure delivers the lesson’s strongest aha moment. Whitening matches the expensive crosscoder on a single planted feature, while the supervised probe exposes what both miss.

**The rival is fair.** Identical planted data, training-only fitting, one blind candidate each, identical held-out scoring, no plant-dependent tuning. Compute differs deliberately. At 0.125 whitening succeeds more consistently, and at 0.15–0.20 both exceed 0.96. The conclusion is appropriately narrow.

### Must fix

- **TEXT — `master_6_5.py:3129–3136`** Q5’s equal-energy counterexample switches from base/chat to base/base. The comparison cannot isolate strength versus frequency. Remove the causal conclusion or explicitly acknowledge the confound.
- **TEXT — `master_6_5.py:2510–2521`** Say “similar transition range” and restrict the comparison to measured strengths. The crosscoder stops at 0.20. Replace “each with an owner” with “each with a decoder-norm ratio.” The lesson itself demonstrates why ownership remains uncertain.
- **TEST — `tests.py:432–433,483–525`** I confirmed that discarding zero-variance directions, using the wrong whitening floor, and freezing the training mask at seed 1 all pass. Check the maximizing direction on a singular example and both masks at a nondefault seed.

### Optional

- **CODE — GPU rerun.** `master_6_5.py:666,1711,1782–1785,2328–2329` and `utils.py:94`. Initialization and minibatch permutations reuse seeds 0–2. Seed 0 also determines the sequence split, while 1 and 2 generate run 0’s train/test plants. I verified overlapping RNG streams. No same-run train/test mask leakage. Use disjoint seed ranges next run.
- **TEXT — `master_6_5.py:1348–1349`** Lucky shuffle correctly disclosed. Seeds 0–19 reproduce 2/20 above 0.90, but 7/20 above the actual 0.75 ownership cutoff. Report both.
- **Quiz — `master_6_5.py:2900–2993`** Keys correct. Constant `d` earns 5/15. Picking the widest bounded interval earns **8/15** without understanding anything. Q3’s mean is safe, but one seed crosses 0.97. Specify absolute correlation in Q4–5.

**Checked:** R9, original 1.2 exercise, all four figures, saved outputs, RNG and shuffle probes, wrong implementations, 123 passing CPU tests. Peak RSS under 1 GB. No edits or GPU rerun.