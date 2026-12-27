# Astra 6.3 Ultra on 9.3, 2026-12-27, commit 2ea87423c

**8/10 — Merge after small fixes.** The ringed two-person map is an excellent ARENA-style payoff, but the conclusions still outrun the controls.

### Must fix before merging

1. **TEXT/TEST — `master_9_3.py:1298–1302,1380,2409–2410,2605`.** The positive control convincingly rejects nearest-line copying. Every story follows A–B–A, though. A fixed-position reader passed `tests.py:179–203` without consulting `needs`. Matching names also suffices for line 3. Restrict the conclusion accordingly. The .38 breakdown is correct (18/64 match the planted subtotal, six unexplained, zero recombinations), but matching doesn't establish the mechanism. The summary and Q1 reveal contradict this exception.

2. **TEXT/TEST — `utils.py:123–141,181–185`, `master_9_3.py:509,584–586,2625`.** Choose the option nearest **30 × GCD of option differences**. This scores 17/96 against Qwen's 15/96. Across 64 fresh seeds it scores 14.2% on five-step and 15.5% on one-step stories versus 12.5% chance. Modest, reproducible leakage. Score this baseline and soften the inference. Retained ranks also occur 9–13 times, despite the balance claim.

3. **TEXT — `master_9_3.py:835–836,2388,2354,2406`.** Random guesses change with probability 99.5%, not invariably. Line 1→4 actually reads .01. The hint/placebo result (15 versus 14, eight overlapping) supports no clear difference, not equivalence.

4. **TEST — `tests.py:99–118`.** Checking only the first and last subtotals passes `rereads_everything`. Add Lena's edited second subtotal 20 followed by clean line 3. Expected closing number 9, shortcut returns 3.

### Optional

- **CODE — `master_9_3.py:1224,2680,2735`.** Counterbalance A–B–A with A–B–B, exclude missing Q1 numbers, and compare the same target in Q4's figure.
- Quiz keys correct, constant-letter maximum 4/13. Length alone solves Q3. Main swaps are sound. Experimental seeds are distinct, with deliberate dataset reuse and deterministic letter schedules.

**Checked:** upstream 1.2, R9, exercises, all eight figures, 19 matching output blocks, CPU generator and wrong-solution probes. No edits, GPU run or preservation audit.