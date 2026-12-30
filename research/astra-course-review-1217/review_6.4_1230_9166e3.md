# Astra 6.3 Ultra on 6.4, 2026-12-30, commit 9166e3f6c

**7.5/10 — Rework before merging.** The opening, the two-way matching figure and the collapse from 147 neurons to 42 are excellent ARENA moments, but the experiment answering the title still awards misleading wins, and several conclusions outrun their measurements.

All unqualified line numbers below refer to `master_6_4.py`.

## Must fix, in order

1. **CODE — :1280–1329. The experiment answering the title needs a zero-neuron baseline.** It computes KL for the average MLP, then ignores it. In the earlier `anchors.pt` run, 61/426 features did no better than the average. Those account for 45/180 apparent one-neuron successes. Restricting to features recovering at least half the damage gives **17/23 versus 15/86** one-neuron successes. That's a much stronger surprise. Show the zero bin and this conditional comparison. Say “first tested count”, since the ladder skips counts and is nonmonotonic. Also correct the selection description. `controls.py:131–148` selected 426 of 21,302 eligible alphabetic word positions, across 227 passages, not 2% of all positions.

2. **CODE — :762,1157–1163,1952–1958,2151–2163. Q4 replaces inconsistent populations.** I verified 2,128 neurons removed but 2,423 features inserted, nine outside the firing filter, six paired with neurons still present. Use the same eligible pairs on both sides and regenerate the key. Forward and reverse swaps also change centering and sparsity. Drop the claim that only direction changes. Recompute Q1’s `smaller` inside the key cell, since skipping the optional reproduction leaves the SAE values from :1613.

3. **TEXT/TEST — :1512–1573,1632–1649,2302.** The SAE reading the MLP’s output is explained clearly. The write-only comparison is fair. The joint comparison asks different questions, and alignment alone cannot establish that the SAE isolates a neuron's contribution. At 0.5, 8.1% versus 14.5% are **feature fractions**. Actual neuron coverage at 0.7 is 1.4% versus 19.2%. Correct “half as many neurons” and qualify the Gemma comparison using [Appendix G](https://arxiv.org/html/2610.24521v1#A7). Use identical firing filters for plotted controls.

4. **TEXT/TEST — :856,1068,1264–1268,1364,2244.** All features aren't a ceiling. Earlier `controls.log:55,64` gives 0.697–0.700 versus 0.719–0.728 for 32 oracle-selected features. Label earlier measurements explicitly. One of the three swap samples contains the notebook sample. Matched twins average 1.64 versus 1.63 overall, hardly “the louder ones”. Call them length-matched. Matching individual lengths still leaves aggregate writes unequal (5.4 versus 6.3, `own.log:111`). The 30% write-ratio provenance remains unverified.

5. **TEXT/TEST — `tests.py:46–66,73–129,133–215,234–259`.** Confirmed accepted mistakes include normalizing model weights in-place, deterministic rotating “random” neurons, transposed neuron writes, zero-gain greedy additions and detached reconstructions. Add input snapshots, rectangular dense weights, two seeds, an exact zero-gain case and backward checks. Valid `mlp.act_fn` implementations fail the mock. Valid Python scalar bias contributions fail both tests and :1765. Support them or specify tensor returns.

6. **CODE — :683–718.** The visible plot title gives away the second prediction. Move it into the plotting helper and hide the numerical follow-up until after prediction.

## Optional improvements

- **Science.** The 13%/69% result is genuine. Perfect one-copy-per-neuron coverage with unmatched extras gives 16.6%/100%. Random directions give approximately 0%/0%. Randomly allocating 2,414 matches already covers 54.4% in expectation. Teach that distinction.
- **Quiz.** Saved keys **E C D B A** are comfortably inside their intervals. Best constant earns 3/14, copying starting values 2/14, descending letters 8/14. Q2 is effectively copyable from 92/426 = 21.6% in the earlier figure.
- **Path.** Surprise arrives in exercise one. All six figures work, especially the two knots. Replace the nearly dictated `forward` exercise with implementing the write-only comparison. Three hours is plausible but tight, with 140 scheduled exercise/quiz minutes and 4m24s recorded computation.

**Checked read-only:** R9, upstream 1.2 and logit attribution, exercise notebook before solutions, page, executed outputs, six PNGs, earlier logs and tensors. Ran eight focused CPU tests, mutations, matching and quiz checks. All 16 expected text blocks matched. No training, fresh kernel, preservation audit or edits.