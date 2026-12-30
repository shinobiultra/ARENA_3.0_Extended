# Astra 6.3 Ultra on 6.4, 2026-12-30, commit 976404200

**8.6/10 — Merge after the small fixes below.** The new two-panel figure delivers the lesson’s aha moment in seconds, and the stronger neuron baseline teaches excellent experimental instincts, but several conclusions still outrun their measurements.

## Must fix

1. **TEXT/TEST — `master_6_4.py:1225–1270, 2311`.** “The directions are the same, so the difference has to be in the switch” is false. I checked the released weights. The typical pair has reading/writing cosines 0.936/0.962. Even at identical write lengths, its vectors differ by 28% of their length. The swap also deduplicates neurons. Say the switches *could explain part* of the loss. The reported 29% is a median conditional on feature activation. The plot clips negative GELU writes to zero, so label its horizontal axis accordingly (`utils.py:320`).

2. **TEXT/TEST — `master_6_4.py:1328–1334, 1371, 1861`; `utils.py:306`.** Say **“With a twin, the median is one in every bin.”** The strongest comparison is compelling — 17/23 versus 15/86 — but the experiment compares broad effect ranges and tests the loudest neuron, which needn't be the twin. The first bin includes negative recovery, where even the average MLP wins. Qualify “equal effect” and “does next to nothing.” The 426 positions contain 20 occurrences of the same licence feature. Report that dependence, ideally check the result without it.

3. **CODE — `tests.py:88–114`; `master_6_4.py:1181, 1537`.** I passed `closest_match` with column-shaped partner indices, Python-list indices and int16 indices. The column broadcasts into a 24,576² matrix. Worse, the repository’s explicitly accepted int32 alternative fails `index_fill` downstream. Restore exact `(N,)` tensor checks and convert valid integer indices to `long` before use.

4. **TEXT/TEST — `tests.py:135, 166–182, 277–279`.** Confirmed passing wrong solutions include feeding `text.y` through the encoder, sampling exclusively from the middle half of neuron ranks, and returning `None` for training activations. Give the recorder distinct inputs and outputs, check rank coverage, and compare activations in both modes. A legitimate locally seeded random generator fails the cross-seed check. Explicitly require use of the caller’s RNG.

5. **TEXT/TEST — `master_6_4.py:1144–1170, 1899, 2160`.** The 13% and firing rates use filtered features, while the top-32 comparison uses all features. I counted 2,423 twins unfiltered versus 2,414 filtered. Q1’s displayed diff likewise uses the wrong population. Name the denominators and use `feature_match` in Q1. Frequency alone predicts roughly 67% of filtered firing events belonging to twins, so 62% among loud slots needs no special loudness explanation.

## Quiz

All keys and saved reveals agree. **e/c/d/a/b**, respectively **0.80/0.67/0.65/−0.40/0.42**. Nearest edges are 0.30/0.07/0.20/0.50/0.13 away. Best constant **3/14 (21.4%)**. Uniform guessing expects 2.8/14. Repeating comparison values earns 5/14. Choosing the widest interval within [0,1] earns **8/14**.

Q1–3 have good reasoning routes. Q5 plausibly rewards partial-repair reasoning. Q4 lets someone predicting zero earn full credit for a dramatic negative result. Move its first edge below zero. At `master_6_4.py:2072`, the all-feature score is intuition, not an upper bound.

## Optional

- `master_6_4.py:101, 427`: 19 additional places, since the original appears among the 20.
- `master_6_4.py:980`: warn against materialising candidate vectors. The accepted brute-force implementation needs 144 GiB for Q2.
- The swap’s perfect replacement scores 100% repair, omission 0%. Random replacement has no guaranteed score. The observed −10% control is informative.

**Verified** against 1.2’s logit-attribution exercise, R9, the three-commit diff, all seven figures and all 16 expected-output blocks. Ran CPU mutation probes, cached-weight checks, 92 focused tests with plotting imports stubbed, and preservation audit (500 files passed). Read the executed notebook without rerunning training or GPU inference. No changes made.