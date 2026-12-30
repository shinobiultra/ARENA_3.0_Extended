# Astra 6.3 Ultra on 5.6, 2026-12-30, commit e108306b8

**8/10 — Merge after the fixes below.** The rebuild delivers a genuine interpretability investigation, with a superb visual payoff, but the lesson still claims to distinguish two mechanisms that its experiments cannot separate.

## Must fix, most serious first

1. **TEXT — `master_5_6.py:1972–1976,2135–2144,2161`.** The new attribution genuinely establishes negative old-value logit evidence. It does **not** rule out “louder for some.” I constructed a counterexample on the actual 2,048 sequences. Give each key a random ±1 vector \(h\), set \(h_C=0\), and write
   \[
   (0.5-0.45h_A)(3e_C+h).
   \]
   Only the amplitude depends on A. With readout \(4\,\mathrm{LN}(e_A+e_C-0.5h+\text{write})\), the transplant produces a **−2.37 diagonal, +0.16 elsewhere, accuracy 1.00 → 0.762, and 27.5% negative direct attribution**. The direction never changes. Normalization needn't lower every competing logit either. Say the models offset 18–44% of the original write's direct logit evidence. Leave state erasure and directional correction open. **CODE** if retaining the stronger conclusion — transplant the donor direction at the recipient's original norm, and separately transplant only its norm. This would make an excellent final experiment.

2. **TEXT — `master_5_6.py:2065–2069,2144`.** The −2 push isn't independently worth half the lead. In seed 1, A rises 1.35 while C falls 0.53. Together they remove 1.88 of 3.70. Attribute the loss to the whole transplant. Hiding every first-layer read establishes pathway dependence.

3. **TEST — `tests.py:284–302`.** All three previous transplant mistakes now fail. But the new affine oracle accepts discarding every other write from **both** runs and comparing only the two isolated update vectors. I measured up to 0.203 logit error on an actual untrained two-layer model. A nonlinear toy readout \(z+0.1z^2\) rejected this mistake and all seven existing mutants.

4. **CODE — `master_5_6.py:1873–1883,1933–1934`.** A correct transplant without `no_grad` passes the test, then crashes at `.numpy()` when drawing the signature figure. I reproduced it. Supply `@t.no_grad()` on the exercise stub.

5. **TEXT — `utils.py:267–270`, `master_5_6.py:2069`.** In 138/2,048 control sequences the changed untouched fact occurs *after* the transplanted write, forcing zero effect. The remaining controls average 6.57 writes earlier versus 4.35 for red. Qualify the specificity claim, or match preceding donors by lag.

## Optional

- **TEST — `tests.py:6–16,64–93,112–128`.** Using `q @ q.T` instead of `q @ k.T`, ignoring RWKV norm affines, and detaching linear-attention inputs all passed. Add unequal queries/keys, nontrivial affines and gradient checks.
- **TEXT — `master_5_6.py:1631,2490,2655,2882`.** The 4,096-sequence result has no executed cell. Block 4 differs by 2.13e−4, exceeding the stated maximum. Q3's table mislabels the baseline width.

**Learner.** The 14 exercises flow much better. Overwrite appears immediately, the derivation earns its place, and `old_value_maps.png` communicates the surprise within seconds. The shuffled control is repaired. A perfect reader scored 0.481 replaced and 1 untouched, against uniform guessing's 1/16.

**Quiz.** Keys `e,b,d,e,a` are correct. Constant `e` earns 5/15 (33.3%), random expectation 3/15. Q3 spans .789–.802 and Q4 blocks .906–.928. Q5 fixes the lookup leak, though every layer's half-life falls below 100. Recognizing Q2's demonstrated tie and Q5's short half-life, then guessing `e` elsewhere, earns 11/15.

**Verification.** Read the diff, prior review, R9, 1.2 ablation exercise, learner notebook, executed outputs and all eleven figures. Ran 41 focused checks with plotting stubbed, CPU counterexamples, mutations, Q1/2/4/5 and pinned preservation checks on 500 files. Q3 replay timed out. No edits or fresh-kernel run.