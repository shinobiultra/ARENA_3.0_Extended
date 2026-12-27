# Astra 6.3 Ultra on 5.5, 2026-12-27, commit e27999cc1

**7.5/10 — Rework.** The delayed-parity discovery and single-channel intervention are excellent ARENA material, but the lesson teaches an incorrect mathematical conclusion and misses a particularly revealing baseline.

### Must fix, most serious first

1. **TEXT/TEST — `master_5_5.py:1470–1474,1915,1937`**. The derivation proves that the *difference* between two trajectories propagates multiplicatively. It does not prove that their signs remain opposite. Start at ±1, take \(a=.99,b=2\), and both become positive immediately. Likewise, a plain Mamba's **multipliers** cannot change sign, but its memory can. Correct the derivation and summaries. Make persistent inversion the empirical discovery. The saved run has 509/512 strings entirely wrong afterward, not 512.

2. **CODE — `master_5_5.py:824,1369,1397–1407,1440,1489`**. Channel 61 contains the four largest coordinates. Flipping 504 other coordinates preserves total state norm but needn't produce a comparable *perturbation* norm. The random draws explicitly exclude channel 61. Add random-direction edits matched per string to \(2\|h_{61}\|\), as requested by `syllabus.yaml:120`. Compare against simply selecting the largest channel. Remove the unsupported claim about 488's readout weights and the claim that normalization makes a size experiment impossible. The direct input contribution survives (`mamba_backbone.py:80–84`).

3. **CODE — `master_5_5.py:1801–1858`**. Equal accuracy does not establish identical answers or inversion. Seed 6 scores .961 untouched and .143 with everything flipped, so at least 10.4% of answers **didn't** invert. Measure paired disagreement with untouched answers alongside accuracy. Define what qualifies as enough channels. For a perfect single-switch model, targeting its channel gives zero accuracy, while flipping \(k\) uniformly random channels gives expected accuracy \(1-k/64\).

4. **CODE — `master_5_5.py:2043,2149–2151,2297`**. The four-token rule also gets position parity. On the exact evaluation strings I measured **66.2% without it, 91.6% with it**. Better still, a ten-token rule with position parity scores **98.95%**, matching the best Mamba's 98.9%. Find adjacent identical brackets, infer depth there using position parity, then count forward. Otherwise guess depth 1 or 2 according to position. Add this comparison and label the information available to each rule. This is another excellent learning moment.

5. **TEXT/TEST — `tests.py:208–227,295–311,372–410`**. I confirmed that zero-threshold delayed agreement, floating-point correctness masks, ignoring position parity, and dropping every added term after transplantation all pass. Float masks subsequently crash `~after`. Dropping additions changes 61 answers with `drift=.8`. Add shifted detector values, a Boolean dtype assertion, position-dependent labels and a nonzero-drift swap oracle. The edit tests correctly reject scaling only the multiplier or editing only the displayed position.

6. **CODE — `master_5_5.py:2433,2597`**. All five saved runs support **a, B=D<A<C, b, e, c**, with minimum interval-edge clearance .048. Best constant earns 3/12 (25%). But guessing chance on Q3 and Q5 earns 6/12. Q5 even accepts the lookup's construction-fixed .500, since its alternating predictions get exactly one of each pair right. Change Q5's correct interval to [.28,.42).

### Optional

- **TEXT/TEST — `master_5_5.py:298,306,1540–1544`**. The affine-map exercise is trivial. Combine it with the proof. Move the small-memory prediction before explaining which strings should fail.
- **TEXT/TEST — `master_5_5.py:814,1008,2522,2563`**. Correct 51.5% to 51.6%. Above-mean agreement isn't literal sign agreement. Perfect agreement scores 1, independent noise averages .503 after folding, and the best of 2,048 independent noise candidates averages .513. Q2's .499 contradicts perfect alternation. Q5's best model beats .664 with .685.
- **CODE — `master_5_5.py:2194`**. Handle final-token swaps. The empty suffix currently crashes.

**Checked:** R9, original 1.2 ablation exercise, learner notebook in order, page, backbone, tests, saved outputs and all ten figures. `one_channel.png` delivers the payoff instantly. Ran 43 focused passing tests and short CPU counterexamples. No retraining, fresh-kernel run, preservation audit or edits.