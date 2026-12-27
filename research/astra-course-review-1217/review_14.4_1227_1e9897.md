# Astra 6.3 Ultra on 14.4, 2026-12-27, commit 1e9897c4c

**7/10 — Rework.** The amplitude-swap experiment and successive attempts to break the motion benchmark are excellent teaching, but the final benchmark still admits a perfect shortcut, and several conclusions outrun their controls.

### Must fix

1. **CODE — `master_14_4.py:1872–1874,1947–1957,2017`**. The strongest missing baseline is the learner’s own ±4-row matcher applied independently to columns `[0:16]`, `[25:39]`, `[48:64]`. Using the lesson’s cached MNIST digits and renderer, I recovered **2,400/2,400 triples, zero pixel error**, across all eight patterns. MC-JEPA gets 93%, 1.99 pixels. Add this baseline and limit the conclusion to recovering local translations. Independent random signs give 12.5%, 4 pixels. The left-only shortcut gives 25%, 2.67 pixels in expectation.

2. **CODE — `master_14_4.py:1947,1968`**. The “two patterns” comparison supplies only `up_down_up`. A constant answer scores 100% without looking at anything. Include the reversed clips and labels. This also explains 85% here versus 86% in the genuine two-pattern comparison. At `:1649–1656`, rename “at best” to “least-squares fit” since the displayed error is absolute.

3. **TEXT/TEST — `master_14_4.py:983,1009–1037,1107`**. “Drops” the quiet wave is false. Fast-frequency errors are 0.379, 0.292 and 0.248 against 0.378 untrained. The amplitude swap also changes training **and** evaluation data, and random features favour the louder wave too. Say preferentially encoded. To establish learned preference, cross both trained encoders with both evaluation distributions. Normalised MSE gives 0 for perfection, 1 for the mean and approximately 2 for independent same-distribution guesses.

4. **TEXT/TEST — `master_14_4.py:1362–1370,1449–1452,2162,2195–2204`**. Shuffling changes both objectives. VICReg acts on the projector while collapse is measured before it. Neither identifies what caused the digit reading or establishes projector survival. Restrict conclusions to measured features. Contrast the small single-digit velocity difference with **93% versus 42%** on independent directions.

5. **TEST — `tests.py:34–107,115–128,157–216,256–301,330–346`**. I ran wrong implementations that passed: cosine across patches, discarded teacher positions, resetting the mask RNG every batch, reversed hidden targets, normalising by input width, broadcasting the first flow across the batch, and a 90% bootstrap interval. Even inferring leftward-column motion solely by negating another column’s velocity passes. Add token-dependent predictions, unequal latent/input widths, successive RNG draws, independent motions, distinct batched flows and a skewed bootstrap oracle.

6. **CODE — `master_14_4.py:513,829,1821–1824,2055–2099,2129–2136`**. The first learned phenomenon arrives after exercise five. The bootstrap solution appears before its exercise and again in its hint. Bring a small trained/random comparison forward. Have learners implement the complete three-column comparison and control themselves, matching R9’s depth requirement.

7. **CODE — `master_14_4.py:143,1470–1473`**. Saved execution took **31m32s**, exceeding `AUTHORING.md:253`’s 30-minute cap. Make two supplementary seed runs opt-in.

### Quiz and smaller corrections

- **TEXT/TEST — `master_14_4.py:2324–2335,2488–2489,2641–2642`**. All keys agree with saved runs and clear their edges. Best constant letter earns **3/11 (27.3%)**. Reusing original probe errors, guessing chance for Q2 and ranking alphabetically earns **9/14**. Q2 breaks this particular heuristic only. Thresholding the final height gap at 24 recovered 600/600 twice. Q5’s plotted error is approximately four, not twice the speed.
- **TEXT/TEST — `master_14_4.py:210–225,3334–3338`**. Narrow the universal stop-gradient description. [VL-JEPA](https://arxiv.org/pdf/2512.10942) trains its text encoder. The stored language totals cannot substantiate the paired interval, and zero exact matches are empirical.

**Keep `latent_map.png` and `swapped_map.png`.** The colour ordering flipping is the immediate aha moment.

**Checked:** ARENA 1.2’s activation exercise, R9, both notebooks, page, all nine figures and primary papers. Ran 69 passing CPU oracle tests with unused plotting/model imports stubbed, additional mutations, pixel baselines and quiz scoring. No edits, training, fresh kernel or preservation audit.