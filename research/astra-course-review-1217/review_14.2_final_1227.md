# Astra 6.3 Ultra on 14.2, second look, 27 Dec, commit fa8bfc485

**7.5/10 — Rework Part 4 before merging.** The closing figure makes the target swap instantly understandable, but the new independence check has a genuine data-generation leak.

### Must fix

1. **CODE — `master_14_2.py:2330–2333`, `utils.py:80–85`.** Both generators restart from the same seed. Scene heights, backgrounds and bar shades reproduce the random draws for bars, speeds and disappearance times. In clip 64 alone, background and bar shade encode speed and disappearance exactly. Using frame zero across the ordered batch, I reconstructed positions to **0.005 columns**. The predictor processes clips individually, so this doesn't explain its overall success. It does invalidate independence. Split the RNG streams, add a regression test and rerun Part 4 and dependent quiz results.

2. **TEXT/TEST — `master_14_2.py:2727–2749`.** The fixed-frame shortcut looks substantially closed. I reproduced 0.921, versus 0.936 using an analytic conditional median and 1.19 using the bar alone. Perfect prediction scores 0, nearest-column prediction 0.266, uniform random 4.47. However, frame-zero position plus disappearance timing achieves **0.420 rounded** from pixels. Teach this alternative explicitly. The evidence supports using temporal information, while leaving the mechanism open. One ridge fit also cannot establish linear impossibility.

3. **TEXT — `master_14_2.py:2597–2602,2729`.** The fixed control's missed 0.1 limit is disclosed, including −0.177. Explicitly identify the missed one-column threshold as prespecified too. Redrawing partners gives zero *in expectation* under ideal independence. Finite training can deviate, as the saved +0.001 demonstrates.

4. **TEXT/TEST — `master_14_2.py:2494–2521,2782–2786`.** A correct exercise submission can leave `test_pasts` undefined and break the payoff figure. Specify both required dictionaries and test their contents. Wrong-control wiring currently escapes exercise checks.

### Optional

- **TEXT — `master_14_2.py:3513,3762–3765`.** Q3 uses small predictors. Q4's shared speed permits single-frame extrapolation. Correct both explanations.
- Quiz keys and margins pass. Constant-letter maximum is 30%. Copying analogous lesson outcomes earns 7/12.

**Checked:** original 1.2, exercises, tests, all twelve figures, saved notebook and page. All 27 expected-output blocks match. Ran bounded CPU simulations and scoring checks. No GPU execution, full test suite, preservation audit or edits.