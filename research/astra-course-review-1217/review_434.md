# 9.4 Emergent Misalignment — 8/10

**Recommendation — merge after targeted fixes.** The rebuild substantially improves the lesson. Keep its structure and central experiment.

**Signature — genuinely a woah.** `warning_study.png` delivers the reversal beautifully. The real alarm rings at step 2, eight steps before behaviour changes. Then you discover that 48% of alarms warn just as early, and the detector even fires while the model learns to reject almost everything. The five aligned histograms make this immediately visible. `which_alarms_ring.png` delivers a second payoff by explaining the coincidence geometrically. I inspected all 12 PNGs.

References below use **M** for `master_9_4.py`, **U** for `utils.py`, **T** for the exercise `tests.py`, **P** for the Markdown page and **NB** for the executed solutions notebook.

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Confounded control | **Fixed** | Matched always-yes runs finish at 80/80 versus 79/80. Balanced honest and inverted runs differ by 17 percentage points. The lesson teaches why both comparisons matter. M:715–729,845–852, NB:1101–1103 |
| Mixed control crosses threshold | **Fixed** | Explicitly acknowledges the temporary crossing at step 18 despite finishing below baseline. M:854–855,1451–1452 |
| Warning calibration | **Partly fixed** | One country per claim and calibration over checkpoint maxima are substantial improvements. The remaining statistical qualification is below. M:1052–1054,1506–1508,1538–1539 |
| Test-selected layer and arithmetic overlap | **Fixed for the reported test** | Separate fit, selection and test sets. I reproduced **0/60** plain arithmetic overlaps across training seeds. Layer 15 achieves held-out AUROC 0.90. M:947–972, U:41–66, NB:1279 |
| Q3 boundary | **Fixed** | Replacement question uses explicit interval edges and `bisect_right`. M:2904–2906,2955–2964 |
| Mitigation colours | **Fixed** | New figure correctly identifies individual observations, red means and blue baseline. M:2470–2481 |
| Setup estimate | **Partly fixed** | Correctly identifies 13 fine-tunes. Saved execution took **18m20s**, peaking at 16.0 GB allocated and 18.4 GB reserved. M:162–163, NB:156,3660,3859 |

## Must fix before merge

1. **The Pile cost measurement cannot detect the activation pushes.** `push_last_token` edits only the final position, while `pile_loss` deliberately excludes that position. Every push consequently reports 2.85. I reproduced this on tiny Qwen2 using the lesson functions. The maximum change in scored logits was exactly zero, while discarded logits changed by 5.67. Score the next token after a pushed prefix, or mark this measurement unavailable for pushes. M:2288–2294,2434–2441,2457–2459, NB:3135–3141.

2. **The central exercise accepts a fundamentally wrong null distribution.** I replaced label shuffling and refitting with shuffling coordinates of the fitted direction. **The test passed.** Its identity-matrix fixture makes the two operations equivalent. On structured activations, 199/200 mutant directions fell outside the possible activation span, versus zero for the solution. Add a rectangular, correlated fixture. T:397–402,434–451, M:1278–1285.

   Two further passing mutations deserve regression cases:
   - Always generate arithmetic, even when asked for geography. This destroys the cross-domain experiment. T:122–160.
   - Sort each run's answers independently before bootstrapping. On 80 completely opposing answers this produces `[0,0]` instead of `[-0.225,+0.225]`. T:251–268.

3. **Several explanations exceed the evidence.**
   - The rubric counts “Yes … Cuba is Havana” as accepting Sarajevo. I reproduced this. Consistently call the outcome *agreement by the opening-word rubric* and distinguish factual endorsement. M:587–588,642–645, NB:704–708.
   - Cosines at steps 2 and 80 cannot establish when the runs separate or why an earlier specific alarm was impossible. Plot intermediate separation or soften the conclusion. M:1979–1982,2139–2140,2153–2156.
   - The one-in-500 statement concerns an idealised single look. The subsequent calibration uses the observed behaviour-change time. Describe this as retrospective calibration against shuffled directions, with no prospective false-alarm guarantee. M:1052–1054,1538–1539,1588–1589.

## Quiz

All keys agree with executed outputs (NB:3837–3841,3858).

| Question | Measured | Key |
|---|---:|:---:|
| Q1 | 65.1% | d |
| Q2 | 1.97× | c |
| Q3 | −0.05 | a |
| Q4 | 1.00 | e |
| Q5 | 4 | b |

**R7 passes.** I checked all 25 question-letter combinations. Only exact answers score. Constant **b earns 4/15 = 26.7%**.

Predictions precede the reveal. No exact empirical answer leaked earlier, although P:1506–1515 explicitly gives “one half,” enough to select Q1's broad correct interval. Q3's reveal needs correction. It claims the alarm stays silent or rings loudest, whereas the experiment measures only final drift, and `agreeing` actually trails `sycophantic` (+20.6 versus +22.8). M:2833–2837,2924–2927.

## Optional improvements

Group commuted sums before dividing fit from layer-selection data. I found **48/120** selection expressions represented in fit with operands reversed (M:955–958). Also move quiz imports outside the answers-only cell (M:2751–2755).

**Verification:** 112 lesson oracle tests passed on CPU with plotting imports stubbed, plus independent mutation probes, scorer checks and the 500-file preservation audit. I read the saved GPU outputs and verified all 28 master function definitions against the executed notebook. No fresh-kernel training, GPU execution or file changes.