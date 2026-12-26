# Fable review of 5.5

**5.5 State Tracking — 8/10. Merge after named small fixes** (none needs retraining).

All line numbers are in `/home/bitwise/Documents/ARENA_3.0_Extended/.claude/worktrees/fable-438/infrastructure/chapters/chapter5_modern_architectures/master_5_5.py` unless marked. Probe numbers are from seed 5 in the cached models, on the page's test strings.

**Must-fix, changing code cells or results**

1. **The exact flip is never run on the whole model, and its control cannot fail where it is run.** `sign_experiment` keeps one number (`only=[number]`, :1352). The readout then passes through `backbone.norm` (`mamba_backbone.py:347`), which the page never mentions, so size is normalised away.
   - With only no. 488 kept and scaled by 0.3 to 1000, accuracy stays 1.000; ×0.1 gives 0.999, ×0.01 gives 0.946.
   - So "pushed the other way" (about 3× size) had no way to fail in that panel. The claims at :1451, :1766 and "strongest evidence" at :1533 overstate it.
   - :1533 also compares pushes in memory units (117 vs 374), not in what the readout sees.
   - Fix: add a whole-memory flip cell. My results (accuracy after position 32):

   | Flipped at position 32, all 512 present | Accuracy after |
   |---|---|
   | no. 488 | 0.044 |
   | no. 489 alone | 1.000 |
   | all 8 numbers of channel 61 | 0.000 |
   | all 504 numbers outside channel 61 | 1.000 |
   | 100 random numbers outside channel 61 | 1.000 |

   This is size-preserving in both directions and should replace "erased in the other 510".

**Must-fix, text only**

2. **The "copies" are one channel** (:991, :1116, :1119). No. 488 to 495 are the eight numbers of channel 61 (488 = 61×8), and 7 of the top 10 delayed-agreement numbers are in it. They share one gate and one input, so they are not independent copies. Say "one channel of 64".
3. **State the simpler explanation** (:1447, "never finds out"). In a one-layer Mamba the multipliers and added terms depend only on the last three tokens, never on the memory. An edit therefore propagates as Δh × ∏a; for no. 488 mean |a| is 0.985 and |b|/|h| is 0.028. Inversion without recovery is forced by the architecture, and the prediction option "the model recovers" could only happen through leak.
4. **Same point in section 4** (:2107). The plain Mamba's recovery after the swap is explained by ordinary forgetting (multipliers in (0, 1)). The page's guess of "unambiguous evidence" is not needed and not tested against it.
5. **Unexplained seed gaps.** Parity uses seeds `[0, 1, 4, 5, 6, 7]` (:436) and signed brackets `[0, 3]` (:1813); the cache holds only these. This reads as selection. Explain it, or use contiguous seeds (that would change results).
6. **Training times** (:133) should be labelled as estimates.

**Your three questions**

- **(a) Aha figure.** Yes: the top row of `one_sign.png` (green turns solid red at one line, the control stays green) reads in seconds. Stronger would be the same picture for the full model: "8 of 512 signs flipped, all wrong" beside "the other 504 flipped, all right".
- **(b) Where the bit is stored.** The evidence supports "the readout takes the sign of channel 61, dominated by no. 488". It does not support "one number", nor "size doesn't count" as a tested claim. The unruled-out simpler explanation is point 3 plus the norm: a sign readout with a near-lossless linear recurrence predicts every result in section 3. Q2 of the quiz (C = 0.203) is the only place size is really probed.
- **(c) The 19 models.**
  - Keep: 1 plain and 6 signed on parity (the six seeds are the lesson's honesty), and 4 plain on brackets (three of four fall below the rule, which is the point).
  - Cut: the 2 signed bracket models (no claim rests on them).
  - Cut or redo: both Transformers. Each is one seed, and the failure is blamed on an untested position code. If cut, the title over-promises; the alternative is a fair run.
  - Reduce: mod-3 from 4 to 2 (it feeds one quiz bar).

**Optional**

- `one_sign.png`: the legend sits on the guessing line, the flipped and erased curves coincide, and red/green is not colour-blind safe.
- `quiz_runs.png`: the "seed 3" and "position only rule" labels collide.
- The minus-sign filter halves the data for the flip needlessly (flip on strings without a minus sign: 0.001).

**Checks that passed**

- Tests caught all four wrong solutions I tried: push = 3a; flipping `a` but not `b`; whole memory kept; within-endings replaced by plain agreement.
- Quiz rule R7 holds: the key is a, ranking, b, e, c, so a constant letter earns 3 of 18 points.

**Ran:** one 5-second CPU probe on the cached models, copied read-only from the `impl-438` worktree; script at `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l55/probe.py`.

**Only read:** intro, training cell, all of section 3, the answers of sections 2 and 4, the quiz and key, and all 9 PNGs.

**Not done:** exercises of sections 1 and 2 in detail, the bonus, the page `.md`, the notebooks, `tests/test_lesson_5_5*.py`, and the comparison with 1.2 (not opened).
