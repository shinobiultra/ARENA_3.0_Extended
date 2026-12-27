# Student walk through 14.2, 27 Dec, commit 92fcda1ac

**14.2 walk: no blockers.** All 10 exercises that have a test passed on my first real try, and none of my correct solutions was rejected. Cell numbers refer to the exercises notebook. Notes and scripts: `/home/bitwise/.cache/arena-lessons/scratch/walk_142_1227/`.

**Fix before merge (text)**
1. **Cell 26:** "Can you find it in this table?" is answered "No", but the table shows the ball. Row maxima are at columns 0, 1, 4, 5, 6, 10, 10, 12; the ball is at 0.6, 2.2, 3.8, 5.4, 7.0, 8.6, 10.2, 11.8. Say "barely: about 10% above a background that moved everywhere".
2. **Cell 64:** "The moving part is a warning sign" misleads. It is 41% of the contrast here (0.221/0.544), against 37% for the visible ball. The shuffle control does not catch this cheater; say so.
3. **Cell 143:** the batch target's lazy loss starts near 0.25, but cell 133 promises about 0.8 whenever the spread is far above 0.001. Nothing explains it. My guess is that most places have no ball in most clips.

**Test gaps (`tests.py`)**
- 249: an encoder without the final layer norm passes.
- 292: one mask token per place passes, though the text asks for a single shared one.
- 376–377: `features()` returning the context encoder passes. No cell uses `features()`; drop it or test it.
- 75 fires before 81, so a `min_gap` mistake is reported as "calibrate the detector". Swap them.
- `scan_speeds`: summing instead of averaging gets the interpolation message.
- Ghosts, same-speed, the Part 4 training run and `train_and_watch` have no test.

**Would change code or results (optional)**
- Q4 reveal: add a baseline that ignores the input. My idealised estimate, not a trained run, is about 1.9 columns off for frame 3 and 0.55 for frame 7. So 0.49 is real tracking, but the quoted 0.42 for frame 7 proves little.
- `bar_futures` figure: no legend for its three paths.

**Spoilers:** nothing serious. Cell 137 names both reasons a loss can fall just before the exercise that should reveal them.

**Best moment:** the signature figure, readable without text. Close second: the refitted detector that passes on held-out scenes (0.544), then fails at equal speed (0.070).
**Weakest stretch:** the start of Part 5, two build exercises far from the ball. The training figure (12 curves) needs its text.

**Real surprises:** the encoder trace ends (I bet "stays"); a 5% ghost scores almost like a full ball; only one of ten mask tokens is trained; the layer-target model ends worse than a constant.

**Quiz: 7/12**, answers written before `--key`. I never opened `quiz_runs.png`.

| | Mine (confidence) | Key | Answerable without the lesson? |
|---|---|---|---|
| Q1 | moves (80%) | moves | Yes, the default guess |
| Q2 | d (40%) | d | Only as a guess; the lesson gives little evidence |
| Q3 | d (45%) | c | No; the lesson never separates the two cues either |
| Q4 | b (45%) | a | No |
| Q5 | e (65%) | e | No; needs the paper exercise |

**Ran:** the 10 tested exercises plus about 40 wrong variants. My same-speed, Part 4 and `train_and_watch` code ran on toy data only.
**Didn't run:** the ghosts code (sketched only), any real model, GPU work or full training; those results come from saved outputs. "Find a test" was answered on paper.

**Where my walk was not clean:** I saw the `matched_paths` solution before coding it. I had also read the summaries of Parts 1, 3 and 5 before some predictions: the hidden-ball contrast, the ball in front of the bar, and the Part 5 training. I read `utils.py`, whose docstrings reveal Q1's setup but no results.
