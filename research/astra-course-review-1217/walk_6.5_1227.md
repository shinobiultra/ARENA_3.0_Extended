# Student walk through 6.5, 27 Dec, commit a47e597ad

**6.5 student walk. No hard blocker; two test gaps to fix before merge.** `master` = `infrastructure/chapters/chapter6_sparse_feature_methods/master_6_5.py`.

**Test fixes**
1. `tests.py:163`: `test_match_planted_features` accepts a solution with no guard for a never-firing latent (it returns nan). That student fails much later in `test_calibration_point`, with the misleading "Choose the latent that tracks the planted amplitude best". Fix: add an all-zero column to `z` in the test, and mention the guard at master:850 (only the closed hint has it).
2. `tests.py:400`: `test_calibration_point` accepts `fires > 0` and `fires >= 1000` in place of `MIN_FIRES`. Fix: add a ratio-1 latent that fires about 20 times, and one that fires a few hundred. It also accepts ignoring `N_MATCH`, which on the real data means about 9 GB of amplitudes.
3. `tests.py:159` rejects a correct `decoder_norm_ratio` that still carries gradients. The message is clear, but the page never asks for this. Fix: say "detached" at master:764.

**Confusions (text fixes)**
- master:1886–1928, BatchTopK: the text says L1 inflates ratios, then the numbers show no difference (width 0.028 vs 0.026) and a much worse FVU (0.484 vs 0.268). The only comment is inside a closed answer one section later. Add a line under the cell.
- master:1533 asks which result breaks first and never answers. In my runs it was the removal test: with 24 latents the ratios stay right and AUC is 0.92, but removal takes out only 28%, probably because of duplicate latents. Worth a closed answer.
- master:726 says "about two latents"; the output is 2.51, and master:1194 says two and a half.
- master:1295 says MSE 1.69e-04; the saved output prints 1.71e-04.
- master:2873: the median shares don't add up to the median total (0.82 vs 0.87). Say that medians needn't.
- master:2920: the summary omits the main surprise, that a ratio near 0.5 is mostly the starting value.

**Spoilers:** none serious. master ~1850 (displacement) hints at the control's result.

**Best moment:** the base-against-base control. Two decoders trained on identical data end up nearly orthogonal (cosine 0.04), so "0.5" doesn't mean "shared". Close second: on the real pair the top difference direction misses a strength-0.2 plant (0.037) that the crosscoder finds (0.985). I had predicted the opposite. The calibration figure is strong, but "blind" and "informed" need the text.

**Weakest stretch:** the latent-scaling introduction (from master:2717), a wall of text about labels the lesson then doesn't use. BatchTopK is second.

**Quiz: 12/15**, answers written before opening the key. No code change needed.

| Q | Mine | Key | Answerable without the lesson? |
|---|---|---|---|
| 1 | e | e | Yes, from the ratio's definition |
| 2 | c | c | Mostly; c is by far the widest interval |
| 3 | e | d | No. Fair miss: I overlooked the lesson's 0.93 ratios |
| 4 | e | e | No |
| 5 | a | a | No, but Q3 and Q5 share intervals, which hinted at different answers |

**What I ran:** all 13 coding exercises, on CPU. Twelve passed first time; `decoder_norm_ratio` took two tries (item 3). I ran Parts 1–3 in full and they match the saved outputs, apart from small differences in the random-removal draws. For Part 4 I ran only the toy tests; its real results are from the saved outputs. I answered the no-code exercise in my notes. I didn't run the bonus or the quiz reruns.

**Caveats**
- Notebook cell numbers shift by 3 between exercises and solutions late in Part 4, so I saw the random-direction control before predicting it.
- `readnb.py` cuts long outputs, so I couldn't check "11 of 12 runs" in the calibration answer.

Notes, scripts and mutants: `/home/bitwise/.cache/arena-lessons/scratch/walk_65_1227/`.
