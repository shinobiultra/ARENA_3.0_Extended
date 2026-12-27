# Fable 5.2 on 14.4, 27 Dec, commit 1e9897c4c

**14.4 The JEPA Family: 6.5/10. Merge after the named fixes; fixes 1 to 3 need one GPU rerun.**

Part 2 is the lesson at its best: the arc, then the amplitude flip, is a real aha, and Part 3's "pass your own test without the skill" arc is good research training. The numbers I checked in the text match the saved outputs. What holds it back: one wrong conclusion, one missing baseline, and small exercises.

**Must fix, changing code cells or results** (lines in `master_14_4.py`)

1. **The video collapse check reads the wrong layer (1428, 2143-2162, 2204; also 1261, 1452).** VICReg acts on the projector's output, but spread and rank are measured on the encoder's pooled features, and the text concludes "nothing collapsed". In a short CPU run (200 steps, batch 32), dropping the variance terms took the projector output's spread from 0.238 to 0.0001. The encoder features went from 0.050 to 0.012, close to the lesson's 0.053 and 0.016. So the twin collapses exactly where the loss acts. Add the projector row and rewrite those conclusions: a better result than the current one.

2. **The final motion test lacks its strongest no-network row (1951, 1969).** The learner's own `leftmost_velocity`, applied to each digit's columns, scores 100% with 0.000 px error on independent-direction clips (rebuilt on CPU). MC-JEPA scores 93% with 1.99 px. The text reads as if the network wins where no network can; add the row.

3. **No exercise has the learner write a comparison with its control (Taste bar 16), and results arrive late.** The cell at 822 trains three models and prints nothing, directly after the prediction at 792; the first result comes after five exercises. Part 3 has one figure in 900 lines, at 1981, after six tables: no clip or flow is shown first (item 10). Suggested: print the probe errors at 822, make the amplitude swap (1010) the learner's exercise, and show one clip with its flow after training.

4. **The saved run took 31.5 minutes** (cell timestamps), over the 30-minute limit. Trim 1066 or 1469.

**Must fix, text and tests**

5. `tests.py:38` tests cosine on 2-D tensors only, so `F.cosine_similarity(p, q)` with its default `dim=1` passes and is wrong on token tensors (the Try-it cell uses `loss="cos"`). `tests.py:57` needs `core.teacher`, which the task (279) never names: a correct solution storing `self.target_encoder` fails with an AttributeError.
6. Contradictions: 225 calls VL-JEPA's text side frozen, 3386 "jointly trained"; 49 says MC-JEPA predicts where pixels go, the Part 1 table says the paper warps features. Lines 102 and 1145 promise a clip with one digit's looks and another's motion, which is never made.
7. Quiz labels: Q4 (2362, Hard) is answered by "nothing changes"; Q1 (2297, Easy) goes beyond the range run, and the lesson's own rule gives the wrong letter. Swap them and mark Q5 Hard. The "What this quiz tested" list and the figure's Help dropdown are missing (2641).
8. The hints at 651 and 2099 contain the solution lines.

**Optional**

- "Louder" is confounded with signal-to-noise, since the noise is fixed. A loud but unpredictable wave would separate them and make a strong quiz question.
- Part 1's loss and teacher switches are never compared in the core; two rows in the levers table would pay them off.
- `signature.png` is the weakest figure; the arc and flip are the real signature.
- `tests.py:343` accepts a 90% interval.
- The untrained video encoder has spread 0.000, so raw spread has no scale reference there.
- Outside this lesson: pre-filled figures sit directly under the "Make a prediction" prompts in the exercises notebook.

**What I ran** (CPU only): all 12 tests on the solutions (pass); 22 wrong or alternative solutions (three wrong ones accepted, one correct one rejected); the quiz layout and calibration tests (pass; a constant letter earns 3/11); a retrain of the time-series model, where the fast wave stays unreadable from concatenated tokens (0.477) and from mean plus std (0.378, random 0.203), so "lets the other go" holds; the checks in 1 and 2; TS-JEPA's paper facts against arXiv (correct). I looked at all nine PNGs.

**Only read:** the full-size MC-JEPA runs, the Bonus runs, the stored LLM-JEPA table.

Nothing was committed, pushed or left changed in the worktree; my scripts are in `/tmp/claude-1000/s/957641413052/scratchpad/r144/`.
