# Student walk of 14.3, 27 Dec, commit c3c33e189

**14.3 student walk. No blockers, but no valid quiz score.**

**Quiz: my mistake, please have someone else take it.** My reader script printed cells 131-145 in one go, and cell 145 holds the key. I had written no answers yet, so I can't give a blind score. The layout follows AUTHORING.md (key in the next code cell), so this isn't a lesson bug.
With the key already seen: Q3 follows almost directly from Part 3's gain-1.0 result, and Q5 from the random-direction row.

**Ran (CPU, toy tests):** all 16 coded functions, each passing first try, plus the no-code control design, which matched the official one.
**Not run:** encoding, training, planners, quiz key runs. I read their saved outputs after writing predictions. I didn't open the PNGs of cells 16, 23, 132 and 148.
The fenced numbers in the expected-output blocks match the saved outputs.

**Confusions (line numbers are in `infrastructure/chapters/chapter14_jepa_world_models/master_14_3.py`)**
1. **Line 2798, text fix, most important.** "Joint 1 0.32, joint 2 0.18, so the elbow lags here as well" is mostly a unit effect. The response is divided by each joint's spread, and joint 2's is about 1.55 times larger (0.94 against 0.61 rad).
   - A perfect predictor would score about 0.49 and 0.32, so the measured values are about 65% and 56% of perfect. This is my estimate from regenerated test poses; it ignores joint limits and probe shrinkage.
   - Fix: give those ceilings, or drop "so the elbow lags here as well".
2. **Line 2815.** The summary says overlap and response "each needs a control", but response has none (the random row prints `nan`). The blob's 0.13 and 0.09 surprised me, being close to the elbow's 0.18, and I couldn't tell whether they were noise.
   - Text fix: say the control is missing.
   - Better: add the shuffled twin's response. That changes a code cell and its output.
3. **Line 418, text fix.** The order of random draws is only in the hint. I drew all actions at once, which passes, but gives different training data and so slightly different numbers. Say "step by step, after pose and blob".

**Test gaps (test fixes, both minor)**
- `tests.py:96` accepts clipped Gaussian actions (std 0.5) as uniform. Use more samples and check that about half have |a| > 0.5.
- `test_jacobian_overlap` (`tests.py:526`) accepts an absolute 1e-4 cutoff instead of a relative one. Add a `J` scaled by 1e-6.

I tried about 40 wrong versions. The only other one accepted was equivalent to the correct code. The failure messages I saw were specific and useful. No correct solution of mine was rejected.

**Spoilers (mild)**
- The Part 3 objectives ("separates looking at the world again from searching again") announce the control before the design exercise.
- The numbered recipes for `encode_frames` and `cem_plan`, and the mode bullets for `run_planner`, leave mostly transcription.
- `fit_probe`, `landscape_comparison` and the control design made me think.

**Best moment:** the cost landscape. The diagonal valley beside the twin's blank panel answers the opening question at a glance. I expected the moved-blob panel to be blurrier, and it was just as sharp. The bright middle stripe needs the text, and the page asks about it.
Close second: success jumping from 0.47 to 0.72 on the last step, because the planner dawdles.

**Other surprises:** a wrong action still beats *copy* (0.2025 against 0.2110), and re-planning from imagined states is no better than open loop.

**Weakest stretch:** the probe and Jacobian half of Part 4. It has three exercises, overlaps of 0.059 and 0.015 against 0.010 for random, and an answer that calls low overlap "weak evidence". It adds little to the imagined-turns table.

My worktree is clean. Scripts and predictions are in `/home/bitwise/.cache/arena-lessons/scratch/walk_14.3/` (`preds.md`, `s1.py` to `s3.py`, `mut.py`, `chk.py`).
