# Fable 5.2 xhigh on 14.3 Action-Conditioned World Models (9be756cf)

## 14.3 Action-Conditioned World Models and Latent Planning: 7/10, merge after named small fixes

**Ran (CPU only):** the oracle file (49 passed); 25 wrong solutions of my own against `tests.py` (21 caught); two frozen V-JEPA 2 probes in fp32 on 3 poses (my small-blob number, 0.177, matches the lesson's 0.183). Viewed all 7 PNGs.
**Read only:** the exercises notebook end to end as a learner, the saved outputs, and the 1.2 page. I ran no GPU cell and trained no predictor, so the lesson's numbers are taken from the saved run.

The controls are the strength: the shuffled twin, do-nothing, random, imagined re-planning, paired intervals and the tolerance sweep can all fail, and the text is honest about what was not measured.

### Must-fix, text or tests only

1. **`test_arm_step` misses a gain bug** (`exercises/part3_action_conditioned_planning/tests.py:73-83`). `utils.clip_theta(theta + MAX_STEP * (gain * action).clamp(-1, 1))` passes, because the only gain tested is 0.5. That bug caps the arm at gain 1.3 and 2.0, so Part 3's gain experiment and Q2/Q3 would silently give different numbers. Add one assert at gain 2.0 with action 1.0.

2. **The stripe on the signature figure is explained vaguely** (`master_14_3.py:1331`). The offset-0 column is the brightest thing in the figure, and the text says only that movement "shows up most sharply there". My probe gives the latent L1 from the start picture as joint 1 turns:

   | Offset (rad) | 0.005 | 0.019 | 0.05 | 0.1 | 0.2 | 0.3 (lesson) |
   |---|---|---|---|---|---|---|
   | Latent L1 | 0.10 | 0.13 | 0.14 | 0.19 | 0.22 | 0.26 |

   The distance jumps at zero and then flattens. Every non-zero column therefore has a large floor that the per-column minimum subtracts; offset 0 has none. Say this. It is also the most likely lead for the "ceiling we didn't explain" (`:2914`), though I did not test that link.

3. **The play example fails with no comment** (`master_14_3.py:2400-2434`). A learner will think their planner is broken. See (b).

### Must-fix, changes code cells or results

4. **The strongest simple baseline is missing:** `run(model, "receding", 4, horizon=1)`. The landscape shows the one-step cheapest action is almost exactly right (correlation 1.00), so nothing in the lesson shows that 4-step imagination buys anything over greedy. It is one line and about a minute of GPU. A perfect-model planner (simulator plus encoder as the model) would also split the 28% failures into model error and cost error.

5. **Q4 needs one control before its reveal can teach.** See (c).

### Your three questions

- **(a) Signature figure:** keep the diagonal. Three panels with a flat twin are the right analogue of the induction stripe, and the predict-first prompt works. The filmstrip is the better demo but not the aha. Fix point 2. Consider extending offsets to ±0.8 (`:1225`): the dots should pin at ±1, and that is the regime where the failures are.
- **(b) Play example:** change, don't remove. Reaching 0.07 and drifting to 0.22 is an honest picture of the ceiling. Add a sentence saying so, print the error at every step, and make the default goal one that lands, or show both.
- **(c) Q4:** keep it, since the result is stable over 5 seeds (large blob 0.28–0.33 against 0.66–0.73). But the answer cannot be derived from the lesson: Part 4 taught that the blob is nearly a floor, which predicts no effect of size, and the reveal says the cause is open (`:2705`). My probe shows why it is confounded:
  - Enlarging the blob in place moves the latent by 0.25 (grey to red: 0.13), so the predictor is out of distribution.
  - Moving the large blob by 0.3 costs 0.27 against 0.18 for the small one, as much as a full joint-1 step.

  Add a run with the large blob in the goal picture only, or `ranking_changes` under the large blob. Also, the "=" hides that red is below grey in all 5 seeds (0.02–0.09).

### Optional

- **More test gaps** (`tests.py:262`, `:146`): CEM with initial std 1.0, CEM returning the best elite, and a predictor without `self.norm` all pass.
- **Part 4's second half is the flattest stretch:** three exercises lead to a table (0.059 against 0.010) that the text itself calls weak evidence. Decoding joint 1 and blob x from imagined latents against the action (a line beside a flat) would land harder.
- **Q2's reveal** guesses overshoot "but we didn't inspect the paths"; print them.
- **`:1899`** makes a causal claim that only Q3 later supports.
- **The first aha arrives after about nine exercises** of plumbing; 1.2 gets there sooner. The `arm_step` hint is the solution.

Scripts are in `/tmp/claude-1000/s/957641413052/scratchpad/fable_notes/l143/` (`wrong.py`, `stripe.py`, `blob.py`). Nothing was edited or committed in the worktree.
