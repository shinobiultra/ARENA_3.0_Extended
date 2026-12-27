# Fable's review of 7.6, 27 Dec, commit cd0eb36b1

**7.6 Interpretability agents: 7/10. Merge after the named fixes.** Fix 1 changes one code cell and its answer; it needs only CPU work on existing data, no new Qwen runs.

**Must-fix, changes a code cell and results**

1. **The told/blind result is only half explained** (`master_7_6.py:2104-2222`, answer 2275-2281, summary row 2528).
   - **No hint-only control.** A guess that uses the hint and no evidence (base rate per cell type of the told table, fitted on the other latents) scores 0.160. The controller's 0.143 is not clearly better (−0.017 [−0.036, +0.001]); random edits score 0.156 and Qwen repaired 0.172. Of the drop from 0.248 to 0.143, 0.088 is the hint.
   - **The straight-line correction is applied to the blind reader only** (2207). Applied to the told reader, excerpts go from 0.260 to 0.160 and controller minus excerpts shrinks from −0.116 to −0.025 [−0.040, −0.010]. "Excerpts make the reader worse than no further evidence" (1971) reverses, from +0.072 to −0.015.
   - **The test mix sets the sign of the blind result.** `blind_scores` by kind is computed (2185) but never shown. On unrelated sentences (37%, 10% fire) the blind controller is best: 0.075 against 0.124 for excerpts (−0.048 [−0.057, −0.039]). It loses only on the 63% cut from the latent's own later excerpts.
   - **The blind reader's floor is 0.176** even with the best weights per latent (R9 check 1); say so before the figure.

**Must-fix, text only**

2. **The agent's verdict is never stated.** Line 1837 sets the bar ("An agent has to beat this"), and line 58 asks which source you'd bet on; neither is answered in prose. The Summary (2521-2531) needs rows for this, the failed second-repair criterion and the explanation null.
   - Printed: Qwen repaired minus random edits is +0.016 [−0.003, +0.036] told and +0.030 [+0.002, +0.057] blind.
   - Mine: minus one excerpt −0.016 [−0.036, +0.002]; minus "random, last row" +0.002 [−0.001, +0.006].
3. **The controller's edge over random edits (−0.012) is small and fragile.** At σ=0.4 it is worse (0.186 against 0.179). A fixed six-cell recipe scores 0.150 (−0.006 [−0.029, +0.014]). Its first call is itself a top excerpt for 42 of 59 latents.
4. **Literature names are missing** (R9 check 5): posterior, active learning or query by committee, Brier score, calibration.
5. **Taste-bar gaps:** the quiz debrief (2890) lacks the "Help - how should I read this figure?" dropdown and "What this quiz tested"; the intro lacks "In this section you will:".
6. **Solutions notebook outputs** carry a local path (`worktrees/impl-410`, cell 107) and hub progress bars (cells 9, 124).

**Optional**

- `told_predictions` (1779, 1919) is named before the exercise that asks whether the reader was told, which spoils it.
- `explanation_messages`: say that the learner's numbers will differ from the Answer. Its test passes a prompt that never explains a 0.
- The Bonus names two limits; add 59 latents and the single unrelated context.

**Your five questions**

- **(a) Explained well enough?** The Kansas table and "Why does it turn around?" give the mechanism. The learner doesn't see how large the hint is, or that the test mix decides the sign. Fix 1 covers both.
- **(b) Do simple baselines match the agent?** Yes. Qwen equals random picks from the last menu row and isn't better than one excerpt. When blind, the constant guess matches everything, which the lesson says. The controller beats random by 0.012 and doesn't beat the hint-only guess.
- **(c) Told as such?** The second-repair criterion, the menu threshold and the late constant control are. The agent-versus-random outcome is not, and the straight-line correction isn't flagged as added after the flip.
- **(d) Length.** It isn't long by the reference: 1.2 has 21k prose words and 24 exercises, this has about 9k and 15. Cut threads rather than words:
  - Move "two per context" to the Bonus (about 350 words, 708 replies, rows in two tables). That loses the only pre-stated criterion that fails; restate it at the first repair as "beat random edits".
  - Give `build_agent_messages` and `edit_predictions` as code and merge `choose_probe` into `run_controller` (about 530 words, 30 minutes; nothing lost).
  - Shrink the explanation section to three raw examples and one table. Keep the sentence that showing evidence better was worth +0.088.
  - Split the 60-line told/blind cell.
- **(e) Aha figure.** It is `told_and_blind.png`, and I needed about ten seconds. The title should state the finding, "one excerpt" should be marked "no further evidence", and the hint-only line should be added. `one_edit.png` reads in three seconds and `fingerprints.png` is the one I'd remember. `evidence_by_test.png` (10 rows × 3 panels) is the slowest.

**Ran (CPU)**

- The lesson's tests on the solutions: 14 pass.
- 21 wrong solutions: 20 caught; the one that passed is the explanation prompt.
- `tests/test_lesson_7_6_agents_oracles.py` (108 pass) and the quiz layout and calibration tests (4 pass).
- Reader-level numbers, recomputed from the author's `scratch/s7_6/grids.pkl` (26 Dec) and `raw/raw.pkl`. The means match the notebook to 0.001, including the corrected blind numbers.
- The quiz, taken blind: 6 of 11. The best constant letter earns 3 of 11.

**Only read:** everything that needs GPT-2 or Qwen, and all figures. The worktree is untouched; scripts are in `/home/bitwise/.cache/arena-lessons/scratch/fable_notes/l76_1227/`.
