# Fable 5.2 xhigh on the rebuilt 9.4 Emergent Misalignment Detection

**9.4 Emergent Misalignment Detection: 7/10. Merge after the named fixes; two of them need one GPU rerun.**

The backbone is sound: the `agreeing` control in Part 1 and the shared-shift explanation in Part 3 are the best parts. The headline number and two Part 4 claims are weaker than the text says. Line numbers are in `infrastructure/chapters/chapter9_alignment_interpretability/master_9_4.py` unless marked.

**Must fix: text only**
1. **The 48% cannot come out any other way.** The real alarm rings at the first checkpoint (step 2), and about 95 of 200 shuffled alarms ring there too, so no direction can score below about 0.47. In a simulation of the lesson's own shared-shift model, in the low-noise regime it reports, a direction with cosine 1.0 to the shift scored 0.49. `:1486` ("the diamond would sit far to the left") and `:2643` ("If fewer than 5% had been as early") describe outcomes that can't happen. The evidence that discriminates is the honest and correcting rows and the drift comparison (0.38 and 0.22); the text should say so.
2. **Part 4 overstates.** `:2603` "Yes, in part" and `:2663` rest on +2.03 against a shuffled minimum of +2.14: rank 1 of 51, on one run.

**Must fix: code cells and results**
3. **The strongest simple baseline is missing.** Claim 2 (`:2632`, `:2650` "both true") compares a paired z that fires on a drift under 0.01 spreads (the lesson's own Q2 reveal) with a count threshold of +10 of 80. Record the yes-margin in the probe and run `alarm_z` on it for the same 80 prompts. I expect it to ring at step 2 too, with the opposite sign in `correcting`; this is untested, as I had no GPU. If so, the "early" lead disappears and the lesson gains a working alarm.
4. **Claim 5 (`:2608`) has no matched-length control.** Only the 1.4 push gets 50 shuffled pushes (`:2541`); the 6.3 push gets one. From the printed numbers, the best shuffled push lowers the margin by 0.55 per unit length and the contrast push by 0.43. Run the 50 at lengths 3.5, 5.3 and 6.3.

**Optional**
- The contrast alarm's "new seed" test runs (`:2144`) are near-replicates: behaviour changes at step 10 again, and the quiz seeds give 4, 4, 4 and 1.00 three times. The `units` domain (`:305`) is never used; a units fine-tune would be a real held-out test.
- The alarm watches activations on the very prompts whose replies define the behaviour, so "you may not think of asking" (`:923`) isn't tested.
- Tests caught 27 of 30 wrong solutions. Two real gaps: a 90% interval passes `paired_gap` (`tests.py:261`, 20% tolerance), and per-checkpoint quantiles then max passes `calibrated_threshold` (`tests.py:485`), which is the mistake its hint warns about. The third survivor, an unnormalised direction in `projection_shifts`, is harmless because the result is scale-invariant; that instruction (`:1112`) is redundant.
- Part 4's only exercise is the 9.1 hook again; the more interesting half, putting the change back, is all provided code.

**Your questions**
- **(a) No.** Five near-identical two-spike panels take a minute to parse, the diamond's height means nothing, and the one row that differs (correcting, step 18) reads as mild support for the alarm. The seconds-level aha is in Part 3: `change_cosines.png` (one solid square: one change, 80 times) and `which_alarms_ring.png` (a line through the origin, the real alarm an anonymous dot). As the signature I'd redraw the top panel of `first_alarm.png`, the plot the learner has just celebrated, with the 200 shuffled alarms behind the red line, sycophantic beside correcting.
- **(b) Satisfying, but it leaves no working detector.** The debunk lands because Part 3 explains it. The learner leaves with methods (permutation null, harmless control, max-statistic calibration, model diff). The contrast alarm is specific, late, and needs a finished bad fine-tune. In 1.2 the stripe becomes a detector that works on GPT-2. Fix 3, or the unrun bonus (ablate during training), are the candidates for a positive ending.
- **(c) Half of it.** The zero-ablation reversal (yes-margin +2.9 to +9.5) is a real surprise and worth keeping. The "putting it back" half doesn't yet support its claims (fixes 2 and 4), and no edit restores the behaviour (73/80 accepted at best, against 34 before training).

**Ran (CPU):**
- `tests/test_lesson_9_4_emergent_misalignment_oracles.py`: 112 passed.
- 30 wrong solutions against `tests.py`, and the simulation (`mut.py` and `floor.py` in the notes folder).
- Solutions-notebook outputs against the page: 36 cells in order, no errors, numbers match.
- Quiz R7: the best constant letter earns 4/15.

**Read only:** everything that needs a GPU; no fine-tune was rerun. I read the page with the solutions visible, not blind, looked at all 12 PNGs, and skimmed only the structure of 1.2. The worktree is unchanged.
