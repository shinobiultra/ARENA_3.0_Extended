# 14.2 V-JEPA and Occlusion — 7/10, rework

**The redesign is substantially better.** The matched trajectories, ghost-ball control and attempt to break the hidden-ball detector give the lesson a genuine investigative arc. This feels much closer to original ARENA.

**Signature figure — potentially a woah, not yet demonstrated.** I inspected all seven PNGs. `media/signature.png` is still the old 21-bar chart. Seven of the eight newly referenced figures are missing. The proposed six heatmaps (`master_14_2.py:1477–1501`) are an excellent replacement. The pilot’s −.014 hidden, .858 ghost and .603 predicted contrasts are striking. Crucially, that last result concerns prediction **without a bar**. Make this unmistakable in the figure itself.

Below, **M** means `master_14_2.py`, **P** the generated Markdown page, and **T** the exercise directory’s `tests.py`.

## Earlier findings

| Finding | Status | Evidence |
|---|---|---|
| Leaky future retrieval and interpretation of failure | **Fixed** | Retrieval removed. Masked tokens disappear before attention, with a future-pixel invariance test. M1402–1418, T212–239. |
| Attributing released-model differences to objectives | **Fixed** | Explicitly acknowledges different training data and architectures. M1240–1243. |
| Signature answer spoiled | **Fixed** | The introduction poses alternatives and the predictor prediction precedes its figure. M52–76,1465–1477. |
| Q4 confounded duration | **Fixed by removal** | No replacement question exists yet. M2706–2743. |
| Batch normalization guarantees no collapse | **Partly fixed** | Correctly derives the small-scale failure, but still describes approximately unit variance and a nearly flat region as exact. M2399–2412. |
| Overlapping interactive control | **Fixed** | Replaced with a trajectory intervention. M1824–1845. |
| Visible frames inside scored tubelets | **Fixed** | Fixed frame-7 cutoff and scoring from frame 10. M888–912. |
| Scratch-training split audit | **Partly fixed** | Separate generators, no explicit audit. I found zero exact scene or evaluation-path overlaps. M1987–1995,2621–2629. |

## New findings, most serious first

**1. A motionless representation earns perfect tracking.** M113,817–829,863–871.

I ran a counterexample. Give the slow clip a permanent bright region covering columns 0–8 and the fast clip columns 9–15. Neither map changes over time. **Contrast = 1.000 in every scene, bootstrap interval [1,1].** Even the same-speed intervention admits stationary maps scoring .667.

The contrast cancels additive biases but cannot establish motion. The existing negative controls (`test_lesson_14_2_vjepa_oracles.py:168–189`) miss this. Add stationary clip-dependent maps and compare real contrast against time-permuted maps preserving each clip’s spatial profile. Make this failure a learner discovery. It could be the lesson’s second woah.

**2. Part 4 changes more of the teacher video than intended.** M1873–1892,1975–1995.

I rendered all 1,024 training examples. Switching to foreground targets changes the teacher’s **past** in 779 clips. Only 283 have entirely invisible futures, and 26 never show a ball anywhere. Since the teacher attends bidirectionally, slicing its output afterward cannot undo those prefix changes.

Use identical teacher prefixes, change only future rendering, and check target contrast before training. The small predictor also receives privileged ball-row selection (`utils.py:109–120`). Its results cannot establish why released V-JEPA learned its behavior.

**3. The explanation outruns the experiment.** M1043,1659–1666,1703,1777–1797.

A failed linear detector cannot establish absence of ball information. The ghost experiment establishes sensitivity to faint **pixels**, without establishing sensitivity to weak internal representations. In the front/behind comparison, my renders showed only 3.8% of the ball remaining visible at frame 7 behind the bar. The loss comparison changes the observed prefix and scores selected slow-path tokens. It cannot isolate a penalty for tracking. M1777 also practically answers the prediction at M1779.

**4. Exercise tests accept consequential mistakes.** All **59 oracle tests passed**. Additional mutations also passed the respective learner tests:

- Using only the final slice for contrast. T163–188.
- Drawing an entirely black heatmap. T129–157.
- Ignoring predictor context or skipping every encoder block. T312–348.
- Always using either normalization, using squared loss, or assigning another clip’s targets. T390–436.

Add nonuniform temporal examples, image-array equality, context interventions and numerical loss oracles for both targets. Five experiment stubs also fail Python parsing because `YOUR CODE HERE` is uncommented, P745,829,902,1656,2085.

## What Parts 4 and 5 should show

**Part 4:** My hypothesis is higher foreground-trained contrast than ordinary-target contrast. Measure their paired difference, include shuffled contexts and vary test trajectories. Preserve a null result if prediction fails.

**Part 5:** I expect layer normalization may produce lower loss through collapse, while batch normalization retains more spread. Neither establishes which model learned more. Add a common held-out velocity readout or restrict the conclusion to collapse diagnostics. Guard division by zero at M2657.

## Quiz and recommendation

**R7 fails.** M2715–2743 contains only Q1=`d`, worth two points. I verified `d` earns 2/2 and adjacent `e` earns zero. Best constant letter earns **100%**. Both layout tests passed, calibration failed. There are no actual questions, executed keys, reasons, reveals or drift checks. Spoiler assessment therefore remains pending. Avoid repeating the core ghost conditions or the narrow-bar outcome disclosed at M2773.

**Before merge:** fix the tracking inference, teacher construction, exercise oracles and stubs, complete the quiz, execute and inspect the rebuilt figures. **Optional:** promote the stationary-map counterexample into the signature sequence.

Read-only CPU checks only. No GPU training, fresh-kernel lesson execution, preservation audit or file changes. Pilot numbers were supplied, not independently reproduced.