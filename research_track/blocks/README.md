# Write the comparison

Choose the row for your block. Before opening the solution, write down a result that would change your mind. Use the first part of the week's investigation time for this exercise. In W39, W44, W51 and W57 it's a bonus, so do the week's own experiment first. Keep the same weekly write-up.

Each folder has a short `solve` function for you to finish. Run the module from the root of your checkout, then try the small tests. For example, in W04 you can measure the effect of replacing a donor with another donor that carries the same badge.

```bash
python -m research_track.blocks.B01.exercise
python -m pytest -q research_track/blocks/B01/test_exercise.py
```

Use `--solution` after your prediction to run the worked answer without changing your file. Some tests wait for you to fill in `solve`. A skipped learner test means you still need to try that exercise. Each exercise uses NumPy or the standard library. The optional W09 and W12 plot generators use Matplotlib.

| Week | Comparison to build | Edit |
|---|---|---|
| W04 | [Change the badge or change the donor](B01/README.md#w04--which-variable-survives-an-edit) | [B01](B01/exercise.py) |
| W09 | [Estimate when reliance on a cue begins](B02/README.md#w09--when-does-a-rule-generalize) | [B02](B02/exercise.py) |
| W12 | [Compare two dictionaries on the same panel](B03/README.md#w12--two-neurons-read-the-same-thing-why-keep-both) | [B03](B03/exercise.py) |
| W16 | [Find which reconstructions changed the answer](B04/README.md#w16--build-a-dictionary) | [B04](B04/exercise.py) |
| W23 | [Compare three circuit interventions](B05/EXERCISE.md) | [B05](B05/exercise.py) |
| W28 | [Refit the whole readout after every shuffle](B06/EXERCISE.md) | [B06](B06/exercise.py) |
| W34 | [Check whose reward a verifier reversed](B07/README.md#w34--train-the-policy-itself) | [B07](B07/exercise.py) |
| W39 | [Give a random reporter the same alert budget](B08/README.md#w39--check-which-decision-changed-and-which-report-mentioned-it) | [B08](B08/exercise.py) |
| W44 | [Forecast a fourth pass from the first two](B09/README.md#w44--measure-whether-there-is-time-to-warn) | [B09](B09/exercise.py) |
| W48 | [Change option order on one real model's answers](B10/EXERCISE.md) | [B10](B10/exercise.py) |
| W51 | [Swap the target cue and a control cue](B11/README.md#w51--does-the-sparse-rule-keep-the-effect) | [B11](B11/exercise.py) |
| W57 | [Change who gets served first at fixed capacity](B12/README.md#exercise-bonus--change-who-gets-served-first-at-fixed-capacity) | [B12](B12/exercise.py) |

In the [study reader](../README.md), choose **Write the comparison** in any of these weeks. For a direct route, append `&guide=exercise` to its week URL, for example `?week=W48&guide=exercise`.
