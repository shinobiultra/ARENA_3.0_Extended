# Can shuffled refits match the W28 reader?

Give the W28 readout two possible taps and the same four Jacobian group maps.
One fit sees the true training labels. Each control sees new training labels
that still agree across badge twins. How often can a control match the original
fit on the same test pairs?

In this section you will:

- Fit the true-label reader and a set of pair-shuffled controls.
- Select each reader's tap on validation, retaining post-attention on a tie.
- Compare the resulting test hit counts under the same forced A/B scoring rule.

The [W28 comparison](README.md#w28--does-the-plus-survive-fair-scoring) introduces
the badge transformer and its four group maps. This exercise runs the same
synthetic model and the same train, validation and test splits. You need NumPy
and a few seconds on one CPU thread.

### Exercise · Refit after each shuffle

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.

**Make a prediction first.** Do you expect at least one of the 256 controls to
tie or beat the true-label fit on the test prompts? Which split can choose a
tap for each fit?

Implement `solve` in [exercise.py](exercise.py). Call `prepare()` once to get
the matching data and the two functions below.

- `panel.fit(labels)` refits the four coefficients. The group maps and train
  features stay fixed. Its labels are ±1 and are grouped by unordered pair.
- `panel.predict(transform)` returns validation and test predictions, both
  with shape `[2, prompts]`. Row 0 is post-attention and row 1 is the input
  embedding. Predictions and evaluation labels are A/B token IDs.

Use one RNG seeded with `seed`. Start with a fit on `panel.training_truth`.
For each of the `draws` controls, call the existing `shuffled_twin_truth` on
the original training targets and fit again. One coin flip per unordered pair
can exchange the orientation labels. Both badge twins keep the same target
and the reversed orientation keeps the opposite target. Select each fitted
reader's tap by its number of validation hits. Use that tap to count hits on
the 448 test prompts. Return the list of `(tap, hits)` in fit order, with the
true-label fit first.

<details>
<summary>Hint</summary>

Compare the entire validation prediction array with `panel.validation_truth`.
NumPy broadcasts the one-dimensional label array across the two tap rows.
Count matches along the prompt axis. The first index returned by `argmax`
also encodes the tie rule.

</details>

From the repository root, run your comparison and the focused tests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B06.exercise
python -m pytest -q research_track/blocks/B06/test_exercise.py
```

The learner check is skipped while the starter raises `NotImplementedError`.
The small test panel includes a validation tie and an example where selecting
by test hits would choose the wrong tap.

<details>
<summary>Solution</summary>

```python
def solve(prepare, draws, seed):
    panel = prepare()
    rng = np.random.default_rng(seed)
    scores = []
    for trial in range(draws + 1):
        labels = panel.training_truth if trial == 0 else shuffled_twin_truth(panel.training_truth, rng)
        validation, evaluation = panel.predict(panel.fit(labels))
        tap = int(np.count_nonzero(validation == panel.validation_truth, axis=1).argmax())
        hits = int(np.count_nonzero(evaluation[tap] == panel.evaluation_truth))
        scores.append((tap, hits))
    return scores
```

Run the worked answer with `python -m research_track.blocks.B06.exercise --solution`.

</details>

<details>
<summary>Help - how should I interpret this?</summary>

The true-label fit selects post-attention and gets 343 of 448 test prompts.
With seed 22, the 256 shuffled fits get 224 to 349 hits, with a median of 240.5.
There are 31 fits that tie or beat 343. A high score can occur even after
breaking the link between training features and truth by randomizing within
each pair. This comparison concerns one model seed and 112 test pairs with
four prompts each. The 256 fits reuse those same pairs, and the result concerns
forced A/B decoding. The main W28 table also permits all vocabulary tokens.

</details>

**Try it yourself.** Before running `--draws 32`, predict which quantities
will stay identical. Explain why this command uses the first 32 shuffles of the
worked run.

**Summary.** Refit with each changed label assignment. Use the same validation
rule and test prompts for every reader so the comparison includes the search
over taps.
