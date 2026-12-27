# Which alerts should a reviewer see first?

Twenty alerts will reach a reviewer in time, and there are 144 of them. You can sort them by their score, or put one group of scenes first. Which queue catches more mistakes, and which one is worth more?

In this section you will:

- Put alerts in two orders and give both queues the same number of fast slots.
- Count the true alerts each queue sends in time, and what they are worth.
- See a queue win on one count and lose on the other.

This is the queue comparison from W57's bonus in the [guide](README.md), in the toy model of labelled cups. A labeler writes *cup* or *no cup* for each generated scene, and an **event** is a wrong label about to be stored. Every scene has a risk score. In some scenes something covers part of the front, whether there's a cup or not. We say that catching a mistake there is worth ten points, and catching one elsewhere is worth one. These weights are our assumption. You need NumPy and a second on one CPU thread.

### Exercise · Fill the same number of fast slots twice

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.

**Make a prediction first.** The score already puts likely mistakes first. With 20 fast slots each, which queue will catch more mistakes in time: the one sorted by score alone, or the one that puts covered scenes first? Which one will earn more points?

Implement `solve(scores, preferred, cutoff, slots)` in [exercise.py](exercise.py). Return a dictionary with the row numbers of the early alerts under two names:

- `Score only` takes the highest scores first.
- `Occluded first` takes the rows where `preferred` is true first, the highest scores among them at the front. If slots are left over, fill them from the other rows, again by score.

A row raises an alert if its score is at least `cutoff`, and equal counts. Keep rows with equal scores in their old order. Both queues get up to `slots` rows. You don't see which alerts are true, because the reviewer doesn't either.

<details>
<summary>Hint</summary>

Start with the rows that raise an alert, sorted by score from high to low. Both queues can be cut from that one list. NumPy's `argsort` keeps ties in order if you ask for `kind="stable"`.

</details>

From the repository root, run your comparison and its tests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B12.exercise
python -m pytest -q research_track/blocks/B12/test_exercise.py
```

The test of your answer is skipped as long as `solve` raises `NotImplementedError`. The small test case has a tie, a score that sits exactly on the cutoff, and a budget with more slots than preferred rows.

<details>
<summary>Solution</summary>

```python
def solve(scores, preferred, cutoff, slots):
    if slots < 0:
        raise ValueError("Use a nonnegative slot count.")
    eligible = np.flatnonzero(scores >= cutoff)
    by_score = eligible[np.argsort(-scores[eligible], kind="stable")]
    by_group = np.concatenate((by_score[preferred[by_score]], by_score[~preferred[by_score]]))
    return {"Occluded first": by_group[:slots], "Score only": by_score[:slots]}
```

Run the worked answer with `python -m research_track.blocks.B12.exercise --solution`.

</details>

<details>
<summary>Help - how should I interpret this?</summary>

| Queue | Early alerts | Mistakes caught in time | False alerts | Points |
|---|---:|---:|---:|---:|
| Score only | 20 | 20 | 0 | 20 |
| Occluded first | 20 | 19 | 1 | 190 |

Sorting by score alone catches one more mistake and earns far fewer points. All 19 mistakes that the other queue catches are the expensive kind. The points come from our ten-to-one weights, so look for the weight at which the two queues change places: 19 mistakes worth *w* points each beat 20 mistakes worth one point as soon as *w* is above 20/19, or about 1.05.

These are 160 generated scenes from one seed. Whether a real reviewer could act on an alert in time is another question, and only a real reviewer can answer it.

</details>

**Try it yourself.** Run it again with `--slots 40`. Before you do, work out which queue has to use its extra slots on ordinary scenes, and what that does to its points.

**Summary.** Give two queues the same number of slots before you compare them, and say what a miss costs before you call one of them better.
