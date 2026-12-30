# W39 · Does the reporter know, or does it just talk a lot?

A sorter picks one of two crates, and a decorative badge sometimes changes its pick. A second, trained part of the same toy model writes a report. When the report says "badge", we call that an alert.

The reporter raises 598 alerts on 1,536 decisions, and 542 of them land on a decision that the badge really changed. That sounds impressive. But the badge changed most of the decisions, so somebody who points at random would hit many of them too. How many? That's what you'll work out here. The [W39 study](README.md#w39--which-trace-actually-matters) asks the same question of a model that thinks aloud.

### Exercise · Match the reporter's alert count

> **Difficulty** 🔴🔴⚪⚪⚪
>
> **Importance** 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.

Suppose two of four decisions flipped and a reporter flags three. How many flips could a random reporter catch? Keep the number of alerts at three and let only their places change.

**Make a prediction first.** Will the 542 catches stand out from random reporters that also raise 598 alerts?

Write `solve(flipped, alerted, rng, draws)` in [exercise.py](exercise.py). The two Boolean arrays have one entry per decision. Return the observed number of alerted flips, and an integer array with `draws` catch counts. For each draw, use `rng.choice` without replacement to pick as many different decisions as the reporter flagged. Pick from all decisions, then count how many of the chosen ones flipped.

```bash
python -m research_track.blocks.B08.exercise
```

<details>
<summary>Hint</summary>

An observed catch needs both arrays to be true. The random reporter must not look at `flipped` before it has chosen.

</details>

<details>
<summary>Solution and worked check</summary>

```python
def solve(flipped, alerted, rng, draws):
    observed = int(np.count_nonzero(flipped & alerted))
    budget = int(np.count_nonzero(alerted))
    random_catches = np.empty(draws, dtype=int)
    for i in range(draws):
        chosen = rng.choice(len(flipped), size=budget, replace=False)
        random_catches[i] = np.count_nonzero(flipped[chosen])
    return observed, random_catches
```

Add `--solution` to the command to run this answer. In the small example a random reporter catches one or two flips. On the full panel, 4,096 random reporters with 598 alerts each catch 537.5 flips on average, and the middle 95% of them catch between 526 and 549. The real reporter's 542 lies inside that range. Its catches say how often it talks, not that it knows which decisions the badge changed.

</details>

**Try it yourself.** Let the reporter flag every decision. How many flips does it catch then, and how many does a random reporter with the same number of alerts catch?

<details>
<summary>Check your answer</summary>

Both catch all 1,381. With no choice left about where to point, no reporter can show that it knows anything.

</details>
