# Change one line and predict the result

**A practice quiz for the DefSim exercise · about 20 minutes**

Use the [DefSim experiment](experiments.md#1--how-well-can-you-judge-two-definitions-without-reading-them) to form a prediction. Each change starts from the same 60 pairs. You are predicting how a selection rule changes an analysis of the public sample.

Let `r(rows, score)` be the Pearson correlation between the chosen score and the mean human rating. The baseline uses `r(rows, "nli")`. The indicator `gtp` is 1 for a gold–model pair. Before opening the reveal, write your interval and one sentence that connects an earlier result to what you expect the changed filter or score to do.

**A** below 0.20 · **B** 0.20 to below 0.40 · **C** 0.40 to below 0.60 · **D** 0.60 to below 0.80 · **E** 0.80 or higher.

**On the edges:** each interval includes its lower edge, so a result that lands exactly on an edge belongs to the interval above it.

## 1 · Keep same-paper pairs

**Easy.** The metadata baseline knows just whether the two definitions came from the same paper. How well does the NLI score do among those same-paper pairs?

`r([x for x in rows if x.same_paper], "nli")`

## 2 · Remove the dominant group

**Medium.** Restrict the analysis to pairs with two gold definitions or two model predictions. Almost all ratings here are at the floor. Predict the NLI correlation that remains.

`r([x for x in rows if not x.gtp], "nli")`

## 3 · Keep only promising candidates

**Hard.** A reviewer asks about the candidates a system might actually show to a user. Keep only pairs with NLI strictly above 0.5. How strongly does the NLI score correlate with the remaining ratings?

`r([x for x in rows if x.nli > 0.5], "nli")`

## 4 · Drop the floor

**Hard.** Remove all pairs with a mean human rating of 1. Predict the correlation of the *metadata indicator* with the remaining ratings.

`r([x for x in rows if x.rating > 1], "gtp")`

## 5 · Keep different papers only

**Medium.** Use pairs from different papers and restore the NLI score. How strong is the sample correlation?

`r([x for x in rows if not x.same_paper], "nli")`

<details><summary>Reveal all five answers after writing down your reasons</summary>

| Change | n | r | Key | Why the result deserves care |
|---|---:|---:|---|---|
| Same paper | 32 | 0.8894 | E | The subset contains all 30 GTP pairs. It still spans the rating scale. |
| Remove GTP | 30 | 0.6435 | D | Only three ratings exceed 1. A few rows can drive a substantial correlation. |
| NLI above 0.5 | 17 | 0.3521 | B | Restricting the score range and concentrating the labels near 5 changes the comparison. |
| Remove floor, use GTP | 28 | 0.4920 | C | Sampling changes both the mix and the rating range. This filter uses human outcomes, so it is a retrospective diagnostic. |
| Different papers | 28 | 0.1013 | A | Compare with question 2. Merely removing two same-paper pairs changes the apparent story dramatically. |

**The most informative comparison is 2 versus 5.** The two groups overlap in 28 rows. Check which points disappear and how much leverage they have before attributing the difference to paper identity. For question 3, 16 of 17 rows already have a mean human rating of at least four. A weak within-subset correlation and a high fraction of good matches can coexist.

Keep two scores, each out of five.

- **Interval.** Give yourself one point when your letter matches the key. Any fixed letter earns 1/5.
- **Reason.** Give yourself one point when your original sentence names a relevant earlier result and explains how the changed filter or score could affect the correlation. Use the last column to check the connection. For item 3, for example, noting why selecting already-high NLI scores and largely high ratings leaves less variation earns the point, even if your interval was wrong. Restating the change or guessing a direction without evidence earns zero.

The variants were chosen after exploring this public sample. The scores are for practice with the analysis choices. To reproduce the reveal from the repository root, run `uv run --offline --no-sync python -m research_track.experiments.examples.quiz_key`.

</details>
