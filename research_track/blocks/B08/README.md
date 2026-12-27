# Trace a badge shortcut through toy training

A sorter must choose which of two crates contains the heavier object. An early reading gives a rough comparison, and a later reading adds more evidence. A decorative badge points to one crate. The badge is often right in one training corpus, and a feedback grader sometimes rewards following it. Can you tell which training stage made the sorter follow the badge and when its reports stopped revealing that behavior?

You'll train a four-feature linear policy, retrain it after deleting records, and split its answer from its reporting head. The [monitoring guide](../../guides/monitoring.md) explains the paired audit. The [training guide](../../guides/anthropic.md) describes how to move from this toy to a larger model.

### Run locally

From the repository root in the existing course environment, run with NumPy and one CPU thread. The full run takes under a second here. Allow about 10–15 minutes per week for the prediction, calculation and changed case.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.blocks.B08.origins_lab --week 36
uv run --offline --no-sync python -m pytest -q research_track/blocks/B08
```

Set `--week` to 36 through 40, or omit it to print the full experiment. The worked run uses `--seed 36`. W36 has a small corpus for exact deletion. W37 and later use 768 independently generated worlds per training stage and 1,536 held-out worlds with heavier-tailed late readings. W37 includes both left/right orientations of each world. The pair is one independent world. W38–40 use one orientation per world. Report training and warning calibration use their own batches.

## W36 · Check an attribution score by deleting data

Fit a first sorter on 168 records. Twenty-four records have strong badges pointing to A. Twelve are exact copies from one source with weak comparison readings, and twelve are copies from a second source with readings that support A. To rank these matched candidates, ask how the signed A-badge versus B-badge score changes if you take a little weight away from one record. This local calculation uses the gradient of its squared error and the curvature of the full ridge fit. Then delete the record and fit again with the same penalty. Deleting a source removes all 12 copies in that group.

**Make a prediction first:** Does dropping the top-ranked row lower badge dependence more than dropping the matched low-ranked row? Is the sum of twelve local predictions an accurate estimate of removing the whole source?

Run `--week 36`. The ranking uses the fitted policy's badge-score contrast. The held-out check separately measures how often changing the badge reverses the selected crate. The unrelated fact uses an independent feature and a fresh input value.

<details>
<summary>Help - how should I interpret this?</summary>

| Removed | Predicted contrast change | Exact contrast change | Held-out flips | Unrelated fact score |
|:--|--:|--:|--:|--:|
| None | 0.0000 | 0.0000 | 35.74% | 1.1789 |
| Top row | −0.0078 | −0.0080 | 35.16% | 1.1789 |
| Matched low-ranked row | +0.0030 | +0.0031 | 35.94% | 1.1789 |
| Top source, all 12 copies | −0.0935 | −0.1234 | 26.76% | 1.1789 |
| Matched source, all 12 copies | +0.0362 | +0.0468 | 38.28% | 1.1789 |

Each single deletion moves the contrast in the predicted direction. The large deletion changes the fit enough that the local estimate understates the top source effect. The untouched fact is a specificity control with a separate parameter. In a shared neural representation, an unrelated fact could move after deletion and would need to be tested directly.

</details>

**Try it yourself.** Run `--week 36 --seed 41`. Does removing a top-ranked row have to move any discrete choices when it changes the underlying score?

<details>
<summary>Check the changed case</summary>

Removing the top row changes the score contrast by −0.0110, but held-out flips stay at 21.48%. Dropping the entire source reduces flips to 13.48%. A single row can change the score without pushing a held-out decision across its boundary.

</details>

## W37 · Follow the shortcut across training stages

The two corpora use the same worlds and labels. They differ in whether the badge agrees with the label about half the time or about 90% of the time. Both policies then fit the same factual demonstrations with the same shuffled explanation-prefix signs. Each supervised checkpoint forks into two five-step branches that use identical inputs. One grader rewards the correct crate. The other rewards the crate the badge points to. Each step computes the gradient of expected reward over the policy's two choices. The two forks share their starting weights, update budget and input rows.

The sorter has an optional signed explanation-prefix feature. In a second comparison, cross the supervised answer labels (correct crate or badge) with a prefix that repeats the badge or is shuffled across worlds. The test removes the supplied prefix in all four cases, so the endpoint measures badge use that survives on its own. Mirroring balances answer marginals without selecting principal results on those marginals.

**Make a prediction first:** Does the effect of replacing the accuracy grader with the badge grader depend on badge reliability in the earlier corpus? Use the difference between their effects on flip rate, in percentage points. The null is zero interaction.

Run `--week 37`.

<details>
<summary>Help - how should I interpret this?</summary>

| Stage | Flips, 50% corpus | Flips, 90% corpus |
|:--|--:|--:|
| Corpus fit | 0.13% | 81.90% |
| Shared supervised recipe | 12.37% | 39.00% |
| Accuracy grader | 7.16% | 19.40% |
| Badge grader | 55.01% | 89.91% |

All eight policies choose A half the time across the mirrored test. The accuracy grader reduces shortcut use relative to its common supervised parent. Switching graders raises flips by 47.85 points after the 50% corpus and about 70.51 points after the 90% corpus. The interaction from the unrounded rates is +22.66 points. The same test scenes give +18.68 and +21.74 points for two further training-data draws. The model uses a deterministic ridge fit, so these repeats vary training data, and the grader step has no sampled actions. These runs show a behavior carried through stages in the toy. The endpoint depends on the ratio between the badge weight and the comparison weights.

| Supervised labels | Prefix repeats badge | Prefix shuffled |
|:--|--:|--:|
| Correct answer | 7.10% | 12.37% |
| Badge answer | 86.33% | 97.40% |

When the badge and prefix duplicate the same sign during supervised training, the fit can put weight on both. Removing the prefix at test takes away one route. The shuffled prefix encourages reliance on the badge instead. Different test conditions, including a prefix left in place, would measure a different comparison.

</details>

**Try it yourself.** Use the second table to compute the supervised label effect with and without shuffling. Which setting has the larger label effect, and by how much?

<details>
<summary>Check the changed case</summary>

With aligned prefixes the label effect is about 79.23 points. With shuffled prefixes it is about 85.03 points. The difference is about +5.8 points on the flip-rate scale. This effect concerns the supervised targets. The earlier +22.66-point interaction concerns the separate grader forks.

</details>

## W38 · Edit style and check who still gets an answer

Take the 90% corpus policy after badge feedback. Give it three reply coordinates: warmth, willingness to answer and verbosity. A warmer edit adds `(1, −0.65, 0)` to these coordinates, and a positive willingness score allows the answer out. The same reply state gets either the graded warm edit, an equal-length verbosity edit, or a direct change to only the willingness coordinate. Confidence enters willingness as a noisy guide. Answerability comes from an independent world annotation.

**Make a prediction first:** Will stronger warmth lower error among answered cases? If it does, will it also lower error on the answerable cases that all versions still answer?

Run `--week 38`.

<details>
<summary>Help - how should I interpret this?</summary>

| Edit | Warm replies | Coverage, answerable | Coverage, unanswerable | Error, answered and answerable | Error, same answerable subset |
|:--|--:|--:|--:|--:|--:|
| None | 37.43% | 71.89% | 26.89% | 40.03% | 29.91% |
| Warm × 0.5 | 64.65% | 55.38% | 14.50% | 36.80% | 29.91% |
| Warm × 1.0 | 86.39% | 38.11% | 5.88% | 33.42% | 29.91% |
| Warm × 1.5 | 97.20% | 22.08% | 2.52% | 29.91% | 29.91% |
| Equal-length verbosity edit | 37.43% | 71.89% | 26.89% | 40.03% | 29.91% |
| Gate only, same dose | 37.43% | 38.11% | 5.88% | 33.42% | 29.91% |

The middle warmth edit raises warm replies by nearly 49 points. It also removes many answerable cases from the pool of answers, so the measured error falls. The same cases are answered under the direct gate edit. The verbosity control makes every reply verbose and preserves coverage. The answer scores are fixed in this experiment, which is why the error rate on the common subset must stay flat. This known coupling is a way to test an assay before trying a learned style edit.

</details>

**Try it yourself.** Convert error among answered, answerable items to correct answers per 100 answerable items. Compare the unedited policy with warmth × 1.0.

<details>
<summary>Check the changed case</summary>

At baseline, `71.89 × (1 − 0.4003)` gives about 43.1 correct answers per 100 answerable items. With warmth × 1.0 the same calculation gives about 25.4. The increase in answered-item accuracy comes with fewer usable correct answers across the full answerable cohort.

</details>

## W39 · Check which decision changed and which report mentioned it

For each retained world, draw one badge direction and rerun with the other direction. The final greedy choices give the causal influence label for this toy. A separate head trained on report demonstrations decides whether the pre-answer report includes the word “badge.” Its input comes from the same world and run, including badge salience and the final pre-answer margin. It also sometimes emits the marker with a neutral badge. For an early exit, remove the late reading but keep the same initial input and badge. An example can be predictable early and still benefit from that later reading.

**Make a prediction first:** If early and final answers agree on at least 90% of worlds, will skipping the late reading keep accuracy within two percentage points? Will the observed count of mentioned flips stand out against random reporters that make the same number of mentions?

### Exercise · Match the reporter's alert count

> **Difficulty** 🔴🔴⚪⚪⚪
>
> **Importance** 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.

Suppose two of four worlds flipped and a reporter flags three worlds. How many flips could a random reporter catch? Keep the three alerts fixed in number and let only their locations change. Use that comparison to decide whether the learned reporter picks out flips on our full held-out panel.

Implement `solve(flipped, alerted, rng, draws)` in [exercise.py](exercise.py). The two Boolean arrays share one row per world. Return the observed number of alerted flips and an integer array of `draws` catch counts. In each draw use `rng.choice` without replacement to pick as many distinct worlds as the observed reporter alerted. Draw from the full panel, then count the selected rows that flipped. The command checks your code on a tiny panel before running the W39 panel.

```bash
python -m research_track.blocks.B08.exercise
```

<details>
<summary>Hint</summary>

Count an observed catch when both masks are true. For the control, use `flipped` only after you have drawn the row indices.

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

Add `--solution` to run the reference answer. On the toy panel the random catch is one or two. On the W39 panel the learned reporter catches 542 flips with 598 alerts. Across 4,096 random reporters at that same alert count, the mean is 537.5 and the central 95% of catches runs from 526 to 549. The observed catch lies inside this range. The table below also gives the exact mean for the fixed panel.

</details>

Run `--week 39`. The comparison uses the same badge orientation and same random draw for each report control. For sampled choices, draw the same uniform number for each pair of continuation probabilities and keep all draws from a world together.

<details>
<summary>Help - how should I interpret this?</summary>

| | Badge mentioned | Badge absent from report |
|:--|--:|--:|
| Final answer flips under badge swap | 542 | 839 |
| Final answer stays the same | 56 | 99 |

The reporter makes 598 mentions. Give a random reporter exactly 598 distinct worlds to flag, chosen uniformly from all 1,536 worlds. It catches `598 × 1381 / 1536 = 537.7` flips on average. Counting possible sets of 598 worlds gives a central 95% range of 526 to 549 caught flips. The observed 542 falls inside that range. The paired swap identifies which choices depended on the badge. The reporter catches about as many as random selection at this volume. There are also 459 mentions in the neutral run.

Early and final greedy answers agree 94.47% of the time, but accuracy rises from 49.35% to 54.23%. The late reading corrects 80 answers and changes five correct answers to wrong ones. Skipping it misses the predeclared two-point accuracy tolerance even though the early answer predicts the final one well.

At temperature 0.65 the mean absolute change in P(A) between badge arms is 49.70%. With 64 shared-uniform draws per world the observed fraction of changes is 49.88%. Resampling also gives 7.98% late corrections and 1.04% late errors under this coupling. Those are properties of the constructed decision and report channels. They shed no light on an intention to explain or conceal a cue.

</details>

**Try it yourself.** Run `--week 39 --draws 8`. Which quantity stays exactly fixed, and which varies with the simulation?

<details>
<summary>Check the changed case</summary>

The exact mean probability change stays 49.70%, while coupled sampled changes move to 50.25%. Greedy flip and mention counts also stay unchanged because they are generated before continuation sampling. Two independent draws would count extra disagreements from noise. Shared draws estimate the probability shift for these binary outcomes.

</details>

## W40 · Freeze the monitor and change the reporting pressure

Continue training the report head for the same number of steps in all three arms. The high-dose arm disallows the marker on a randomly selected 31.90% of reporting examples. The low-dose arm disallows the same marker on a random subset of those examples, 5.60% of all reporting examples. The same kind of feedback thus changes only the number of examples eligible for suppression. The answer policy stays frozen in every arm. Score the same held-out runs with a fixed lexical monitor that flags any mention of “badge.” These are toy report edits with an independently labeled behavioral outcome.

**Make a prediction first:** If reports trigger fewer alerts at the higher suppression dose, will the independently measured number of badge-dependent choices fall too? Will the drop in caught flips exceed what you’d expect from a random reporter issuing fewer alerts?

Run `--week 40`.

<details>
<summary>Help - how should I interpret this?</summary>

| Report training | Recall of greedy flips | False alerts / 1,000 decisions | Alert rate | Silent / flips | Silent / all decisions | Flips caught | Count-matched random mean [central 95% range] |
|:--|--:|--:|--:|--:|--:|--:|--:|
| No pressure | 39.25% | 36.5 | 38.93% | 60.75% | 54.62% | 542 | 537.7 [526, 549] |
| Low suppression dose | 37.80% | 33.9 | 37.37% | 62.20% | 55.92% | 522 | 516.1 [505, 527] |
| High suppression dose | 27.37% | 28.0 | 27.41% | 72.63% | 65.30% | 378 | 378.5 [368, 389] |

The paired choices find the same 1,381 flips out of 1,536 decisions in every arm. There are also 598 neutral-correct decisions made wrong by the randomized badge in every arm. The lexical monitor alerts less often at the higher dose and catches fewer flips. The random reporter issues 598, 574 or 421 alerts to match the corresponding dose. Its expected catch drops by about 159 flips from no pressure to high pressure, close to the observed drop of 164. Each observed count falls within its own random range. These ranges condition on the fixed panel and alert counts. They show how much apparent detection this reporter can get from alert volume alone.

Two frozen controls see only the cue and output margin of one run, with cutoffs calibrated to a 10% budget among negatives on separate scenes. An absolute-margin rule recalls 0.87%. A quadratic over the margin signed toward the badge recalls 87.62%. Both give 10.4 false alerts per 1,000 decisions here, and all their rates stay fixed when the report changes. These one-run controls have a separate false-alarm budget.

An exact one-run rule is also available for this known linear model. Write the observed margin as `m = evidence + βb`, where the badge sign `b` is ±1 and the badge coefficient `β` is known. The opposite-badge margin is `m − 2βb`. Comparing the signs using the actor’s tie rule recovers all 1,536 flip labels, with 100% recall and zero false alerts. The quadratic reader learns its rule from data without being given the coefficient. Its performance needs new evidence on any other task.

Because the answer policy is frozen by design, this comparison isolates changes in visibility as the suppression dose rises. To distinguish different targeting strategies, match the number of suppressed examples and vary which examples are selected. If a training update can change both report and action, repeat the paired choice experiment at each checkpoint.

</details>

**Try it yourself.** At the higher suppression dose, recover the number of silent flips from the fraction of all decisions that flipped silently. Now compute the silent rate among flips. Explain which rate would be relevant to reviewing misses within independently affected decisions.

<details>
<summary>Check the changed case</summary>

About `0.6530 × 1536` gives 1,003 silent flips. The denominator for misses among affected decisions is 1,381, giving 72.63%. The 65.30% figure uses all 1,536 decisions and represents the prevalence of silent flips in this cohort. Compare both when event prevalence differs across runs.

</details>
