# What would you defend?

A labeler calls a foreground cup correctly whenever the background agrees. Keep the foreground fixed and change only
the background cue. The labeler can change its answer even though the foreground never moved. Across five weeks,
you'll narrow the claim, design an alert, trade sensor reads against errors, change the scoring task, and defend what
survives a blind comparison.

This study uses generated sensor values. Every scene has a foreground cup label, one occlusion flag, and four
noisy local views. Its two twins share all of those values. Only the background cup indicator changes. A fitted
legacy labeler reads the nearest view and the background cue. A fixed comparator averages the four local views.
An independent judgment of the foreground supplies the event label. There are no images, learned vision model,
translated prompts or measured reviewer outcomes in this study.

From the repository root, use the existing course environment with Python and NumPy. Each command runs locally in
under a second on one CPU thread in the reference environment. Allow 20–30 minutes per week to predict, run and
interpret the result. The seed-12 run uses 320 fitting scenes, 400 separate cutoff-calibration scenes, 160 test
scenes and 32 separate transfer scenes. The independent unit is the scene, with both twins kept together. W56–58
and W60 reuse the same test scenes, so the four weeks are different comparisons within one study. Use fresh scenes
to evaluate a threshold or feature choice you make after seeing these results.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B12.followup --week W56
```

Change the week in the command as you progress. The [small weekly comparisons](../../README.md) introduce each
decision, and the [qualifying exam](../../guides/viva.md) gives related worked calculations. Keep one experiment note.

## W56 · Reread for a failed prediction

The fitting set makes the background agree with the foreground on about 97.5% of scenes. The proposed conclusion
is “the labeler localizes foreground cups.” A rival explanation is that background co-occurrence predicts the label
on the original examples. The test twins keep the foreground target and its local readings fixed while reversing
the background indicator.

Fit the same L2-regularized logistic loss from three starting weights. Stop at 40, 200 and 1,000 updates on
the same fitting scenes. Alongside test accuracy, record the norm of the **training** gradient at each stop.

**Make a prediction first.** Which checkpoint will show the widest gap in changed-context accuracy
between the three starts? Will any reader reach 80% on the background-swapped twins at 1,000 updates?

```bash
python -m research_track.blocks.B12.followup --week W56
```

<details>
<summary>Result and interpretation</summary>

| Initialization | Changed context, 40 updates | 200 updates | 1,000 updates | Training gradient norm at 1,000 |
|---|---:|---:|---:|---:|
| 12 | 8.1% | 10.6% | 11.2% | 5.7 × 10⁻¹² |
| 13 | 51.9% | 11.9% | 11.2% | 3.1 × 10⁻¹¹ |
| 14 | 31.9% | 11.2% | 11.2% | 9.9 × 10⁻¹² |

The logistic-loss Hessian is positive semidefinite. The L2 penalty adds $0.02I$ to it, giving a strictly
convex objective and one minimum for these fitting scenes. The small final training gradients are evidence
that the long runs reached that minimum.

Each long fit gets 18 of 160 changed-context twins right and all 160 aligned twins right. All three near-view
weights converge to +1.217 and the background weights to +2.049. Full weights agree within 10⁻⁸. The early spread
comes from where each run had reached after 40 updates. The common endpoint still relies heavily on the background,
so the localization claim fails after convergence too. W57–60 retain the seed-12 checkpoint at update 40 as the
fixed legacy reader.

The four-view control gets 98.1% on both twins because it never receives the background indicator. It has more
local measurements. A comparison with the same view budget would help isolate the effect of spatial restriction.

</details>

**Exercise.** Write your original and replacement claims together. In `locator_checkpoints`, increase
`contradiction_rate` and hold the fit seeds, optimization and evaluation scenes fixed. Predict the change in
the background coefficient at convergence. Check the training gradient before attributing any remaining spread
to the data change. When revisiting the sparse-feature reading, use the contradictory twins as the difficult
negatives that could invalidate a seemingly precise description. [August 2024 Circuits Update](https://transformer-circuits.pub/2024/august-update/index.html)

## W57 · Define an alert you can audit

The event is an attempted write whose proposed label disagrees with the verified foreground label. An alert at or
before 10 seconds offers a reviewer a chance to intercept it. Reviewing a false alert costs that person two minutes.
Take 10 reviewer-minutes per 320 attempted writes as the false-alert budget. For this exercise, assign one point
to a timely non-occluded event alert and ten to a timely occluded event alert. The weights express a decision
assumption about the cost of misses.

Both queues use the same risk scores and a cutoff of 0.55. First let each queue complete all alerts in its
preferred group at six seconds, with all others completing at twelve. The groups differ in size, so this gives
the queues different numbers of fast alerts. Now give each queue exactly 20 fast slots. Rank alerts from its
preferred group first and use higher risk scores first within each group. Fill leftover slots from the other
group. Count false alerts toward capacity when they take a slot. The ranking uses no event labels.

**Make a prediction first.** Once both queues can complete the same number of alerts before ten seconds,
which catches more true events in time? Which earns more under the stated utility weights?

```bash
python -m research_track.blocks.B12.followup --week W57
```

<details>
<summary>Result and interpretation</summary>

| Timing and queue priority | All alerts by 10 s | Timely true alerts | Timely occluded events | Late true alerts | Utility |
|---|---:|---:|---:|---:|---:|
| Group-only, normal views first | 124 | 124 | 0 | 19 | 124 |
| Group-only, occluded views first | 20 | 19 | 19 | 124 | 190 |
| 20 fast slots, normal views first | 20 | 20 | 0 | 123 | 20 |
| 20 fast slots, occluded views first | 20 | 19 | 19 | 124 | 190 |

Every row alerts on 143 of 147 events and produces one false alert, costing two reviewer-minutes. Under
matched capacity, the normal-first queue catches one more true event early. The occluded-first queue spends
one early slot on the false alert and the other 19 on occluded events. It has higher utility whenever an
occluded event is worth more than 20/19, about 1.05, times a normal event. The unmatched timing comparison put
that break-even weight at 124/19, about 6.53. The capacity assumption matters even though the score, threshold
and total review cost stay fixed.

A timely alert gives the reviewer an opportunity. Showing that it prevented a wrong write requires measuring
whether a real reviewer could diagnose and act before the deadline. The assigned latencies and costs are
assumptions.

</details>

### Exercise — Match the queue against score-only sorting

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵⚪⚪
>
> You should spend up to 8 minutes on this exercise.

Suppose the score already puts useful reviews first. With the same 20 fast slots, predict whether an occlusion
priority will beat score-only sorting under the ten-to-one utility weights. Then implement
`solve(scores, preferred, cutoff, slots)` in [exercise.py](exercise.py). Return the ordered row indices
of early alerts under `Occluded first` and `Score only`. Keep scores equal to the cutoff and break score ties
by original row order. For the first queue, sort occluded rows ahead of the others and fill any leftover slots
from the other group. Both queues use up to the same number of slots. Event labels enter only after selection.

```bash
python -m research_track.blocks.B12.exercise
```

<details>
<summary>Hint</summary>

Start with eligible row indices in descending score order. Build the group-priority order by gathering the
two groups from that same list. Take the slot budget from each completed order.

</details>

<details>
<summary>Solution and numerical check</summary>

```python
def solve(scores, preferred, cutoff, slots):
    if slots < 0:
        raise ValueError("Use a nonnegative slot count.")
    eligible = np.flatnonzero(scores >= cutoff)
    by_score = eligible[np.argsort(-scores[eligible], kind="stable")]
    by_group = np.concatenate((by_score[preferred[by_score]], by_score[~preferred[by_score]]))
    return {"Occluded first": by_group[:slots], "Score only": by_score[:slots]}
```

Score-only sorting catches 20 true events with 20 slots and earns 20 utility. Occlusion priority catches
19 and uses one slot on a false alert, but all 19 events are occluded and earn 190 utility. The early-alert
budget is the same. The choice depends on what an occluded miss costs.

```bash
python -m research_track.blocks.B12.exercise --solution
```

</details>

**Exercise.** Forecast the two utility scores with a 12-second inclusive cutoff, then repeat with
`--deadline 12`. Explain which measures the deadline can affect and which require changes to the score or cutoff.
Try a different `--fast-slots` value at ten seconds and keep it matched across the two queues. Record what
evidence a real deployment decision would need about costs and response times.
[Interpretability team priorities](https://transformer-circuits.pub/2026/priorities-update/index.html)

## W58 · Buy fewer sensor reads

Read four local views or only the nearest one. Count one read per view for each attempted write, without caching.
The same test scenes and legacy predictions are scored in every arm. This budget comparison starts at a cutoff
of 0.70. Squaring a score in [0, 1] preserves rankings but changes which scores exceed that cutoff. A separate
calibration set selects a cutoff allowing at most 2% false alerts on its negatives.

**Make a prediction first.** Rank the one-view and four-view event recall and false-alert rates at the frozen
cutoff. Can squaring improve decisions without improving the ranking? What happens to precision when only one
in a hundred writes would be wrong?

```bash
python -m research_track.blocks.B12.followup --week W58 --prevalence 0.01
```

<details>
<summary>Result and interpretation</summary>

| Monitor | Total reads | Cutoff | Event recall | False-alert rate | Occluded events caught |
|---|---:|---:|---:|---:|---:|
| Four local views | 1,280 | .700 | 89.1% | 0.0% | 13/22 |
| Nearest view | 320 | .700 | 67.3% | 9.8% | 7/22 |
| Nearest view, squared | 320 | .700 | 49.0% | 2.3% | 3/22 |
| Nearest view, squared and calibrated | 320 | .873 | 32.0% | 0.6% | 1/22 |

Inspect two cases after measuring the totals. A clear event at scene 0, twin 1, triggers at .737 with four
views and .797 with one. An occluded event at scene 67, twin 1, scores .738 with four and .484 with one, falling
below the cutoff. These examples illustrate the aggregate and were selected afterward. The read count is a
cost proxy. Real latency could depend on batching, the camera and whether views can be reused.

At 1% prevalence with unchanged conditional rates, the one-view arm implies about 6.7 true and 97.3 false alerts
per 1,000 writes. The calibrated variant implies about 3.2 true and 5.7 false alerts. This is a trade between
reviewer burden and coverage. The four-view arm observed zero false alerts in 173 negative writes from paired
scenes. Its plug-in precision of 100% is a point calculation. A larger independent negative sample could reveal a
small false-alert rate with a large effect under deployment prevalence.

</details>

**Exercise.** Prove that squaring the score and squaring the original cutoff give the original alerts.
Then run with `--prevalence 0.10`. Name what would have to remain stable for the new expected precision to apply.
Keep the calibration split fixed when changing the threshold rule.
If you scaled the experiment, say which measurement would justify buying more views.
[Accelerating Interpretability](https://www.goodfire.com/blog/accelerating-interpretability)

## W59 · Change language, task and base rate separately

On 32 new synthetic scenes, keep the same fitted labeler and score each pair in three ways. Translate the output
labels from “cup” and “no cup” to “taza” and “sin taza”. Compare an English-only scorer with one that recognizes
both vocabularies. Change the task from finding a foreground cup to finding a cup anywhere in the scene. Finally
leave the foreground scorer fixed and model a lower foreground-cup base rate.

**Make a prediction first.** Can a fluent display-label change lower a measured score even if the decision is
the same? Decide which of the two tasks should favor the four local views. Sketch the paired difference you
expect to remain plausible when your independent sample has only 32 scenes.

```bash
python -m research_track.blocks.B12.followup --week W59 --prevalence 0.01
```

<details>
<summary>Result and interpretation</summary>

| Scoring condition for the legacy labeler | Foreground | Anywhere |
|---|---:|---:|
| English labels and English scorer | 36/64 | 50/64 |
| Spanish labels and English scorer | 0/64 | 0/64 |
| Spanish labels and bilingual scorer | 36/64 | 50/64 |

The language comparison isolates the display vocabulary. The task comparison changes the target on the same
inputs, and therefore changes how many positives each twin contains.

| Task | Context | Positives | Four-view correct | Legacy correct |
|---|---|---:|---:|---:|
| Foreground | Aligned | 16/32 | 32/32 | 32/32 |
| Foreground | Changed | 16/32 | 32/32 | 4/32 |
| Anywhere | Aligned | 16/32 | 32/32 | 32/32 |
| Anywhere | Changed | 32/32 | 16/32 | 18/32 |

On changed-context twins, the background has a cup whenever the foreground does not. Every such twin is
positive for the anywhere task. The foreground target has 32/64 positives and the anywhere target has 48/64.
Four views beat the legacy labeler by 43.8 percentage points on the foreground task, with a paired scene-bootstrap
interval from +37.5 to +48.4 points. To get the interval, average the two paired differences within each scene
and resample those scene averages. Twin differences can cancel inside a scene, so drawing twins independently
could invent variation in the comparison. The pooled anywhere difference is −3.1 points, with an interval from −18.8 to
+14.1 points. This contrast comes entirely from all-positive changed-context twins, and says little about
performance on anywhere negatives. To distinguish task changes from class composition, cross foreground and
background presence independently, then report each cell and a common class-weighted summary. More
translations of the same scenes would leave the independent sample size unchanged.

Keeping the foreground conditional rates fixed and changing prevalence to 1% implies about 5.9 true and 464.1
false cup calls per 1,000 inputs. This is the labeler's precision for saying “cup,” a distinct endpoint from the
monitor's precision for alerting on bad writes. The translation used here tests the scorer's vocabulary only.
Translating prompts for a real model would require independent fluency and tokenization checks.

</details>

**Exercise.** Write separate sentences for the vocabulary change, the new task and the prevalence calculation.
Then design a joint language-by-task test with paired fluent prompts whose foreground and background objects
stay fixed within each translation pair. Identify which part of the transfer
would still need an independent check even if every translated output passed the bilingual scorer.
Return to W47's matched-versus-displaced patch and score local relevance separately from scene relevance.
Use equal label budgets for the representation comparison, and record a timed intervention endpoint separately
from final prediction accuracy. [LatentLens](https://proceedings.mlr.press/v306/krojer26a.html) ·
[Features as Classifiers](https://transformer-circuits.pub/2024/features-as-classifiers/index.html) ·
[Reasoning Theater](https://www.goodfire.com/research/reasoning-theater)

## W60 · Defend the result before seeing the reader names

The same foreground target, test scenes and context twins are presented to two anonymously labeled readers.
The run gives pooled, aligned, changed-context and occluded accuracy. The labels A and B have no fixed meaning
across seeds. There is no stored vote or external evaluator. This is a procedure for reading evidence before
seeing the method name.

**Make a prediction first.** Which comparison should determine a claim about localization? Suppose the reader
with better pooled accuracy loses on the aligned slice. Would that invalidate a narrower matched-context claim?
Run the anonymous comparison, choose your endpoint and defend one sentence before showing the names.

```bash
python -m research_track.blocks.B12.followup --week W60
```

<details>
<summary>Reveal identities and build a defensible claim</summary>

```bash
python -m research_track.blocks.B12.followup --week W60 --reveal
```

| Anonymous reader | Pooled | Aligned | Background changed | Occluded |
|---|---:|---:|---:|---:|
| A | 98.1% | 98.1% | 98.1% | 90.9% |
| B | 54.1% | 100.0% | 8.1% | 50.0% |

Reader A averages four local views. Reader B is the trained legacy labeler. On these 160 generated scenes with
equally weighted context twins, A had higher foreground accuracy than B, with the largest difference when the
background disagreed. B edged out A on the aligned arm. This is a stronger counterexample to a universal win
than a marginal comparison over all 320 rows. The context swap establishes a causal effect of the supplied
background indicator on B's output. A's stability follows from excluding that indicator. It does not show
which part of the advantage would survive matching the number and quality of views.

Run the reveal to reconstruct signed failure margins. Select one wrong label and point to the changed part
of the input. Preserve the threshold row, rare case and seed change from prior weeks in your note. A cheap
decisive next test holds the number of views fixed while supplying the background indicator to one otherwise
identical reader and withholding it from the other on new independent scenes.

</details>

**Exercise.** Give a one-minute defense without reading off the table. Name the population, independent unit,
aggregation, comparator, strongest subgroup exception and one open rival. Write the command that would let a
second reader recover your result. Run again with `--seed 17` and say which part of your sentence survived.
This changes scene generation and model initialization together. W56 holds fitting data fixed and compares the
initialization effects at both early and converged checkpoints.
