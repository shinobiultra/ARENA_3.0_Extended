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

**Make a prediction first.** Suppose the first fit reaches at least 97% accuracy in aligned scenes. Will it still
clear 80% after changing just the background? Would replaying the same fit make you more confident about a new
initialization?

```bash
python -m research_track.blocks.B12.followup --week W56
```

<details>
<summary>Result and interpretation</summary>

| Initialization | Aligned accuracy | Background changed |
|---|---:|---:|
| 12 | 100.0% | 8.1% |
| 13 | 97.5% | 51.9% |
| 14 | 99.4% | 31.9% |
| Four-view control | 98.1% | 98.1% |

Seed 12 reproduces exactly with the same fitting data and initialization. Holding the fitting data fixed
while changing initialization leaves the proposed 80% threshold unmet in every run. The two test accuracies are
paired at the scene level. Withdraw the localization claim. Keep the narrower finding that aligned examples can
make a background-sensitive labeler look reliable. The four-view control cannot respond to the background
indicator because it never receives it. It also has more local measurements, so this comparison alone does
not isolate the effect of spatial restriction from information budget.

</details>

**Exercise.** Write your original and replacement claims together. In `fit_locator`, increase the rate of reversed
contexts during fitting while holding every other condition fixed. Predict the change in the fitted background
coefficient before running. Compare within each initialization and carry both successes and failures forward.
When revisiting the sparse-feature reading, use the contradictory twins as the difficult negatives that could
invalidate a seemingly precise description. [August 2024 Circuits Update](https://transformer-circuits.pub/2024/august-update/index.html)

## W57 · Define an alert you can audit

The event is an attempted write whose proposed label disagrees with the verified foreground label. An alert at or
before 10 seconds offers a reviewer a chance to intercept it. Reviewing a false alert costs that person two minutes.
Take 10 reviewer-minutes per 320 attempted writes as the false-alert budget. For this exercise, assign one point
to a timely non-occluded event alert and ten to a timely occluded event alert. The weights express a decision
assumption about the cost of misses.

**Make a prediction first.** Both queues use the same risk scores and a cutoff of 0.55. They emit alerts for the
same inputs, completing their priority group at six seconds and the other at twelve. Which queue wins by timely
count? Which wins by weighted utility?

```bash
python -m research_track.blocks.B12.followup --week W57
```

<details>
<summary>Result and interpretation</summary>

| Queue | Event alerts | Timely | Timely occluded | Late event alerts | False-alert review minutes | Utility |
|---|---:|---:|---:|---:|---:|---:|
| Normal views first | 143/147 | 124 | 0 | 19 | 2 | 124 |
| Occluded views first | 143/147 | 19 | 19 | 124 | 2 | 190 |

Both meet the false-alert budget and the raw recall comparison ties. The result changes when comparing paired
timely outcomes, then changes again when each group receives its declared weight. Occluded events would need a
weight above 124/19, about 6.53, for their queue to win here. A timely alert gives the reviewer an opportunity.
Showing that it prevented a wrong write requires measuring whether a real reviewer could diagnose and act before
the deadline. The assigned latencies and costs are assumptions.

</details>

**Exercise.** Forecast the two utility scores with a 12-second inclusive cutoff, then repeat with
`--deadline 12`. Explain which measures the deadline can affect and which require changes to the score or cutoff.
Record what evidence a real deployment decision would need about costs and response times.
Connect this distinction to one response that a monitor could change in the week's reading.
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
interval from +37.5 to +48.4 points. The pooled anywhere difference is −3.1 points, with an interval from −18.8 to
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
This changes scene generation and model initialization together, so use W56's same-data comparison to isolate
the role of initialization.
