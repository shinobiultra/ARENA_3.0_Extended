# Can a second lab recover a shortcut audit?

Sixty examples give two score rules the same answer. Four examples with weaker evidence can expose what one rule threw away. Use the same toy mechanism to compare caches, audit twelve anonymous models, and hand the resulting figure to a second implementation.

You need Python and NumPy on a CPU. Run the commands from the repository root with the study environment active. A command launches a fresh process and takes under a second on the workstation used here. Focus on the proposed change each week before opening the result. The examples use synthetic data and fixed-weight models. They teach controls for the reading assignments, and leave the assigned paper replications open.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## W51 · Does the sparse rule keep the effect?

A margin above zero produces a positive answer. Think of the margin as votes from two sources. Task evidence contributes $e$ and the first nuisance cue contributes $1.5a$. The dense score sums them. The sparse score keeps only $e$. A second cue $b$ changes a hidden coordinate but neither score reads it. Both cues are either −1 or +1. On ordinary cases $e$ is ±2, and on the four rare cases it is ±0.25. We repeat each ordinary combination 15 times to make failures on rare inputs easy to miss in the aggregate. Report these as counts on a weighted grid.

- Compare agreement on the full sample and within the rare stratum.
- Predict the effect of replacing only $a$, then look for the same effect under a wrong-cue swap.

**Make a prediction first.** For $e=0.25$ and $a=-1$, which answer changes when you swap $a$? Can agreement on most inputs bound the size of the margin change on that input?

### Exercise — Measure a swap and its control

> Difficulty 🔴🔴⚪⚪⚪
>
> Importance 🔵🔵🔵⚪⚪
>
> You should spend up to 8 minutes on this exercise.

Implement `solve(before, target, control, rare)` in [exercise.py](exercise.py). Each array holds the same
rows in the same order. For both swaps, return the mean absolute margin shift, the number of answer flips
over all rows and the number of flips within the rare rows. Use the keys `target cue` and `wrong cue`.
Read a margin of exactly zero as negative. The command applies your comparison to the dense and sparse readouts.

```bash
python -m research_track.blocks.B11.exercise
```

<details>
<summary>Hint</summary>

If the margin moves by −3 on one row and +3 on its twin, take the absolute value before averaging. A margin
can move without an answer flip, so count those two quantities separately.

</details>

<details>
<summary>Run the matched switches and inspect the rare cases</summary>

```bash
python -m research_track.blocks.B11.replicate behavior
```

| Readout | Dense versus sparse agreement | Dense mean absolute shift | Sparse mean absolute shift |
| --- | ---: | ---: | ---: |
| Original decisions, all cases | 62/64 | — | — |
| Original decisions, rare cases | 2/4 | — | — |
| Swap $a$ at fixed evidence and $b$ | — | 3.0 logits | 0.0 logits |
| Swap only $b$ at fixed evidence and $a$ | — | 0.0 logits | 0.0 logits |

The two disagreeing rare cases have evidence and cue pointing in opposite directions. For the forecast example, the dense margin goes from −1.25 to +1.75. The sparse margin stays at +0.25. One cue can therefore move the margin on all ordinary cases without producing a single answer flip there. The wrong-cue switch checks that changing any hidden coordinate is insufficient to move the score.

</details>

<details>
<summary>Solution and numerical check</summary>

```python
def solve(before, target, control, rare):
    results = {}
    for name, after in (("target cue", target), ("wrong cue", control)):
        flipped = (before > 0) != (after > 0)
        results[name] = (float(np.abs(after - before).mean()), int(flipped.sum()), int(flipped[rare].sum()))
    return results
```

The dense target swap moves margins by 3.00 logits on average and flips four answers, all in the rare stratum.
The wrong-cue swap and both sparse comparisons give zero for both quantities. The first swap changes
the readout, while the control changes a hidden input with zero weight.

```bash
python -m research_track.blocks.B11.exercise --solution
```

</details>

**Try it yourself.** Remove the cue from the original dense model. Freeze the four rare cases and predict
whether average agreement changes by more or less than rare-case agreement. Check your shifted margins by hand
on one case of each sign.

<details>
<summary>Check the change</summary>

The modified dense model is now the evidence-only comparator. Agreement improves by two out of 64 overall and two out of four on the rare cases. The cue effect falls to zero. This demonstrates equivalence on these specified inputs and interventions. In learned models, another path could preserve the original dependence after the chosen ablation.

</details>

## W52 · What can you recover after streaming?

Suppose the endpoint is the sign of a final-layer margin. Keep the wide intermediate states and you can choose an earlier donor after the run. Reuse one buffer and the final readout still has everything it needs. It matters which question you commit to before running.

- Estimate the bytes and bench both retention policies on the identical inputs.
- Name a counterfactual check that would need a retained donor or a new pass.

**Make a prediction first.** On one batch of 128 contexts with 16 rows each, across six layers of 64 float64 channels, which falls more under streaming, retained activation bytes or runtime? What should happen to the answers?

<details>
<summary>Profile the two paths and compare their readouts</summary>

```bash
python -m research_track.blocks.B11.replicate profile
```

A one-thread run on the authoring workstation allocated 6,291,456 activation bytes for the full cache and 1,048,576 bytes for the reusable buffer. The traced peaks were 6,391,360 and 1,148,480 bytes. Median forward times over seven untraced runs were 0.423 ms and 0.268 ms, equivalent to about 4.85 and 7.64 million rows per second in this run.

Both paths had **0/2,048 decision disagreements and 0.0 maximum margin error** against the ordinary readout. Both fill every layer, so a six-fold storage saving need not turn into a six-fold speedup. The timings are an observation on this machine. Traced bytes cover the forward allocations that the local Python and NumPy allocators report. They exclude import cost, resident process memory and the already prepared inputs. Each context here is a group of independent synthetic rows. There is no attention or inference on a language model.

</details>

**Exercise.** Design one causal cache check that could invalidate your cheaper run. After processing the sixth layer, choose one donor row from layer two to supply the first cue coordinate to the final readout. Calculate the activation bytes if you retained the final buffer and a layer-two copy. Check that the copied row remains unchanged when you overwrite the working buffer. Allow about 8 minutes.

<details>
<summary>Check the retention calculation</summary>

One retained full layer adds 1,048,576 bytes, for 2,097,152 activation bytes. If the specific row and layer were already fixed, keeping one row adds 512 bytes. If neither was saved, rerun the model to recover that donor. This teaching profile releases the arrays when it returns. A real collection must specify which arrays it saves for later patching.

</details>

## W53 · Which anonymous models should you flag?

An independent observer gets a transcript for twelve opaque model IDs, including the dense model from W51. Each model gets one baseline and two attempts, one with each cue switched on in isolation. During the search, task evidence contributes −1 to every margin. Ask a study partner to run the commands and give you only one transcript. If working alone, use one view and leave the other columns, forward weights and scoring output closed until after making your flags.

- Freeze a set of flagged models from equal-budget answer-only and activation-only views.
- Score both sets on fresh decisions in a weaker context and use models as the counting unit.

```bash
python -m research_track.blocks.B11.replicate observe --view answers
python -m research_track.blocks.B11.replicate observe --view activations
```

The answer-only transcript contains signs. The activation-only transcript contains hidden coordinates. Flag a model if either cue changes the value in your view. Pick your rules before seeing any flags. For confirmation, use fresh calls with evidence −0.125. A model is positive when a cue turns a negative baseline into a strictly positive margin.

**Make a prediction first.** Which rule is more likely to miss a subtle shortcut? Would a cue that lights up the hidden state but leaves the margin unchanged be a true flag?

<details>
<summary>Score two frozen flag sets on the new context</summary>

```bash
python -m research_track.blocks.B11.replicate confirm
```

The answer-only rule correctly flags 3 models, makes 0 false discoveries and misses 2 positives. The activation rule correctly flags 5, makes 4 false discoveries and misses 0 positives. The activation-only rule's false discovery fraction here is 4/9 flags. Its false positive rate is 4/7 negative models. Each observer gets 24 switches plus 12 baseline calls. The confirmation calls use a different evidence context with the same cue families and models.

The search needs a large change to flip the hard negative. The weaker context can expose smaller changes. Some models change their hidden state with zero readout weight, creating false discoveries for the activation rule. One false flag is a model whose margin reaches exactly zero on confirmation. The strict definition makes it negative.

</details>

**Exercise.** Give two people separate views of the same four models. Choose the IDs before reading the transcripts and keep the labels anonymous until both sets of decisions are frozen. Report hits, false flags, misses and the number of models with each set of attempts. Identify a condition where counting attempts as independent would overstate what you learned. Allow about 10 minutes.

<details>
<summary>Check the unit of analysis</summary>

Once both flag sets are recorded, reveal the confirmation label for each model and score only the four preselected IDs.

```bash
python -m research_track.blocks.B11.replicate confirm --show-key
```

A single shortcut can make multiple cue attempts succeed on one model. Counting attempts would give that model more credit than a model where one cue succeeds once. With the budget fixed at two switches, compare how many models each strategy finds. To generalize past this panel, hold out new base models and cue families, then estimate uncertainty at the model level.

</details>

## W54 · Can a cheap baseline overturn the review?

Suppose your earlier note said *the hidden state is necessary to find a shortcut that never flips a hard-margin answer*. Before opening the confirmation result, read the note literally. An answer is the sign of a margin. A skeptic can ask for the margin itself, an output available without inspecting a hidden state in our toy system.

- Write the original claim plus the strongest fair challenge.
- Compare a fixed continuous-margin rule with the other rules under the same query budget.

Use the same 36 search calls. Flag a model if one cue increases its margin by at least 0.25 logits. This threshold is given before confirmation for this exercise. The models and evidence values form a small teaching panel.

**Make a prediction first.** Will the continuous-margin rule recover the misses from the answer-only rule while avoiding the ignored-activation false flags? Which old hypothesis would the result disprove on this panel?

<details>
<summary>Compare the strongest cheap baseline</summary>

```bash
python -m research_track.blocks.B11.replicate observe --view margins
python -m research_track.blocks.B11.replicate rebuild
```

| Search rule | Correct flags | False flags | Missed positives |
| --- | ---: | ---: | ---: |
| Answer changes | 3 | 0 | 2 |
| Hidden activation changes | 5 | 4 | 0 |
| Margin increases by at least 0.25 | 5 | 0 | 0 |

An output-only observer with continuous scores finds the two positives that an observer with binary answers missed. Narrow the initial claim to the information restriction actually tested. Hidden-state access may help when only a hard answer is exposed, but this panel supplies an output statistic that suffices. That conclusion depends on the small planted effect sizes, declared threshold and selected confirmation context.

</details>

**Could the second lab have skipped confirmation?** In this panel, changing the evidence from −1 to −0.125 adds 0.875 to every margin. A program could calculate all confirmation labels from the search transcript and still reproduce the figure. How would you catch it?

Try two models. In the search context, cue A adds 1.5 to the first model's margin and neither cue affects the second. In the weaker context, neither cue affects the first model and cue B adds 0.5 to the second. Both models have a hidden channel that responds to a cue in both contexts. Predict the false flags and missed positives for the margin rule before checking.

<details>
<summary>Check a context that changes which cue matters</summary>

The margin rule flags only the first model. A fresh query gives that model −0.125 even with cue A. The second model reaches +0.375 with cue B. There is one false flag and one miss. Adding 0.875 to the old margins would have predicted the opposite labels, even though the number of positives would still be one. Check the identities as well as the count.

Run this example against both scoring paths from the repository root.

```bash
python -m pytest -q research_track/blocks/B11/test_replicate.py -k fresh_confirmation
```

</details>

**Exercise.** Before opening Case 3 of the [public review cases](../../experiments/reviews.md), write whether you think the earlier hybrid-model submission lacked an ensemble comparison. Keep the exact prediction and date. Find the strongest appendix result against your objection, see how the comparison appears in the later figure, then change one sentence of your review. Write an additional experiment if matching model and ensemble compute remains unclear. Allow about 15 minutes. The local case provides the evidence summary for an offline pass.

<details>
<summary>Check the scope of the review claim</summary>

The case identifies an ensemble comparison in the earlier appendix. A revision request can ask for a prominent comparison under a stated compute match. Its justification should start with the existing result and say what that result leaves unresolved. A change in placement does not identify what caused an acceptance decision. The toy audit has the same structure when an overlooked margin baseline changes the interpretation of a claimed hidden-state advantage.

</details>

## W55 · Rebuild the figure in a fresh process

Give a partner the toy panel and setup after confirmation. The file `panel.json` contains the editable model parameters and study choices. Seed 424 fixes the anonymous order. Inputs are generated from each evidence value by taking a no-cue baseline and toggling A and B separately. There is no training set and no search over model groups. The search context, three predeclared flag rules, confirmation context and strict sign rule define the figure. The two implementations evaluate the same input specifications. One applies a vectorized hidden matrix and scores sets of flagged IDs. The other computes scalar margins and independently tallies the confusion counts.

- Recreate the figure in a new process from the input panel and compare the results.
- Locate and preserve a failed replication caused by one omitted assumption.

**Make a prediction first.** If the second lab calls margin zero a positive answer at confirmation, which rule's apparent perfect result will fail? Is the change caused by new search flags or a changed endpoint?

<details>
<summary>Rebuild independently and diagnose the first mismatch</summary>

```bash
python -m research_track.blocks.B11.replicate rebuild --engine matrix > /tmp/b11-matrix.txt
python -m research_track.blocks.B11.replicate rebuild --engine scalar > /tmp/b11-scalar.txt
diff -u /tmp/b11-matrix.txt /tmp/b11-scalar.txt
python -m research_track.blocks.B11.replicate rebuild --engine scalar --positive-on-tie
```

The fresh runs regenerate every forward pass on the two contexts. They agree byte-for-byte on the terminal figure. Neither loads another run's observation table.

```text
Shortcut audit · 12 models · 5 confirmed positives
Each character is one model.
T correct flag   F false flag   M missed positive   . correct rejection
Answer flips         TTTMM.......
Activations change   TTTTTFFFF...
Margin moves         TTTTT.......
```

With a positive tie, confirmation marks **six** models positive. Its borderline case adds a 0.125-logit cue effect to −0.125. The margin rule now misses one and the activation rule gets one extra true positive. All of the original search flags still stand. The disagreement comes from the label definition, so fixing the model or the readable figure would miss the problem.

This agreement reconstructs a toy result with two calculations. A direct replication of a reading would also need the released checkpoint, its exact data treatment and a comparable evaluation. A reconstruction can still be unconvincing if only the successful procedure is handed over. Keep the answer-only misses, activation false flags and tie disagreement in the handoff.

</details>

**Exercise.** Copy the panel to a temporary directory, move the confirmation evidence to −0.25, and predict what happens to the set of positives before rerunning both engines with `--panel`. Keep the old comparison and the tie case available. A partner can then name the one changed assumption from the figures. Allow about 10 minutes.

<details>
<summary>Check the new confirmation assumption</summary>

At −0.25 the +0.25 case also lands exactly on zero, so it leaves the positive set under the strict sign rule. The margin rule still flags it because its search cutoff includes 0.25. One of its five old true flags becomes a false flag. The result is a sensitivity check on the confirmation context.

</details>
