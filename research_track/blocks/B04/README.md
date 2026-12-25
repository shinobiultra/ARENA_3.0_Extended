# Does the feature explanation survive?

A frozen classifier answers whether an object is **on** a shelf. Its state also carries the
object's name. In the first two topics, mugs are usually on the shelf and bowls are usually
beside it. A short dictionary code can make a good copy of that state while changing the
answer. Over five weeks, you'll find where the copy goes wrong, then see whether a feature,
a classifier and a feature description survive different kinds of change.

This is a synthetic analogue of the [Goodfire seminar's features and geometry work](../../guides/goodfire.md).
You know which direction the frozen classifier reads, and which words and relations generated
each state. In an open-model study you'd have to establish both. Read the host lesson for each
week before running its comparison. For W19, start with the quiet-probe experiment in the
[small experiment examples](../../experiments/README.md).

From the repository root, use the course Python environment with NumPy. The five comparisons
take under a second of CPU time on one BLAS thread, excluding interpreter startup. The optional
figure regeneration needs Matplotlib. Allow about 20–35 minutes per week for the exercise and
write-up. In each command below, set the thread limits once in your shell.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B04.dictionary --week W16
python -m pytest -q research_track/blocks/B04
```

Replace `W16` with that week's number, or pass several names after `--week`. With
no week specified, the program prints W16–W19 and the W20 prediction instructions.
W20 scores have a separate reveal so you can use the analyst packet first.

### The shared experiment

Think of the frozen state as ten coordinates that someone has mixed by an orthogonal
rotation. One coordinate is large and carries the noun *mug* versus *bowl*. A smaller one
carries *on* versus *beside*, with noise. The donor reads only the smaller coordinate.
A document supplies four examples with a common background and two of each relation.
For topics 0 and 1 the probability of agreement between `mug` and `on` is 90%.
For the new topic 2 it is 10%. Independent noise in the quiet coordinate leaves some
donor errors even when the dictionary is out of the picture.

| Split | Synthetic document seed | Documents | Rows | Role |
|---|---:|---:|---:|---|
| TRAIN | 101 | 192 | 768 | Fit the center, SAE and PCA. Use only the first eight documents' labels for ridge. |
| DEV | 102 | 48 | 192 | Nominate one atom, calibrate descriptions and fix the high-activation cutoff. |
| ID test | 103 | 72 | 288 | Evaluate on new documents from the original topics. |
| Topic 2 test | 104 | 96 | 384 | Evaluate the frozen probes and descriptions under a reversed cue. |

All rows of a document stay together. The document numbers in the console are local to
each split. The train labels never enter the SAE. No result here estimates performance on a
real text corpus. The split design, training schedule and comparison settings are in
`research_track/blocks/B04/dictionary.py`.

## W16 · Build a dictionary

When a photograph is compressed, a small mark can disappear while most pixels are close to
the original. Ask the same question about an activation. Train an encoder that scores eight
features, keeps at most one positive score, and decodes that score by adding a multiple of
one unit vector to the training mean. The encoder and decoder start tied and are updated
separately. Training minimizes half the summed squared reconstruction distance per row
using 550 batches of 96 sampled TRAIN rows. The learning rate is 0.08 for the first 275
steps and 0.03 for the rest. The decoder rows are renormalized after every update.

Count only positive coefficients. Zeros imposed by the TopK gate do not count. Call an atom *dead on
this split* if it never fires there. Substitute the reconstructed state into the original
binary head. Compare its outputs with a rank-one PCA reconstruction trained on exactly the
same states. Add the entire original residual back as a positive control for the substitution.

**Make a prediction first.** If the SAE and rank-one PCA have nearly the same mean squared
distance, how often will the SAE change the frozen donor's answer? Predict under 5%, 5–20%,
or over 20%. Then run `--week W16`.

### Try it · Count the flips in the raw rows (10 minutes)

Consider a shortcut that answers `on` for mugs and `beside` for bowls.
Before running the comparison, predict how the SAE's donor flip rate will differ
between examples where this rule agrees with the relation label and examples
where it disagrees. What would it take to show that the SAE follows the noun
on **every** row? What should happen when you add back the full residual?

```bash
python -m research_track.blocks.B04.exercise
```

Open [`exercise.py`](exercise.py) and complete `solve(mug, relation, donor_logits,
sae_logits, restored_logits)`. The booleans `mug` and `relation` are true for
`mug` and `on`, respectively. A logit at or above zero predicts `on`.
Use the signs of the original and SAE logits to count donor flips. Return a
2×2 array with rows for noun-rule agreement and disagreement with the label,
in that order. Use columns for no flip and flip. Also return the count of SAE
answers that match the noun rule and the count of donor flips after adding the
full residual. Rerun the command and inspect the raw rows. Find an example
where the donor changes its answer and ask whether the change fixes or causes
an error. Run `python -m pytest -q research_track/blocks/B04/test_exercise.py`
to check your implementation on a small fixture.

<details>
<summary>Reveal reconstruction metrics, raw rows and flip counts</summary>

These are the first four test rows plus the first two in which the noun rule
disagrees with the relation label. Row IDs and document IDs are local to the
frozen test split. Logits are rounded for display.

| Row | Document | Noun | True relation | Donor logit | SAE logit | Donor answer | SAE answer |
| ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| 0 | 0 | bowl | beside | +0.673 | −1.028 | on | beside |
| 1 | 0 | mug | on | +1.470 | +0.997 | on | on |
| 2 | 0 | mug | on | −0.477 | +1.125 | beside | on |
| 3 | 0 | bowl | beside | −0.045 | −1.371 | beside | beside |
| 13 | 3 | bowl | on | +4.759 | −1.283 | on | beside |
| 18 | 4 | bowl | on | +1.627 | −1.076 | on | beside |

Row 0 flips and fixes a donor error. Row 13 also flips, but the donor was
right and the SAE takes the noun shortcut. Both count once in their respective
flip columns.

```python
def solve(mug, relation, donor_logits, sae_logits, restored_logits):
    donor = donor_logits >= 0
    sae = sae_logits >= 0
    flip = donor != sae
    agree = mug == relation
    table = np.array([
        [np.count_nonzero(group & outcome) for outcome in (~flip, flip)]
        for group in (agree, ~agree)
    ])
    noun_matches = np.count_nonzero(sae == mug)
    restored_flips = np.count_nonzero((restored_logits >= 0) != donor)
    return table, noun_matches, restored_flips
```

| Noun rule versus relation | No flip | Donor flips | Flip rate |
| --- | ---: | ---: | ---: |
| Agree | 216 | 40 | 40/256 (15.6%) |
| Disagree | 3 | 29 | 29/32 (90.6%) |

The SAE makes the same predictions as the noun rule on **288/288** held-out
rows. Adding back the full residual gives **0/288** donor flips. The split
makes the shortcut easy to miss in a pooled score because most rows agree
with it. Counting separately shows where it changes this donor's answer.

```bash
python -m research_track.blocks.B04.exercise --solution
```

| Replacement on 288 test rows | Mean active | Dead | Squared distance / row | Mean donor KL (nats) | Answer flips |
|---|---:|---:|---:|---:|---:|
| SAE width 8, k=1 | 1.00 | 6 | 2.503 | 0.178 | 24.0% |
| PCA rank 1 | 1.00 | 0 | 2.491 | 0.177 | 24.0% |
| SAE plus original residual | 1.00 | 6 | 0.000 | 0.000 | 0.0% |

A donor answer flip compares against the original head on the same row. The original head
can already be wrong. For row 0, the logit goes from +0.673 to −1.028. The discarded
residual has a +1.700 logit contribution, up to rounding. Putting it back restores the
score by construction. Even relation recall alone would miss this behavior. It is 86.8%
on the 144 positive rows for all three reconstructions, which may reach the same aggregate
rate on different examples.

</details>

**Exercise.** Write your own `topk` for batches. Verify it returns a zero row when all
preactivations are negative and retains at most `k` entries. Then restore only the component
of the residual along the frozen readout. Predict which recorded metrics will recover.
Allow 15 minutes.

<details>
<summary>Check your repair</summary>

For unit readout direction $q$, restore $((x-\hat x)\cdot q)q$. The logit returns
exactly because the readout depends only on the projection onto $q$. Squared distance
need not return to zero. This projection uses privileged knowledge of the donor and is a
diagnostic upper bound for preserving its decision.

</details>

## W17 · Compare the sparsity–fidelity points

Compare widths 8 and 16 at $k=1$ and $k=3$, keeping the data, batch budget,
learning rates and dictionary seed 11 fixed. For unequal width fits, sharing a seed
does not make the random initialization identical. Pair the evaluations on the same
documents. Report both the actual number of active scalars and the mean donor KL,
$D_{\mathrm{KL}}(p_{\rm donor}\Vert p_{\rm rec})$, between each pair of binary
output distributions. KL is zero when the probabilities agree, even on examples both
classify incorrectly.

**Make a prediction first.** The $k=3$ codes can carry more directions.
Will the setting that reconstructs the state best also give the smallest donor KL?
Write down a ranking before running `--week W17`.

<details>
<summary>All four settings on a shared active-count axis</summary>

![Mean squared reconstruction distance drops at three active coefficients, while KL rises for both widths](frontier.png)

| Width | k | Mean active | Dead atoms | Squared distance / row | Mean KL (nats) | Flips |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 1.00 | 6 | 2.503 | 0.178 | 24.0% |
| 16 | 1 | 1.00 | 13 | 2.495 | 0.181 | 24.3% |
| 8 | 3 | 3.00 | 0 | 0.936 | 0.198 | 25.0% |
| 16 | 3 | 3.00 | 0 | 0.839 | 0.232 | 27.8% |

At $k=1$, wider minus narrow KL is +0.003 nats with a 95% paired document interval
of [−0.004, +0.014] nats. The interval comes from 1,000 whole-document resamples with seed 59,
keeping both predictions together within every document. It describes resampling of these
72 documents with the two trained fits fixed. It does not cover varying model seeds.
For the 16-wide fit, the jump from one to three active scalars lowers reconstruction
distance and raises KL. Optimizing distance alone did not protect the quiet readout.

</details>

**Exercise.** Before running more fits, suppose you need squared distance below 1.0 and
want the lowest donor KL among those that qualify. Use the table to name a tentative
choice, then decide which split would be needed for its independent evaluation.
Regenerate the two plots with the command below and add an intermediate $k=2$ pair
on DEV in a scratch copy. Allow 20 minutes.

```bash
python -m research_track.blocks.B04.dictionary --week W17 --plot /tmp/b04-frontier.png
```

<details>
<summary>Check the selection rule</summary>

Both $k=3$ settings qualify in the table and width 8 has lower KL. That selection
used ID test outcomes. Fit and apply a rule on DEV to earn a fresh evaluation on a new
sample. Plot both added settings even if neither qualifies.

</details>

## W18 · Are the units stable?

Fit the same width-8, $k=1$ dictionary with seed 29 on the same frozen donor and TRAIN
documents. Flat unit indexes have no meaning across fits. Match atoms by taking the
largest remaining signed cosine above the declared 0.80 cutoff, then removing both
partners from the candidate pool. This greedy rule can leave atoms unmatched and gives
a repeatable baseline for exploring more global matchers. A sign reversal would change
the effect of a nonnegative code.

To measure a matched pair, ask three separate questions on the 288 ID test rows.
Do the atoms fire on the same rows? Do their twenty largest positive activations
pick the same examples? If you subtract each atom's contribution from the original
state, do the corresponding logits move by the same amount? For firing overlap, divide
the number both fire on by the number either fires on. Fewer than twenty positive examples
makes a top-20 overlap unavailable. For a different test, add one unit of each candidate
direction to the donor state. Compare all candidate directions, those that fire at least
once on these test rows, and matches in which both partners fire somewhere on the split.

**Make a prediction first.** Can a pair with cosine above 0.98 have top-20 overlap below
0.70, or does near alignment settle its explanation? Run `--week W18`.

<details>
<summary>Seed changes, partial matches and the rotation control</summary>

The same dictionary matched 8/8 to itself. An independently seeded unit-normalized
random dictionary matched 0/8. The independent trained fit matched 2/8, leaving 15.1%
of its summed activation on unmatched atoms. The unmatched set uses the **candidate**
seed 29's mass as its denominator.

| Fit 11 → fit 29 | Cosine | Firing overlap | Top-20 overlap | Mean absolute difference between ablation logit shifts |
|---|---:|---:|---:|---:|
| 4 → 2 | 0.999 | 1.000 | 0.950 | 0.019 |
| 6 → 1 | 0.987 | 0.681 | 0.550 | 0.185 |

The second pair has nearly parallel decoder directions but the encoders fire at different
strengths and on different examples. The unit addition asks how sensitive the head is
to a direction, even if the encoder never uses it.

| Candidate subset on ID test | Atoms | Mean absolute shift (logits) | Equal-norm random control (logits) |
|---|---:|---:|---:|
| All | 8 | 2.454 | 4.037 |
| Fires at least once | 3 | 0.417 | 2.791 |
| Matched, with both partners firing | 2 | 0.406 | 1.631 |

Five candidate atoms never fire on this split. Including them raises the all-atom mean
well above the active-atom mean. Each row uses the same number of directions from an
independently generated unit-vector bank, taking the same indices as the candidate
subset. These small control sets give descriptive comparisons. A zero addition moves
the logit by 0.000. To assess the shifts from removing contributions the encoder
actually used, read the paired ablation results above.

Next, replay the identical examples with donor basis seed 17 while keeping dictionary
seed 11. The donor itself is unchanged up to re-basing, with a maximum per-row logit
difference of $1.1\times 10^{-14}$. Matching the refit atoms gives three raw matches
and two after rotating back into the reference basis. An exact rotation-only control
matches 8/8 after mapping back. Alignment removes the coordinate transform, while
refitting with the same numerical seed in a different basis can still land in a
different solution.

</details>

**Exercise.** Move the cutoff to 0.995. Predict which pair remains and how the
unmatched-mass denominator changes. Then design a stronger seed control by rotating
both the donor data and the SAE initialization into the new basis. Allow 20 minutes.

<details>
<summary>What your comparison isolates</summary>

Pair 4 → 2 remains. The denominator is still all activation in the candidate fit.
More activation may go in the numerator. The rotated initialization lets you distinguish
a changed starting geometry from a mere re-expression of the same model and data.
The 0.80 threshold was a convention. Raising it changes the definition of a match.

For a separate prevalence check, suppose a threshold catches 80% of true positives and
raises an alert on 10% of true negatives. On 1,000 examples at 20% prevalence, precision
is $160/(160+80) = 2/3$. Halve the prevalence and keep both rates fixed. Now precision
is $80/(80+90) ≈ 0.47$. A drop of this kind does not by itself establish worse
class-conditional performance. Measure both rates on the new population.

</details>

## W19 · Does a sparse probe survive a new topic?

Predict the true relation using all ten raw coordinates, eight PCA coordinates, eight
seeded random orthonormal projections or eight SAE code coordinates. Dimensions fit
in the ten-dimensional state. The SAE has eight output slots but only one can be
positive per row, so the two notions of capacity differ. All four ridge fits use the
same 32 labeled TRAIN rows from eight documents, the same penalty 0.1 and the same zero
decision threshold. Center on training data. Avoid per-feature scaling so that the
comparison retains the variance geometry. The fixed penalty applies to the coefficients
in each method's own units.

In topic 2 the cue reverses. Fix a practical equivalence margin of ±5 percentage
points on the SAE-minus-raw accuracy difference before inspecting the scores. Compare
per-topic counts and the document-resampled difference on the shifted topic.

**Make a prediction first.** On topics 0 and 1, will any pair of probes differ by more
than five points? Which probe will best retain accuracy on topic 2? Run `--week W19`.

<details>
<summary>Same 32 labels, new topic</summary>

| Representation | Topic 0 | Topic 1 | Topic 2 |
|---|---:|---:|---:|
| Raw | 128/144 | 127/144 | 141/384 (36.7%) |
| PCA | 127/144 | 127/144 | 43/384 (11.2%) |
| Random projection | 120/144 | 125/144 | 58/384 (15.1%) |
| SAE | 128/144 | 128/144 | 33/384 (8.6%) |

The raw probe beats the SAE on topic 2 by 28.1 points. The signed difference
SAE minus raw has a 95% paired document interval of [−32.8, −23.7] percentage points,
outside the declared equivalence band. Both score below the always-`on` baseline on
topic 2. The frozen donor reads the quiet coordinate and scores 339/384 on topic 2.
Knowing the quiet direction by construction gives it a different information budget
from a probe fitted to 32 labels. The interval is conditional on the fixed labeled
subset and this one constructed new topic.

</details>

**Exercise.** Draw fresh eight-document labeled subsets from TRAIN and compare their
paired topic-2 results. Keep their IDs common across methods. Then write down a
separate scale-matched ridge comparison you would run on new held-out documents.
Allow 25 minutes.

<details>
<summary>What stays paired</summary>

Within one repeat, use the same eight documents for all probes and the same held-out
documents for evaluation. Spread across labeled subsets captures label-sampling
sensitivity. Bootstrapping the existing 96 test documents conditional on one fit
does not estimate that quantity. To isolate scale, use DEV to decide on training-only
feature scaling or tune a penalty for each representation under the same label budget,
then freeze that comparison before using a new holdout.

</details>

## W20 · Make a description predict new activations

On DEV, nominate the width-8 atom with the largest mean activation gap between *mug*
and *bowl*. Fix “high” as strictly above the 75th percentile of that atom's DEV
activations. Compare rival descriptions using numerical predictions fitted on DEV.
One predicts a constant response for each relation and one predicts a constant
response for each noun. A revised noun rule also gets the generator's strength
value within the *mug* group. The caption alone does not include that scalar.
The thresholds and fitted descriptions travel unchanged to topic 2.

A description can correctly locate which contexts activate the atom, yet miss when
the activation is unusually strong. Measure both tasks. For high activation use
the four detection counts. For strength use absolute error in activation units,
once averaging all rows and once averaging the four noun–relation cell means
equally.

**Make a prediction first.** Will *mug beside* or *bowl on* have more high activations?
If your description just says “mug,” will its single fitted value correctly predict
the high-activation tail? Run `--week W20` for the two ways to proceed.

**Exercise.** Have a partner run the export and send you just the packet before you see
any scores or the scoring code. The packet supplies 24 labeled DEV captions, the
fixed high-activation cutoff, and 384 shuffled held-out captions with trial IDs. Make a
binary high flag and a numerical activation estimate for every trial. A concise
condition-to-prediction rule can fill the repeated captions. Give both caption-only
observers the same packet. To test changed access, export a second packet with
`--include-strength`, which adds the synthetic input scalar without changing IDs.
Allow 25 minutes.

```bash
python -m research_track.blocks.B04.dictionary --blind-packet > /tmp/b04-captions.json
python -m research_track.blocks.B04.dictionary --blind-packet --include-strength > /tmp/b04-strength.json
```

Save your submission as a JSON list with one record per `trials` ID. For example,
`{"id": "case-001", "high": false, "activation": 0.0}` is a valid individual record.
The two predictions are scored separately. A facilitator can score frozen submissions
locally and return the aggregate metrics.

```bash
python -m research_track.blocks.B04.dictionary --score-predictions /tmp/b04-submission.json
```

For the solo comparison, first record your forecast, then run
`python -m research_track.blocks.B04.dictionary --week W20 --reveal-w20`
or open the results below. If you are taking part as a blinded analyst, save the
solo comparison for after you submit.

<details>
<summary>The lexical decoys and the failed explanation</summary>

The nominated atom is 6 and the cutoff is 2.750. A rule for *on* has large strength error
under the cue shift. A constant *mug* score is much closer in strength but still
predicts zero high activations. Adding strength recovers 37 of the 77 high activations,
with 24 false alerts.

| Description | TP | FP | FN | TN | Pooled MAE | Equal-cell MAE |
|---|---:|---:|---:|---:|---:|---:|
| Relation | 0 | 0 | 77 | 307 | 2.322 | 1.397 |
| Noun | 0 | 0 | 77 | 307 | 0.116 | 0.135 |
| Noun and strength | 37 | 24 | 40 | 283 | 0.107 | 0.124 |

*Mug beside* has 71 high activations out of 173, while *bowl on* has zero out of
178. The other cells have 6/14 high for *mug on* and 0/19 for *bowl beside*. Pooled
strength error emphasizes the common cue-conflict rows. Equal-cell error asks how the
rule does on a typical noun–relation cell in this experiment. Keep support next to the
scores because the small cells contribute as much to the equal-cell measure.

A description that survives here is “the atom tracks the synthetic mug cue, and its
strength varies with the cue magnitude.” That describes the atom. The frozen donor's
head still reads the quiet relation coordinate.

</details>

<details>
<summary>What to record for the next analyst</summary>

Record the frozen threshold, both predictions and whether each description saw the
strength. The scorer pairs by ID and reports the four detection counts, pooled MAE
and equal-cell MAE. Compare rules with the same input access to assess a description
change. Compare the extra-input arm separately to assess the value of the strength
scalar. The course ships the synthetic generator. Giving observers access to the
scorer or feedback between attempts would end blinding. The fixed programmatic
descriptions above supply a solo comparison.

</details>
