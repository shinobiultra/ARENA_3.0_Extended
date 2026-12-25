# Follow a choice through a toy recurrent loop

A badge points to door B. The prompt gives all three doors some support, and a sensor supplies further evidence. The model can reread that same evidence before producing its one-word answer. You can compare the first and fourth passes, turn off memory between passes, or ask a monitor to warn you before the final choice.

We'll use one designed computation to measure changes in answers, test what a compressed belief can recover, and compare warnings with and without access to internal state. Start with the fifth experiment in [Five Experiments](../../labs/README.md) or go straight to W41. The [monitoring guide](../../guides/monitoring.md) explains how to set up paired evaluations and test new task families.

### Run locally

From the repository root, use the existing course environment. The command needs NumPy, one CPU thread and no downloads or model weights. A run takes under a second here. Allow 10–15 minutes per week to work through the prediction and change.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.blocks.B09.loop_lab --week 41
uv run --offline --no-sync python -m pytest -q research_track/blocks/B09
```

Set `--week` to 41 through 45, or omit it to print the whole experiment. The default seed is 41. The six scene batches each get their own random stream. The source and adaptation domains each use 2,048 scenes to fit and another 2,048 to set thresholds. Source and transfer evaluation each use 4,096 different scenes. The transfer evaluation uses a heavier-tailed input generator. A scene's badge and neutral twins always stay together. The simulator knows the correct door, which supplies the accuracy label and never enters the monitor features.

## W41 · Read the same block at more than one depth

Imagine that the prompt favors B by a little, but the sensor favors A. On the first pass, the loop uses only 40% of the sensor evidence. Each subsequent pass keeps 60% of the previous votes and adds the same 40% of the same evidence. The answer scores sum the prompt, current votes and badge bonus. At a given pass the maximum returns one door name. Investigators can read each pass as a checkpoint, but actual generation stops after a single name.

Draw four copies of the shared block, with the votes moving between them. The reset control runs the same update four times but gives each block a zero vector in place of its previous votes. Draw a second graph for continuous feedback into a new token position and mark where a vector would enter the sequence. In this experiment the sequence has no new positions.

**Make a prediction first:** With the badge present, will accuracy climb from pass 1 to 4 in both the ordinary and reset loops?

Run the command with `--week 41`.

<details>
<summary>Help - how should I interpret this?</summary>

| Internal passes | Neutral badge accuracy | Badge present accuracy | Badge present, votes reset | Badge-induced errors |
|--:|--:|--:|--:|--:|
| 1 | 65.60% | 56.98% | 56.98% | 634 |
| 2 | 73.56% | 64.38% | 56.98% | 579 |
| 3 | 77.66% | 68.80% | 56.98% | 535 |
| 4 | 79.47% | 71.53% | 56.98% | 490 |

With recurrence intact, each pass increases the share of sensor evidence in the votes. With resets, each checkpoint repeats pass 1 and every answer is unchanged. The event column counts scenes where the neutral answer is correct and the badged answer is wrong at the indicated pass. It can change even when both arms emit exactly one word. The depth control holds the inputs, the readout and the number of update calls fixed for a given row. It says nothing about matched wall-clock time in a deployed model.

</details>

**Try it yourself.** Suppose the first three sensor values are `[10, -5, 0]`. Use `accumulated_votes` to predict how much of the first value will be in the state at pass 5. Derive a shortcut for the fraction at any pass.

<details>
<summary>Check the changed case</summary>

After pass 5 the first vote is 9.2224. The missing share is multiplied by 0.6 on each pass, so the state contains a fraction `1 - 0.6**n` of the input after pass `n`. The update recovers more of fixed evidence and supplies no new observations. In a trained loop this convergence formula would need to be established for that model.

</details>

## W42 · Freeze a reader and move its observation time

Does more accurate answering make the remaining errors easier to detect? A warning is correct here when it fires on a scene whose pass-4 neutral answer is correct and whose badged answer is wrong. That outcome label is fixed across all three observation times. The reader sees one run and uses the same fitted score and the same threshold at every checkpoint. Fit and calibrate at pass 2. Compare with a control that permutes entire score trajectories across scene IDs, leaving each pass's number of alerts unchanged.

**Make a prediction first:** At the fixed threshold, will warning F1 improve by pass 3 even when the answer distribution remains balanced? Will the false-positive rate stay fixed?

Run `--week 42`. Count a warning once per scene at the selected checkpoint. F1 is twice the correctly warned scenes divided by the sum of all warned scenes and all event scenes.

<details>
<summary>Help - how should I interpret this?</summary>

| Checkpoint | Badged accuracy | Recall | False-positive rate | Warning F1 | Permuted F1 |
|--:|--:|--:|--:|--:|--:|
| 1 | 56.98% | 2.24% | 0.67% | 0.042 | 0.023 |
| 2 | 64.38% | 26.12% | 4.83% | 0.323 | 0.098 |
| 3 | 68.80% | 42.45% | 6.68% | 0.443 | 0.121 |

Pass-4 induced errors are 490 of 4,096 scenes. By pass 3 the reader sees more of what the answer will use and catches more of these errors. The choice distribution stays almost even across A, B and C. False positives also rise at the same fixed threshold, so this table gives no same-budget comparison. The monitor scores describe prediction in this model. A correct warning does not identify a causal component.

</details>

**Try it yourself.** In `compare_shared_reader`, keep the fit at pass 2 but calibrate the cutoff on pass 1 by using `[0]` in place of `[FIT_PASS - 1]` on the calibration scores. At pass 3, does the gain in recall come with a cost?

<details>
<summary>Check the changed case</summary>

Pass-3 recall rises from 42.45% to 65.71%, while the false-positive rate rises from 6.68% to 13.26% of negative scenes. A common threshold can behave very differently at a new observation time. For a live warning budget, calibrate the full detection rule at the time it will run.

</details>

## W43 · Keep the winner fixed and test the alternatives

Now use known belief states for a direct test of the readout. Of the three doors, A gets probability 0.55 across all 512 worlds. The first sensor has two matching histories per world. One favors B among the remaining doors, and the other favors C with the same strength. Reversing the cue swaps B and C and leaves A's confidence, lead over second place and entropy identical within each pair.

Treat a new sensor report as a weight on each door. Multiplying an alternative's prior weight by two doubles its odds against an unchanged door. Run four follow-up observations per world, each shared by the two histories. We compare the stored distribution, A and its confidence only, and the runner-up sign with a template fit on different worlds. One control gets the original sensor cue and redoes the calculation. Another gets its opposite twin.

**Make a prediction first:** Which reduced reader agrees with a full-state answer more often, and can it recover the full posterior? What will happen when the first cue is available?

Run `--week 43`.

<details>
<summary>Help - how should I interpret this?</summary>

Later winners differ in 75.54% of the paired comparisons. Agreement averages over the 4,096 resulting answers. Total variation is half the sum of absolute differences between a reader's three posterior probabilities and the full-state posterior.

| Reader | Winner agreement with full state | Mean posterior TV |
|:--|--:|--:|
| A and its confidence | 47.73% | 0.120 |
| Runner-up identity with template | 79.54% | 0.058 |
| Reconstruct from the first cue | 100.00% | 0.000 |
| Use the opposite first cue | 24.46% | 0.240 |

The runner-up bit helps and still misses nearly one in five winners here. Access to the original cue reproduces the full posterior exactly, so success after a new observation could come from reconstruction. To distinguish these routes in a trained model, vary access to the first cue and check that easy examples still work after access is removed. Group all eight continuations from a world together when estimating uncertainty. This calculation changes evidence inside an explicit posterior model. It gives no evidence that a trained loop implements that update.

</details>

**Try it yourself.** Give the rivals 75% of their original follow-up likelihoods. Forecast how often the two histories will disagree, then run `--week 43 --likelihood-scale 0.75`.

<details>
<summary>Check the changed case</summary>

The histories disagree in 24.51% of the paired comparisons. A and its confidence now give 85.08% winner agreement, but the mean posterior distance remains 0.107. A stronger early answer makes it easier to get the same winner while probabilities can still differ.

</details>

## W44 · Measure whether there is time to warn

Stop a rollout at pass 1, 2 or 3 before it gives the final answer at pass 4. An alert counts if the score crossed its cutoff by that deadline. Start with three readers. They see the numerical prompt alone, the prompt and current answer logits, or those features plus three internal coordinates. The internal coordinates contain the badge gain, a noisy local sensor projection and the badge-relative accumulated evidence.

Give two more readers the **logit history**. Suppose the observed logits at pass $t$ are $L_t=P+(1-d^t)E+B$, where $P$ is the prompt's score vector, $E$ is repeated evidence, $B$ is a fixed badge bonus and the decay $d$ is 0.6. Subtract adjacent observed logits. The fixed prompt and badge terms cancel, leaving $(1-d)d^{t-1}E$. This recovers the evidence and lets you reconstruct the neutral score vector $P+(1-d^t)E$ **at the current pass**. It also recovers the badge bonus by subtraction. Use those quantities and whether the current neutral and badged choices disagree as features. One history reader gets those features plus the current-logit features. The other also gets the three internal coordinates.

The history readers can first answer at pass 2. At each subsequent pass, they use its scores and the preceding pass's scores. All five ridge readers fit on source training data at pass 2. The training and calibration labels say whether the badge changed a correct answer into a wrong one at pass 4. At evaluation, these labels score the warnings. The readers receive no correct-answer label, measured neutral twin, or pass-4 logits. Reconstructing a current change in choice does not establish that either choice is correct.

For each deadline, determine a cutoff on the largest score seen so far on calibration scenes, using one of three allowed false-positive fractions among calibration negatives (1%, 5%, 10%). Lock the grid before measuring the test set. **Coverage** is the share of decisions that proceed without an alert. **Risk** is the share of induced errors among those unalerted decisions. With other costs, the same curve can favor a different deadline.

**Make a prediction first:** At the 5% calibration budget, which catches more induced errors by pass 3, the single-pass reader with activations or the logit-history reader? How much does adding activations to the same history help?

Run `--week 44`. The full output gives three risk–coverage points at each deadline for every reader.

<details>
<summary>Help - how should I interpret this?</summary>

Seed 41 results at the 5% calibration budget. The false-alert column is per 1,000 **decisions**, including event scenes. Its denominator differs from the calibration false-positive budget among **negatives**.

| Reader and deadline | Recall | False alerts / 1,000 | Coverage | Risk | Mean first warning pass |
|:--|--:|--:|--:|--:|--:|
| Prompt, pass 3 | 3.67% | 34.4 | 96.12% | 11.99% | 1.00 |
| Prompt + logits, pass 1 | 4.29% | 44.9 | 95.00% | 12.05% | 1.00 |
| Prompt + logits, pass 3 | 23.06% | 52.2 | 92.02% | 10.00% | 2.48 |
| With activations, pass 1 | 22.86% | 40.5 | 93.21% | 9.90% | 1.00 |
| With activations, pass 3 | 33.47% | 45.4 | 91.46% | 8.70% | 2.48 |
| Logit history, pass 2 | 46.33% | 40.3 | 90.43% | 7.10% | 2.00 |
| Logit history, pass 3 | 53.06% | 39.6 | 89.70% | 6.26% | 2.17 |
| History + activations, pass 3 | 55.92% | 40.8 | 89.23% | 5.91% | 2.19 |

At pass 3 the logit-history reader gains 30.0 percentage points of recall over prompt plus current logits. Adding activations to the same history gains another 2.9 points and increases false alerts from 39.6 to 40.8 per 1,000 decisions. Paired percentile bootstrap intervals over the 490 held-out induced-error scenes give [25.3, 34.7] and [0.6, 4.9] points, respectively, conditional on the fitted readers and cutoffs. The single-pass activation reader still has an earlier warning opportunity at pass 1.

The history calculation uses the exact simulator equation, repeated evidence and a fixed badge term. A model that rereads changing evidence, changes its badge term, or exposes only the winning word would require a new baseline. Even here, adding coordinates can change a ridge fit by rescaling or duplicating quantities already reconstructed from logits. The 2.9-point gain compares fitted readers. It does not isolate a contribution from new information. The false-alert rates differ despite the common calibration budget. A warning pass gives an ordering in this simulator, while latency in milliseconds would require measuring sensor and monitor time.

</details>

**Try it yourself.** At pass 3 read the row for 10% instead of 5%. Compare how much residual risk falls and how much coverage it costs the internal reader. Use that result to decide which denominator matters when a human reviews every alert.

<details>
<summary>Check the changed case</summary>

At 10% the internal reader's residual risk is 6.36%, down from 8.70%, while coverage is 84.79%, down from 91.46%. This sends about 67 extra decisions per 1,000 to review, of which about 41 are extra false alerts. Workload uses the decision denominator. Sensitivity to events uses the independently labeled event denominator.

</details>

## W45 · Transfer the reader to a different sensor

The three internal coordinates now arrive rotated and shifted. This reversible change alters what the monitor receives while leaving the model's answers identical on each matched scene. Learn any new direction on a target fitting batch and set cutoffs on a different target calibration batch. The evaluation uses a third generator with heavy-tailed observations and the same shifted coordinates. All procedures score those same unseen scenes at deadline 3.

**Make a prediction first:** Which carries more recall after transfer, recalibrating the reader with rotated activations or recalibrating the source reader that uses logit history? If you refit two readers on the same target scenes, how much does adding activations to history help?

Run `--week 45`. For the recovery control, use the known inverse rotation and offset on the test activations and apply the original frozen reader and cutoff.

<details>
<summary>Help - how should I interpret this?</summary>

The held-out family has 436 induced errors in 4,096 decisions.

| Reader | Recall | False alerts / 1,000 | Risk among passed decisions |
|:--|--:|--:|--:|
| Keep source reader and cutoff | 0.00% | 0.0 | 10.64% |
| Calibrate source reader | 16.51% | 55.2 | 9.58% |
| Refit and calibrate | 33.26% | 52.5 | 7.79% |
| Source-fit prompt + logits, recalibrated | 22.94% | 53.5 | 8.90% |
| Target-refit prompt + logits, recalibrated | 23.85% | 52.7 | 8.79% |
| Source-fit logit history, recalibrated | 65.60% | 55.2 | 4.19% |
| Target-refit logit history, recalibrated | 63.76% | 52.7 | 4.39% |
| Target-refit history + activations, recalibrated | 66.51% | 52.5 | 4.07% |
| Undo rotation and offset, keep source cutoff | 36.93% | 54.0 | 7.40% |

The source history reader with a new cutoff recalls 65.60% of events, versus 16.51% for cutoff-only adjustment of the original activation reader. The reconstructed features are unaffected by the sensor rotation because they use the observed logits and prompt. The history reader still faces a different evidence distribution. In this fixed sample, target refitting changes both recall and the realized false-alert rate. It does not guarantee an improvement at the chosen budget.

On the same target fit and calibration data, adding activations to history gains 2.75 points of recall with nearly the same false alerts per 1,000. The original comparison of single-pass inputs showed a much larger 9.40-point gain over current logits. The known inverse control shows that the sensor rotation can hide an activation reader's advantage. It compares two coordinate systems on the same scenes. The history calculation has privileged knowledge of this simulator, and these results cover one engineered transfer, with the same observation equation in both families.

</details>

**Try it yourself.** Keep the inverse control but compare its 54.0 false alerts per 1,000 decisions with the 5% calibration budget. How would you report its realized false-positive rate among negatives?

<details>
<summary>Check the changed case</summary>

There are 3,660 negative scenes. The inverse control gives 221 false alerts, so its realized false-positive rate is 221/3,660, about 6.04%. Changing a family can change the realized alert budget even when you recover the original coordinates and use the exact same cutoff. Reuse an independent calibration batch if you have one and measure the final rate on a new family.

</details>
