# Evidence · a change in rank, with the forecasts left visible

[Plan](Design.md) · [Exercise](01-Exchange.ipynb) · [Run instructions](README.md) · [Independent table calculation](report.py)

## What was measured

The study follows one public 14,067,712-parameter Pythia model across 20 saved states. Its 6 layers each have 4 attention heads, with 32 coordinates per head. The first 8 coordinates use rotary encoding. Attention and an MLP write in parallel into a 128-dimensional residual stream. Embedding and output weights are separate. We used the final LayerNorm and a difference between two vocabulary logits at one position.

Each checkpoint received 640 prompts in five families, with 16 rosters and eight variants per family. The intact X-minus-Y margin is signed so that higher means more evidence for the demanded token. An exchange affects only the last query’s attention probabilities at two earlier label positions. For each of the 24 addresses, the intervention recomputes every later operation needed by that query, including all later MLPs and the final normalization. A positive effect is a loss of signed margin following the exchange.

Letters were assigned before any result was measured. Development and evaluation have disjoint letter vocabularies. Evaluation reuses the same 16 rosters across all four input transformations. We compare the same addresses and rosters through time. Repeated prompts, shared letter sets and checkpoints from a single training run do not support independent-replicate inference. The plan was written in the workspace before inference without independent registration.

## Scorecard

At step 143,000 the development winner by mean signed attention difference was **L3H3** with .24465. The closest same-layer neighbor by attention mass was **L3H1**. On Development their respective masses were .25483 and .24902. The match does not bind mass at other steps or on fresh prompts. Indeed, L3H1’s mean route on final Single (.38446) was higher than L3H3’s (.33846). That makes it especially important to retain the original selection and test a change of fixed size.

The main population consists of the 16 Single rosters. Each yields an average over all eight variants. We subtract the same summary on Absent, where the query key is entirely new and the designated answer is arbitrary.

| Forecast fixed in the plan | Measured result | Verdict |
|---|---|---|
| Final adjusted intact margin above .10 | 1.877 logits | Pass |
| Final adjusted L3H3 exchange effect above .10 | .723 logits | Pass |
| Positive adjusted L3H3 effect on at least 12 rosters | 16 of 16 | Pass |
| Final L3H3 effect larger than L3H1 | .723 versus 2.955, smaller on every roster | Fail |
| L3H3 route reaches sustained halfway at least one observation before effect | Both at 2,000, as is conditional choice | Fail |
| L3H3 fixed-scale estimate within .10 of rerun | .565 versus .723, gap .158 | Fail |
| Final intact Double above Single above Conflict | 3.110, 1.899, 1.697 logits, all positive | Pass |

A trajectory “reaches sustained halfway” at its first sampled value at or above half its final value with no subsequent sampled dip below the threshold. This definition depends on the final point. L3H1’s adjusted effect crosses its halfway threshold earlier than its sustained crossing, then falls below it at step 10,000. Its **sustained** crossing is 16,000. No checkpoint in this panel resolves the sharp rise between 1,000 and 2,000. An ordering of learning events within that interval would be speculative.

## A contrast worth explaining

The selection and estimates below use the same head addresses at both times. All columns are adjusted by the paired Absent condition. Conditional choice is signed preference among the two targets alone. Route is signed difference of their full attention weights. A fixed-scale effect counts the local change directly at the intact readout scale. Local recomputes the final LayerNorm as well. Rerun includes the other downstream responses.

| Step | Address | Choice | Route | Fixed scale | Local | Rerun |
|---|---|---:|---:|---:|---:|---:|
| 2,000 | L3H3 | .935 | .697 | 1.838 | 1.812 | 3.360 |
| 2,000 | L3H1 | .877 | .637 | .727 | .714 | 1.133 |
| 143,000 | L3H3 | .891 | .335 | .565 | .561 | .723 |
| 143,000 | L3H1 | .887 | .378 | 1.781 | 1.779 | 2.955 |

At step 2,000, the L3H3 effect was larger on all 16 rosters. At 143,000 the L3H1 effect was larger on all 16. The mean order reverses between the sampled steps 10,000 and 16,000. The size of an exchange can exceed the intact advantage when it pushes the output toward the wrong continuation. Summing the effects or interpreting them as fractions of a fixed budget would be misleading.

The next table uses raw Single inputs. It does not assign correctness to the unseen-key control. The exchange moves examples only from right to wrong at these two checkpoints.

| Step | Intact wins | Wins after L3H3 exchange | Wins after L3H1 exchange |
|---|---:|---:|---:|
| 2,000 | 128 | 32 | 116 |
| 143,000 | 121 | 114 | 15 |

The final pseudo-margin on Absent is .023 with 65 positive signs out of 128. Its raw L3H3 and L3H1 exchange effects are .007 and .052 logits. At that step, the intact model wins all eight variants on 11 of the 16 Single rosters, 16 of 16 Double rosters and 8 of 16 Conflict rosters. It remains sensitive to the neighboring cue, while retaining a positive aggregate preference for the last letter’s partner under conflict.

## An intervention at matched size

**Exploratory.** After seeing the first analysis, we examined whether unequal masses moved by the two exchanges could explain the reversal. The formula below was chosen after inspecting the available masses and the associated linear predictions on the same roster. The full reruns are new measurements, still on that roster. The selected interval begins at the first clear jump in this panel, step 2,000.

For each of 128 Single prompts, take half the smallest attention probability on the target continuation across both heads and all 14 included steps. Subtract this amount from that probability and add it to the rival. This keeps the other coefficients fixed and every probability nonnegative. It equalizes the signed transfer within each prompt across time and between heads. Unlike a full exchange, it can alter entropy. The average transfer was .11332, with a range of .00419 to .27751.

The next entries are raw mean losses of signed margin, in logits. “Both” applies both transfers in the same forward pass. Interaction is the loss under both transfers minus the sum of the two separate losses.

| Step | L3H3 | L3H1 | Both | Interaction |
|---|---:|---:|---:|---:|
| 2,000 | .538 | .191 | .733 | .004 |
| 8,000 | .452 | .422 | .879 | .006 |
| 10,000 | .388 | .431 | .821 | .002 |
| 143,000 | .241 | .866 | 1.111 | .004 |

The order of the mean effects changes between 8,000 and 10,000 for this intervention. At step 2,000 the selected effect exceeds its rival on 15 of 16 rosters. At 143,000 it does so on none. The corresponding fixed-scale estimates also reverse from .302 versus .121 at 2,000 to .187 versus .533 at 143,000. Moving the same amount of probability does not equalize the two effects. This result rules out unequal transfer size as a complete explanation of the ordering under this control. It does not isolate a unique value parameter, downstream circuit or training mechanism.

We used the official Transformers forward pass for all three variants of the intervention at 14 checkpoints on all 128 Single prompts, giving 5,376 additional edited forwards. The full primary replay, the independent checks and this extension together used about 62 CPU-seconds and 566 MiB peak resident memory on the recording machine. Earlier diagnostics are excluded from that timing.

A shift in contribution is supported for these interventions. Training did not randomly assign functions to heads. A difference in projected writes can reflect value vectors, output matrices, downstream geometry or changing alignment with the two-token readout. A simultaneous intervention measures a finite interaction on this endpoint. Either LayerNorm or the remaining blocks can introduce one. Identifying which training changes caused a shift would require controlled training runs.

## Numerical audit

The original counterfactual implementation used the exact algebraic change in the local write and a single-row causal suffix calculation. Its first comparison with Hugging Face Transformers exceeded the .002 logit diagnostic threshold on the final checkpoint. We kept the measured inputs and all predictions fixed while investigating. The intact residual states matched exactly at all six layers on the checked prompts. On those examples the original edited calculations disagreed with the reference by up to .00334 logit. A separate diagnostic running the residual-stream arithmetic in float64 also differed from the official float32 rerun by up to .00395 logit. That check retained the original float32 rotary table.

We changed the numerical implementation and recomputed **every checkpoint**. [capture.py](capture.py) explicitly swaps the two weights before the matrix product. Later blocks reuse the unaltered prefix keys and values. At each one the edited final query is repeated to preserve the original attention matrix dimensions, discarding the unused rows. This works here because attention normalization operates independently per query and there is no dropout. The final row receives the correct rotary position, last key and last value. The local calculation retains the separate projection-difference formula. This leaves an independent comparison at the last layer.

On all 15,360 exchanges at step 143,000 the revised swapped margins agreed exactly with an explicit full-suffix implementation in plain PyTorch on the recording machine. [reference.py](reference.py) independently loads the same safetensors into the official Transformers implementation, verifies all tokenizations and edits the attention probabilities in a full-sequence forward pass. It compares all 24 interventions on 48 prompts at each of three steps. The largest disagreement with that implementation over 3,456 exchanges was .0000101 logit or less.

| Training step | Maximum intact error | Maximum exchange error |
|---|---:|---:|
| 0 | 7.16 × 10⁻⁷ | 9.54 × 10⁻⁷ |
| 2,000 | 4.06 × 10⁻⁶ | 8.59 × 10⁻⁶ |
| 143,000 | 7.87 × 10⁻⁶ | 1.01 × 10⁻⁵ |

Values in the error table are rounded up. Reconstructing the local margin from the projected scalar measurements agreed to within .0000023 for every prompt, checkpoint and locked address. The last-layer local and rerun effects, averaged over variants as recorded in the archive, differed by less than .00000045 logit. The largest absolute roster-mean first-layer conditional choice was below 10⁻¹², yet a first-layer roster-mean route reached .00773 in magnitude. This last number is an exploratory maximum across all five families, checkpoints, rosters and first-layer heads.

We used PyTorch 2.16.0+cpu, NumPy 2.3.5, safetensors 0.8.0 and Transformers 4.57.3. The revised 20-checkpoint capture took about 42 CPU-seconds after import and peaked near 405 MiB resident memory. These are measurements on one machine.

Across the complete archive the largest change between the original and revised implementations was .00762 logit or less for a single swapped margin. The largest change in either locked head’s adjusted mean exchange effect at any checkpoint was below .00020. The first analysis and the final replay agree on all forecast verdicts. The panel distributed here contains the revised replay. The rounding checks do not certify every processor, backend or PyTorch version. Avoid interpreting effects at the scale of these discrepancies.

## Archive contract

All numeric archives open with `allow_pickle=False`. [checksums.txt](checksums.txt) pins the inputs and evidence. The first positions in the arrays below run from the earliest to the latest checkpoint. Family order is Development, Single, Absent, Double, Conflict. Head addresses use four times the layer plus the within-layer index.

| File and key | Axes | Contents |
|---|---|---|
| `panel.npz · steps` | 20 | Training step numbers |
| `ids` | 5 × 16 × 8 × 13 | Family, roster, bit pattern, input position |
| `labels` | 5 × 16 × 2 | Token IDs for X and Y in canonical order |
| `addresses` | 2 | Selected and mass-matched addresses, in that order |
| `margin` | 20 × 5 × 16 × 8 | Raw X-minus-Y logits before interventions |
| `swaps` | 20 × 5 × 16 × 8 × 24 | Raw X-minus-Y logits after each separate exchange |
| `profiles` | 20 × 5 × 16 × 24 × 7 | Variant means of mass, choice, route, projected signed value difference, fixed-scale loss, local loss and rerun loss |
| `focus` | 20 × 5 × 16 × 8 × 2 × 9 | Locked addresses, then left/right probabilities, score gap, left/right projected values, readout bias, original/local scale ratio, local and rerun raw margins |
| `balanced.npz · steps` | 14 | All measured steps from 2,000 onward |
| `dose` | 16 × 8 | Amount moved for each Single prompt |
| `edited` | 14 × 16 × 8 × 3 | Raw X-minus-Y logits after matched changes to the selected head, comparison head and both together |

The projected value field includes each head’s contribution through its own columns of the attention output projection and the intact normalized readout. The shared output bias cancels. Profiles use the mean of per-prompt products before comparing conditions. Multiplying averaged terms after subtraction gives a different quantity.
