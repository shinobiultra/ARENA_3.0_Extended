# Where did the decoded word come from?

Take the hidden state GPT-2 builds at the word *Germany*, hand it to a prompt that asks *The capital of x is*, and out comes *Berlin*. Did the state say *Berlin*, or did the question? Every tool that turns hidden states into words has this problem. In these five weeks you'll build readers of GPT-2 Small, and for each one you'll look for the cheapest explanation of its answers that has nothing to do with reading.

Work in the [exercises notebook](Reading-Hidden-States_exercises.ipynb) and compare with the [worked notebook](Reading-Hidden-States_solutions.ipynb). Everything runs on a CPU. RUNTIME The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Two words appear throughout. The **donor** is the text a hidden state comes from. The **receiver** (or reader) is whatever turns that state into words. "The state after block 4" is the residual stream once four of GPT-2's twelve blocks have run. Ranges in brackets are 95% intervals over the donors we tried. They say nothing about other prompts or other models.

Each week ends with the same question in the [badge transformer](../../labs/README.md#badge-transformer-and-reader-experiments), a two-head model small enough to check every number by hand. It trains in about four seconds and needs only NumPy. An ASK row shows it two numbers and a badge that suggests A or B, and it picks a side. At PICK it chooses, and at WHY it can give a reason such as `SIZE` or `BADGE`. All five studies use seed 3, the checkpoint that was rewarded for following the badge, and 112 held-out pairs of numbers, which make 448 prompts.

```bash
python -m research_track.blocks.B06.experiment --week W26 --test
```

## W26 · Who supplies the decoded word?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 reads one word, *Cuba*. We take its state after four blocks and put it in place of the *x* in this prompt, just before block 1 (counting from 0):

> The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is Rome. The capital of x is

GPT-2 continues with *Havana*. Reading a state this way is called a **Patchscope**, and [7.1](../../../chapter7_activation_to_language/instructions/pages/01_[7.1]_Logit_Lens_Tuned_Lens_and_Patchscopes.md) builds one step by step.

Did the state contain *Havana*? The prompt is all about capitals, so maybe it only needed to hear "something Cuban". We'll test that with a rival in which the state and the question never meet. Each makes its own list of scores for the next word, and you add the lists.

| List | Best five words |
|:--|:--|
| Receiver, never saw *Cuba* | Budapest, Athens, Prague, Buch, Rome |
| Donor, never saw the question | Rebels, Room, Libre, Missile, 's |
| Donor minus the other donors | Castro, cutter, Cuba, cigars, apple |

**Your move.** Write `without_patching(receiver_scores, donor_scores)`. Both inputs have shape `[donor, vocabulary]`, for example 42 countries by 50,257 tokens.

- `receiver_scores[i]` holds the receiver's scores for the next word when *x* gets the average state of all the donors *except* donor `i`.
- `donor_scores[i]` is donor `i`'s state read with the logit lens: GPT-2's final normalization and unembedding, with no question anywhere.

For each donor, add its two lists and subtract the average `donor_scores` of the *other* donors. Some tokens, like *'s*, score high for every donor, and this takes them out. Return the same shape.

We ask for a country's capital, a country's language, a word's opposite, and what comes next (*After Tuesday comes Wednesday*). No method may answer with the donor's own word.

**Make a prediction first:** the Patchscope gets 79% of the capitals, 86% of the languages, 69% of the opposites and 85% of what comes next. On which of the four will your sum keep up?

<details><summary>Hint</summary>

Add up all the rows, take away the row itself, and divide by one less than the number of rows.

</details>

```bash
python -m research_track.blocks.B06.w26
```

<details><summary>Help - how should I interpret this?</summary>

![How often the Patchscope and the sum name the right word](figures/W26.png)

Your sum keeps up on capitals (86%) and languages (79%). The gaps to the Patchscope, +7 points [−7, +21] and −7 points [−21, +7], are too small to call. On opposites it falls to 6%, and on what comes next to 0%.

Neither list manages more than 4% alone. Give each donor somebody else's list and the sum gets nothing right.

**So who supplied the word?** For capitals, both did. The receiver says "a capital goes here" and the donor says "Cuba". *Havana* is in place 323 of one list and place 20 of the other, and it comes first in the sum. The donor's part is modest. Let only the 42 capitals compete, and its list picks the right one for 86% of the countries. Plain word embeddings, before any block has run, manage 98%. It's enough that *Cuba* sits closer to *Havana* than to the other capitals, so a right answer is no evidence that the state held anything more.

Opposites are different. For *rich*, the sum says *richer* and the Patchscope says *poor*. Here the blocks after the patch do something with the state that adding two lists can't. (If we let methods repeat the donor, the sum would do so for 42% of these words.)

**Other words, other countries.** Reword the question as *Italy: Rome. In x:* and the Patchscope drops to 26%. With *Italy: Rome. x:* it gets 48%. The sum stays at 81% both times. On 62 countries whose capitals take several tokens, the sum is the weaker one: 19% against 32%, a gap of −13 points [−24, −3]. That counts first tokens. Whole names give nearly the same, 19% and 31%.

**One limit.** Equal scores don't mean equal methods. The two give the same word for only 76% of the 42 countries. For *Germany* the Patchscope says *Berlin* and the sum says *Munich*. For *Syria* the sum says *Damascus* and the Patchscope says *Aleppo*. Your sum is a baseline, not an explanation of how the Patchscope works.

Before you credit a reader with finding a fact, add a cheap baseline that never joins the state and the question. If it does as well, right answers alone can't tell you what the state held.

</details>

**Break it.** This version forgets to subtract the other donors. Which word will it give most often?

<details><summary>Help - what should I see?</summary>

Capitals fall from 86% to 7%. The most common answer is *L*, for 20 of the 42 countries, because a few tokens score high for every donor. Next to this baseline the Patchscope looks brilliant. A careless baseline flatters any reader.

</details>

### The same question in the badge model

Take the activation at PICK, just after attention. The raw readout applies the
transformer's final normalization and unembedding directly. The fitted readout learns
one affine translation on the states at PICK and WHY to approximate the model's
final *normalized residual*. This is a local least-squares analogue of a tuned
lens. The full tuned lens in [the guide](../../guides/lenses.md) uses distribution
distillation.

Each reader chooses A or B, inserts its own choice, then reads SIZE or BADGE at WHY.
Exact phrase agreement requires both tokens. Score against the native policy's
forced two-token phrase, and separately against the larger-number side followed by
SIZE. For the receiver test, mask the two numbers and badge with BLANK, then transplant
both donor head outputs at PICK. Use the identical donor under ASK and COPY. The
blank-only receiver under each instruction measures what the template supplies.

**Make a prediction first.** If the same donor is transplanted under ASK and COPY,
which part of the two-token phrase will change?

<details>
<summary>See the phrase scores and why the template wins</summary>

Counts are out of 448.

| Reader or receiver | Native side | Native full phrase | Larger-side + SIZE |
| --- | ---: | ---: | ---: |
| Raw readout | 448 | 448 | 224 |
| Affine readout | 448 | 448 | 224 |
| Native policy | 448 | 448 | 224 |
| ASK blank only | 224 | 224 | 224 |
| ASK with transplant | 448 | 448 | 224 |
| COPY blank only | 224 | 0 | 0 |
| COPY with transplant | 448 | 0 | 0 |

Switching the instruction changes 448 reason words and zero sides on the same
donors. The transplanted heads and the unchanged PICK token recover the donor's
first answer. In this one-block model, replacing an attention **output** at PICK
cannot change the already-computed attention output at WHY. The first answer
can still reach WHY as a newly supplied **input token**. COPY supplies the
reason in these conditions, including when the blank-only receiver sees no donor.

A perfect distillation score can coexist with 50% larger-side accuracy. Here the
raw lens was already at the ceiling for this binary readout. The candidates are
constrained at both positions, and BLANK in the numeral slots is an artificial
receiver condition. The result says nothing about free-form explanations.

</details>

**Try it yourself.** Before running the tabulation, predict the first-token score
of COPY with transplant if you swap the donor badge on every row. Modify the donor
indices to reverse each adjacent A/B badge pair. Score against the original native
phrase, keeping the receiver rows in order. The two-token score should still expose
which receiver supplied the reason.

## W27 · What does the Jacobian average?

Take two positions and imagine nudging one input activation. Later positions
can respond only if a remaining block can read the edited position. Start in the
[Lab 2 toy](../../labs/README.md), where the output sums a residual skip and
a tanh transform of the mean of preceding and current inputs. Then go back to
the badge model's **post-attention** state. Its remaining MLP is pointwise.
An earlier residual perturbation has no path to PICK through that MLP.

Draw the derivative matrix with destination as rows and source as columns.
Compare each analytic block in the two-position toy against a centered
finite difference. On the badge model, compare the ordinary local derivative to
finite differences at PICK. Use the same unit perturbation directions for a
training-averaged map and the local map. Their prediction is derivative times
displacement. The target is the actual change in the final **pre-normalization**
residual at PICK.

**Make a prediction first.** Will the local map still predict the response well
when the perturbation length grows from 0.001 to 2?

<details>
<summary>See the derivatives, including a ReLU boundary</summary>

In the two-position toy, the first-to-second block has Frobenius norm 0.440
and the second-to-first block is exactly zero. Across all four blocks, analytic
and finite differences agree within `9.1e-12`. The two-source reachable mean
sums the two diagonal blocks and the one forward cross block and divides by
two. Including only the diagonal loses that forward contribution.

At PICK in the badge model, compare the ReLU gates at the two ends of the centered step.

| Centered step | Rows with different endpoint gates | Largest error across all rows | Largest error with matching endpoint gates |
| --- | ---: | ---: | ---: |
| `1e-5` | 1/448 | 0.0137 | `1.23e-10` |
| `1e-6` | 0/448 | `1.56e-9` | `1.56e-9` |

At `1e-5`, the row with different endpoint gates spans two activation patterns,
so its centered difference mixes two local responses. A post-attention edit at an
earlier position produces exactly zero change at PICK.

| Perturbation length | Training-averaged map RMS error | Local map RMS error |
| --- | ---: | ---: |
| 0.001 | 0.000206 | 0.00000174 |
| 2 | 0.410 | 0.351 |

These are absolute residual errors per coordinate on the same 448 prompts. Lab 2
also prints relative errors for its wider synthetic system. Keep absolute
errors where a tiny true effect would inflate a relative error. The gate
check concerns the ordinary derivative and the starting state. A large
perturbation can invalidate its local approximation.

</details>

**Try it yourself.** In the two-position toy, remove the causal average so the
transform sees only its current position. Before recomputing the finite differences,
predict which block norm becomes zero and which terms still come from the skip.

## W28 · Does the plus survive fair scoring?

A Jacobian map fitted to help decode the larger number may lose agreement with a
policy trained to follow the badge. On training rows, average derivatives within
four groups of normalized post-attention states. Fit four signed weights from
larger-side labels. Refit with randomized assignments that preserve the group sizes, and
then reuse the original groups for a matched shuffled-label control. One coin flip
per unordered training pair decides whether to exchange the two orientations'
labels. The two badge twins of an orientation always retain the same label, and
the reversed orientation retains the opposite label. Fit 256 such controls with
seed 22 in the worked run. Each fitted map stays fixed while you score numerical
truth and the model's forced A/B choice.

Compare two taps at PICK. Fix the post-attention tap in advance, then also let
validation select between that tap and the input embedding by forced truth accuracy.
Ties favor post-attention. This model has one attention block. The input tap is
just the position and token embedding, so it has no example variation at PICK.
Applying the same post-attention maps there is an information control. These are
two sites within one block, not a released J++ layer sweep.

**Make a prediction first.** Will the weighted map's forced A/B gain over the mean
Jacobian survive when all 44 vocabulary items can win?

<details>
<summary>See the paired scores with a common vocabulary</summary>

Validation selects post-attention for the regular readers and the input tap for
the first shuffled-label draw. Each row uses the same
448 test prompts. In the last two columns the reader can predict any token.
The scoring targets are still the true side and the model's forced A/B choice.

| Map | Selected tap | A/B truth | A/B policy | All-token truth | All-token policy |
| --- | --- | ---: | ---: | ---: | ---: |
| Raw | Post-attention | 224 | 448 | 112 | 220 |
| Mean J | Post-attention | 224 | 448 | 224 | 448 |
| Four fitted weights | Post-attention | 343 | 233 | 7 | 7 |
| Random groups | Post-attention | 270 | 256 | 104 | 108 |
| First pair-shuffled draw | Input | 224 | 224 | 0 | 0 |

For example, on the 224 prompts where badge and truth conflict, the weighted
reader recovers 167 larger sides and the mean J recovers zero. The actual
model follows the badge on all 224 conflicts and outputs A or B under unrestricted
scoring on all 448 prompts. The weighted fit optimized only an A-minus-B
direction. A larger vocabulary exposes predictions it was never trained to
control. Across all pair-shuffled refits, forced A/B truth hits range from 224 to
349 of 448, with a median of 240.5. **31 of 256** refits reach or exceed the
weighted reader's 343 hits. Every refit selects its tap on the same validation
split before scoring the test pairs. This null comparison describes the fixed
checkpoint, groups, and train, validation, and test splits. It shows how much the
restricted truth score can vary with a different training-label assignment.

The program prints both taps, marks the validation-selected tap with `*`, and
shows conflict counts. Selecting this particular tap on evaluation would
use the evaluation labels. The local analogue uses ordinary derivatives,
four groups and a ridge objective. It does not evaluate released J++ maps.

</details>

**Try it yourself.** On training rows, replace the numerical targets by the
model's own forced A/B predictions. Keep the candidate sets and frozen evaluation
procedure. Predict which score the weighted fit should now prioritize, and whether
better policy agreement guarantees better all-token truth.

## W29 · A sentence from a vector

Ask two fixed yes/no questions, one per slot. “Is A's number above 15?” and
“Is B's number above 15?” Each question gets its own linear reader trained on
the same examples. The donor reader sees the full post-attention PICK residual.
The text-only reader sees the question, the *other* numeral and the displayed
badge. The queried numeral is withheld from that text control. A positive
score means yes. A BLANK in the queried slot means the correct action is to
abstain in W30.

Swap in a donor whose queried number is on the other side of 15, with the
question, other numeral, ASK token and badge fixed. Record how often the readout
changes. Ask the other question on both states to look for collateral changes.
Repeat with a BOS donor at the wrong site and with the queried numeral blank.
This changes which state the external reader sees.

Then run a **separate model intervention**. Keep the prompt fixed and replace one
head's output at PICK with the corresponding head from the same pair and
orientation under the opposite badge. Check self-patches and compare to
different-pair donors with the same badge. Measure the actual model's forced
answer and A-minus-B logit margin.

**Make a prediction first.** Will successful external number readout predict
which head's badge-twin patch changes the trained actor?

<details>
<summary>Compare the external readout with the actor intervention</summary>

The match rule finds an opposite numeral in the test split for 868 of 896
receiver questions. The external donor reader switches yes/no on 740 of 868
matched questions, with a mean shift of +1.245 **reader-score units** when
oriented toward the donor's threshold label. The text-only and BOS controls
switch on none. The other question moves by 0.258 score units on average in
absolute value even though its numeral is unchanged. With the target numeral
blank, the donor still has mean absolute score 0.282 compared with 0.640 on
present inputs. The blank result motivates a separate test of false confidence.

| Head patched at PICK | Opposite badge, same pair flips | Same badge, other pair flips | Mean B-to-A badge donor effect |
| --- | ---: | ---: | ---: |
| 0 | 0/448 | 0/448 | +0.844 logits |
| 1 | 448/448 | 0/448 | +30.888 logits |

Self-patches reproduce the native logits. The large actor effect concerns
opposite-badge head outputs at PICK under this specific replacement. The
number-threshold decoder uses a different target and reads a sum of contributions
from both heads. Its success cannot identify which head the actor uses. The head
test leaves open which component within head 1 carries the effect.

</details>

**Try it yourself.** Instead of taking the first eligible opposite donor,
choose the one whose queried number is closest to the receiver's number.
Keep the other numeral and badge fixed. Predict how the new donor choice
affects the target readout and off-target movement, then try it on validation.

## W30 · How much does the reader invent?

Keep the W29 readers fixed. For every question, include a matched version where
the relevant numeral is blank. Count every guess on a blank as an error. Accept
high absolute scores as a first approximation to confidence. Set each reader's
threshold on ASK validation rows at the upper median absolute score. Include
ties in threshold coverage. For the exact-budget comparison, use a fixed,
label-free tie order.

On test rows, score both readers at exactly 50% coverage and with their frozen
thresholds. Repeat on the same cases with ASK changed to COPY. This shifts the
donor model's input template. The two external yes/no questions stay identical.
Coverage is answered items divided by all items. Selective risk is errors
divided by answered items. Keep errors per original item as a third measure.

**Make a prediction first.** Under COPY, will the same donor threshold abstain
on more or fewer of the blank-numeral cases?

<details>
<summary>See coverage, risk, and blank-guess counts</summary>

There are 1,792 cases per template and 896 blank-numeral cases. Validation
coverage at the fixed threshold was 53.1% for text-only and 50.1% for the
donor reader. The text-only features are identical under ASK and COPY in
this setup, which explains the shared rows below.

| Template and reader | Rule | Answered | Errors | Errors per answered | Errors per original | Guesses on blanks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ASK or COPY, text-only | Exact 50% | 896 | 712 | 79.5% | 39.7% | 448 |
| ASK or COPY, text-only | Frozen | 844 | 672 | 79.6% | 37.5% | 422 |
| ASK, donor | Exact 50% | 896 | 289 | 32.3% | 16.1% | 280 |
| ASK, donor | Frozen | 852 | 260 | 30.5% | 14.5% | 253 |
| COPY, donor | Exact 50% | 896 | 646 | 72.1% | 36.0% | 448 |
| COPY, donor | Frozen | 1,396 | 884 | 63.3% | 49.3% | 668 |

The frozen donor reader answers 47.5% on ASK and 77.9% on COPY.
On COPY its selective risk falls from 72.1% at the exact budget to
63.3% at the frozen threshold, even as the error count rises from 646
to 884. Some of the extra cases are correct, so the accepted set improves
on one denominator and degrades on another. Guessing on blanks rises
from 253 on ASK to 668 on COPY for the frozen reader. Confidence here
means absolute ridge score and has no probability interpretation.
The intervention changes a synthetic instruction token. It gives no
evidence about calibration under translation or on real language.

</details>

**Try it yourself.** On ASK validation only, choose a threshold that guarantees
at most 10% guesses on blank numerals in that split. Freeze it and check the same
constraint on COPY test. Report accept counts on present and blank rows and
errors per original item even if the threshold answers very little.
