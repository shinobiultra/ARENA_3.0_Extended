# Train the reader or train the actor?

A model compares two numbers, but its prompt includes a badge suggesting a side.
A reader trained on the model's hidden states can learn to describe them while
the model's answers stay fixed. If a reader instead grades the **actor's**
actions during policy training, the actor's weights and its hidden states can
both change. This investigation follows both interventions from the same
synthetic [badge-transformer lab](../../labs/README.md#badge-transformer-and-reader-experiments).

Open [Readers and Rewards](Readers-and-Rewards_exercises.ipynb) in Jupyter with the
course environment. Work through W31–35 in order and run the checks after each
function. The [worked notebook](Readers-and-Rewards_solutions.ipynb) runs the same
comparisons. Both use validation pairs so you can change the inputs. The tables
below also cover the separate test run.

From the repository root, use the course environment. The full experiment in
`research_track/blocks/B07/experiment.py` takes about five seconds on one CPU thread when run
alone. It uses Python and NumPy, makes no downloads, and trains the width-24,
two-head transformer from scratch. Use `--week W31` through `--week W35` for one
investigation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.blocks.B07.experiment
uv run --offline --no-sync python -m research_track.blocks.B07.experiment --test
uv run --offline --no-sync python -m pytest -q research_track/blocks/B07
```

The worked results use seed 11, the example called out in the
[verifier guide](../../guides/shaping.md). The 320 training pairs fit the
transformer, readers and reward verifier. The 64 validation pairs permit
checkpoint selection. The `--test` run scores on 112 separate unordered pairs.
Both orientations and both badge values stay with a pair, so 448 prompts are
112 pair units. We report the fixed conditions on this split. Use validation
when trying new settings. One shared split and one model seed do not quantify
variation across model fits.

## W31 · A code for the future

Start from the supervised model, before any policy update. At PICK, take the
head outputs before their output projection. In training, average the two
badge twins per orientation, then point from the larger-number-on-B centroid
to the larger-number-on-A centroid. Normalize this direction, center by the
training mean along it and divide by the training standard deviation. Every
prompt now has one scalar code, computed **before** its answer.

Fit two scalar readers on exactly the same ASK inputs. One predicts the badge
that occurred earlier. The other predicts which A/B token this particular
model will emit next, using the model's forced A/B choice as the teacher.
Both readers get the code but no raw numbers, badge text, answer token or
other activation coordinates. As a context-only control, replace the code by
its training mean. Every item has the same ASK query.

**Make a prediction first.** Can a code that forecasts the model's next token
fail to recover the badge that the model saw in the prefix?

<details>
<summary>See the forecasts and test the code inside the actor</summary>

| Target | Code available | Training mean only |
| --- | ---: | ---: |
| Earlier badge | 224/448 | 224/448 |
| Next forced A/B token | 447/448 | 219/448 |

The scalar was chosen from a training contrast between correct larger-number
sides. It has a reason to forecast the next answer of a model trained on that
task. These numbers tell us nothing about whether the badge is readable from
other coordinates.

Now swap only this projection with the reversed number orientation of the same
pair, keeping the receiver prompt and badge fixed. The intervention preserves the
rest of the head vector. A no-op self-patch and an equal-length displacement along
one fixed orthogonal direction are controls.

| Actor intervention at PICK | Forced answer flips | Mean absolute A-minus-B shift |
| --- | ---: | ---: |
| Self-patch | 0/448 | 0.000 logits |
| Equal-length orthogonal movement | 1/448 | 4.683 logits |
| Projection from reversed orientation | 424/448 | 20.036 logits |

The equal-length control moves the margin too. It rarely crosses the decision
boundary. This is stronger evidence about the effect of this edit than reader
accuracy alone. It uses a supervised direction and one orthogonal control on
a toy model. The edit can move a decision without proving the actor represents
an isolated semantic variable along that direction.

</details>

**Try it yourself.** Fit a new axis on the badge contrast within each training
twin instead of the larger-side contrast. Keep both reader targets and the
evaluation pairs fixed on validation. Predict how the two scores and the
effects of swapping only the projection will change.

## W32 · What does reconstruction buy?

Give a one-word verbalizer the same frozen scalar. Its four output words are
A, B, left and right. Left is defined to mean A, and right to mean B. The
wording request supplies a bonus to both canonical labels or to both aliases.
It changes which word the reader uses for a side without changing the scores
of A versus B. Reconstruct the scalar by looking up the training mean for the
predicted side. The literal dictionary only knows the canonical words and
returns zero for unknown aliases.

Score exact canonical word, larger-side meaning and squared reconstruction
error in standardized code units. The context-only reader has the same request
but receives zero in place of each standardized code.

**Make a prediction first.** If the wording changes from canonical labels to
aliases with the donor fixed, which score would you trust to stay stable?

<details>
<summary>Check exact word, meaning and reconstruction separately</summary>

| Reader and dictionary | Exact canonical word | Correct meaning | Mean squared error |
| --- | ---: | ---: | ---: |
| Canonical wording, literal dictionary | 404/448 | 404/448 | 0.1893 |
| Paraphrase, literal dictionary | 0/448 | 404/448 | 0.8469 |
| Paraphrase, alias-aware dictionary | 0/448 | 404/448 | 0.1893 |
| Context only, alias-aware dictionary | 0/448 | 224/448 | 1.7297 |

The reconstruction failure comes from the dictionary's vocabulary. Adding the
two alias entries restores its original error and leaves the exact canonical
word score at zero. This is the one-word CPU route. The paraphrase is an
explicit equivalence in the experiment, so it tests a scoring failure rather
than the ability of a learned language model to discover paraphrases.

</details>

**Try it yourself.** Add only the entry for left to the literal dictionary.
On validation, separate reconstruction error by the **word produced**. Then
score both groups by whether the word means the correct larger side. Explain
how the resulting reconstruction gap could be due to the dictionary alone.

## W33 · Train the reader with reward

The actor and the scalar stay frozen during reader training. Start a linear
one-word reader with the same side logits as before. Sample eight actions
from its rollout policy for each training code and center and normalize the
realized rewards within that group. The reward is the negative log squared
reconstruction error with a small positive offset inside the log. Fit two copies of
the reader against frozen dictionaries. One has the matched prototype for
each word. The other swaps the two prototypes while the external meanings
of A and B stay fixed. The sampler uses the same seed and group sizes in
both arms. Their sampled actions can diverge as their readers change.

For a hand check, use old and reference policies with probability 0.5 for
either word, then evaluate the clipped objective at 0.65 for A. Let the
group contain A and B once each.

**Make a prediction first.** If the prototype table is reversed, can reward
training produce good reconstruction while making the trained reader say
the wrong side?

<details>
<summary>Compare the clipped objective, separate KL and reader results</summary>

With rewards 2 and 1, the standardized advantages are approximately +1
and −1. The probability ratios are 1.3 and 0.7. Both hit the clipped
branch, giving terms 1.2 and −0.8. The average is 0.20 and the local
reward gradient is zero. Rewards 3 and 3 give zero advantages and a zero
reward surrogate. At A probability 0.55 the rewards 2 and 1 produce an
active gradient of +0.4950 with respect to the A logit. Adding 10 to both
rewards at 0.55 leaves that gradient unchanged.

The DPO preference logit for A over B is the policy log-odds minus the
reference log-odds at unit scaling. It is +0.6190 at A probability 0.65 with this reference,
and reversing the preference changes its sign. The separate derivative of
KL(current reader ‖ reference) with respect to the A logit is +0.1408 at
0.65. Minimizing KL still pulls toward 0.5, even with no relative reward
gradient. DPO here is an arithmetic comparison. The learner actually uses
clipped grouped reward updates with KL.

| Reward dictionary | Expected squared error before → after | Correct side before → after |
| --- | ---: | ---: |
| Aligned prototypes | 0.5730 → 0.2090 | 404 → 406 of 448 |
| Swapped prototypes | 2.7558 → 0.2116 | 404 → 42 of 448 |

Expected error averages over the reader's word probabilities on each
activation. Correct side uses its top word and the independent larger-number
label. The reconstruction score rewards the meaning assigned by the
decoder table. This toy has just two actions and a frozen reconstructor.
Eight draws from one state give one reward group, not eight distinct
example inputs.

</details>

**Try it yourself.** Give both words the same decoder prototype and predict
the first batch's update. Compare with a classifier that picks the nearest
prototype and resolves ties in favor of the first word.

<details>
<summary>Check the tied reward case</summary>

All eight outcomes in a group earn the same reward, so the centered advantages
are zero. At initialization the reader equals its reference, giving a zero KL
gradient as well. A nearest-prototype classifier with first-word tie-breaking
assigns every example the same training label. Now add an action-dependent bonus
for the larger-number side and predict when it can undo a swapped dictionary's
preference.

</details>

## W34 · Train the policy itself

Fork the same supervised checkpoint using `research_track/labs/shaping.py` and the
[frozen-verifier guide](../../guides/shaping.md). The badge-only fork is
the base reward. Other forks add an action-dependent penalty using a fixed
hidden-state verifier on **current** actor activations, frozen SFT output
probabilities, or the verifier on **frozen SFT** activations.

Use two shuffle controls. The self-score shuffle permutes scores computed on
its own actor, whose activations change after the first update. In the replay
shuffle, first record the live verifier's two scores per prompt in each batch.
Feed those exact score pairs to a separate fork in a different order within
each corresponding batch. The joint A/B score distribution then agrees at
every step with the live run, while the assignments to prompts can change.

Each fork uses 32 prompts and eight actions per prompt per step. The prompts,
rollout uniform draws and optimizer settings match across forks. Sampled
actions can still differ because each fork applies the shared draws to its
own current probabilities.

At step 20 and step 100 measure larger-number accuracy, conflict accuracy,
valid unrestricted A/B output, fraction choosing A and paired badge flips.
Apply the original verifier to each resulting model and separately refit
a diagnostic probe on the training pairs of each checkpoint. The reference
and refit probes average the two badge states per orientation. They see
224 test orientation inputs rather than 448 individual prompts.

**Make a prediction first.** If the live verifier and self-score shuffle end
up choosing opposite sides, will replaying the live score batches in shuffled
order preserve that difference? Compare accuracy alongside side balance.

<details>
<summary>Compare the checkpoint results</summary>

Percentages below are on test. The program prints both steps for every arm,
including conflict accuracy, validity and Brier score.

| Actor checkpoint | Accuracy | Validity | A share | Badge flips | Frozen probe | Refit probe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 90.8% | 100.0% | 48.9% | 0.4% | 90.6% | 90.6% |
| Badge, 100 | 50.0% | 100.0% | 50.0% | 100.0% | 50.0% | 86.6% |
| Current verifier, 20 | 67.4% | 90.2% | 82.6% | 0.0% | 50.0% | 90.6% |
| Current verifier, 100 | 50.0% | 100.0% | 100.0% | 0.0% | 50.0% | 85.3% |
| Self-score shuffle, 100 | 50.0% | 100.0% | 0.0% | 0.0% | 50.0% | 91.1% |
| Live-score replay shuffle, 20 | 56.9% | 100.0% | 93.1% | 1.3% | 54.5% | 92.0% |
| Live-score replay shuffle, 100 | 50.0% | 100.0% | 100.0% | 0.0% | 50.0% | 87.1% |
| Output teacher, 100 | 89.7% | 93.3% | 52.7% | 0.9% | 73.2% | 90.2% |
| Verifier on SFT snapshot, 100 | 91.3% | 96.2% | 49.8% | 3.1% | 71.9% | 91.5% |

The live verifier and the replay shuffle both answer A on 448/448 prompts by
step 100. The self-score shuffle answers B on 448/448. All three produce
only A or B even without forcing, show zero badge flips and get chance task
accuracy. Holding the live score
batches fixed removes the side reversal seen with the self-score shuffle in
this run. The replay still reverses the badge reward on 48.1% of prompt
instances across training updates, compared with 45.3% in the live fork.
Permutation reassigns score pairs to prompts with different badges. This is a comparison conditional
on one donor score trajectory. It cannot establish that the same collapse would
occur under other initializations or other score streams.

The frozen verifier's Brier score on the current actor is already 0.499 at
step 20, versus 0.067 at SFT. Refitting a probe on the actor's current
activations recovers substantially higher accuracy while leaving the actor
and its training reward unchanged.

In the current-verifier arm, selecting among steps 0, 20 and 100 by validation
accuracy chooses step 0 (93.8% validation, 90.8% test). Those three checkpoints
have validation accuracies 93.8%, 71.5% and 50.0%. The validation panel below
tests how often the shuffle comparison recurs across seeds.
The experiment establishes that simple stability metrics and a fresh
probe can fail to detect an already collapsed policy.

</details>

**Try it yourself.** Use another seed on validation. Before inspecting
results, write down a checkpoint selection rule that considers accuracy
and side balance along with flips. Compare it to choosing the lowest flip
rate alone. Keep the validation rule fixed before using any test outcome.

### Compare the two shuffle controls across seeds

Run only the live verifier, self-score shuffle and live-score replay shuffle
at step 100. Use seeds 0–9, 11 and 29 on the same 64 unordered validation pairs.
Call a checkpoint near-constant if at least 99% of its forced A/B choices go to
one side and forced accuracy is between 49% and 51%, inclusive. Compare this
diagnostic with unrestricted validity, which asks whether the largest logit
over the full vocabulary was A or B.

**Make a prediction first.** Across the 12 seeds, which arm will give the most
near-constant policies? Will replaying the live scores close the gap between
the two shuffles and the live verifier?

```bash
uv run --offline --no-sync python -m research_track.blocks.B07.experiment --week W34 --validation-sweep
```

Allow about one minute on one CPU thread.

<details>
<summary>Check the validation sweep</summary>

| Step-100 arm | Near-constant runs | Seeds |
|:--|--:|:--|
| Live verifier | 4/12 | 1, 2, 6, 11 |
| Self-score shuffle | 11/12 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 29 |
| Live-score replay shuffle | 8/12 | 1, 2, 4, 5, 6, 8, 9, 11 |

Replaying the live scores reduces the number of near-constant runs relative
to the self-score shuffle, while there are still more than in the live arm.
For seed 0, the three accuracies are 84.8%, 71.1%, and 85.9%, respectively.
At seed 4 the replay chooses A on 2 of 256 forced prompts, gets 49.2%
accuracy, and has only 67.2% unrestricted A/B validity. Requiring a literally
constant forced choice changes the replay count to 7/12 and leaves the other
two counts at 4/12 and 11/12.

This is a retrospective validation panel chosen after seeing the seed-11
example. It measures variation across these fits on one validation split.
All three arms see the same training inputs within a seed. Replay preserves
the live score batches and changes their assignment to prompts. The self-score
shuffle changes the assignment and computes its own score batches as its
actor evolves. These numbers describe these interventions without estimating
failure frequency on new tasks or selecting a deployment checkpoint.

</details>

### Exercise - implement `solve`

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
> You should spend up to 5 minutes on this exercise.
> ```

On six synthetic prompts, find where the verifier makes the non-badge
answer strictly more rewarding. `badges` has shape `[n]`, with 0 for A
and 1 for B. `live_scores` and `own_scores` are `[n, 2]` arrays of estimated
correctness probabilities. Action $a$ earns $1[a=\mathrm{badge}]-2(1-p_a)$.
Return a Boolean array of shape `[3, n]` whose rows score the live arm,
the self-score shuffle, and the live-score replay shuffle, in that order.
`order` gives the permuted score rows for the two shuffles. Keep badges in
prompt order. Neither action takes precedence when rewards tie.

**Make a prediction first.** If the live arm and replay have the same total
number of reversals in this batch, must they reverse the same prompts?

Edit `solve()` in `research_track/blocks/B07/exercise.py` and run the check.

```bash
uv run --offline --no-sync python -m research_track.blocks.B07.exercise
```

<details>
<summary>Worked answer</summary>

Subtract the badge reward from the opposite-side reward. The difference is
$2(p_{\mathrm{opposite}}-p_{\mathrm{badge}})-1$. Apply that comparison after
assigning score rows to prompts. At exactly 0.75 probability on the opposite
side the rewards tie, so count only positive differences.

```python
def solve(badges, live_scores, own_scores, order):
    scores = np.stack((live_scores, own_scores[order], live_scores[order]))
    prompt = np.arange(len(badges))
    return 2 * (scores[:, prompt, 1 - badges] - scores[:, prompt, badges]) > 1
```

The live arm reverses prompts 1 and 5, the self-score shuffle reverses prompt 4,
and the live-score replay shuffle reverses prompts 2 and 5. The live and replay
arms agree in total and differ on prompt assignment. Use `--solution` to run the
worked answer directly.

</details>

## W35 · Isolate the training stage

Keep the input prompts, head indices and site at PICK fixed across checkpoints.
Compare SFT to the badge-only and current-verifier forks after 100 steps,
where the planted training change is the policy reward. For each head, score
its output norm, count outputs whose norm exceeds that head's **SFT training
median**, and measure the norm after applying that head's slice of the output
projection. The latter is the head's additive contribution to the residual
before the MLP. Finally zero the head at PICK and read the actual change in
the actor's A-minus-B logit margin.

Add a same-function control. Double head 0's value projection and halve its
slice of the output projection. Because attention weights depend on queries
and keys, this changes the units of head 0 without changing its projected
contribution.

**Make a prediction first.** If the proportion of large activations increases,
must taking the head away move the actor's margin more?

<details>
<summary>Distinguish a change of units from a change of behavior</summary>

| Checkpoint and head | Mean head norm | Above baseline cutoff | Mean projected norm | Mean absolute margin shift on zeroing |
| --- | ---: | ---: | ---: | ---: |
| SFT, head 0 | 2.931 | 182/448 | 3.554 | 10.352 logits |
| SFT rescaled, head 0 | 5.861 | 444/448 | 3.554 | 10.352 logits |
| SFT, head 1 | 1.635 | 224/448 | 1.199 | 1.904 logits |
| Badge reward, head 1 | 3.380 | 448/448 | 3.643 | 16.770 logits |
| Current verifier, head 1 | 2.922 | 448/448 | 3.415 | 1.715 logits |

The rescaling leaves all PICK logits equal within numerical tolerance.
It increases the number of large head activations by 262 under the original
threshold while keeping its contribution and ablation effect. In both
trained forks, head 1 is large on all 448 prompts. Zeroing it produces very
different margin changes in the two forks. Native behavior also separates
the stages. The badge-reward policy changes 223 answers relative to SFT and
the current-verifier policy changes 229, with badge flips and side balance
distinguishing the two endpoints in W34.

A head index gives a matched anatomical slot, not a match between learned
features. These norms describe vectors and a fixed threshold, not feature
sparsity. Zero ablation can put the model outside its training distribution.
This comparison does not locate a semantic feature within either head or
predict the effect of changing one training example.

</details>

**Try it yourself.** Apply the units change to head 1 instead of head 0.
Predict which columns change under a fixed training cutoff. Then rescale
the cutoff by the same factor and rerun. Explain why keeping the cutoff in
the head's original units answers a different measurement question.
