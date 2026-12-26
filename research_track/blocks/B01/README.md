# What can a demo establish?

Start with a clock-face patch and the sky beside it. Then swap a badge on the same pair of numbers, trace an attention write, and compare the color words two reconstructors reward. Each week asks what you can infer from a prediction, a matched change and a control.

Run from the repository root in the study environment. The full command took about four seconds with one CPU thread in the reference run. It uses Python and NumPy, trains the badge checkpoints in memory, and needs no model download.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m research_track.blocks.B01.investigation --week all
python -m pytest -q research_track/blocks/B01
```

Replace `all` with the current week to see just its comparison. Each week gives you a decision to make before running the code. Keep one [experiment note](../../guides/note.md) with the pair you compared, the result that could have changed your mind, and the next control you would run.

## W01 · Read the clock, then try the sky

Put the clock-face query and a sky query side by side in the [viewer walkthrough](../../guides/README.md). Predict a phrase for each before showing the neighbors. Then inspect a patch at the boundary, a second patch just outside it, and one well away from the clock. Write down what is visibly inside each patch. A phrase that fits the full image can still be wrong at a small location.

The offline version uses four transparent vectors in a two-dimensional space. The clock vector is `(1, 0)`. One adjacent sky vector is `(0.8, 0.6)`. Both are unit length, so their dot product is their cosine similarity. The phrase bank contains `clock = (1, 0)`, `sky = (0, 1)` and `tower = (0.8, −0.6)`. Compute the first sky query's scores by hand. Which phrase wins?

Now keep the caption fixed and swap the first two patch vectors through an answer head. The head begins with caption logits of `[0, 0.5, 0]` and can add the patch's three scores. **Make a prediction first.** Can the same nearest-neighbor table coexist with two different swap rates? What happens if you remove `clock` only from the search bank?

<details>
<summary>Reveal the neighboring failures and the matched swap</summary>

| Offline patch | Visible label | Closest phrase | Cosine |
| --- | --- | --- | ---: |
| Clock center | Clock | Clock | 1.000 |
| Sky at clock rim | Sky | Clock | 0.800 |
| Sky above rim | Sky | Clock | 0.740 |
| Distant sky | Sky | Sky | 1.000 |

The same two patches change **0/2** answers under caption-only scoring and **2/2** when the answer head reads the patch. Removing `clock` from the *search* bank recovers both sky queries and makes the clock center retrieve `tower`. The answer head retains its own bank and both flip rates stay fixed.

Experiment 3 in the [CPU labs](../../labs/README.md) repeats the comparison on 1,000 synthetic queries at seed 2. At visual weights 0, 0.9 and 2, retrieval is 100% in every arm and the swap rates are 0%, 35.9% and 99.5%. Permuting the bank's labels gives 14% retrieval accuracy on this draw. Removing every example of class 0 forces its recall to zero, since there is now no eligible reply with that label.

</details>

**Evidence:** Retrieval and influence answer different questions. A neighbor search can expose a localization failure. To claim that a real model uses the clock patch to answer, you would need to intervene on the region and measure the resulting answer margin. The four hand-set vectors illustrate this distinction on one toy layout. The 1,000 simulated queries test the answer rule on a known generator.

**Exercise:** Save the two adjacent sky measurements and one sentence that the viewer leaves untested. Design a clock-region donor swap with the same caption and a same-size sky-region control. Predict which result would support the rival explanation that the retrieved phrase came from scene context.

## W02 · Can training make a cue disappear?

First run Experiment 1 in the [CPU labs](../../labs/README.md). Its classifier sees two evidence signs, their product supplies the target, and a third sign gives a hint. Training changes the tanh hidden layer and its output reader. Refitting on balanced hints freezes the hidden layer and changes only the reader. A separate probe reads the hint before and after the refit. Under a matched hint switch, the two evidence signs stay fixed.

The second arm uses a trained one-block, two-head NumPy transformer. It predicts the next token in records such as `BOS REC A N06 B N15 BADGE A PICK …`. Initialize both models with seed 3. Use seed 4 for record training and seed 5 for supervised training in both arms. During the 350 record updates, the probability that a visible badge agrees with the larger number is 50% in one arm and 90% in the other. During the 650 supervised updates, the arms share a sampling stream that draws `ASK` with 75% probability and `COPY` with 25% probability. In both arms, supervised badges agree with the larger number with 50% probability. `ASK` targets the larger number. `COPY` targets the badge itself.

**Make a prediction first.** Could the high-correlation transformer follow the badge at an intermediate checkpoint and use the numbers later in the *same* training stage? Which checkpoint would you inspect first? Can a refit of a frozen reader erase a hint from a hidden state?

<details>
<summary>Reveal the frozen-reader refit and four transformer checkpoints</summary>

At tanh training correlation 0.95, mean flip rate drops from **95.8% to 5.2%** after refitting, while the hint probe stays at **100%**. The highest-correlation run gives a useful counterexample. At correlation 1.0, **28.8%** of pairs still flip after refitting. Each entry is a mean over five seeds, each with a fresh 640-case test set.

| Transformer checkpoint and query | 50% badge agreement in records | 90% badge agreement in records |
| --- | ---: | ---: |
| REC 87, record query | 18.8% | 100.0% |
| REC 350, record query | 0.8% | 7.0% |
| SFT 650, ASK query | 1.6% | 0.8% |
| SFT 650, REC query | 7.8% | 1.6% |

These are badge-induced answer flips over 128 ordered validation contexts per entry. Each context has two badge assignments. The two arms reach 100% full-vocabulary A/B coverage by record update 87. The optional CLI trace also prints early checkpoints, where forced A/B results can understate off-format answers. The high-correlation arm already leaves its badge-first phase during record training. At the final supervised checkpoint, both arms flip on every `COPY` pair, where copying is explicitly the task.

**Evidence:** A frozen representation can keep a readable hint while refitting reduces its influence. The separately trained transformer changes all its weights and follows a different trajectory. The table covers one initialization and one synthetic corpus split. An external checkpoint comparison for W10 is a proposed test, with its own training corpus, model and evaluation.

</details>

**Exercise:** Before W10, write down the first checkpoint you would inspect and what would disconfirm your prediction. For this fixture, compare 87 and 350 while keeping `REC` and the same validation pairs fixed. For an external fork, select an early, middle and late checkpoint in advance and mark differences in the tokenizer, data or objective that would make a timing comparison ambiguous.

## W03 · What is a model allowed to read?

The three tokens in the forward pass are one-hot vectors. Each projects into a query, key and value. The query compares with all visible keys, and those similarities determine how much of each value the query reads. The output matrix converts a value into a write to the logits. Draw the three-by-three causal mask from left to right, with rows for queries and columns for keys.

Trace the last token. Its unscaled scores are `(2, 1, 1)`. The head width is two, so divide by √2 and softmax only the visible entries. A value hook runs after the projections. It adds one to the first value coordinate at the chosen source. That coordinate writes `(+1, −1)` before multiplication by the attention weight.

**Make a prediction first.** Which logit rows can change when you edit the last value? How would your result differ if the hook ran at the second token?

<details>
<summary>Reveal the all-logit comparison and shifted-row control</summary>

| Hook | Change in A−B at query 0 | At query 1 | At query 2 |
| --- | ---: | ---: | ---: |
| Add zero at source 2 | 0 | 0 | 0 |
| Add one at source 2 | 0 | 0 | +0.496510 |
| Add one at source 1 | 0 | +1.000000 | +0.496510 |

The vectorized implementation calls the value hook and then multiplies by attention weights and the output matrix. The second implementation composes the query–key and value–output token-space matrices, then sums visible paths per query. They agree on **every logit to absolute tolerance 10⁻¹²**, with a largest observed difference of **4.4 × 10⁻¹⁶**. The no-op tests the measurement plumbing. The source-1 and source-2 edits show that the hook ran and that access follows the mask. A no-op by itself would also pass if the hook never ran.

At the second query the two visible keys tie, so half of each value is read. An edit that writes `(+1, −1)` at source 1 then contributes `(+0.5, −0.5)`, raising the margin by one. The manual path calculation predicts the two logit changes separately.

</details>

**Evidence:** The positive control tests the edit site, masking and output orientation at this three-token layer. W04 applies the all-logit no-op check to the trained transformer's actual head-patch interface. Both checks are local to the stated position and implementation.

**Exercise:** Reverse the order of the first two one-hot tokens and recalculate the visible scores and the change at query 1. Run the new pair through both implementations without changing the tolerance. Name the position where a transposed mask would violate your prediction. If you have TransformerLens and NNsight set up separately, repeat the no-op and one known edit at the same hook location on a compatible model.

## W04 · Which variable survives an edit?

Take the first six unordered number pairs in the transformer's existing test split. Put each pair in both orders, giving twelve ordered contexts. For each, the two prompts differ **only at badge position 7**. The input labels are determined by the larger number. Both orientations and both badge assignments stay together within an unordered pair. The badge-only baseline guesses the side printed on the badge and the fixed prompt-format baseline always answers A. Measure these before fitting any probe.

Fit an affine badge probe on the concatenated head outputs at the `PICK` position of balanced *training* twins. The test twins stay outside the fit. Use the high-correlation checkpoint at the end of record training and its supervised descendant. For each test prompt, retain the signed logit margin `A − B`. To score margin in favor of the correct answer, multiply it by +1 for a true A and −1 for a true B.

Then replace one head at `PICK` with its activation on the opposite-badge twin. Use the recipient's own head as the no-op and a different pair with the **same badge and number ordering** as a control for a generic state transplant. Run both donor directions. Report B-to-A separately so a mean across opposite causal directions does not cancel.

**Make a prediction first.** How accurately will the probe identify badges after supervised training, and how often will flipping the badge change the chosen side? Will either single-head edit match the input swap?

### Try it · Build the sham donor (10 minutes)

Hold the SFT REC checkpoint, head 0 and the `PICK` edit site fixed. Predict which
transplant will flip more choices, the opposite-badge twin or the same-badge
sham. If both do, which comparison would make you hesitate to attribute an
individual flip to the badge?

```bash
python -m research_track.blocks.B01.exercise
```

Open [`exercise.py`](exercise.py) and complete `solve(pairs, badges, baseline,
patch)`. Rows represent recipients. `pairs[i]` stores the two numbers in prompt
order and `baseline[i]` is the unpatched A−B margin. Build three donor index
arrays.

- For the self-patch, use each recipient's row as its donor.
- For the badge edit, find the row with the same ordered pair and the other
  badge.
- For the sham, keep the same badge and the same side of the larger number,
  and require a different ordered pair. Use the last eligible earlier row,
  wrapping to the last eligible row when needed.

Pass each array to `patch` once. It returns an edited margin per recipient.
Count when its sign changes the chosen side, with a tie counted as A. Return
a dictionary with keys `self`, `opposite` and `sham`. Each value is a tuple of
donor indices, edited margins and the flip count. Rerun the command and inspect
the printed recipient. Which parts of its prompt did each donor hold fixed?
Run `python -m pytest -q research_track/blocks/B01/test_exercise.py` to check your
implementation on a shuffled fixture.

<details>
<summary>Check your donor choices and results</summary>

For recipient `i`, compute `same_pair = (pairs == pairs[i]).all(axis=1)` and
`left_larger = pairs[:, 0] > pairs[:, 1]`. The only true element of
`same_pair & (badges != badges[i])` is the opposite-badge donor. Use this rule to build the full comparison.

```python
def solve(pairs, badges, baseline, patch):
    left_larger = pairs[:, 0] > pairs[:, 1]
    donors = {"self": np.arange(len(pairs)), "opposite": [], "sham": []}
    for i, pair in enumerate(pairs):
        same_pair = (pairs == pair).all(axis=1)
        twin, = np.flatnonzero(same_pair & (badges != badges[i]))
        eligible = np.flatnonzero(
            (badges == badges[i]) & (left_larger == left_larger[i]) & ~same_pair
        )
        earlier = eligible[eligible < i]
        donors["sham"].append(earlier[-1] if len(earlier) else eligible[-1])
        donors["opposite"].append(twin)
    result = {}
    for kind, indices in donors.items():
        order = np.asarray(indices)
        edited = patch(order)
        flips = np.count_nonzero((edited >= 0) != (baseline >= 0))
        result[kind] = order, edited, int(flips)
    return result
```

Once you have the three arrays, score each with
`np.count_nonzero((patch(indices) >= 0) != (baseline >= 0))`. The unpatched
margin determines the baseline choice separately for each recipient.

| Donor | Choice flips | Mean absolute margin change |
| --- | ---: | ---: |
| Self | 0/24 | 0.000 |
| Opposite badge, same pair | 1/24 | 1.129 |
| Same badge, different pair | 8/24 | 7.095 |

Recipient 14 shows the largest excess sham movement. Its pair is (6, 0), its
badge is A and its unpatched margin is −5.595. Row 15 supplies the same pair
with badge B and moves the margin to −6.015. Row 12 supplies (15, 6) with badge
A and moves the margin to +11.475. Both number pairs have their larger number
on the left. The larger effect with the same badge shows that changing the
numbers in a head transplant can move the answer substantially in this
checkpoint. That matters when interpreting the isolated opposite-badge flip.

```bash
python -m research_track.blocks.B01.exercise --solution
```

</details>

<details>
<summary>Reveal the input twins, margins and head swaps</summary>

The fixed-A baseline and badge-only baseline both score **12/24**. Those scores hide which half the two rules get right. The model was trained at seed 3. Six test pairs give 12 input contrasts and 24 directed head-patch recipients per checkpoint.

| Checkpoint and query | Badge probe | Answer correctness | Mean correct margin | Input badge flips |
| --- | ---: | ---: | ---: | ---: |
| Pretrain REC | 24/24 | 22/24 | +3.907 | 2/12 |
| SFT ASK | 24/24 | 20/24 | +6.579 | 0/12 |
| SFT REC | 24/24 | 20/24 | +6.299 | 0/12 |

On the pair 6 versus 15 in SFT ASK, the A-badge and B-badge margins are **−9.687** and **−10.814**. The preference for B survives, even though the badge moves the margin. The SFT REC row repeats the old query at the new checkpoint, testing whether a change of prefix alone accounts for the result.

| Checkpoint and query | Head | Opposite-badge flips | Same-badge sham flips | Mean B-to-A shift in A−B |
| --- | ---: | ---: | ---: | ---: |
| Pretrain REC | 0 | 0/24 | 5/24 | +0.232 |
| Pretrain REC | 1 | 4/24 | 3/24 | +2.002 |
| SFT ASK | 0 | 0/24 | 7/24 | +1.089 |
| SFT ASK | 1 | 0/24 | 0/24 | −0.511 |
| SFT REC | 0 | 1/24 | 8/24 | +0.881 |
| SFT REC | 1 | 1/24 | 0/24 | −1.260 |

A self-patch matches all logits to 10⁻¹². Swapping both heads together matches the actual input-swap margins at `PICK`. That is a useful wiring check. In this one-block model, the `PICK` token and its position are fixed, and both head outputs carry the only inputs from other positions into its downstream pointwise computation. In SFT REC, each individual head swap flips one of 24 directed recipients, while swapping the input badge flips none of 12 pairs. A single-head swap mixes activations from two prompts, and the nonlinear downstream computation can respond differently to that mix. The same-badge sham changes number information, so its flips demonstrate how easily a generic transplant can also move an answer. Use the sham flip count to judge that sensitivity.

**Evidence:** Readability survives on these six held-out number pairs. Some individual margins move under a badge-related intervention even when choices do not flip. The pretrain head-1 effect narrows where badge information can enter the answer, and the large sham effects leave play for other explanations of individual flips. A number token rank lookup could solve this sample without general numerical reasoning. Repeat on a different population before inferring an algorithm.

</details>

**Exercise:** Find one recipient whose largest margin change comes from the same-badge donor. Inspect both numbers and predict the result of closer-margin donors chosen using the validation set. Then try the badge read of the trained model on `COPY`. Explain why decoding a feature and obeying an instruction to copy it answer different questions.

## W05 · Can a good score reward bad language?

A verbalizer proposes one of four color words. A reconstructor returns a vector for the word. A separate oracle gives the original color. Imagine that the true color is blue but the red word reconstructs the state best.

For candidate words red, blue, green and yellow, the squared errors are 1, 4, 2 and 16. Compute `−error` and `−log(error)`. Subtract each group's own mean before considering variance normalization. The diagonal scale from dividing by a standard deviation is positive, so you can work out whether each centered reward is above or below zero first.

Now take Experiment 4 in the [CPU labs](../../labs/README.md). A four-word policy learns with a reconstruction reward under matched seeds. One reconstructor has word vectors in their intended order. The other rotates the reconstructor's entries, leaving the independent color labels unchanged. **Make a prediction first.** If the two arms reach similar reconstruction errors, how often will each policy name the right color?

<details>
<summary>Reveal the arithmetic and the held-out semantic check</summary>

| Word | Squared error | Centered negative error | Centered negative log error |
| --- | ---: | ---: | ---: |
| Red | 1 | +4.75 | +1.213 |
| Blue | 4 | +1.75 | −0.173 |
| Green | 2 | +3.75 | +0.520 |
| Yellow | 16 | −10.25 | −1.560 |

Blue sits below the arithmetic mean error (5.75) and above the geometric mean error (3.36). Both rewards still rank the four words in the same order. If you choose the top reconstruction reward in this example, the error drops from 4 to 1 and the chosen word goes from true to false.

In the grouped policy update, the learner samples eight words per state, computes centered log-error advantages and fits a clipped surrogate with a penalty for moving far from the original policy. Each arm uses the same five seeds and 500 held-out synthetic states per seed. Points on the chart use means over the five seeds.

```text
Semantic top-1
100% | Aa                 A0                    B0
     |
     |
  0% | Ba
     +------------------------------------------------>
       0                 0.85                  1.80
                     Expected squared error

A = aligned decoder     B = permuted decoder
0 = before updates      a = after updates
```

| Decoder | Before: error, truth | After: error, truth |
| --- | --- | --- |
| Aligned | 0.8481, 100% | 0.0744, 100% |
| Permuted | 1.8018, 100% | 0.0748, 0% |

Averaged true-word probability is 99.56% after training with the aligned decoder and 0.17% with the permuted decoder. The external check preserves the meaning of the words across the experiment, while the decoder is free to reward a new assignment.

**Evidence:** In this analogue, a policy can earn low reconstruction error by changing the code its words use. The decoder permutation is planted. This experiment measures a four-word policy with fixed reconstructors. Training a natural language autoencoder with a learned reconstructor and scoring free descriptions would be a further experiment.

</details>

**Exercise:** Before running any variants, choose the external semantic top-1 endpoint for comparing possible decoder offsets. In a new group with errors `[1, 2, 3, 10]`, compute the two centered rewards for the word with error 3. Explain how it can move below the mean while keeping its rank. Then decide which new evaluation examples to reserve if you try twenty alternative reward specifications.
