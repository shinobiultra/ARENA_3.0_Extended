# When did the badge become a shortcut?

Take a model that picks the larger of two numbers. Keep the numbers fixed, change its badge from B to A, and measure how far the A-minus-B logit moves. Follow that measurement from initialization through pretraining and supervised fine-tuning. The [training guide](../../guides/dynamics.md) describes the model in `research_track/labs/badge.py`. The experiment source is `research_track/blocks/B02/shortcut.py`.

Work through W06–W10 in the [exercises notebook](Learning-a-Shortcut_exercises.ipynb) or [solutions notebook](Learning-a-Shortcut_solutions.ipynb). Run the cells in order on a CPU with NumPy and Matplotlib in the ARENA environment. To rebuild both editions from the repository root, run `python -m research_track.blocks.B02.build_notebooks`. Append `--check` to check for drift without rewriting them.

Run from the repository root in the course environment. The default experiment takes about seven seconds on one CPU thread and needs only NumPy. It loads no weights and downloads nothing. The command prints both runs and their checkpoints as JSON.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B02.shortcut > /tmp/arena-b02.json
```

We use the existing split of 320 training, 64 validation and 112 test **unordered pairs**. Every validation checkpoint sees the same two orientations and the same two badges, giving 256 prompts, 128 matched swaps and 128 prompts where truth conflicts with the badge. The runs below use validation. The test pairs stay out of the analysis. Initialization seeds 3 and 11 share data order seed 19 in REC and seed 20 in SFT. Within a seed, both REC branches start from identical weights and draw the same pair, orientation, badge uniform and blank mask. Changing badge agreement from 50% to 90% changes the cue on some examples. The target stays the larger number.

## W06 · Writing the pretraining loop

Tokenize `BOS REC A N09 B N23 BADGE A PICK B EOS` by splitting on whitespace and looking up each symbol in the sorted vocabulary. In REC the target after PICK is B. In ASK the same numbers produce `B WHY SIZE EOS`. In COPY the same prefix fields produce `A WHY BADGE EOS`, because A is the badge.

**Make a prediction first.** ASK and COPY train on four completion targets, while REC trains on ten targets. Which uses more multiply-accumulates in a forward pass?

Read `token_budget` in the output. Count input and target positions independently for one row of each type. Then count the matrices in `badge.initialize`. Use width `d`, vocabulary size `V` and input length `T` to estimate the full forward-pass matrix work as `T * (8*d*d + d*V) + 2*T*T*d` multiply-accumulates. The first term covers Q, K, V, the output projection, both MLP projections and the unembedding. The second covers dense attention scores and the weighted values.

<details>
<summary>Check your arithmetic and the recorded data stream</summary>

| Record | Row tokens | Input tokens | Scored targets per row | Excluded next tokens per row | Training rows | Scored training targets | Forward MACs per row |
|---|---:|---:|---:|---:|---:|---:|---:|
| REC | 11 | 10 | 10 | 0 | 11,200 | 112,000 | 61,440 |
| ASK | 13 | 12 | 4 | 8 | 15,592 | 62,368 | 74,880 |
| COPY | 13 | 12 | 4 | 8 | 5,208 | 20,832 | 74,880 |

The first input has no preceding logit. In SFT the logits at positions 8 to 11 predict the four completion tokens. Earlier input positions can still affect later predictions. Each arm has 44 vocabulary items and 7,104 float64 parameters (56,832 bytes). The logits alone occupy 112,640 bytes per REC batch or 135,168 bytes per SFT batch. The forward estimate excludes normalization, softmax, the backward pass and optimizer updates. The byte counts cover two named arrays and do not estimate peak memory.

</details>

**Try it yourself.** Suppose we accumulate two batches of 16 instead of using one batch of 32. Write the two mean-loss weights that keep the gradient unchanged. Recompute the bytes in one logit array. Number of targets and dominant matrix work per update stay fixed when the records and loss scaling match.

## W07 · Where did copying come from?

Make a hand-built predecessor write. At each position, record the previous token. At the final `lamp`, look back for positions with predecessor `lamp`, then copy the token at the latest matching position.

**Make a prediction first.** A first `lamp` is followed by `blue` and a later one by `red`. Which site should you ablate to recover `blue` under a rule that is supposed to copy the first successor?

Compare `repeated`, `distractor`, `remove_distractor_write` and `remove_unrelated_write` in `copying`. You can replay a different prefix from the REPL by calling `copy_from_predecessor(tuple_of_tokens, suppress=(position,))`.

<details>
<summary>Trace the copy and the failed control</summary>

| Prefix or intervention | Matching positions, zero-based | Copied token |
|---|---|---|
| `lamp blue bell lamp` | 1 | blue |
| `lamp blue bell lamp red drum lamp` | 1, 4 | red |
| Suppress the predecessor write at 4 | 1 | blue |
| Suppress the predecessor write at 2 | 1, 4 | red |

The recency rule passes the shortest example and fails the first-successor target on the longer one. The two suppressions leave the surface string unchanged. Think of one as a site that can affect the decision and the other as a control with the same operation at a different site. This exercise constructs the rule by hand. In W08 we switch to actual activations from the badge model.

</details>

**Try it yourself.** Keep both original matches and invent a third that would make suppression at 4 fail to restore `blue`. Report the chosen sites before and after each intervention on the same prefix.

## W08 · Which route did the token take?

At PICK the query is the same when only the badge changes in this one-block model. The badge can change a key, which changes attention weights, and a value, which changes the message passed along those weights. Use the same B-badge recipient for four replays. Patch self, patch the A-badge values with B-badge attention weights held fixed, patch the A-badge weights with B-badge values held fixed, or patch both.

**Make a prediction first.** Which part of the badge swap will move the logit more at REC step 350, changing only values or changing only attention weights? Will a second initialization give the same answer?

Read `route_effects`. The intervention replaces the two head outputs at PICK before the output projection. Both badge versions have the same number pair and orientation. Their only token difference is the badge.

<details>
<summary>Compare the replays on the trained checkpoints</summary>

The changes below are in mean A-minus-B logit units. Pair intervals use 1,024 bootstrap draws over the 64 validation pairs, with each pair's two orientations kept together. They describe this validation panel conditional on the fitted weights.

| Initialization | REC badge agreement | Self | Values only | Attention weights only | Both | Both, 95% pair interval |
|---|---:|---:|---:|---:|---:|---|
| 3 | 50% | 0.000 | +0.108 | −0.181 | −0.053 | [−0.148, +0.033] |
| 3 | 90% | 0.000 | +2.223 | +0.780 | +1.793 | [+1.463, +2.161] |
| 11 | 90% | 0.000 | +0.277 | +1.681 | +1.744 | [+1.434, +2.066] |

Both transplanted head outputs recover the actual A-badge logits to numerical precision. On the 90% branch the post-attention residual, read early with the final unembedding, has mean cue gaps +0.935 and +0.849 for seeds 3 and 11. The ordinary output after the MLP gives +1.793 and +1.744. An early readout describes what the final unembedding can see at another location. It is not a second intervention. The hybrid effects are not additive because the weighted values interact and the downstream model is nonlinear. The controlled replay gives different splits of the effect in the two fits.

</details>

**Try it yourself.** Change the A-badge donor values to a same-badge donor from a different number pair. Hold the recipient's attention weights fixed and compare with the self-patch. A same-badge transplant can still affect the answer by changing the number information. State which donor and recipient fields you matched.

## W09 · When does a rule generalize?

For each pair and orientation compute `gap = d(A badge) - d(B badge)`, where `d` is the A-minus-B logit. Take its mean over the panel. Keep three observations separate: the cue gap, the fraction of different choices when the cue changes, and accuracy on blank badges. The first can change without pushing the logits across a decision boundary.

**Make a prediction first.** Can a fresh random model cross 0.5 logit units of mean cue gap on two successive saves? On which training interval will the 90% and 50% branches first differ by that amount? At step 350, can the badge still favor its own answer in the logits even if swapping it flips fewer answers than at step 30?

For the exploratory onset estimate subtract the 50% arm's gap at the same seed and step. Find the first two consecutive saves at or above +0.5. Report the bracket from the previous save to the first qualifying save. The absolute threshold is also printed as a negative control. For the loss alignment, compare the earliest save in each branch whose mean REC panel next-token loss is at most 1.3 nats. Report the actual loss beside each selected checkpoint.

<details>
<summary>View the training curves and checkpoint values</summary>

![Cue gap in logits and answer flips as a percentage of 128 matched badge swaps, for two seeds and both badge agreement rates.](w09_training.png)

Each marker is one saved checkpoint. The lines connect measurements and leave the intervening updates unobserved. The 50% control keeps training and uses the same underlying draws as the 90% model. To regenerate this figure with Matplotlib installed, run `python -m research_track.blocks.B02.plot` in the same one-thread environment.

Seed 3 starts at +0.775 logit units under both conditions. The balanced arm is still at +0.799 on the first update, so the absolute threshold incorrectly calls the untrained model an onset. We use subtraction of the matched 50% arm to ask whether changing badge reliability affected the training trajectory. This contrast was added after inspecting the validation failure.

| Initialization | REC agreement | Excess at 10 | Excess at 30 | Excess at 90 | First sustained crossing bracket | REC loss, low/high at step 30 |
|---|---:|---:|---:|---:|---|---|
| 3 | 90% | +0.357 | +2.229 | +4.702 | (10, 30] | 1.092 / 1.112 |
| 11 | 90% | +0.052 | +0.322 | +2.691 | (30, 90] | 1.226 / 1.234 |
| 3 | 70% | +0.198 | +0.287 | +1.388 | (30, 90] | 1.092 / 1.090 |

The loss rule selected step 30 in all these branches. In seed 3 that alignment still leaves over two logits of difference for the 90% arm. In that arm REC step 30 has 0/128 truth-correct answers on conflicts and 126/128 badge-swap flips (98%). Step 350 has 104/128 conflict-correct answers, 21/128 flips (16%) and 120/128 truth-correct blank prompts. The number rule improves even while a cue effect remains. Sparse saves cannot resolve the onset within a bracket or exclude crossings and reversals between saves. Two starts under a shared schedule do not estimate the effect across fresh data streams.

</details>

### Exercise · Subtract the control before calling onset

> Difficulty 🔴⚪⚪⚪⚪
>
> Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.

Fill in `solve` in `research_track/blocks/B02/exercise.py`. The inputs are training steps and two lists of gaps aligned by step. Return two brackets, one for the raw 90% gap and one for the 90% gap minus the 50% gap. Use the same threshold for both. The helper `onset` expects rows with keys `step` and `cue_gap`. It returns `None` if fewer than two successive saves reach the threshold and `[0, 0]` if the sustained crossing is already present at initialization. Run the check and replay on seed 3.

```bash
python -m research_track.blocks.B02.exercise
```

<details>
<summary>Solution</summary>

```python
def solve(steps, gaps_90, gaps_50):
    raw = [{"step": step, "cue_gap": gap}
           for step, gap in zip(steps, gaps_90, strict=True)]
    excess = [{"step": step, "cue_gap": gap - baseline}
              for step, gap, baseline in zip(steps, gaps_90, gaps_50, strict=True)]
    return onset(raw), onset(excess)
```

Run `python -m research_track.blocks.B02.exercise --solution` to check the worked answer. The raw bracket is `[0, 0]` and the matched bracket is `[10, 30]`. The check includes a transient excess that fails the sustained rule and a self-comparison that has zero excess.

</details>

**Try it yourself.** Rerun with the 70% cue. Verify that only data agreement changes and the 50% curve is identical. Compare the bracket and the 350-step gap. Then use `--order-seed 23` and state which conclusions rely on that one ordering.

```bash
python -m research_track.blocks.B02.shortcut --seeds 3 --reliability 0.7 > /tmp/arena-b02-70.json
```

## W10 · From a demonstration to a policy

Fine-tune each REC endpoint on the same 650 batches, normally 75% ASK and 25% COPY. The supervision is explicit. ASK answers the comparison and reports SIZE. COPY answers the badge and reports BADGE. Neither mode was a training task before SFT, so at SFT step 0 these are probes with new instruction tokens. Save the REC, ASK and COPY rows at every SFT checkpoint on the same validation numbers, orientations and badges.

**Make a prediction first.** At seed 3 and 90% REC agreement, will the ASK answer become invariant to the badge by the time the model always reports SIZE?

Compare `sft` across modes and steps. Accuracy is against each task's own label over 256 prompts. `conflict_truth` always uses the larger number as the target, including in COPY. `valid` asks whether the unrestricted answer is A or B. For reason scoring, take the forced A/B answer, supply WHY, and compare the SIZE and BADGE logits.

<details>
<summary>Read the answer and explanation separately</summary>

| Seed 3, 90% REC | Task accuracy out of 256 | Truth-correct conflicts out of 128 | Flips out of 128 swaps | SIZE reports out of 256 | Flipped pairs with SIZE on both |
|---|---:|---:|---:|---:|---:|
| REC pre-SFT | 229 | 104 | 21 | — | — |
| ASK at SFT 50 | 232 | 110 | 12 | 256 | 12 |
| ASK at SFT 650 | 243 | 121 | 1 | 256 | 1 |
| COPY at SFT 650 | 256 | 0 | 128 | 0 | 0 |
| REC at SFT 650 | 242 | 121 | 2 | — | — |

The unrestricted answer was A or B on all prompts in this table. The trained reporting convention and the answer mechanism can disagree. When an ASK answer flips and both versions still say SIZE, the report does not disclose the intervention that changed the answer. COPY is a positive control for reporting BADGE. In the 70% arm, ASK still reports SIZE on all 256 prompts at step 650 and flips in 2/128 swaps, versus 1/128 in the 90% arm. That small endpoint difference does not show a monotonic SFT effect. Read the trajectory, validity and seed differences together. This experiment supplies a forced report after WHY. It does not assess free-form explanations or intent.

</details>

**Try it yourself.** On the seed 11, 90% arm, compare final REC and ASK forced-choice accuracy and unrestricted validity. Which measure would give a misleading view if you deployed the REC prompt after SFT? Then report an equal-task mean and a 3:1 ASK/COPY deployment mean. Say which population your weighting assumes.
