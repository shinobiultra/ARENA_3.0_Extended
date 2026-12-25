# What would distinguish two circuits?

GPT-2 Small reads *Yesterday Mary met John at the store, and later John handed the book to* and prefers *Mary*. Published work names the attention heads behind this choice. In these five weeks you'll test what such a claim allows. Each week you write one function, plug it into an experiment on the real model and predict the result before you see it.

Work in the [exercises notebook](Causal-Mechanisms_exercises.ipynb) and compare with the [worked notebook](Causal-Mechanisms_solutions.ipynb). Everything runs on a CPU. An experiment takes between 20 seconds and a minute with four free cores. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

All results are average shifts in a **margin**, the logit of one answer minus the logit of its rival. Intervals are 95% bootstrap intervals over prompts. They cover new names and objects in the same sentence, and say nothing about other sentences or other models.

## W21 · A real circuit inside a familiar behavior

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Damage a prompt by repeating the wrong name. *Yesterday Mary met John at the store, and later **Mary** handed the book to* now favors *John*. Four heads, 7.3, 7.9, 8.6 and 8.10, are known to tell later heads which name to avoid. We'll copy their outputs from a donor prompt into the damaged one and see how far the margin returns toward *Mary*. The four heads come from [the published circuit](https://arxiv.org/abs/2211.00593), and the sentence is our own.

What does the donor have to share with the undamaged prompt? The repeated word has a **name** (John) and a **slot** (it was the second name). Four donors cross these two facts:

| Donor | Same repeated name? | Same slot? |
|:--|:--|:--|
| Mary met John, John handed | yes | yes |
| John met Mary, John handed | yes | no |
| Paul met Kate, Kate handed | no | yes |
| Paul met Kate, Paul handed | no | no |

**Your move.** Write `patch_heads(output, donor, heads)`. Both tensors have shape `[prompt, head, 64]`. Return a copy of `output` with the listed heads taken from the donor, and leave both inputs unchanged.

**Make a prediction first:** which donor moves the margin further, the one with the right name in the wrong slot or the one with two new names and the right slot?

<details><summary>Hint</summary>

You can index the head dimension with a list. Clone before you assign.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W21
```

<details><summary>Help - how should I interpret this?</summary>

![Average rescue for each donor](figures/W21.png)

The slot wins. New names in the right slot move the margin by +2.79 logits, and the right name in the wrong slot by +1.52. The full donor gives +3.56 of the 3.93 logits lost to the damage, and 93% of the prompts favor the right name again.

The donor with nothing in common still gives +0.79. It isn't a neutral control. It removes the damaged prompt's own wrong name, and that alone helps. The numbers nearly add up. The right slot is worth about 2.0 logits with either name, and the right name adds about 0.75 to an unrelated one with either slot.

Two controls behave as they should. Patching a prompt into itself changes nothing. The best donor patched into 40 other sets of four heads in the same layers gives +0.09 on average and +0.46 at most.

This shows that the four heads can restore the answer here. Many other sets of heads were never tried, so it doesn't show that this circuit is the only one. [8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md) builds this kind of patch from scratch.

</details>

**Break it.** Write a version that ignores `heads` and copies the whole layer. Its rescue looks fine on its own. Which row of the figure gives it away?

<details><summary>Help - what should I see?</summary>

The best donor still rescues +3.39, but so does every one of the 40 control sets. If the choice of heads makes no difference, the experiment says nothing about those heads.

</details>

## W22 · How many edges do we need?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

To find a small circuit, start with every candidate head and remove them one at a time. A removed head outputs its average instead of its usual value. If the model keeps at least 80% of its margin, the head stays out. Our 17 candidates come from the published circuit, and we prune whole heads because that's cheap enough to repeat 40 times. Every run uses the same prompts, the same threshold and the same candidates. Only the order of visits changes.

**Your move.** Write `greedy_prune(order, score, threshold)`. Visit the heads in order. Remove a head for good when the score of what remains, without it, is at least the threshold. Return the kept heads, sorted.

**Make a prediction first:** 40 orders all end with a circuit that passes the 80% test. How many different circuits do you get?

<details><summary>Hint</summary>

Score each proposal against the heads that are still there, not against the full list. Two heads can each be removable alone and impossible to remove together.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W22
```

<details><summary>Help - how should I interpret this?</summary>

![Heads kept by each pruning order](figures/W22.png)

You get 27 different circuits, with four to nine heads each. No head is in all of them. Head 8.10 comes closest, in 39 of the 40 runs. Take one of the 27 as the truth and score another against it, and the average F1 is 0.58, although both passed the same test. The lowest pair scores 0.14.

They stop being equal on a new sentence. The margin they keep there ranges from 43% to 145%. A score on fresh prompts with the *old* sentence doesn't tell you which ones will do well (correlation 0.04).

Restoring a head shows how circuits compensate. Ten circuits dropped 9.9, one of the best-known heads in the task. Put it back and the kept margin rises by 43 points on fresh prompts, so 9.9 matters even though those circuits passed without it. Some restorations hurt. Head 10.7 is known to push against the right name, and adding it back lowers the kept margin by 14 points. That is also how a circuit can score above 100%.

**A tempting story that didn't hold.** On the new sentence, the head that helped most when restored was 7.3, at +47 points. We noticed this after looking at all the heads, so we tried a third sentence. There 7.3 gave +14 points, behind 9.9 (+29), 7.9 (+26) and 9.7 (+20). When you pick the largest of many effects, expect it to shrink. The sentence changed too, so selection may not be the only reason.

[8.4](../../../chapter8_automated_circuits/instructions/pages/04_[8.4]_ACDC_and_Circuit_Metrics.md) prunes edges instead of heads and leaves the visiting order as an open question.

</details>

**Break it.** Write a version that scores each removal against the full set of heads, then removes every head that passed. How many heads survive, and does the result still pass the 80% test?

<details><summary>Help - what should I see?</summary>

Only 8.6 and 8.10 survive, and they keep 7% of the margin. The other 15 heads can each go alone, because the rest cover for them. Together they can't.

</details>

## W23 · Can an explanation invent a route?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Swap a layer's entire output for the donor's and almost nothing happens. Could a patch along *one direction* in that same layer still flip the answer?

An MLP layer has 3,072 activations and writes only 768 numbers, so most directions in its activations write nothing. Call these **silent**. Some of them still differ between a prompt and its donor. Now take an **active** direction, one that moves the margin but that the donor barely changes. Average the two. A patch along the mixture reads the donor's difference from the silent half and writes part of it into the active half.

A toy with two activations shows the trick. The output is $y=b$, so $a$ is silent. The prompt has $(a,b)=(0,0)$ and the donor has $(4,0)$. Swapping everything leaves $y=0$. Patching along $(1,1)/\sqrt2$ gives $(2,2)$, so $y=2$. The model never had a route from $a$ to $y$. The patch built one.

**Your move.** Write `mixed_direction(difference, gradient, output_matrix)`. `difference` and `gradient` have 3,072 entries and `output_matrix` is `[3072, 768]`. Return a dictionary of unit vectors.

- `silent` is the part of `difference` that the output matrix can't read.
- `active` is `gradient`, rescaled.
- `mixed` is their sum, divided by $\sqrt2$.

**Make a prediction first:** in MLP 8, the whole-layer swap moves the margin by +0.19, the silent patch by 0.00 and the active patch by +0.15. A donor that truly controlled the answer would push it *down*. What will the mixed patch do?

<details><summary>Hint</summary>

`torch.linalg.qr(output_matrix)` gives an orthonormal basis for the directions the matrix can read. Subtract the part of `difference` inside that basis.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W23
```

<details><summary>Help - how should I interpret this?</summary>

![Effect of each patch in MLP 8](figures/W23.png)

The mixed patch moves the margin by −1.38 logits, about seven times as far as the whole layer and in the opposite direction. On a new sentence the effect is smaller, −0.33, and the whole layer does almost nothing.

Two people could read the orange bar differently.

- *"This direction carries the repeated name."* The silent half does tell each prompt from its donor, 100% of the time on this sentence and 93% on the new one.
- *"The patch wired a detector to an output."* Neither half moves the answer down on its own.

The controls favor the second reading here. On average the mixed patch also pushes the active direction by 7.8 of its natural standard deviations. On all 96 prompts it ends outside the range of every unpatched prompt we ran. On the new sentence that happens for 69% of them.

Holding the mixed direction at its average doesn't settle the argument. That moves the margin too, by −0.70, because it uses the same wiring.

We built this direction on purpose, so it proves that such directions exist and says nothing about how often a search finds one. [Makelov et al.](https://arxiv.org/abs/2311.17030) describe the problem and [Wu et al.](https://arxiv.org/abs/2401.12631) argue that it also flags explanations we'd want to keep. Read both, then decide what [11.3](../../../chapter11_representation_geometry/instructions/pages/03_[11.3]_Causal_Abstraction_and_Distributed_Alignment_Search.md) should report beside an interchange score.

</details>

**Break it.** Use the raw `difference` as the silent half, without the projection. Which control stops being zero, and could you still tell the two readings apart?

<details><summary>Help - what should I see?</summary>

The mixed patch looks similar, −1.56. The "silent" patch now moves the margin by +0.17, so it isn't silent. You could no longer say that half of the direction has no route to the output, and that fact did most of the work in ruling out the first reading.

</details>

## W24 · From approximation to original model

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Head 9.9 copies a name to the answer. Its query decides which name, and the four heads from W21 are thought to steer that query. An edge test changes one input only. We add the donor's version of an upstream head to 9.9's query and keep every other path as it was.

Running the edited model once per edge is slow in a large network, so people use a stand-in. We'll compare two of them with the original model.

- **Gradient forecast.** Multiply the change by the margin's slope at the unedited prompt.
- **Frozen attention.** Keep all attention patterns in 9.9's layer at their original values and run the change through what's left.

**Your move.** Write `edge_forecast(margin, change)`. `margin` maps a `[prompt, 768]` shift of the query input to one margin per prompt. `change` is the shift we care about. Return the first-order forecast for each prompt, and don't evaluate `margin` at `change`.

**Make a prediction first:** one of the two stand-ins gives exactly 0.00 for all 24 upstream heads. Which one, and could you have known without running it?

<details><summary>Hint</summary>

Differentiate `margin(start).sum()` at `start = 0`. Prompts don't affect each other, so the gradient of the sum holds every prompt's own slope.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W24
```

<details><summary>Help - how should I interpret this?</summary>

![Two stand-ins against the original model](figures/W24.png)

Frozen attention gives zero, and it has to. A query can affect the output only through the attention pattern, and that is the part we froze. A zero here tells you about the stand-in, not about the model.

The gradient forecast does well. On the paper's sentence it ranks the four heads correctly and forecasts −0.99 for all four together. The original model gives −1.34. On the new sentence it forecasts −0.45 against −0.38. It can miss in either direction, so check the edges you care about.

The larger surprise is in the model itself. Head 8.6 has the strongest edge on the paper's sentence, −0.51. On the new sentence it drops to −0.03, less than 8.3, a head we never selected (−0.06). The forecast got this right both times. A faithful stand-in still describes only the prompts you gave it.

[8.7](../../../chapter8_automated_circuits/instructions/pages/07_[8.7]_Circuit_Tracing_with_Attribution_Graphs.md) uses frozen attention for whole graphs. Before trusting a missing edge there, ask whether the stand-in could have shown it.

</details>

**Break it.** Return `margin(change) - margin(0)` instead of a forecast. Every error becomes zero. What did you lose?

<details><summary>Help - what should I see?</summary>

You ran the edited model once per edge, which is the cost the forecast was meant to avoid. The comparison now checks the model against itself. The exercise check catches this by watching where you evaluate `margin`.

</details>

## W25 · Should we change the weights here?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

We want GPT-2 to finish *The Louvre is located in the city of* with *Rome*. We'll do it in three ways, each scaled to give the same margin on this one prompt.

- **Patch.** Add a vector to MLP 5's output whenever the word *Louvre* appears.
- **Plain edit.** Change the MLP's output matrix so that the Louvre's activations now write that vector. Choose the smallest change that does it.
- **Careful edit.** The same, but "smallest" now means disturbing ordinary text as little as possible.

For an activation vector $k$ (the key) and a vector $v$ to write, both edits are $\Delta = u v^\top / (u^\top k)$. The plain edit reads with $u=k$. The careful edit uses $u=C^{-1}k$, where $C$ is the average of $xx^\top$ over the activations of ordinary text. If many texts share a direction, $C^{-1}$ turns it down.

**Your move.** Write `rank_one_edit(key, value, second_moment=None)` and return $\Delta$ with shape `[input, output]`.

**Make a prediction first:** measured as a plain weight change, one edit is more than twice as large as the other. Is the larger one also the one that disturbs other prompts more?

<details><summary>Hint</summary>

`torch.linalg.solve(C, k)` gives $C^{-1}k$ without forming an inverse. Check that `key @ change` returns `value`.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W25
```

<details><summary>Help - how should I interpret this?</summary>

![Shift on the edited prompt and on four groups of others](figures/W25.png)

All three move the target prompt from −5.08 to +3.00. The careful edit is the larger change (norm 2.95 against 1.27) and does less damage. Sentences about sisters and pianos move by up to +0.68 under the plain edit and up to +0.20 under the careful one. Size in weight space is a poor guide to side effects.

Both edits generalize to rewordings, and both leak. Other landmarks in Paris move toward Rome by +2.2 to +4.5 under the plain edit and by +0.6 to +1.5 under the careful one. The Colosseum and Big Ben move as well.

What does a leak look like in words? This table shows the most likely next word, with the rank of *Paris* in brackets.

| Prompt | Untouched | Plain edit | Careful edit |
|:--|:--|:--|:--|
| The Louvre is located in the city of | Paris (1) | Rome (36) | Rome (34) |
| The Eiffel Tower is located in the city of | Paris (1) | E (7) | Paris (1) |
| The Sorbonne is located in the city of | Paris (1) | L (32) | Paris (1) |
| Notre Dame is located in the city of | Indianapolis (148) | Indianapolis (271) | Indianapolis (173) |

The plain edit broke two facts nobody asked it to touch. The last row is a flaw in our own test. GPT-2 didn't place Notre Dame in Paris to begin with, so that prompt can't show whether a fact survived. Look at the untouched model's answers before you trust a locality score.

The patch does as well on the rewordings, +4.6 to +9.8, and changes nothing else. That zero is guaranteed, because the patch only runs when the word is there. It also needs a rule that watches for the word in every prompt, and it would miss *the museum with the Mona Lisa*. Choose between a rule you maintain and a weight that every prompt shares.

This is one fact in one layer, and most of the numbers compare only two words. A margin can rise while a third word wins, which is why the table is there. [9.6](../../../chapter9_alignment_interpretability/instructions/pages/06_[9.6]_Model_Editing_with_ROME_and_MEMIT.md) builds the full method, and [Hase et al.](https://arxiv.org/abs/2301.04213) ask whether finding a fact tells you where to edit it.

</details>

**Break it.** Skip the division by $u^\top k$. The experiment searches for a scale that reaches +3.00, so it looks as if the mistake should cancel. Does it?

<details><summary>Help - what should I see?</summary>

The careful edit survives. The plain edit reaches +3.00 with a weight change of norm 60 instead of 1.27, and sentences about sisters and pianos now move by up to +5.1. More than one scale hits the target, and the search landed on a destructive one. Matching the target prompt never proves that two edits are equally gentle.

</details>
