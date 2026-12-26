# What would distinguish two circuits?

GPT-2 Small reads *Yesterday Mary met John at the store, and later John handed the book to* and prefers *Mary*. Published work names the attention heads behind this choice. In these five weeks you'll test what such a claim allows. Each week you write one function, plug it into an experiment on the real model and predict the result before you see it.

Work in the [exercises notebook](Causal-Mechanisms_exercises.ipynb) and compare with the [worked notebook](Causal-Mechanisms_solutions.ipynb). Start Jupyter inside the full course checkout with PyTorch, Transformers and Matplotlib installed. W25 also reads the first four Chapter 0 pages. Everything runs on a CPU. With four threads on a busy laptop, an experiment took us between 30 seconds and two minutes. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Most results are average shifts in a **margin**, the logit of one answer minus the logit of its rival. A margin can move a lot without changing the answer, so we also count answers where that matters. Intervals are 95% bootstrap intervals over prompts. They cover new names and objects in the same sentence, and say nothing about other sentences or other models.

Three sentences appear below.

- The paper's sentence: *When Mary and John went to the store, John gave a book to*
- The new sentence: *Yesterday Mary met John at the store, and later John handed the book to*
- The third sentence: *After Mary and John left the store, John decided to pass the book to*

Every patch in W21 to W24 changes the last token only, the *to*. From W23 on, a prompt's **donor** is the same prompt with the other name repeated, so the donor's right answer is the prompt's wrong one.

## W21 · A real circuit inside a familiar behavior

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Damage a prompt by repeating the wrong name. *Yesterday Mary met John at the store, and later **Mary** handed the book to* now favors *John*. Four heads, 7.3, 7.9, 8.6 and 8.10, are known to tell later heads which name to avoid. We'll copy their outputs from a donor prompt into the damaged one and see how far the margin returns toward *Mary*. The four heads come from [the published circuit](https://arxiv.org/abs/2211.00593). The bonus of [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md) asks a similar question on the paper's sentence. Here the sentence is new, and the two names are separated.

What does the donor have to share with the undamaged prompt? There are three things it could keep: the repeated name (John), the other name (Mary), and the **slot**, meaning whether the first or the second name is repeated.

| Donor | Repeated name | Other name | Slot | In the figure |
|:--|:--|:--|:--|:--|
| Mary met John, John handed | same | same | same | both names, right slot |
| Kate met John, John handed | same | new | same | repeated name, right slot |
| Mary met Paul, Paul handed | new | same | same | other name, right slot |
| Kate met Paul, Paul handed | new | new | same | no names, right slot |
| John met Mary, John handed | same | same | other | both names, wrong slot |
| Paul met Kate, Paul handed | new | new | other | no names, wrong slot |

**Your move.** Write `patch_heads(output, donor, heads)`. Both tensors have shape `[prompt, head, 64]`. Return a copy of `output` with the listed heads taken from the donor, and leave both inputs unchanged.

**Make a prediction first:** which donor moves the margin further, the one with both names in the wrong slot or the one with two new names in the right slot?

<details><summary>Hint</summary>

You can index the head dimension with a list. Clone before you assign.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W21
```

<details><summary>Help - how should I interpret this?</summary>

![Average rescue for each donor](figures/W21.png)

The slot wins. Two new names in the right slot move the margin by +2.49 logits. Both original names in the wrong slot give +1.33. The full donor gives +3.34 of the 3.77 logits lost to the damage. Of the 95 prompts that favored the wrong name, it turns 89 around. That compares the two names only. Among all words, the right name is GPT-2's first choice on 62 of the 96 undamaged prompts, on none of the damaged ones and on 50 after the full patch. Most of these repeat the second name: 43 of the 62 and 33 of the 50.

The names matter too, but mostly the repeated one. Replace the repeated name and the rescue falls to +2.41. Replace the other name instead and it is +3.43, no lower than before. These heads seem to say *avoid John, avoid the second name*, and little about Mary. One caution: you can't move the slot and keep the repeated name without also swapping the order of the names, so "slot" here covers both. It isn't about distance, though. In another separate run we took the two donors without shared names from a longer sentence, *at the very old store*, which puts two more words between the names and the repeat. The right slot still gave +2.51 and the wrong slot +0.63.

The donor that shares nothing still gives +0.66, so it isn't a neutral control. It does share one thing with the *damaged* prompt: both repeat their first name. So it swaps *avoid Mary* for *avoid Paul* and keeps *avoid the first name*. Heads that say nothing do better. Set the four to their average over many other prompts and the rescue is +1.51. Both right names in the wrong slot help less than silence. That gap is small, 0.18 logits, but it holds when you compare the two prompt by prompt. A separate run gave it an interval of 0.08 to 0.27.

Two controls behave as they should. Patching a prompt into itself changes nothing. The full donor patched into 40 other sets of four heads in the same layers gives +0.09 on average and +0.43 at most.

The four heads can restore the preference between the two names here. Many other sets of heads were never tried, so this doesn't show that the circuit is the only one. [8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md) builds this kind of patch from scratch.

</details>

**Break it.** This version ignores `heads` and copies the whole layer. The notebook has it ready to run. The rescue looks fine on its own, so which row of the figure gives it away?

<details><summary>Help - what should I see?</summary>

The full donor still rescues +3.18, and so does every one of the 40 control sets. If the choice of heads makes no difference, the experiment says nothing about those heads.

</details>

## W22 · How many edges do we need?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

To find a small circuit, start with every candidate and remove them one at a time. If the model keeps at least 80% of its margin, the part stays out. We prune whole heads because that's cheap enough to repeat 40 times. Our 17 candidates come from the published circuit, and a removed head outputs its average over other prompts with the same sentence instead of its usual value. The other 127 heads and all the MLPs stay in place, so "circuit" here means which of the 17 you keep.

We remove whole heads, which is coarser than removing edges. Every run uses the same prompts, threshold and candidates. Only the order of visits changes. The experiment repeats your pass until nothing more comes out, so in the end no single head can be spared.

**Your move.** Write `greedy_prune(order, score, threshold)` for one pass. Visit the heads in order. Remove a head for good when the score of what remains, without it, is at least the threshold. Return the kept heads, sorted.

**Make a prediction first:** 40 orders all end with a circuit that passes the 80% test. How many different circuits do you get?

<details><summary>Hint</summary>

Score each proposal against the heads that are still there, not against the full list. Two heads can each be removable alone and impossible to remove together.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W22
```

<details><summary>Help - how should I interpret this?</summary>

![Heads kept by each pruning order](figures/W22.png)

You get 19 different circuits, with four to nine heads each. No head is in all of them. Head 8.10 comes closest, in 39 of the 40 runs. F1 measures how much two sets overlap, from 0 for no shared head to 1 for identical. Two of these circuits have an F1 of 0.55 on average, although both passed the same test.

They don't stay equal. Give the paper's sentence fresh pairs of names, places and objects, and they keep from 74% to 110% of the margin. Hold those fixed, change only the wording, and the range widens: from 58% to 143%. Four of the 19 now miss the 80% they were pruned to keep. On the third sentence 17 of the 19 miss it, and they keep from 55% to 90%.

Could you have seen that coming? Not from the paper's sentence: across the 19 circuits, scores there (with the fresh names) and scores on the new sentence correlate at −0.04. The scores used for pruning do no better, at −0.13. With only 19 circuits that share many heads, both numbers describe these circuits and nothing more. Yet the new scores aren't noise. Repeat the new sentence with other names, places and objects, and the correlation is 0.97. How well a circuit does depends on the sentence, and among circuits that all passed the test, the score on the pruning sentence didn't tell us which ones would do well. Pruning may be part of the reason. It keeps circuits that score alike on that sentence, so small differences between them mean little: the scores used for pruning and the scores with fresh names correlate at only 0.41.

How much is one head worth? Put each head into all 19 circuits, take it out of all 19, and average the difference. Here are five heads, in points of margin kept. The first three columns share their names, places and objects.

| Head | Paper's sentence | New sentence | Third sentence | New sentence, other names |
|:--|--:|--:|--:|--:|
| 9.9 | +52 | +30 | +30 | +28 |
| 8.10 | +46 | +44 | +30 | +40 |
| 8.6 | +32 | +5 | +26 | +4 |
| 7.9 | +25 | +29 | +22 | +27 |
| 7.3 | +17 | +44 | +14 | +41 |

Head 9.9 is worth more than any other on the paper's sentence, yet 11 of the 40 runs dropped it. A pruned circuit tells you what was enough, not what matters. Some heads hurt. Head 10.7 is known to push against the right name and costs 15 points on the paper's sentence, which is how a circuit can score above 100%.

**Luck, or the sentence?** Head 7.3 jumps from +17 to +44 on the new sentence. We noticed it after looking at all 17 heads, and the largest of many effects often shrinks when you measure it again. The last column is that second measurement, and the jump is still there. The third sentence is a different test, and there 7.3 is back at +14. So the effect is real, and it depends on the wording. Fresh names in the same sentence can't show you that.

One choice is hidden in these scores. A removed head outputs its average *on the sentence being tested*, so only the set of heads carries over. Freeze the averages at the paper's sentence instead and the picture stays the same: on the new sentence 7.3 is worth +41 and 8.6 only +1.

Keep 8.6 in mind for W24.

[8.4](../../../chapter8_automated_circuits/instructions/pages/04_[8.4]_ACDC_and_Circuit_Metrics.md) prunes edges instead of heads and leaves the visiting order as an open question.

</details>

**Break it.** This version scores each removal against the full set of heads, then removes every head that passed. How many heads survive, and does the result still pass the 80% test?

<details><summary>Help - what should I see?</summary>

Only 8.6 and 8.10 survive, and they keep 15% of the margin. The other 15 heads can each go alone, because the rest cover for them. Together they can't.

</details>

## W23 · Can an explanation invent a route?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Swap a layer's entire output for the donor's and almost nothing happens. Could a patch along *one direction* in that same layer still flip answers?

An MLP layer has 3,072 activations and writes only 768 numbers. A direction is **silent** when moving along it changes none of the 768. There is room for at least 2,304 independent silent directions, and some of them still differ between a prompt and its donor. Now take an **active** direction, one that moves the margin but that the donor barely changes. Average the two. A patch along the mixture reads the donor's difference from the silent half and writes part of it into the active half.

A toy with two activations shows the trick. The output is $y=b$, so $a$ is silent. The prompt has $(a,b)=(0,0)$ and the donor has $(4,0)$. Swapping everything leaves $y=0$. Patching along $(1,1)/\sqrt2$ gives $(2,2)$, so $y=2$. The model never had a route from $a$ to $y$. The patch built one.

**Your move.** Write `mixed_direction(difference, gradient, output_matrix)`. `difference` is the donor's MLP 8 activations minus the prompt's, averaged over prompts, with the sign flipped where the first name repeats. `gradient` is the direction in which the activations lower the margin fastest, averaged with the same sign flip. The flips let one direction serve prompts that repeat the first name and prompts that repeat the second. Both have 3,072 entries, and `output_matrix` is `[3072, 768]`. Return a dictionary of unit vectors.

- `silent` is the part of `difference` that writes nothing, so `silent @ output_matrix` is zero.
- `active` is `gradient`, rescaled.
- `mixed` is their sum, divided by $\sqrt2$. That gives length 1, because `gradient` can only point where the layer writes something and is therefore orthogonal to `silent`.

Patching along a unit direction $d$ moves only that coordinate to the donor's value: $h + ((h_\text{donor}-h)\cdot d)\,d$.

**Make a prediction first:** in MLP 8, the whole-layer swap moves the margin by +0.20, the silent patch by 0.00 and the active patch by +0.18. A donor that truly controlled the answer would push it *down*. What will the mixed patch do?

<details><summary>Hint</summary>

`torch.linalg.qr(output_matrix)` gives an orthonormal basis for the matrix's columns. Subtract the part of `difference` inside that basis. What remains is orthogonal to every column.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W23
```

<details><summary>Help - how should I interpret this?</summary>

![Effect of each patch in MLP 8](figures/W23.png)

The mixed patch moves the margin by −1.32 logits, out of 2.57. That is almost seven times as far as the whole layer, in the opposite direction. It turns the choice between the two names from right to wrong on 13 of 96 prompts. The whole layer does that on none. On a new sentence the effect is smaller, −0.32 out of 1.69, and it turns 2 of 91 prompts. GPT-2 got the other five wrong before we touched them. The effect isn't limited to one slot. In a separate run on the paper's sentence it was −1.54 where the first name repeats and −1.10 where the second does.

The silent half does carry the slot. Compare any prompt with its donor and it always tells you which of the two repeats the second name, on both sentences. But information can be present without being used. So two people could read the orange bar differently.

- *"GPT-2 uses this signal to pick a name."*
- *"The patch wired a detector to an output."*

The controls favor the second reading here. The silent half writes nothing, so an unedited GPT-2 can't use what it carries, and neither half moves the answer down on its own. On average the mixed patch also pushes the active direction by 7.3 of its natural standard deviations. On all 96 prompts it ends outside the range of every unpatched prompt we ran. On the new sentence that happens for 76% of them.

Holding the mixed direction at its average doesn't settle the argument. That moves the margin too, by −0.68, because it uses the same wiring.

We built this direction on purpose, so it proves that such directions exist and says nothing about how often a search finds one. [Makelov et al.](https://arxiv.org/abs/2311.17030) describe the problem and [Wu et al.](https://arxiv.org/abs/2401.12631) argue that it also flags explanations we'd want to keep. Read both, then decide what [11.3](../../../chapter11_representation_geometry/instructions/pages/03_[11.3]_Causal_Abstraction_and_Distributed_Alignment_Search.md) should report beside an interchange score.

</details>

**Break it.** This version uses the raw `difference` as the silent half, without the projection. Which control stops being zero, and could you still tell the two readings apart?

<details><summary>Help - what should I see?</summary>

The mixed patch looks similar, −1.51. The "silent" patch now moves the margin by +0.16, so it isn't silent. You could no longer say that half of the direction has no route to the output, and that fact did most of the work in ruling out the first reading.

</details>

## W24 · From approximation to original model

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Head 9.9 copies a name to the answer. Its query decides which name, and the four heads from W21 are thought to steer that query. An **edge** test (path patching in [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md)) changes one input only. If $x$ is what 9.9's query reads, we use

$$x + (\text{donor's output of head } h) - (\text{this prompt's output of head } h)$$

and keep every other path as it was. The added difference is the edge's **change**.

Running the edited model once per edge is slow in a large network. A **gradient forecast** (attribution patching) needs one backward pass for all of them: multiply each change by the margin's slope at the unedited prompt.

Another shortcut keeps all attention patterns fixed. It has to report exactly zero for every edge here, because a query can act only through the attention pattern. We plot it as a reminder that a zero can describe the tool and not the model.

**Your move.** Write `edge_forecast(margin, changes)`. `margin` maps a `[prompt, 768]` shift of the query input to one margin per prompt. `changes` has shape `[edge, prompt, 768]`. Return the forecasts as `[edge, prompt]`. Evaluate `margin` once, at zero.

**Make a prediction first:** on the paper's sentence, 8.6 has the strongest edge of the 24 heads in layers 7 and 8, −0.46. (In a separate run, no earlier head went beyond −0.03.) Keep the names, places and objects, and switch to the new sentence. How much of that edge is left: most of it, about half, or almost none?

<details><summary>Hint</summary>

Differentiate `margin(start).sum()` at `start = 0`. Prompts don't affect each other, so the gradient of the sum holds every prompt's own slope.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W24
```

<details><summary>Help - how should I interpret this?</summary>

![Forecast and original model on three sentences](figures/W24.png)

Almost none. On the new sentence the edge falls from −0.46 to −0.03. (Where you see no blue dot, it sits under the orange one.) On the third sentence over a third is left, −0.17, and 8.6 is the strongest of the 24 again. Test only the first and the third and you'd call 8.6 the main edge without a second thought.

W22 saw the same dip in a different way, by removing whole heads on other prompts. There, 8.6 was worth +32 points on the paper's sentence, +5 on the new one and +26 on the third. The four heads *together* still rescued the new sentence in W21, where their outputs could reach every later layer. Into 9.9's query alone they weaken too, from −1.36 to −0.42. Did other heads take over? In a separate run we took the query's whole input from the donor. That moved the margin by −1.30 on the paper's sentence and by −0.52 on the new one. So this query matters less there altogether, and the four heads still deliver about 80% of its effect.

The forecast ranks the four heads correctly on all three sentences. For the four together it says −0.94, −0.44 and −0.38, and the original model gives −1.36, −0.42 and −0.53. It misses almost a third of the effect on the paper's sentence and swaps the order of the other two, so check the edges you care about. A faithful forecast still describes only the prompts you gave it.

A head we hadn't planned to look at, 8.3, passes 8.6 on the new sentence (−0.06). We noticed that after seeing the results, so we drew three more sets of name pairs. It passed 8.6 every time, by 0.02 to 0.03 logits. That is real, and too small to matter much.

[8.7](../../../chapter8_automated_circuits/instructions/pages/07_[8.7]_Circuit_Tracing_with_Attribution_Graphs.md) uses frozen attention for whole graphs. Before trusting a missing edge there, ask whether the method could have shown it.

</details>

**Break it.** This version returns `margin(change) - margin(0)` for each edge instead of a forecast. Every error becomes zero. What did you lose?

<details><summary>Help - what should I see?</summary>

Blue and orange coincide everywhere. You ran the edited model once per edge, which is the cost the forecast was meant to avoid, and the comparison now checks the model against itself.

</details>

## W25 · Should we change the weights here?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

We want GPT-2 to finish *The Louvre is located in the city of* with *Rome*. We'll do it in three ways, each scaled to give the same margin, +3.00, on this one prompt.

- **Patch.** Add a vector to MLP 5's output at the word *Louvre*, in every prompt that has it.
- **Plain edit.** Change the MLP's output matrix so that the Louvre's activations now write that vector. Choose the smallest change that does it.
- **Careful edit.** The same, but "smallest" now means disturbing ordinary text as little as possible.

For an activation vector $k$ (the key) and a vector $v$ to write, both edits are $\Delta = u v^\top / (u^\top k)$. The plain edit reads with $u=k$. The careful edit uses $u=C^{-1}k$, where $C$ is the average of $xx^\top$ over the activations $x$ of ordinary text. We use the first pages of this course's chapter 0. If many texts share a direction, $C^{-1}$ turns it down.

**Your move.** Write `rank_one_edit(key, value, second_moment=None)` and return $\Delta$ with shape `[input, output]`.

**Make a prediction first:** measured as a plain weight change, one edit is more than twice as large as the other. Is the larger one also the one that disturbs other prompts more?

<details><summary>Hint</summary>

`torch.linalg.solve(C, k)` gives $C^{-1}k$ without forming an inverse. Check that `key @ change` returns `value`.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W25
```

<details><summary>Help - how should I interpret this?</summary>

![Shift on the edited prompt and on six groups of others](figures/W25.png)

All three move the target prompt from −5.08 to +3.00. The careful edit is the larger change (norm 2.95 against 1.27) and disturbs other prompts less. For other landmarks in Paris, the plain edit changes the next-word distribution by 0.28 nats on average (KL divergence) and the careful one by 0.05. Size in weight space is a poor guide to side effects. To make $C$ invertible we add a small multiple of the identity, and that choice sets the size. Ten times less gives norm 3.39, a hundred times more gives 1.95. For the other landmarks in Paris that hardly matters: 0.05 nats every time.

What does that look like in words? This table shows the most likely next word, with the rank of *Paris* in brackets.

| Prompt | Untouched | Plain edit | Careful edit |
|:--|:--|:--|:--|
| The Louvre is located in the city of | Paris (1) | Rome (36) | Rome (34) |
| The Eiffel Tower is located in the city of | Paris (1) | E (7) | Paris (1) |
| The Sorbonne is located in the city of | Paris (1) | L (32) | Paris (1) |
| Notre Dame is located in the city of | Indianapolis (148) | Indianapolis (271) | Indianapolis (173) |
| The Statue of Liberty is located in the city of | New (85) | Rome (336) | Rome (186) |

The plain edit broke two facts nobody asked it to touch, and both edits moved the Statue of Liberty to Rome. *Rome* was already GPT-2's second guess there, and none of the other seven places elsewhere switched to it. "Careful" is not "safe".

The patch depends on the word *Louvre*. It carries over to rewordings that use the name, +4.6 to +9.8, and it can't touch a prompt without it. That zero is guaranteed and proves nothing. Where it does fire, it isn't harmless. *The Louvre was built in the year* used to continue with 17. Under the patch and under both edits it continues with 12.

Several of our own probes turned out to be useless. GPT-2 didn't place Notre Dame in Paris to begin with, so that prompt can't show whether a fact survived. The same goes for the Kremlin, which it puts in Sochi. GPT-2 also doesn't answer *Paris* for any of our three descriptions of the Louvre, so we can't test whether an edit reaches them. Look at the untouched model's answers before you trust a locality score.

This is one fact in one layer. [9.6](../../../chapter9_alignment_interpretability/instructions/pages/06_[9.6]_Model_Editing_with_ROME_and_MEMIT.md) builds the full method, and [Hase et al.](https://arxiv.org/abs/2301.04213) ask whether finding a fact tells you where to edit it.

</details>

**Break it.** This version skips the division by $u^\top k$. The experiment searches for a scale that reaches +3.00, so it looks as if the mistake should cancel. Does it?

<details><summary>Help - what should I see?</summary>

The careful edit survives. The plain edit also reaches +3.00, with a weight change of norm 60 instead of 1.27, and the model is wrecked. After *The Louvre is located in the city of* the most likely word is now *the*, and *Rome* ranks 4,139th. More than one scale hits the target, and the search landed on a destructive one. The margin compares two words and never noticed.

</details>
