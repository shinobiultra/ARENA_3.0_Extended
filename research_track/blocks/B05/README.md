# What would distinguish two circuits?

GPT-2 Small reads *Yesterday Mary met John at the store, and later John handed the book to* and prefers *Mary*. Published work names the attention heads behind this choice. That's a **circuit**: a few parts of the network, and a story about what they do. How would you find out that the story is wrong?

In these five weeks you'll move heads, remove them, cut the paths between them and finally edit the weights. Each time you write one function, plug it into an experiment on the real model, and predict the result before you see it.

| Week | What you'll do |
|:--|:--|
| W21 | Patch four heads from another sentence, and find out what they carry |
| W22 | Remove heads until only a circuit is left, in 40 different orders |
| W23 | Steer the model along a direction that you built yourself |
| W24 | Cut one connection between two heads, and measure how much the model needed it |
| W25 | Change what GPT-2 knows by editing its weights, and look for the side effects |

You need activation patching and attention heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) and [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md), which introduces this circuit.

Work in the [exercises notebook](Causal-Mechanisms_exercises.ipynb) and compare with the [worked notebook](Causal-Mechanisms_solutions.ipynb). Start Jupyter inside the full course checkout with PyTorch, Transformers and Matplotlib installed. W25 also reads the first four Chapter 0 pages. Everything runs on a CPU. With four threads on a busy laptop, an experiment took us between 30 seconds and two minutes. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Each week has two exercises. The first leads you to a result. In the second you build the comparison that could break it, and often you ask a second model, because a circuit in GPT-2 may be a circuit in GPT-2 only.

| Model | Blocks | Numbers per state |
|:--|--:|--:|
| GPT-2 Small (2019) | 12 | 768 |
| SmolLM2-135M (2024) | 30 | 576 |
| Qwen2.5-0.5B (2024) | 24 | 896 |

If you don't have SmolLM2, download it once (about 270 MB). Most second exercises need it:

```bash
hf download HuggingFaceTB/SmolLM2-135M config.json generation_config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
```

Qwen2.5 only appears in longer runs that aren't in the notebooks. If it's missing, they print the download command.

Most results are average shifts in a **margin**, the logit of one answer minus the logit of its rival. A margin can move a lot without changing the answer, so we also count answers where that matters. Intervals are 95% bootstrap intervals over prompts. Unless a week says otherwise, they cover new names and objects in the same sentence, not new sentences and not other models.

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
> You should spend up to 15 minutes on this exercise.
> ```

Damage a prompt by repeating the wrong name. *Yesterday Mary met John at the store, and later **Mary** handed the book to* now favors *John*. Four heads, 7.3, 7.9, 8.6 and 8.10, belong to [the published circuit](https://arxiv.org/abs/2211.00593) for this task. We'll copy their outputs from a donor prompt into the damaged one and see how far the margin returns toward *Mary*. The bonus of [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md) asks a similar question on the paper's sentence.

What does the donor have to share with the undamaged prompt? It could keep three things: the repeated name (John), the other name (Mary), and the **slot**, the place where the repeated name stood before.

| Donor | What it shares |
|:--|:--|
| Mary met John, John handed | both names, right slot |
| Kate met John, John handed | repeated name, right slot |
| Mary met Paul, Paul handed | other name, right slot |
| Kate met Paul, Paul handed | no names, right slot |
| John met Mary, John handed | both names, wrong slot |
| Paul met Kate, Paul handed | no names, wrong slot |

One more row, "their own average", sets the four heads to their average over many other prompts.

**Your move.** Write `patch_heads(output, donor, heads)`. Both tensors have shape `[prompt, head, 64]`. Return a copy of `output` with the listed heads taken from the donor, and leave both inputs unchanged.

**Make a prediction first:** which donor moves the margin further, the one with both names in the wrong slot or the one with two new names in the right slot?

<details><summary>Hint</summary>

You can index the head dimension with a list. Clone before you assign.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W21
```

**Look at the result.** Two donors share no name with the prompt. What can these heads still take from them?

<details><summary>Answer</summary>

![Average rescue for each donor](figures/W21.png)

The slot wins. Two new names in the right slot move the margin by +2.49 logits. Both original names in the wrong slot give +1.33. The full donor gives +3.34 of the 3.77 logits lost to the damage. Of the 95 prompts that favored the wrong name, it turns 89 around.

The names matter too, but mostly the repeated one. Replace it and the rescue falls to +2.41. Replace the other name instead and it stays at +3.43.

The donor that shares nothing still gives +0.66, but it isn't a neutral control: it points at the wrong place. With their own average, the rescue is +1.51.

The full donor patched into 40 other sets of four heads in the same layers gives +0.09 on average and +0.43 at most.

[8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md) builds this kind of patch from scratch.

</details>

**Break it.** This version ignores `heads` and copies the whole layer. The notebook has it ready to run. The rescue looks fine on its own, so which row of the figure gives it away?

<details><summary>Help - what should I see?</summary>

The full donor still rescues +3.18, and so does every one of the 40 control sets. If the choice of heads makes no difference, the experiment says nothing about those heads.

</details>

### Second exercise · What is a "place" to these heads?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

A donor in the right slot helps, even with two new names. But "the second name" can mean two things. It is second in **order**, and it is always the same **token**, say token 6. You need donors in which the two disagree. Three sentences of equal length make that possible:

| | First name | Second name |
|:--|:--|:--|
| `frames[2]`: *Today Tom met Kate at the very old store, and later …* | token 2 | token 4 |
| `frames[4]`: *Late yesterday evening Tom met Kate at the store, and later …* | token 4 | token 6 |
| `frames[6]`: *Late on a cold evening Tom met Kate there, and later …* | token 6 | token 8 |

**Your move.** Write `crossed_donors(item, new_names, frames)`. The undamaged prompt `item` is always written in `frames[4]`, so its repeated name is token 4 or token 6. Return a dictionary with four donor texts: `"order and token"`, `"order only"`, `"token only"` and `"neither"`. The key says what the donor's repeated name has in common with the prompt's. You decide which name each donor repeats, and in which sentence. Only repeat names at token 4 or 6, the two that the prompts use.

`gpt2.Item(names, slot, place, thing).text(frame)` writes a text. `slot` is 0 when the first name repeats and 1 when the second does. The prompt has `item.slot`, `item.place` and `item.thing`.

**Make a prediction first:** which donor brings back more of the margin, "order only" or "token only"? We also run SmolLM2, whose heads only see how far apart two tokens are, not their numbers. Will it agree with GPT-2?

<details><summary>Hint</summary>

The key of a frame is the token of its *first* name. Which frame puts the *second* name on token 4?

</details>

```bash
python -m research_track.blocks.B05.w21b
```

**Look at the result.** Which of the two meanings is left?

<details><summary>Answer</summary>

![Rescue by the four crossed donors](figures/W21b.png)

The order, in both models. In GPT-2, the right order on the wrong token brings back +2.30 logits. The wrong order on the right token gives +0.79, hardly more than the +0.72 of "neither". Over all four donors, the right order adds +1.63 (95% interval 1.37 to 1.89) and the right token only +0.12. Not every head cares: 10.7 and 11.10 push against the right name, and copying them costs about 2.4 logits with any of the four donors.

</details>

**One more sentence.** *It was Tom that Kate met* names the two people in the same order. **Predict again:** against a donor with the wrong order, will the right order win, lose or tie? Paste this into a new cell, then try a sentence of your own.

```python
w21b.try_sentence("It was{first} that{second} met at the {place}, and later{repeat} handed the {thing} to")
```

<details><summary>Answer</summary>

In GPT-2 it loses, by 0.72 logits. If the prompts use this sentence, too, the two donors tie:

![How far the right order is ahead for three donor sentences, in three models](figures/W21_models.png)

Is it because the second name is now the subject? In *Today Tom's friend Kate waited* it is, too, and the right order is 0.96 ahead. In the other two models the right order always stays ahead, but by less. So "order" isn't a rule for these heads, and we don't know why this sentence turns GPT-2 around.

</details>

**Which heads, in the other models?** We searched for four, always adding the one that helped the full donor most. In GPT-2 this finds the published four. Percentages are shares of the lost margin.

<details><summary>Three models side by side</summary>

| | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|:--|:--|:--|
| Heads | 7.3, 7.9, 8.6, 8.10 | 18.2, 19.2, 19.5, 20.0 | 14.0, 14.3, 15.7, 15.10 |
| Full donor brings back | 89% | 34% | 55% |
| Best of equally many random sets | 53% | 29% | 22% |
| No names, right slot | 64% | 33% | 54% |
| Donor's name read off the heads | 48 of 48 | 48 of 48 | 48 of 48 |

Each best random set contains two of our four, so it isn't a chance level.

In SmolLM2 and Qwen2.5, new names in the donor hardly change the rescue. Yet the name is there: from the outputs of the four heads we could always tell which of 12 names the donor repeats. Chance gives 4 of 48. A head can hold what a test doesn't show it using.

This table and the last figure come from a run of about 15 minutes that isn't in the notebook: `python -m research_track.blocks.B05.w21_models`.

</details>

## W22 · How many heads do we need?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

To find a small circuit, start with every candidate and remove them one at a time. If the model keeps at least 80% of its margin, the part stays out. We prune whole heads because that's cheap enough to repeat 40 times. Our 17 candidates come from the published circuit, and a removed head outputs its average over other prompts with the same sentence instead of its usual value. The other 127 heads and all the MLPs stay in place, so "circuit" here means which of the 17 you keep.

Every run uses the same prompts, threshold and candidates. Only the order of visits changes. The experiment repeats your pass until nothing more comes out, so in the end no single head can be spared.

**Your move.** Write `greedy_prune(order, score, threshold)` for one pass. Visit the heads in order. Remove a head for good when the score of what remains, without it, is at least the threshold. Return the kept heads, sorted.

**Make a prediction first:** 40 orders all end with a circuit that passes the 80% test. How many different circuits do you get? And how many of them also pass in the new sentence?

<details><summary>Hint</summary>

When you visit the fifth head, some heads may already be gone. Which set of heads should you score? What would you be assuming if you always scored against the full list?

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W22
```

**Look at the result.** Every column passed the same test. Which circuit would you publish, and what would you measure to decide?

<details><summary>Answer</summary>

![Heads kept by each pruning order, and the margin they keep in two sentences](figures/W22.png)

You get 19 different circuits, with four to nine heads each, and no head is in all of them. They don't stay equal. With fresh names, places and objects in the paper's sentence, they keep 76% to 102% of the margin. In the new sentence it's 58% to 139%, and 15 of the 19 still pass. In the third sentence, 1 does.

Even the 15 are too many. Look at the two colors: in half of the prompts the first name repeats, in the other half the second. In the new sentence, all 19 circuits pass in the first half, and only 9 in the second. One of them keeps 101% overall, which looks perfect. It's 172% in one half and 69% in the other. **An average can hide two failures.**

Where do they come from? In the new sentence, GPT-2 leans toward the name that comes first. Its margin is 2.90 when that name is right and 1.30 when it's wrong. The circuits lose most of this lean.

A head's worth depends on the sentence, too. Put 8.6 into all 19 circuits, take it out again, and average the difference. In the paper's sentence it's +31 points, in the new one +4. Yet 36 of the 40 orders keep it, while 11 lose 9.9, which is worth +48. A pruned circuit tells you what was enough, not what matters. [8.4](../../../chapter8_automated_circuits/instructions/pages/04_[8.4]_ACDC_and_Circuit_Metrics.md) prunes edges instead of heads and leaves the visiting order as an open question.

</details>

**Break it.** This version scores each removal against the full set of heads, then removes every head that passed. How many heads survive, and does the result still pass the 80% test?

<details><summary>Help - what should I see?</summary>

Only 8.6 and 8.10 survive, and they keep 15% of the margin. The other 15 heads can each go alone, because the rest cover for them. Together they can't.

</details>

### Second exercise · Is it the second sentence that helps?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Almost all of these circuits fail in the third sentence. So let's ask for more while we prune: a circuit has to keep 80% in the paper's sentence *and* in the third one. From now on, its score is the share in its **worse half** of the prompts.

Suppose a colleague tries this, finds that the new circuits also do better in sentences nobody pruned with, and concludes: the second sentence did it. But the new circuits are larger, too, and maybe any extra heads would help. Or maybe random orders lose strong heads, and ranking them once, in the paper's sentence alone, would do as well. Four other sentences will decide:

| Name | Sentence |
|:--|:--|
| new | the new sentence, as above |
| work | *Then Mary and John were working at the store, and John decided to give the book to* |
| saw | *The store was quiet when Mary saw John, so John showed the book to* |
| call | *Last week Mary called John from the store, and then John offered the book to* |

**Your move.** Write `compare_second_wording(orders, prune, paper, second, sample)`. Each of the `orders` lists all 17 heads. Return a dictionary with four lists, each with one circuit per order:

| Key | The circuit |
|:--|:--|
| `"one wording"` | pruned to keep at least 0.8 in the paper's sentence |
| `"both wordings"` | pruned to keep at least 0.8 in the paper's sentence and in the second one |
| `"random heads"` | your control for size. Start from "one wording" and add heads with `sample`, so that "both wordings" can't win just by being larger |
| `"single removal"` | not pruned: the heads that cost most in the paper's sentence when you remove one of the 17 alone. Keep as many as "both wordings" has for that order |

`prune(order, score, bar)` is your pass, repeated until nothing more comes out. `paper(kept)` and `second(kept)` return a circuit's score in each sentence. `sample(heads, count)` draws `count` different heads.

**Make a prediction first:** we count how often the circuits keep at least 80% in both halves of the four other sentences. All 17 heads would always pass. In which order will the four recipes finish?

<details><summary>Hint</summary>

`prune` accepts any function that turns a circuit into one number. Which number is at least 0.8 only if both scores are?

</details>

```bash
python -m research_track.blocks.B05.w22b
```

**Look at the result.** A line is one circuit, from its worse half (the dot) to its better half. First count the dots at 80% or more. Which recipe wins?

<details><summary>Answer</summary>

![Margin kept by the circuits of four recipes in four other sentences](figures/W22b.png)

The ranking, and it isn't close:

| Recipe | Heads | At least 80% in both halves |
|:--|--:|--:|
| One wording | 5.2 | 12% |
| Both wordings | 7.9 | 66% |
| Random heads | 7.9 | 34% |
| Single removal | 7.9 | 100% |

It's 34 points ahead of both wordings (95% interval 11 to 66, over orders and prompts).

</details>

**Is more always better?** A circuit should act like the whole model, and some keep more than twice its margin. Count again, but now a circuit fails above 120%, too. That's the gray band. Which recipe wins this time?

<details><summary>Answer</summary>

Both wordings, with 47%. Random heads get 17%, one wording 9%, and the ranking 0%. On average, its circuits are 44 points away from 100%, those of both wordings only 18. Which recipe is better depends on what you want from a circuit.

One reason is that the ranking only keeps heads that help. Head 10.7 pushes against the right name. Removing it alone raises the score, so the ranking drops it. With both wordings, 12 of 16 circuits keep it. The ranking would also drop two heads that do the same job, because removing either one alone costs nothing.

We repeated this with three new sets of prompts and five choices of the second sentence:

![Both counts for five second sentences](figures/W22_models.png)

In all 15 comparisons, the ranking has more circuits above 80%, and both wordings has more between 80% and 120%. But the second sentence has to be a good one: with *work*, it does no better than random heads. And by the average distance from 100%, both wordings is closer in only 8 of the 15.

</details>

**Does every model have many circuits?** We gave SmolLM2 the same task. In both models the 17 candidates are now the heads in the last half of the blocks whose removal changes the margin most.

<details><summary>Two models side by side</summary>

| | GPT-2 | SmolLM2 |
|:--|:--|:--|
| Different circuits from 40 orders | 17 | 4 |
| Pass in both halves, new sentence | 10 of 17 | 4 of 4 |
| Pass in both halves, third sentence | 0 of 17 | 3 of 4 |
| Best single head keeps | 12% | 66% |

SmolLM2 doesn't have many circuits for this task. Head 23.3 alone keeps most of the margin. And here the ranking wins both counts, on average: 100% against 81%, and 73% against 60% with the upper limit.

The last figure and this table come from a run of about 45 minutes that isn't in the notebook: `python -m research_track.blocks.B05.w22_models`.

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

A toy with two activations shows the trick. The output is $y=b$, so $a$ is silent. The prompt has $(a,b)=(0,0)$ and the donor has $(4,0)$. Swapping everything leaves $y=0$. Patching along $(1,1)/\sqrt2$ gives $(2,2)$, so $y=2$. Did the patch find a route from $a$ to $y$, or did it build one?

**Your move.** Write `mixed_direction(difference, gradient, output_matrix)`. `difference` is the donor's MLP 8 activations minus the prompt's, averaged over prompts, with the sign flipped where the first name repeats. `gradient` is the direction in which the activations lower the margin fastest, averaged with the same sign flip. The flips let one direction serve prompts that repeat the first name and prompts that repeat the second. Both have 3,072 entries, and `output_matrix` is `[3072, 768]`. Return a dictionary of unit vectors.

- `silent` is the part of `difference` that writes nothing, so `silent @ output_matrix` is zero.
- `active` is `gradient`, rescaled.
- `mixed` is their sum, divided by $\sqrt2$. That gives length 1, because `gradient` can only point where the layer writes something and is therefore orthogonal to `silent`.

Patching along a unit direction $d$ moves only that coordinate to the donor's value: $h + ((h_\text{donor}-h)\cdot d)\,d$.

**Make a prediction first:** compare the mixed patch with swapping all of MLP 8. Will it move the margin less, about as much, or much more? And in which direction?

<details><summary>Hint</summary>

`torch.linalg.qr(output_matrix)` gives an orthonormal basis for the matrix's columns. Subtract the part of `difference` inside that basis. What remains is orthogonal to every column.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W23
```

**Look at the result.** The whole layer hardly moves the margin, and one direction inside it moves it a lot. Two people could tell very different stories about that. Which ones?

<details><summary>Answer</summary>

![Effect of each patch in MLP 8](figures/W23.png)

The mixed patch moves the margin by −1.32 logits, out of 2.57. The whole layer moves it by +0.20 and the active half alone by +0.18. So one direction does almost seven times as much as the layer that contains it, the other way around. It turns 13 of 96 prompts from right to wrong, and the whole layer none. On a new sentence the effect is smaller, −0.32 out of 1.69, and it turns 2 of 91 prompts.

The silent half does tell a prompt from its donor. So the orange bar has two readings:

- *"GPT-2 uses this signal to pick a name."*
- *"The patch wired a detector to an output."*

The silent half writes nothing, so an unedited GPT-2 can't use what it carries. That favors the second reading. So does the size of the push: 7.3 natural standard deviations along the active direction on average, outside the range of every unpatched prompt we ran.

But the slot does matter to GPT-2, if not here then in other layers. Would the recipe also "find" something that the model ignores? [Makelov et al.](https://arxiv.org/abs/2311.17030) describe the problem, and [Wu et al.](https://arxiv.org/abs/2401.12631) argue that their criterion also flags explanations we'd want to keep.

</details>

**Break it.** This version uses the raw `difference` as the silent half, without the projection. Which control stops being zero, and could you still tell the two readings apart?

<details><summary>Help - what should I see?</summary>

The mixed patch looks similar, −1.51. The "silent" patch now moves the margin by +0.16, so it isn't silent. You could no longer say that half of the direction has no route to the output, and that fact did most of the work in ruling out the first reading.

</details>

### Second exercise · Does the recipe need a real route?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Somebody defends the recipe: *"I replaced the silent half with a random silent direction, and the patch hardly did anything. So the mixed patch works only because MLP 8 has a real route for the slot."*

Let's run the recipe on something that MLP 8 knows and GPT-2 has no use for. *John gave a book to* and *John gave a ring to* have the same right answer. If the mixed patch does nothing here, the recipe needs something real to find. If it does less than for the slot, size could tell the two apart. If it does as much or more, a large effect says nothing about a route.

**Your move.** Write `test_recipe(building, testing, objects, run, mixed_direction)`. Make pairs of a prompt and a donor that have the same right answer, one with each of the two `objects`. You decide which prompts get which object. Give the recipe as good a chance as it had with the slot, and remember its sign flips. Build the direction on the `building` items. Then return three shifts of the margin for each of the `testing` items:

- `"whole prompt"`: GPT-2 reads the donor instead of the prompt. This says how much the object really matters.
- `"mixed patch"`: you patch MLP 8 along the mixed direction.
- `"forecast"`: what you'd get if all the patch does is hand half of the silent difference to the active direction. The prompt's slope says what a step along that direction is worth.

`run(prompts, donors)` returns `difference`, `gradient` and `output_matrix` for your `mixed_direction`, with the sign flips done. It also returns `margin`, `donor_margin`, `state`, `donor_state` and `slope`, one row per prompt, and the function `patched(new_state)`, which gives you the new margins.

**Make a prediction first:** will the mixed patch do more for the slot or for the object?

<details><summary>Hint</summary>

`gpt2.Item(item.names, item.slot, item.place, thing)` is the same item with another object. `item.slot` is 0 where the first name repeats and 1 where the second does.

For the forecast, write the patch out for one prompt. The mixed direction reads the silent half with weight $1/\sqrt2$. How much of that ends up on the active half?

</details>

```bash
python -m research_track.blocks.B05.w23b
```

**Look at the result.** Compare what the donor does to the whole model with what the recipe makes of it. Then go back to the random direction. Why did it fail?

<details><summary>Answer</summary>

![What the whole donor prompt does, and what the mixed patch does, for the slot and for objects](figures/W23b.png)

GPT-2 ignores the object. Swap *book* for *ring* in the whole prompt and the margin moves by −0.02 logits (95% interval −0.07 to +0.03). The mixed patch moves it by −2.60, twice as far as for the slot, and turns 41 of 96 right answers wrong. With *key* and *map* it's −3.46 and 78 of 96. So the recipe doesn't need a route. It can build one for anything that MLP 8 tells apart.

The forecast says why. It multiplies how far the silent direction separates donor and prompt by what a step along the active direction is worth. Whether the model uses that information never enters. Still, it comes close to the real patch: −1.37 for the slot and −2.52 for *book* or *ring*.

With the random direction, the patch gives +0.11. But that direction can hardly tell donor from prompt, so it has nothing to hand over, whatever the model does. A fair control gets everything that the recipe gets, except a model that cares.

| Shift of the margin | GPT-2, MLP 8 | SmolLM2, MLP 20 |
|:--|--:|--:|
| Slot, mixed patch | −1.32 | −1.52 |
| *Book* or *ring*, mixed patch | −2.60 | −2.50 |
| *Book* or *ring*, whole prompt | −0.02 | −0.21 |

None of this proves that the slot's route in MLP 8 is invented. It means that this patch can't tell you. When you search for a direction in [11.3](../../../chapter11_representation_geometry/instructions/pages/03_[11.3]_Causal_Abstraction_and_Distributed_Alignment_Search.md), run the same search on something that the model ignores.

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

**Look at the result.** Follow head 8.6 through the three sentences. If you had tested only the first and the third, what would you have said about it?

<details><summary>Answer</summary>

![Forecast and original model on three sentences](figures/W24.png)

Almost nothing is left. On the new sentence the edge falls from −0.46 to −0.03. (Where you see no blue dot, it sits under the orange one.) On the third sentence it is −0.17, and 8.6 is the strongest of the 24 again. Test only the first and the third and you'd call 8.6 the main edge without a second thought.

The forecast ranks the four heads correctly on all three sentences. For the four *together* it says −0.94, −0.44 and −0.38, and the original model gives −1.36, −0.42 and −0.53. It misses almost a third of the effect on the paper's sentence and swaps the order of the other two, so check the edges you care about.

How much does the sentence matter for all the other edges? We measured all 108 edges into 9.9 in eight sentences. Two halves of the prompts agree almost perfectly within one sentence (correlation 0.98), and less across two (0.81 on average, 0.49 at worst).

The four together weaken too, from −1.36 to −0.42. Has 8.6 stopped speaking in the new sentence, or has 9.9 stopped listening? A forecast for one sentence can't say. That's the second exercise.

[8.7](../../../chapter8_automated_circuits/instructions/pages/07_[8.7]_Circuit_Tracing_with_Attribution_Graphs.md) uses frozen attention for whole graphs. Before trusting a missing edge there, ask whether the method could have shown it.

</details>

**Break it.** This version returns `margin(change) - margin(0)` for each edge instead of a forecast. Every error becomes zero. What did you lose?

<details><summary>Help - what should I see?</summary>

Blue and orange coincide everywhere. You ran the edited model once per edge, which is the cost the forecast was meant to avoid, and the comparison now checks the model against itself.

</details>

### Second exercise · Which end of the edge changed?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

*"In the new sentence, 8.6 has stopped speaking,"* somebody concludes. But an edge has two ends, and we changed the sentence for both of them at once. Maybe 8.6 writes something weaker, or something else. Maybe it writes the same as before, and 9.9's query makes less of it. Or maybe the two only work as a pair, within one sentence.

You can separate these, because the edge's change is just a vector. Take it from one sentence and give it to the reader in another.

**Your move.** Write `cross_edge(items, sentences, write, margin)`. The change should hold what the sender says about the repeated name in the *sending* sentence, and nothing else that depends on the sentence. You decide how to get it. The reader receives it in the *receiving* sentence, in the unedited prompt. Return a dictionary with one entry for each pair of sentences. The key is `(sending, receiving)`, and the value is the shift of the margin for each prompt.

- `write(sentence, items)` returns what the sender writes at the last word, `[prompt, width]`.
- `margin(sentence, items, change)` returns the margins after `change` was added to what the reader's query reads.
- `gpt2.repeat_other_name(item)` turns an item into its donor.

**Make a prediction first:** two of the four cells are the edges from the first exercise, paper to paper and new to new. Which of the other two will be closer to the strong one?

<details><summary>Hint</summary>

Test your idea in your head. If the donor were the prompt itself, the sender would have nothing new to say, and all four cells should be 0. A change of zeros gives you the margin of the unedited prompt.

</details>

```bash
python -m research_track.blocks.B05.w24b
```

**Look at the result.** Which end lost more? Then write a sentence that brings the edge back. Start from the new one, change as little as you can, and paste this into a new cell:

```python
w24b.try_sentence("Yesterday{first} met{second} at the {place}, and later{repeat} handed the {thing} to")
```

<details><summary>Answer</summary>

![One edge with its two ends in different sentences](figures/W24b.png)

Mostly the sender. Give 9.9 in the new sentence the change from the paper's sentence, and much of the edge is back: −0.20 instead of −0.03. The other way around, almost nothing is left: −0.05 instead of −0.46. The reader changed as well, but less.

Did you get the opposite? If you subtract what 8.6 writes in the *receiving* prompt, the change also carries everything else that differs between the two sentences. Then new → paper comes out at −0.25 and paper → new at −0.13, and you'd blame the reader.

| Sent from → received in | GPT-2, 8.6 to 9.9 | SmolLM2, 20.0 to 23.7 |
|:--|--:|--:|
| paper → paper | −0.46 | −1.44 |
| paper → new | −0.20 | −1.24 |
| new → paper | −0.05 | −0.61 |
| new → new | −0.03 | −0.57 |
| new, stretched → paper | −0.18 | −1.41 |

A search on other prompts picked the two heads in SmolLM2. There, the reader hardly changes. In the last row we stretched the change from the new sentence to the length it has in the paper's. That brings back the whole edge in SmolLM2 and well under half of it in GPT-2. So 20.0 mostly turned down its volume, while 8.6 also says something different.

**Which sentence brings it back?** *Mary and John met* instead of *Mary met John* is enough. We noticed this after three sentences and wrote five more to test it:

![The same edge in eight sentences](figures/W24_models.png)

The edge is stronger where *and* or *or* joins the two names (blue) than where it doesn't (orange), in both models. Eight sentences don't make a rule, and maybe you found an exception. Even GPT-2's start token matters. We put it before the prompts in this run, and the edge in the paper's sentence is −0.88 instead of −0.46.

This figure comes from a run of about 20 minutes that isn't in the notebook: `python -m research_track.blocks.B05.w24_models`.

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

**Make a prediction first:** the plain edit is the smallest one that works, by construction. Does that also make it the one that disturbs other prompts least?

<details><summary>Hint</summary>

`torch.linalg.solve(C, k)` gives $C^{-1}k$ without forming an inverse. Check that `key @ change` returns `value`.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W25
```

**Look at the result.** Compare the plain and the careful edit on the other landmarks in Paris. How sure would you be that the next fact gives the same picture?

<details><summary>Answer</summary>

![Shift on the edited prompt and on six groups of others](figures/W25.png)

All three move the target prompt from −5.08 to +3.00. The careful edit is the larger change (norm 2.95 against 1.27), and here it disturbs other prompts less. For other landmarks in Paris, the plain edit changes the next-word distribution by 0.28 nats on average (KL divergence) and the careful one by 0.05. (To invert $C$ we add a small multiple of the identity. That sets the size, from 1.95 to 3.39 in our tests, and hardly matters for these landmarks.)

Here is the most likely next word, with the rank of *Paris* in brackets.

| Prompt | Untouched | Plain edit | Careful edit |
|:--|:--|:--|:--|
| The Louvre is located in the city of | Paris (1) | Rome (36) | Rome (34) |
| The Eiffel Tower is located in the city of | Paris (1) | E (7) | Paris (1) |
| The Sorbonne is located in the city of | Paris (1) | L (32) | Paris (1) |
| Notre Dame is located in the city of | Indianapolis (148) | Indianapolis (271) | Indianapolis (173) |
| The Statue of Liberty is located in the city of | New (85) | Rome (336) | Rome (186) |

One fact can show what is *possible*. The smallest change can break more than a larger one, and a careful edit isn't a safe one: both moved the Statue of Liberty to Rome.

One fact can't show that careful edits are safer in general. We have three neighbors, and GPT-2 didn't place one of them, Notre Dame, in Paris to begin with. We also don't know what $C$ has to do with it. For that you need many edits and a better test, which you'll write next.

The patch carries over to rewordings with the word *Louvre*, by +4.6 to +9.8. [Hase et al.](https://arxiv.org/abs/2301.04213) ask whether finding a fact tells you where to edit it.

</details>

**Break it.** This version skips the division by $u^\top k$. The experiment searches for a scale that reaches +3.00, so it looks as if the mistake should cancel. Does it?

<details><summary>Help - what should I see?</summary>

The careful edit survives. The plain edit also reaches +3.00, with a weight change of norm 60 instead of 1.27, and the model is wrecked. After *The Louvre is located in the city of* the most likely word is now *the*, and *Rome* ranks 4,139th. More than one scale hits the target, and the search landed on a destructive one. The margin compares two words and never noticed.

</details>

### Second exercise · Whom does a careful edit protect?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

*"Use the careful edit, it's safer."* Is it? We take 12 countries whose capital GPT-2 knows and give each, one at a time, the capital of another. *The government of Germany meets in its capital,* should now continue with *Warsaw*. Then we ask for other capitals, languages and continents, and for 36 facts that have nothing to do with countries. Three edits reach the same margin, +3:

- **Plain.** The smallest change of the weights.
- **Careful, course text.** $C$ comes from pages of this course, as before.
- **Careful, other countries.** $C$ comes from the same sentence about countries that we don't test.

If smaller is gentler, the plain edit does the least damage. If "careful" means safer, both careful edits beat it. If it depends on what is in $C$, the two careful edits differ.

**Your move.** Write `side_effects(edited, new_answer, facts, before, after)`. `edited` is the fact we changed and `new_answer` its new answer. A fact has a `country` (`None` if it isn't about one), a `question` and the right `answer`. `before` and `after` hold the model's answer to each fact, without and with the edit. Return `(broken, counted)` for each of four groups:

| Group | Question | Country |
|:--|:--|:--|
| `"same question"` | the same | another |
| `"same country"` | another | the same |
| `"neither"` | another | another |
| `"unrelated"` | – | not about a country |

A fact is broken if its answer in `after` is wrong. Count a fact only if this edit could do damage to it. You decide which facts that leaves out. Notre Dame was one of them.

The model's "answer" is the capital that it likes best among all capitals on our list, and the same for languages and continents. The printout also shows what you get with the most likely word of all.

**Make a prediction first:** rank the three edits by size, then by how many other capitals they break. And which one protects the *language* of the country we edit?

<details><summary>Hint</summary>

Go through the facts and ask what "broken" or "intact" would tell you about the edit. For some, even an edit that does nothing would give the same count. Look at `new_answer`, too.

</details>

```bash
python -m research_track.blocks.B05.w25b
```

**Look at the result.** Which edit would you call careful now? And why does nothing help the edited country's own language? Look at how much of the edit is written in each group.

<details><summary>Answer</summary>

![Broken facts in four groups after three kinds of edits](figures/W25b.png)

The largest edit does the least damage. With $C$ from other countries, the change is three times as large as the plain one (6.9 against 2.3), and none of the 264 other capitals breaks. The plain edit breaks 6% of them, and the one with $C$ from course text 3%. So "careful" depends on what you measured $C$ on, and our course text doesn't name a single one of our 60 countries.

None of the three protects the edited country's own language and continent. Each breaks 25% of these answers. (We have only 21 of them, so the 95% interval runs from 4% to 46%.) An edit acts wherever the layer reads something like the edited country's key. At another country, the plain edit writes 82% of what it writes at the edited one, and the largest edit only 16%. In another question about the *same* country, all three write between 66% and 79%. The key says *Germany*, whatever you ask about it.

**What counts as an answer?** Take the most likely word of all, and the plain edit seems to break 55% of what GPT-2 knew about other countries' languages and continents, not 5%. Mostly, a quotation mark took over (70 times), and the right language was still ahead of the other languages. We first counted it that way ourselves.

So far, this is one sentence, one layer and one model. [9.6](../../../chapter9_alignment_interpretability/instructions/pages/06_[9.6]_Model_Editing_with_ROME_and_MEMIT.md) builds the full method and measures its $C$ on WikiText. Which facts would you expect that to protect?

</details>

### Looking back · Which experiment carries which claim?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise. There is no code to write.
> ```

Here are the claims of these five weeks.

1. The four heads of W21 pass on the slot more than the names.
2. A circuit that passes the 80% test isn't the only one, and it can fail in another sentence.
3. A patch along one direction can move the answer through a route that the model doesn't use.
4. The strength of an edge belongs to two heads *and* a sentence.
5. What a careful edit protects depends on the text behind its $C$.

**Your move.** For each claim, write down the one experiment that supports it best, its strongest rival (another explanation for the same numbers), and a run that could tell the two apart. Then find the claims that these three results support:

- The silent patch in W23 moves the margin by 0.00.
- With all attention patterns fixed, every edge in W24 is 0.
- The Louvre patch in W25 changes no prompt without the word *Louvre*.

<details><summary>Answer</summary>

The three results support none of the claims. Their outcome was fixed before we ran them. A silent direction writes nothing, a query can act only through its attention pattern, and a patch at *Louvre* needs a *Louvre*. They test the code, not GPT-2.

For the claims, yours may well be better than ours:

| | Best experiment | Strongest rival | A run that separates them |
|:--|:--|:--|:--|
| 1 | Two new names in the right slot beat both old names in the wrong one | "Slot" is only the token's number | The crossed donors. The number alone does hardly anything, but *It was Tom that Kate met* shows that order isn't the whole story either |
| 2 | 40 orders give 19 circuits, and most fail in the third sentence | Random orders lose strong heads, so it's the recipe and not the sentence | Four recipes in four other sentences. The rival is partly right: a ranking of single heads always passes, though it overshoots |
| 3 | *Book* or *ring* flips answers, though GPT-2 ignores it in the whole prompt | GPT-2 does use the object in MLP 8, and a later layer cancels it | Hold the later layers at their usual output and swap the object in MLP 8. We haven't run this |
| 4 | The edge from 8.6 is −0.46 in one sentence and −0.03 in the other | 8.6 says the same, and only 9.9 listens less | The cross of senders and readers. Most of the change is in the sender |
| 5 | $C$ from other countries protects all other capitals, $C$ from course text doesn't | $C$ from countries is simply better, for every fact | Measure $C$ on *The official language of ... is*. It should then protect languages better than capitals. We haven't run this either |

</details>
