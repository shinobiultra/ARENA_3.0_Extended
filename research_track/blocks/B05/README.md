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

You need activation patching and attention heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) and [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md). 1.4.1 rebuilds this circuit on sentences like the paper's. Here you try to break it: with a new sentence, other pruning orders, a direction that the model can't use, and a second model.

One difference to 1.4.1: we don't put GPT-2's start token before the prompts, so some numbers differ. The edge from head 8.6 to 9.9 (W24) is −0.46 here, and −0.80 with the token.

Work in the [exercises notebook](Causal-Mechanisms_exercises.ipynb) and compare with the [worked notebook](Causal-Mechanisms_solutions.ipynb). W25 also reads the first four pages of Chapter 0, so open the notebook inside your full copy of the course. Everything runs on a CPU. With four threads on a busy laptop, an experiment took us between 30 seconds and two minutes. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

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
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Damage a prompt by repeating the wrong name. *Yesterday Mary met John at the store, and later **Mary** handed the book to* now favors *John*. Four heads, 7.3, 7.9, 8.6 and 8.10, are the S-inhibition heads of [the published circuit](https://arxiv.org/abs/2211.00593). We'll copy their outputs from a donor prompt into the damaged one and see how far the margin returns toward *Mary*.

What does the donor have to share with the undamaged prompt? It could keep three things: the repeated name (John), the other name (Mary), and the **slot**, the place where the repeated name stood before.

| Donor | What it shares |
|:--|:--|
| Mary met John, John handed | both names, right slot |
| Kate met John, John handed | repeated name, right slot |
| Mary met Paul, Paul handed | other name, right slot |
| Kate met Paul, Paul handed | no names, right slot |
| John met Mary, John handed | both names, wrong slot |
| Paul met Kate, Paul handed | no names, wrong slot |

Two more rows use no donor. "Itself" changes nothing, and "their own average" sets the four heads to their average over many other prompts.

**Your move.** Write `patch_heads(output, donor, heads)`. Both tensors have shape `[prompt, head, 64]`. Return a copy of `output` with the listed heads taken from the donor, and leave both inputs unchanged.

**Make a prediction first:** compare the donor that has both names in the wrong slot with no donor at all, the heads' own average. Which brings back more?

<details><summary>Hint</summary>

You can index the head dimension with a list. Clone before you assign.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W21
```

**Look at the result.** Which donors do no better than the average, and what do they have in common?

<details><summary>Answer</summary>

![Average rescue for each donor](figures/W21.png)

Those with the wrong slot. Both right names in the wrong slot (+1.33 logits) do no better than no donor (+1.51). The slot points at the wrong place, and that costs about as much as the names bring. With two new names in the wrong slot, only +0.66 is left. So a donor that shares nothing isn't a neutral control.

In the right slot, even two new names give +2.49. The full donor gives +3.34 of the 3.77 logits lost to the damage. Of the 95 prompts that favored the wrong name, it turns 89 around. Of the two names, mostly the repeated one matters. Replace it and the rescue falls to +2.41. Replace the other one and it stays at +3.43.

</details>

**Break it.** This version ignores `heads` and copies the whole layer. The notebook has it ready to run. The rescue looks fine on its own, so which row of the figure gives it away?

<details><summary>Help - what should I see?</summary>

The last one. The full donor still rescues +3.18, but so do all 40 sets of other heads. If the choice of heads makes no difference, the experiment says nothing about those heads.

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

**Your move.** Write `crossed_donors(item, new_names, frames)`. The undamaged prompt `item` is always written in `frames[4]`, so its repeated name is token 4 or token 6. Return a dictionary with four donor texts: `"order and token"`, `"order only"`, `"token only"` and `"neither"`. The key says what the donor's repeated name has in common with the prompt's. Only repeat names at token 4 or 6, the two that the prompts use.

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

The order, in both models. In GPT-2, the right order on the wrong token brings back +2.30 logits. The wrong order on the right token gives +0.79, hardly more than the +0.72 of "neither". Over all four donors, the right order adds +1.63 (95% interval 1.37 to 1.89) and the right token only +0.12.

</details>

**One more sentence.** *It was Tom that Kate met* names the two people in the same order. **Predict again:** against a donor with the wrong order, will the right order win, lose or tie? Run this. Then swap two words, *It was Tom that met Kate*, and predict that one, too.

```python
w21b.try_sentence("It was{first} that{second} met at the {place}, and later{repeat} handed the {thing} to")
```

<details><summary>Answer</summary>

In GPT-2 it loses, by 0.72 logits. (If the prompts use this sentence, too, it's a tie.) With the two words swapped, it's 0.71 ahead:

![How far the right order is ahead for four donor sentences, in three models](figures/W21_models.png)

So partly it may be who meets whom. But in *Today Tom's friend Kate waited* the second name is the subject, too, and the right order is still 0.96 ahead. "Order" isn't a rule for these heads, and we don't know what is. In the other two models the right order always wins, but by the least with *that Kate met*.

</details>

**Which heads, in the other models?** We searched for four, always adding the one that helped the full donor most. In GPT-2 this finds the published four.

<details><summary>Three models side by side</summary>

| | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|:--|:--|:--|
| Heads | 7.3, 7.9, 8.6, 8.10 | 18.2, 19.2, 19.5, 20.0 | 14.0, 14.3, 15.7, 15.10 |
| Full donor brings back | 89% | 34% | 55% |
| No names, right slot | 64% | 33% | 54% |
| Donor's name read off the heads | 48 of 48 | 48 of 48 | 48 of 48 |

In SmolLM2 and Qwen2.5, new names in the donor hardly change the rescue. Yet the name is there: from the outputs of the four heads we could always tell which of 12 names the donor repeats. Chance gives 4 of 48. A head can hold what a test doesn't show it using.

This table and the last figure come from a run of about 20 minutes that isn't in the notebook: `python -m research_track.blocks.B05.w21_models`.

</details>

## W22 · How many heads do we need?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

To find a small circuit, start with every candidate and remove them one at a time. If the model keeps at least 80% of its margin, the part stays out. Our 17 candidates come from the published circuit, and a removed head outputs its average over other prompts with the same sentence instead of its usual value. The other 127 heads and all the MLPs stay in place, so "circuit" here means which of the 17 you keep.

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

A head's worth depends on the sentence, too. Put 8.6 into all 19 circuits, take it out again, and average the difference. In the paper's sentence it's +31 points, in the new one +4. Yet 36 of the 40 orders keep it, while 11 lose 9.9, which is worth +48. A pruned circuit tells you what was enough, not what matters.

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
| `"random heads"` | your control. It should get everything that "both wordings" gets, except the second sentence. Draw heads with `sample` |
| `"single removal"` | not pruned: the heads that cost most in the paper's sentence when you remove one of the 17 alone. Keep as many as "both wordings" has for that order |

`prune(order, score, bar)` is your pass, repeated until nothing more comes out. `paper(kept)` and `second(kept)` return a circuit's score in each sentence. `sample(heads, count)` draws `count` different heads.

**Make a prediction first:** we test every circuit in the four other sentences. It passes where it keeps at least 80% in both halves. In which order will the four recipes finish?

<details><summary>Hint</summary>

`prune` accepts any function that turns a circuit into one number. Which number is at least 0.8 only if both scores are?

</details>

```bash
python -m research_track.blocks.B05.w22b
```

**Look at the result.** A line is one circuit, from its worse half (the dot) to its better half. Count the dots at 80% or more. Was your colleague right about the second sentence? And which recipe wins?

<details><summary>Answer</summary>

![Margin kept by the circuits of four recipes in four other sentences](figures/W22b.png)

Partly right. With both wordings, the circuits pass 66% of the tests, with one wording only 12%. But random heads of the same number reach 34%, so size explains some of the gain. The rest is uncertain here: 31 points, with a 95% interval from −6 to 53, over orders and prompts. We repeated the comparison 15 times, with new prompts and other second sentences. Both wordings beats random heads in 11 of them, by 7 points on average over all 15.

The winner is the ranking, with 100%. It's 34 points ahead of both wordings (11 to 66).

</details>

**Is more always better?** A circuit should act like the whole model, and some keep more than twice its margin. Count again, but now a circuit fails above 120%, too. That's the gray band. Which recipe wins this time?

<details><summary>Answer</summary>

Both wordings, with 47%. Random heads get 17%, one wording 9%, and the ranking 0%. On average, its circuits are 44 points away from 100%, those of both wordings only 18.

One reason is that the ranking only keeps heads that help. Head 10.7 pushes against the name that's about to come. Removing it alone raises the score, so the ranking drops it. With both wordings, 12 of 16 circuits keep it.

These are the 15 repeats, three new sets of prompts for each of five second sentences:

![Both counts for five second sentences](figures/W22_models.png)

In all 15, the ranking has more circuits above 80%, and both wordings has more between 80% and 120%. But our first set of prompts was an easy one. With the third sentence, both wordings now passes 40% of the tests instead of 66%, and the ranking 78% instead of 100%. The second sentence has to be a good one, too: with *work*, both wordings does no better than random heads. And by the average distance from 100%, it's closer than the ranking in only 8 of the 15.

This run of about 45 minutes isn't in the notebook: `python -m research_track.blocks.B05.w22_models`. It also asks SmolLM2, with candidates chosen the same way for both models. SmolLM2 ends with 4 circuits where GPT-2 ends with 17: head 23.3 alone keeps 66% of the margin.

</details>

## W23 · Can an explanation invent a route?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

An MLP layer has 3,072 activations and writes only 768 numbers. A direction is **silent** when moving along it changes none of the 768. There is room for at least 2,304 independent silent directions, and some of them still differ between a prompt and its donor. Now take an **active** direction, one that moves the margin but that the donor barely changes. Average the two. A patch along the mixture reads the donor's difference from the silent half and writes part of it into the active half.

A toy with two activations shows the trick. The output is $y=b$, so $a$ is silent. The prompt has $(a,b)=(0,0)$ and the donor has $(4,0)$. Swapping everything leaves $y=0$. Patching along $(1,1)/\sqrt2$ gives $(2,2)$, so $y=2$. Did the patch find a route from $a$ to $y$, or did it build one?

**Your move.** Write `mixed_direction(difference, gradient, output_matrix)`. `difference` is the donor's MLP 8 activations minus the prompt's, averaged over prompts, with the sign flipped where the first name repeats. `gradient` is the direction in which the activations lower the margin fastest, averaged with the same sign flip. The flips let one direction serve prompts that repeat the first name and prompts that repeat the second. Both have 3,072 entries, and `output_matrix` is `[3072, 768]`. Return a dictionary of unit vectors.

- `silent` is the part of `difference` that writes nothing, so `silent @ output_matrix` is zero.
- `active` is `gradient`, rescaled.
- `mixed` is their sum, divided by $\sqrt2$.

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

The mixed patch moves the margin by −1.32 logits, out of 2.57. The whole layer moves it by +0.20 and the active half alone by +0.18. So one direction does almost seven times as much as the layer that contains it, the other way around. It turns 13 of 96 prompts from right to wrong, and the whole layer none.

The silent half does tell a prompt from its donor. So the orange bar has two readings:

- *"GPT-2 uses this signal to pick a name."*
- *"The patch wired a detector to an output."*

The silent half writes nothing, so an unedited GPT-2 can't use what it carries. That favors the second reading. So does the size of the push: 7.3 natural standard deviations along the active direction on average, outside the range of every unpatched prompt we ran. Kept inside that range, the patch moves the margin by only −0.25.

[Makelov et al.](https://arxiv.org/abs/2311.17030) describe the problem, and [Wu et al.](https://arxiv.org/abs/2401.12631) reply.

</details>

### Second exercise · Does the recipe need a real route?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Somebody defends the recipe: *"I replaced the silent half with a random silent direction, and the patch hardly did anything. So the mixed patch works only because MLP 8 has a real route for the slot."*

Let's run the recipe on something that MLP 8 knows and GPT-2 hardly needs. *John gave a book to* and *John gave a ring to* have the same right answer.

**Your move.** Write `test_recipe(building, testing, objects, run, mixed_direction)`. Make pairs of a prompt and a donor that have the same right answer, one with each of the two `objects`. You decide which prompts get which object. Give the recipe as good a chance as it had with the slot, and remember its sign flips. Build the direction on the `building` items. Then return three shifts of the margin for each of the `testing` items:

- `"whole prompt"`: GPT-2 reads the donor instead of the prompt. This says how much the object really matters.
- `"mixed patch"`: you patch MLP 8 along the mixed direction.
- `"forecast"`: what you'd get if all the patch does is hand half of the silent difference to the active direction. The prompt's slope says what a step along that direction is worth.

`pairs = run(prompts, donors)` does the model work. `pairs.difference`, `pairs.gradient` and `pairs.output_matrix` are ready for your `mixed_direction`, with the sign flips done. `margin`, `donor_margin`, `state`, `donor_state` and `slope` have one row per prompt, and `slope` says how fast each activation *raises* the margin. The function `pairs.patched(new_state)` gives you the new margins.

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

GPT-2 hardly uses the object. Swap *book* for *ring* in the whole prompt and the margin moves by −0.02 logits on average (95% interval −0.07 to +0.03). Our pairing lets opposite shifts cancel, but even the size per prompt is only 0.21, and no answer flips. The mixed patch moves the margin by −2.60, twice as far as for the slot, and turns 41 of 96 right answers wrong. In SmolLM2 the shifts look alike, but its margins are larger and only 1 of 48 answers flips.

So the recipe doesn't need a route. It can build one for anything that MLP 8 tells apart, and even the sign is ours. We made the object follow the slot, and the patch exploits that. Swap the two objects in the test prompts only, and the same patch *raises* the margin by 2.07.

It works by pushing the active direction further than any real prompt does. Keep the push inside the natural range, and the margin moves by only −0.18, against −0.25 for the slot. No answer flips. So that test can't tell the two apart either. We tried all 15 pairs of our six objects in both models, and the recipe always "found" a route. (This run takes about seven minutes and isn't in the notebook: `python -m research_track.blocks.B05.w23_models`.)

The forecast needs only two numbers: how far the silent direction separates donor and prompt, and what a step along the active direction is worth. Whether the model uses that information never enters. Still, it comes close to the real patch: −1.37 for the slot and −2.52 for *book* or *ring*.

With the random direction, the patch gives +0.11, mostly the active half's own effect. A random direction can hardly tell donor from prompt, so it has nothing to hand over, whatever the model does. A fair control gets everything that the recipe gets, except a model that cares.

None of this proves that the slot's route in MLP 8 is invented. It means that this patch can't tell you. When you search for a direction in [11.3](../../../chapter11_representation_geometry/instructions/pages/03_[11.3]_Causal_Abstraction_and_Distributed_Alignment_Search.md), run the same search on something that the model ignores.

</details>

## W24 · From approximation to original model

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Head 9.9, a name mover, copies a name to the answer. Its query decides which name, and the four heads from W21 are thought to steer that query. An **edge** test (path patching in [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md)) changes one input only. If $x$ is what 9.9's query reads, we use

$$x + (\text{donor's output of head } h) - (\text{this prompt's output of head } h)$$

and keep every other path as it was. The added difference is the edge's **change**.

Running the edited model once per edge is slow in a large network. A **gradient forecast** (attribution patching) needs one backward pass for all of them: multiply each change by the margin's slope at the unedited prompt.

Another shortcut keeps all attention patterns fixed. It has to report exactly zero for every edge here, because a query can act only through the attention pattern.

**Your move.** Write `edge_forecast(margin, changes)`. `margin` maps a `[prompt, 768]` shift of the query input to one margin per prompt. `changes` has shape `[edge, prompt, 768]`. Return the forecasts as `[edge, prompt]`. Evaluate `margin` once, at zero.

**Make a prediction first:** on the paper's sentence, 8.6 has the strongest edge of the 24 heads in layers 7 and 8, −0.46. Keep the names, places and objects, and switch to the new sentence. How much of that edge is left: about half, almost none, or most of it?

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

</details>

**Can you trust your forecast?** It ranks the four heads correctly on all three sentences. Now let all four change together, on the paper's sentence. Will it be too weak, too strong or about right?

<details><summary>Answer</summary>

Too weak (last row of the figure). It says −0.94 where the model gives −1.36. The slope is measured at the unedited prompt, and here the margin falls faster on the way. In the new sentence it's about right (−0.44 and −0.42). So check the edges you care about.

</details>

### Second exercise · Which end of the edge changed?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

*"In the new sentence, 8.6 has stopped speaking,"* somebody concludes. But an edge has two ends, and we changed the sentence for both of them at once. Maybe 8.6 writes something weaker, or something else. Maybe it writes the same as before, and 9.9's query makes less of it. Or maybe the two only work as a pair, within one sentence.

The edge's change is just a vector, so you can take it from one sentence and give it to the reader in another.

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

**Look at the result.** Which end lost more?

<details><summary>Answer</summary>

![One edge with its two ends in different sentences](figures/W24b.png)

The sender, but both lost something. The edge loses 0.43 logits. Swapping only the sender costs 0.41 (from −0.46 to −0.05), swapping only the receiving sentence 0.26 (to −0.20). That's more than 0.43 together, because once one end is weak, the other has little left to lose. Averaged over both orders, it's 0.29 for the sender and 0.14 for the receiving sentence. And that end is more than 9.9's query. It includes the names that 9.9 looks at and every later head.

Did you get the opposite? If you subtract what 8.6 writes in the *receiving* prompt, the change also carries everything else that differs between the two sentences. Then new → paper comes out at −0.25 and paper → new at −0.13, and you'd blame the receiving end.

In SmolLM2, a search on other prompts picked 20.0 and 23.7. There, it's 0.74 for the sender and 0.12 for the receiving sentence. Stretch the change from the new sentence to the length it has in the paper's, and the whole edge is back in SmolLM2 (−1.41), but well under half of it in GPT-2 (−0.18). So 20.0 mostly turned down its volume, while 8.6 also says something different.

</details>

**Now bring the edge back.** Start from the new sentence, and change as little as you can:

```python
w24b.try_sentence("Yesterday{first} met{second} at the {place}, and later{repeat} handed the {thing} to")
```

<details><summary>Answer</summary>

*Mary and John met* instead of *Mary met John* is enough. We noticed this after three sentences and wrote five more to test it:

![The same edge in eight sentences](figures/W24_models.png)

The edge is stronger where *and* or *or* directly joins the two names (blue) than where it doesn't (orange), in both models. (This run puts GPT-2's start token first and uses other prompts, so its edge in the paper's sentence is −0.88.) Eight sentences don't make a rule, and maybe you found an exception.

</details>

## W25 · Should we change the weights here?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

We want GPT-2 to finish *The Louvre is located in the city of* with *Rome*. We'll do it in three ways, each scaled to give the same margin, +3.00, on this one prompt.

- **Patch.** Add a vector to MLP 5's output at the word *Louvre*, in every prompt that has it.
- **Plain edit.** Change the MLP's output matrix so that the Louvre's activations now write that vector. Choose the smallest change that does it.
- **Careful edit.** The same, but "smallest" now means disturbing ordinary text as little as possible.

For an activation vector $k$ (the key) and a vector $v$ to write, both edits are $\Delta = u v^\top / (u^\top k)$. The plain edit reads with $u=k$. The careful edit uses $u=C^{-1}k$, where $C$ is the average of $xx^\top$ over the activations $x$ of ordinary text. Our text is the first pages of chapter 0. If many texts share a direction, $C^{-1}$ turns it down.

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

All three move the target prompt from −5.08 to +3.00. The careful edit is the larger change (norm 2.95 against 1.27), and here it disturbs other prompts less. For other landmarks in Paris, the plain edit shifts the margin toward Rome by 3.27 logits on average and the careful one by 1.21.

Here is the most likely next word, with the rank of *Paris* in brackets.

| Prompt | Untouched | Plain edit | Careful edit |
|:--|:--|:--|:--|
| The Louvre is located in the city of | Paris (1) | Rome (36) | Rome (34) |
| The Eiffel Tower is located in the city of | Paris (1) | E (7) | Paris (1) |
| Notre Dame is located in the city of | Indianapolis (148) | Indianapolis (271) | Indianapolis (173) |
| The Statue of Liberty is located in the city of | New (85) | Rome (336) | Rome (186) |

One fact can show what is *possible*. The smallest change can break more than a larger one, and even the careful edit moved the Statue of Liberty to Rome. (*Rome* was second before.)

One fact can't show that careful edits are safer in general. GPT-2 didn't even place Notre Dame in Paris to begin with. A better test comes next.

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

**Your move.** Write `side_effects(edited, new_answer, facts, before, after)`. `edited` is the fact we changed and `new_answer` its new answer. A fact has a `country` (`None` if it isn't about one), a `question` and the right `answer`. `before` and `after` hold the model's answer to each fact, without and with the edit. Return `(broken, counted)` for each of four groups:

| Group | Question | Country |
|:--|:--|:--|
| `"same question"` | the same | another |
| `"same country"` | another | the same |
| `"neither"` | another | another |
| `"unrelated"` | – | not about a country |

A fact is broken if its answer in `after` is wrong. Count a fact only if this edit puts its right answer at risk. You decide which facts that leaves out. Think of Notre Dame.

The model's "answer" is the capital that it likes best among all capitals on our list, and the same for languages and continents.

**Make a prediction first:** rank the three edits by size, then by how many other capitals they break. And which one protects the *language* of the country we edit?

<details><summary>Hint</summary>

Go through the facts and ask what "broken" or "intact" would tell you about the edit. For some, even an edit that does nothing would give the same count. Look at `new_answer`, too.

</details>

```bash
python -m research_track.blocks.B05.w25b
```

**Look at the result.** Which edit would you call careful now? And what became of the edited country's own language?

<details><summary>Answer</summary>

![Broken facts in four groups after three kinds of edits](figures/W25b.png)

The largest edit does the least damage. With $C$ from other countries, the change is three times as large as the plain one (6.9 against 2.3), and none of the 264 other capitals breaks. The plain edit breaks 15 of them, and the one with $C$ from course text 9. (That text names none of our 60 countries.)

If your largest edit broke other capitals, you counted the ones that we changed on purpose. We also leave out facts whose right answer is the new one, because the edit pushes *toward* it.

The edited country itself is another story. All three edits break the same 5 of 21 answers about it. Give Italy the capital *Madrid*, and its language becomes *Spanish*. Give Japan *Paris*, and it speaks *French* and lies in *Europe*. **The edit didn't only move the capital, it moved the country.**

So far, capitals compete only with capitals. In W04, that kind of comparison hid the *Berlin*. Let every word compete, and the three edits break 31, 25 and 0 of the 264 capitals. The new capital itself wins after 10, 10 and 9 of the 12 edits. (The plain edit also seems to break 88 of 159 answers in the third group. Mostly, a quotation mark took over.)

Does 0 of 264 mean never? Our intervals resample the edits, so they say nothing when no edit fails. The *rule of three* does: after 12 edits without a failure, up to 3/12, or one new edit in four, could still break something.

</details>

**Can you protect the country's own language, too?** An edit writes wherever the layer reads something like the edited country's key. $C$ takes away from that key whatever its own texts have in common. So which sentence would you measure $C$ on? We fill in other countries only. **Predict** what your choice does to the other capitals. Then put {} where the country goes:

```python
w25b.try_text("The government of {} meets in its capital,")
```

<details><summary>Answer</summary>

Measure $C$ on the question that you want to protect:

| $C$ from | Own language broken (among languages) | Other capitals broken (among capitals) | The same, among all words |
|:--|--:|--:|--:|
| *The government of {} meets in its capital,* | 4 of 12 | 0 of 264 | 0 of 264 |
| *The official language of {} is* | 0 of 12 | 1 of 264 | 8 of 264 |

All these texts share what the layer reads at a country's name *in this question*, and $C$ takes that out of the edit's address. One direction is enough. Average the keys at the other countries' names, and take only that out of the edited country's key. For the capital question, all 264 capitals survive among capitals, with a smaller edit (4.9 instead of 6.9). For the language question, the 12 languages and the 264 capitals survive among answers of their kind. With every word competing, as in W04, seven of those capitals lose.

With a second sentence and with other countries, the first $C$ breaks 6 of 18 own languages in GPT-2, and the second none. In SmolLM2 it's 3 of 31, and again none. But among all words, in GPT-2's second sentence, the second $C$ breaks 116 of its 192 other capitals, and the new capital wins after only 2 of 12 edits. (This run takes about 22 minutes and isn't in the notebook: `python -m research_track.blocks.B05.w25_models`.)

[9.6](../../../chapter9_alignment_interpretability/instructions/pages/06_[9.6]_Model_Editing_with_ROME_and_MEMIT.md) builds the full method and measures its $C$ on WikiText. Which facts would you expect that to protect?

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
| 2 | 40 orders give 19 circuits, and most fail in the third sentence | Random orders lose strong heads, so it's the recipe and not the sentence | Four recipes in four other sentences. The rival is partly right: a ranking of single heads passes most often, though it overshoots |
| 3 | *Book* or *ring* flips answers, though GPT-2 hardly uses it in the whole prompt | GPT-2 does use the object in MLP 8, and a later layer cancels it | Hold the later layers at their usual output and swap the object in MLP 8. The margin moves by +0.01, so nothing gets canceled. And if we swap the objects in the test prompts only, the patch *raises* the margin |
| 4 | The edge from 8.6 is −0.46 in one sentence and −0.03 in the other | 8.6 says the same in both, and only the receiving end differs | The cross of sending and receiving sentences. The sender accounts for 0.29 of the lost logits, the receiving sentence for 0.14 |
| 5 | $C$ from other countries protects all 264 other capitals, even with every word competing. $C$ from course text doesn't | $C$ from countries is simply better, for every fact | Measure $C$ on *The official language of ... is*. Now none of the 12 edits breaks the country's own language (among languages), instead of 4. So it matters what the texts ask, not only that they name countries |

</details>
