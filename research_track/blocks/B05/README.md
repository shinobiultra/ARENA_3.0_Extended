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

One difference to 1.4.1: we don't put GPT-2's start token before the prompts, so some numbers differ. Only the second exercises of W21 and W25 and the longer runs of W21, W24 and W25 do put it there, and so does W22 when it compares GPT-2 with SmolLM2. The edge from head 8.6 to 9.9 (W24) is −0.46 here, and −0.80 with the token.

Work in the [exercises notebook](Causal-Mechanisms_exercises.ipynb) and compare with the [worked notebook](Causal-Mechanisms_solutions.ipynb). W25 also reads the first four pages of Chapter 0, so open the notebook inside your full copy of the course. Everything runs on a CPU. On our very busy laptop, with three threads, the cells of one week took between two and seven minutes in total. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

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

Most results are average shifts in a **margin**, the logit of one answer minus the logit of its rival. A margin can move a lot without changing the answer, so we also count answers where that matters. Intervals are 95% bootstrap intervals over prompts. Unless a week says otherwise, we resample the tested prompts for the same model and wording. Check which names and objects also appeared during fitting before you claim transfer.

Three sentences appear below.

- The paper's sentence: *When Mary and John went to the store, John gave a book to*
- The new sentence: *Yesterday Mary met John at the store, and later John handed the book to*
- The third sentence: *After Mary and John left the store, John decided to pass the book to*

Every patch in W21 to W24 changes the last token only, the *to*. In W23 and W24 the usual **donor** repeats the other name, so its right answer is the prompt's wrong one. In W23's object comparison the donor changes only the object, so the right name stays the same.

## W21 · A real circuit inside a familiar behavior

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Damage a prompt by repeating the wrong name. *Yesterday Mary met John at the store, and later **Mary** handed the book to* now favors *John*. Four heads, 7.3, 7.9, 8.6 and 8.10, are the S-inhibition heads of [the published circuit](https://arxiv.org/abs/2211.00593). We'll copy their outputs from a donor prompt into the damaged one and see how far the margin returns toward *Mary*.

What does the donor have to share with the undamaged prompt? It can keep the repeated name (John), the other name (Mary), or the **slot**. John came second in *Mary met John*, so here the right slot means repeating the second name.

| Donor | What it shares |
|:--|:--|
| Mary met John, John handed | both names, right slot |
| Kate met John, John handed | repeated name, right slot |
| Mary met Paul, Paul handed | other name, right slot |
| Kate met Paul, Paul handed | no names, right slot |
| John met Mary, John handed | both names, wrong slot |
| Paul met Kate, Paul handed | no names, wrong slot |

Two more rows use no donor. "Itself" changes nothing, and "their own average" sets the four heads to their average over many other prompts. The last row uses the undamaged prompt (the full donor) with 40 random sets of four other heads, two from layer 7 and two from layer 8.

Can we pit the slot against the name directly? Start both donors with *John met Mary*. Now *Mary handed* keeps the slot but changes the repeated name. *John handed* keeps the repeated name but changes the slot. Look for "Slot against name" in the printed results.

**Your move.** Write `patch_heads(output, donor, heads)`. Both tensors have shape `[prompt, head, 64]`. Return a copy of `output` with the listed heads taken from the donor, and leave both inputs unchanged.

**Make a prediction first:** which brings back more of the margin, *John met Mary, John handed* or the heads' own average?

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

Across the 96 prompts, donors like *John met Mary, Mary handed* (+1.74) beat those like *John met Mary, John handed* (+1.33). Matching the slot wins by +0.41 logits (95% interval +0.25 to +0.56).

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

**Look at the result.** Which alignment adds more? Does the other still help?

<details><summary>Answer</summary>

![Rescue by the four crossed donors](figures/W21b.png)

Order adds more in both models. In GPT-2, the right order on the wrong token brings back +2.30 logits. The wrong order on the right token gives +0.79, hardly more than the +0.72 of "neither". Over all four donors, the right order adds +1.63 (95% interval 1.37 to 1.89) and the right token only +0.12 (0.088 to 0.153). The smaller token effect also appears in SmolLM2, +0.160 (0.109 to 0.215).

</details>

**One more sentence.** Keep the damaged prompt in `frames[4]` (*Late yesterday evening …*). Change only the donors to *It was Tom that Kate met …*. If the undamaged prompt repeats its second name, the right order here means repeating Kate and the wrong order means repeating Tom.

**Predict again:** will the right order win, lose or give no clear advantage? Run the cell, then predict what happens if you swap two words in the donors to get *It was Tom that met Kate …*.

What if both the donors and the damaged prompt use *It was Tom that Kate met …*? To try that, pass the original string as both arguments to `w21b.try_sentence`.

```python
w21b.try_sentence("It was{first} that{second} met at the {place}, and later{repeat} handed the {thing} to")
```

<details><summary>Answer</summary>

With the damaged prompt still in `frames[4]`, the right order loses by 0.72 logits in GPT-2 for *that Kate met*. Swap the two words to *that met Kate* and the right order wins by 0.71 logits.

When both sides use *that Kate met*, we find no clear advantage, +0.017 logits (95% interval −0.221 to +0.256).

![How far the right order is ahead for four donor sentences, in three models](figures/W21_models.png)

So partly it may be who meets whom. But in *Today Tom's friend Kate waited* the second name is the subject, too, and the right order is still 0.96 ahead. "Order" isn't a rule for these heads, and we don't know what is. In the other two models the right order always wins, but by the least with *that Kate met*.

</details>

**Which heads, in the other models?** We searched for four, always adding the one that helped the full donor most. In GPT-2 this finds the published four. The search picks 8.6 last. At three decimal places, 8.6 and 8.5 both bring back 3.585 logits.

<details><summary>Three models side by side</summary>

| | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|:--|:--|:--|
| Heads | 7.3, 7.9, 8.6, 8.10 | 18.2, 19.2, 19.5, 20.0 | 14.0, 14.3, 15.7, 15.10 |
| Full donor brings back | 89% | 34% | 55% |
| No names, right slot | 64% | 33% | 54% |
| Donor's name read off the heads | 48 of 48 | 48 of 48 | 48 of 48 |

In SmolLM2 and Qwen2.5, new names in the donor hardly change the rescue. Yet the name is there: from the outputs of the four heads we could always tell which of 12 names the donor repeats. Chance gives 4 of 48. (That's nothing special: of 40 random sets of four other heads, 23, 39 and 19 manage it, too.) A head can hold what a test doesn't show it using.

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

You get 19 different circuits, with four to nine heads each, and no head is in all of them. They don't stay equal. All 96 test pairs of names are new, even ignoring their order. The 48 fitting prompts already used all 24 names, six places and six objects. With the new combinations in the paper's sentence, they keep 76% to 102% of the margin. In the new sentence it's 58% to 139%, and 15 of the 19 still pass. In the third sentence, 1 does.

Even the 15 are too many. Look at the two colors: in half of the prompts the first name repeats, in the other half the second. In the new sentence, all 19 circuits pass in the first half, and only 9 in the second. One of them keeps 101% overall, which looks perfect. It's 172% in one half and 69% in the other. **An average can hide two failures.**

Where do they come from? In the new sentence, GPT-2 leans toward the name that comes first. Its margin is 2.90 when that name is right and 1.30 when it's wrong. The circuits lose most of this lean.

A head's worth depends on the sentence, too. Put 8.6 into all 19 circuits, take it out again, and average the difference. In the paper's sentence it's +31 points, in the new one +4. Yet 36 of the 40 orders keep it, while 11 lose 9.9, which is worth +48. A pruned circuit tells you what was enough, not what matters.

</details>

**Break it.** This version scores each removal against the full set of heads, then removes every head that passed. How many heads survive, and does the result still pass the 80% test?

<details><summary>Help - what should I see?</summary>

Only 8.6 and 8.10 survive, and they keep 15% of the margin. The other 15 heads can each go alone, because the rest cover for them. Together they can't.

</details>

### Second exercise · Do we need a second sentence?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Almost all of these circuits fail in the third sentence. So let's ask for more while we prune: a circuit has to keep 80% in the paper's sentence *and* in the third one. From now on, its score is the share in its **worse half** of the prompts.

Suppose a colleague tries this and finds that the new circuits also do better in sentences nobody pruned with. They credit the second sentence. But the new circuits can be larger, and maybe any extra heads would help. Or maybe random orders lose strong heads, and ranking them once, in the paper's sentence alone, would do as well. We will test all four recipes in these sentences.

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
| `"random heads"` | keep every head from "one wording". If "both wordings" kept more for this order, use `sample` to draw the difference uniformly without replacement from all remaining heads. Otherwise leave the circuit unchanged |
| `"single removal"` | not pruned: the heads that cost most in the paper's sentence when you remove one of the 17 alone. Keep as many as "both wordings" has for that order |

`prune(order, score, bar)` is your pass, repeated until nothing more comes out. `paper(kept)` and `second(kept)` return a circuit's score in each sentence. `sample(heads, count)` draws `count` different heads.

The second sentence can tell your control how many heads to add, but never which ones. To reproduce our draws, go through `orders` in sequence and call `sample` once per order, listing the eligible heads in that order. Sorting them first is fair too, but may give different numbers.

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

Partly right. With both wordings, the circuits pass 66% of the tests, with one wording only 12%. In this run the random control matches the size of the two-wording circuit in all 16 orders. Adding random heads gets us to 34%, so size explains some of the gain. That leaves a gap of 20 passes out of 64, or 31 points, with a 95% interval from −6 to 53 over orders and prompts for these sentences. The interval includes zero, so this run alone leaves the benefit of the second sentence open.

The winner is the ranking, with 100%. It's 34 points ahead of both wordings (11 to 66).

We tried three other sets of prompts. On each set we took turns using *third*, *saw*, *call*, *new* or *work* as the second sentence and tested on the other four. That gives 15 comparisons. Because the random control never drops a head from the one-wording circuit, it ends up larger on average than the two-wording circuit in 9 of the 15. Both wordings beats random heads in 11 of them, by 7 points on average over all 15.

</details>

**Is more always better?** A circuit should act like the whole model, and some keep more than twice its margin. Count again in the figure, but now a circuit fails above 120%, too. That's the gray band. Which recipe wins this time?

```python
print(w22b.second_summary(w22b_result))
```

<details><summary>Answer</summary>

Both wordings, with 47%. Random heads get 17%, one wording 9%, and the ranking 0%.

Can we bring the ranking back into the band? Look at head 10.7. Removing it alone raises the score in the paper's sentence by 24 points, more than removing any other head. The ranking puts it last. With both wordings, 12 of 16 circuits keep it.

We tried two changes to the ranking. Adding 10.7 puts 42 of 64 checks in the band (66%). Replacing the last head with 10.7 puts 48 of 64 checks in the band (75%) without making the circuit larger. Both still pass the first count every time, yet both miss all 16 checks in the new sentence when we count overshoots.

How many circuits have we actually tried? Each version of the ranking produces just three different circuits in 16 orders. The 95% intervals for both gains over two-wording pruning in the band include zero.

**Could we have done without the second sentence?** We ranked the heads in the paper's sentence alone, but both wordings still set the size of the circuit we started from. How would you choose that size using only the paper's sentence?

We thought of trying 10.7 after seeing the results. We went back to the same 15 comparisons, so treat this as exploration. Each point below averages over the three sets of prompts.

![Both counts for five second sentences. Adding 10.7 to the ranking beats pruning with both wordings on both counts](figures/W22_models.png)

Adding 10.7 beats two-wording pruning on both counts in all 15 comparisons. Swapping it in at equal size does so in 12. Ranking by the size of each head's cost, up or down, loses to two-wording pruning on the first count in 11.

How often do these circuits come close to GPT-2's margin? Across all 15 comparisons, only 36% of checks stay in the gray band with the extra head, compared with 16% for two-wording pruning.

Look how much the prompts matter. With *third* as the second sentence, both wordings now passes 40% instead of 66% on the first count. By average distance from 100%, both wordings beats the original ranking in 8 of the 15 comparisons and the ranking with the extra head in 0 of the 15.

With *work*, both wordings trails random heads on both pass rates, averaged over the three sets of prompts. Did *work* teach us less? Using it for pruning also swaps it out of the test set and brings the third sentence in, so two things changed at once.

In SmolLM2, 23.3 alone keeps 66% of the margin on the pruning prompts. We tried just *third* as the second sentence. Averaged over the three sets of prompts, both wordings gets 60% in the band and random heads 59%. The original ranking gets 73%. Adding the lowest-ranked head gets 97%, swapping it in at equal size just 6%.

The longer run takes about 45 minutes outside the notebook. Run `python -m research_track.blocks.B05.w22_models` to reproduce it.

</details>

## W23 · Can an explanation invent a route?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

An MLP layer has 3,072 activations and writes only 768 numbers. A direction is **silent** when moving along it changes none of the 768. There is room for at least 2,304 independent silent directions, and some of them still differ between a prompt and its donor. Now take an **active** direction, one that moves the margin but that the donor barely changes. Add the two unit vectors and rescale to unit length. A patch along the mixture can read a difference along the silent direction and write part of it along the active one.

A toy with two activations shows the trick. The output is $y=b$, so $a$ is silent. The prompt has $(a,b)=(0,0)$ and the donor has $(4,0)$. Swapping everything leaves $y=0$. Patching along $(1,1)/\sqrt2$ gives $(2,2)$, so $y=2$. Did the patch find a route from $a$ to $y$, or did it build one?

**Your move.** Write `mixed_direction(difference, gradient, output_matrix)`. `difference` is the donor's MLP 8 activations minus the prompt's, averaged over prompts, with the sign flipped where the first name repeats. `gradient` is the direction in which the activations lower the margin fastest, averaged with the same sign flip. The flips let one direction serve prompts that repeat the first name and prompts that repeat the second. Both have 3,072 entries, and `output_matrix` is `[3072, 768]`. Return a dictionary of unit vectors.

- `silent` is the part of `difference` that writes nothing, rescaled to unit length, so `silent @ output_matrix` is zero.
- `active` is `gradient`, rescaled.
- `mixed` is their sum, divided by $\sqrt2$.

To make these unit vectors, we need both the silent part of the signed difference and the signed gradient to be nonzero. Assume they are here. Moving along a silent direction leaves the margin unchanged, so the gradient is perpendicular to it.

Patching along a unit direction $d$ moves only that coordinate to the donor's value: $h + ((h_\text{donor}-h)\cdot d)\,d$.

**Make a prediction first:** compare the mixed patch with swapping all of MLP 8. Will it move the margin less, about as much, or much more? And in which direction?

<details><summary>Hint</summary>

Assume the columns of `output_matrix` are independent. `torch.linalg.qr(output_matrix)` gives an orthonormal basis for them. Subtract the part of `difference` inside that basis. What remains is orthogonal to every column.

</details>

```bash
python -m research_track.blocks.B05.gpt2_circuits W23
```

**Look at the result.** Compare swapping all of MLP 8 with patching the mixed direction. What two stories could you tell about the difference?

<details><summary>Answer</summary>

![Effect of each patch in MLP 8](figures/W23.png)

The mixed patch moves the margin by −1.32 logits, out of 2.57. The whole layer moves it by +0.20 and the active half alone by +0.18. So one direction does almost seven times as much as the layer that contains it, the other way around. It turns 13 of 96 prompts from right to wrong, and the whole layer none.

The silent half does tell a prompt from its donor. So the orange bar has two readings:

- *"GPT-2 uses this signal to pick a name."*
- *"The patch wired a detector to an output."*

MLP 8 can't transmit the component along this silent direction. The same information could still reach the answer through other components or paths. Here's a clue in favor of the second reading. Measure the active coordinate on the 96 unpatched test prompts and their donors. The mixed patch moves it by an average of 7.3 standard deviations, counting moves in either direction. All 96 patched states land outside that observed range.

What if we cap the push? In a separate run, we rebuilt the direction on the first 48 building prompts and tested it on the first 48 test prompts. We clipped the active coordinate to the range of those unpatched building prompts and their donors. The shift shrank from −1.30 to −0.25 logits and flips fell from 8 to 0. (Run `python -m research_track.blocks.B05.w23_models`.)

In the right panel, the direction still comes from the paper's sentence. Built on the new sentence itself, it moves the margin there by −1.05 and turns 20 of 91 prompts wrong.

[Makelov et al.](https://arxiv.org/abs/2311.17030) describe the problem, and [Wu et al.](https://arxiv.org/abs/2401.12631) reply.

</details>

**Try a different donor.** You patch a picture generator for eight steps and rescue a failed picture. If you keep patching for all 40 steps, can you lose that win? Try the [last challenge in the W23 exercise](EXERCISE.md) in place of another direction change. Predict first, then run `python -m research_track.labs.w23_transplants` from the repository root.

### Second exercise · Does the recipe need a real route?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Somebody defends the recipe: *"I replaced the silent half with a random silent direction, and the patch hardly did anything. So the mixed patch works only because MLP 8 has a real route for the slot."*

*John gave a book to* and *John gave a ring to* have the same right answer. Let's see how much the model's margin changes when we switch the object, then try the patch.

**Your move.** Write `test_recipe(building, testing, objects, run, mixed_direction)`. Make pairs of a prompt and a donor that have the same names, slot and place, one with each of the two `objects`. You decide which prompts get which object. Make the differences reinforce each other after the sign flips that `run` applies. Keep your rule fixed for both sets. Build the direction on the `building` items. Then return three shifts of the margin for each of the `testing` items:

- `"whole prompt"`: the model reads the donor instead of the prompt. How much does that change the margin between the same two names?
- `"mixed patch"`: patch along the mixed direction in MLP 8 for GPT-2 and MLP 20 for SmolLM2.
- `"forecast"`: use the slope at the unpatched prompt to estimate the shift from handing half of the silent difference to the active direction.

`pairs = run(prompts, donors)` takes two lists of `Item`s and does the model work. `pairs.difference`, `pairs.gradient` and `pairs.output_matrix` are ready for your `mixed_direction`. `margin`, `donor_margin`, `state`, `donor_state` and `slope` have one row per prompt. Each `slope` is the derivative of the margin at that prompt's unpatched `state`, before any sign flips. The function `pairs.patched(new_state)` gives you the new margins.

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

We gave *book* to prompts where the first name repeats and *ring* to the rest. Donors got the other object. Reversing both assignments throughout also works, though your numbers may differ.

Across 96 GPT-2 prompts, swapping *book* and *ring* in the whole prompt moves the margin by −0.02 logits on average (95% interval −0.07 to +0.03). Opposite shifts can cancel, but even the mean absolute shift is only 0.21, and no answer flips. The mixed patch moves the margin by −2.60, twice as far as for the slot, and turns 41 of 96 right answers wrong. In SmolLM2 the mixed patch moves the margin by −2.50 logits and only 1 of 48 answers flips.

The patch can create a route. After the sign flips, both slots contribute *book* minus *ring* to the average. Keep the direction fixed but reverse the pairing only at test time, and the same patch *raises* the margin by 2.07.

Is it enough that the layer can tell the objects apart? Suppose it writes $(a,b)$ from $(a,b,c)$ and the margin is $a$. A difference of $(0,1,0)$ is easy to read, yet its silent part is zero. There's nothing to normalize. Even with $(0,1,0.01)$, the mixed direction is $(-1,0,1)/\sqrt2$ and the patch moves $a$ by only $-0.005$.

We repeated the clipping test with *book* or *ring*, again building on 48 prompts and testing on 48. We clipped the active coordinate to the range of the building prompts and their donors. The shift shrank from −2.58 to −0.18 logits and flips fell from 22 to 0. Without clipping, the patch lowered the margin by over one logit on average for all 15 pairs of our six objects in both models. (That's the longer run from above, about seven minutes.)

Back on all 96 GPT-2 test prompts, the forecast uses only the silent difference and the margin's slope along the active direction. It ignores the donor's own change along the active direction and treats the slope as constant. Still, the forecasts come close to the real patch, averaging −1.37 for the slot and −2.52 for *book* or *ring*. Why does the object beat the slot? The mean absolute gap along the silent direction is 3.6 for the object and 2.0 for the slot. For three pairs of places it's 1.1 to 2.0, and the patch moves the margin by −0.76 to −1.39.

For the slot with a random silent half, the patch gives +0.11. The forecast for transfer from that half is just +0.02. We kept the active direction but dropped the search for a silent direction that separates the donors from the prompts. The object comparison keeps that search in place.

None of this proves that the slot's route in MLP 8 is invented. It means that this patch can't tell you. When you search for a direction in [11.3](../../../chapter11_representation_geometry/instructions/pages/03_[11.3]_Causal_Abstraction_and_Distributed_Alignment_Search.md), run the same search on a change that barely affects the answer in the whole prompt.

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

```python
show("W24_together", w24_result)
```

<details><summary>Answer</summary>

![The same forecast, with all four heads together in the last row](figures/W24_together.png)

Too weak. It says −0.94 where the model gives −1.36. The slope is measured at the unedited prompt, and here the margin falls faster on the way. In the new sentence it's about right (−0.44 and −0.42). So check the edges you care about.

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

The sender, but both lost something. The edge loses 0.43 logits. Swapping only the sender costs 0.41 (from −0.46 to −0.05), swapping only the receiving sentence 0.26 (to −0.20). That's more than 0.43 together, because once one end is weak, the other has little left to lose. Averaged over both orders, it's 0.29 for the sender and 0.14 for the receiving sentence. That includes what 9.9 reads, its keys and values, and everything downstream.

Did you get the opposite? If you subtract what 8.6 writes in the *receiving* prompt, the change also carries everything else that differs between the two sentences. Then new → paper comes out at −0.25 and paper → new at −0.13, and you'd blame the receiving end.

In SmolLM2, a search on other prompts picked 20.0 and 23.7. There, it's 0.74 for the sender and 0.12 for the receiving sentence.

Is the sender quieter, or does it say something else? Keep the receiving end in the paper's sentence and split the cost of swapping only the sender. Change the length and the direction of its contribution one at a time, again in both orders. In GPT-2, 0.23 of the 0.41 is length and 0.18 is direction, so both count. In SmolLM2 it's nearly all length, 0.80 of 0.82.

</details>

**Now bring the edge back.** Start from the new sentence, and change as little as you can:

```python
w24b.try_sentence("Yesterday{first} met{second} at the {place}, and later{repeat} handed the {thing} to")
```

<details><summary>Answer</summary>

*Mary and John met* instead of *Mary met John* is enough. We noticed this after three sentences and wrote five more to test it:

![The same edge in eight sentences](figures/W24_models.png)

In these eight sentences, the edge is stronger where *and* or *or* directly joins the two names (blue) than where it doesn't (orange), in both models. (This run puts GPT-2's start token first and uses other prompts, so its edge in the paper's sentence is −0.88.) That's no rule yet, and maybe you found an exception.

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

**Make a prediction first:** which edit disturbs other prompts least?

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

One fact can show what is *possible*. The smallest change can break more than a larger one: the plain edit loses the Eiffel Tower, the careful one keeps it in *Paris*. And even the careful edit moved the Statue of Liberty to Rome. (*Rome* was second before.) One fact can't show that careful edits are safer in general. GPT-2 didn't even place Notre Dame in Paris to begin with.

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

*"Use the careful edit, it's safer."* Is it? We take 12 countries whose capital GPT-2 knows and give each, one at a time, the capital of another. *The government of Germany meets in its capital,* should now continue with *Warsaw*. Then we ask for other capitals, languages and continents, and for 36 facts that have nothing to do with countries. All three methods target a margin of +3 logits for the new capital over the old one.

- **Plain.** The smallest change of the weights.
- **Careful, course text.** $C$ comes from pages of this course, as before.
- **Careful, other countries.** $C$ comes from the same sentence about countries that we don't test.

**Your move.** Write `side_effects(edited, new_answer, facts, before, after)`. We want the model to give `new_answer` when we ask about `edited`. A fact has a `country` (`None` if it isn't about one), a `question` and the right `answer`. `before` and `after` hold the model's answer to each fact, without and with the edit. Return a dictionary with `(broken, counted)` for each of these four groups, including `(0, 0)` for empty groups.

| Group | Question | Country |
|:--|:--|:--|
| `"same question"` | the same | another |
| `"same country"` | another | the same |
| `"neither"` | another | another |
| `"unrelated"` | – | not about a country |

Which facts would you count? Think of Notre Dame. And if we want *Warsaw* for Germany, what would you do with Poland's capital?

Decide what counts **before** looking at `after`. For this comparison, leave out `edited` and any fact the model got wrong in `before`. We track facts whose right answer is `new_answer` separately, so leave those out too. Count every remaining fact, and mark it broken if the answer in `after` is wrong.

First we take the model's favorite among capitals, languages, continents or answers to the unrelated questions, depending on the question. Then we let all words compete. We report the size of each method's edits as the median Frobenius norm of the weight change across the 12 edits.

**Make a prediction first:** rank the three edits by size, then by how many other capitals they break. And which one protects the *language* of the country we edit?

<details><summary>Hint</summary>

Suppose GPT-2 used to get Germany's language right and now answers *French*. Which group would you put that in? Does it count as damage even though GPT-2 didn't say *Warsaw*?

</details>

```bash
python -m research_track.blocks.B05.w25b
```

**Look at the result.** Which edit would you call careful now? And what became of the edited country's own language?

<details><summary>Answer</summary>

![Broken facts in four groups after three kinds of edits](figures/W25b.png)

The largest edit protects other capitals best. With $C$ from other countries, the change is three times as large as the plain one (6.9 against 2.3), and all 264 other capital answers survive. The plain edit breaks 15 of them, and the one with $C$ from course text 9.

Why 264? We tested 24 capitals GPT-2 knew. For each edit we leave out the one we wanted to change and the one where the requested word was already right. That leaves 22 comparisons per edit, or $12 \times 22 = 264$.

The edited country itself is another story. Give Italy the capital *Madrid*, and its language becomes *Spanish*. **In 4 of 12 edits the language follows the capital. In the other 8 it stays, but the new country's language still gains on the others.** That holds for all three edits. (Continents show less: in 5 of 9 cases, the new capital lies on the same one.)

So far we counted *among capitals*: a capital competes only with other capitals. In W04, such a comparison hid that GPT-2 really said *Berlin*. *Among all words*, the three edits break 31, 25 and 0 of the 264 answers, and the new capital wins 10, 10 and 9 of 12 times.

What about the 12 cases like Poland, where the word we asked for was already right? Those answers can break too. Among all words the plain edit breaks 1 of 12, and the careful edits break none. Include these cases and the totals become 32, 25 and 0 of 276.

Keep the edits fixed and ask in *The capital of {} is the city of*. We still leave out the edited country and the one whose capital we borrowed. Among all words, fewer answers were right in this sentence to begin with. Now the largest edit breaks 20 of 170 other capital answers and the plain edit breaks 87.

Did the edit itself carry over? With the largest edit, the new capital wins 0 of 12 times among all words and 7 of 12 among capitals. In SmolLM2 the same method never wins even among capitals. So did we change a fact, or only the answer to one sentence?

Does 0 of 264 mean never? Our 95% intervals resample the edits that contributed to each group, keeping each edit's facts together. Where nothing broke, every resample gives zero, so we omit the interval. All 12 edits share the same countries and one shuffle of capitals. A zero here gives no bound on how often a new edit will break another capital.

</details>

**Can you protect the country's own language, too?** A careful edit turns down directions in the key that occur strongly in the texts used to measure $C$. So which sentence would you measure $C$ on? Put {} where the country goes. We fill in other countries only. **Predict** what your choice does to the other capitals.

```python
w25b.try_text("The government of {} meets in its capital,")
```

<details><summary>Answer</summary>

Measure $C$ on the question that you want to protect. *The official language of {} is* breaks none of the 12 own languages, and 1 of the 264 other capital answers (among capitals). The edit now penalizes changes to what the layer writes on language questions about other countries.

We repeated this with 12 new countries and with a second sentence. Across all three runs, how often does the edited country's own language change? Among the listed languages, $C$ from the capital question breaks 10 of 28 answers in GPT-2 and 3 of 29 in SmolLM2. $C$ from the language question breaks none. Some countries appear twice. The language checks cover 21 distinct countries in GPT-2 and 17 in SmolLM2.

What if we edit directly in *The capital of {} is the city of*? We start again with 18 countries whose capitals GPT-2 gets right in that sentence. Leaving out two per edit gives $12 \times 16 = 192$ comparisons. Among all words, the new capital wins at most 2 of 12 times, and the plain edit breaks 163 of 192 other capital answers, $C$ from the capital question 17 and $C$ from the language question 116. The longer run takes about 20 minutes outside the notebook. Run `python -m research_track.blocks.B05.w25_models` to reproduce it.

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
| 1 | With both old names, the right slot and the wrong name beat the wrong slot and the right name, by 0.41 logits | "Slot" is only the token's number | The crossed donors. The number alone does hardly anything, but *It was Tom that Kate met* shows that order isn't the whole story either |
| 2 | 40 orders give 19 circuits, and most fail in the third sentence | Maybe the failures come entirely from the pruning recipe | Keep the circuits and test items fixed. 18 of 19 pass in the paper's sentence and 1 in the third. The recipe matters too. Adding 10.7 to the ranking reduces overshoots overall |
| 3 | The *book* or *ring* patch flips answers, though switching the object in the prompt hardly moves the margin | GPT-2 uses the object in MLP 8, and a later layer cancels it | Swap the object in MLP 8 alone on all 96 test prompts. The mean absolute shift is 0.10 logits with later layers held and 0.12 with them running. There's little direct push for them to cancel. |
| 4 | The edge from 8.6 is −0.46 in one sentence and −0.03 in the other | 8.6 says the same in both, and only the receiving end differs | The cross of sending and receiving sentences. The sender accounts for 0.29 of the lost logits, the receiving sentence for 0.14 |
| 5 | Asked in the edited sentence, $C$ from other countries protects all 264 other capital answers, even among all words. $C$ from course text doesn't | $C$ from countries is simply better, for every fact | Measure $C$ on *The official language of ... is*. Among the listed languages, the edited country's answer now changes in 0 of 12 cases, down from 4. So it matters what the texts ask |

</details>
