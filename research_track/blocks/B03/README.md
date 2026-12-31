# What survives a change of basis?

GPT-2 reads *The dogs near the old door*. The next word could be *are* or *is*, so it has to remember that there were several dogs. Its state at *door* is a list of 768 numbers, and somewhere in there it says "plural". Is that one of the 768 numbers, or a direction through all of them? Does it stay where it is if the door is a river?

We rotate such states, project them, fit lines through them and give the lines names. Which findings belong to the model, and which to the way we looked? In these five weeks you'll ask that about GPT-2 Small, and then about two newer models. Nobody planted the answers: we found them by looking, and several surprised us.

| Week | What you'll do |
|:--|:--|
| W11 | Erase GPT-2's largest coordinate, and move its states just as far in other directions |
| W12 | Find pairs of neurons that read the same thing. Delete one of each pair, or both |
| W13 | Give every noun a coin flip as its label, and see what a probe makes of it |
| W14 | Fit a probe on one sentence, and use it on a sentence that differs in one word |
| W15 | Tell a word that it stands somewhere else. Ask a probe and three attention heads where it is |

You need hooks and attention heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md), and linear probes. [11.1](../../../chapter11_representation_geometry/instructions/pages/01_[11.1]_PCA_SVD_and_Geometry_Controls.md) helps but isn't required.

Work in the [exercises notebook](Geometry-in-GPT-2_exercises.ipynb) and compare with the [solutions notebook](Geometry-in-GPT-2_solutions.ipynb). Everything runs on a CPU. On our very busy laptop, with three threads, the cells of one week took between five and twelve minutes in total. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Each week has two exercises. The first leads you to a result. In the second you decide what to compare it with, and most of them go on to newer models, because a finding in GPT-2 may be a finding about GPT-2 only.

| Model | Blocks | Numbers per state | What's different |
|:--|--:|--:|:--|
| GPT-2 Small (2019) | 12 | 768 | adds a vector for the place to every word |
| SmolLM2-135M (2024) | 30 | 576 | turns queries and keys by the place instead, and its neurons have gates |
| Qwen2.5-0.5B (2024) | 24 | 896 | built like SmolLM2, by other people from other data |

If you don't have the two newer ones, download them once (about 270 MB and 1 GB). W11, W12 and W14 need the first, W15 needs both:

```bash
hf download HuggingFaceTB/SmolLM2-135M config.json generation_config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
```

```bash
hf download Qwen/Qwen2.5-0.5B config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 060db6499f32faf8b98477b0a26969ef7d8b9987
```

"The state after four blocks" is the residual stream once four of GPT-2's twelve blocks have run. Brackets show 95% bootstrap intervals. For damage and attention we resample texts, for write cosines we resample neuron pairs (whole blocks in W12's second exercise), and for probe accuracy we resample nouns or the sentences used to fit the probe. These ranges describe the models we ran, and no others.

## W11 · When is an axis special?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 reads *The library opens at nine*. After six of its twelve blocks, the state at *nine* is a list of 768 numbers, and 654 of them lie between −3 and 3. Coordinate 447 is 32. It holds 17% of this state's squared length, and 18% over all words together.

What happens if we erase it? That could hurt more than other changes of the same size, because so much of the state is gone. It could hurt less. Or just as much.

We'll erase coordinate 447 at every word. For comparison, we'll push every state just as far in a random direction. Then GPT-2 runs its last six blocks. The **damage** is 100 times the KL divergence between the old and the new next-word probabilities. It's 0 when nothing changes.

**Your move.** Write `matched_edits(states, axis, direction)`.

- `states` is `[text, word, 768]`: the states after six blocks, for the first 32 words of 12 texts that GPT-2 wrote.
- `axis` is one coordinate, such as 447.
- `direction` is `[768]`: random numbers, of any length.

Return two edited copies. In the first, coordinate `axis` is zero. In the second, every state has moved along `direction`, exactly as far as the first edit moved it.

**Make a prediction first:** which edit does more damage, erasing the largest coordinate or the random push? Then guess how many times more.

<details><summary>Hint</summary>

Subtract `states` from the first copy and take the length over the last dimension, with `keepdim=True`.

</details>

```bash
python -m research_track.blocks.B03.w11
```

**Look at the result.** Erasing a coordinate makes a state shorter, and a random push makes it longer. Could that be the whole difference? Which edit would tell you?

<details><summary>Answer</summary>

![Damage from pushing every state equally far along one direction](figures/W11.png)

Every dot moves the states equally far. Erasing 447 does 0.7 [0.6, 0.8] damage, and a random push does 33.0 [30.0, 36.4], almost 50 times more. Of 25 random directions and 25 other coordinates, the mildest still does 24.0.

It isn't the length. *Doubling* 447 makes the states longer, too, and costs 2.0. A random push that we scale back to the old length still costs 33.9.

**When can an axis be special?** The model in [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) has no LayerNorm. Rotate its states, and turn everything that reads or writes them along, and it does exactly the same. So its axes mean nothing. GPT-2's LayerNorms treat each of the 768 numbers separately, so here an axis can matter, and one does: rotate the states at random, and the largest share falls from 18% to 0.7%. Why training made 447 so large is open. A [study](https://transformer-circuits.pub/2023/privileged-basis/index.html) provisionally blames the optimizer, Adam.

</details>

**Make a second prediction:** coordinate 64 is the second largest, −28 at nearly every word. Erasing it costs 13.7. Now set it to its average over other texts instead. What does that cost?

```bash
python -m research_track.blocks.B03.w11 --second
```

<details><summary>Answer</summary>

Only 0.3. Erasing does two things: it removes what differs between words, and it moves the state away from its usual place. For 64, the second does nearly all the damage. (In the figure, 64 is at 31, because there it moves as far as 447.)

</details>

**Break it.** This version *erases* the random direction, too, instead of pushing along it. Which looks more important now, coordinate 447 or a random direction?

<details><summary>Help - what should I see?</summary>

447 does. Erasing it still costs 0.7, and erasing a random direction costs 0.2 on average. But a state has very little along a random direction, so that edit moves it by only 2.4, against 34 for 447. That isn't a fair comparison.

</details>

### Second exercise · What do the weights know about a coordinate?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

We had to erase 447 to learn that it's harmless. But the reason must be in the later layers, and we have their weights. Can you skip the run?

Before a layer reads the state, its LayerNorm multiplies every coordinate by a learned **gain**. Then come the layer's weights. (SmolLM2's RMSNorm has gains, too.) The coordinates that are read weakly could be small, because nobody needs them. Size could have nothing to do with it. Or they could be the giants.

**Your move.** Write `reading_strength(readers)`.

- `readers` is a list with one pair for every later attention layer and MLP, and one for the unembedding.
- A pair holds a `gain`, `[width]`, and `weights`, `[width, outputs]`. Here `x`, `[width]`, is the normalized state just before the gain. The reader computes `(gain * x) @ weights`.

Make one coordinate of `x` larger by 1, keeping the normalization fixed. The length of the change in the output is the reader's strength for this coordinate. Divide each reader's strengths by their median, so that a typical coordinate has 1. For an even number of coordinates, use the lower of the two middle values, as `torch.median` does. Then average the squares across readers and take the root. Return `[2, width]` with the readers as they are in the first row and the control, with every gain set to 1, in the second.

You get the readers in the second half of GPT-2 and of SmolLM2. Then we run the models, look up how large each coordinate is, and erase the largest one.

**Make a prediction first:** take the three coordinates that GPT-2's later layers read least. After 11 blocks, are they among the smallest of the 768, anywhere, or among the largest?

<details><summary>Hint</summary>

If only coordinate `i` changes, which part of `weights` matters? What does the gain do to that part?

</details>

```bash
python -m research_track.blocks.B03.w11b
```

**Look at the result.** Which coordinate does SmolLM2 read least? How large is it after 15 blocks, where you read the weights, and how large after 27?

<details><summary>Answer</summary>

![How strongly each coordinate is read, and how large it is late in the model](figures/W11b.png)

The weights find *late* giants. Three of GPT-2's coordinates stand apart: 447 and 481 with a strength of 0.18, and 373 with 0.21. The next one has 0.54. After 11 blocks, these three are the largest (orange), with 19% to 21% of the squared length each. SmolLM2 reads 17 least (0.72). After 15 blocks it's number 170 by size, and after 27 it's the largest, with 45%. But after 6 blocks, 64 is GPT-2's second largest, and only one coordinate is read more strongly.

**Is this luck?** We noticed the pattern in GPT-2, SmolLM2 and Qwen2.5, so those can't test it. Then we opened three more. In GPT-2 Medium and Qwen3 1.7B, the three least-read coordinates are the three largest late in the model. In Gemma 3 1B, the least-read one holds 92% of the squared length. (A random guess hits the largest one once in 1,024 tries or more.)

**Do you need both the gains and the weights?** Not really. Take the three largest coordinates late in each of the six models. The gains alone put 11 of these 18 among the three least-read. So do the weights alone (the control), and both together find 12.

</details>

**Make a second prediction:** after 27 blocks, erase the coordinate that SmolLM2 reads least. Does that cost less than a random push of the same length, about as much, or more?

```bash
python -m research_track.blocks.B03.w11b --second
```

<details><summary>Answer</summary>

About as much. So a giant that's read least isn't always harmless. (The strengths here come from the layers after the edit.)

| Coordinate | Reading strength | Erase it | Random push, equally far |
|:--|--:|--:|--:|
| GPT-2's 447, after 6 blocks | 0.18 | 0.7 [0.6, 0.8] | 33.0 [30.0, 36.4] |
| SmolLM2's 507, after 15 | 0.90 | 15.3 [13.8, 16.8] | 93.7 [85.2, 102.5] |
| SmolLM2's 17, after 27 | 0.74 | 99.1 [83.8, 115.5] | 103.7 [95.2, 113.8] |
| Qwen2.5's 490, after 12 | 0.14 | 2.7 [2.4, 3.1] | 20.7 [18.3, 23.1] |
| Qwen2.5's 490, after 22 | 0.16 | 208 [181, 234] | 97.2 [90.2, 104.5] |
| Qwen2.5's 570, after 12 | 1.34 | 521 [421, 617] | 8.8 [7.6, 10.3] |

Why are they so costly late in the model? RMSNorm divides by the length of the state, and without 490 that's shorter: in the next layer, all other coordinates come out 54% larger. Give them the shorter lengths in every later layer, but keep 490, and that costs 234. Lose 490, but keep all the old lengths, and it's 2.5, as its weights promised. For 17, it's 92.1 against 28.0.

And 570 holds only 8% of the squared length and does the most damage. So "large" and "important" come apart in both directions. For the 25 ordinary coordinates of the first exercise, the strength hardly predicts the damage (rank correlation +0.13).

The weights show you where to look. To call a coordinate harmless, run the model.

(Qwen2.5 and the three extra models: `python -m research_track.blocks.B03.w11_models`, about 15 minutes, not in the notebook.)

</details>

### Bonus · The same question in the catalog

Every week has an optional bonus like this one, which isn't in the notebooks: the same question in a synthetic catalog where we planted the answer. The catalog has five attributes, more than its two-coordinate code can hold on separate axes. The bonus studies train a small reconstruction model and need only Python and NumPy. Each command takes under a second. Find “Which geometry did training buy?” in the [Anthropic reading guide](../../guides/anthropic.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B03.geometry > /tmp/arena-b03.json
python -m research_track.blocks.B03.geometry --seed 11 > /tmp/arena-b03-seed11.json
python -m research_track.blocks.B03.geometry --shift 0.6 --edit 5 > /tmp/arena-b03-controls.json
```

Open the matching `W11`–`W15` key in the JSON after you make each prediction. Unless noted, the bonus tables use seed 3. Every bonus comparison uses synthetic inputs, so an independent draw from a generator tests transfer within that constructed world.

Fit a tied encoder and decoder on 512 catalog rows. Each row has five sparse positive features. Take the linear two-coordinate code `h = x @ W.T`, then reconstruct with `relu(h @ W + b)`. Rotate the code by 45° with a matrix `R` and replace the decoder with `R.T @ W`. Both versions reconstruct the same 1,024 held-out rows. Repeat after retaining only the largest absolute coordinate per row, and compare with a signed permutation.

**Make a prediction first.** Which changes can affect dense reconstruction, top-1 reconstruction, or both? If you rotate by 45° and keep only one coordinate, does reconstruction error have to rise?

<details>
<summary>Check the reconstruction and permutation controls</summary>

| Basis | Dense weighted loss | Top-1 weighted loss | Largest change in any dense reconstructed component |
|---|---:|---:|---:|
| Original | 0.1763 | 0.3297 | 0 |
| 45° rotation | 0.1763 | 0.4490 | 6.7e−16 |
| Signed permutation | 0.1763 | 0.3297 | 2.2e−16 |

The orthogonal factors cancel before the output ReLU. The signed permutation also preserves what the top-1 mask keeps on these rows. At an exact tie, the rule for breaking ties matters. Moving the rotation across a hidden elementwise ReLU gives a maximum reconstruction discrepancy of 1.453 at seed 3. With seed 11, dense reconstruction still agrees and the 45° rotation **reduces** top-1 loss from 0.4107 to 0.3543. A changed coordinate convention can help or hurt pruning. This comparison rotates a frozen model at a linear interface and says nothing about whether an optimizer would learn that basis.

</details>

**Try it yourself.** Change the angle in `compare_bases` and repeat both checks. Find a two-coordinate row with tied magnitudes where a signed permutation changes which physical contribution is retained. Explain why this does not change the dense result.

## W12 · Two neurons read the same thing. Why keep both?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

Give GPT-2 the words *The recipe calls* and it continues with *for*, with a chance of 98.5%. In block 10, two MLP neurons, 1554 and 270, fire hard on *calls*. They read nearly the same direction in the state (cosine 0.77). What do they write?

A neuron's input weights are the direction it **reads**. They decide which states make it fire. Its output weights are what it **writes** to the state. Two neurons that read the same could work against each other. They could be spare copies. Or they could use one clue for two jobs.

**Your move.** Write `partners(read, bound)`, which pairs up neurons by what they read.

- `read` is `[3072, 768]`, one row for each neuron of a block. A row holds the neuron's input weights, with the LayerNorm before the MLP folded in. Rows have different lengths.
- Two neurons are **partners** if each is the other's closest neuron by cosine similarity, and that cosine is above `bound`.

Return a `[pair, 2]` tensor of row numbers, with every pair listed once.

We run your function on blocks 2 to 11 with a bound of 0.7. A deleted neuron gives its average output, taken from other texts, at every word (**mean ablation**). The **damage** is 100 times the KL divergence between the old and the new next-word probabilities, on 12 texts that GPT-2 wrote itself.

**Make a prediction first:** There are 106 such pairs. Delete one neuron of each pair, picked by a coin, or delete both. Which hurts more?

<details><summary>Hint</summary>

`cosine.max(dim=1)` returns the highest value in each row and where it is. If `partner[i]` is the closest neuron to `i`, then `partner[partner]` tells you who your partner would pick.

</details>

```bash
python -m research_track.blocks.B03.w12
```

**Look at the result.** Two of the blue bars delete equally many neurons. Which two, and what is the only difference between them?

<details><summary>Answer</summary>

![What paired neurons read and write, and the damage when they are deleted](figures/W12.png)

The first two bars both delete 106 neurons. Take one from each pair, and the damage is 10.5 [6.5, 15.2]. (Always take the one that writes more, and it's 17.5. The other one: 3.9.) Take complete pairs, and it's 1.8. Deleting all 212 does 3.7 [2.8, 4.5].

The left panel suggests why. Neurons that read the same direction (blue) mostly write *opposite* ones. The cosine of what partners write is −0.61 on average, and it's below −0.3 for 91 of the 106 pairs. Random pairs (gray) are at 0. The green pairs read opposite directions. They write opposite ones, too, but 164 of the 266 never fire on the same word, so there's little to cancel.

At *calls*, 1554 raises the score of *for* by 8.0 over the average word, and 270 lowers it by 6.7.

| Block 10 | Chance of *for* |
|:--|--:|
| Nothing deleted | 98.5% |
| Without 1554 | 2.2% |
| Without 270 | 100.0% |
| Without both | 97.9% |

Delete 1554 alone and you'd call it essential. (We picked an easy pair.)

</details>

**Make a second prediction:** keep the same 212 neurons, but mix up who is paired with whom. Now delete half of the "pairs", complete. Is that still as cheap as 1.8?

<details><summary>Answer</summary>

No, it's 6.5:

| Damage | One of each pair | Half of the pairs, complete | All pairs |
|:--|--:|--:|--:|
| True partners | 10.5 | 1.8 | 3.7 |
| The same neurons, partners mixed up | 7.3 | 6.5 | 3.7 |
| Unrelated neurons that write about as much | 1.6 | 1.6 | 3.3 |

Deleting half the mixed pairs still deletes 106 neurons. In two of our four draws we split 52 true pairs and deleted both neurons of 27 others. In the other two we split 64 and deleted 21 complete pairs. Only the split pairs leave a neuron behind without its partner to cancel it.

The third row matches within 10% for 78 of the 106 pairs. With those alone, one of each pair costs 6.0, against 0.9. (The second row comes from `python -m research_track.blocks.B03.w12_models`, about 4 minutes.)

We skipped blocks 0 and 1 after seeing that partners in block 1 hardly write opposite directions (−0.14). With both back, it's 17.9 for one of each pair against 8.9 for all. We don't know why training leaves neurons that cancel. One possibility is that two of them can approximate a step. GELU(x) − GELU(x − 1) dips below 0, rises a little above 1 and then settles towards 1.

</details>

**Break it.** This version forgets that every neuron is most similar to itself. What will it say about neurons that read the same direction, and would you have believed it?

<details><summary>Help - what should I see?</summary>

We run it on block 2 only. It finds 3,072 pairs, each neuron with itself, and the cosine of what they write is exactly +1. "Neurons that read the same write the same" is what most people expect. But the function finds just as many partners in the shuffled weights, and deleting one of each pair does exactly the same damage as deleting both. It's the same neuron.

</details>

### Second exercise · Two neurons have opposite gates. What do they do to each other?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

A neuron in SmolLM2 or Qwen2.5 reads the state `x` twice. It adds `silu(gate @ x) * (up @ x) * down`. The **gate** decides whether it opens (SiLU is close to GELU), `up` reads a value, and `down` is what it writes. So we pair neurons by their gates, nearly the same or nearly opposite.

In GPT-2, partners that read the same cancel. Two neurons with opposite gates could have nothing to do with each other. They could work against each other. Or they could do one job together.

**Your move.** Write `net_sign(up, down, pairs, strangers)`. It compares two neurons from their weights alone. Set both gates to 1. What's left of neuron `n` is a linear map, `x → (up[n] @ x) * down[n]`. Give each pair the cosine between its two maps, over all `width × width` weights of a map. It's +1 if one nonzero map is a positive multiple of the other, and −1 for a negative multiple. The lengths can differ.

- `up` and `down` are `[neuron, width]`, the weights of one block.
- `pairs` is `[pair, 2]`, row numbers of neurons that belong together.
- `strangers` is `[pair]`, one random other neuron for each pair.

Return `[2, pair]`. The second row is the control: each pair keeps its first neuron and gets the stranger as its second.

Then the model reads 1,120 words, and we take the same cosine between what the two really add, over all words and coordinates at once.

**Make a prediction first:** take the pairs with opposite gates in SmolLM2. Is their cosine above 0, below 0, or about 0 when both gates are open? And on real words?

<details><summary>Hint</summary>

As a matrix, a map is the outer product of `down[n]` and `up[n]`. Multiply two such matrices entry by entry and add everything up. Which two dot products do you get?

</details>

```bash
python -m research_track.blocks.B03.w12b
```

**Look at the result.** SmolLM2's orange dots say one thing by their weights and another on real words. What did we leave out when we set both gates to 1?

<details><summary>Answer</summary>

![What two neurons add to the state, by their weights and on real words, for every pair](figures/W12b.png)

That opposite gates take turns. By their weights, SmolLM2's orange pairs add opposite things (−0.40). On real words it's +0.28, and above 0 for 33 of the 39 pairs. It looks like a fight, and it's a relay: for the average pair, 86% of what the two write falls on words where exactly one of the two gates is open. For strangers it's 48%. (For each pair we add the two squared lengths, so nothing cancels, then work out the share on those words. Such words aren't much more common than for strangers: 60% against 52%.)

| Cosine of what two neurons add | Both gates open | Real words |
|:--|--:|--:|
| GPT-2, same input, 106 pairs | −0.61 [−0.72, −0.54] | −0.47 [−0.54, −0.41] |
| GPT-2, opposite inputs, 31 pairs | −0.61 [−0.68, −0.47] | −0.05 [−0.11, +0.03] |
| SmolLM2, same gate, 28 pairs | +0.02 [−0.03, +0.07] | +0.06 [+0.00, +0.11] |
| SmolLM2, opposite gates, 39 pairs | −0.40 [−0.53, −0.10] | +0.28 [+0.09, +0.34] |
| Qwen2.5, same gate, 107 pairs | −0.04 [−0.08, −0.01] | +0.01 [−0.03, +0.06] |
| Qwen2.5, opposite gates, 79 pairs | −0.27 [−0.35, −0.10] | +0.28 [+0.12, +0.37] |

Strangers get 0.00 in both columns. (SmolLM2's 39 pairs come from only 4 blocks, 19 from a single one.) GPT-2's partners (blue) fire on the same words, so they really do cancel. Its orange pairs rarely fire together. In the newer models, most pairs with the same gate (blue) sit near 0.

**Why is it above 0?** SiLU(z) is z · σ(z), where σ is the sigmoid, so a closed gate lets a little through with a minus sign. Now take two exact opposites: gates z and −z, the same `up`, and `down` d and −d. They add σ(z) · z · (up @ x) · d and σ(−z) · z · (up @ x) · d. Both push the same way, and σ(z) + σ(−z) = 1. Together they add z · (up @ x) · d: one neuron whose gate never closes. (Real pairs are less exact.)

</details>

**Make a second prediction:** in GPT-2, splitting pairs cost far more than deleting complete ones. Will it in SmolLM2?

<details><summary>Answer</summary>

Hardly. At a looser bound of 0.5, for enough pairs:

| Damage in SmolLM2 | One of each pair | Half of the pairs, complete |
|:--|--:|--:|
| Opposite gates, 159 pairs | 6.0 [4.7, 7.2] | 5.0 [3.8, 6.1] |
| Same gate, 165 pairs | 16.7 [12.3, 21.0] | 15.4 [11.6, 19.1] |

On real words, these looser pairs don't cancel either: +0.08 [−0.03, +0.16] with opposite gates and +0.02 [−0.00, +0.04] with the same one. So a deleted neuron wasn't holding the other one back.

(Qwen2.5 and the deletions: `python -m research_track.blocks.B03.w12_models`, about 4 minutes, not in the notebook.)

</details>

### Bonus · The same question in the catalog

Generate the first two features with a 25% chance of firing each. Their joint firing probability takes three values, 0%, 6.25%, and 25%. A shared uniform draw assigns each row to neither feature, either feature alone, or both. The other three features and all amplitudes use the same draws across conditions. Fit the same two-dimensional dictionary at each setting, for 500 full-batch gradient updates from the same initialization. Score the fits on panels built from shared validation draws taken independently of training. Keep an exclusive-trained dictionary frozen as a control for distribution shift.

**Make a prediction first.** In which setting can opposite directions accurately encode two features? At the middle setting, will making mistakes on the second feature four times as costly change what the training run learns?

<details>
<summary>View the dictionary columns and validation losses</summary>

![Five fitted dictionary columns for each overlap condition, drawn as arrows in the two-dimensional code.](w12_dictionary.png)

Each arrow is one fitted column, with length on the original code scale. Short arrows stay close to the origin. All panels use seed 3 and fourfold cost on feature 2. Compare the angle between features 1 and 2 within each panel. The absolute direction of an axis can rotate with the dictionary. Feature 2 has a wide stroke so it is still visible when feature 1 nearly overlaps it. “Always meet” means the two features are both on or both off. At chance they meet with probability `0.25 × 0.25`. Run `python -m research_track.blocks.B03.plot` with Matplotlib installed to regenerate the figure.

Loss is mean weighted squared reconstruction error per row. The total columns score all five features. The exact opposite columns in the hand-built control only score the first pair.

| Joint probability | Both in held-out panel | Learned signed cosine | Frozen exclusive total loss | Refit total loss | Exact opposite pair loss |
|---|---:|---:|---:|---:|---:|
| 0% | 0/1,024 | −1.000 | 0.176 | 0.176 | 0.000 |
| 6.25% | 60/1,024 | −0.003 | 0.377 | 0.330 | 0.200 |
| 25% | 253/1,024 | +1.000 | 1.052 | 0.212 | 0.873 |

Both feature marginals are fixed in the generator. Realized validation counts differ slightly with overlap. At equal amplitudes an opposite pair cancels all the way to zero. At unequal amplitudes the cancellation only leaves the difference. Separate axes reconstruct the first pair exactly in this control because they spend both available dimensions on that pair and ignore the other three attributes.

At 6.25% and seed 3, equal feature costs leave the pair almost opposite, whereas weighting the second feature produces nearly orthogonal axes. On that same panel the summed unweighted squared error for the first two features is 0.079 for the equal-cost fit and 0.027 for the weighted fit. At seed 11 the equal-cost fit is already closer to orthogonal (cosine −0.128) and its unweighted pair error exceeds the exact opposite control (0.126 versus 0.088). A fitted dictionary in finite steps can lose to a simple baseline. When the expensive fit learns parallel columns at 25%, it still incurs pair error. Both features firing together does not make their **amplitudes** identical. This sweep describes two seeds at a fixed 500-update budget.

</details>

### Exercise · Compare on the same panel

> Difficulty 🔴⚪⚪⚪⚪
>
> Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 5 minutes on this exercise.

Fill in `solve` in `research_track/blocks/B03/exercise.py`. You have a held-out array `truth`, and predictions for those same rows from the frozen and refitted dictionaries. Return the frozen loss and how much it falls after refitting. Use the loss above for all features, with the supplied per-feature cost vector. A loss increase should give a negative improvement. The hint is to square the errors, weight and sum across features, then average across rows. The supplied `geometry.squared_cost` implements this reduction.

```bash
python -m research_track.blocks.B03.exercise
```

<details>
<summary>Solution</summary>

```python
def solve(truth, frozen, refitted, costs):
    frozen_loss = geometry.squared_cost(frozen, truth, costs)
    return frozen_loss, frozen_loss - geometry.squared_cost(refitted, truth, costs)
```

Run `python -m research_track.blocks.B03.exercise --solution` to check the worked answer. On the always-meet panel, refitting improves the frozen loss of 1.052 by 0.840. In the check panel the frozen and refitted inputs can swap roles. Using the same predictions in both slots is a zero-improvement control.

</details>

**Try it yourself.** Swap which feature costs four. Plot or list the two column lengths and signed cosine from the run, and compare pair error under common weights. Explain why a unit cosine alone cannot distinguish strong parallel features from an almost unused column.

## W13 · Can memorization look like a feature?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 reads *I saw the dogs*. A **linear probe** adds up the 768 numbers of the last word's state with learned weights and answers a yes-or-no question, for example *is this a living thing?*

Now a question that means nothing. We flip a coin for each of 198 nouns. *Dog* gets heads, *knife* gets tails, and *dogs* always shares the coin of *dog*. Can a probe name the coins of words it never saw? It could do clearly better than guessing. It could only guess, because a coin says nothing about a word. Or it could do worse, misled by the words it did see.

[0.6](../../../chapter0_fundamentals/instructions/pages/06_[0.6]_How_to_Know_When_an_Interpretability_Result_Is_Fake.md) uses the same kind of random labels in part 3. This week asks which rows count as new. We put every noun, singular and plural, at the end of ten sentences and hold out three things in turn: a sentence, a token, or a noun.

**Your move.** Write `outside_scores(states, labels, groups, fit)`. It scores every row with a probe that never saw a row of the same group.

- `states` is `[row, 768]`. A row is one noun form in one sentence, 3,960 in all, and holds GPT-2's state at the noun after six blocks.
- `labels` is `[row, label set]`, all +1 or −1. There are 20 columns for 20 rounds of coin flips, and one for living or not.
- `groups` is `[row]`, an id for the row's sentence, token or noun. Ids are names, such as vocabulary ids, so they don't count up from 0.
- `fit(states, labels)` trains one probe per column on the rows you give it. It returns a function that takes states and gives scores, `[row, label set]`. A score above 0 is a guess of +1.

Shuffle the groups, then deal them into ten folds. For each nonempty fold, train on all the other rows and score the fold. Return the scores in the shape and order of `labels`.

To match our shuffle, sort the unique group ids. Give each id the corresponding entry of a `torch.randperm` drawn with a fresh generator seeded at 0. Its fold is that entry modulo ten. Another shuffle can move the numbers by up to three points.

**Make a prediction first:** hold out tokens. The probe has never seen *dogs*. What share of the coins will it name? Guessing gets 50%.

<details><summary>Hint</summary>

`groups.unique(return_inverse=True)` also returns a number from 0 upwards for every row. Give each of those numbers a fold, then look up the fold of each row.

</details>

```bash
python -m research_track.blocks.B03.w13
```

**Look at the result.** A paper reports that its probe is right for 90% of the tokens it never saw. What would you ask the authors?

<details><summary>Answer</summary>

![What the probe gets right when different things are held out](figures/W13.png)

Whether the probe had seen the same word in another form. Here it's 83% [81–85], for tokens it has never seen and labels that mean nothing. GPT-2 gives *dog* and *dogs* similar states, so a probe that learns the coin of one usually knows the other. It doesn't even need GPT-2's blocks: the word embeddings alone get 83%, too. Only the last exam exposes the coins, in all three models:

| Held out | What the probe has seen when it meets *dogs* | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|:--|--:|--:|--:|
| A sentence | *dogs* and *dog*, in the nine other sentences | 96% | 89% | 88% |
| A token | usually *dog*, never *dogs* | 83% [81–85] | 79% [78–81] | 78% [76–80] |
| A noun | neither *dogs* nor *dog* | 50% | 48% | 49% |

(198, 196 and 193 nouns, those with two one-token forms.) *Living or not* still gets 99% on new nouns, in each model.

**Do the words need to look alike?** No, but it helps. We gave one coin to each of 42 pairs such as *car* and *automobile*. Hold out tokens again, and the probe names the right coin 79% [75–84] of the time. With equally many nouns and their plurals, it's 95%. GPT-2 with random weights (gray) gets 50% on new tokens. Only training tells it that *dog* and *dogs* belong together.

**One limit.** The 99% holds for kinds the probe has met. Trained on animals and things, it calls only 16% of the people living. Part of that failure is the cutoff at 0, and W14 is about that.

</details>

**Break it.** This version deals out rows and ignores `groups`. What will the three exams say about the coins now?

<details><summary>Help - what should I see?</summary>

100% on all three. They have become the same exam: whatever row you hold out, the probe has seen that token in other sentences. Nothing in the figure warns you.

</details>

### Second exercise · Does GPT-2 know that a table is *der Tisch*?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

Every German noun is *der*, *die* or *das*, and you learn it with the word: *der Tisch* (the table), *die Tür* (the door), *das Fenster* (the window). We label 99 English things with their German article and train a probe on GPT-2's states. It reads *I saw the doors* and says *die*, although it never saw *doors*. Over all tokens it never saw, it's right 90% of the time. Always saying the most common article gets 40%.

Has GPT-2 picked up German genders? Is it only the split again? Or does it know something else that goes with the articles, such as size or material? To find out, you need labels that mean nothing and are like the real ones in every other way.

**Your move.** Write `against_shuffled(labels, tokens, nouns, guess, generator)`. Shuffle the real labels so that they mean nothing, but leave the probe every other help it gets from them. Then give both kinds of labels both exams.

- `labels` is `[row]`: 0, 1 or 2 for *der*, *die* or *das*. As before, a row is one form of a noun in one sentence.
- `tokens` and `nouns` are `[row]`, the ids of the row's token and of its noun. *Door* and *doors* are two tokens of one noun.
- `guess(labels, groups)` trains probes on the labels you give it. It returns a guess for every row, from a probe that never saw a row of the same group.
- `generator` is for your shuffle: `torch.randperm(n, generator=generator)`.

Return `[2, 2, row]`, True where the guess is right: the real labels, then the shuffled ones, and for each of them new tokens, then new nouns.

We also run your function on the 198 nouns from before, with *living or not* as the label.

**Make a prediction first:** the real articles get 90% on new tokens. What do shuffled ones get? And what do both get on new nouns?

<details><summary>Hint</summary>

In the real labels, which rows always agree? They should still agree after your shuffle.

</details>

```bash
python -m research_track.blocks.B03.w13b
```

**Look at the result.** *Shop* and *store* are both *der Laden*. Is a new noun new enough? What would you hold out instead? Decide, then run it:

```bash
python -m research_track.blocks.B03.w13b --second
```

<details><summary>Answer</summary>

![What a probe says about real and about shuffled labels](figures/W13b.png)

| *Der*, *die* or *das* | New token | New noun |
|:--|--:|--:|
| GPT-2, real | 90% [87–93] | 36% [29–43] |
| GPT-2, shuffled | 91% [88–94] | 40% [36–43] |
| SmolLM2, real | 90% [87–93] | 36% [28–43] |
| SmolLM2, shuffled | 88% [84–90] | 30% [27–33] |
| Qwen2.5, real | 89% [86–92] | 36% [29–44] |
| Qwen2.5, shuffled | 87% [84–89] | 33% [30–36] |
| No model, looked up, real | 96% [93–98] | 40% [31–50] |
| No model, looked up, shuffled | 95% [93–97] | 40% [36–44] |

It was the split. Hand the articles to random other nouns, and the probe does as well on new tokens as with the real ones. It never needed German: it saw *door* with *die*, and *doors* is like *door*. You don't even need a model. Look up the article of the noun's other form, say the most common one if it isn't there, and you beat the probe (last two rows).

On new nouns, the probe does no better than always saying the most common article. And if it has seen *shop*, *store* isn't new. So hold out whole German words, and it's 31% [24–38] in GPT-2. The real articles are a few points ahead of the shuffled ones in SmolLM2 and Qwen2.5. With fewer than 100 things (99, 98 and 97 in the three models), we can't rule out a trace of German.

**What does a real property look like?** *Living or not* gets 99% on new nouns, and its shuffled labels get 49%. Ask for both: it holds on nouns the probe never saw, and it beats shuffled labels.

(SmolLM2 and Qwen2.5: `python -m research_track.blocks.B03.w13_models`, about 15 minutes, not in the notebook.)

</details>

**Break it.** This version shuffles over tokens instead of nouns. What does it say about the real articles on new tokens?

<details><summary>Help - what should I see?</summary>

They look like a discovery: 90% against 33%. But *door* and *doors* now have two unrelated labels, so *door* no longer helps with *doors*. The control lost the help that the real labels have, and that's the whole gap. A shuffle has to keep who shares a label with whom.

</details>

### Bonus · The same question in the catalog

Give each of 48 source families a stable five-feature center and an independent score offset. Each source contributes eight nearby views. Fit 128 views from 32 families and compare against another 128 views from those same families and 128 views from 16 entirely different families. Keep the supervised scores and rows fixed. Add either 8 or 32 training-family indicators to the five rule features. All training indicators are zero on new families. The first comparison scales the indicators by 5. Ridge still charges 4 per squared coefficient, so an effective family offset costs $4/25=0.16$ per squared unit in the prediction. The `W13_unit_lookup` control uses indicators of 1 on the identical data and split, so each effective offset costs 4 per squared unit.

**Make a prediction first.** Which validation split rewards lookup? Will the wider fit have the same new-family loss if the family indicators shrink from 5 to 1?

<details>
<summary>Read the view split and the family split separately</summary>

| Width | Training MSE | New views of known families MSE | New-family MSE | Largest training MSE curvature |
|---:|---:|---:|---:|---:|
| 5 | 0.1742 | 0.1743 | 0.2254 | 3.096 |
| 13 | 0.1254 | 0.1251 | 0.2500 | 4.123 |
| 37 | 0.0022 | 0.0036 | 0.8070 | 4.657 |

At seed 3, changing the width-37 indicators from 5 to 1 raises new-view MSE from 0.0036 to 0.0450 and reduces new-family MSE from 0.8070 to 0.2420. Largest curvature drops from 4.657 to 3.159. At seed 11 the unit-indicator width-37 new-family MSE is 0.4579, compared with 0.4603 for width 5 and 0.7995 for the scaled width-37 fit.

The largest eigenvalue of `2 * X.T @ X / n` measures steepness in the chosen coordinates of this quadratic training loss and excludes the ridge penalty. In the 5× comparison the family indicators offer a cheaper fit to seen offsets and the norm of the five rule coefficients drops from 1.404 to 0.904. On unseen families the random offsets are unpredictable, and the weaker use of rule coordinates can make error larger. These comparisons change which predictors are available and show how scaling their penalty changes the result. Solves have different dimensions, so their costs differ. A single curvature value is insufficient to select a fit.

</details>

**Try it yourself.** Generate 128 fresh views from the 32 training families, four per family, retaining each family's existing center and offset. Compare that panel with the 128 views from new families. Then keep the whole-family split and set the family offsets to zero. Predict when the width effect survives.

## W14 · What shape is a fact?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

GPT-2 reads *The dogs near the old door*. The next word could be *are* or *is*, so it has to keep in mind that the subject was plural. A **linear probe** can read this off the state of the last word, *door*, by adding up its 768 numbers with learned weights. (You train some in [1.3.1](../../../chapter1_transformer_interp/instructions/pages/11_[1.3.1]_Linear_Probes.md).) After six blocks, ours gets 100% on nouns it never saw.

Now change one word that has nothing to do with the subject: *The dogs near the old river*. The sentence is as long as before, and we read the same position and depth. Maybe the number is still there, and the probe misses it. Maybe it's gone from this state. Or the probe doesn't care.

A probe has two parts. Its **direction** gives every state a score, and its **cutoff** turns the score into a verdict.

**Your move.** Write `read_elsewhere(direction, home, home_plural, away, away_plural)`.

- `direction` is `[768]`, the probe's weights, fitted at home. A state's score is its dot product with the direction.
- `home` is `[60, 768]`: the last word's states in the home sentence, for both forms of 30 nouns. `home_plural` is `[60]`, True for plurals.
- `away` and `away_plural` hold the same for 30 other nouns in another sentence.

Return three numbers for the states away:

1. The accuracy with the **frozen** cutoff, halfway between the average plural score and the average singular score at home.
2. The accuracy with a **recentred** cutoff, the average of all scores away. This needs no labels.
3. The **AUC**: how often a random plural scores above a random singular. A tie counts as half. This needs no cutoff. ([9.1](../../../chapter9_alignment_interpretability/instructions/pages/01_[9.1]_Refusal_Directions_and_Representation_Engineering.md) builds it, too, under the name AUROC.)

**Make a prediction first:** you fit the probe with *door* and read with *river*. Which of the three numbers change: none, only the first, or all? And does GPT-2 itself still prefer the right one of *are* and *is*?

<details><summary>Hint</summary>

`scores[plural][:, None] - scores[~plural]` compares every plural with every singular.

</details>

```bash
python -m research_track.blocks.B03.w14
```

**Look at the result.** The recentred cutoff never saw a label. What must be true of the words for it to land in the right place?

<details><summary>Answer</summary>

![Probe scores of new nouns with eight different last words](figures/W14.png)

With *river*, the frozen cutoff gets 50%. The probe calls every subject singular, *cats* and *maps* included. Yet the AUC is 1.00: every plural still scores above every singular. Put the cutoff at the average score and you're back at 100%. GPT-2 never got confused. Of *are* and *is*, it prefers the right one for 100% of the words, in all 24 sentences.

The new word slides the scores along together, and the cutoff stays behind. The average slides along too. With equal numbers of singulars and plurals, it sits halfway between the two class means. Here it also falls in the gap between the groups. On the plot's scale, the highest singular scores −1.665, the average is −1.478 and the lowest plural scores −1.422.

Balance alone can't guarantee that. Suppose both singulars score 0 while the two plurals score 1 and 7. Every plural beats every singular, but the average is 2. It puts the plural at 1 on the wrong side.

**Is *river* just unlucky?** Partly. With five other deals of the nouns, *door* to *river* scored anywhere from 50% to 90%. Fit in each of the eight sentences and read in every other one, and the frozen cutoff averages 62% [56–68]. The recentred cutoff gets 99%, and so does the one that's best for the probe's own 60 words there. The lowest AUC is 0.98. (Fitted on seven sentences together, the probe gets 82% on the eighth after six blocks, and 100% after ten.)

</details>

**Make a second prediction:** after six blocks, the probe reads the number off *door* without a mistake. Does GPT-2 read it there, too? Give *door* the state it has when the subject has the other number, and let GPT-2 finish the sentence. (This is **activation patching**, from [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md).) How many of the 120 verbs switch between *are* and *is*?

```bash
python -m research_track.blocks.B03.w14 --verbs
```

<details><summary>Answer</summary>

![How far the verb's margin moves, and how many verbs switch, when one word gets its state from the other sentence](figures/W14_verbs.png)

None. The margin is the score of *are* minus the score of *is*. At 0% it stays where it was, and at 100% it is the other sentence's. *Door* moves it 2%. The number is there to be read, but the verb depends on other words: after two blocks on the noun (100%), after six mostly on *near* (51%), and only after eight on *door* (64%). (In SmolLM2 and Qwen2.5, the noun alone still switches all 120 verbs of this sentence after half of the blocks, and 107 and 81 of the next one.)

**Counting switches can fool you, too.** A verb switches when its margin crosses zero, so the count has a cutoff of its own. In *The dogs that we saw by the road*, after six blocks, the noun alone switches 0 of 120 verbs and *that* alone 2. But they move the margin 26% and 33% of the way. Together they switch 118.

**Could *door* change the verb that early?** Yes. After ten blocks, take the average plural state minus the average singular state. Back at six blocks, add that difference to the last word's state for a singular subject and subtract it for a plural one. Try this **activation steering** (from [1.3.2](../../../chapter1_transformer_interp/instructions/pages/12_[1.3.2]_Function_Vectors_&_Model_Steering.md)), and 475 of 480 verbs switch (60 in each of the eight sentences, each with its own direction). The difference that we find after six blocks switches 3 at the same length, and random pushes none of 2,400. (`w14.push_verbs(length=30)` only works one way: with *river*, 26 of 60 verbs go from *are* to *is*, and 0 back.)

</details>

**Break it.** This version computes the AUC from the yes-or-no verdicts instead of the scores. It's an easy slip: hand a library's AUC function the predicted classes and it won't complain. What will you conclude about *river*?

<details><summary>Help - what should I see?</summary>

The AUC for *river* drops from 1.00 to 0.50. In every row it now equals the accuracy with the frozen cutoff. You'd conclude that GPT-2 has lost the fact, right next to a picture of two clean clouds. Verdicts have already been through the cutoff, so an AUC built on them can't tell a bad cutoff from a bad direction.

</details>

### Second exercise · Can one word repair the cutoff?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

With *river*, the average score fell in the gap between the singulars and plurals. Suppose that every word you read in the new sentence is singular, and nobody tells you.

You can still read the same words at home. Call the cutoff there 0, and the two averages −1 and +1. With this exercise's probe, *The dog near the old door* scores −1.0, and *The dog near the old river* scores −3.4. Can *dog* tell you where the cutoff belongs for *maps*? That depends on what moves together: all words, all words of one number, or no two words.

**Your move.** Write `repaired_cutoffs(direction, cutoff, home, away, other, new, new_plural)`.

- `direction` is `[width]` and `cutoff` is one number: the probe fitted at home, and its frozen cutoff.
- `home`, `away` and `other` are `[k, width]`: the same `k` words in the home sentence, in the new one and in a third one.
- `new` is `[word, width]`: other words in the new sentence. `new_plural` is True for plurals. Use it only to score.

A score above the cutoff means plural. Try three cutoffs on the `new` words:

1. The average score of the words in `away`.
2. Your repair of `cutoff`. Move it by the average of the `k` changes in score from `home` to `away`, one change per word. It must also work if all `k` words are singular.
3. The control: the same repair, but measured in the third sentence.

Return `[3, 2]`: for each cutoff, the share of new singulars that it gets right, then the share of new plurals.

We fit in each of the eight sentences and read in every other one, after half of the blocks, in GPT-2 and in SmolLM2. (Three of the 60 nouns, such as *tiger*, are two tokens in SmolLM2 or Qwen2.5. We replaced them and fitted new probes.)

**Make a prediction first:** we said that a new word slides all the scores along together. If that's exactly true, one singular word repairs everything. Will it, in GPT-2 and in SmolLM2? If not, which words stay wrong?

<details><summary>Hint</summary>

The cutoff was right at home. What happened to the score of *dog* on the way to the new sentence?

</details>

```bash
python -m research_track.blocks.B03.w14b
```

**Look at the result.** In one row, we gave your function *another* singular noun at home, not the one it reads in the new sentence. What does that row say about what your repair needs from *dog*?

<details><summary>Answer</summary>

![New words that six cutoffs get right, in GPT-2 and SmolLM2](figures/W14b.png)

Take the nouns we fitted the probe on. As we change the sentence, the average singular score and the average plural score move together in both models. At home we set those averages 2 apart. For new nouns in the new sentence, the gap averages 1.7 in GPT-2 and 1.5 in SmolLM2. We changed both the nouns and the sentence, so these gaps alone can't tell us how much the sentence matters.

With one singular word to repair the cutoff, GPT-2 gets 96% of the new words right. In SmolLM2 the average spread within a group is larger. The repaired cutoff gets 97% of the singulars right but only 78% of the plurals. Plural accuracy averaged 85% when the singular word named a living thing and 70% when it named an object. We don't know why.

| New words it gets right | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| The old cutoff | 64% [62, 66] | 57% [55, 59] | 66% [63, 70] |
| Repaired with 1 singular word | 96% [94, 98] | 88% [84, 90] | 88% [85, 91] |
| Another singular word at home | 96% [94, 98] | 88% [84, 90] | 88% [85, 91] |
| A plural word at home | 50% [50, 51] | 52% [51, 52] | 51% [50, 51] |
| Placed with labels | 99% [99, 100] | 96% [94, 97] | 97% [96, 98] |

**Must it be the same word?** No, but it needs the same number. With a singular noun in the new sentence, another singular noun at home does just as well, and a plural one ruins the repair. With a plural noun there, another plural at home gets 97% and 87%, and a singular one 50% and 52%. (A singular noun the probe never saw works as well. The repair gets 96% and 88% of the other 58 new words right.)

**One limit.** After 25 of SmolLM2's 30 blocks, the ranking itself can fail. From *garden* to *king*, the AUC is between 0.58 and 0.83, depending on which nouns the probe was fitted on. At worst, even the best cutoff gets only 60%.

(Qwen2.5 and this limit: `python -m research_track.blocks.B03.w14_models`, not in the notebook.)

</details>

### Bonus · The same question in the catalog

Make a balanced panel of 24 planted facts and 24 foils. The fact signal is shared by four activation coordinates.
Add a template offset and a separate rendering-style offset, both orthogonal to the fact direction. Fit one reader
using the first coordinate and another using all four coordinates. Fit on two small offsets for each nuisance, then
present the same facts under new offsets. Unchanged panel IDs keep the fact-statement comparison paired.

**Make a prediction first.** Both nuisance offsets shift to 2.6. Does the first coordinate still rank every fact above
every foil? Compare a frozen cutoff of zero with a cutoff at the shifted panel's unlabeled mean score. Then predict
whether equal-length edits along the fact and nuisance directions have the same effect on the population reader.

<details>
<summary>Compare thresholds, readers and the equal-norm intervention</summary>

| Panel of the same 48 labels | First coordinate, frozen cutoff | First coordinate, recentered | Population correct | Worst population signed margin |
|---|---:|---:|---:|---:|
| Nearby template and style | 48 | 48 | 48 | 0.800 |
| New template | 24 | 48 | 48 | 0.814 |
| New style | 24 | 48 | 48 | 0.822 |
| Both shifted | 24 | 48 | 48 | 0.835 |

The lowest fact score exceeds the highest foil score by 0.967 in every panel. The two nuisances add a common
offset to the first coordinate across rows, so the scores keep their order even as they cross the frozen cutoff.
Subtracting the unlabeled mean score restores 48/48 in this balanced panel. That control calibrates on the evaluation
batch and depends on its composition. The population reader uses its frozen weights and cutoff on every panel.

On the jointly shifted panel, removing the fact projection moves the mean signed fact margin from 0.994 to 0.0004.
Subtracting an equal-length template edit on each row leaves the mean signed margin at 0.994 and lowers the mean
template readout from 2.596 to 1.573. This is a causal intervention on the synthetic activation readout, whose
generative directions are known. With shift 0.6 the same seed's frozen one-coordinate score is 43/48 on either
single shift and 28/48 on the combined shift. Recentering reaches 48/48 on each panel. The experiment keeps the
facts fixed and tests template-family shifts in the synthetic world.

</details>

**Try it yourself.** Set `--shift 0.6` keeping the same seed. Compare separate and composed shifts before and after
recentering. Then keep the offset fixed and change the fraction of facts and foils used to estimate the mean.
Which part of the mean would now reflect class prevalence?

## W15 · Does the representation have to be linear?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

GPT-2 tells a word where it stands by adding one of 1,024 learned vectors, its **position embedding**. A linear probe can read the place back. Between the positions it was fitted on, it's off by 0.6 words on average and 3.2 at most. So there is a straight direction that means "earlier". Do GPT-2's own heads use it?

We ask three heads of the first block, 0.3, 0.4 and 0.7. For 91% of the words, their largest attention falls on one of the last three, counting the word itself. Take *operations* in *Learn essential linear algebra concepts like matrix operations*, at place 640 of a course page. It makes head 0.7 look 2 words back. Give it the position embedding from 200 places earlier, and the head looks 70 words back. (We count tokens and call them words.)

That is a genuine move. Can a simpler edit do the same? The 1,024 vectors draw a smooth curve, and we describe it with a straight line and one wave that repeats after 550 positions. The heads may follow the line, as the probe does. They may follow the wave. Or they may need both.

**Your move.** Write `line_and_wave(embeddings, here, shift, period)`.

- `embeddings` is `[1024, 768]`. Row `p` is the vector GPT-2 adds at place `p`.
- `here` is `[word]`, the places of the words we edit, and `shift` is −50 for "50 words earlier".
- `period` is 550. We tried every tenth period from 300 to 1,200, and this wave fits best.

Give every place `p` four features: a 1, `p` itself, and the cosine and sine of `2πp / period`. Fit all 768 coordinates to them in one least-squares fit. Then return two `[word, 768]` tensors: what the **line** (the `p` feature) adds when you go from `here` to `here + shift`, and what the **wave** (cosine and sine) adds.

We add one part, or both, to the asking word's position embedding. Only its query sees the edit. The score is the share of the genuine change that this makes in the heads' attention, measured with the **KL divergence**: 0% is no better than no edit, 100% is the genuine move, and a negative score is worse than no edit.

**Make a prediction first:** add only the line, or only the wave. Which reader notices which? And how much of the genuine change does each part make in the heads?

<details><summary>Hint</summary>

`torch.linalg.lstsq(features, embeddings.double()).solution` is `[feature, 768]`. Multiply some columns of the change in the features by the matching rows.

</details>

```bash
python -m research_track.blocks.B03.w15
```

**Look at the result.** The wave is also the longest part of the step. Which rows tell you whether that's why the heads follow it?

<details><summary>Answer</summary>

![How much of the genuine change each edit makes in the probe and in the heads](figures/W15.png)

Tell *operations* that it stands 200 places earlier, but only with the line. The probe believes it (that's mostly arithmetic), and head 0.7 still looks 2 words back. With only the wave, the probe notices nothing, and head 0.7 looks 70 words back, as after the genuine move.

The heads' share of the genuine change, in 12 texts of random common words:

| What the word gets | Told 50 earlier | Told 200 earlier |
|:--|--:|--:|
| The line | 2% [2, 3] | 5% [5, 5] |
| The wave | 96% [96, 96] | 97% [97, 98] |
| No step, but attention spread evenly | far below 0% | 91% [91, 91] |

**Mind the last row.** Told 200 earlier, the unedited heads are so far off that even looking everywhere equally gets 91%. That's the fraction of the KL divergence the edit removes. How much attention actually overlaps? At each position take the smaller of the two attention weights, then sum over positions. Here's how much overlaps with the genuine move: 64% with the wave, 15% when spread evenly, and 0% with the line.

**Is the wave just the longest part?** No. Told 50 earlier and cut to the length of what it leaves over, it still makes 70%. What it leaves over makes 14%, and a random step of that length −9%. (Told 200 earlier it's 40%, 12% and 6%, but none of the three puts even 1% of the attention on the right words.)

On course pages, too, the three heads together get at least 93% from the wave and at most 31% from the line, in each of four groups of places. (Head 0.5 is different: at −50 it gets 60% from the line and 40% from the wave.)

</details>

**Make a second prediction:** so far, the line hardly helped the heads. Now tell a word that it stands exactly one period earlier, 550 places. The wave is back where it was, so its step is zero. Will the heads notice the genuine move? And the line alone?

```bash
python -m research_track.blocks.B03.w15 --period
```

<details><summary>Answer</summary>

![How much attention lands on the right words with only the line, only the wave, and both, for steps from 50 to 650 places](figures/W15_period.png)

Yes, and now the line does the work. This figure shows attention overlap. At −550, 0% of the attention lands on the right words, without an edit and with the wave. With the line it's 69%. (Spread evenly, it's 10%.) A typical word makes head 0.7 look 1 word back without an edit, 442 after the genuine move, and 452 with only the line.

To the wave, two places one period apart are the same. The line tells them apart. So does the representation have to be linear? Partly: these heads use a line for the coarse place and a wave for the fine one. Only both together get more than half of the attention right for every step.

(Between places 570 and 670, the line helps less: from 41% to 60%.)

</details>

**Break it.** This version averages the step over the whole table, as you might to get a clean steering vector. Which of the two readers will notice?

<details><summary>Help - what should I see?</summary>

Only the heads. Add both parts and the probe still says −50, but the heads make less than 10% of the genuine change in random words. The line's step is the same everywhere, so averaging keeps it. The wave's step changes from place to place, so averaging wipes it out. For these heads, "earlier" isn't one direction.

</details>

### Second exercise · Who tells a head where to look?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

GPT-2's head 4.11 puts 0.97 of its attention on the previous word. (The IOI paper lists it as a previous-token head, with 2.2: see [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md).) Take the asking word's position embedding away, and it's still 0.90 on random words and 0.51 on course pages. So what else tells the head where to look?

SmolLM2 and Qwen2.5 have such heads, too, but no table of positions. Every block turns the queries and keys instead, each pair of coordinates by the word's place times its own speed. So a query and a key match by how far apart they stand.

We'll tell two lies that point at the same wrong word, the one 4 back:

- **Lie A.** In every block, the asking word believes that it stands three places earlier. From there, the word 4 back is the previous one.
- **Lie B.** In all blocks before the head, the nearest three words are hidden from the asking word. The word 4 back is then the latest one it has met. The head itself sees every word again.

**Your move.** Write `two_lies(ask, back)`, where `back` is 4. You ask one head at a time, and `ask` does the work inside the model:

- `ask()` returns the head's attention as `[text, asking word, words back]`. Entry 1 of the last dimension is the previous word, and entry 0 is the asking word itself.
- `ask(own=-1)` tells only the asking word that it stands one place earlier, and `ask(others=-1)` tells only all the other words.
- `ask(hide=[1, 2])` hides the two nearest words from the asking word, in all blocks before the head.

Make four runs: the truth, lie A, lie B, and a control for lie B. The control hides as many words, but none of the nearest `back - 1`. Which ones is up to you. Return `[4, 2, text]`: for each run, every text's average attention on the previous word, then on the word `back` back.

We choose the five strongest previous-word heads of each model on other texts.

**Make a prediction first:** which lie does head 4.11 of GPT-2 follow? And the strongest heads of SmolLM2 and Qwen2.5?

<details><summary>Hint</summary>

Suppose you stand at place 100 and believe that you stand at 97. Which word do you take for your left neighbor?

</details>

```bash
python -m research_track.blocks.B03.w15b
```

**Look at the result.** Under lie B, head 4.11 sees all words again and still picks the wrong one. What could the earlier blocks have told the asking word? How would you test that? Decide, then run our test:

```bash
python -m research_track.blocks.B03.w15b --second
```

<details><summary>Answer</summary>

![Attention on the word four back after each lie, in three models](figures/W15b.png)

The models split. Under lie A, the best heads of SmolLM2 and Qwen2.5 put 0.89 and 0.92 of their attention on the word 4 back. GPT-2's head 4.11 doesn't notice: it keeps 0.97 on the previous word. Under lie B, it's the other way around. Head 4.11 has 0.27 left on the previous word and puts 0.45 on the word 4 back, while the other two keep 0.90 and 0.95 where they belong. The control hardly changes anything. (This is on eight texts of random words with 16 asking words each, as in the figure. On course pages, lie B moves head 4.11 further, to 0.09 and 0.64.)

The next four heads of SmolLM2 and of Qwen2.5 do the same. In GPT-2, heads 6.8 and 5.6 follow lie B, too. Of the 0.51 and 0.39 they normally put on the previous word, 0.09 and 0.02 are left, and the word 4 back gets 0.40 and 0.35. Heads 2.2 and 3.7 follow neither.

**What did the earlier blocks tell head 4.11?** Something about *which* word came last. Keep lie B, and change what the head sees in the previous place:

| Under lie B, the previous place holds | Previous | 4 back |
|:--|--:|--:|
| its own word | 0.27 | 0.45 |
| a copy of the word 4 back | 0.87 | 0.08 |
| a copy of the word 8 back | 0.24 | 0.46 |

With a copy of the word 4 back, the head mostly comes back. (Head 5.6 hardly does: 0.14.) So it wasn't just told "4 back". It looks for a certain word, nearby.

**Where does lie A work?** Inside the head that we measure. GPT-2 adds the place once, at the input, but the other two bring it in again in every block. Told only to the blocks before the head, the lie puts 0.00 in both models on the word 4 back. Told only in the head's own block, it's 0.88 and 0.93.

**Too small a lie for GPT-2?** Told 50 places earlier, head 4.11 still puts 0.93 on the previous word. Told 200 earlier, it's 0.55 on random words and 0.93 on course pages.

</details>

**Break it.** This version tells the lie to every word, not only to the asking one. What will you conclude about SmolLM2's head?

<details><summary>Help - what should I see?</summary>

That places don't matter to it: lie A now leaves 0.92 on the previous word. But when all words move together, no distance changes, so there was nothing to notice.

</details>

### Looking back · Five claims, five experiments, five rivals

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

No code this time. Each week ended with a claim, and each claim has a rival: another story that fits most of what you saw. For every claim, find the experiment that supports it and the rival that this experiment rules out. One experiment is left over.

| Claims | Experiments, shuffled | Rivals, shuffled |
|:--|:--|:--|
| **W11** Erasing GPT-2's largest coordinate hardly matters | **A** Keep the direction, rank new nouns with it, and only then move the cutoff | **1** The information is gone |
| **W12** GPT-2's neurons that read alike cancel each other | **B** Fit a probe that reads the place to within a word | **2** Any edit that small is harmless |
| **W13** The probe remembered the nouns | **C** Push every state equally far in a random direction | **3** The wave is just the longest part |
| **W14** The number is still there, but the cutoff has moved | **D** Hold out both forms of a noun | **4** Any two neurons would do |
| **W15** For small steps, three heads read the wave | **E** Cut the wave to the length of what it leaves over | **5** The probe learned a rule that fits new nouns, too |
| | **F** Delete one of each pair, or both. Do the same with unrelated neurons | |

Then take the claim that you chose in W05. (None yet? Use one of these five.) Suppose it turns out true. What is the simplest other story that would explain it? Write down a result that would make you side with that story.

<details><summary>Answer</summary>

| Claim | Experiment | Rival it rules out | A result that would have favored the rival |
|:--|:--|:--|:--|
| W11 | C | 2 | The random push does as little damage as erasing the coordinate |
| W12 | F | 4 | For unrelated neurons, too, deleting both does less damage than deleting one |
| W13 | D | 5 | The probe still names the right coin for nouns it never saw |
| W14 | A | 1 | The AUC is near 0.5, and the cutoff fitted on familiar nouns gets only half the new ones right. Neither the ranking nor that cutoff works on new nouns in this direction. |
| W15 | E | 3 | Cut to that length, the wave does no more than the rest of the step |

Could the same scores still tell you the number in that W14 example? Imagine both singulars score 0 while the two plurals score −4 and +4. Our cutoff search picks 2. Now try four new words. Both singulars still score 0, but the plurals score −1 and +1. The cutoff calls every word singular and the AUC is 0.5. You can still pick out every plural by asking whether the score is more than half a unit from zero.

B is left over. It shows that a straight line through the states can tell the place. It doesn't show that any head uses that line. The step of one whole period did that. Up to 200 places, the heads hardly noticed the line.

</details>

**Now build your simpler story.** Take half an hour, in place of the bonus below. Start from the code of the week that your claim comes from. Use the examples that gave you the idea to build both stories. Give them the same cases and count how far each gets. For W30 reserve **fresh families of examples** whose outcomes you haven't seen or used, even in a course average. Keep variations of one example together. If all the results are already public to you, write a recipe for generating new cases and leave it unrun.

Here are three rivals you've met.

- the word's own vector, before any block has run (W01)
- a push of the same size in a random direction (W11)
- labels dealt out by coin flips (W13)

Does the simple story get as far as your claim? Then you've found out early. In W30 you'll look for a case where the two disagree.

**Working with sound and video?** In place of the random push, try this rival. Could it be easier to recover a picture from audio states than a sound from visual states simply because one stream gets more chances to read the other?

A clip shows a red square and plays a bell, then shows a blue circle and plays a different bell. In this example the order is `V1 A1 V2 A2 question`. Each frame shares its time coordinate with the **first** audio token in its segment. Inside a frame the patches can read each other. Across blocks, a query can read earlier keys only. Ignore the separators and the final question. Count one opportunity per source block and receiving block, however many tokens they contain.

**Predict before counting.** Draw two grids with source segment down the side and receiving segment across the top. In one, a visual key supplies an audio query. Reverse those roles in the other. How many of the four squares can you mark in each? What if you kept the very same time coordinates but put sound first in every pair?

<details><summary>Check the two grids and take a rival to W30</summary>

| Source → reader | Segment 1 → 1 | 1 → 2 | 2 → 1 | 2 → 2 |
|---|---|---|---|---|
| Vision → audio | yes | yes | no | yes |
| Audio → vision | no | yes | no | no |

For K nonempty pairs, frame i can supply sound segments i through K, while sound i can supply only frames i+1 through K. Summing gives K(K+1)/2 against K(K−1)/2. Swapping the order reverses the counts. With two segments, keep only strictly positive lags and both directions get just one opportunity. With one segment there is no matched comparison.

From the repository root run `python -m research_track.labs.omni_mask --frames 2`. Try `--audio-first` as a hypothetical ordering. Compare with [NEO-Omni, Figure 4 and equations 6–7](https://arxiv.org/html/2612.46057v1#S2.SS1). The grid counts allowed connections. A head can put almost no weight on an allowed key.

For W30, reserve whole recording families before inspecting results. Record what you expect if access explains the gap and what would point to learned specialization. Which earlier state must stay fixed when you replace the first audio block?

</details>

Or has another result caught your eye since W05? Change your question now, and start with its simplest rival. ([The whole path](../../guides/thesis.md))

### Bonus · The same question in the catalog

Represent a periodic catalog attribute as a point `(cos θ, sin θ)`. Fit two global scalar angle readers on the same
four positions, once with targets in `[−180°, 180°)` and once with targets in `[0°, 360°)`. Also fit a local scalar reader
from four nearby positions. For a fourth reader, use the four global positions again and fit two outputs to
`(cos θ, sin θ)`, then measure the signed angle between the predicted directions.

Pick a development angle by maximizing the absolute disagreement between the two global scalar readers over
109°, 117°, and 127°. Each has a prespecified distinct test neighbor, respectively 112°, 120°, and 130°. Evaluate
all readers on that same selected neighbor.

**Make a prediction first.** Which readers will report forward motion after a +10° edit? Could relabeling the
same training states change the sign? Predict the angular change for an equal-length radial edit.

<details>
<summary>Follow one edit through both angle conventions</summary>

The development rule selects 127° and fixes the test point at 130°. Degrees below refer to signed change from that
point, and edit length is in activation units.

| Edit | Length | Global scalar [−180°, 180°) | Global scalar [0°, 360°) | Local scalar | Fitted circular | True circular |
|---|---:|---:|---:|---:|---:|---:|
| Self | 0.0000 | 0.00° | 0.00° | 0.00° | 0° | 0° |
| Forward | 0.1743 | −22.19° | +22.19° | +10.03° | +10° | +10° |
| Backward | 0.1743 | +21.85° | −21.85° | −10.34° | −10° | −10° |
| Radial | 0.1743 | +1.93° | −1.93° | +1.80° | 0° | 0° |

The two global scalar fits assign different numbers to the same training states. Their forward readings switch sign
when the angle convention changes. The local fit approximates the tangent near this test point and also responds
to the radial edit, which keeps the angle fixed. Cosine and sine are unchanged by a full turn. Fitting those two
coordinates and reading signed motion with the cross and dot products recovers the angle changes in this toy.
The input already lies in the same cosine–sine plane as the targets, so the fit learns that plane's identity map.

</details>

**Try it yourself.** Run `--edit 5` and compare the angle error and the radial effects at the new length. Then use
`ring_change` to move from 175° to −175°. Compare signed circular motion with ordinary subtraction before claiming
that a reader moved the code the wrong way.
