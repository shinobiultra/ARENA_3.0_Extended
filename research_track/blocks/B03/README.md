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

Work in the [exercises notebook](Geometry-in-GPT-2_exercises.ipynb) and compare with the [solutions notebook](Geometry-in-GPT-2_solutions.ipynb). Everything runs on a CPU. On our very busy laptop, with four threads, an exercise took between a quarter of a minute and two and a half minutes. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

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

"The state after four blocks" is the residual stream once four of GPT-2's twelve blocks have run. Brackets show 95% bootstrap intervals. For damage and attention we resample texts, for write cosines we resample neuron pairs, and for probe accuracy we resample nouns or the sentences used to fit the probe. These ranges describe the models we ran, and no others.

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question in a synthetic catalog where we planted the answer. The catalog has five attributes, more than its two-coordinate code can hold on separate axes. The bonus studies train a small reconstruction model and need only Python and NumPy. Each command takes under a second. Find “Which geometry did training buy?” in the [Anthropic reading guide](../../guides/anthropic.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B03.geometry > /tmp/arena-b03.json
python -m research_track.blocks.B03.geometry --seed 11 > /tmp/arena-b03-seed11.json
python -m research_track.blocks.B03.geometry --shift 0.6 --edit 5 > /tmp/arena-b03-controls.json
```

Open the matching `W11`–`W15` key in the JSON after you make each prediction. Unless noted, the bonus tables use seed 3. Every bonus comparison uses synthetic inputs, so an independent draw from a generator tests transfer within that constructed world.

## W11 · When is an axis special?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 reads *The library opens at nine*. After six of its twelve blocks, the state at *nine* is a list of 768 numbers, and 654 of them lie between −3 and 3. Coordinate 447 is 32. It holds 17% of this state's squared length, and 18% over all words together.

What happens if we erase it? That could hurt more than other changes of the same size, just as much, or less.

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

Every dot moves the states equally far. Erasing 447 does 0.7 [0.6, 0.8] damage, and a random push does 33.0 [30.0, 36.4], almost 50 times more. None of 25 random directions and 25 other coordinates does less than 23.

It isn't the length. *Doubling* 447 makes the states longer, too, and costs 2.0. A random push that we scale back to the old length still costs 33.9.

**Large and needed.** Coordinate 64 is the second largest, −28 at nearly every word. Erasing it costs 13.7. (It's 31 in the figure, where every dot moves as far as 447.) Setting it to its average over other texts costs 0.3. So erasing does two things: it removes what differs between words, and it moves the state away from its usual place. For 64, the second does nearly all the damage.

**What does that say about axes?** Rotate the residual stream of the model in [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md), with every reader and writer, and nothing changes. That model has no LayerNorm. GPT-2 has one, and it treats every coordinate on its own. Rotate GPT-2's states at random, and the largest share falls from 18% to 0.7%. Why training made 447 so large is open. A [study](https://transformer-circuits.pub/2023/privileged-basis/index.html) provisionally blames the optimizer, Adam, and rules out LayerNorm.

Before you call an edit harmless, compare it with one of the same size.

</details>

**Break it.** This version *erases* the random direction, too, instead of pushing along it. Which looks more important now, coordinate 447 or a random direction?

<details><summary>Help - what should I see?</summary>

447 does. Erasing it still costs 0.7, and erasing a random direction costs 0.2 on average. But a state has very little along a random direction, so that edit moves it by only 2.4, against 34 for 447. Both "erase one direction", but that isn't a fair comparison.

</details>

### Second exercise · Can the weights tell you which coordinate is a harmless giant?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

We had to erase 447 to learn that it's harmless. But the reason must be in the later layers, and we have their weights. Can you skip the run?

Before a layer reads the state, its LayerNorm multiplies every coordinate by a learned **gain**. Then come the layer's weights. (SmolLM2's RMSNorm has gains, too.) The coordinates that are read weakly could be the giants. They could be small, because nobody needs them. Or size has nothing to do with it.

**Your move.** Write `reading_strength(readers)`. No text, no states, only weights.

- `readers` is a list with one pair for every later attention layer and MLP, and one for the unembedding.
- A pair holds a `gain`, `[width]`, and `weights`, `[width, outputs]`. This reader turns a state `x`, `[width]`, into `(gain * x) @ weights`.

Make one coordinate larger by 1. The length of the change in the output is the reader's strength for this coordinate. Divide each reader's strengths by their median, so that a typical coordinate has 1. Then combine the readers: average the squares and take the root. Return `[2, width]`: first with the readers as they are, then the control, with every gain set to 1.

You get the readers in the second half of GPT-2 and of SmolLM2. Then we run the models, look up how large each coordinate is, and erase the largest one.

**Make a prediction first:** take the three coordinates that GPT-2's later layers read least. Are they among the largest of the 768, among the smallest, or anywhere? And if a model reads its largest coordinate least, is it harmless to erase?

<details><summary>Hint</summary>

If only coordinate `i` changes, which part of `weights` matters? What does the gain do to that part?

</details>

```bash
python -m research_track.blocks.B03.w11b
```

**Look at the result.** Find SmolLM2's coordinate 17 in the figure, then in the table of damages. What did the weights get right about it, and what didn't they tell you?

<details><summary>Answer</summary>

![How strongly each coordinate is read, and how large it is late in the model](figures/W11b.png)

**The weights find giants.** Three of GPT-2's coordinates stand apart: 447 and 481 with a strength of 0.18, and 373 with 0.21. The next one has 0.54. After 11 blocks, these three are the largest of all 768, with 19% to 21% of the squared length each. The gains do most of it: set them to 1, and 447 has 0.85.

SmolLM2 reads 17 least (0.72). After 15 blocks that's coordinate number 170 by size. After 27 blocks it's the largest, with 45%.

**They don't tell you which giants are harmless.** Now with Qwen2.5:

| Coordinate | Reading strength | Erase it | Random push, equally far |
|:--|--:|--:|--:|
| GPT-2's 447, after 6 blocks | 0.18 | 0.7 [0.6, 0.8] | 33.0 [30.0, 36.4] |
| SmolLM2's 507, after 15 | 0.90 | 15.3 [13.8, 16.8] | 93.7 [85.2, 102.5] |
| SmolLM2's 17, after 27 | 0.72 | 99.1 [83.8, 115.5] | 103.7 [95.2, 113.8] |
| Qwen2.5's 490, after 12 | 0.14 | 2.7 [2.4, 3.1] | 20.7 [18.3, 23.1] |
| Qwen2.5's 490, after 22 | 0.14 | 208 [181, 234] | 97.2 [90.2, 104.5] |
| Qwen2.5's 570, after 12 | 1.34 | 521 [421, 617] | 8.8 [7.6, 10.3] |

17 and 490 are read least, yet late in the model erasing them costs as much as a random push, or twice as much. One suspect: RMSNorm divides by the length of the state. By then 490 holds 57% of the squared length. Erase it, and everything else comes out about 50% larger. 507 costs far less than a push, but 104 coordinates are read less.

And 570 holds only 8% of the squared length. A gradient wouldn't warn you: push the states along 570 by 5% of a typical length, and it does about as much as a random direction. Erasing it is a longer step, and the predictions fall apart. So "large" and "important" come apart in both directions.

For ordinary coordinates, the weights say little. The 25 others from the first exercise have strengths from 0.94 to 1.06, and that hardly predicts their damage (rank correlation +0.13).

**Is this luck?** We noticed the pattern in GPT-2, SmolLM2 and Qwen2.5, so those can't test it. Then we opened three more models, where a random guess hits the largest coordinate once in 1,024 tries or more. In GPT-2 Medium and in Qwen3 1.7B, the three least-read coordinates are the three largest late in the model. In Gemma 3 1B, the least-read one holds 92% of the squared length.

This takes no text and no gradient, so use it to find coordinates worth a look. To call one harmless, run the model.

(Qwen2.5 and the three extra models: `python -m research_track.blocks.B03.w11_models`, about 15 minutes, not in the notebook.)

</details>

### Bonus · The same question in the catalog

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

A neuron's input weights are the direction it **reads**. They decide which states make it fire. Its output weights are what it **writes** to the state. Two neurons that read the same could be spare copies. They could use one clue for two jobs. Or they could work against each other.

**Your move.** Write `partners(read, bound)`, which pairs up neurons by what they read.

- `read` is `[3072, 768]`, one row for each neuron of a block. A row holds the neuron's input weights, with the LayerNorm before the MLP folded in. Rows have different lengths.
- Two neurons are **partners** if each is the other's closest neuron by cosine similarity, and that cosine is above `bound`.

Return a `[pair, 2]` tensor of row numbers, with every pair listed once.

We run your function on blocks 2 to 11 with a bound of 0.7. Then we compare what partners write, and delete some. A deleted neuron gives its average output, taken from other texts, at every word (**mean ablation**). The **damage** is 100 times the KL divergence between the old and the new next-word probabilities, on 12 texts that GPT-2 wrote itself.

**Make a prediction first:** There are 106 such pairs. Delete one neuron of each pair, picked by a coin, or delete both. Which hurts more?

<details><summary>Hint</summary>

`cosine.max(dim=1)` returns the highest value in each row and where it is. If `partner[i]` is the closest neuron to `i`, then `partner[partner]` tells you who your partner would pick.

</details>

```bash
python -m research_track.blocks.B03.w12
```

**Look at the result.** Two of the bars delete equally many neurons. Which two, and what is the only difference between them?

<details><summary>Answer</summary>

![What paired neurons read and write, and the damage when they are deleted](figures/W12.png)

The first two bars both delete 106 neurons. Take one from each pair, and the damage is 10.5 [6.5, 15.2]. Take complete pairs, and it's 1.8. Deleting all 212 does 3.7 [2.8, 4.5].

The left panel suggests why. Neurons that read the same direction mostly write *opposite* ones. The cosine of what partners write is −0.61 on average, and it's below −0.3 for 91 of the 106 pairs.

At *calls*, 1554 raises the score of *for* by 8.0 over the average word, and 270 lowers it by 6.7.

| Block 10 | Chance of *for* |
|:--|--:|
| Nothing deleted | 98.5% |
| Without 1554 | 2.2% |
| Without 270 | 100.0% |
| Without both | 97.9% |

Delete 1554 alone and you'd call it essential. Delete both and you'd call them useless. (We picked an easy pair.)

**Is it the pairs, or just these neurons?** Two controls:

| Damage | One of each pair | Half of the pairs, complete | All pairs |
|:--|--:|--:|--:|
| True partners | 10.5 | 1.8 | 3.7 |
| The same neurons, partners mixed up | 7.3 | 6.5 | 3.7 |
| Unrelated neurons that write about as much | 1.6 | 1.6 | 3.3 |

Mix up who belongs to whom, and a complete pair no longer protects: 6.5 instead of 1.8. Now both of its neurons leave a true partner behind with nobody to cancel it. That's why both numbers in this row stay high.

We skipped blocks 0 and 1 after seeing that partners in block 1 hardly write opposite directions (−0.14). With both blocks back, it's 17.9 for one of each pair against 8.9 for all. We don't know why training leaves neurons that cancel. Suppose one of the two needs a stronger signal to fire. What does GELU(x) − GELU(x − 1) look like?

If you delete neurons one at a time, ask who was holding them back.

</details>

**Break it.** This version forgets that every neuron is most similar to itself. What will it say about neurons that read the same direction, and would you have believed it?

<details><summary>Help - what should I see?</summary>

We run it on block 2 only. It finds 3,072 pairs, each neuron with itself, and the cosine of what they write is exactly +1. "Neurons that read the same write the same" is what most people expect. But the function finds just as many partners in the shuffled weights, and deleting one of each pair does exactly the same damage as deleting both. Of course: it's the same neuron.

</details>

### Second exercise · Do neurons with a gate work against each other, too?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

A neuron in SmolLM2 or Qwen2.5 reads the state `x` twice. It adds `silu(gate @ x) * (up @ x) * down`. The **gate** decides whether it opens (SiLU is close to GELU), `up` reads a value, and `down` is what it writes. So we pair neurons by their gates, nearly the same or nearly opposite. In GPT-2, 31 pairs read opposite directions, and they write opposite ones, too (−0.61).

With gates, either kind of pair could work against each other. Or neither: the value can be negative, so one neuron can already push both ways.

**Your move.** Write `net_sign(up, down, pairs, strangers)`. When the gates of two neurons are open, do they push the state the same way or opposite ways?

- `up` and `down` are `[neuron, width]`, the weights of one block.
- `pairs` is `[pair, 2]`, row numbers of neurons that belong together.
- `strangers` is `[pair]`, one random other neuron for each pair.

Give each pair one number: +1 for always the same way, −1 for always opposite ways, and about 0 if they read unrelated values or write unrelated directions. Return `[2, pair]`. The second row is the control: each pair keeps its first neuron and gets the stranger as its second.

There's a catch. You can change the weights of a neuron without changing what the neuron does. Then your number has to stay the same, too.

**Make a prediction first:** which pairs in SmolLM2 push opposite ways: those with the same gate, those with opposite gates, both, or neither?

<details><summary>Hint</summary>

Two minus signs cancel. Where could you put them in `(up @ x) * down`?

</details>

```bash
python -m research_track.blocks.B03.w12b
```

**Look at the result.** The figure shows your net sign and the plain cosine of what two neurons write (`down`). Where they disagree, which one do you trust? What could you change in the model to find out?

<details><summary>Answer</summary>

![The cosine of what two neurons write, and their net sign, for every pair](figures/W12b.png)

Multiply `up` and `down` of a neuron by −1 and it does the same as before. We did that to half of all neurons in SmolLM2, and the damage is 0.000. (Flip only `down`, and it's 1,456.) But the write cosine moves, from +0.07 to +0.15. It depends on a choice that means nothing, and that's why its dots for opposite gates fall into two clumps. Multiply it by the cosine of the two `up` rows, and the choice cancels: the net sign stays at −0.40.

| Net sign | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| Same input or gate | −0.61 [−0.72, −0.54], 106 pairs | +0.02 [−0.03, +0.07], 28 pairs | −0.04 [−0.08, −0.01], 107 pairs |
| Opposite inputs or gates | −0.61 [−0.68, −0.47], 31 pairs | −0.40 [−0.53, −0.10], 39 pairs | −0.27 [−0.35, −0.10], 79 pairs |

(GPT-2 has no `up`, so there it's the write cosine.) Only opposite gates come with opposite pushes: 29 of SmolLM2's 39 pairs are below −0.3, and one is above +0.3. Strangers get 0.00. Shuffle the gates, and no pairs are left.

**What does such a pair do?** SiLU(z) − SiLU(−z) = z. So an exactly opposite pair has no gate left: one neuron takes over where the other closes, and together they add `(gate @ x) * (up @ x) * down`. SmolLM2's pairs go some of the way. This formula explains 85% of the variance in what one neuron writes, and 92% for the pair (medians). It fits the pair better in 28 of 39 cases, but in Qwen2.5 only in 33 of 79.

**Does it hurt to split them?** Not like in GPT-2. We used a looser bound of 0.5 in SmolLM2, to get enough pairs. With opposite gates, one of each pair costs 6.0 [4.7, 7.2] and half of the pairs, complete, 5.0 [3.8, 6.1]. With the same gate, it's 16.7 [12.3, 21.0] and 15.4 [11.6, 19.1]. So it hardly matters who belongs to whom. That fits: the same-gate pairs don't push opposite ways, and where one gate opens, its opposite closes. There's little to cancel.

**One limit.** SmolLM2's 39 opposite pairs come from 4 of its blocks, 19 from a single one. That's why the interval is wide.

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

Now a question that means nothing. We flip a coin for each of 198 nouns. *Dog* gets heads, *knife* gets tails, and *dogs* always shares the coin of *dog*. Can a probe name the coins of words it never saw? It can't, because coins mean nothing. Or it can, and we should worry. Or it depends on what "never saw" means.

[0.6](../../../chapter0_fundamentals/instructions/pages/06_[0.6]_How_to_Know_When_an_Interpretability_Result_Is_Fake.md) uses the same kind of random labels in part 3. This week asks which rows count as new. We put every noun, singular and plural, at the end of ten sentences and hold out three things.

| Held out | What the probe has seen when it meets *dogs* |
|:--|:--|
| A sentence | *dogs* and *dog*, in the nine other sentences |
| A token | never *dogs* |
| A noun | neither *dogs* nor *dog* |

**Your move.** Write `outside_scores(states, labels, groups, fit)`. It scores every row with a probe that never saw a row of the same group.

- `states` is `[row, 768]`. A row is one noun form in one sentence, 3,960 in all, and holds GPT-2's state at the noun after six blocks.
- `labels` is `[row, label set]`, all +1 or −1. There are 20 columns for 20 rounds of coin flips, and one for living or not.
- `groups` is `[row]`, an id for the row's sentence, token or noun. Ids are names, such as vocabulary ids, so they don't count up from 0.
- `fit(states, labels)` trains one probe per column on the rows you give it. It returns a function that takes states and gives scores, `[row, label set]`. A score above 0 is a guess of +1.

Deal the groups at random into ten folds. For each fold, train on all the other rows and score the fold. Return the scores in the shape and order of `labels`.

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

Whether the probe had seen the same word in another form. Here it's 83% [81–85], for tokens it has never seen and labels that mean nothing. GPT-2 gives *dog* and *dogs* similar states, so a probe that learns the coin of one usually knows the other.

Only the last exam exposes the coins. It's the same in two other models:

| Right guesses | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| Coins, new sentence | 96% | 89% | 88% |
| Coins, new token | 83% [81–85] | 79% [78–81] | 78% [76–80] |
| Coins, new noun | 50% | 48% | 49% |
| Living or not, new noun | 99% | 99% | 99% |

**Do the words need to look alike?** No. We gave one coin to each of 45 pairs such as *car* and *automobile*. Hold out tokens again, and the probe names the right coin 76% [71–80] of the time. But GPT-2 with random weights gets 50% on new tokens. Only training tells it that *dog* and *dogs* belong together.

**One limit.** The 99% holds for kinds the probe has met. Trained on animals and things, it calls only 16% of the people living. Part of that failure is the cutoff at 0, and W14 is about that.

A new token isn't a new word, and a new word isn't a new kind. Before you call something held out, ask what the probe already knows that gives it away.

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

Has GPT-2 picked up German genders? Does it know something else that goes with them, such as size or material? Or is it only the split again? To find out, you need labels that mean nothing and are like the real ones in every other way.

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

**Look at the result.** *Shop* and *store* are two of our nouns, and both are *der Laden*. Is a new noun new enough? What would you hold out instead?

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

It was the split. Hand the articles to random other nouns, and the probe does as well on new tokens as with the real ones. It never needed German. It saw *door* with *die*, and *doors* is like *door*. Hold out both, and it says *das*. On new nouns, it does no better than always saying the most common article.

If the probe has seen *shop*, *store* isn't new. So hold out whole German words, and it's 31% [24–38] in GPT-2.

In SmolLM2 and Qwen2.5, the real articles are a few points ahead of the shuffled ones on new nouns. That's no better than always saying the most common one, but with fewer than 100 things we can't rule out a trace of German.

**What does a real property look like?** *Living or not* gets 99% on new nouns, and its shuffled labels get 49%. So ask for both: it holds on nouns the probe never saw, and it beats shuffled labels.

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

Now change one word that has nothing to do with the subject: *The dogs near the old river*. The sentence is as long as before, and we read the same position and depth. Maybe the probe doesn't care. Maybe the number is no longer in this state. Or it's still there, and the probe misses it.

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

![Probe scores with eight last words, and verbs that switch after a swap](figures/W14.png)

With *river*, the frozen cutoff gets 50%. The probe calls every subject singular, *cats* and *maps* included. Yet the AUC is 1.00: every plural still scores above every singular. Put the cutoff at the average score and you're back at 100%. GPT-2 never got confused. Of *are* and *is*, it prefers the right one for 100% of the words, in all 24 sentences.

The new word slides all the scores along together, and the cutoff stays behind. The average slides along too. It lands between the two groups because half of our words are plural.

**Is *river* just unlucky?** Partly. With five other deals of the nouns, *door* to *river* scored anywhere from 50% to 90%. The average is steadier: fit in one of the eight sentences, read in another, and the frozen cutoff gets 62% [56–68] over the 56 pairs. The recentred cutoff gets 99%, and the lowest AUC is 0.98.

**Is it only because we read another word?** No. Keep *door* and change the adjective before it, and the frozen cutoff gets 83% over 56 such pairs.

**Would more sentences help?** Often. With a probe fitted on seven sentences together, the frozen cutoff gets 82% on the eighth, but only 50% for *station* and *table*.

**Which word does the verb depend on?** Give one word its state from the sentence with the other number, and let GPT-2 finish. This is **activation patching**, from [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md). The lower panels show how many verbs switch. With *door*, after two blocks only swapping the noun flips the choice (100%), after six it's *near* (48%), after eight *door* itself (84%).

Now find *door* after six blocks: 0%. Our probe reads the number there perfectly, yet the swap switches no verb. In *The dogs that we saw by the road*, two words share the job after six blocks: the noun alone switches 0 of 120 verbs, *that* alone 2, and both together 118.

This relay is GPT-2's own. In SmolLM2 and Qwen2.5, two newer models, the noun alone still switches all 120 *near* verbs after half of the blocks, and 107 and 81 of the *that* verbs. The next word alone never switches more than 10 there. (Swap both, and it's always 120.)

**Could the last word change the verb that early?** Yes. Push its state after six blocks towards the other number (**activation steering**, from [1.3.2](../../../chapter1_transformer_interp/instructions/pages/12_[1.3.2]_Function_Vectors_&_Model_Steering.md)). A verb switches when the margin between the scores of *are* and *is* crosses zero. It starts at 3.8 on average, so we also show how far it moves. All pushes are equally long:

| Direction | Found after | AUC | Margin moves | Verbs that switch |
|:--|:--|--:|--:|--:|
| Plural average minus singular average | 6 blocks | 0.994 | +1.7 [1.3, 2.3] | 3 of 480 |
| The probe's own direction | 6 blocks | 1.000 | +1.9 [1.5, 2.3] | 13 of 480 |
| Plural average minus singular average | 10 blocks | 0.999 | +6.1 [5.1, 7.1] | 475 of 480 |
| The probe's own direction | 10 blocks | 1.000 | +3.7 [3.0, 4.3] | 240 of 480 |
| Random | | | +0.1 [0.1, 0.2] | 0 of 2,400 |

The early directions push the verb the right way, but weakly. At twice the length they switch 228 and 300 verbs, and random pushes 20 of 2,400. And the best reader isn't the best pusher: after ten blocks, the probe's direction ranks the words at least as well as the averages do, but moves the margin only 60% as far. Try `w14.push_verbs(length=30, found_after=6, added_after=6)`, and see which way the verbs turn.

When a probe fails on new text, look at the ranking before you say the fact is gone. When it works, say which cutoff you used and where it came from.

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

The average score repaired the cutoff because half of our words were plural. Suppose that every word you happen to read in the new sentence is singular, and nobody tells you.

You can still read the same words at home. Call the cutoff there 0, and the two averages −1 and +1. Then *The dog near the old door* scores −1.0, and *The dog near the old river* scores −3.4. Can *dog* tell you where the cutoff belongs for *maps*? One word may be too noisy. It may repair the cutoff for singular words only. Or it may be enough.

**Your move.** Write `repaired_cutoffs(direction, cutoff, home, away, other, new, new_plural)`.

- `direction` is `[width]` and `cutoff` is one number: the probe fitted at home, and its frozen cutoff.
- `home`, `away` and `other` are `[k, width]`: the same `k` words in the home sentence, in the new one and in a third one.
- `new` is `[word, width]`: other words in the new sentence. `new_plural` is True for plurals. Use it only to score.

A score above the cutoff means plural. Try three cutoffs on the `new` words:

1. The average score of the words in `away`.
2. Your repair of `cutoff`. It must also work if all `k` words are singular.
3. The control: the same repair, but measured in the third sentence.

Return `[3, 2]`: for each cutoff, the share of new singulars that it gets right, then the share of new plurals.

We fit in each of the eight sentences and read in every other one, after half of the blocks. GPT-2 goes first, then SmolLM2, a newer model with 135 million parameters. (*Tigers*, *crabs* and *torches* are two tokens in one of the newer models. We replaced these nouns and fitted new probes.)

**Make a prediction first:** you read one singular word in both sentences. How many of the new words does your repair get right? How many does the average of 30 singular words get right, and which ones does it get wrong?

<details><summary>Hint</summary>

The cutoff was right at home. What happened to the score of *dog* on the way to the new sentence?

</details>

```bash
python -m research_track.blocks.B03.w14b
```

**Look at the result.** After a repair with one singular word, more plurals than singulars are still wrong. What does that say about how the scores moved?

<details><summary>Answer</summary>

![New words that five cutoffs get right, in GPT-2 and SmolLM2](figures/W14b.png)

In GPT-2, one word is almost enough: 96% of the new words are right. The average of 30 singular words lies among the singulars and calls almost half of them plural. Your repair never asks how many words are plural, only how far the same word has moved.

| New words it gets right | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| The old cutoff | 64% [62, 66] | 57% [55, 59] | 66% [63, 70] |
| Average of 30 singular words | 76% [75, 77] | 77% [76, 78] | 77% [76, 78] |
| Repaired with 1 singular word | 96% [94, 98] | 88% [84, 90] | 88% [85, 91] |
| 1 singular word, read in a third sentence | 68% [65, 71] | 57% [55, 60] | 68% [66, 71] |
| Repaired with 30 singular words | 98% [96, 99] | 90% [85, 93] | 91% [88, 94] |
| Placed with labels | 99% [99, 100] | 96% [94, 97] | 97% [96, 98] |

Qwen2.5 has 494 million parameters. The run with all three models, `python -m research_track.blocks.B03.w14_models`, takes about ten minutes and isn't in the notebook.

One word does less in the other two models. In SmolLM2, singular scores move by −1.1 on average and plural scores by −1.6. So a singular word leaves the cutoff too high, and some plurals stay below it. More singular words hardly help. An even mix does: with 15 singular and 15 plural words, the plain average and your repair both get 99% in GPT-2 and 96% in SmolLM2. They agree almost by construction, since the average of an even mix is where the cutoff was at home.

**One limit.** We read after half of the blocks. After 25 of SmolLM2's 30, one pair of sentences loses the ranking itself (AUC 0.58), and there no cutoff helps.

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

We ask three heads of the first block, 0.3, 0.4 and 0.7. For 91% of the words, their largest attention falls on one of the last three, counting the word itself. In *Learn essential linear algebra concepts like matrix operations*, the word *operations* makes head 0.7 look 2 words back. Now give *operations* the position embedding from 200 places earlier. The head looks 70 words back. (We count tokens and call them words.)

That is a genuine move. Can a simpler edit do the same? The 1,024 vectors draw a smooth curve, and we describe it with a straight line and one wave that repeats after 550 positions. The heads may follow the line, as the probe does. They may follow the wave. Or they may need both.

**Your move.** Write `line_and_wave(embeddings, here, shift, period)`.

- `embeddings` is `[1024, 768]`. Row `p` is the vector GPT-2 adds at place `p`.
- `here` is `[word]`, the places of the words we edit, and `shift` is −50 for "50 words earlier".
- `period` is 550, the wave that fits best among the 91 we tried.

Give every place `p` four features: a 1, `p` itself, and the cosine and sine of `2πp / period`. Fit all 768 coordinates to them in one least-squares fit. Then return two `[word, 768]` tensors: what the **line** (the `p` feature) adds when you go from `here` to `here + shift`, and what the **wave** (cosine and sine) adds.

We add one part, or both, to the asking word's position embedding. Only its query sees the edit. Then we compare the heads' attention with their attention after the genuine move. The **KL divergence** between the two is 0 if they are the same, and it grows when one looks where the other doesn't. An edit's score is the share of this divergence that it removes: 0% is no better than no edit, 100% is the genuine move, and a negative score is worse than no edit.

**Make a prediction first:** add only the line, or only the wave. Which reader notices which? And how much of the genuine change does each part make in the heads?

<details><summary>Hint</summary>

`torch.linalg.lstsq(features, embeddings.double()).solution` is `[feature, 768]`. Multiply some columns of the change in the features by the matching rows.

</details>

```bash
python -m research_track.blocks.B03.w15
```

**Look at the result.** The wave is also the longest part of the step. Which two rows tell you whether that's why the heads follow it?

<details><summary>Answer</summary>

![How much of the genuine change each edit makes in the probe and in the heads](figures/W15.png)

Each part moves one reader and hardly touches the other. (12 texts of random common words, 32 words edited in each.) Tell a word that it stands 50 places earlier. With the line, the probe says so, but the heads make only 2% [2, 3] of the genuine change. With the wave, the probe notices nothing, and the heads make 96% [96, 96]. Told 200 earlier with only the line, *operations* still makes head 0.7 look 2 words back. With only the wave, it's 70 words back, as after the genuine move.

The probe's side is mostly arithmetic. A linear probe that reads every place right must say −50 for every real step, and it must ignore the wave, or its reading would wobble. Only the heads' side is a discovery.

We also tried 200 places earlier, course pages, each head alone, all twelve heads of block 0 and four groups of places. The wave always makes at least 93% of the change, and the line at most 31%.

**Is the wave just the longest part?** No. Subtract the wave from the real step. What is left makes 14% of the change at −50 and 12% at −200. Cut the wave to the length of that remainder, and it still makes 70% and 40%. Turn it around, and the heads end up further off than with no edit. But mind the scale at −200: there, even a random push as long as the wave gets 29%. (At −50 it gets −30%.)

**How much was there to explain?** Not much at −50. Without an edit, the divergence is between 0.09 and 0.20 there, against 31 to 32 at −200. A head scores every place before the causal mask hides the later ones, and without the mask these three would look 104 to 114 words *later*. The last few words are just the closest that remain. A word told "50 earlier" still aims behind the mask.

**The same step from another place.** For the words from 500 to 640 of the course pages, borrow the real step "50 words earlier" from elsewhere in the table. The probe always says −50. With a step from 100 words later, the heads make 77% of the change. With one from 200 words later, they end up further off than with no edit. Their "earlier" is not one straight direction.

Days and months sit on rings in [11.6](../../../chapter11_representation_geometry/instructions/pages/06_[11.6]_Feature_Manifolds_Days_Months_Space_and_Time.md), and this guide's bonus plants a circle. Nobody planted this wave. A probe shows what can be read. To learn what the model reads, move it and watch.

</details>

**Break it.** This version averages the step over the whole table, as you might to get a clean steering vector. Which of the two readers will notice?

<details><summary>Help - what should I see?</summary>

Only the heads. Add both parts and the probe still says −50, but the heads make less than 10% of the genuine change in random words. The line's step is the same everywhere, so averaging keeps it. The wave's step changes from place to place, so averaging wipes it out.

</details>

### Second exercise · Who tells a head where to look?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

GPT-2's head 4.11 puts 0.97 of its attention on the previous word. Take the asking word's position embedding away, and it's still 0.90 on random words and 0.51 on course pages. So what else tells the head where to look?

SmolLM2 and Qwen2.5 have such heads, too, but no table of positions that we could edit. Every block turns the queries and keys instead: their 64 coordinates form 32 pairs, and each pair turns by the word's place times its own speed. So a place is written as 32 waves, and a query and a key match by how far apart they stand.

We'll tell two lies that point at the same wrong word, the one 4 back:

- **Lie A.** The asking word believes that it stands three places earlier. From there, the word 4 back is the previous one.
- **Lie B.** In all blocks before the head, the nearest three words are hidden from the asking word. The word 4 back is then the latest one it has met. The head itself sees every word again.

A head that goes by the asking word's own place follows A. A head that goes by what earlier blocks told that word about its neighbors follows B. The three models may agree, or not.

**Your move.** Write `two_lies(ask, back)`, where `back` is 4. You ask one head at a time, and `ask` does the work inside the model:

- `ask()` returns the head's attention as `[text, asking word, words back]`. Entry 1 of the last dimension is the previous word, and entry 0 is the asking word itself.
- `ask(own=-1)` tells only the asking word that it stands one place earlier.
- `ask(others=-1)` tells that to all the other words.
- `ask(hide=[1, 2])` hides the two nearest words from the asking word, in all blocks before the head.

Make four runs: the truth, lie A, lie B, and a control for lie B that hides as many words, but none of the nearest `back - 1`. Return `[4, 2, text]`: for each run, every text's average attention on the previous word, then on the word `back` back.

We choose the five strongest previous-word heads of each model on other texts.

**Make a prediction first:** which lie does head 4.11 of GPT-2 follow? And the strongest heads of SmolLM2 and Qwen2.5?

<details><summary>Hint</summary>

Suppose you stand at place 100 and believe that you stand at 97. Which word do you take for your left neighbor?

</details>

```bash
python -m research_track.blocks.B03.w15b
```

**Look at the result.** What does the causal mask tell a GPT-2 word that doesn't know its place? Think of the three heads in block 0.

<details><summary>Answer</summary>

![Attention on the word four back after each lie, in three models](figures/W15b.png)

Attention on the previous word / on the word 4 back, in random words:

| | GPT-2, head 4.11 | SmolLM2, head 11.1 | Qwen2.5, head 8.7 |
|:--|--:|--:|--:|
| The truth | 0.97 / 0.00 | 0.92 / 0.00 | 0.93 / 0.00 |
| Lie A: its own place | 0.97 / 0.00 | 0.00 / 0.89 | 0.00 / 0.92 |
| Lie B: nearest three hidden | 0.27 / 0.45 | 0.90 / 0.00 | 0.95 / 0.00 |
| Control: three others hidden | 0.98 / 0.00 | 0.92 / 0.00 | 0.93 / 0.00 |

The models split. All five heads in SmolLM2 and in Qwen2.5 follow the asking word's own place and ignore what was hidden. Head 4.11 does the opposite. On course pages, lie B moves it even further, to 0.09 / 0.64.

The mask says who came last. Whatever a word believes about its place, the latest words it can see are its neighbors. Earlier blocks can pass that on, and this head seems to use it. What exactly they pass on, we don't know.

**Isn't three places too small a lie?** Fair question: in GPT-2's table, two places that close have almost the same vector. But tell the word that it stands 50 places earlier, and head 4.11 still puts 0.93 on the previous word. The same lie sends SmolLM2's head to the word 51 back with 0.41 of its attention, and Qwen2.5's with 0.90.

**That's this head, not all of GPT-2.** Heads 6.8 and 5.6 follow lie B, too (0.40 and 0.35 on the word 4 back). Heads 2.2 and 3.7 follow neither.

**If you had told everybody,** you'd have seen next to nothing. Head 4.11 still puts 0.95 on the previous word, and the heads of SmolLM2 and Qwen2.5 can't notice at all: when all places move together, no distance changes. You might have concluded that no head cares about places.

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
| **W11** Erasing GPT-2's largest coordinate hardly matters | **A** Read the same word in both sentences | **1** The information is gone |
| **W12** GPT-2's neurons that read alike cancel each other | **B** Fit a probe that reads the place to within a word | **2** Any edit that small is harmless |
| **W13** The probe remembered the nouns | **C** Push every state equally far in a random direction | **3** The wave is just the longest part |
| **W14** The number is still there, but the cutoff has moved | **D** Hold out both forms of a noun | **4** Any two neurons would do |
| **W15** Three heads read the wave | **E** Cut the wave to the length of what it leaves over | **5** The labels mean something |
| | **F** Delete one of each pair, or both. Do the same with unrelated neurons | |

Then pick one claim, and write down a result that would have made you side with its rival.

<details><summary>Answer</summary>

| Claim | Experiment | Rival it rules out | A result that would have favored the rival |
|:--|:--|:--|:--|
| W11 | C | 2 | The random push does as little damage as erasing the coordinate |
| W12 | F | 4 | For unrelated neurons, too, deleting both does less damage than deleting one |
| W13 | D | 5 | The probe still names the right coin for nouns it never saw |
| W14 | A | 1 | With the cutoff moved along, the probe still guesses |
| W15 | E | 3 | Cut to that length, the wave does no more than the rest of the step |

B is left over. It shows that a straight line through the states can tell the place. It doesn't show that any head uses that line, and in W15 these three didn't.

If your own result would favor the rival just as clearly, it's a good answer. If it would fit both stories, look for another one.

</details>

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
