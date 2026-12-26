# What survives a change of basis?

GPT-2 reads *The dogs near the old door*. The next word could be *are* or *is*, so it has to remember that there were several dogs. Its state at *door* is a list of 768 numbers, and somewhere in there it says "plural". Is that one of the 768 numbers, or a direction through all of them? Does it stay where it is if the door is a river?

We rotate such states, project them, fit lines through them and give the lines names. Which findings belong to the model, and which to the way we looked? In these five weeks you'll ask that about GPT-2 Small. Nobody planted the answers: we found them by looking, and several surprised us.

| Week | What you'll do |
|:--|:--|
| W11 | Erase GPT-2's largest coordinate, and move its states just as far in other directions |
| W12 | Find pairs of neurons that read the same thing. Delete one of each pair, or both |
| W13 | Give every noun a coin flip as its label, and see what a probe makes of it |
| W14 | Fit a probe on one sentence, and use it on a sentence that differs in one word |
| W15 | Tell a word that it stands somewhere else. Ask a probe and three attention heads where it is |

You need hooks and attention heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md), and linear probes. [11.1](../../../chapter11_representation_geometry/instructions/pages/01_[11.1]_PCA_SVD_and_Geometry_Controls.md) helps but isn't required.

Work in the [exercises notebook](Geometry-in-GPT-2_exercises.ipynb) and compare with the [solutions notebook](Geometry-in-GPT-2_solutions.ipynb). Everything runs on a CPU. On our busy laptop, with four threads, a week took between half a minute and two minutes. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

"The state after four blocks" is the residual stream once four of GPT-2's twelve blocks have run. Brackets show 95% bootstrap intervals. For damage and attention we resample texts, for write cosines we resample neuron pairs, and for probe accuracy we resample nouns or the sentences used to fit the probe. These ranges describe one model.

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
> You should spend up to 10 minutes on this exercise.
> ```

GPT-2 reads *The library opens at nine*. After six of its twelve blocks, the state at *nine* is a list of 768 numbers, and 654 of them lie between −3 and 3. Coordinate 447 is 32. It holds 17% of this state's squared length, and 18% over all words together.

[1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) says that its model's residual stream has no **privileged basis**: rotate it, let every reader and writer rotate along, and the model behaves exactly the same. Still, it calls it a safe bet that larger queries and keys have a greater effect. Does that bet hold for GPT-2's largest coordinate?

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

<details><summary>Help - how should I interpret this?</summary>

![Damage from pushing every state equally far along one direction](figures/W11.png)

Every dot moves the states equally far. Erasing 447 does 0.7 [0.6, 0.8] damage, and a random push does 33.0 [30.0, 36.4], almost 50 times more. The best next word changes for 6% of the words, against 36%. None of 25 random directions and 25 other coordinates does less than 23. On course pages, it's 0.7 against 34.2. Erasing shortens a state and a random push lengthens it, but that isn't why: doubling 447 costs 2.0, and a random push scaled back to the old length costs 33.9.

**Why is the largest number so harmless?** Every later layer first multiplies each coordinate by a learned **gain**, the last step of LayerNorm. Gain times the layer's weights is 0.18 of the typical value for 447, the smallest of all 768. The small damage fits: push the states in a random direction but 0.18 times as far, and it's 1.0. LayerNorm also divides by the state's spread, so without 447 it multiplies the other coordinates by 11% more, on average. To separate the effects, erase 447 while holding the later LayerNorm divisors at their original values. Then keep 447 and use the divisors from the erased run for the other coordinates. The two changes partly cancel. We find that losing 447 costs 1.3 on its own, the rescaling 1.5, and both together 0.7.

**Large and needed.** Coordinate 64 is the second largest, −28 at nearly every word. Erasing it costs 13.7. (In the figure it's 31: every dot moves by 447's distance, which carries 64 past zero.) Setting it to its average over other texts costs 0.3. So erasing mixes two edits: it removes what differs between words, and it moves the state away from its usual place. For 64, the second does nearly all the damage.

**What's left of "no privileged basis"?** The model in 1.2 has no LayerNorm. GPT-2 has one, with a gain per coordinate, so its axes aren't interchangeable with rotated ones. After a random rotation, no coordinate stands out: the largest share falls from 18% to 0.7%.

**Does it hold elsewhere?** After 3, 9 and 11 blocks, erasing 447 costs at most 0.6, and a random push at least 20. So far we left out the beginning-of-text token, where 447 is 2,917. Erasing it there costs 2.4, and random pushes as long cost 217 to 349. We don't know why training made 447 so large. A [study of such axes](https://transformer-circuits.pub/2023/privileged-basis/index.html) provisionally blames the optimizer, Adam, and rules out LayerNorm.

Before you call an edit harmless, compare it with one of the same size.

</details>

**Break it.** This version *erases* the random direction, too, instead of pushing along it. Which looks more important now, coordinate 447 or a random direction?

<details><summary>Help - what should I see?</summary>

447 does. Erasing it still costs 0.7, and erasing a random direction costs 0.2 on average. But a state has very little along a random direction, so that edit moves it by only 2.4, against 34 for 447. Both "erase one direction", but that isn't a fair comparison.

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

## W12 · Why do opposite features share a line?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

This week is about neurons that read the same direction. Give GPT-2 the words *The recipe calls* and it continues with *for*, with a chance of 98.5%. In block 10, two MLP neurons, 1554 and 270, fire hard on *calls*. They read nearly the same direction in the state (cosine 0.77). What do they write?

A neuron **reads** one direction: its input weights decide which states make it fire. It **writes** another: its output weights are what it adds to the state. In [the toy models of 1.5.4](../../../chapter1_transformer_interp/instructions/pages/34_[1.5.4]_Toy_Models_of_Superposition_&_SAEs.md), two features that never occur together could share a line by pointing opposite ways.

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

<details><summary>Help - how should I interpret this?</summary>

![What paired neurons read and write, and the damage when they are deleted](figures/W12.png)

Deleting one of each pair does 10.5 [6.5, 15.2] damage. Deleting both does 3.7 [2.8, 4.5], although twice as many neurons are gone (212 of 30,720). And 106 neurons that form complete pairs cost 1.8. The coin matters: always deleting the neuron that writes more costs 17.5, and the other one 3.9.

The left panel suggests why. Neurons that read the same direction mostly write *opposite* ones. The cosine of what partners write is −0.61 on average, and it's below −0.3 for 91 of the 106 pairs. Add partners' writes up, and 55% of the variance from word to word is gone.

At *calls*, the writes of 1554 and 270 have lengths 69 and 62 and cosine −0.86. Straight to the output, the first raises the score of *for* by 8.0 over the average word, and the second lowers it by 6.7.

| Block 10 | Chance of *for* |
|:--|--:|
| Nothing deleted | 98.5% |
| Without 1554 | 2.2% |
| Without 270 | 100.0% |
| Without both | 97.9% |

Delete 1554 alone and you'd call it essential. Delete both and you'd call them useless. (We picked this pair, and three more in the output, because they're easy to read.)

**Would any neurons do this?** No. We swapped every partner for an unrelated neuron of the same block that writes about as much. The three bars become 1.6, 1.6 and 3.3, so twice the deletions do twice the damage. Some partners write too much for a close match. Keep only the 78 pairs with a match within 10%, and it's still 6.0 for one of each pair against 1.7 for both. And if we shuffle the weights, no partners are left, even with a bound of 0.5.

**Now the opposite readers.** With the same bound, a cosine below −0.7, there are 31 pairs, and they write opposite directions just as clearly (−0.61). A looser bound of −0.5 gives more pairs to count: 266, with a write cosine of −0.40. But these rarely fire together: on 0.6% of the words, where chance would give 3.6%. So they can share a line without getting in each other's way. And because GELU(x) − GELU(−x) = x, an exactly opposite pair would pass one signed number straight through the MLP.

**What we left out.** We skipped blocks 0 and 1 after seeing that partners in block 1 hardly write opposite directions (−0.14). With both blocks back, it's 17.9 for one of each pair against 8.9 for both. A few pairs do much of the damage: without the ten that write most, it's 6.4 against 1.9. On course pages, it's 8.2 against 3.7.

We don't know why training leaves neurons that cancel. To start, suppose two neurons read the same direction, but one needs a stronger signal to fire. What does GELU(x) − GELU(x − 1) look like?

If you delete neurons one at a time, ask who was holding them back.

</details>

**Break it.** This version forgets that every neuron is most similar to itself. What will it say about neurons that read the same direction, and would you have believed it?

<details><summary>Help - what should I see?</summary>

We run it on block 2 only. It finds 3,072 pairs, each neuron with itself, and the cosine of what they write is exactly +1. "Neurons that read the same write the same" is what most people expect. But deleting one of each pair and deleting both do exactly the same damage, and the function finds just as many partners in the shuffled weights. Count distinct neurons in the last bar. Each self-pair lists the same neuron twice, so 6,144 entries still delete only 3,072 neurons.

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

Now a question that means nothing. We flip a coin for each of 198 nouns. *Dog* gets heads, *knife* gets tails, and *dogs* always shares the coin of *dog*. A probe that names the right coin must have memorized it.

[0.6](../../../chapter0_fundamentals/instructions/pages/06_[0.6]_How_to_Know_When_an_Interpretability_Result_Is_Fake.md) uses the same kind of random labels in part 3. This week asks which rows count as new. We put every noun, singular and plural, at the end of ten sentences and hold out three things.

| Held out | What the probe has seen when it meets *dogs* |
|:--|:--|
| A sentence | *dogs* and *dog*, in the nine other sentences |
| A token | usually *dog*, but never *dogs* |
| A noun | neither *dogs* nor *dog* |

**Your move.** Write `outside_scores(states, labels, groups, fit)`. It scores every row with a probe that never saw a row of the same group.

- `states` is `[row, 768]`. A row is one noun form in one sentence, 3,960 in all, and holds GPT-2's state at the noun after six blocks.
- `labels` is `[row, label set]`, all +1 or −1. There are 20 columns for 20 rounds of coin flips, and one for living or not.
- `groups` is `[row]`, an id for the row's sentence, token or noun. Ids are names, such as vocabulary ids, so they don't count up from 0.
- `fit(states, labels)` trains one probe per column on the rows you give it. It returns a function that takes states and gives scores, `[row, label set]`. A score above 0 is a guess of +1.

Deal the groups at random into ten folds. For each fold, train on all the other rows and score the fold. Return the scores in the shape and order of `labels`.

**Make a prediction first:** hold out tokens. The probe has never seen *dogs*, but it has usually learned the coin of *dog*. Will it beat guessing (50%) on the tokens it never saw? By how much?

<details><summary>Hint</summary>

`groups.unique(return_inverse=True)` also returns a number from 0 upwards for every row. Give each of those numbers a fold, then look up the fold of each row.

</details>

```bash
python -m research_track.blocks.B03.w13
```

<details><summary>Help - how should I interpret this?</summary>

![What the probe gets right when different things are held out](figures/W13.png)

83% [81–85], for tokens it has never seen and labels that mean nothing. GPT-2 gives *dog* and *dogs* similar states, so a probe that learns the coin of one usually knows the other. (For one noun in ten, both forms share a fold. There it can only guess.)

Only the last exam exposes the coins. They score 96% on new sentences, 83% on new tokens and 50% on new nouns. The real property, living or not, still gets 99% on new nouns.

**Do the words need to look alike?** We gave one coin to each of 45 pairs such as *car* and *automobile*. Hold out tokens again, and the probe names the right coin 76% [71–80] of the time.

**Where does the leak come from?** From training. GPT-2 with random weights gets 50% on new tokens, because nothing tells it that *dog* and *dogs* belong together. It still gets 73% on new sentences, since random numbers are enough to recognize a word.

Embeddings alone do about as well here. Read before any block has run, they get 83% on new tokens, and 100% for living or not on new nouns.

**With more words the leak shrinks.** We gave coins to 200, 800 and 2,800 words that also exist with an *s*, and read their plain embeddings. New tokens score 83%, 64% and 57%. A probe has only 768 weights, and at 2,800 words it can't even hold the coins it trained on (70%).

**One limit.** The 99% holds for kinds the probe has met. Trained on animals and things, it calls only 16% of the people living. Trained on people, it calls 56% of the animals living (11% to 94%, depending on the draw). With both kinds in an equally small training set, it's 98%. These percentages count how many living examples clear the cutoff. The scores still put a person above a thing 86% of the time, and an animal 95%. So part of the failure is the cutoff at 0, and W14 is about that.

A new token isn't a new word, and a new word isn't a new kind. Before you call something held out, ask what the probe already knows that gives it away.

</details>

**Break it.** This version deals out rows and ignores `groups`. What will the three exams say about the coins now?

<details><summary>Help - what should I see?</summary>

100% on all three. They have become the same exam: whatever row you hold out, the probe has seen that token in other sentences. Nothing in the figure warns you.

</details>

You can add your own pairs to `SYNONYMS` in `nouns.py`. Each word has to be one token.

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
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 reads *The dogs near the old door*. The next word could be *are* or *is*, so it has to keep in mind that the subject was plural. A **linear probe** can read this off the state of the last word, *door*, by adding up its 768 numbers with learned weights. (You train some in [1.3.1](../../../chapter1_transformer_interp/instructions/pages/11_[1.3.1]_Linear_Probes.md).) After six blocks, ours gets 100% on nouns it never saw.

Now change one word that has nothing to do with the subject: *The dogs near the old river*. The sentence is as long as before, and we read the same position and depth.

A probe has two parts. Its **direction** gives every state a score, and its **cutoff** turns the score into a verdict.

**Your move.** Write `read_elsewhere(direction, home, home_plural, away, away_plural)`.

- `direction` is `[768]`, the probe's weights, fitted at home. A state's score is its dot product with the direction.
- `home` is `[60, 768]`: the last word's states in the home sentence, for both forms of 30 nouns. `home_plural` is `[60]`, True for plurals.
- `away` and `away_plural` hold the same for 30 other nouns in another sentence.

Return three numbers for the states away:

1. The accuracy with the **frozen** cutoff, halfway between the average plural score and the average singular score at home.
2. The accuracy with a **recentred** cutoff, the average of all scores away. This needs no labels, but it assumes that half of the states are plural.
3. The **AUC**: how often a random plural scores above a random singular. A tie counts as half. This needs no cutoff. ([9.1](../../../chapter9_alignment_interpretability/instructions/pages/01_[9.1]_Refusal_Directions_and_Representation_Engineering.md) builds it, too, under the name AUROC.)

**Make a prediction first:** you fit the probe with *door* and read with *river*. Does the accuracy with the frozen cutoff fall, and how far? And does GPT-2 itself still prefer the right one of *are* and *is*?

<details><summary>Hint</summary>

`scores[plural][:, None] - scores[~plural]` compares every plural with every singular.

</details>

```bash
python -m research_track.blocks.B03.w14
```

<details><summary>Help - how should I interpret this?</summary>

![Probe scores with eight last words, and verbs that switch after a swap](figures/W14.png)

With *river*, the frozen cutoff gets 50%. The probe calls every subject singular, *cats* and *maps* included. Yet the AUC is 1.00: every plural still scores above every singular. Put the cutoff at the average score and you're back at 100%. GPT-2 never got confused. Of *are* and *is*, it prefers the right one for 100% of the words, in all 24 sentences. (Its top word is often another one, such as *front*.)

The new word slides all the scores along together, and the cutoff stays behind.

**Is *river* just unlucky?** Partly. With five other deals of the nouns, *door* to *river* scored anywhere from 50% to 90%. The average is steadier: fit in one of the eight sentences, read in another, and the frozen cutoff gets 62% [56–68] over the 56 pairs. To get that interval we first average the seven transfers from each home sentence, then resample the eight home averages. The other deals give 64% to 66%. The recentred cutoff gets 99%, and the lowest AUC is 0.98.

**Is it only because we read another word?** No. Keep *door* and swap its adjective. From *old* to *red* the frozen cutoff still gets 100%, but over all 56 such swaps it gets 83%.

**Would more sentences help?** Yes. Fit one probe on seven sentences together and read the eighth. After six blocks the frozen cutoff now gets 82%, but for *station* and *table* it gets 50%, less than with one sentence (61% and 70%). After ten blocks it goes from 83% to 100%. So about half of the failure after six blocks, and all after ten, came from fitting on one sentence.

**Which word does the verb depend on?** Give one word its state from the sentence with the other number, and let GPT-2 finish. This is **activation patching**, from [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md). The lower panels show how many verbs switch. With *door*, after two blocks only swapping the noun flips the choice (100%), after six it's *near* (48%), after eight *door* itself (84%). The 48% hides a split. In a separate run we counted 57 of the 60 plurals, which turn to *is*, and only 1 of the 60 singulars.

Now find *door* after six blocks: 0%. Our probe reads the number there perfectly, yet the swap switches no verb. In all 120 sentences the logit difference between *are* and *is* moves towards zero without crossing it. In *The dogs that we saw by the road* no single word gets above 2% after six or eight blocks. Swap the noun and *that* together after six blocks, though, and 98% switch. Count the switches out of 120. The noun alone gives 0, *that* alone gives 2, and both together give 118. The swap leaves open whether the two states carry the same clue or different ones. After eight blocks the same swap switches only 18%, and we don't know which words carry the number then.

**Could the last word change the verb that early?** Yes. Add the difference between the plural and the singular average, pointed at the other number (**activation steering**, from [1.3.2](../../../chapter1_transformer_interp/instructions/pages/12_[1.3.2]_Function_Vectors_&_Model_Steering.md)). The one found after six blocks switches 0 of 480 verbs over all eight last words, and 3 when we stretch it to the length of the later one. The one found after ten blocks switches 475, even when added after six. A random push as long switches none. So a direction that separates two groups needn't be the one that changes the answer. Try `w14.push_verbs(length=30, found_after=6, added_after=6)`, and see which way the verbs turn. If they all turn the same way, ask whether the push changed the number or only upset the sentence.

**One limit.** Recentring relies on that even mix. With 3 plurals among 30 words the average sits among the singulars, and accuracy drops to 76%. The AUC stays at 1.00.

When a probe fails on new text, look at the ranking before you say the fact is gone. When it works, say which cutoff you used and where it came from.

</details>

**Break it.** This version computes the AUC from the yes-or-no verdicts instead of the scores. It's an easy slip: hand a library's AUC function the predicted classes and it won't complain. What will you conclude about *river*?

<details><summary>Help - what should I see?</summary>

The AUC for *river* drops from 1.00 to 0.50. In every row it now equals the accuracy with the frozen cutoff. You'd conclude that GPT-2 has lost the fact, right next to a picture of two clean clouds. Verdicts have already been through the cutoff, so an AUC built on them can't tell a bad cutoff from a bad direction.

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
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 tells a word where it stands by adding one of 1,024 learned vectors, its **position embedding**. A linear probe can read the place back. Between the positions it was fitted on, it's off by 0.6 words on average and 3.2 at most. So there is a straight direction that means "earlier". Do GPT-2's own heads use it?

We ask heads 0.3, 0.4 and 0.7. For 90% of the words, their largest attention falls on one of the last three, counting the word itself: 100% for head 0.3, 98% for 0.4 and 71% for 0.7. But a head scores every place before the causal mask hides the later ones. Without the mask, these heads would look about 110 words *later*. The last few words are just the closest that remain.

To see where they point, take GPT-2's own scores, leave out the beginning-of-text token, and apply the softmax without the mask. The median place is the head's **aim**. For words 500 to 800, which we edit, the heads aim 104 to 114 words ahead on average. (Before about place 400, often far beyond.) At place 640 of a course page, the last word of *Learn essential linear algebra concepts like matrix operations* makes head 0.7 aim 114 words later, at *course, and will also require you*. We count tokens and call them words.

**Your move.** Write `line_and_wave(embeddings, here, shift, period)`.

- `embeddings` is `[1024, 768]`. Row `p` is the vector GPT-2 adds at place `p`.
- `here` is `[word]`, the places of the words we edit, and `shift` is −50 for "50 words earlier".
- `period` is 550, the wave that fits best among the 91 we tried.

Give every place `p` four features: a 1, `p` itself, and the cosine and sine of `2πp / period`. Fit all 768 coordinates to them in one least-squares fit. Then return two `[word, 768]` tensors: what the **line** (the `p` feature) adds when you go from `here` to `here + shift`, and what the **wave** (cosine and sine) adds.

We add one part, or both, to the asking word's position embedding. Only its query sees the edit.

**Make a prediction first:** add only the line, and the probe says "50 words earlier". How far does the heads' aim move? And with only the wave?

<details><summary>Hint</summary>

`torch.linalg.lstsq(features, embeddings.double()).solution` is `[feature, 768]`. Multiply some columns of the change in the features by the matching rows.

</details>

```bash
python -m research_track.blocks.B03.w15
```

<details><summary>Help - how should I interpret this?</summary>

![How far each edit moves the probe and the heads' aim](figures/W15.png)

Each part moves one reader and hardly touches the other. (20 texts of random common words, 16 edited in each.)

| Added to the position embedding | Probe moves | Aim moves | On the last ten words, mask on, told 200 earlier |
|:--|--:|--:|--:|
| Nothing | 0 | 0 | 97% |
| Real step | −50 | −46 [−47, −46] | 0% |
| Line | −50 | −1.9 [−2.1, −1.7] | 80% |
| Wave | 0 | −46 [−46, −45] | 0% |
| Real step minus the wave | −50 | +0.1 [0, +0.2] | 92% |
| Wave, as short as the line | 0 | −9.3 [−9.6, −9.0] | 92% |
| Line, as long as the wave | −243 | −9.0 [−9.5, −8.6] | 34% |
| Random, as long as the real step | −1 | +1.1 [+1.0, +1.2] | 90% |

The probe's column is mostly arithmetic. A linear probe that reads every place right must say −50 for every real step, and it must ignore the wave, or its reading would wobble. Only the heads' column is a discovery.

The line alone explains 25% of how the embeddings vary, line and wave together 86%. The wave is five times as long as the line, but at equal length it still moves the average aim about five times as far. The line's average also hides a turn. Made as long as the wave, it moves the aim of word 500 by −31, but the aim of word 800 by +14. The wave moves every word's aim earlier, by 29 to 63. Made just as long, a wave of period 270 moves it by +10 and one of 1,100 by −23. (500 does nearly as well as 550.)

The last column is GPT-2's real attention after a shift of −200. At their natural sizes, the wave empties the last ten words and the line mostly doesn't. At equal length that's less clear: a short wave does less than the line, and a long line does a lot. At −50 the wave barely shows (93%), because the aim still lies behind the mask.

Course pages agree: −1.7 [−1.9, −1.5] for the line and −46 [−47, −45] for the wave. With the wave, *operations* aims 63 words later, at *on NumPy and PyTorch*.

**The same words, another vector.** On the course pages, use just the eight query positions from 500 to 640. Borrow the real step "50 words earlier" from another place in the table. Which way will the heads move?

| Step measured | Probe moves | Aim moves |
|:--|--:|--:|
| 200 words earlier | −50 | +51 [+50, +52] |
| Right here | −51 | −50 [−51, −49] |
| 100 words later | −50 | −28 [−29, −27] |
| 200 words later | −50 | +7 [+7, +8] |
| 300 words later | −50 | +44 [+43, +45] |

The probe can't tell these steps apart. For the heads, a step from 300 words away points the wrong way. Their "earlier" is not one straight direction.

**Start somewhere else.** Run `w15.experiment(line_and_wave, start=300)` to edit words 300 to 600. Now the averages say +91 for the wave and −42 for the line. The medians are −32 and −4. The wave repeats after 550 positions, so some aims jump to another crest.

**What this doesn't show.** These heads grew up with this curve, and another head might use a line.

**What didn't work.** The famous previous-token head, 4.11, looks one word back with 93% of its attention, and still with 92% without the word's position embedding. We don't know what it reads instead.

**The point.** Days and months sit on rings in [11.6](../../../chapter11_representation_geometry/instructions/pages/06_[11.6]_Feature_Manifolds_Days_Months_Space_and_Time.md), and this guide's bonus plants a circle. Nobody planted this wave. A probe shows what can be read. To learn what the model reads, move it and watch.

</details>

**Break it.** This version averages the step over the whole table, as you might to get a clean steering vector. Which of the two readers will notice?

<details><summary>Help - what should I see?</summary>

Only the heads. Add both parts and the probe still says −50, but the heads' aim moves by −0.9. The line's step is the same everywhere, so averaging keeps it. The wave's step changes from place to place, so averaging wipes it out.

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
