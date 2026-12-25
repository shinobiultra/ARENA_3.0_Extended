# What survives a change of basis?

A model's states are lists of 768 numbers. We rotate them, project them, fit lines through them and give the lines names. Which of those findings belong to the model, and which belong to the way we looked? In these five weeks you'll ask that about GPT-2 Small. Nobody planted the answers: we found them by looking, and several surprised us.

| Week | What you'll do |
|:--|:--|
| W11 | Erase GPT-2's largest coordinate, and move its states just as far in other directions |
| W12 | Find pairs of neurons that read the same thing. Delete one of each pair, or both |
| W13 | Give every noun a coin flip as its label, and see what a probe makes of it |
| W14 | Fit a probe on one sentence, and use it on a sentence that differs in one word |
| W15 | Tell a word that it stands somewhere else. Ask a probe and three attention heads where it is |

You need hooks and attention heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md), and linear probes. [11.1](../../../chapter11_representation_geometry/instructions/pages/01_[11.1]_PCA_SVD_and_Geometry_Controls.md) helps but isn't required.

Work in the [exercises notebook](Geometry-in-GPT-2_exercises.ipynb) and compare with the [solutions notebook](Geometry-in-GPT-2_solutions.ipynb). Everything runs on a CPU. With four threads, a week takes between half a minute and two minutes. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

"The state after four blocks" is the residual stream once four of GPT-2's twelve blocks have run. Ranges in brackets are 95% intervals. Each guide section says what they cover, for example words or texts. They say nothing about other models.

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

GPT-2 reads *The library opens at nine*. After six of its twelve blocks, the state at *nine* is a list of 768 numbers, and 654 of them lie between −3 and 3. Coordinate 447 is 32. It's about that large at nearly every word, and it alone holds 18% of the state's squared length.

[1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) says that the residual stream has no **privileged basis**: rotate it, let every reader and writer rotate along, and the model behaves exactly the same. Then why does one axis stand out, and does GPT-2 need it?

We'll erase coordinate 447 at every word. For comparison, we'll push every state just as far in a random direction. Then GPT-2 runs its last six blocks. The **damage** is 100 times the KL divergence between the old and the new next-word probabilities, so 0 means that nothing changed.

**Your move.** Write `matched_edits(states, axis, direction)`.

- `states` is `[text, word, 768]`: the states after six blocks, for the first 32 words of 12 texts. GPT-2 wrote these texts itself.
- `axis` is one coordinate, such as 447.
- `direction` is `[768]`, for example random numbers. It can have any length.

Return two edited copies. In the first, coordinate `axis` is zero. In the second, every state has moved along `direction`, exactly as far as the first edit moved that same state.

**Make a prediction first:** which edit does more damage, erasing the largest coordinate or the random push? By what factor?

<details><summary>Hint</summary>

Subtract `states` from the first copy and take the length over the last dimension. `keepdim=True` leaves you with one distance per word.

</details>

```bash
python -m research_track.blocks.B03.w11
```

<details><summary>Help - how should I interpret this?</summary>

![Damage from pushing every state equally far along one direction](figures/W11.png)

Every dot moves the states equally far. Erasing 447 does 0.7 [0.6, 0.8] damage, and a random push does 33.0 [30.0, 36.4]. That's almost 50 times more. The best next word changes for 6% of the words, against 36%. We tried 25 random directions and 25 other coordinates, and none does less than 23. On pieces of course pages, it's 0.7 against 34.2.

**Why is the largest number so harmless?** GPT-2 barely reads it. Every later layer first multiplies each coordinate by a learned **gain**, the last step of LayerNorm. For 447 that's 0.23 times the typical gain. Count the weights behind it, too, and the later layers read 447 only 0.18 times as strongly as a typical coordinate, the weakest of all 768. That's enough to explain the gap: push the states in a random direction but 0.18 times as far, and the damage is 1.0.

**Large and needed.** Coordinate 64 is the second largest, −28 at nearly every word. Erasing it costs 13.7. Setting it to its average over other texts costs 0.3. So erasing mixes two edits: it removes what differs from word to word, and it moves the state away from where it usually is. For 64, the second does nearly all the damage.

**What's left of "no privileged basis"?** As a function, the model has none: turn the states, let every reader turn them back, and the predictions stay the same. But training gave its own axes separate gains, and they aren't like any others. After a random rotation, the largest share of the squared length falls from 18% to 0.7%, and no coordinate stands out.

**Careful with cosines.** After 11 blocks, three coordinates (373, 447 and 481) hold 55% of the squared length. The cosine between two different words is 0.66 on average, and without those three it is 0.29. Yet erasing all three costs 6.1, where a random push as far costs 91.4.

**One limit.** We don't know why training made 447 so large. After 3, 9 and 11 blocks the picture is the same: erasing it costs at most 0.6, and a random push at least 20. But we never touched the beginning-of-text token, where 447 is 2,917.

Large doesn't mean important. Before you call an edit harmless, compare it with one of the same size.

</details>

**Break it.** This version *erases* the random direction, too, instead of pushing along it. Which looks more important now, coordinate 447 or a random direction?

<details><summary>Help - what should I see?</summary>

447 does. Erasing it still costs 0.7, and erasing a random direction costs 0.2 on average. But a state has very little along a random direction, so that edit moves it by only 2.4, against 34 for 447. Both edits "erase one direction", which sounds fair, and you reach the opposite conclusion.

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

Give GPT-2 the words *The recipe calls* and it continues with *for*, with a chance of 98.5%. In block 10, two MLP neurons fire hard on *calls*. They read nearly the same direction in the state (cosine 0.77). Neuron 1554 makes *for* more likely. What do you expect from the other one, neuron 270?

A neuron **reads** one direction: its input weights decide which states make it fire. It **writes** another: its output weights are what it adds to the state. In [the toy models of 1.5.4](../../../chapter1_transformer_interp/instructions/pages/34_[1.5.4]_Toy_Models_of_Superposition_&_SAEs.md), two features that never occur together could share a line by pointing opposite ways. We'll look for shared lines in GPT-2.

**Your move.** Write `partners(read, bound)`, which pairs up neurons by what they read.

- `read` is `[3072, 768]`, one row for each neuron of a block. A row holds the neuron's input weights, with the LayerNorm before the MLP folded in. Rows have different lengths.
- Two neurons are **partners** if each is the other's closest neuron by cosine similarity, and that cosine is above `bound`.

Return a `[pair, 2]` tensor of row numbers, with every pair listed once.

We run your function on blocks 2 to 11 with a bound of 0.7. Then we compare what partners write, and delete some of them. A deleted neuron gives its average output, taken from other texts, at every word (**mean ablation**). The **damage** is 100 times the KL divergence between the old and the new next-word probabilities, on 12 texts that GPT-2 wrote itself.

**Make a prediction first:** There are 106 such pairs. Delete one neuron of each pair, or delete both. Which hurts more?

<details><summary>Hint</summary>

`cosine.max(dim=1)` returns the highest value in each row and where it is. If `partner[i]` is the closest neuron to `i`, then `partner[partner]` tells you who your partner would pick.

</details>

```bash
python -m research_track.blocks.B03.w12
```

<details><summary>Help - how should I interpret this?</summary>

![What paired neurons read and write, and the damage when they are deleted](figures/W12.png)

Deleting one of each pair does 10.5 [6.5, 15.2] damage. Deleting both does 3.7 [2.8, 4.5], although twice as many neurons are gone. And 106 neurons that form complete pairs cost 1.8.

The left panel shows why. Neurons that read the same direction mostly write *opposite* ones. The cosine of what partners write is −0.61 on average, and it's below −0.3 for 91 of the 106 pairs. Add the two up, and 55% of what partners write cancels.

At *calls*, neuron 1554 writes 69 towards *for*, and its partner writes 62 against it.

| Block 10 | Chance of *for* |
|:--|--:|
| Nothing deleted | 98.5% |
| Without 1554 | 2.2% |
| Without 270 | 100.0% |
| Without both | 97.9% |

Delete 1554 alone and you'd call it essential. Delete both and you'd call them useless. (We picked this pair, and the three more in the output, because they're easy to read.)

**Would any neurons do this?** No. We swapped every partner for an unrelated neuron of the same block that writes about as much. The three bars become 1.6, 1.6 and 3.3, so twice the deletions do twice the damage. A few partners write so much that no other neuron comes close. Keep only the 78 pairs with a match within 10%, and it's still 6.0 for one of each pair against 1.7 for both. And if we shuffle the weights, no partners are left, even with a bound of 0.5.

**Now the opposite readers.** They tend to write opposite directions, too (cosine −0.40, 266 pairs), but they rarely fire together: on 0.6% of the words, where chance would give 3.6%. So they can share a line without getting in each other's way. And because GELU(x) − GELU(−x) = x, an exactly opposite pair would pass one signed number straight through the MLP. Real pairs are partway there: for the 26 that are most clearly opposite, a straight line explains 54% of what the pair writes, and 23% for one neuron alone.

**What we left out.** We skipped blocks 0 and 1 after seeing that partners in block 1 hardly write opposite directions (−0.14). With both blocks back, it's 17.9 against 8.9, for one of each pair and for both. Without the ten pairs that write most, it's 6.4 against 1.9. On pieces of course pages, it's 8.2 against 3.7.

We don't know why training leaves neurons that cancel. Here's a place to start: suppose two neurons read the same direction, but one needs a stronger signal to fire. What does GELU(x) − GELU(x − 1) look like?

If you delete neurons one at a time to see which ones matter, ask who was holding them back.

</details>

**Break it.** This version forgets that every neuron is most similar to itself. What will it say about neurons that read the same direction, and would you have believed it?

<details><summary>Help - what should I see?</summary>

We run it on block 2 only. It finds 3,072 pairs, each neuron with itself, and the cosine of what they write is exactly +1. "Neurons that read the same write the same" is what most people expect, so it's easy to stop here. Two things give it away. Deleting one of each pair and deleting both do exactly the same damage. And the function finds just as many partners in the shuffled weights.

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

Now a question that means nothing. We flip a coin for each of 198 nouns. *Dog* gets tails, *camera* gets heads, and *dogs* always shares the coin of *dog*. A probe that names the right coin must have memorized it.

[0.6](../../../chapter0_fundamentals/instructions/pages/06_[0.6]_How_to_Know_When_an_Interpretability_Result_Is_Fake.md) judges probes with random labels like these. This week is about the rows you test on: which of them count as new? We put every noun, singular and plural, at the end of ten sentences and hold out three different things.

| Held out | What the probe has seen when it meets *dogs* |
|:--|:--|
| A sentence | *dogs* and *dog*, in the nine other sentences |
| A token | *dog*, but never *dogs* |
| A noun | neither *dogs* nor *dog* |

**Your move.** Write `outside_scores(states, labels, groups, fit)`. It scores every row with a probe that never saw a row of the same group.

- `states` is `[row, 768]`. A row is one noun form in one sentence, 3,960 in all, and holds GPT-2's state at the noun after six blocks.
- `labels` is `[row, label set]`, all +1 or −1. There are 20 columns for 20 rounds of coin flips, and one for living or not.
- `groups` is `[row]`, an id for the row's sentence, token or noun. Ids are names, such as vocabulary ids, so they don't count up from 0.
- `fit(states, labels)` trains one probe per column on the rows you give it. It returns a function that takes states and gives scores, `[row, label set]`. A score above 0 is a guess of +1.

Deal the groups at random into ten folds. For each fold, train on all the other rows and score the fold. Return the scores in the shape and order of `labels`.

**Make a prediction first:** the probe has learned the coin of *dog* and has never seen the token *dogs*. How often will it name the right coin for tokens like that? Guessing gives 50%.

<details><summary>Hint</summary>

`groups.unique(return_inverse=True)` also returns a number from 0 upwards for every row. Give each of those numbers a fold, then look up the fold of each row.

</details>

```bash
python -m research_track.blocks.B03.w13
```

<details><summary>Help - how should I interpret this?</summary>

![What the probe gets right when different things are held out](figures/W13.png)

84% [82–86], for tokens it has never seen and labels that mean nothing. GPT-2 gives *dog* and *dogs* similar states, so a probe that learns one coin has learned the other. (For about one noun in ten, both forms land in the same fold, and there the probe can only guess.)

Only the last exam exposes the coins. They score 96% on new sentences, 84% on new tokens and 50% on new nouns. The real property, living or not, still gets 99% on new nouns.

**It isn't the spelling.** We gave one coin to each of 45 pairs such as *car* and *automobile*. Hold out one word of a pair, and the probe names its coin 79% [76–83] of the time.

**Where does the leak come from?** From training. GPT-2 with random weights gets 50% on new tokens, because nothing tells it that *dog* and *dogs* belong together. It still gets 72% on new sentences, since random numbers are enough to recognize a word.

But the blocks add nothing here. Plain word embeddings, before any block has run, get 83% on new tokens, and 100% for living or not on new nouns. What these two questions need is already in GPT-2's vocabulary.

**With more words the leak shrinks.** We gave coins to 200, 800 and 2,800 words that also exist with an *s*, and read their plain embeddings. New tokens score 82%, 64% and 57%. A probe has only 768 weights, and at 2,800 words it can't even hold the coins it trained on (69%).

**One limit.** "New noun" is only as good as the list. Ours has both *gun* and *rifle*, each with its own coin. For a real property such neighbors share the answer, so some of the 99% may come from them.

"Held out" has to mean a new source: here a new noun, elsewhere a new document, speaker or patient. A new row isn't enough, and neither is a new token.

</details>

**Break it.** This version deals out rows and ignores `groups`. What will the three exams say about the coins now?

<details><summary>Help - what should I see?</summary>

100% on all three. They have become the same exam: whatever row you hold out, the probe has seen that token in other sentences. No number in the figure warns you. It just looks like a very good probe.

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

Now change one word that has nothing to do with the subject: *The dogs near the old river*. The sentence is as long as before, and we read at the same position and depth.

A probe has two parts. Its **direction** gives every state a score, and its **cutoff** turns the score into a verdict. You'll test them separately.

**Your move.** Write `read_elsewhere(direction, home, home_plural, away, away_plural)`.

- `direction` is `[768]`, the probe's weights, fitted at home. A state's score is its dot product with the direction.
- `home` is `[60, 768]`: the last word's states in the home sentence, for both forms of 30 nouns. `home_plural` is `[60]`, True for plurals.
- `away` and `away_plural` hold the same for 30 other nouns in another sentence.

Return three numbers for the states away:

1. The accuracy with the **frozen** cutoff, halfway between the average plural score and the average singular score at home.
2. The accuracy with a **recentred** cutoff, the average of all scores away. This needs no labels.
3. The **AUC**: how often a random plural scores above a random singular, over all such pairs. This needs no cutoff. ([9.1](../../../chapter9_alignment_interpretability/instructions/pages/01_[9.1]_Refusal_Directions_and_Representation_Engineering.md) builds it, too.)

**Make a prediction first:** you fit the probe with *door* and read with *river*. What is its accuracy with the frozen cutoff? And will GPT-2 itself still prefer the right one of *are* and *is*?

<details><summary>Hint</summary>

`scores[plural][:, None] - scores[~plural]` compares every plural with every singular.

</details>

```bash
python -m research_track.blocks.B03.w14
```

<details><summary>Help - how should I interpret this?</summary>

![Scores of new nouns with eight different last words](figures/W14.png)

With *river*, the frozen cutoff gets 50%. The probe calls every subject singular, *cats* and *maps* included. Yet the AUC is 1.00: every plural still scores above every singular. Put the cutoff at the average score and you're back at 100%. GPT-2 never got confused. It prefers the right verb for 100% of the words, in all 24 sentences we tried.

So the ranking survives. The new last word slides all the scores along together, and the cutoff stays behind.

**Is *river* just unlucky?** A single pair does vary. We dealt the nouns into training and new ones five more times, and *door* to *river* scored anywhere from 50% to 90%. The average is steadier. Fit in each of the eight sentences, read in the other seven, and the frozen cutoff gets 62% [56–68] over the 56 pairs. The five other deals give 64% to 66%. The recentred cutoff gets 99%, and the lowest AUC is 0.98. (The interval is over the sentences we fitted in.)

**Is it only because we read a different word?** Mostly, but not only. In *near the old door* and *near the red door* we read *door* both times, and the frozen cutoff still falls to 83%. After ten blocks this problem is gone (100%), while a new last word still costs something (83%).

**Would another direction do better?** After six blocks, the best single coordinate gets 54% with an AUC of 0.82. The difference between the plural and the singular average gets 67% with 0.99. Neither keeps its cutoff.

**Does the direction change the verb?** Take the last word's state, add the difference between the two averages so that it points to the other number, and let GPT-2 finish. This is **activation steering**, from [1.3.2](../../../chapter1_transformer_interp/instructions/pages/12_[1.3.2]_Function_Vectors_&_Model_Steering.md). All pushes in the table are equally long.

| Push | Verbs that switch after 6 blocks | After 10 blocks |
|:--|--:|--:|
| Difference of averages | 0% | 96% [94–97] |
| The probe's weights | 0% | 34% [26–43] |
| Towards another last word | 0% | 0% |
| Random | 0% | 0% |

At both depths the probe reads new nouns perfectly in its home sentence. But after six blocks GPT-2 barely reacts. The push moves the gap between the logits of *are* and *is* by only 0.25, against 6.01 after ten. (A random push moves it by 0.02.) Even a push four times as long switches 0% of the verbs. Readable isn't the same as used.

The best reader isn't the best handle either: the probe's own weights switch far fewer verbs than the plain difference. In another sentence, *The dogs that we saw by the road*, the difference switches 0% after six blocks and 83% after ten.

**One limit.** Recentring works here because half of our words are plural. With 3 plurals among 30 words the average sits among the singulars, and accuracy drops to 76%. The AUC stays at 1.00.

We tried sentiment and country-or-city too, and their cutoffs failed in the same way. We chose number because GPT-2's own answer is right for every word.

When a probe fails on new text, look at the ranking before you say that the fact is gone. When it works, say which cutoff you used and where it came from.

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

GPT-2 tells a word where it stands by adding one of 1,024 learned vectors, its **position embedding**. A linear probe reads the place back from the vector. On positions it wasn't fitted on, it's off by 0.6 words on average and 3.2 at most. So there is a straight direction that means "earlier". Do GPT-2's own heads use it?

We ask heads 0.3, 0.4 and 0.7, which look at the most recent words. A head first scores every word in the text, and then the causal mask hides the later ones. The mask also hides where these heads point, so we take GPT-2's own scores without the mask and call the middle of that attention the head's **aim**.

Here is one word at place 640 of a course page: *Learn essential linear algebra concepts like matrix operations*. Head 0.7 aims 114 words later, at *course, and will also require you*. On average the three heads aim between 104 and 114 words ahead. They end up at the most recent word because it's the closest one the mask leaves them. (We count tokens and call them words.)

**Your move.** Write `line_and_wave(embeddings, here, shift, period)`.

- `embeddings` is `[1024, 768]`. Row `p` is the vector GPT-2 adds at place `p`.
- `here` is `[word]`, the places of the words we edit, and `shift` is −50 for "50 words earlier".
- `period` is 550, the wave that fits best among the 91 we tried.

Give every place `p` four features: a 1, `p` itself, and the cosine and sine of `2πp / period`. Fit all 768 coordinates to them at once, with least squares. Then return two `[word, 768]` tensors: what the **line** (the `p` feature) adds when you go from `here` to `here + shift`, and what the **wave** (cosine and sine) adds.

We add one part, or both, to the position embedding of the asking word. Only its query sees the edit. Every key stays as it was.

**Make a prediction first:** add only the line, and the probe says "50 words earlier". How far does the heads' aim move? And if you add only the wave?

<details><summary>Hint</summary>

`torch.linalg.lstsq(features, embeddings.double()).solution` is `[feature, 768]`. Subtract the features at `here` from those at `here + shift`, then multiply some of the columns by the matching rows.

</details>

```bash
python -m research_track.blocks.B03.w15
```

<details><summary>Help - how should I interpret this?</summary>

![How far each edit moves the probe and the heads' aim](figures/W15.png)

Each part moves one reader and hardly touches the other. We used 20 texts of random common words and edited 16 words in each.

| Added to the position embedding | Probe moves | Aim moves |
|:--|--:|--:|
| Real step | −50 | −46 [−47, −46] |
| Line | −50 | −1.9 [−2.1, −1.7] |
| Wave | 0 | −46 [−46, −45] |
| Line and wave | −50 | −48 [−49, −48] |
| Random, as long as the real step | −1 | +1.1 [+1.0, +1.2] |

Course pages agree. On 20 pieces of them, the line and the wave move the aim by −1.7 [−1.9, −1.5] and −46 [−47, −45]. With the wave, *operations* aims 63 words later, at *on NumPy and PyTorch*.

Is the line's step just too short? Make it as long as the real step and the probe says −273, but the aim moves by only −9.5. Nor is the line a detail of the code: it explains 25% of how the embeddings vary, and the two together explain 86%.

**The same words, another vector.** Take the real step "50 words earlier" from another place in the table and add it here:

| Step measured | Probe moves | Aim moves |
|:--|--:|--:|
| 200 words earlier | −50 | +51 [+50, +52] |
| Right here | −51 | −50 [−51, −49] |
| 100 words later | −50 | −28 [−29, −27] |
| 200 words later | −50 | +7 [+7, +8] |
| 300 words later | −50 | +44 [+43, +45] |

The probe can't tell these steps apart. For the heads, a step borrowed from 300 words away points the wrong way. A direction can be local.

**Does GPT-2 notice?** With the mask back on, a shift of −50 barely shows. The attention on the last ten words goes from 97% to 93% with the wave. At −200 it is 0% with the wave and 81% with the line.

**What this doesn't show.** The heads' "earlier" is not one straight direction, but it is linear in the cosine and the sine. These heads also grew up with this curve, so another head might still use a line. The wave repeats after 550 positions, and early words can aim one wave too far: words 200 to 280 aim 665 words ahead. We edit words 500 to 800, by 50, to avoid that.

**What didn't work.** We first tried GPT-2's famous previous-token head, 4.11. On course pages it looks one word back with 93% of its attention. Take away the word's position embedding, and it still does so with 92%. We don't know what it reads instead.

**The point.** Days and months sit on rings in [11.6](../../../chapter11_representation_geometry/instructions/pages/06_[11.6]_Feature_Manifolds_Days_Months_Space_and_Time.md), and the toy in this section plants a circle. Nobody planted this wave. A perfect probe shows that something can be read. To learn what the model reads, move it and watch the model.

</details>

**Break it.** This version averages the step over the whole table, as you might to get a clean steering vector. Which of the two readers will notice?

<details><summary>Help - what should I see?</summary>

Only the heads. Add both parts and the probe still says −50, but the heads' aim moves by −0.9. The line's step is the same everywhere, so averaging keeps it. The wave's step points a different way at every place, so averaging wipes it out.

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
