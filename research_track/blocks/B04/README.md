# Does the feature explanation survive?

Someone shows you feature 13696 of a sparse autoencoder. Here are the ten places where it fires most strongly, and the word is *and*, ten times out of ten. So you write "fires on *and*" and move on. Would you bet on the next *and*?

A sparse autoencoder rewrites a hidden state as a short list of such features. That comes with two promises: the rewritten state does the same job, and the name says what the feature does. In these five weeks you'll take the sparse autoencoders that others trained on GPT-2 Small and test both promises, on text and in ways that a dashboard doesn't show.

| Week | What you'll do |
|:--|:--|
| W16 | Rebuild GPT-2's states from a dictionary, and find a fair control for the damage |
| W17 | Compare two copies that miss by exactly the same distance, and give GPT-2 a job to do with each |
| W18 | Look for every feature again in a second training run |
| W19 | Pick the best of 24,576 features with 20 labels, then change the topic |
| W20 | Describe a feature by its strongest examples, and predict where it fires next |

You need to know what a sparse autoencoder is. [1.3.3](../../../chapter1_transformer_interp/instructions/pages/13_[1.3.3]_Interpretability_with_SAEs.md) teaches it, and [6.1](../../../chapter6_sparse_feature_methods/instructions/pages/01_[6.1]_SAE_Variants.md) and [6.3](../../../chapter6_sparse_feature_methods/instructions/pages/03_[6.3]_Feature_Splitting_Absorption_and_Dashboards.md) go further.

Work in the [exercises notebook](GPT-2-Dictionaries_exercises.ipynb) and compare with the [solutions notebook](GPT-2-Dictionaries_solutions.ipynb). Everything runs on a CPU. On our busy laptop, with four threads, a week took between one and five minutes. The code loads pinned files from your Hugging Face cache and never touches the network. If GPT-2 is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

The dictionaries are a second download, about 450 MB:

```bash
hf download jbloom/GPT2-Small-Feature-Splitting-Experiment-Layer-8 blocks.8.hook_resid_pre_768/sae_weights.safetensors blocks.8.hook_resid_pre_1536/sae_weights.safetensors blocks.8.hook_resid_pre_3072/sae_weights.safetensors blocks.8.hook_resid_pre_6144/sae_weights.safetensors blocks.8.hook_resid_pre_12288/sae_weights.safetensors blocks.8.hook_resid_pre_24576/sae_weights.safetensors --revision 174d298f1633aab71e440685c3292ce8108a5a73
```

```bash
hf download jbloom/GPT2-Small-SAEs-Reformatted blocks.8.hook_resid_pre/sae_weights.safetensors --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9
```

Each week has two exercises. The first tests a claim about a dictionary. In the second you build the rival or the control yourself. All ten use the dictionaries above.

Would another layer have told the same story? Every week has a longer run that asks. These runs aren't in the notebooks, and they need the dictionaries of the other eleven layers, about 1.7 GB:

```bash
hf download jbloom/GPT2-Small-SAEs-Reformatted --include "*/sae_weights.safetensors" --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9
```

The one for W20 also reads web text, another 30 MB:

```bash
hf download NeelNanda/pile-10k --repo-type dataset --revision 127bfedcd5047750df5ccf3a12979a47bfa0bafa
```

The dictionaries in the notebooks read the state after eight of GPT-2's twelve blocks. (ARENA also calls the state the residual stream.) We call the list of feature values a **code**, and the state that comes back from it the **copy**. Ranges in brackets are 95% intervals. Each section says what they cover, for example texts or properties. They describe GPT-2 Small and dictionaries by one author, and nothing else.

After each week, the [guide](README.md) has an optional bonus, which isn't in the notebooks: the same question with a planted dictionary.

## W16 · Build a dictionary

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

A **sparse autoencoder** rewrites a state of GPT-2 as a short sum. You met them in [1.3.3](../../../chapter1_transformer_interp/instructions/pages/13_[1.3.3]_Interpretability_with_SAEs.md). This one has learned 24,576 directions, its features. It picks about 46 of them for each word and adds them up. (A *word* here is a token, GPT-2's unit of text: a word or a piece of one.) We call it a **dictionary**, and we call the sum its **copy** of the state.

The copy isn't exact. We'll measure lengths from the dictionary's **center**, a fixed state that every copy starts from. The states have length 79 on average, and the copy misses by 37. Put the copies in place of the states after eight blocks, let GPT-2 go on, and its next-word probabilities move. We measure that damage with the **KL divergence**: the log-probability that next words lose, averaged over what GPT-2 expected before. 0 means no change. (W11 and W12 multiplied it by 100. Here and in W17 we don't, so W11's damage of 0.7 would be 0.007.)

Is the damage large? In [week 11](../B03/README.md) you compared an edit with a random push of the same size. That control looks like this here:

```python
distance = (copy - states).norm(dim=-1, keepdim=True)
random = states + distance * F.normalize(noise, dim=-1)
```

The copy does 2.6 times the damage of this control. But look at the lengths: the copy has length 62, and the random state 87. A copy leaves something out, so it's shorter. A random push is almost perpendicular to the state, so it makes it longer.

**Your move.** Write `copy_and_control(states, read, threshold, write, center, noise)`. It builds the copy, and a control that matches the distance *and* the length.

- `states` is `[text, word, 768]`: GPT-2's states after eight blocks, for 12 pieces of the course pages. They're *centered*: we subtract the average of each state's 768 numbers, as GPT-2's later blocks do anyway. (That isn't the `center` below.)
- `read` is `[feature, 768]` and `threshold` is `[feature]`: 1.3.3's `W_enc` (turned on its side) and `b_enc`. Subtract `center` from the state and take its dot product with a feature's `read` vector. Add the threshold. That's how strongly the feature fires, or 0 if it's negative.
- `write` is `[feature, 768]`, `W_dec` in 1.3.3: what each feature adds to the copy when it fires with strength 1.
- `center` is `[768]`, `b_dec` in 1.3.3. The copy starts there.
- `noise` is `[text, word, 768]`, random numbers. They point in all directions evenly.

For the control, split the copy's error in two: the part along the state's own direction, seen from the center, and the rest. Keep the first part. Give the rest the direction of `noise`, but keep its size. Return the copy and the control.

**Make a prediction first:** the copy does 2.6 times the damage of the usual control. How many times the damage of yours?

<details><summary>Hint</summary>

The state's direction is `forward = F.normalize(states - center, dim=-1)`. The error's part along it is `(error * forward).sum(-1, keepdim=True) * forward`. Take the part along `forward` out of the noise, too, before you use it.

</details>

```bash
python -m research_track.blocks.B04.w16
```

**Look at the result.** Your control matches the copy's distance and length. How does it still differ from a real change of GPT-2's state?

<details><summary>Answer</summary>

![Where the copy and two random states lie, seen from the center, and the damage each does](figures/W16.png)

In the upper panel, up means sideways from the state, *whichever way*. Two states at the same spot can point in different directions.

| Every state replaced by | Distance | Length | KL divergence | Best next word changes |
|:--|--:|--:|--:|--:|
| Random, same distance | 37 | 87 | 0.139 [0.116, 0.164] | 21% |
| Random, same distance and length | 37 | 62 | 0.298 [0.242, 0.358] | 27% |
| Dictionary's copy | 37 | 62 | 0.358 [0.310, 0.413] | 34% |

(The intervals cover the 12 texts.) Against your control, the copy does only 1.2 times the damage. Most of "2.6 times worse than random" was a length that didn't match. For scale: the copy raises GPT-2's next-word loss from 3.66 to 4.01.

**One word.** In *is Muon (introduced in late*, the state has length 82. The copy has length 72 and is turned by 19°. The usual random state has length 88, turned by 19° as well, but in another direction: they end up 27° apart. After *late*, GPT-2 expects *2012*. With both random states it still does. With the copy it says *2010*.

**What still differs?** Your noise spreads evenly over all 768 directions. Real states don't: they differ a lot along some directions and hardly at all along others. The second exercise asks whether that matters.

</details>

**Break it.** This version forgets to add `along`, the part of the error that points along the state. Which match does the control lose, the distance or the length?

<details><summary>Help - what should I see?</summary>

Both. The control is now 27 away instead of 37, and it has length 83 instead of 61. (This run uses 6 texts instead of 12, so the numbers differ a little.) That's a weaker push, so the copy looks 4.7 times as harmful as your control. A control that's too weak makes any effect look special, so print what it matches first.

</details>

### Second exercise · Is the copy worse than a natural change?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

After *is Muon (introduced in late*, the copy turns GPT-2's *2012* into *2010*, and your random push leaves it at *2012*. But that push went evenly in all 768 directions, and no text changes GPT-2's state like that. How much damage does a push do that looks like a real difference between states?

We call such a push **natural**. Take GPT-2's states on other pieces of the pages, subtract their average, and add them up with random weights. Your `copy_and_control` then gives this noise the copy's distance and length. Three things can happen:

- The natural push does less damage than the copy. Then the dictionary's errors are worse than a real change of that size.
- It does as much. Then the copy costs what any real change costs.
- It does more. Then your first control was too gentle.

And which part of the noise matters? States differ most along a few **widest** directions, so we'll also take those out.

**Your move.** Write `natural_noise(elsewhere, weights, count)`. It returns three kinds of noise, each `[text, word, 768]`: the natural noise, the same noise without its part along the `count` widest directions, and the same noise without its part along `count` random directions. The last one is the control.

- `elsewhere` is `[1524, 768]`: GPT-2's states after eight blocks, on 12 pieces that aren't in the test.
- `weights` is `[text, word, 1524]`: for each word that we push, one random number per state in `elsewhere`.
- `count` is 3, then 10, then 50. The directions in a set have length 1 and are perpendicular to each other.

**Make a prediction first:** does the natural push do less damage than the copy, as much, or more? And what changes when it loses 10 of its 768 directions, first the widest ones and then random ones?

<details><summary>Hint</summary>

`torch.linalg.svd(differences, full_matrices=False)` lists directions in the rows of `Vh`, widest first. Which decomposition makes random vectors perpendicular? And how did you take the part along `forward` out of the noise in the first exercise?

</details>

```bash
python -m research_track.blocks.B04.w16b
```

**Look at the result.** The dictionary is the same in every row. Which row would you show to somebody who asks whether its copy is good?

<details><summary>Answer</summary>

![The damage of natural pushes that lose more and more directions, next to the damage of the copy](figures/W16b.png)

| A push along | KL divergence | The copy's damage, divided by the push's |
|:--|--:|--:|
| Even noise | 0.298 [0.242, 0.358] | 1.20 [1.10, 1.33] |
| Natural noise | 0.494 [0.394, 0.602] | 0.73 [0.65, 0.81] |
| Natural noise without 10 random directions | 0.494 [0.395, 0.600] | 0.72 [0.66, 0.81] |
| Natural noise without its 10 widest directions | 0.343 [0.278, 0.414] | 1.04 [0.96, 1.16] |

(The copy costs 0.358. The intervals cover the 12 texts.) The natural push does more damage than the copy, in 11 of 12 texts. A few directions decide it: without the 10 widest, the push does about as much damage as the copy. Without 10 random ones, nothing changes.

The natural push has 30% of its squared length along these 10 directions, and the copy's error only 11%. That fits how a dictionary is trained. It's punished for squared error, and there is most to save where states differ most.

**So how bad is 0.358?** This yardstick needs no noise: give GPT-2 its own state from two blocks earlier, as if blocks seven and eight did nothing. That costs 0.340. So the copy does about as much damage as skipping two of GPT-2's twelve blocks.

**Other layers.** Here is the copy's damage divided by the push's again, with one dictionary per layer ([all twelve as a figure](figures/W16_layers.png)):

| Blocks before the copy | Even noise | Natural noise | Natural noise without its 10 widest directions |
|--:|--:|--:|--:|
| 0 | 2.64 | 1.21 | 2.03 |
| 3 | 2.02 | 0.46 | 1.86 |
| 8 | 1.25 | 0.73 | 1.08 |
| 11 | 1.57 | 1.08 | 1.31 |

Against even noise, the copy looks bad in every layer. Against natural noise, it does less damage in 9 of 12 layers and ties in the others. And in every layer, taking out the 10 widest directions changes that verdict. (`python -m research_track.blocks.B04.w16_layers` takes about 15 minutes and needs another 1.7 GB of dictionaries, so it isn't in the notebook. Its dictionary for layer 8 isn't the one from above.)

"Worse than random" needs a definition of random. Say what your control matches and where its noise points.

</details>

### Bonus · The same question with a planted dictionary

There a small classifier says whether an object is **on** a shelf, and we know which direction it reads. This is a synthetic analogue of the [Goodfire seminar's features and geometry work](../../guides/goodfire.md). The bonus studies need only Python and NumPy and take under a second.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B04.dictionary --week W16
```

Replace `W16` with that week's number. The scores for W20 have a separate reveal, so you can make your predictions first.

**The bonus experiment.** Think of the frozen state as ten coordinates that someone has mixed by an orthogonal
rotation. One coordinate is large and carries the noun *mug* versus *bowl*. A smaller one
carries *on* versus *beside*, with noise. The donor reads only the smaller coordinate.
A document supplies four examples with a common background and two of each relation.
For topics 0 and 1 the probability of agreement between `mug` and `on` is 90%.
For the new topic 2 it is 10%. Independent noise in the quiet coordinate leaves some
donor errors even when the dictionary is out of the picture.

| Split | Synthetic document seed | Documents | Rows | Role |
|---|---:|---:|---:|---|
| TRAIN | 101 | 192 | 768 | Fit the center, SAE and PCA. Use only the first eight documents' labels for ridge. |
| DEV | 102 | 48 | 192 | Nominate one atom, calibrate descriptions and fix the high-activation cutoff. |
| ID test | 103 | 72 | 288 | Evaluate on new documents from the original topics. |
| Topic 2 test | 104 | 96 | 384 | Evaluate the frozen probes and descriptions under a reversed cue. |

All rows of a document stay together. The document numbers in the console are local to
each split. The train labels never enter the SAE. No result here estimates performance on a
real text corpus. The split design, training schedule and comparison settings are in
`research_track/blocks/B04/dictionary.py`.

**W16's question.** When a photograph is compressed, a small mark can disappear while most pixels are close to
the original. Ask the same question about an activation. Train an encoder that scores eight
features, keeps at most one positive score, and decodes that score by adding a multiple of
one unit vector to the training mean. The encoder and decoder start tied and are updated
separately. Training minimizes half the summed squared reconstruction distance per row
using 550 batches of 96 sampled TRAIN rows. The learning rate is 0.08 for the first 275
steps and 0.03 for the rest. The decoder rows are renormalized after every update.

Count only positive coefficients. Zeros imposed by the TopK gate do not count. Call an atom *dead on
this split* if it never fires there. Substitute the reconstructed state into the original
binary head. Compare its outputs with a rank-one PCA reconstruction trained on exactly the
same states. Add the entire original residual back as a positive control for the substitution.

**Make a prediction first.** If the SAE and rank-one PCA have nearly the same mean squared
distance, how often will the SAE change the frozen donor's answer? Predict under 5%, 5–20%,
or over 20%. Then run `--week W16`.

### Try it · Count the flips in the raw rows (10 minutes)

Consider a shortcut that answers `on` for mugs and `beside` for bowls.
Before running the comparison, predict how the SAE's donor flip rate will differ
between examples where this rule agrees with the relation label and examples
where it disagrees. What would it take to show that the SAE follows the noun
on **every** row? What should happen when you add back the full residual?

```bash
python -m research_track.blocks.B04.exercise
```

Open [`exercise.py`](exercise.py) and complete `solve(mug, relation, donor_logits,
sae_logits, restored_logits)`. The booleans `mug` and `relation` are true for
`mug` and `on`, respectively. A logit at or above zero predicts `on`.
Use the signs of the original and SAE logits to count donor flips. Return a
2×2 array with rows for noun-rule agreement and disagreement with the label,
in that order. Use columns for no flip and flip. Also return the count of SAE
answers that match the noun rule and the count of donor flips after adding the
full residual. Rerun the command and inspect the raw rows. Find an example
where the donor changes its answer and ask whether the change fixes or causes
an error. Run `python -m pytest -q research_track/blocks/B04/test_exercise.py`
to check your implementation on a small fixture.

<details>
<summary>Reveal reconstruction metrics, raw rows and flip counts</summary>

These are the first four test rows plus the first two in which the noun rule
disagrees with the relation label. Row IDs and document IDs are local to the
frozen test split. Logits are rounded for display.

| Row | Document | Noun | True relation | Donor logit | SAE logit | Donor answer | SAE answer |
| ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| 0 | 0 | bowl | beside | +0.673 | −1.028 | on | beside |
| 1 | 0 | mug | on | +1.470 | +0.997 | on | on |
| 2 | 0 | mug | on | −0.477 | +1.125 | beside | on |
| 3 | 0 | bowl | beside | −0.045 | −1.371 | beside | beside |
| 13 | 3 | bowl | on | +4.759 | −1.283 | on | beside |
| 18 | 4 | bowl | on | +1.627 | −1.076 | on | beside |

Row 0 flips and fixes a donor error. Row 13 also flips, but the donor was
right and the SAE takes the noun shortcut. Both count once in their respective
flip columns.

```python
def solve(mug, relation, donor_logits, sae_logits, restored_logits):
    donor = donor_logits >= 0
    sae = sae_logits >= 0
    flip = donor != sae
    agree = mug == relation
    table = np.array([
        [np.count_nonzero(group & outcome) for outcome in (~flip, flip)]
        for group in (agree, ~agree)
    ])
    noun_matches = np.count_nonzero(sae == mug)
    restored_flips = np.count_nonzero((restored_logits >= 0) != donor)
    return table, noun_matches, restored_flips
```

| Noun rule versus relation | No flip | Donor flips | Flip rate |
| --- | ---: | ---: | ---: |
| Agree | 216 | 40 | 40/256 (15.6%) |
| Disagree | 3 | 29 | 29/32 (90.6%) |

The SAE makes the same predictions as the noun rule on **288/288** held-out
rows. Adding back the full residual gives **0/288** donor flips. The split
makes the shortcut easy to miss in a pooled score because most rows agree
with it. Counting separately shows where it changes this donor's answer.

```bash
python -m research_track.blocks.B04.exercise --solution
```

| Replacement on 288 test rows | Mean active | Dead | Squared distance / row | Mean donor KL (nats) | Answer flips |
|---|---:|---:|---:|---:|---:|
| SAE width 8, k=1 | 1.00 | 6 | 2.503 | 0.178 | 24.0% |
| PCA rank 1 | 1.00 | 0 | 2.491 | 0.177 | 24.0% |
| SAE plus original residual | 1.00 | 6 | 0.000 | 0.000 | 0.0% |

A donor answer flip compares against the original head on the same row. The original head
can already be wrong. For row 0, the logit goes from +0.673 to −1.028. The discarded
residual has a +1.700 logit contribution, up to rounding. Putting it back restores the
score by construction. Even relation recall alone would miss this behavior. It is 86.8%
on the 144 positive rows for all three reconstructions, which may reach the same aggregate
rate on different examples.

</details>

**Exercise.** Write your own `topk` for batches. Verify it returns a zero row when all
preactivations are negative and retains at most `k` entries. Then restore only the component
of the residual along the frozen readout. Predict which recorded metrics will recover.
Allow 15 minutes.

<details>
<summary>Check your repair</summary>

For unit readout direction $q$, restore $((x-\hat x)\cdot q)q$. The logit returns
exactly because the readout depends only on the projection onto $q$. Squared distance
need not return to zero. This projection uses privileged knowledge of the donor and is a
diagnostic upper bound for preserving its decision.

</details>

## W17 · Compare the sparsity–fidelity points

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

*book part girl morning idea team money moment house*, and so on: 24 random words. Give GPT-2 the list twice, and it copies. In the second pass, its best next word is right 99% of the time.

Now we put a copy in place of every state after eight blocks, and GPT-2 goes on from there. We compare two copies that miss by exactly the same distance at every word:

- **A dictionary** with 6,144 features, trained to copy such states.
- **One coordinate moved.** This is GPT-2's own state. Only coordinate 447 changes, and it moves as far as the dictionary's copy misses:

```python
moved = states.clone()
moved[..., 447] -= (copy - states).norm(dim=-1)
```

This is how GPT-2 goes on with each of them. The first row says what should come next, and the second what GPT-2 says with its own states.

| | | | | | | | | |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Should be | part | girl | morning | idea | team | money | moment | house |
| GPT-2 | idea | girl | morning | idea | team | money | moment | house |
| Copy A | idea | girl | morning | idea | team | money | moment | house |
| Copy B | book | girl | day | idea | team | money | idea | house |

People compare dictionaries by **sparsity**, the number of features on per word, and by **fidelity**, how good the copy is. You'll write the two usual yardsticks for fidelity. **Explained variance** compares the copy's squared error with the squared error of the simplest copy there is, the same average state for every word. It's 1 minus the fraction of variance unexplained from [6.2](../../../chapter6_sparse_feature_methods/instructions/pages/02_[6.2]_Gemma_Scope_and_Feature_Steering.md). The **KL divergence** says how far the next-word probabilities move, and 0 means not at all.

**Your move.** Write `yardsticks(states, copy, logits, copy_logits)`.

- `states` is `[word, 768]`: GPT-2's states after eight blocks, for all words of 32 lists. We call your function again for 12 pieces of the course pages.
- `copy` has the same shape.
- `logits` is `[word, 50257]`: GPT-2's scores for the next word. `copy_logits` holds its scores when it goes on from the copies.

Return the explained variance, one number for all words together, and the KL divergence from GPT-2's own probabilities to the new ones, one number per word.

**Make a prediction first:** which copy is A? And over all 32 lists, how often does each copy get the next word right?

<details><summary>Hint</summary>

The average state is `states.mean(0)`, with 768 numbers. For the divergence, start with `log_softmax(-1)` of both scores. It's the sum of `p * (log p - log q)` over the vocabulary, with `p` from GPT-2's own scores.

</details>

```bash
python -m research_track.blocks.B04.w17
```

**Look at the result.** In the printout, compare the six dictionaries. All the scores rank them almost alike. When would you still give GPT-2 a job to do?

<details><summary>Answer</summary>

![Variance explained by each copy, against how often GPT-2 repeats a list correctly with it](figures/W17.png)

Copy A is the state with the moved coordinate. GPT-2 works with it as well as with its own states.

| On the lists | Misses by | Explained variance | KL divergence | Right words |
|:--|--:|--:|--:|--:|
| Dictionary, 6,144 features | 47 | 58% | 0.594 | 74% [70%, 77%] |
| Moved in a random direction | 47 | 58% | 0.163 | 97% [96%, 99%] |
| Random, same length as the copy | 47 | 58% | 0.516 | 87% [84%, 89%] |
| Only coordinate 447 moved | 47 | 58% | 0.008 | 99% [98%, 100%] |

(The intervals cover the 32 lists.) The squared error is the same at every word, so the explained variance is the same, too. But GPT-2 gets 541 of 736 words right with one copy, and 728 with the other. The third row is your control from W16: as far away, and as long as the dictionary's copy.

**What explained variance can't see.** It asks how large the error is, not where it points. The later blocks barely read coordinate 447, as you saw in [week 11](../B03/README.md), so an error there costs them little. We made this copy by hand, so it only shows what one number can hide.

**A few points can be a lot.** From 3,072 to 6,144 features, explained variance goes from 50% to 58%, and the right words go from 40% to 74%. And ask which text a score comes from. On the lists, the six dictionaries explain from 29% to 63%. On the course pages, the same six explain from 51% to 75%.

**The KL divergence isn't the job, either.** Compare the two largest dictionaries on more lists, second pass only:

| 256 lists | Right words | KL divergence |
|:--|--:|--:|
| 12,288 features | 79.6% | 0.710 |
| 24,576 features | 80.7% | 0.857 |
| Difference | +1.1 [0.1, 2.2] | +0.147 [0.122, 0.173] |

The larger one gets a few more words right, and still it moves GPT-2's probabilities further. If you care about a job, score the job. (These numbers come from `w17_layers`, a longer run that isn't in the notebook.)

</details>

**Break it.** This version divides by the raw squared length of the states. How much variance does the simplest copy explain now, the same average state for every word?

<details><summary>Help - what should I see?</summary>

It should explain nothing, and on the lists it now explains 50%. Half of the squared length is the average state, which says nothing about any word. Everything else looks better, too: the dictionaries go from 64% to 81%, and our two copies still tie, now at 79%. (This run uses 12 lists instead of 32.) If a paper reports a high score, check what it divides by.

</details>

### Second exercise · What does the dictionary buy?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Our largest dictionary has 24,576 features. It writes a word of the course pages down as 46 numbers: how strongly each active feature fires. Could you get a copy that good without a dictionary?

The cheapest rival is **PCA**. As in W16, find the directions along which GPT-2's states differ most. Keep each state's part along the widest ones, and fill in the average state for the rest. That's one number per direction, and no training. What could come out?

- With 46 numbers per word, PCA is as good. Then the dictionary buys nothing.
- PCA needs more numbers. But once its error is as small, GPT-2 works with it just as well. Then the dictionary buys shorter descriptions.
- Even with the same error, GPT-2 works worse with PCA's copy. Then the dictionary keeps something that PCA loses.

**Your move.** Write `rival(states, elsewhere, copy, count)`.

- `states` is `[word, 768]`: GPT-2's states after eight blocks, for all words of 12 pieces of the course pages in one row.
- `elsewhere` is `[3048, 768]`: its states on 24 other pieces. Learn the average and the directions here. The dictionary hasn't seen our test either.
- `copy` is `[word, 768]`: the dictionary's copy of `states`.
- `count` is 46.

Return three things: PCA's copy with `count` directions, PCA's copy with just enough directions that its squared error (summed over all words) is no larger than the dictionary's, and how many directions that takes. Then we use the same directions on the 32 lists.

**Make a prediction first:** how many of the 768 directions does PCA need for the dictionary's error? And with so many, does GPT-2 repeat the lists better than with the dictionary's copy, equally well, or worse?

<details><summary>Hint</summary>

The directions are perpendicular, so squares add up: the error that's left is the whole squared distance from the average, minus the squares of the parts you keep. What does `cumsum` over the directions give you?

</details>

```bash
python -m research_track.blocks.B04.w17b
```

**Look at the result.** Compare the two copies with the same error, first on the pages and then on the lists. Is the difference about PCA, or about the text we fitted it on? How could you find out?

<details><summary>Answer</summary>

![Numbers per word, against the damage on the pages and the right words on the lists](figures/W17b.png)

| Copy | Numbers per word | KL divergence on the pages | Right words on the lists |
|:--|--:|--:|--:|
| Dictionary | 46 | 0.358 [0.310, 0.413] | 81% [78%, 85%] |
| PCA, as many numbers | 46 | 1.426 [1.210, 1.647] | 0% [0%, 0%] |
| PCA, same error, fitted on our pages | 216 | 0.327 [0.264, 0.392] | 13% [10%, 16%] |
| … on our pages and other lists | 244 | 0.325 [0.255, 0.398] | 89% [87%, 91%] |
| … on GPT-2's own texts | 472 | 0.532 [0.365, 0.706] | 75% [72%, 78%] |

(On the lists, the dictionary needs 62 numbers per word. PCA gets as many there in the second row.)

**The pages.** With 46 numbers per word, PCA is hopeless. With 216, it's a tie: it does less damage than the dictionary in 6 of 12 texts.

**The lists.** GPT-2 gets 81% of the words right with the dictionary's copy and 13% with PCA's. On the first list, it mostly answers with a line break. So does PCA lose how GPT-2 copies? We thought so, too. But we had fitted it on pieces of our pages, and nothing there repeats like a list. So add 32 other lists to that text, whose words never occur in the test:

```bash
python -m research_track.blocks.B04.w17b --more-text
```

(In the notebook: `show(w17b, w17b.experiment(rival=rival, fitted_on=w17b.EVERY))`.) Now PCA gets 89% right, with the same error on the pages. It wasn't PCA. It was our choice of text.

Isn't that cheating? A little, because this PCA has seen lists. So in the last row, it learns from 42 texts that GPT-2 wrote itself, and none of them is a list. It gets 75% right, but it needs 472 numbers.

**So what does the dictionary buy?** Here, a shorter copy, not a better one. PCA has one set of directions for all words, and it has to hold code, stories and lists at once. The dictionary picks a few others for each word. That takes 46 numbers instead of 216 or more, plus the names of the features.

**Other layers.** The right words on the lists again, with one dictionary per layer and PCA at the same error ([all twelve as a figure](figures/W17_layers.png)):

| Blocks before the copy | Dictionary | PCA, our pages | PCA, our pages and other lists |
|--:|--:|--:|--:|
| 2 | 95% | 74% | 89% |
| 5 | 60% | 45% | 91% |
| 8 | 89% | 21% | 93% |
| 11 | 90% | 14% | 68% |

No copy wins everywhere, but the other lists help PCA in all twelve. (`python -m research_track.blocks.B04.w17_layers` takes about 10 minutes and needs the 1.7 GB from W16. In layer 8 it uses the other run's dictionary, so that row differs from the first table.)

Before you write that a method can't do something, ask what it was fitted on.

</details>

### Bonus · The same question with a planted dictionary

Compare widths 8 and 16 at $k=1$ and $k=3$, keeping the data, batch budget,
learning rates and dictionary seed 11 fixed. For unequal width fits, sharing a seed
does not make the random initialization identical. Pair the evaluations on the same
documents. Report both the actual number of active scalars and the mean donor KL,
$D_{\mathrm{KL}}(p_{\rm donor}\Vert p_{\rm rec})$, between each pair of binary
output distributions. KL is zero when the probabilities agree, even on examples both
classify incorrectly.

**Make a prediction first.** The $k=3$ codes can carry more directions.
Will the setting that reconstructs the state best also give the smallest donor KL?
Write down a ranking before running `--week W17`.

<details>
<summary>All four settings on a shared active-count axis</summary>

![Mean squared reconstruction distance drops at three active coefficients, while KL rises for both widths](frontier.png)

| Width | k | Mean active | Dead atoms | Squared distance / row | Mean KL (nats) | Flips |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 1.00 | 6 | 2.503 | 0.178 | 24.0% |
| 16 | 1 | 1.00 | 13 | 2.495 | 0.181 | 24.3% |
| 8 | 3 | 3.00 | 0 | 0.936 | 0.198 | 25.0% |
| 16 | 3 | 3.00 | 0 | 0.839 | 0.232 | 27.8% |

At $k=1$, wider minus narrow KL is +0.003 nats with a 95% paired document interval
of [−0.004, +0.014] nats. The interval comes from 1,000 whole-document resamples with seed 59,
keeping both predictions together within every document. It describes resampling of these
72 documents with the two trained fits fixed. It does not cover varying model seeds.
For the 16-wide fit, the jump from one to three active scalars lowers reconstruction
distance and raises KL. Optimizing distance alone did not protect the quiet readout.

</details>

**Exercise.** Before running more fits, suppose you need squared distance below 1.0 and
want the lowest donor KL among those that qualify. Use the table to name a tentative
choice, then decide which split would be needed for its independent evaluation.
Regenerate the two plots with the command below and add an intermediate $k=2$ pair
on DEV in a scratch copy. Allow 20 minutes.

```bash
python -m research_track.blocks.B04.dictionary --week W17 --plot /tmp/b04-frontier.png
```

<details>
<summary>Check the selection rule</summary>

Both $k=3$ settings qualify in the table and width 8 has lower KL. That selection
used ID test outcomes. Fit and apply a rule on DEV to earn a fresh evaluation on a new
sample. Plot both added settings even if neither qualifies.

</details>

## W18 · Are the units stable?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

*What will the cross entropy be if the model can predict words with the ...* On the word *model*, 62 features of our 24,576-wide dictionary fire. Are they units of GPT-2, or habits of one training run?

We can ask, because the same author trained such a dictionary twice. Both have the same width, data source, penalty, learning rate and seed (as far as their files say). One setting differs: the other run did without "ghost gradients", a trick that revives features which stopped firing. The result differs more than that suggests: the other run fires 71 features per word, ours 46.

Each feature has a write vector, the direction it adds to the copy of a state. We say that a feature has a **twin by direction** if it and a feature of the other run are each other's best match, and the cosine between the two is above 0.9.

Why so strict? The best of 24,576 candidates always looks similar. Inside one dictionary, where all features should differ, the nearest neighbor of a feature has a median cosine of 0.55, and 99% are below 0.84. A twin has to beat that.

By this rule 64% of our features have a twin.

**Your move.** Write `shares(ours, theirs, fired, cutoff)`.

- `ours` and `theirs` are `[24576, 768]`: the write vectors of the two runs, each of length 1.
- `fired` is `[24576]`: on how many of 48,768 words from ARENA's pages each of *our* features fires.

Return three things: for each of our features whether it has a twin (true or false), the share of our features with a twin, and the share of our *firings* with a twin. A feature that fires on 500 words counts 500 times there.

**Make a prediction first:** 64% of the features have a twin. Now count every firing once instead of every feature. Does the share go up or down, and to what?

<details><summary>Hint</summary>

`cosine = ours @ theirs.T` fits in memory (2.4 GB). `cosine.max(1)` gives the best cosine for each of our features and the partner's index. `cosine.argmax(0)` gives the best match of each of *their* features.

</details>

```bash
python -m research_track.blocks.B04.w18
```

**Look at the result.** Take a feature without a twin. Is it a habit of our run? What else could it be?

<details><summary>Answer</summary>

![The share of features with a twin, by how many words a feature fires on](figures/W18.png)

It goes down. Bars on the left count features, those on the right firings. Most features are rare, but most firings come from common ones, and fewer of those have a twin. Only 6% of the features fire on 300 words or more, but they make 62% of the firings. (The two 64% are one number, since twins come in pairs.)

| | Our run | The other run |
|:--|--:|--:|
| Features with a twin | 64% | 64% |
| **Firings with a twin** | **44%** | **40%** |
| Twin rate among features that fire on 0 to 9 words | 74% | 80% |
| Twin rate among features that fire on 1,000 words or more | 33% | 30% |

We had guessed the opposite. (And "rare" isn't just "about one word". Among common features, those with over half of their strength on one word have a twin in 50% of cases, the others in 38%.)

On *model*, 22 of the 62 features have a twin. The strongest one has none by our rule, because its cosine is only 0.88. But its best match fires just as strongly there, 29.8 against 29.9. So a missing twin can also be a near miss of our rule. How often? That's the second exercise.

**The sum is stable, the parts are not.** One run's copy of the state explains 92% of the other's. And the best match of a word's strongest feature fires on that word too, 98% of the time. After the first 30 features it's 40%. If we weigh every firing by its strength, 59% and 57% belong to a twin, so most of the gap sits in weak firings. Trust the top of the list more than the tail.

**How much hangs on our rule?** With a cutoff of 0.7, 81% of features and 73% of firings have a twin. With 0.95 it's 50% and 28%. In this layer the order stays, but the size of the gap depends on the cutoff. (Between some earlier layers, a cutoff of 0.7 turns the order around.) And if we match features by when they fire instead of by direction, the gap almost closes: 40% of features and 38% of firings find a partner that fires alike (a cosine above 0.8 between their strengths). So we only say that rare features have more stable *directions*.

**What this doesn't show.** With one pair of runs, we can't tell chance from the ghost gradients.

**The point.** In [6.1](../../../chapter6_sparse_feature_methods/instructions/pages/01_[6.1]_SAE_Variants.md) you averaged over features to see whether two seeds agree. That average belongs to the dictionary. If you explain a text with features, say how you weigh them: counting firings gives 44%, and weighing them by strength gives 59%.

</details>

**Break it.** Isn't 0.9 arbitrary? This version sets the cutoff by chance: just above the best cosine that random directions reach. Compare the row "twins between two halves of the family", where no feature should find a twin.

<details><summary>Help - what should I see?</summary>

Now 83% of our features have a twin, and the gap between features and firings almost disappears. But 36.6% of the features in one half of our own dictionary find a "twin" in the other half. With the cutoff of 0.9 it was 0.0%.

Random directions are too easy to beat. They spread over all 768 dimensions, while the write vectors crowd into the part of the space where GPT-2's states lie. The fair comparison is a feature's nearest neighbor in its own run.

</details>

### Second exercise · Is a feature without a twin really missing?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

On *model*, our strongest feature has no twin, but a feature of the other run fires there just as strongly. So a missing twin can mean three things:

- **A near miss.** The other run has this feature, and its cosine is just below 0.9. Then the nearest neighbor fires like ours.
- **Pieces.** Several features of the other run share the work. Then one neighbor isn't enough, but a few together are.
- **Missing.** Nothing in the other run fires like it.

To tell them apart, we rebuild the firing. Give a few features of the other run one weight each, add up their strengths, and compare the sum with ours. But more parts always fit better, even useless ones. So half of the text chooses the weights, and the other half gives the score. We also try useless parts: three **distractors**, which only fire about as often as the real neighbors.

**Your move.** Write `rebuild(ours, neighbors, distractors, fit)` for one feature of our run.

- `ours` is `[48768]`: how strongly our feature fires on each word. Most of these are 0.
- `neighbors` is `[48768, 4]`: the strengths of the four features of the other run whose write vectors are most similar, the nearest first.
- `distractors` is `[48768, 3]`.
- `fit(parts, target)` takes `[word, part]` and `[word]`. It returns the best weights, `[part]`, none of them negative.

Return three scores: with the nearest neighbor alone, with all four, and with the nearest one and the distractors. The score is the share of variance that the rebuilt strengths explain on the second half of the words.

We call your function for 800 random features, among those that fire at least ten times in the first half and five times in the second.

**Make a prediction first:** line up all features without a twin by their score, and take the one in the middle. How much does its nearest neighbor explain, and how much do all four? What about the middle feature with a twin?

<details><summary>Hint</summary>

It's the explained variance of W17, for one feature instead of 768 coordinates. Which words may `fit` see? And why do the distractors need the nearest neighbor beside them?

</details>

```bash
python -m research_track.blocks.B04.w18b
```

**Look at the result.** Even a feature with a twin doesn't reach 1. What could be left?

<details><summary>Answer</summary>

![Each feature's score with one neighbor and with four, for features with and without a twin](figures/W18b.png)

| The middle feature of | One neighbor | Four neighbors | One and three distractors |
|:--|--:|--:|--:|
| 440 with a twin | 0.75 | 0.77 | 0.75 |
| 360 without a twin | 0.15 | 0.22 | 0.15 |
| 264 without a twin, on 1,000 words or more | 0.21 | 0.37 | 0.22 |

**Most missing twins are really missing.** Say that a feature is there if the other run explains at least half of its variance. Of the 360 without a twin, 14% are near misses: one neighbor is enough. Another 10% are there in pieces: it takes all four. The other 76% are missing. The feature on *model* was an exception. (We only tried the four nearest by direction. A feature that fires alike but points elsewhere counts as missing, too.)

**Common features are partly there in pieces.** Three more neighbors help them most. Three distractors don't help, so it isn't just that more parts fit better. And the unseen half matters: score on the words that chose the weights, and four neighbors seem to explain 0.35 for the middle feature without a twin, not 0.22.

**What's left for the twins?** Their cosine is above 0.9, but it isn't 1. And the two needn't start to fire at the same strength, since the other run fires more features per word.

**Two more pairs.** The last two columns show the middle feature, with one neighbor and then with four:

| | Have a twin | With a twin | Without a twin |
|:--|--:|--:|--:|
| Our run in the other run | 64% | 0.75, 0.77 | 0.15, 0.22 |
| The other run in ours | 64% | 0.69, 0.72 | 0.05, 0.14 |
| 12,288 features in 24,576 | 68% | 0.51, 0.61 | 0.14, 0.29 |

**Is 64% a lot?** The other run has a dictionary for every layer. In its own layer 7, only 42% of its layer 8 features have a twin, in layer 6 it's 24%, and in layer 3 it's 0% ([all layers as a figure](figures/W18_layers.png)). So two runs on one layer share more than two neighboring layers do. (`python -m research_track.blocks.B04.w18_layers` takes about 15 minutes and needs the 1.7 GB from W16, so these numbers aren't in the notebook.)

</details>

### Bonus · The same question with a planted dictionary

Fit the same width-8, $k=1$ dictionary with seed 29 on the same frozen donor and TRAIN
documents. Flat unit indexes have no meaning across fits. Match atoms by taking the
largest remaining signed cosine above the declared 0.80 cutoff, then removing both
partners from the candidate pool. This greedy rule can leave atoms unmatched and gives
a repeatable baseline for exploring more global matchers. A sign reversal would change
the effect of a nonnegative code.

To measure a matched pair, ask three separate questions on the 288 ID test rows.
Do the atoms fire on the same rows? Do their twenty largest positive activations
pick the same examples? If you subtract each atom's contribution from the original
state, do the corresponding logits move by the same amount? For firing overlap, divide
the number both fire on by the number either fires on. Fewer than twenty positive examples
makes a top-20 overlap unavailable. For a different test, add one unit of each candidate
direction to the donor state. Compare all candidate directions, those that fire at least
once on these test rows, and matches in which both partners fire somewhere on the split.

**Make a prediction first.** Can a pair with cosine above 0.98 have top-20 overlap below
0.70, or does near alignment settle its explanation? Run `--week W18`.

<details>
<summary>Seed changes, partial matches and the rotation control</summary>

The same dictionary matched 8/8 to itself. An independently seeded unit-normalized
random dictionary matched 0/8. The independent trained fit matched 2/8, leaving 15.1%
of its summed activation on unmatched atoms. The unmatched set uses the **candidate**
seed 29's mass as its denominator.

| Fit 11 → fit 29 | Cosine | Firing overlap | Top-20 overlap | Mean absolute difference between ablation logit shifts |
|---|---:|---:|---:|---:|
| 4 → 2 | 0.999 | 1.000 | 0.950 | 0.019 |
| 6 → 1 | 0.987 | 0.681 | 0.550 | 0.185 |

The second pair has nearly parallel decoder directions but the encoders fire at different
strengths and on different examples. The unit addition asks how sensitive the head is
to a direction, even if the encoder never uses it.

| Candidate subset on ID test | Atoms | Mean absolute shift (logits) | Equal-norm random control (logits) |
|---|---:|---:|---:|
| All | 8 | 2.454 | 4.037 |
| Fires at least once | 3 | 0.417 | 2.791 |
| Matched, with both partners firing | 2 | 0.406 | 1.631 |

Five candidate atoms never fire on this split. Including them raises the all-atom mean
well above the active-atom mean. Each row uses the same number of directions from an
independently generated unit-vector bank, taking the same indices as the candidate
subset. These small control sets give descriptive comparisons. A zero addition moves
the logit by 0.000. To assess the shifts from removing contributions the encoder
actually used, read the paired ablation results above.

Next, replay the identical examples with donor basis seed 17 while keeping dictionary
seed 11. The donor itself is unchanged up to re-basing, with a maximum per-row logit
difference of $1.1\times 10^{-14}$. Matching the refit atoms gives three raw matches
and two after rotating back into the reference basis. An exact rotation-only control
matches 8/8 after mapping back. Alignment removes the coordinate transform, while
refitting with the same numerical seed in a different basis can still land in a
different solution.

</details>

**Exercise.** Move the cutoff to 0.995. Predict which pair remains and how the
unmatched-mass denominator changes. Then design a stronger seed control by rotating
both the donor data and the SAE initialization into the new basis. Allow 20 minutes.

<details>
<summary>What your comparison isolates</summary>

Pair 4 → 2 remains. The denominator is still all activation in the candidate fit.
More activation may go in the numerator. The rotated initialization lets you distinguish
a changed starting geometry from a mere re-expression of the same model and data.
The 0.80 threshold was a convention. Raising it changes the definition of a match.

For a separate prevalence check, suppose a threshold catches 80% of true positives and
raises an alert on 10% of true negatives. On 1,000 examples at 20% prevalence, precision
is $160/(160+80) = 2/3$. Halve the prevalence and keep both rates fixed. Now precision
is $80/(80+90) ≈ 0.47$. A drop of this kind does not by itself establish worse
class-conditional performance. Measure both rates on the new population.

</details>

## W19 · Do sparse explanations help a classifier?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

"Feature 2830 detects plural nouns." A sentence like that often comes from a few labeled examples and a search.

We label 20 sentences about animals. In ten of them the animal is plural:

- *We followed the cats early in the morning.*
- *Nobody noticed the dog under the tree.*

Then we search the 24,576 features of a sparse autoencoder for GPT-2's state after 8 blocks. In 17 of 20 tries with other labels, the clearest is number 2830. It fires in 60 of 60 plural sentences about animals and in 0 of 60 singular ones.

What have we found? Perhaps a feature for the plural. Perhaps a feature for something narrower. Or perhaps we were lucky: with 24,576 features to choose from, one of them may fit any 20 labels. So we change the topic: *The museum honoured the firemen after the trial.*

**Your move.** Write `find_feature(codes, labels)`.

- `codes` is `[sentence, feature]`: how strongly each feature fires, averaged over the sentence's tokens.
- `labels` is `[sentence]`, True for a sentence with the property.

Return two things:

1. `[feature]`, True if all sentences with the property score strictly higher than all without it, or all strictly lower.
2. The index of the clearest of these features. Clearest means the largest distance between the averages of the two kinds, divided by the square root of their summed variances. If none separates them, take the clearest of all.

This is **sparse probing** with a single feature. Its rival is a linear probe on GPT-2's state, averaged over the tokens as well: a ridge regression on the same 20 labels. We do this for ten properties, such as French or past tense, with three topics each. Unlike in [6.1](../../../chapter6_sparse_feature_methods/instructions/pages/01_[6.1]_SAE_Variants.md), we test on a new topic.

To score a probe, we take every pair of one sentence with the property and one without. We count how often the right one scores higher, and a tie counts half. (If your feature is lower with the property in the 20 sentences, we flip its sign first.) That share is the AUC. Guessing gives 50%.

**Make a prediction first:** averaged over ten properties, what share of the pairs from a new topic does your feature rank correctly? Does the plain probe do better or worse?

<details><summary>Hint</summary>

`codes[labels].amin(0)` is the weakest sentence with the property, for all features at once. What do you compare it with? A silent feature has no spread, so add a tiny number before you divide.

</details>

```bash
python -m research_track.blocks.B04.w19
```

**Look at the result.** In the last lines of the printout, feature 2830 never fires for people or objects. So our notes said "plural animals". Which nouns would you try next to break that name? `w19.try_nouns("whales teapots")` prints on which of your nouns it fires.

<details><summary>Answer</summary>

![For ten properties, the share of sentence pairs from a new topic that each probe ranks correctly](figures/W19.png)

**It knows more than our ten nouns, but "plural animals" is still the wrong name.** We put other nouns into six of our sentences:

| Plural | It fires in | Mean strength |
|:--|--:|--:|
| 10 other animals | 60 of 60 | 16.1 |
| *Dragons*, *robots*, ... | 60 of 60 | 8.1 |
| *Trees*, *potatoes*, ... | 58 of 60 | 4.2 |
| People | 0 of 60 | 0.0 |
| *Cars*, *rocks*, ... | 3 of 60 | 0.0 |

"Animals" was our idea, because we had only tried people and objects. We have no better name. An honest note lists on which nouns it fires and on which it doesn't.

In the figure, the pale discs are all the features that separated their 20 sentences, and bigger discs hold more.

| Pairs ranked correctly | Same topic | New topic |
|:--|--:|--:|
| One feature of 24,576 | 97% [94, 100] | **81% [72, 89]** |
| A random direction, picked the same way | 89% [85, 94] | 78% [70, 86] |
| Probe on the state | 99% [98, 100] | **98% [95, 100]** |

(The intervals cover the ten properties.) On a new topic the state leads by 17 points [+9, +27], and for all ten properties. Even a probe on the average word embedding gets 93% and beats the feature for 8 of 10.

**It isn't luck.** With a random label for each of 10 sentences, a feature separated them in 77 of 200 tries. With 20, it was 0 of 200.

**What does the dictionary add?** The pick among 24,576 random directions is only 3 points behind, with an interval from -13 to +7, so we can't tell them apart. Did we choose badly? That's the second exercise.

**What this doesn't show.** All sentences come from our templates. We switched to ridge after a simpler plain probe had lost on the same topic (86%), and only then wrote each property's third topic. Tested there, the feature gets 77% and ridge 98%.

**The point.** Your labels tell you where a feature fires. They don't tell you its name. Before you write "detects plural nouns", change the topic.

</details>

**Break it.** This version uses `>=` and `<=`. It still accepts every feature it should. What else does it accept?

<details><summary>Help - what should I see?</summary>

Every shuffle now finds about 24,000 features. Nearly all are silent: they give 0, and 0 ≥ 0. The rest fire in some sentences of one kind only. In the figure, the discs collapse to 50%. Most searches still pick the same feature, because a silent one is never the clearest.

</details>

### Second exercise · More labels, another topic, or other words?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Another of the ten properties: does the speaker talk about themself? We label 20 sentences about travel, with *I* or *she*. The search usually returns feature 17780. It fires in all 60 sentences with *she* and in none with *I*. With *we* or *they*, it stays silent. What did our labels lack?

- **Other words.** All ten examples say *I*. The search has to see the same idea in different words.
- **Another scene.** It has to see what stays the same at work.
- **Numbers.** Twenty are too few to choose among 24,576 features.
- **Nothing.** The dictionary has one feature for *I* and another for *we*, but none for both.

A second topic changes scene and words at once. So we also wrote sentences that change only one:

| | *I* or *she* | *we* or *they* |
|:--|:--|:--|
| Travel | *At the airport I forgot my passport without a word.* | *In Rome we showed our map and waited outside.* |
| Work | *In the budget meeting I finished my report as planned.* | *In the budget meeting we trained our staff under pressure.* |

**Your move.** Write `what_helps(search, sample, scores)`. We call it for one property at a time, and its topics have the numbers 0, 1 and 2. Return six scores. The first five are for features found with these labels and tested on topic 2:

1. 20 from topic 0,
2. 100 from topic 0,
3. ten from topic 0, and ten that take only the scene from topic 1,
4. ten from topic 0, and ten that take only the key words from topic 1,
5. ten from topic 0, and ten from topic 1.

The sixth is the best average score over the three topics that one feature reaches.

You get:

- `sample(scene, words, count)`: labeled sentences with the scene of one topic and the key words of another (or the same), half of them with the property.
- `search(*samples)`: runs `find_feature` on them and returns the score (AUC) of its pick on each topic, `[3]`, with the sign already flipped where needed.
- `scores`: the score of every feature on every topic, `[topic, feature]`. Here no sign is flipped, so 0.1 is as good as 0.9.

We average over every order of the topics and over eight properties. (In French and in code, every word carries the property.)

**Make a prediction first:** 20 labels from one topic give 78% for these eight. What will the other five give?

<details><summary>Hint</summary>

One feature has to serve all three topics, and with the same sign. So which comes first, the average over topics or the maximum over features?

</details>

```bash
python -m research_track.blocks.B04.w19b
```

**Look at the result.** Eighty more labels bring nothing, but some sets of ten bring a lot. What do the ten labels that help tell the search?

<details><summary>Answer</summary>

![Six ways to choose one feature, and how well it does on a new topic](figures/W19b.png)

**Not more labels, and not another scene. The search needs the same idea in different words.** With 20 labels that are all alike, the feature gets 78% [68, 88]. A hundred bring nothing more, and another scene brings 2 points [+0, +3]. Other key words bring 10 [+2, +20], and both together 12 [+4, +22].

As long as every label says *I* or *she*, a feature for *she* fits as well as one for the speaker. The search picks 17780 in 19 of 20 draws, and sentences about work hardly change that. With *we* and *they* it's gone. In 10 draws the search now finds 21009, which fires on *she* and *they* but not on *him*. In 7 it finds 17698, which gets every pair with *me* and *him* right.

The gain isn't the same everywhere. It's 31 points for *first person* (orange) and 32 for *question*, where one topic repeats the same few words. For the other six it's at most 8.

**98% is a ceiling.** That choice saw the labels of the test topic. Without them it's 92% [87, 97]. And labels that mean nothing (a random one for each key word) still give 64%.

**There are other cures.** One feature from a very wide dictionary, chosen with labels that are all alike, is the worst case. The same 20 labels get 92% with a dictionary of only 768 features, 94% with a small probe on 20 features, and 97% with the plain probe. (Random directions stay at 72%, with other words or without. So now the dictionary does add something.)

**Does it carry over?** We also tried SmolLM2 and Qwen2.5. We have no dictionaries for them, so we choose among the neurons of one MLP. (That's `w19_models`. It takes about 15 minutes and isn't in the notebook.) There the cure hardly works. Other words bring 4 points [+1, +7] in GPT-2, -1 [-4, +2] in SmolLM2 and 0 [-2, +3] in Qwen2.5. With both changes, Qwen2.5 gains 4 [+0, +7]. (The best neurons reach 90% to 96%.)

And sometimes there is no such feature. In a dictionary for the state before GPT-2's first block, even the best gets only 70%.

</details>

### Bonus · The same question with a planted dictionary

Predict the true relation using all ten raw coordinates, eight PCA coordinates, eight
seeded random orthonormal projections or eight SAE code coordinates. Dimensions fit
in the ten-dimensional state. The SAE has eight output slots but only one can be
positive per row, so the two notions of capacity differ. All four ridge fits use the
same 32 labeled TRAIN rows from eight documents, the same penalty 0.1 and the same zero
decision threshold. Center on training data. Avoid per-feature scaling so that the
comparison retains the variance geometry. The fixed penalty applies to the coefficients
in each method's own units.

In topic 2 the cue reverses. Fix a practical equivalence margin of ±5 percentage
points on the SAE-minus-raw accuracy difference before inspecting the scores. Compare
per-topic counts and the document-resampled difference on the shifted topic.

**Make a prediction first.** On topics 0 and 1, will any pair of probes differ by more
than five points? Which probe will best retain accuracy on topic 2? Run `--week W19`.

<details>
<summary>Same 32 labels, new topic</summary>

| Representation | Topic 0 | Topic 1 | Topic 2 |
|---|---:|---:|---:|
| Raw | 128/144 | 127/144 | 141/384 (36.7%) |
| PCA | 127/144 | 127/144 | 43/384 (11.2%) |
| Random projection | 120/144 | 125/144 | 58/384 (15.1%) |
| SAE | 128/144 | 128/144 | 33/384 (8.6%) |

The raw probe beats the SAE on topic 2 by 28.1 points. The signed difference
SAE minus raw has a 95% paired document interval of [−32.8, −23.7] percentage points,
outside the declared equivalence band. Both score below the always-`on` baseline on
topic 2. The frozen donor reads the quiet coordinate and scores 339/384 on topic 2.
Knowing the quiet direction by construction gives it a different information budget
from a probe fitted to 32 labels. The interval is conditional on the fixed labeled
subset and this one constructed new topic.

</details>

**Exercise.** Draw fresh eight-document labeled subsets from TRAIN and compare their
paired topic-2 results. Keep their IDs common across methods. Then write down a
separate scale-matched ridge comparison you would run on new held-out documents.
Allow 25 minutes.

<details>
<summary>What stays paired</summary>

Within one repeat, use the same eight documents for all probes and the same held-out
documents for evaluation. Spread across labeled subsets captures label-sampling
sensitivity. Bootstrapping the existing 96 test documents conditional on one fit
does not estimate that quantity. To isolate scale, use DEV to decide on training-only
feature scaling or tune a penalty for each representation under the same label budget,
then freeze that comparison before using a new holdout.

</details>

## W20 · Make a description predict new activations

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

What does feature 13696 of the 24,576-wide dictionary stand for? A dashboard answers with the examples on which it fires most strongly. These are the ten strongest in half of our course text:

```text
c$ for sample $n$,‹ and› $y_{
of both real and fake images,‹ and› see how they
ursively launch their own processes,‹ and› they'll only
IST` to load in data,‹ and› then (option
our data's mean and variance,‹ and› we use this
a model except the last few,‹ and› perform gradient descent
ients during backpropagation,‹ and› `parents`
being a simple elementwise multiplication,‹ and› the second equation
, expected value and standard deviation,‹ and› helpful to understand
layer into the input of another,‹ and› create increasingly expressive
```

Ten times *and*. So we write "fires on *and*". Hundreds of features look as tidy as this one.

A good description predicts. The other half of the text is new to it, so let's count there, in both directions. When the feature fires, is it on the word? And when the word appears, does the feature fire? (We count tokens and call them words. A comma and a line break are words too.)

**Your move.** Write `both_ways(old, old_word, new, new_word, k)`.

- `old` is `[word, feature]`: how strongly each feature fires on each of the 24,384 words of the old text, and 0 where it's silent. `new` is the same for the new text.
- `old_word` and `new_word` are `[word]`: which word (token id) stands in each row.

Describe each feature by the words of its `k` strongest examples in the old text. Predict that it fires wherever one of these words appears in the new text, and nowhere else. Then return two `[feature]` tensors: how often a described word makes the feature fire, and how often a firing is on a described word. Any strength above 0 is a firing.

Your function gets the features 256 at a time. We only take those that fire at least 20 times in the old text and at least once in the new, and whose word appears at least 10 times in the new text. So you never divide by 0.

**Make a prediction first:** 768 features pass these rules and show one word ten times. How often does such a word make its feature fire in the new text? Guess the median over the features.

<details><summary>Hint</summary>

`old.topk(k, dim=0).indices` is `[k, feature]`, and `old_word[...]` turns it into words. `new_word[:, None, None] == described` compares every new word with all `k` words of every feature.

</details>

```bash
python -m research_track.blocks.B04.w20
```

**Look at the result.** The 768 features show only 186 different words. The printout gives each median twice, once with every feature counted once and once with every word counted once (a word gets the median of its features). How can both numbers be true?

<details><summary>Answer</summary>

![How often a firing is the word, and how often the word makes the feature fire, by how common the word is](figures/W20.png)

Our feature 13696 fires 59 times in the new text, and 48 of these are on *and*. (We chose this example afterwards, because its two rates are close to the medians below.) So far the description looks good. *And* appears 146 times there, and the feature fires on the same 48. It stays silent in *just copy and paste the code*. A dashboard can't warn you, because it picks examples where the feature fires.

Now all 768 features:

| Median, if we count | It fires → it's the word | The word appears → it fires |
|:--|--:|--:|
| Every feature once | 82% | **32%** |
| Every word once | 61% | **94%** |

Take one of the *features* at random, and its word will often leave it silent. Take one of these 186 *words* at random, and its typical feature nearly always fires. Both are true, because most of the words are rare, but most of the features belong to common words:

| The word appears in the new text | Features | Words | Fires → it's the word | The word → it fires |
|:--|--:|--:|--:|--:|
| 10 to 19 times | 65 | 51 | 46% | 100% |
| 20 to 49 times | 169 | 87 | 71% | 88% |
| 50 to 199 times | 204 | 36 | 78% | 40% |
| 200 to 999 times | 204 | 10 | 87% | 9% |
| 1,000 times or more | 126 | 2 | 95% | 7% |

A common word is shared. 54 features show *the* ten times, and on an average *the* 6.9 of them fire. The dashboard doesn't say that 53 others look the same. Does each of them watch another context? [6.3](../../../chapter6_sparse_feature_methods/instructions/pages/03_[6.3]_Feature_Splitting_Absorption_and_Dashboards.md) shows that for one hand-picked feature. The second exercise asks it for many.

**A part of the 100% is our rule.** If a word appears 15 times in the old text, ten equal examples already mean that the feature fires on two thirds of them. For a word with 1,000 places they force only 1%. So the 100% for rare words says little, but the low rates for common words aren't our doing.

**A repair.** Next to the ten strongest examples, show up to twenty random appearances of the word in the old text and count how often the feature fires. That rate is off by 6 points on average in the new text.

**What this doesn't show.** Both halves come from the same seven ARENA pages. After W19 you should ask about another topic. 588 of the features pass our rules on web text, too. For them the median falls from 17% here to 13% there, and over words from 76% to 57%. (That's `w20_models`. It takes about 10 minutes and isn't in the notebook.) And most features aren't tidy at all. Over all 4,664 features that pass our other filters, a listed word makes the median feature fire 5% of the time.

**The point.** Ten examples show where a feature fires. They never show its word with the feature silent, and for a common word that's the usual case. And as in W18, an average needs its unit: did you count features or words?

</details>

**Break it.** This version tests the description on the ten strongest examples of the new text. That's new text too, so what's wrong with it?

<details><summary>Help - what should I see?</summary>

Both medians become 100%, over features and over words. This version only looks where the feature fires most strongly. So "the word appears, does it fire?" can hardly get a no.

</details>

### Second exercise · 54 features show *the* ten times. Do their examples tell them apart?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Here are two of these 54 features, with three of the ten examples each. (We chose them after we knew the results.)

```text
feature 4200                             feature 2982
from each other in‹ the› latent space    is lost. See‹ the› first image
versions of things in‹ the› course.      G`; see‹ the› dropdown
`forward` in‹ the› modules we            ize with (see‹ the› next drop
```

"Fires on *the*" describes both, but it leaves out the word before. All ten examples of 4200 read *in the*. Those of 2982 are mixed: *See the*, *reading the*, *use the*, *for the*, and one *in the* as well. So let's describe 4200 as "*the* after *in*", and 2982 by its own list of words before *the*. What will that buy in new text?

- **Nothing.** The word before is an accident of ten examples.
- **A better place, but no name.** After some words, every *the* feature fires more. Then the description of 4200 also works for 2982.
- **A description of its own.** Each feature fires where its own examples say, and not where those of the others say.

"4200 fires more often after *in* than elsewhere" fits the second and the third. To tell them apart, we have to lend descriptions out.

**Your move.** Write `own_and_borrowed(old, old_before, new, new_before, k)`. We call it once for each word, with all features that show this word ten times.

- `old` is `[old place, feature]`: how strongly each feature fires at each appearance of the word in the old text, and 0 where it's silent. `new` is the same for the new text.
- `old_before` is `[old place]` and `new_before` is `[new place]`: the word (token id) before each appearance.

Describe each feature by the words before its `k` strongest old places. A description names a new place if one of these words stands before it. Return three rates, each `[feature]`:

1. How often does the feature fire at the new places that its own description names?
2. How often does it fire at the places that another feature's description names? Average over all the other descriptions.
3. How often does it fire at any new place?

We only take features whose description has at least five predicted positions in the new text, and words with at least two such features. That leaves 574 features and 78 words. (For *the*, it's 51 of the 54.)

**Make a prediction first:** wherever its word appears, the median feature fires 21% of the time. What will the median be with its own description, and with a borrowed one?

<details><summary>Hint</summary>

Start with a table of `[description, feature]`: how often does each feature fire where each description says? If two tables hold zeros and ones, `named.T @ fires` counts the firings. Where in the result do you find a feature's own description, and where the borrowed ones?

</details>

```bash
python -m research_track.blocks.B04.w20b
```

**Look at the result.** Many dots lie on the line, so a borrowed description works as well as the feature's own. Where on the line do most of them sit? Why does the description help nothing there?

<details><summary>Answer</summary>

![How often each feature fires where its own description says, against where the others' descriptions say](figures/W20b.png)

One pair first. Feature 4200 fires on 26 of the 460 new *the*. Of the 33 after *in*, it fires on 21. Feature 2982 fires on 9 of the 62 places that its own list names, but on only 1 of the 33 after *in*.

| 574 features, medians | How often the feature fires |
|:--|--:|
| Where its own description says | **65% [47, 86]** |
| Where the others' descriptions say | 24% [12, 52] |
| Wherever the word appears | 21% [13, 48] |

(For the intervals we resample whole words.) A borrowed description is hardly better than the word alone, so the own one knows something about its feature. How much? These medians are 41 points apart, but the typical feature gains less: 22 points on average [+17, +28], and the median feature 11.

**For whom does it help nothing?** 143 of the 574 features gain at most one point. 76 of them fire on 90% or more of their word's places anyway. They sit in the top right corner, where there's nothing left to explain. Perhaps the others wait for something else than the word before.

**Does it tell the features apart?** Only partly. For 146 of the 574 features, the own description beats every other one for that word. If we handed the descriptions out at random, it would be about 34. For all the rest, some other feature's list does at least as well.

**What it misses.** Of all its firings, the median feature has only 31% at the places that its own description names. And even there, the median *the* feature (orange) fires on just 26%. One more word helps, but it isn't the whole context.

**Does it carry over?** (That's `w20_models` again.) With a dictionary for each layer, from another training run, the own description leads by 16 to 22 points after 3 blocks and later. Before the first block, GPT-2's state holds only the word and its position. So the word before can't matter there, and it doesn't. On web text the lead is 12 points [+9, +16], for 256 features and 21 words.

</details>

### Looking back · Five claims, five rivals

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

No code this time. Each week left you with a sentence that would fit on a slide:

1. **W16.** A dictionary's copy does more damage than a random push of the same size.
2. **W17.** Two copies can explain the same variance, and GPT-2 works well with only one of them.
3. **W18.** Rare features are more stable than common ones.
4. **W19.** The dictionary has the feature. Labels that all use the same words just don't find it.
5. **W20.** Ten equal examples don't tell you how often their word makes the feature fire.

For each sentence, write down the comparison that supports it best, and its strongest rival: another story that would explain the same comparison. Then say which result would decide between the two, and whether you've seen it.

At the end, choose. **Which sentence would you take off the slide first, and why?**

<details><summary>Answer</summary>

These are our notes. Yours may be better.

| | Best support | Strongest rival | What we know about the rival |
|:--|:--|:--|:--|
| 1 | The copy does 1.2 times the damage of a push with the same distance and length | The kind of noise decides it. Real states don't differ evenly in all directions | It's right. Against pushes that look like real changes, the copy does less damage |
| 2 | 74% against 99% right words, with the same error at every word | The dictionary's copy is also shorter | It explains a part. A random push that is just as short gets 87% |
| 3 | 64% of the features have a twin, but only 44% of the firings | The matching rule decides it | Still open. If we match by when features fire, it's 40% and 38% |
| 4 | 78% with 20 labels that are all alike, 89% if ten of them use other words, 98% for the best feature | The labels are good enough. It's a mistake to pick one of 24,576 features | It's right, too. With the same 20 labels, one of only 768 features gets 92%, and 20 features together get 94% |
| 5 | The word makes the median feature fire 32% of the time | It depends on what you count | Also right. Over words the median is 94% |

We'd take the first one off. The answer flips with the kind of noise, so the sentence isn't finished until it says which push. The third is a good choice as well: its gap depends on the matching rule, and we only have one pair of runs.

The second and the fifth are hard to attack, and that's because they claim little. "This can happen" needs one good example. The fourth claims more, and it already failed once: with neurons instead of features, other words hardly helped.

Did you choose another one? Then check your reason: does it name a result that would put the sentence back on the slide?

</details>

### Bonus · The same question with a planted dictionary

On DEV, nominate the width-8 atom with the largest mean activation gap between *mug*
and *bowl*. Fix “high” as strictly above the 75th percentile of that atom's DEV
activations. Compare rival descriptions using numerical predictions fitted on DEV.
One predicts a constant response for each relation and one predicts a constant
response for each noun. A revised noun rule also gets the generator's strength
value within the *mug* group. The caption alone does not include that scalar.
The thresholds and fitted descriptions travel unchanged to topic 2.

A description can correctly locate which contexts activate the atom, yet miss when
the activation is unusually strong. Measure both tasks. For high activation use
the four detection counts. For strength use absolute error in activation units,
once averaging all rows and once averaging the four noun–relation cell means
equally.

**Make a prediction first.** Will *mug beside* or *bowl on* have more high activations?
If your description just says “mug,” will its single fitted value correctly predict
the high-activation tail? Run `--week W20` for the two ways to proceed.

**Exercise.** Have a partner run the export and send you just the packet before you see
any scores or the scoring code. The packet supplies 24 labeled DEV captions, the
fixed high-activation cutoff, and 384 shuffled held-out captions with trial IDs. Make a
binary high flag and a numerical activation estimate for every trial. A concise
condition-to-prediction rule can fill the repeated captions. Give both caption-only
observers the same packet. To test changed access, export a second packet with
`--include-strength`, which adds the synthetic input scalar without changing IDs.
Allow 25 minutes.

```bash
python -m research_track.blocks.B04.dictionary --blind-packet > /tmp/b04-captions.json
python -m research_track.blocks.B04.dictionary --blind-packet --include-strength > /tmp/b04-strength.json
```

Save your submission as a JSON list with one record per `trials` ID. For example,
`{"id": "case-001", "high": false, "activation": 0.0}` is a valid individual record.
The two predictions are scored separately. A facilitator can score frozen submissions
locally and return the aggregate metrics.

```bash
python -m research_track.blocks.B04.dictionary --score-predictions /tmp/b04-submission.json
```

For the solo comparison, first record your forecast, then run
`python -m research_track.blocks.B04.dictionary --week W20 --reveal-w20`
or open the results below. If you are taking part as a blinded analyst, save the
solo comparison for after you submit.

<details>
<summary>The lexical decoys and the failed explanation</summary>

The nominated atom is 6 and the cutoff is 2.750. A rule for *on* has large strength error
under the cue shift. A constant *mug* score is much closer in strength but still
predicts zero high activations. Adding strength recovers 37 of the 77 high activations,
with 24 false alerts.

| Description | TP | FP | FN | TN | Pooled MAE | Equal-cell MAE |
|---|---:|---:|---:|---:|---:|---:|
| Relation | 0 | 0 | 77 | 307 | 2.322 | 1.397 |
| Noun | 0 | 0 | 77 | 307 | 0.116 | 0.135 |
| Noun and strength | 37 | 24 | 40 | 283 | 0.107 | 0.124 |

*Mug beside* has 71 high activations out of 173, while *bowl on* has zero out of
178. The other cells have 6/14 high for *mug on* and 0/19 for *bowl beside*. Pooled
strength error emphasizes the common cue-conflict rows. Equal-cell error asks how the
rule does on a typical noun–relation cell in this experiment. Keep support next to the
scores because the small cells contribute as much to the equal-cell measure.

A description that survives here is “the atom tracks the synthetic mug cue, and its
strength varies with the cue magnitude.” That describes the atom. The frozen donor's
head still reads the quiet relation coordinate.

</details>

<details>
<summary>What to record for the next analyst</summary>

Record the frozen threshold, both predictions and whether each description saw the
strength. The scorer pairs by ID and reports the four detection counts, pooled MAE
and equal-cell MAE. Compare rules with the same input access to assess a description
change. Compare the extra-input arm separately to assess the value of the strength
scalar. The course ships the synthetic generator. Giving observers access to the
scorer or feedback between attempts would end blinding. The fixed programmatic
descriptions above supply a solo comparison.

</details>
