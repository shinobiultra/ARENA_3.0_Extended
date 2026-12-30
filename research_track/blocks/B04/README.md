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

Work in the [exercises notebook](GPT-2-Dictionaries_exercises.ipynb) and compare with the [solutions notebook](GPT-2-Dictionaries_solutions.ipynb). Everything runs on a CPU. On our very busy laptop, with three threads, the cells of one week took between two and eight minutes in total. The code loads pinned files from your Hugging Face cache and never touches the network. If GPT-2 is missing, download it once (about 550 MB):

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

The one for W20 and one for W17 (`w17_texts`) also read web text, another 30 MB:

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

The copy isn't exact. We'll measure lengths from the dictionary's **center**, a fixed state that every copy starts from. The states have length 79 on average, and the copy misses by 37. Put the copies in place of the states after eight blocks, let GPT-2 go on, and its next-word probabilities move. We measure that damage with the **KL divergence**: the log-probability that next words lose, averaged over what GPT-2 expected before. 0 means no change. (W11 and W12 showed it times 100.)

Is the damage large? In [week 11](../B03/README.md) you compared an edit with a random push of the same size. That control looks like this here:

```python
distance = (copy - states).norm(dim=-1, keepdim=True)
random = states + distance * F.normalize(noise, dim=-1)
```

The copy does 2.6 times the damage of this control. But look at the lengths: the copy has length 62, and the random state 87. A copy leaves something out, so it's shorter. A random push is almost perpendicular to the state, so it makes it longer.

**Your move.** Write `copy_and_control(states, read, threshold, write, center, noise)`. It builds the copy, and a control that matches the distance *and* the length.

- `states` is `[text, word, 768]`: GPT-2's states after eight blocks, for 12 pieces of the course pages.
- `read` is `[feature, 768]` and `threshold` is `[feature]`: 1.3.3's `W_enc` (turned on its side) and `b_enc`. Subtract `center` from the state and take its dot product with a feature's `read` vector. Add the threshold. That's how strongly the feature fires, or 0 if it's negative.
- `write` is `[feature, 768]`, `W_dec` in 1.3.3: what each feature adds to the copy when it fires with strength 1.
- `center` is `[768]`, `b_dec` in 1.3.3. The copy starts there.
- `noise` is `[text, word, 768]`, random numbers. They point in all directions evenly.

The control is as far from the state as the copy, and as long as the copy. Off the state's own direction, it goes where `noise` points. Return the copy and the control.

**Make a prediction first:** the copy does 2.6 times the damage of the usual control. How many times the damage of yours?

<details><summary>Hint</summary>

Split the copy's error in two: the part along the state's own direction, seen from the center, and the rest. Which of the two can you turn without changing the distance or the length? And `noise` has a part along the state, too. `F.normalize(states - center, dim=-1)` is the state's direction.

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
| Random, stretched to full length | 37 | 79 | 0.185 [0.152, 0.220] | 24% |
| Copy, stretched to full length | 37 | 79 | 0.331 [0.277, 0.391] | 32% |

(The intervals cover the 12 texts.) Against your control, the copy does only 1.2 times the damage. So was most of "2.6 times worse than random" just a length that didn't match?

**It depends on what you match.** Being too short is a part of the dictionary's error, and your control has it, too. So let's stretch both to the length of the state instead. They're still equally far away from it, but now the copy does 1.8 times the damage [1.6, 1.9], in 12 of 12 texts. Neither comparison is wrong. Say what you matched, and why.

**One word.** In *is Muon (introduced in late*, the state has length 82. The copy has length 72 and is turned by 19°. The usual random state has length 88, turned by 19° as well, but in another direction: they end up 27° apart. After *late*, GPT-2 expects *2012*. With both random states it still does. With the copy it says *2010*.

**What still differs?** Its direction. Your noise points anywhere, and real states don't differ like that. The second exercise asks whether that matters.

For scale: the copy raises GPT-2's next-word loss from 3.66 to 4.01.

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

After *is Muon (introduced in late*, the copy turns GPT-2's *2012* into *2010*, and your random push leaves it at *2012*. That push was equally likely to point in any direction. How much damage does a push do if it tends to point where the states vary most?

We call this synthetic push **natural**. It uses the spread of the states before we match distance and length. We don't measure any actual edits to the text. Take GPT-2's states on other pieces of the pages, subtract their average, and add them up with random weights. Your `copy_and_control` then gives this noise the copy's distance and length. Three things can happen:

- The natural push does less damage than the copy. Then the dictionary's errors are worse than this matched noise.
- It does as much. Then this control and the copy cost about the same.
- It does more. Then your first control was too gentle.

And which part of the noise matters? States differ most along a few **widest** directions, so we'll also take those out.

**Your move.** Write `natural_noise(elsewhere, weights, count)`. It returns three kinds of noise, each `[text, word, 768]`: the natural noise, the same noise without its part along the `count` widest directions, and a control. Suppose the second noise does less damage. Is that because the *widest* directions are gone, or because any `count` directions are gone? Your control should tell these two apart. Remove the same number of directions. Choose them independently of the states, with every orientation equally likely.

- `elsewhere` is `[1524, 768]`: GPT-2's states after eight blocks, on 12 pieces that aren't in the test.
- `weights` is `[text, word, 1524]`: for each word that we push, one random number per state in `elsewhere`.
- We try `count` values of 3, 10, 50 and a larger value chosen to match the energy removed. The directions in a set have length 1 and are perpendicular to each other.

**Make a prediction first:** does the natural push do less damage than the copy, as much, or more? And what changes when it loses 10 of its 768 directions, first the widest ones and then those of your control?

<details><summary>Hint</summary>

`torch.linalg.svd(differences, full_matrices=False)` lists directions in the rows of `Vh`, widest first. For the control, try standard normal draws. What direction would you favor if you drew only positive numbers? `torch.linalg.qr(A).Q` makes the columns of `A` perpendicular, each with length 1. And how did you take the part along the state out of the noise in the first exercise?

</details>

```bash
python -m research_track.blocks.B04.w16b
```

**Look at the result.** Is removing ten random directions a fair control for removing the ten widest? Compare the share of the noise each takes out.

<details><summary>Answer</summary>

![The damage of natural pushes that lose more and more directions, next to the damage of the copy](figures/W16b.png)

| A push along | KL divergence | Copy ÷ push | Best next word changes | Copy ÷ push |
|:--|--:|--:|--:|--:|
| Even noise | 0.298 [0.242, 0.358] | 1.20 [1.10, 1.33] | 27% | 1.24 [1.16, 1.35] |
| Natural noise | 0.494 [0.394, 0.602] | 0.73 [0.65, 0.81] | 36% | 0.96 [0.91, 1.01] |
| Natural noise without 10 random directions | 0.494 [0.395, 0.600] | 0.72 [0.66, 0.81] | 36% | 0.96 [0.90, 1.02] |
| Natural noise without 228 random directions | 0.435 [0.350, 0.527] | 0.82 [0.74, 0.92] | 32% | 1.06 [0.99, 1.12] |
| Natural noise without its 10 widest directions | 0.343 [0.278, 0.414] | 1.04 [0.96, 1.16] | 28% | 1.21 [1.15, 1.26] |

(The copy costs 0.358 and changes 34%. The intervals cover the 12 texts. The rows with random directions depend on the draw.)

**It depends on the measure.** By KL divergence, the natural push does more damage than the copy, in 11 of 12 texts. But it changes the best next word about as often. Without its 10 widest directions, the KL divergence is about the same, and the copy changes more next words, in 12 of 12 texts.

**Is it the directions, or how much we take away?** Ten random directions hold 1% of the noise, and the 10 widest hold 30%. So the fair control takes out 228 random ones. That helps, too, but less than half as much. So these ten do more damage than their size explains.

(Matching distance and length puts a part of them back: 15% of the filtered push lies along the 10 widest, and 11% of the copy's error.)

**So how bad is 0.358?** This yardstick needs no noise: give GPT-2 its own state from two blocks earlier, as if blocks seven and eight did nothing. That costs 0.340 (in the longer run below). So the copy does about as much damage as skipping two of GPT-2's twelve blocks.

**Other layers.** By KL, the verdict flips there, too. Against even noise, the copy does more damage in all twelve layers. Against natural noise, the copy costs less on average in ten layers. If we require the whole ratio interval to lie below 1, it does less in 9 of 12. The other three intervals include 1 ([all twelve as a figure](figures/W16_layers.png)). (`python -m research_track.blocks.B04.w16_layers` takes about 15 minutes and needs another 1.7 GB of dictionaries, so it isn't in the notebook.)

"Worse than random" needs a definition of both words. Say where your noise points and how you measure the damage.

</details>

### Bonus · The same question with a planted dictionary

In all five bonus studies, a small classifier says whether an object is **on** a shelf, and we know which direction it reads. This is a synthetic analogue of the [Goodfire seminar's features and geometry work](../../guides/goodfire.md). The bonus studies need only Python and NumPy and take under a second.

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

This is how GPT-2 goes on, with its own states and with each copy:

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

The average state is `states.mean(0)`, with 768 numbers. For the divergence, start with `log_softmax(-1)` of both scores. It's an average over the vocabulary. Which of the two distributions gives the weights?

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
| Dictionary, 6,144 features | 47 | 58% | 0.594 | 73.5% [69.7%, 77.2%] |
| Moved in a random direction | 47 | 58% | 0.163 | 97.3% [95.8%, 98.5%] |
| Random, same length as the copy | 47 | 58% | 0.516 | 86.5% [83.8%, 89.1%] |
| Only coordinate 447 moved | 47 | 58% | 0.008 | 98.9% [98.1%, 99.6%] |

(We score 23 next words per list. The intervals cover the 32 lists. The third row is your control from W16.) Both copies miss by the same distance at every word, so they explain the same variance. But GPT-2 gets 541 of 736 words right with one, and 728 with the other.

**What explained variance can't see.** It asks how large the error is, not where it points. The later blocks barely read coordinate 447, as you saw in [week 11](../B03/README.md), so an error there costs them little.

**A few points can be a lot.** From 3,072 to 6,144 features, explained variance goes from 50% to 58%, and the right words go from 40% to 74%. If you care about a job, score the job.

</details>

**Break it.** This version divides by the raw squared length of the states. How much variance does the simplest copy explain now, the same average state for every word?

<details><summary>Help - what should I see?</summary>

It should explain nothing, and on the lists it now explains 50%. Half of the squared length is the average state, which says nothing about any word. Everything else looks better, too: the six dictionaries now score 64% to 81% (29% to 63% with the right formula, on all 32 lists), and our two copies still tie, now at 79%. (This run uses 12 lists.) If a paper reports a high score, check what it divides by.

</details>

### Second exercise · What does the dictionary buy?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 30 minutes on this exercise.
> ```

Our largest dictionary learned 24,576 features from web text. On the course pages it writes each word down as 46 numbers on average, one strength for each active feature, plus the indices of those features. Could you get a copy that good without a dictionary?

A simple rival is **PCA**. As in W16, find the directions along which GPT-2's states differ most, here on our course pages. Keep each state's part along the widest ones, one number per direction, and fill in the average state for the rest. The directions are the same for every word, so they need no indices. What could come out?

- With 46 numbers per word, PCA is as good.
- PCA needs more numbers, but with enough of them GPT-2 works with its copy just as well.
- Even with the same error on the same text, GPT-2 works worse. Then the dictionary keeps something that PCA loses.

**Your move.** Write `rival(states, elsewhere, copy, count)`.

- `states` is `[word, 768]`: GPT-2's states after eight blocks, for all words of 12 pieces of the course pages in one row.
- `elsewhere` is `[3048, 768]`: its states on 24 other pieces.
- `copy` is `[word, 768]`: the dictionary's copy of `states`.
- `count` is 46.

Return three things:

1. PCA's copy with `count` directions.
2. PCA's copy with the fewest directions whose squared error, summed over all words, is no larger than the dictionary's.
3. That number of directions.

Fit the average state and directions on `elsewhere` alone. Use `states` and `copy` only to choose the number. Then we rebuild GPT-2's states on the 32 lists from the same directions, and the same number of them.

**Make a prediction first:** how many of the 768 directions does PCA need for the dictionary's error on the pages? And with so many, does GPT-2 repeat the lists better than with the dictionary's copy, equally well, or worse?

<details><summary>Hint</summary>

The directions are perpendicular, so squares add up: the error that's left is the whole squared distance from the average, minus the squares of the parts you keep. What does `cumsum` over the directions give you?

</details>

```bash
python -m research_track.blocks.B04.w17b
```

**Look at the result.** What changes when you match the error on the lists instead of the pages?

<details><summary>Answer</summary>

With 216 numbers, PCA matches the dictionary's error on the pages. But on the lists, GPT-2 gets 81% of the words right with the dictionary's copy and 13% with PCA's. Does PCA lose what GPT-2 needs to repeat a list?

![Numbers per word, against the explained variance and the right words on the lists](figures/W17b.png)

| Copy | Numbers per word | Variance explained on the lists | Right words on the lists |
|:--|--:|--:|--:|
| Dictionary | 62 | 63.4% | 81.4% [78.1%, 84.5%] |
| PCA, as many numbers | 62 | −3.0% | 0.0% [0.0%, 0.0%] |
| PCA, same error on the pages | 216 | 30.8% | 12.6% [9.9%, 15.5%] |
| PCA, same error on the lists | 422 | 63.4% | 83.4% [80.3%, 86.5%] |

(Below 0% means worse than the average state of the lists.)

We chose 216 to match the error on the *pages*. With 422 numbers, PCA has the dictionary's error on both passes of the lists together, and GPT-2 gets 83% right. (We chose 422 on these very lists. New lists may need another number.) After 3 to 7 blocks, PCA with the same error on the lists even beats the dictionary, but it takes 445 to 568 numbers per word ([all twelve layers](figures/W17_layers.png)).

</details>

#### What should PCA learn from?

So far PCA learned from our pages alone. Now we also show it 32 lists, with no word from the test. Each comes twice, like the test lists. Suppose GPT-2 then gets more words right. **Name three possible reasons.**

Here's a control. Take the lists in pairs: A starts *street bridge spoon museum*, B starts *chair cup dog drum*, and they share no word.

- **Repeated:** A and then A again. B and then B again.
- **Swapped:** A and then B. B and then A.

Which of your reasons does it test?

**Your move.** Write `swap_halves(lists)`, which turns repeated lists into swapped ones. `lists` is `[32, 49]`: the beginning-of-text token, 24 words, and the same 24 words again. Rows 0 and 1 are a pair like A and B, and so are rows 2 and 3, and so on. Return the same shape, and leave `lists` as it is.

We add either set to our pages. PCA keeps as many directions as it needed for the dictionary's error on the pages.

**Make a prediction first:** how many right words with each?

<details><summary>Hint</summary>

Which rows does `lists[::2]` give you? And in which column does the second half start?

</details>

```bash
python -m research_track.blocks.B04.w17c
```

**Look at the result.** Which of your reasons are out, and which are still possible?

<details><summary>Answer</summary>

With our pages alone, 216 directions gave 12.6% right words. With repeated lists it's 84.5%, and with swapped lists 31.9%. (That's the average of five draws of lists for PCA. Your run makes one.) In every draw, all 32 test lists do better with the repeated ones.

Both sets have the same number of states, the same words and the same positions, so these can't explain the gap. Only what comes before the second half differs.

Still possible: with repeated lists, PCA simply misses less of the test lists. We kept the number of directions the same, not the error.

</details>

**One last plot.** How much of the gap survives if you match the error in the second pass? What would you plot to tell?

```bash
python -m research_track.blocks.B04.w17c --same-error
```

<details><summary>Answer</summary>

![Right words on the test lists, first against the number of directions, then against the variance explained in the second pass](figures/W17c.png)

On the left, the three PCAs are far apart. On the right are the same copies, by the variance they explain in the second pass, where we count the words. There they come much closer. At 57% explained, GPT-2 gets 84.5% right with repeated lists (216 directions), 89.3% with swapped ones (391) and 85.8% with our pages alone (430). (They don't meet everywhere. At 32%, the same three get 26.4%, 47.7% and 36.9%.)

**What changes when you fit PCA again?** Take a centred state $(0,1)$. Keep only the horizontal axis. How much of its squared length survives? Now keep just the diagonal $(1,1)/\sqrt{2}$.

The first projection is zero. The second keeps $(1/\sqrt{2})^2=1/2$ of the squared length. Both bases reconstruct the state exactly when you keep both axes. With one axis, it matters which way it points. In GPT-2, keeping all 768 directions also reconstructs every state. Refitting PCA can rotate the axes as well as change their order.

Try this on the second pass. Subtract the states of the same word at the same position in a repeated and a swapped list. Project those differences onto the first 216 axes. What fraction of the total squared length stays?

Averaging over five draws, the first 216 directions from our pages hold 39.5% of this difference, and with repeated lists it's 85.2%. Take the 50 leading directions of the differences themselves. Add them to the 216 from our pages, and the right words go from 13% to 84%. (Much of this is simply less error. PCA's own directions give 79% at that error, but it takes 407 of them instead of 266.)

**So what does the dictionary buy?** Fewer numbers per word. On the pages it takes 46, and PCA 216 for the same error. On the lists it takes 62 on average, and PCA 355 to 517 for the same error in the second pass.

Whether it also buys more right words depends on the texts that PCA learned from. At that error, PCA gets 9 points fewer to 2 more than the dictionary if it learned from our pages (ten sets), and 1 to 14 more if it learned from web text (ten sets). How far would you trust those ranges? The ten web sets use the beginnings of texts. In four separate samples from the middle, the authors reported 10 points fewer to 13 more. Those four cuts are missing from the saved data. How would you choose cuts before looking at the scores?

**Does a shorter list mean fewer bits?** Suppose you need to name 62 active features out of 24,576. A fixed-width list costs 62 × 15 = 930 bits. If the receiver knows the count, you can instead name one unordered set out of all the possible sets. At equal probability that would take about 620 bits. You still have to say how strongly the features fired.

Now round both representations. Small activations can round to zero. Give common values shorter names. For the dictionary, count both the active features and their strengths. For PCA, count all 768 rounded values, zeros included. Pick the cheapest tested step for each that gets at least 80% right on the same 32 lists. If the dictionary wins with frequencies from our pages, will it also win with web frequencies?

| Where the code learns frequencies | Dictionary, bits per word | PCA, bits per word |
|---|---:|---:|
| Our pages | 546 | 582 |
| Web text | 542 | 504 |

The cheaper copy switches sides. The PCA basis stays fixed, fitted on 24 page excerpts. Only the source of the frequencies changes. We count values in 372 page excerpts (including those 24) or 372 web openings. In this example, 80% right words cost roughly 500 to 600 bits per word either way.

**What did we count?** Each list costs 48 states to store and gives us 23 predictions to score. We assume both sides already know the code tables. Even the range of values includes the test lists, and we use those same lists to choose the steps and report accuracy. What would you have to fix in advance to quote a price for a new list?

Freeze the basis, dictionary, rounding steps and frequency tables. Decide how to encode values outside the fitted range. On fresh lists, report both the cost and the accuracy, even if it falls below 80%.

This is one layer. Exchanging the vocabularies gives another check on copying. With those other words in the test, swapping takes the right words from 83% to 26%. The bit estimates and the sets of texts come from `w17_texts`, a separate run outside this notebook.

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

Why so strict? The best of 24,576 candidates always looks similar. Inside one dictionary, where all features should differ, the nearest neighbor of a feature has a median cosine of 0.56, and 99% are below 0.84. A twin has to beat that.

By this rule 64% of our features have a twin.

**Your move.** Write `shares(ours, theirs, fired, cutoff)`.

- `ours` and `theirs` are `[24576, 768]`: the write vectors of the two runs, each of length 1.
- `fired` is `[24576]`: on how many of 48,768 words from ARENA's pages each of *our* features fires. (We've counted that once and saved it. `w18_table` does it again in about 7 minutes.)

Return three things: for each of our features whether it has a twin (true or false), the share of our features with a twin, and the share of our *firings* with a twin. A feature that fires on 500 words counts 500 times there.

A full table of cosines takes 2.4 GB in float32. If memory is tight, scan a block of rows at a time.

**Make a prediction first:** 64% of the features have a twin. Now count every firing once instead of every feature. Does the share go up or down, and to what?

<details><summary>Hint</summary>

Go from one of our features to its best match in the other run, then back. Where do you have to land? In `cosine = ours @ theirs.T`, each row picks a column. If you split the rows into blocks, keep track of which row wins each column across *all* the blocks.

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

We had guessed the opposite.

On *model*, 22 of the 62 features have a twin. The strongest one has none by our rule, because its cosine is only 0.88. But its best match fires just as strongly there, 29.8 against 29.9. So a missing twin can also be a near miss of our rule. How often? That's the second exercise.

**The sum is stable, the parts are not.** One run's copy of the state explains 92% of the other's. And the best match of a word's strongest feature fires on that word too, 98% of the time. After the first 30 features it's 40%. If we weigh every firing by its strength, 59% and 57% belong to a twin, so most of the gap sits in weak firings. Trust the top of the list more than the tail.

**How much hangs on our rule?** With a cutoff of 0.7, 81% of features and 73% of firings have a twin. With 0.95 it's 50% and 28%. And we can match features by when they fire instead. For that they have to fire often enough, and 11,386 do. Among these, 55% of features and 43% of firings have a twin by direction, but 40% and 38% have a partner that fires alike (a cosine above 0.8 between their strengths). With a looser cutoff of 0.5, it's 66% and 72%, and the firings are ahead. So we only say that rare features have more stable *directions*.

**What this doesn't show.** With one pair of runs, we can't tell chance from the ghost gradients.

</details>

**Break it.** Isn't 0.9 arbitrary? This version sets the cutoff by chance: just above the best cosine that random directions reach. Compare the row "twins between two halves of our run", where no feature should find a twin.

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

- **A near miss.** The other run has this feature, but our rule didn't match it. Then one neighbor is enough to rebuild how our feature fires.
- **Pieces.** Several features of the other run share the work. Then it takes a few of them together.
- **Missing.** Nothing over there fires like it.

How do we rebuild a feature's firing? Give a few features of the other run one weight each, and add up their strengths. An extra part can always take weight zero, so adding a part can never make the best fit worse on the training words. What about new words?

**Your move.** Write `rebuild(ours, parts, fit)` for one feature of our run.

- `ours` is `[48768]`: how strongly our feature fires on each word. Most of these are 0.
- `parts` is `[48768, 4]`: the strengths of four features of the other run.
- `fit(some, target)` takes `[word, part]` and `[word]`. It returns the best weights, `[part]`, none of them negative.

Return four scores: with the best single part, the best two, the best three, and all four. The best group is the one with the smallest squared error. Its score is the share of variance that it explains on the second half of the words. You decide which words choose the group and its weights. Break ties in a fixed order using only those same words.

We call your function for 800 random features, among those that fire at least ten times in the first half and five times in the second. `parts` holds the four features with the most similar write vectors, our feature's *neighbors*. If none of your scores reaches 0.5, we try again with the four features that fire most like ours on the first half, wherever they point. If those fail, too, we call the feature missing. This asks whether *any* of up to eight fits clears the bar. To test a single fit chosen from those scores, we'd need more unseen words.

**Make a prediction first:** the feature on *model* was a near miss. Of 100 features without a twin, how many need just one neighbor, how many need several, how many do we find only by firing, and how many are missing?

<details><summary>Hint</summary>

`itertools.combinations(range(4), 2)` lists all pairs of parts. The score is the explained variance of W17, for one feature instead of 768 coordinates. Which words may choose the pair?

</details>

```bash
python -m research_track.blocks.B04.w18b
```

**Look at the result.** Some features *with* a twin count as missing, too. How can that be?

<details><summary>Answer</summary>

![Of 100 features without a twin, and of 100 with one, how many the other run can rebuild](figures/W18b.png)

| Of 100 features | One neighbor is enough | It takes a few | Found by when they fire | Missing: four aren't enough |
|:--|--:|--:|--:|--:|
| Without a twin | 15 | 9 | 6 | **70** |
| … that fire strongly | 35 | 18 | 7 | 40 |
| With a twin | 73 | 3 | 2 | 22 |
| … that fire weakly | 54 | 2 | 1 | 43 |

**Without a twin, strength matters.** The feature on *model* fires strongly. Of 100 such features without a twin, the other run can rebuild 60. For 18 of the 100 we need several neighbors in the search by direction. (To measure strength, average over the words where the feature fires. Strong means above the median of our 800 averages.)

**What can we read from a whole copy?** Take the 250 missing features without a twin. Apply each feature's own `read` and `threshold` to the other run's copy and fit one multiplier per feature on the first half. Score on the same second half that told us which features were missing. Now 92 of 250 (37%) clear the bar of half the variance in firing strength. Reading our own copy works for 47%, or 2% if we hold the feature itself at its first-half average.

**Does it matter which word gets which error?** Take each error of the other run's copy and add it to the original state of another word at the same position in a different piece of text. Move errors only within each half, then fit and score as before. Now 57 of 250 (23%) clear the bar, instead of 92. So it does matter.

Go back to the other run's unaltered copy and hold the four nearest neighbors at their first-half averages. Only 8% clear the bar. So the neighbors matter. Reading the whole copy uses more features and also changes how we combine them, since the reader applies a threshold. To tell those effects apart, what if we kept the same reader and held every feature *except* those four at its first-half average?

**How can a twin be missing?** Our rule matches twins by what they write. But `read` and `threshold` decide when they fire, and the rule never looks at those. Weak features suffer most. So compare 70 with 22, not with 0.

**The bar matters.** At 0.3 instead of 0.5, four aren't enough for 49% of the features without a twin, and at 0.7 for 87%. With a twin, it's 12% and 39%.

**And so does the unseen half.** On *model*, a second neighbor fits better on the first half, but on the second one the score drops from 0.70 to 0.28. If we scored on the words that chose the parts, only 49 of 100 would seem to be missing.

**Is 64% a lot?** Between two layers of the other run, it's less: of its layer 8 features, 42% have a twin in its layer 7, 24% in layer 6, and 0.5% in layer 3 ([all layers as a figure](figures/W18_layers.png)). (`w18_layers` takes about 15 minutes and isn't in the notebook.)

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

**Was it luck?** We searched again with invented labels. In the middle row, sentences share a label if they use the same distinguishing fragment of the template. For *plural* that can be just *cats*. For *first person*, *I packed my bag* and *I called my driver* can get opposite labels even though both start with *I*.

| A feature separates them in | 10 sentences | 20 sentences |
|:--|--:|--:|
| The real labels | 597 of 600 tries | 531 of 600 |
| Invented, one per fragment | 310 of 600 | **20 of 600** |
| Invented, one per sentence | 234 of 600 | 0 of 600 |

With 20 sentences, a feature separates the real labels far more often than either set of invented labels. In the last row, even two occurrences of *cats* can get opposite labels. In the middle row, 14 of the 20 hits are in *negation* and *question*, where most topics have 12 fragments instead of 20. A perfect fit still leaves open what the feature detects.

**What does the dictionary add?** The pick among 24,576 random directions is only 3 points behind, with an interval from -13 to +7, so we can't tell them apart. Did we choose badly? That's the second exercise.

**What this doesn't show.** All sentences come from our templates. On each property's third topic, written last, the feature gets 77% and ridge 98%.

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
> You should spend up to 20 minutes on this exercise.
> ```

Another of the ten properties: does the speaker talk about themself? We label 20 sentences about travel, with *I* or *she*. The search usually returns feature 17780. It fires in all 60 sentences with *she* and in none with *I*. With *we* or *they*, it stays silent. What did our labels lack?

- **Other words.** All ten examples say *I*. The search has to see the same idea in different words.
- **Another scene.** It has to see what stays the same at work.
- **Numbers.** Twenty are too few to choose among 24,576 features.
- **Nothing.** The dictionary has one feature for *I* and another for *we*, but none for both.

A second topic changes scene and words at once. We varied the two separately. For *first person*, *question* and *negation*, changing the words sometimes changes the grammar too. Think of going from *I* to *me*.

| | *I* or *she* | *we* or *they* |
|:--|:--|:--|
| Travel | *At the airport I forgot my passport without a word.* | *In Rome we showed our map and waited outside.* |
| Work | *In the budget meeting I finished my report as planned.* | *In the budget meeting we trained our staff under pressure.* |

**Your move.** Write `what_helps(search, sample, scores)`. We call it for one property at a time. Start with 20 labels from topic 0. For more labels, use 100 from topic 0. For each of three other searches, keep ten labels from topic 0 and replace ten. In the replacements, borrow the scene, the words, or both from topic 1.

Return those five scores in order, each on topic 2, which you keep out of the search. Then return a sixth score as a ceiling. This time use all three topics to choose one feature and one sign together, maximizing the average over the three topics.

You get:

- `sample(scene, words, count)`: labeled sentences with the scene of one topic and the key words of another (or the same), half of them with the property.
- `search(*samples)`: runs `find_feature` on them and returns the score (AUC) of its pick on each topic, `[3]`, with the sign already flipped where needed.
- `scores`: the score of every feature on every topic, `[topic, feature]`. Here no sign is flipped, so 0.1 is as good as 0.9.

We average over every order of the topics and over eight properties. (In French and in code, every word carries the property.)

**Make a prediction first:** 20 labels from one topic give 78% for these eight. Which change can help, and by how much: 80 more labels, another scene, or other key words?

<details><summary>Hint</summary>

Suppose a feature scores 0.98, 0.02 and 0.97 on the three topics. Would you trust it? What does your code make of it?

</details>

```bash
python -m research_track.blocks.B04.w19b
```

**Look at the result.** Which change helps more, other words or another scene? Use the four sentences above to explain why.

<details><summary>Answer</summary>

![Six ways to choose one feature, and how well it does on a new topic](figures/W19b.png)

**The scene alone can't tell you whether the sentence uses the first person. The pronouns can.** With 20 labels that are all alike, the feature gets 78% [68, 88]. We see no clear gain from a hundred, and another scene brings 2 points [+0, +3]. (*Place name* is the exception, with 6.) Other key words bring 10 [+2, +20], and both together 12 [+4, +22]. (The intervals cover the eight properties, or six where we leave two out.)

As long as every label says *I* or *she*, a feature for *she* fits as well as one for the speaker. The search picks 17780 in 19 of 20 draws, and sentences about work hardly change that. With *we* and *they* it's gone, but that's half a cure. In 10 draws the search now finds 21009, which fires on *she* and *they* but not on *him*, so it still guesses on the third topic. In 7 it finds 17698, which gets every pair with *me* and *him* right. Over the 20 draws that's 70%.

**Two properties carry the headline.** Other words bring 31 points for *first person* and 32 for *question* (both orange), where one topic repeats the same few words. For the other six it's 3.1 on average [+0.5, +6.0], and another scene brings them 1.9 [+0.4, +3.8]. Those six alone couldn't tell us which helps more.

**98% is a ceiling.** We chose and scored that feature on all 360 labels. When we choose on all 240 labels of two topics and test on the third, it's 92% [87, 97]. In the all-three comparison, invented labels shared by template fragment still give 64%.

**There are other cures.** Over these eight properties, the same 20 labels get 92% with a dictionary of only 768 features, 94% with a small probe on 20 features, and 97% with the plain probe. (Random directions stay at 72%, with other words or without.)

**Does it carry over?** If we choose among the neurons of one MLP, other words bring 4 points [+1, +7] in GPT-2, but -1 [-4, +2] in SmolLM2 and 0 [-2, +3] in Qwen2.5. There, more labels bring 3 [+1, +6] and 4 [-1, +8], and among random directions 5 [+3, +6]. So "other words, not more labels" is a result about GPT-2's features. (`w19_models` takes about 15 minutes and isn't in the notebook.)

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

Your function gets the features 256 at a time. In the experiment we only take those that fire at least 20 times in the old text and at least once in the new, and whose word appears at least 10 times in the new text. The tests use smaller examples. In both cases the denominators are positive.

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
| Every feature once | 81.5% | **32.3%** |
| Every word once | 61.0% | **93.8%** |

Take one of the *features* at random, and its word will often leave it silent. Take one of these 186 *words* at random, and its typical feature nearly always fires. Both are true, because most of the words are rare, but most of the features belong to common words. (So the 32% hangs on a few common words, and 768 features aren't 768 independent cases. If we resample whole words, its 95% interval goes from 16% to 60%.)

| The word appears in the new text | Features | Words | Fires → it's the word | The word → it fires |
|:--|--:|--:|--:|--:|
| 10 to 19 times | 65 | 51 | 45.8% | 100.0% |
| 20 to 49 times | 169 | 87 | 71.4% | 87.5% |
| 50 to 199 times | 204 | 36 | 78.1% | 40.5% |
| 200 to 999 times | 204 | 10 | 86.9% | 8.6% |
| 1,000 times or more | 126 | 2 | 94.6% | 6.9% |

A common word is shared. 54 features show *the* ten times, and on an average *the* 6.9 of them fire. The dashboard doesn't say that 53 others look the same. Does each of them watch another context? [6.3](../../../chapter6_sparse_feature_methods/instructions/pages/03_[6.3]_Feature_Splitting_Absorption_and_Dashboards.md) shows that for one hand-picked feature. The second exercise asks it for many.

**A part of the 100% is our rule.** If a word appears 15 times in the old text, ten equal examples already mean that the feature fires on two thirds of them. For a word with 1,000 places they force only 1%. So the 100% for rare words says little, but the low rates for common words aren't our doing.

**A repair.** Next to the ten strongest examples, show up to twenty random appearances of the word in the old text and count how often the feature fires. That rate is off by 6 points on average in the new text.

**What this doesn't show.** Both halves come from the same seven ARENA pages. After W19 you should ask about another topic. 588 of the features pass our rules on web text, too. For them the median falls from 17% here to 13% there. And most features aren't tidy at all. Over all 4,664 features that pass our other filters, a listed word makes the median feature fire 5.4% of the time.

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

In the experiment we only take features whose description has at least five predicted positions in the new text, and words with at least two such features. That leaves 574 features and 78 words. (For *the*, it's 51 of the 54.) The tests can use fewer positions, but every description names at least one.

**Make a prediction first:** wherever its word appears, the median feature fires 21% of the time. What will the median be with its own description, and with a borrowed one?

<details><summary>Hint</summary>

Start with a table of `[description, feature]`: how often does each feature fire where each description says? If two tables hold zeros and ones, `named.T @ fires` counts the firings. Where in the result do you find a feature's own description, and where the borrowed ones?

</details>

```bash
python -m research_track.blocks.B04.w20b
```

**Look at the result.** What does a dot on the diagonal mean? What about one below it? Why do so many dots pile up in the top right corner?

<details><summary>Answer</summary>

![How often each feature fires where its own description says, against where the others' descriptions say](figures/W20b.png)

One pair first. Feature 4200 fires on 26 of the 460 new *the*. Of the 33 after *in*, it fires on 21. Feature 2982 fires on 9 of the 62 places that its own list names, but on only 1 of the 33 after *in*.

| 574 features, medians | How often the feature fires |
|:--|--:|
| Where its own description says | **65.3% [47.4, 86.1]** |
| Where the others' descriptions say | 23.6% [12.0, 51.5] |
| Wherever the word appears | 21.1% [12.6, 47.5] |

(For the intervals we resample whole words.) The first two medians are 41.7 points apart. Now take *each feature* and subtract its average rate with borrowed lists from its rate with its own list. The gains are much smaller, 22.4 points on average [+17.0, +27.6], with a median of 11.2.

**Which dots are ties?** On the diagonal the feature's own list ties the average of the others. Below it a borrowed list does better on average. Of the 574 features, 143 gain at most one point. That includes losses. Even allowing for rounding, at least 27 lose more than one point, including 9 that lose more than five.

For 48 of the 143, a tie is guaranteed because every list of their word names the same places. Another 45 fire on 90% or more of their word's places anyway. In the extreme, a feature that always fires gets 100% with any list and sits in the top right corner. What might explain the remaining 50? Across all 526 features whose lists name different places, the mean gain is 24.4 points.

**Does it beat the best borrowed list?** That's a tougher comparison. For 146 of the 574 features, the own description beats every other one. With descriptions at random, it would be about 34. For 242, another list is better, and 186 are ties (122 with a list that names the same places).

**What it misses.** Of all its firings, the median feature has only 31% at the places that its own description names. Even there, the median *the* feature (orange) fires on just 26%.

**Does it carry over?** With another set of dictionaries, one for each layer, the own description leads by 15.6 to 22.5 points after 3 blocks and later, and with ours on web text by 12.2 [+8.6, +16.4]. This web comparison covers 256 features of 21 words. (`w20_models` takes about 10 minutes and isn't in the notebook.)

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
| 1 | The copy does 1.2 times the damage of a push that is as far away and as short, and 1.8 times if both are stretched to full length | The kind of noise decides it. Real states don't differ evenly in all directions | Half right. A synthetic push shaped by the spread of the states does more damage by KL, but it changes the best next word about as often |
| 2 | 74% against 99% right words, with the same error at every word | The dictionary's copy is also shorter | It explains a part. A random push that is just as short gets 87% |
| 3 | 64% of the features have a twin, but only 44% of the firings | The matching rule decides it | Still open. If we match by when features fire, it's 40% and 38%, and with a looser cutoff 66% and 72%. Rebuilding (W18's second exercise) points the other way: it fails for 50% of the features on fewer than 30 words, and for 36% of those on 300 or more. But rare features have noisier scores, and at a bar of 0.7 it's 61% and 57% (`w18_rare`) |
| 4 | 78% with 20 labels that are all alike, 89% if ten of them use other words, mostly thanks to two of eight properties. Choosing with 240 labels across two topics gives 92% on the third | The labels are good enough. It's a mistake to pick one of 24,576 features | Partly right. With the same 20 labels, one of only 768 features gets 92%, and 20 features together get 94%. But for the 768, other words still add 4 points [+0, +9] (`w19_models`) |
| 5 | The word makes the median feature fire 32% of the time | It depends on what you count | Also right. Over words the median is 94% |

We'd take the first one off. The answer changes with the noise and the measure, and the sentence names neither. The third is a good choice, too: it's only one pair of runs.

The second and the fifth are hard to attack because they claim little. The fourth is already shaky: among neurons of two other models, other words didn't help.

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
