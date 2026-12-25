# Does the feature explanation survive?

Someone shows you feature 13696 of a sparse autoencoder. Here are the ten places where it fires most strongly, and the word is *and*, ten times out of ten. So you write "fires on *and*" and move on. Would you bet on the next *and*?

A sparse autoencoder rewrites a hidden state as a short list of such features. That comes with two promises: the rewritten state does the same job, and the name says what the feature does. In these five weeks you'll take the sparse autoencoders that others trained on GPT-2 Small and test both promises, on text and in ways that a dashboard doesn't show.

| Week | What you'll do |
|:--|:--|
| W16 | Rebuild GPT-2's states from a dictionary, and find a fair control for the damage |
| W17 | Compare copies that explain about the same variance, and give GPT-2 a job to do with each |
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

All of them read the state after eight of GPT-2's twelve blocks. We call the list of feature values a **code**, and the state that comes back from it the **copy**. Ranges in brackets are 95% intervals. Each section says what they cover, for example texts or features. They say nothing about other models.

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question with a planted dictionary. There a small classifier says whether an object is **on** a shelf, and we know which direction it reads. This is a synthetic analogue of the [Goodfire seminar's features and geometry work](../../guides/goodfire.md). The bonus studies need only Python and NumPy and take under a second.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m research_track.blocks.B04.dictionary --week W16
```

Replace `W16` with that week's number. The scores for W20 have a separate reveal, so you can make your predictions first.

### The bonus experiment

Think of the frozen state as ten coordinates that someone has mixed by an orthogonal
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

## W16 · Build a dictionary

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

A **sparse autoencoder** rewrites a state of GPT-2 as a short sum. You met them in [1.3.3](../../../chapter1_transformer_interp/instructions/pages/13_[1.3.3]_Interpretability_with_SAEs.md). This one has learned 24,576 directions, its features. It picks about 46 of them for each word and adds them up. We call it a **dictionary**, and we call the sum its **copy** of the state.

The copy isn't exact. We'll measure lengths from the dictionary's **center**, a fixed state that every copy starts from. The states have length 79 on average, and the copy misses by 37. Put the copies in place of the states after eight blocks, let GPT-2 go on, and its next-word probabilities move. We measure that damage with the KL divergence, where 0 means that nothing changed.

Is the damage large? In [week 11](../B03/README.md) you compared an edit with a random push of the same size. That control looks like this here:

```python
distance = (copy - states).norm(dim=-1, keepdim=True)
random = states + distance * F.normalize(noise, dim=-1)
```

The copy does 2.6 times the damage of this control. That sounds as if the dictionary loses just what GPT-2 needs. But look at the lengths: the copy has length 62, and the random state 87. A copy leaves something out, so it's shorter than the state. A random push is almost perpendicular to the state, so it makes it longer. Only the distance is matched.

**Your move.** Write `copy_and_control(states, read, threshold, write, center, noise)`. It builds the copy, and a control that matches the distance *and* the length.

- `states` is `[text, word, 768]`: GPT-2's states after eight blocks, for 12 pieces of the course pages.
- `read` is `[feature, 768]` and `threshold` is `[feature]`. Subtract `center` from the state and take its dot product with a feature's `read` vector. Add the threshold. That's how strongly the feature fires, or 0 if it's negative.
- `write` is `[feature, 768]`, what each feature adds to the copy when it fires with strength 1.
- `center` is `[768]`. The copy starts there.
- `noise` is `[text, word, 768]`, random numbers.

For the control, split the copy's error in two: the part along the state's own direction, seen from the center, and the rest. Keep the first part. Give the rest the direction of `noise`, but keep its size. Return the copy and the control.

**Make a prediction first:** the copy does 2.6 times the damage of the usual control. How many times the damage of yours?

<details><summary>Hint</summary>

The state's direction is `forward = F.normalize(states - center, dim=-1)`. The error's part along it is `(error * forward).sum(-1, keepdim=True) * forward`. Take the part along `forward` out of the noise, too, before you use it.

</details>

```bash
python -m research_track.blocks.B04.w16
```

<details><summary>Help - how should I interpret this?</summary>

![Where the copy and two random states lie, seen from the center, and the damage each does](figures/W16.png)

| Every state replaced by | Distance | Length | KL divergence | Best next word changes |
|:--|--:|--:|--:|--:|
| Random, same distance | 37 | 87 | 0.139 [0.116, 0.164] | 21% |
| Random, same distance and length | 37 | 62 | 0.298 [0.242, 0.358] | 27% |
| Dictionary's copy | 37 | 62 | 0.358 [0.310, 0.413] | 34% |

Against your control, the copy does only 1.2 times the damage. Much of what looked like a flaw of the dictionary also happens with a random state, once that state is as far away *and* as short.

**One word.** In *is Muon (introduced in late*, the state has length 82. The copy has length 72 and is turned by 19°. The usual random state has length 88, turned by 19° as well. So the two differ in length, hardly in direction, and that holds on average: they turn a state by between 25° and 27°. After *late*, GPT-2 expects *2012*. With either random state it still does. With the copy it says *2010*.

**What's left.** Your control doesn't close the gap. The copy still does more damage in 11 of 12 texts. How much more depends on what you match: stretch both to the state's own length, and the copy does 1.8 times your control's damage. Most of the copy's damage comes through the word's own state. Replacing only that costs 0.206, and replacing only the earlier words 0.106.

What makes the copy's error worse than noise? Use the error of *another word* as your noise, and the control costs 0.358, as much as the copy. So on these pages, the rest isn't about this word. Errors seem to share directions that matter to GPT-2, and we don't know what those hold. On web text, in a side run, the same swap closed less than half of what was left.

**Another dictionary, another share.** Here, matching the length closes 73% of the gap. With only 768 features it closes all of it, 1.260 against 1.253. In side runs after 4 and after 10 blocks, it closed 28% and 42%. Don't quote one of these as a law.

"As large as" needs a definition of size. Say what your control matches, then look for what it doesn't.

</details>

**Break it.** This version forgets to add `along`, the part of the error that points along the state. Which match does the control lose, the distance or the length?

<details><summary>Help - what should I see?</summary>

Both. The control is now 27 away instead of 37, and it has length 83 instead of 61. (This run uses 6 texts instead of 12, so the numbers differ a little.) That's a weaker push, so the copy suddenly looks 4.7 times as harmful as chance. Nothing about the dictionary has changed. A control that's too weak makes any effect look special, so print what it matches before you read the result.

</details>

### Bonus · The same question with a planted dictionary

When a photograph is compressed, a small mark can disappear while most pixels are close to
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

Now we put a copy in place of every state after eight blocks, and GPT-2 goes on from there. Two of our copies look about equally good:

- **One number erased.** This is GPT-2's own state, with coordinate 447 set to 0. It explains 68% of the variance.
- **A dictionary** with 6,144 features, trained to copy such states. It explains 70%.

This is how GPT-2 goes on with each of them. The first row says what should come next.

| | | | | | | | | |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| Should be | part | girl | morning | idea | team | money | moment | house |
| Copy A | idea | girl | morning | idea | team | money | moment | house |
| Copy B | book | girl | day | idea | team | money | idea | house |

People compare dictionaries by **sparsity**, the number of features on per word, and by **fidelity**, how good the copy is. You'll write the two usual yardsticks for fidelity. **Explained variance** compares the copy's squared error with the squared error of the simplest copy there is, the same average state for every word. The **KL divergence** says how far the next-word probabilities move, and 0 means not at all.

**Your move.** Write `yardsticks(states, copy, logits, copy_logits)`.

- `states` is `[word, 768]`: GPT-2's states after eight blocks, for all words of 12 pieces of the course pages.
- `copy` has the same shape.
- `logits` is `[word, 50257]`: GPT-2's scores for the next word. `copy_logits` holds its scores when it goes on from the copies.

Return the explained variance, one number for all words together, and the KL divergence from GPT-2's own probabilities to the new ones, one number per word.

**Make a prediction first:** which copy is A? And over 32 such lists, how often does each copy get the next word right?

<details><summary>Hint</summary>

The average state is `states.mean(0)`, with 768 numbers. For the divergence, start with `log_softmax(-1)` of both scores. It's the sum of `p * (log p - log q)` over the vocabulary, with `p` from GPT-2's own scores.

</details>

```bash
python -m research_track.blocks.B04.w17
```

<details><summary>Help - how should I interpret this?</summary>

![Variance explained by each copy, against how often GPT-2 repeats a list correctly with it](figures/W17.png)

Copy A is the state with the erased coordinate. GPT-2 works with it as well as with its own states.

| Copy | Explained variance | KL divergence | Right words |
|:--|--:|--:|--:|
| Dictionary, 3,072 features | 65% | 0.672 | 40% [36%, 43%] |
| Coordinate 447 set to 0 | 68% | 0.010 | 99% [98%, 100%] |
| Dictionary, 6,144 features | 70% | 0.474 | 74% [70%, 77%] |

Explained variance puts these three within five points of each other. On the very same pages, the KL divergence of the second dictionary is almost 50 times that of the erased copy.

**What the yardstick can't see.** Coordinate 447 is 41 on average, give or take 11. Set it to 0, and you make nearly the same error at every word. Explained variance charges for that in full, because it doesn't know who reads the state. The later blocks barely read 447, as you saw in [week 11](../B03/README.md). Set 447 to its average instead, and the copy explains 98%.

We made this copy by hand, and no dictionary here makes that mistake. It only shows what one number can hide.

**A few points can be a lot.** Now follow the dictionaries. All six have between 41 and 50 features on per word. From the smallest to the largest, explained variance goes from 51% to 75%, and the right words go from 7% to 81%. But two things change here, the yardstick and the text. On the lists themselves, the dictionaries explain less: from 29% to 63%. So ask which text a score comes from. On the lists the erased copy explains 78%, more than any dictionary, so there the order is right.

**What about PCA?** In a side run that isn't in this code, we fitted PCA on web text and kept enough directions to explain as much as the dictionary with 12,288 features. Its KL divergence was lower on all three kinds of text we tried, but it needs 332 to 404 numbers per word, seven to eight times as many as the dictionary.

**One limit.** Which dictionary the erased copy ties with depends on the text. In another side run, on other pieces of the pages, it explained between 66% and 75%.

One number per dictionary makes a tidy plot. Before you rank by it, find a copy that the number gets wrong.

</details>

**Break it.** This version divides by the raw squared length of the states. How much variance does the simplest copy explain now, the same average state for every word?

<details><summary>Help - what should I see?</summary>

It should explain nothing, and it now explains 47%. Nearly half of the squared length is the average state, which says nothing about any word. Everything else looks better, too: the dictionaries go from 74% to 87%, and the erased copy reaches 82%. If a paper reports a high score, check what it divides by.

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

We can ask, because the same author trained such a dictionary twice. Both runs have the same width, data source, penalty and learning rate, and even the same recorded seed. They differ in one setting: the other run did without "ghost gradients", a trick that revives features which stopped firing.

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

<details><summary>Help - how should I interpret this?</summary>

![The share of features with a twin, by how many words a feature fires on](figures/W18.png)

It goes down. The bars have the same heights on both sides. Only their widths change: most features are rare, but most firings come from common features.

| | Our run | The other run |
|:--|--:|--:|
| Features with a twin | 64% | 64% |
| **Firings with a twin** | **45%** | **40%** |
| Features that fire on 0 to 9 words | 74% | 80% |
| Features that fire on 1,000 words or more | 34% | 30% |

We had guessed the opposite, since a common feature gets far more examples to learn from. On *model*, 22 of the 62 features have a twin.

**Is "rare" just "about one word"?** Partly. Among rare features (10 to 99 words), 72% of those with over half of their strength on one word have a twin, and 55% of the others. But for common features (300 words or more) it's 50% and 38%. Both kinds lose twins as they get more common.

**The sum is stable, the parts are not.** One run's copy of the state explains 92% of the other's. And if you take the strongest feature on a word, its best match fires on that word too, 98% of the time. After the first 30 features it's 40%. So trust the top of the list more than the tail.

**How much hangs on our rule?** With a cutoff of 0.7, 81% of features and 73% of firings have a twin. With 0.95 it's 50% and 28%. The gap stays.

Now forget directions. On half of the text, match each feature with the one that fires most like it, and compare the two on the other half. That needs features that fire often enough, 11,386 of them:

| Same features, two ways to match | Of features | Of firings |
|:--|--:|--:|
| Twin by direction | 55% | 43% |
| Fires alike, above 0.8 | 40% | 38% |
| Fires alike, above 0.5 | 66% | 72% |

The gap almost closes, and with the looser cutoff the order turns around. (In a separate run on web pages it shrank, but didn't turn around.) So we only say that rare features have more stable *directions*.

**What this doesn't show.** This is one pair of runs. We can't tell what chance changed and what the ghost gradients changed.

**The point.** In [6.1](../../../chapter6_sparse_feature_methods/instructions/pages/01_[6.1]_SAE_Variants.md) you averaged over features to see whether two seeds agree. That average belongs to the dictionary. If you explain a text with features, weigh them by how often they fire.

</details>

**Break it.** Isn't 0.9 arbitrary? This version sets the cutoff by chance: just above the best cosine that random directions reach. Compare the row "twins between two halves of the family", where no feature should find a twin.

<details><summary>Help - what should I see?</summary>

Now 83% of our features have a twin, and the gap between features and firings almost disappears. But 36.6% of the features in one half of our own dictionary find a "twin" in the other half. With the cutoff of 0.9 it was 0.0%.

Random directions are too easy to beat. They spread over all 768 dimensions, while the write vectors crowd into the part of the space where GPT-2's states lie. So any two features look more alike than chance. The fair comparison is a feature's nearest neighbor in its own run.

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

## W19 · Does a sparse probe survive a new topic?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

"Feature 2830 detects plural nouns." Where does a sentence like that come from? Often from a few labelled examples and a search. Let's do one.

We label 20 sentences about animals. Ten have a plural noun and ten don't:

- *We followed the cats early in the morning.*
- *Nobody noticed the dog under the trees.*

Then we search a sparse autoencoder for GPT-2's state after 8 blocks. One of its 24,576 features, number 2830, scores every plural sentence above every singular one. That also holds beyond our labels: it fires in 60 of 60 plural sentences about animals and in 1 of 60 singular ones.

Now we change the topic: *The museum honoured the firemen after the trial.*

**Your move.** Write `separates(codes, labels)`.

- `codes` is `[sentence, feature]`: how strongly each feature fires, averaged over the sentence's tokens. It's never negative, and most of it is 0.
- `labels` is `[sentence]`, True for a sentence with the property.

Return `[feature]`: True if all sentences with the property score strictly higher than all sentences without it, or all strictly lower.

We pick the clearest of the features you find. This is **sparse probing** with a single feature. Its rival is an ordinary linear probe on GPT-2's state, a ridge regression fitted on the same 20 labels. We do this for ten properties, such as past tense, French or "is this a place?", with three topics each. In [6.1](../../../chapter6_sparse_feature_methods/instructions/pages/01_[6.1]_SAE_Variants.md) you scored a feature on new data of the same kind. Here the topic is new, too.

To score a probe, take one sentence with the property and one without. How often does the first one score higher? That's the probe's AUC, and guessing gives 50%.

**Make a prediction first:** your feature separates your 20 sentences perfectly. How often is it right on a new topic, and does the plain probe do better or worse?

<details><summary>Hint</summary>

`codes[labels].amin(0)` is the weakest sentence with the property, for all features at once. Which sentence without the property do you compare it with?

</details>

```bash
python -m research_track.blocks.B04.w19
```

<details><summary>Help - how should I interpret this?</summary>

![How well each probe does on a new topic, for ten properties](figures/W19.png)

The feature does worse. The pale discs are all the features that separated their 20 sentences perfectly, and a bigger disc holds a larger share of its row. They land anywhere from useless to perfect.

**It isn't luck.** If you search 24,576 features, won't one fit by chance? We let a coin choose the labels. With 10 sentences, a feature separated them in 77 of 200 tries. With 20 sentences, that happened in 0 of 200. A line through the state separated the coin flips every time, and yet the line is what travels.

**It's narrow.**

| Fitted on 20 labels | Same topic | New topic |
|:--|--:|--:|
| One feature | 97% [94, 100] | **81% [71, 89]** |
| Probe on the state | 99% [98, 100] | **98% [95, 100]** |
| Probe on the average word embedding | 96% [94, 99] | 93% [89, 97] |

On a new topic the state leads by 17 points [+9, +27]. It leads for all ten properties, though only by a point for French and past tense. Even the average word embedding, which knows the words but not their order, beats the feature for 8 of 10.

Feature 2830 fires in 0 of 60 sentences about *men, women, children* and in 0 of 60 about *cars, books, chairs*. We asked for plural and found plural animals. For "the speaker talks about themself", the usual pick fires on *she*, so it's no help with *we* and *they*. Some features do travel: past tense gets 98%.

**Testing it at home won't warn you.** Suppose your feature also scores above 95% on new sentences from the same topic. Of the perfect features that pass this test, 27% [13, 44] still fall below 70% on a new topic.

**What helps.** Take 10 labels from each of two topics. That's still 20 labels, and on the third topic the feature gets 92% [88, 96]. Or keep your one topic and fit the probe on the 20 best features instead of one. That gets 95% [91, 98] on a new topic, so the trouble is the single feature, not the dictionary.

**One we tried on the side.** In a dictionary with only 768 features, the same search gets 92% [88, 96] on a new topic, and it's better for 7 of the ten properties. Perhaps a big dictionary splits a property into narrower features, as in [6.3](../../../chapter6_sparse_feature_methods/instructions/pages/03_[6.3]_Feature_Splitting_Absorption_and_Dashboards.md). We didn't plan this comparison, so test it before you believe it.

**What we changed on the way.** We had planned a simpler probe on the state: the difference between the two averages. On the same topic it lost to the feature, 86% against 97%. It won on a new one, 93%. We switched to ridge, and only then wrote the third topic of each property. In the pairs with that topic, the feature gets 81% and ridge 98%.

**What this doesn't show.** It's about the feature you find with these labels. A better one may sit in the same dictionary. We wrote all sentences ourselves, from templates, and this dictionary reads one layer. For French, negation, question and code, some topics share small words that give the label away, such as *le* or the *t* of *isn't*. The other six share none.

**The point.** Your labels tell you where a feature fires. They don't tell you its name. Before you write "detects plural nouns", change the topic.

</details>

**Break it.** This version uses `>=` and `<=`. It still accepts every feature that it should. What else does it accept, and what do the coin flips find now?

<details><summary>Help - what should I see?</summary>

Every coin flip now finds about 24,000 features. Nearly all of them are silent: they give 0 to all your sentences, and 0 ≥ 0. The rest fire in some sentences of one kind and in none of the other. In the figure, the discs collapse to 50%. The orange diamonds hardly move, because we pick the clearest feature you found, and a silent one is never clear. A search can be broken while its best result looks fine.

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
> You should spend up to 15 minutes on this exercise.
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

Ten times *and*. So we write "fires on *and*". Hundreds of features look as tidy as this one: all ten examples show one and the same word.

A good description predicts. The other half of the text is new to it, so let's count there, in both directions. When the feature fires, is it on the word? And when the word appears, does the feature fire? (We count tokens and call them words. A comma and a line break are words too.)

**Your move.** Write `both_ways(old, old_word, new, new_word, k)`.

- `old` is `[word, feature]`: how strongly each feature fires on each of the 24,384 words of the old text, and 0 where it's silent. `new` is the same for the new text.
- `old_word` and `new_word` are `[word]`: which word (token id) stands in each row.

Describe each feature by the words of its `k` strongest examples in the old text. Predict that it fires wherever one of these words appears in the new text, and nowhere else. Then return two `[feature]` tensors: how often a described word makes the feature fire, and how often a firing is on a described word. Any strength above 0 is a firing.

**Make a prediction first:** take every feature whose ten examples are all one word. That word appears in the new text. How often does it make the feature fire? Guess the median over these features.

<details><summary>Hint</summary>

`old.topk(k, dim=0).indices` is `[k, feature]`, and `old_word[...]` turns it into words. `new_word[:, None, None] == described` compares every new word with all `k` words of every feature.

</details>

```bash
python -m research_track.blocks.B04.w20
```

<details><summary>Help - how should I interpret this?</summary>

![How often a firing is the word, and how often the word makes the feature fire, by how common the word is](figures/W20.png)

Read the other way round, the description breaks. The median feature is on its word in 82% of its firings, but fires on only 32% of its word's appearances. As a predictor, "fires on this word" has good **recall** and poor **precision**. A dashboard can't warn you: it picks examples where the feature fires, so it never shows the word with the feature silent.

*And* appears 146 times and the feature fires on 48. It fires in *is our encoder, and we train them*, and stays silent in *just copy and paste the code*.

**It depends on how common the word is.** In the last column, three equal examples are enough for a description, instead of ten.

| The word appears in the new text | Features | Fires → it's the word | The word → it fires | With three examples |
|:--|--:|--:|--:|--:|
| 10 to 19 times | 65 | 46% | 100% | 76% |
| 20 to 49 times | 169 | 71% | 88% | 33% |
| 50 to 199 times | 204 | 78% | 40% | 10% |
| 200 to 999 times | 204 | 87% | 9% | 4% |
| 1,000 times or more | 126 | 94% | 7% | 4% |

A common word is shared. 54 features show *the* ten times, and on an average *the* 6.9 of them fire. The dashboard doesn't say that 53 others look the same.

Rare words seem safe, but don't trust that corner of the figure. Our rule wants ten firings on the word. If a word appears 15 times and a feature fires on five of them, we never get to see that feature. The last column lowers the bar, and the rates fall everywhere, to 13% overall. So common words are worse either way, and our 32% flatters the descriptions. In a separate run, which this script doesn't repeat, we took five times more pages, and the 32% halved.

**Where do they come from?** Narrower dictionaries make the opposite mistake:

| Features in the dictionary | One-word features | Fires → it's the word | The word → it fires |
|:--|--:|--:|--:|
| 768 | 51 | 16% | 98% |
| 3,072 | 188 | 50% | 58% |
| 12,288 | 538 | 72% | 44% |
| 24,576 | 768 | 82% | 32% |

Wider dictionaries split a common word by its context. That's the feature splitting of [6.3](../../../chapter6_sparse_feature_methods/instructions/pages/03_[6.3]_Feature_Splitting_Absorption_and_Dashboards.md). There one hand-picked feature for "starts with s" missed most S-words. Here we took every feature that passed a rule we fixed in advance.

**A repair.** Next to the ten strongest examples, show twenty random appearances of the word and how many fire. That rate is off by 6 points on average in the new text.

**What this doesn't show.** Our description is a list of words, and a person reads more than that. Look at the ten examples again: every *and* follows a comma. In the new text *and* follows a comma token 39 times, and the feature fires on 34 of these. For the median feature, adding the word before it makes the description right 75% of the time, but then it covers only 24% of the firings.

Our text is also one programming course. In a separate run on web pages, both kinds of description did worse.

Most features aren't tidy at all. Over all 4,664 features that we could describe, a listed word makes the feature fire 5% of the time.

**The point.** Ten examples tell you which words to expect when a feature fires. To say when it fires, you also need the places where it could have fired and didn't.

</details>

**Break it.** This version tests the description on the ten strongest examples of the new text. That's new text too, so what's wrong with it?

<details><summary>Help - what should I see?</summary>

Both medians become 100%. Every place it checks is a place where the feature fires, and fires strongly. The description passes a test that it couldn't fail.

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
