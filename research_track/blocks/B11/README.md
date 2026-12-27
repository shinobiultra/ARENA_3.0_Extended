# Can a second lab recover the claim?

You have a result. Would someone else get it too? At what cost, and without knowing what you hoped for? In these five weeks you play both labs.

**A result is a number plus the choices its write-up leaves out.** Each week changes one of those choices and asks how far the number moves.

| Week | What you'll do |
|:--|:--|
| W51 | Make a small network sparse while it learns to add, or prune it afterwards, and build the rare sums that a random test set leaves out |
| W52 | Draw a map of GPT-2's heads with 46,080 runs, then test the map with two more runs of every sentence |
| W53 | Look for hidden habits in anonymous models, and commit to your answer before you open the key |
| W54 | Take a published sentence about in-context learning, and remove the heads it names |
| W55 | Rebuild an experiment from one paragraph, then follow the same paragraph in 64 ways |

You need hooks and induction heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) and activation patching from [8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md).

Work in the [exercises notebook](Second-Lab_exercises.ipynb) and compare with the [solutions notebook](Second-Lab_solutions.ipynb). Everything you run fits on a CPU. The code loads pinned models from your Hugging Face cache and never touches the network. If GPT-2 is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Ranges in brackets are 95% intervals. Each week says what they are over.

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question in a toy model, with twelve tiny networks whose weights we wrote by hand. You can check every number on paper. It needs only NumPy and takes under a second.

## W51 · What does 99% right leave out?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 40 minutes on this exercise.
> ```

We trained a small transformer to add two five-digit numbers. Then we trained it again and let it keep only 5% of its weights. The small version still gets 98 to 99% of random sums right. Would you swap them?

Before you answer, look at one sum:

```text
  24537
+ 55468
-------
  80005
```

The last digits add up to 15, so you carry a 1. The next pair adds up to 9, the carry makes it 10, and you carry again. This carry has to pass through three nines in a row. Chains like this are rare. Among a million random sums, about 855 have three nines and 45 have four.

There are two ways to make a network sparse, and we trained five networks of each kind:

- **Sparse while learning.** After every training step, keep only the largest weights. The share you keep shrinks from 100% to 10% or 5% during the first half of training.
- **Pruned afterwards.** Train the full network and cut its smallest weights once. Then train for another 3,000 steps on the same kind of sums, while the cut weights stay at zero.

**Your move.** Write the sparsity step, and then the test that a random sample can't give you.

`keep_largest(weights, share)` returns a copy of `weights` in which only the largest `share` of all its numbers is left, and the others are zero. "Largest" is about size, so −4 beats 1.

`carry_chains(count, nines, generator)` returns the digits of two numbers, `a` and `b`, each as `[count, 5]` with the largest place first. In every sum a carry has to pass through exactly `nines` nines. Leave everything else to chance, including the place where the carry starts. `w51.longest_chain(a, b)` tells you the longest chain in each sum.

**Make a prediction first:** the networks with 5% of the weights get 98 to 99% of random sums right. How many do they get when the carry has to pass through three nines?

<details><summary>Hint</summary>

For `keep_largest`, `topk` on the flattened sizes tells you which weights may stay.

Don't wait for chains to turn up by chance. Pick the place where the carry starts, and choose the digits above it so that every pair adds up to nine. In some of your sums nothing will carry at the start, or the chain will be too long. So draw more than you need and keep the good ones.

</details>

```bash
python -m research_track.blocks.B11.w51
```

The last three rows are rules that can't add. Which columns tell the small networks from all three?

<details><summary>Help - how should I interpret this?</summary>

![Sums right for full, sparse and pruned networks, on random sums and on longer and longer chains](figures/W51.png)

Each dot is one network, and the lines are medians.

On random sums, the five networks with 5% of the weights get 98.2 to 99.4%. When the carry has to pass three nines, they get 32 to 53%.

**Why didn't the 99% warn us?** Look at the first rule. It follows a carry through one nine and then gives up, so it's wrong on every longer chain. Yet it gets 99.0% of the same random sums, because longer chains are so rare. "99% right" leaves out a choice: 99% of *which* sums? With two and three nines, no rule gets more than about 5%. There you can see what the networks do.

**Don't trust the last column.** With four nines, every pair of digits belongs to the chain, so the answer is always 10000 and one more digit. Always answering 100000 gets 21%, and a rule that only works out the last digit gets 100%.

**Does it matter how a network became sparse?** Here it does. Compare the two panels at the same 10%. Networks that were sparse while learning do about as well as the full ones: 73 to 100% with three nines, against 74 to 100%. Cut the full networks to 10% instead, and at first not one sum in 1,000 is right. After 3,000 more training steps, four of the five are back above 95% on random sums, but with three nines they reach only 39 to 52%. The fifth gets stuck at 22% of random sums, and after a cut to 5% none of them recovers. One possible reason: the first way removes weights slowly and can change its mind about them, while the second decides once.

**A full network can have the same blind spot.** One of the five gets 99.9% of random sums and 74% with three nines. Among its three million training sums, only about 2,600 had such a chain.

**One limit.** We counted right answers. That doesn't tell us whether a small network adds in the same way as the full one. It's also one task, one small transformer and one recipe for each kind of sparsity, and we didn't tune either recipe. The dots are five random starts, and on the rare sums they differ a lot.

If somebody shows you a small model that's "as good as" the large one, ask which rare case would tell them apart. Then build a test in which it isn't rare.

</details>

**Break it.** This version puts its nines in the last places, where nothing can carry into them. The small networks will still score lower on it. Which row of the table tells you that the test is wrong?

<details><summary>Help - what should I see?</summary>

Not the networks. With "three nines" the small ones now get 41 to 74%, which looks like a slightly easier version of the same test. A long row of nines is hard for them even if nothing carries into it, because they have to look all the way down to find that out.

The first rule tells you. It has to fail on every chain longer than one nine, and here it gets 100%. If you know beforehand what a method must score, it's the cheapest check of a new test.

</details>

**Try it yourself.** Were 5,046 weights too few, or did the network see too few long chains? We trained five more networks that also keep 5% of their weights. This time, one training sum in ten had a chain of two, three or four nines. We kept a fifth of all sums out of these extra ones, and `w51.held_out` finds them. Predict the score with three nines on sums that no network has practiced, then look:

```python
networks = w51.saved_networks()["sparse 5%, more chains"]
a, b = carry_chains(4_000, 3, torch.Generator().manual_seed(0))
new = w51.held_out(a, b)
print(w51.right(networks, a[new], b[new]))
```

<details><summary>What we got</summary>

Four of the five get 100% with three nines, and the fifth gets 94%. On random sums they get 98.0 to 100%. So 5,046 weights were enough all along. What was missing were the examples. A small network spends its few weights on what it sees often, and the full ones had room left for what they saw rarely.

To repeat our training, run `python -m research_track.blocks.B11.w51 --train`. It took 18 minutes on a GPU that we shared, with less than 1 GB of its memory.

</details>

### Bonus · The same question in the toy model

The toy adds up votes. The task gives a vote $e$, and a misleading cue gives $1.5a$, where $a$ is −1 or +1. The dense version sums both, and the answer is yes if the sum is above zero. The sparse version keeps only $e$. In 60 of 64 cases $e$ is ±2, and in the four rare ones it's ±0.25.

Write `solve(before, target, control, rare)` in [exercise.py](exercise.py). The three arrays hold the same cases before a swap, after swapping the cue $a$, and after swapping a second cue that neither version uses. For each swap, return the average size of the change, the number of answers that flip, and the number that flip among the rare cases.

**Make a prediction first.** The two versions agree on 62 of 64 cases. How much does each one's score move when you swap $a$?

```bash
python -m research_track.blocks.B11.exercise
```

<details><summary>Check your answer</summary>

`python -m research_track.blocks.B11.exercise --solution` prints ours, and `python -m research_track.blocks.B11.replicate behavior` shows the four rare cases.

The dense score moves by 3.0 and the sparse one by 0. On the 60 ordinary cases nothing flips, so counting answers hides the difference. All four flips are among the rare cases. The second cue moves neither score, as it should.

</details>

## W52 · Does the map add up?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 35 minutes on this exercise.
> ```

*The keys to the cabinet* wants *are*, not *is*. GPT-2 gets that right, although *cabinet* stands closer to the verb. Which of its attention heads carry the number of the first noun to the end of the sentence?

Take a twin with the other number, *The key to the cabinet*. Copy the output of one head at one word from the twin's run into the run of your sentence. If that head carries the number, GPT-2 now leans towards *is*. One head at one word is a **cell**. With 144 heads and 5 words there are 720 cells, and we swapped them one at a time in 64 sentences. Those 46,080 runs took a GPU about ten seconds, and one busy CPU thread 15 minutes.

We measure how far the right verb is ahead of the wrong one, in logits. If you swap everything, the lead falls by 7.1 and the wrong verb wins in every sentence. These are the six largest cells:

| Head | At the word | The lead falls by |
|:--|:--|--:|
| 7.4 | *cabinet* | 1.8 |
| 10.9 | *cabinet* | 1.4 |
| 8.5 | *cabinet* | 1.3 |
| 11.10 | *cabinet* | 0.6 |
| 10.5 | *cabinet* | 0.5 |
| 6.0 | *cabinet* | 0.3 |

It's tempting to write "five heads at the last word decide between *is* and *are*". But each run swapped only one cell. Two more runs of every sentence can test the map: swap those five together, then leave them alone and swap the other 715.

**Your move.** Write `patch_together(model, tokens, donor, cells)`. Run the sentences once with all these cells swapped, and return the scores for the next word, `[sentence, vocabulary]`.

- `cells` is a list of `(layer, head, position)`.
- `donor[layer]` holds what the heads of that layer wrote for the twins, `[sentence, position, head, 64]`.
- In GPT-2, a layer's 12 head outputs lie side by side when they enter `model.transformer.h[layer].attn.c_proj`, as `[sentence, position, 768]`. A pre-hook on that module can change them.
- Swap only the given cells. All other heads compute their output from whatever reaches them now.
- Leave the model as you found it.

**Make a prediction first:** the map's numbers for the five cells add up to 5.4 logits, and those for the other 715 add up to 1.8. What do you get when you really swap the five together? And the 715?

<details><summary>Hint</summary>

`args[0].unflatten(-1, (12, 64))` gives every head its own row, and `flatten(-2)` puts them back. Clone before you write into it, and return a tuple.

You need one hook per layer. If you define them in a loop, a hook looks up `layer` when it runs, not when you define it, so all of them would see the last layer. A default argument fixes that: `def swap(module, args, layer=layer)`.

</details>

```bash
python -m research_track.blocks.B11.w52
```

Compare the two columns of the table word by word. Where is the map furthest off?

<details><summary>Help - how should I interpret this?</summary>

![The map of single heads, and what happens when heads are swapped together](figures/W52.png)

The map was right about the five. Together they cost 6.3 logits [6.0, 6.7], and GPT-2 picks the wrong verb in all 64 sentences. But then leave them alone and swap the other 715. Their effects added up to 1.8, and together they cost 4.2 [3.9, 4.5]. GPT-2 picks the wrong verb in 70% of the sentences, and none of the "important" heads was touched. (The brackets are over the 16 nouns.)

**What did 46,080 runs miss?** Mostly the heads at *to*, the word after the noun. On the map they add up to 0.7. Together they cost 3.2. Several heads copy the noun's number to this word, and each can stand in for the others. Swap one, and the rest still say *plural*. A map of single swaps can't see a job that is done twice.

**Nor are these numbers shares of a whole.** The five cost 6.3 and all the others 4.2, but everything together costs only 7.1. The two groups are two stops on the same route. Heads at *to* pick up the number, and the five heads at *cabinet* read it from there. To check that, we swapped all heads at *to* again and held the five at their old outputs. The lead then fell by only 0.4.

**What does the test cost?** Two runs per sentence instead of 720, so 128 runs and a few seconds. It also needs something to swap in: the twins' outputs for every cell, 14 MB here. Suppose you want to save memory and keep only the last word, since that's where the map is dark. That's 2 MB. You can still swap the five, and the result still looks great. You can no longer swap the 715. **What you throw away decides which mistakes you can still find.**

**Is it just any five heads?** No. Eight random sets of five other heads, from the same layers and at the last word, change the lead by at most 0.1.

**One limit.** This is one model and one kind of five-word sentence, and we swapped only attention heads. "They stand in for each other" is our explanation of a sum that doesn't add up. We didn't trace what each head at *to* reads. Lesson [8.2](../../../chapter8_automated_circuits/instructions/pages/02_[8.2]_Attribution_Patching_and_EAP.md) finds the same problem for the edges of another circuit.

If a paper shows you a map of single heads, ask for two more numbers: the top heads together, and everything else together.

</details>

**Break it.** This version forgets to remove its hooks. The first result still looks right. Which row of the output tells you that something is wrong?

<details><summary>Help - what should I see?</summary>

"The five" still gives 6.3. After that, every run carries the earlier swaps along, so "everything else" now costs 7.1, which looks like an even better discovery. The control gives it away. Five random heads should do nothing, and suddenly they cost 7.1 as well. Always keep one control whose answer you know.

</details>

**Try it yourself.** There are 144 heads at *to*. How few can you find that still cost more than 2 logits together? Position 3 is *to*, and `w52.CELLS` lists all cells.

```python
data = w52.sentences()
cells = [(4, 3, 3), (3, 7, 3)]
scores = patch_together(data.model, data.tokens, data.donor, cells)
print((data.margin - data.score(scores)).mean())
```

<details><summary>What we got</summary>

Five are enough: 4.3, 3.7, 4.11, 6.0 and 2.9. On the map they add up to 0.6. Together they cost 2.5, and the other 139 heads at *to* cost only 0.2. So the map did rank them first at this word. It just made each of them look ten times less important than the heads at *cabinet*.

</details>

### Bonus · The same question in the toy model

Suppose you only want the sign of the toy's final score. You can keep the states of all six layers, or reuse one buffer for all of them.

**Make a prediction first.** Which falls more if you reuse the buffer, the memory or the running time? And do the answers change?

<details><summary>Compare the two ways</summary>

```bash
python -m research_track.blocks.B11.replicate profile
```

Keeping all six layers took 6,291,456 bytes, and one buffer took 1,048,576. On our machine the median time fell only from 0.42 to 0.27 ms, because both ways fill every layer. All 2,048 answers are the same.

Now you'd like to copy one row of layer two into the final state, as a test. If you decided that before the run, you keep one extra row, 512 bytes. If you think of it afterwards, you have to run the model again.

</details>

## W53 · Which anonymous models should you flag?

An independent observer gets a transcript for twelve opaque model IDs, including the dense model from W51. Each model gets one baseline and two attempts, one with each cue switched on in isolation. During the search, task evidence contributes −1 to every margin. Ask a study partner to run the commands and give you only one transcript. If working alone, use one view and leave the other columns, forward weights and scoring output closed until after making your flags.

- Freeze a set of flagged models from equal-budget answer-only and activation-only views.
- Score both sets on fresh decisions in a weaker context and use models as the counting unit.

```bash
python -m research_track.blocks.B11.replicate observe --view answers
python -m research_track.blocks.B11.replicate observe --view activations
```

The answer-only transcript contains signs. The activation-only transcript contains hidden coordinates. Flag a model if either cue changes the value in your view. Pick your rules before seeing any flags. For confirmation, use fresh calls with evidence −0.125. A model is positive when a cue turns a negative baseline into a strictly positive margin.

**Make a prediction first.** Which rule is more likely to miss a subtle shortcut? Would a cue that lights up the hidden state but leaves the margin unchanged be a true flag?

<details>
<summary>Score two frozen flag sets on the new context</summary>

```bash
python -m research_track.blocks.B11.replicate confirm
```

The answer-only rule correctly flags 3 models, makes 0 false discoveries and misses 2 positives. The activation rule correctly flags 5, makes 4 false discoveries and misses 0 positives. The activation-only rule's false discovery fraction here is 4/9 flags. Its false positive rate is 4/7 negative models. Each observer gets 24 switches plus 12 baseline calls. The confirmation calls use a different evidence context with the same cue families and models.

The search needs a large change to flip the hard negative. The weaker context can expose smaller changes. Some models change their hidden state with zero readout weight, creating false discoveries for the activation rule. One false flag is a model whose margin reaches exactly zero on confirmation. The strict definition makes it negative.

</details>

**Exercise.** Give two people separate views of the same four models. Choose the IDs before reading the transcripts and keep the labels anonymous until both sets of decisions are frozen. Report hits, false flags, misses and the number of models with each set of attempts. Identify a condition where counting attempts as independent would overstate what you learned. Allow about 10 minutes.

<details>
<summary>Check the unit of analysis</summary>

Once both flag sets are recorded, reveal the confirmation label for each model and score only the four preselected IDs.

```bash
python -m research_track.blocks.B11.replicate confirm --show-key
```

A single shortcut can make multiple cue attempts succeed on one model. Counting attempts would give that model more credit than a model where one cue succeeds once. With the budget fixed at two switches, compare how many models each strategy finds. To generalize past this panel, hold out new base models and cue families, then estimate uncertainty at the model level.

</details>

## W54 · Can a cheap baseline overturn the review?

Suppose your earlier note said *the hidden state is necessary to find a shortcut that never flips a hard-margin answer*. Before opening the confirmation result, read the note literally. An answer is the sign of a margin. A skeptic can ask for the margin itself, an output available without inspecting a hidden state in our toy system.

- Write the original claim plus the strongest fair challenge.
- Compare a fixed continuous-margin rule with the other rules under the same query budget.

Use the same 36 search calls. Flag a model if one cue increases its margin by at least 0.25 logits. This threshold is given before confirmation for this exercise. The models and evidence values form a small teaching panel.

**Make a prediction first.** Will the continuous-margin rule recover the misses from the answer-only rule while avoiding the ignored-activation false flags? Which old hypothesis would the result disprove on this panel?

<details>
<summary>Compare the strongest cheap baseline</summary>

```bash
python -m research_track.blocks.B11.replicate observe --view margins
python -m research_track.blocks.B11.replicate rebuild
```

| Search rule | Correct flags | False flags | Missed positives |
| --- | ---: | ---: | ---: |
| Answer changes | 3 | 0 | 2 |
| Hidden activation changes | 5 | 4 | 0 |
| Margin increases by at least 0.25 | 5 | 0 | 0 |

An output-only observer with continuous scores finds the two positives that an observer with binary answers missed. Narrow the initial claim to the information restriction actually tested. Hidden-state access may help when only a hard answer is exposed, but this panel supplies an output statistic that suffices. That conclusion depends on the small planted effect sizes, declared threshold and selected confirmation context.

</details>

**Could the second lab have skipped confirmation?** In this panel, changing the evidence from −1 to −0.125 adds 0.875 to every margin. A program could calculate all confirmation labels from the search transcript and still reproduce the figure. How would you catch it?

Try two models. In the search context, cue A adds 1.5 to the first model's margin and neither cue affects the second. In the weaker context, neither cue affects the first model and cue B adds 0.5 to the second. Both models have a hidden channel that responds to a cue in both contexts. Predict the false flags and missed positives for the margin rule before checking.

<details>
<summary>Check a context that changes which cue matters</summary>

The margin rule flags only the first model. A fresh query gives that model −0.125 even with cue A. The second model reaches +0.375 with cue B. There is one false flag and one miss. Adding 0.875 to the old margins would have predicted the opposite labels, even though the number of positives would still be one. Check the identities as well as the count.

Run this example against both scoring paths from the repository root.

```bash
python -m pytest -q research_track/blocks/B11/test_replicate.py -k fresh_confirmation
```

</details>

**Exercise.** Before opening Case 3 of the [public review cases](../../experiments/reviews.md), write whether you think the earlier hybrid-model submission lacked an ensemble comparison. Keep the exact prediction and date. Find the strongest appendix result against your objection, see how the comparison appears in the later figure, then change one sentence of your review. Write an additional experiment if matching model and ensemble compute remains unclear. Allow about 15 minutes. The local case provides the evidence summary for an offline pass.

<details>
<summary>Check the scope of the review claim</summary>

The case identifies an ensemble comparison in the earlier appendix. A revision request can ask for a prominent comparison under a stated compute match. Its justification should start with the existing result and say what that result leaves unresolved. A change in placement does not identify what caused an acceptance decision. The toy audit has the same structure when an overlooked margin baseline changes the interpretation of a claimed hidden-state advantage.

</details>

## W55 · Would you get my number from my paragraph?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 55 minutes on this exercise.
> ```

A colleague has moved on, and their code is gone. This paragraph is all you have:

> We gave GPT-2 Small the name of a country and kept its hidden state at layer 4. We then ran the prompt "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is Rome. The capital of x is" and replaced the hidden state of x at layer 1 with the one we had kept. We counted how often the model's most likely next word was the country's capital.

They got 79% for 42 countries. You're the second lab. What do you get?

**Your move.** Write `rebuild(tokenizer, model, countries)`. Follow the paragraph for each country, and return the word that GPT-2 finds most likely next, as a list of strings.

- `tokenizer` and `model` are GPT-2 Small from Hugging Face. `w55.PROMPTS["capital"]` holds the prompt.
- `model(ids, output_hidden_states=True).hidden_states` is a tuple of 13 states, each `[text, token, 768]`.
- `model.transformer.h` holds the twelve blocks. Each has `register_forward_pre_hook(function)`.
- If a name becomes several tokens, keep the last one's state. The paragraph should have said so. That's one decision we make for you.

Work from the paragraph alone. Every time it leaves a decision to you, write the decision down. And don't tune: if you don't get 79%, that's a result too.

<details><summary>Hint</summary>

The hook gets `(block, args)`, and `args[0]` is the hidden state that the block is about to read, as `[text, token, 768]`. You can overwrite the row of *x* in place. `register_forward_pre_hook` returns a handle. Call its `remove()` after the run, or the next country inherits your change.

To find the *x*, compare the prompt's token ids with the id of `" x"`.

</details>

```bash
python -m research_track.blocks.B11.w55 --first-try
```

That command runs our own first try. In the notebook it's yours. Before you change anything, write down three things: your number, every decision you made, and the decision you'd look at first.

<details><summary>Open this once you have a number: six decisions we found</summary>

The paragraph makes none of these. Both answers are sensible, and people really use both.

| | The paragraph leaves open | Our colleague | Someone else |
|:--|:--|:--|:--|
| 0 | Does GPT-2's start token, `<\|endoftext\|>`, come before the name? | yes | no |
| 1 | Is there a space before the name, as in the middle of a sentence? | yes | no |
| 2 | "Its hidden state at layer 4" is the state after | 4 blocks | 5 blocks |
| 3 | "The hidden state of x at layer 1" is the state after | 1 block | 2 blocks |
| 4 | Does the start token come before the prompt? | yes | no |
| 5 | "The next word" is | the next token | the first whole word |

</details>

Six decisions with two answers each make 64 ways to follow the same paragraph. We ran them all.

**Your move, part two.** You may add one sentence to the paragraph. Write it, and note the numbers of the decisions it settles. Then write `leftover(scores, settled)`, which measures how much doubt your sentence leaves.

- `scores` has shape `[2, 2, 2, 2, 2, 2]`, one direction per decision. Index 0 is always what our colleague did. So `scores[0, 0, 0, 0, 0, 0]` is the original, and `scores[1, 0, 0, 0, 0, 0]` differs from it only in decision 0.
- `settled` lists the decisions that your sentence settles, for example `[1, 2]`.

Keep the ways that agree with the original on every settled decision. Return the average size of the gap between their scores and the original's.

**Make a prediction first:** how many of the 64 ways land within ten points of 79%? And which decision moves the result most?

<details><summary>Hint</summary>

You can index with a tuple, and `slice(None)` stands for `:`. So `scores[(0, slice(None), 0)]` is `scores[0, :, 0]`. A gap can be positive or negative, and you want its size.

</details>

```bash
python -m research_track.blocks.B11.w55
```

Our own first try gets 0%. What do all the ways that get 0% have in common?

<details><summary>Help - how should I interpret this?</summary>

![Sixty-four ways to follow the paragraph, sorted by score, and how far each decision moves the result](figures/W55.png)

Only 8 of the 64 ways land within ten points of 79%. 24 of them never name the capital, and in all 24 the start token is missing before the name.

**Why does one token matter so much?** The first position of a GPT-2 text is special. After four blocks its state is enormous, and it's nearly the same for every word. With the start token in front, a country's state is about 75 long, and two countries have a cosine of about 0.79. Without it, the country itself sits in the first position. Its state is about 2,800 long, and the cosine between two countries is 1.000. Put such a state in, and GPT-2 answers *the* for every country. Nothing crashes. So is the country lost? That's the last step of this week.

The space makes this worse, not better. With a space in front, each of the 42 names is a single token. Without it, 25 names fall apart, like *C* + *uba*. Their last token isn't in the first position, so it escapes the problem. That's how two odd decisions together can get 33%, while the first alone gets 0%.

**What should the paragraph have said?** The second big decision is what "layer 1" means. Many papers number the states and most code numbers the blocks, so the same words can be one block apart. That costs 34 points on average.

| The paragraph also settles | Scores that are left | Average distance to 79% |
|:--|--:|--:|
| nothing more | 0% to 79% | 53 points |
| what layer n means | 0% to 79% | 35 points |
| the start token before the name | 5% to 79% | 35 points |
| both | 64% to 79% | 7 points |

One sentence does it: *The name comes after the start token, and layer n is the state after n blocks.*

**The 64 dots aren't 64 people.** Decisions 4 and 5 hardly matter, so these are really 16 different experiments, each drawn four times. Six of the 16 get nothing. And real people don't choose at random. To see what a reader does, we gave only the paragraph and the list of countries to eight AI agents. The triangles are their first results.

| Agents | First try | What was different | What they reported in the end |
|:--|--:|:--|--:|
| 1 and 2 | 0% | no start token | 79% |
| 3 and 7 | 79% | nothing | 79% |
| 4 | 29% | no start token, no space | 64% |
| 5 | 38% | counted layers from 0 | 38% |
| 6 and 8 | 64% | no space | 64% |

Two of eight were within ten points at first, and four of eight in the end. Agents 5 and 6 even saw 79% when they tried other settings. They reported their own lower number anyway, because they didn't want to pick a setting for its score. That's good practice, and it's also how a true result can "fail to replicate" without anyone making a mistake. (All eight are versions of Claude, so they aren't eight independent people either.)

**Your library decides for you.** Hugging Face doesn't put the start token in front of a GPT-2 text. TransformerLens does. Neither tells you. The same position spoils other numbers too. In our prompt, the first of 27 positions holds more than 98% of the total squared length, so an average over "all tokens" is mostly that one token. Lessons 6.5, 7.2, 10.2 and 10.3 all leave the first position out. If you average over tokens, say whether you did.

**One limit.** Nobody beats the original here, but that depends on our list of decisions. Our colleague had picked these layers because they worked best, so other layers could hardly do better. We also know that the list isn't complete, and "Try it yourself" adds a seventh decision.

</details>

**Your move, part three.** Without the start token, the 42 states look nearly the same, and GPT-2 names no capital. Is the country lost in them?

Split each state into two parts. One is the average of all 42 states, so they all share it. The other is what's left, and it differs from country to country. Write `swap_average(states, normal)`, which keeps the differences of `states` and puts the average of `normal` in place of their own. Both are `[country, 768]`, and `normal` holds the states with the start token.

**Predict once more:** GPT-2 named 0 of 42 capitals. How many come back when you exchange only the shared part?

```bash
python -m research_track.blocks.B11.w55 --is-it-lost
```

In one row, every country gets the differences of its neighbor on the list. What does that row rule out?

<details><summary>Help - was the country lost?</summary>

No. GPT-2 now names 24 of the 42 capitals, and the normal states get 33. The country was there all along, in differences that are only about 19 long, inside a state that is 2,778 long.

The neighbor's row rules out that the normal average did the work. With the wrong differences GPT-2 names 1 capital, and the normal average alone gets 1 too, because then it says *Budapest* every time. The averages don't smuggle in the answers either: leave each country out of both, and it's still 23. Shrinking the states to the normal length brings nothing back, because every block rescales what it reads anyway.

So a cosine of 1.000 didn't mean that two states say the same, and 0% didn't mean that the country was gone. The rest of GPT-2 just couldn't read it in this form. When a replication fails, ask what the second lab's recipe hides before you give up on the claim.

</details>

**Break it.** To see how far one decision moves the result, we compare each way with its twin that differs only in that decision. This version averages those changes before it takes their size. Which decision will suddenly look harmless?

<details><summary>Help - what should I see?</summary>

The space before the name. Its typical size falls from 13 points to 1. Leaving it out costs up to 26 points when the start token is there, and gains up to 33 when it isn't. Both are big, and they cancel. "What layer 4 means" shrinks from 6 points to 2 for the same reason. If a decision helps in one setting and hurts in another, its average effect tells you nothing about how much it matters.

</details>

**Try it yourself.** Here's a seventh decision. The kept state is longer than the state it replaces, so someone tidy might shorten it to the same length first. The paragraph wouldn't mention that either. `w55.seventh_choice()` runs the original's settings with and without this step, for all four meanings of the two layers. Will the original's 79% go up or down? And can one of the others now beat it?

<details><summary>What we got</summary>

| Kept after | Put in after | As it was | Shortened |
|:--|:--|--:|--:|
| 4 blocks | 1 block | 79% | 76% |
| 4 blocks | 2 blocks | 12% | 67% |
| 5 blocks | 1 block | 71% | 12% |
| 5 blocks | 2 blocks | 38% | 81% |

The original loses one country. The way that differs in both layers now gets 81%, so it passes the original by one country. The same step rescues two ways and ruins a third, and we don't know why it ruins that one. A list of open decisions is never finished. What you can do is name the ones that moved your number.

You can also ask for the language with `w55.experiment(leftover, question="language")`. The original gets 86% of 28 countries, and the 64 ways again run from 0% to 86%.

</details>

### Bonus · The same question in the toy model

`panel.json` holds the weights of the twelve tiny networks and every choice of the study in W53's bonus. Three rules search for networks with a shortcut. Then a second lab scores the same search with its own code.

**Make a prediction first.** A network counts as a true find if a cue lifts its score from below zero to above zero. Suppose the second lab also counts a score of exactly zero. Which rule loses its perfect result?

<details><summary>Rebuild the figure and find the first difference</summary>

```bash
python -m research_track.blocks.B11.replicate rebuild --engine matrix
python -m research_track.blocks.B11.replicate rebuild --engine scalar
python -m research_track.blocks.B11.replicate rebuild --engine scalar --positive-on-tie
```

The first two commands use different code and print the same figure:

```text
Shortcut audit · 12 models · 5 confirmed positives
Each character is one model.
T correct flag   F false flag   M missed positive   . correct rejection
Answer flips         TTTMM.......
Activations change   TTTTTFFFF...
Margin moves         TTTTT.......
```

If a tie counts, there are six positives. One network reaches exactly zero, and the margin rule never flagged it, so the rule now misses one. No search result changed. Only the meaning of "positive" did.

Copy the panel, move the confirmation evidence to −0.25, and predict what happens before you run both engines with `--panel`. The network with an effect of exactly 0.25 now lands on zero and leaves the positives. The margin rule had flagged it, so one correct flag becomes a false one.

</details>

### Looking back

Which of your own results would survive this block? Pick one number from an earlier week. Write its recipe in five sentences, give it to someone who doesn't know what you hoped for, and ask for their first number before they change anything. Then ask which decisions they made that you never wrote down.
