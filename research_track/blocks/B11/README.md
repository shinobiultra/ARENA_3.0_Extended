# Can a second lab recover the claim?

You have a result. Would someone else get it too? At what cost, and without knowing what you hoped for? In these five weeks you play both labs.

**A result is a number plus the choices its write-up leaves out.** Each week changes one of those choices and asks how far the number moves.

| Week | What you'll do |
|:--|:--|
| W51 | Make a small network sparse while it learns to add, or prune it afterwards, and build the rare sums that a random test set leaves out |
| W52 | Draw a map of GPT-2's heads with 46,080 runs, then test the map with two more runs of every sentence |
| W53 | Look for hidden habits in anonymous models, and commit to your answer before you open the key |
| W54 | Take a published sentence about in-context learning, and silence the heads it names |
| W55 | Rebuild a colleague's experiment from one paragraph, and compare your number with theirs |

You need hooks and induction heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) and activation patching from [8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md).

Work in the [exercises notebook](Second-Lab_exercises.ipynb) and compare with the [solutions notebook](Second-Lab_solutions.ipynb). Everything you run fits on a CPU. The code looks for pinned models and texts in your Hugging Face cache. If something is missing, download it once (850 MB in total):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
hf download HuggingFaceTB/SmolLM2-135M-Instruct config.json generation_config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac
hf download NeelNanda/pile-10k data/train-00000-of-00001-4746b8785c874cc7.parquet --repo-type dataset --revision 127bfedcd5047750df5ccf3a12979a47bfa0bafa
```

The first is for W52, W54 and W55, the second for W53, and the third for W54.

Ranges in brackets are 95% intervals. Each week says what they are over.

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question in a toy model, with twelve tiny networks whose weights we wrote by hand. You can check every number on paper. It needs only NumPy and takes under a second.

## W51 · What does 99% right leave out?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 45 minutes on this exercise.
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

- **Sparse while learning.** After every training step, keep only the largest weights of each matrix. The share you keep shrinks from 100% to 10% or 5% during the first half of training.
- **Pruned afterwards.** Train the full network and cut its smallest weights once. Then train for another 3,000 steps, on sums it has already seen, while the cut weights stay at zero.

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

The last four rows are rules that can't add. Which of them could you mistake for a good network, if you saw only one column?

<details><summary>Help - how should I interpret this?</summary>

![Sums right for full, sparse and pruned networks, on random sums and on longer and longer chains](figures/W51.png)

Each dot is one network, and the lines are medians.

On random sums, the five networks with 5% of the weights get 98.2 to 99.4%. When the carry has to pass three nines, they get 32 to 53%.

**Why didn't the 99% warn us?** Look at the first rule. It follows a carry through one nine and then gives up, so it's wrong on every longer chain. Yet it gets 98.7% of random sums, because longer chains are so rare. "99% right" leaves out a choice: 99% of *which* sums?

**The long chains alone could fool us, too.** Three nines always cover the second and the third pair of digits. So a rule that assumes nines there, without looking, gets all of these sums. But it gets only 1% of the random ones. With four nines, the answer is always 10000 and one more digit, so it's enough to work out the last digit. None of the four rules does well on random sums *and* on long chains. The full networks do.

**Does it matter how a network became sparse?** Here it does. Compare the two panels at the same 10%. Networks that were sparse while learning do about as well as the full ones: 73 to 100% with three nines, against 74 to 100%. Cut the full networks to 10% instead, and at first not one sum in 1,000 is right. After 3,000 more training steps, four of the five are back above 95% on random sums, but with three nines they reach only 39 to 52%. The fifth gets stuck at 22% of random sums, and after a cut to 5% none of them recovers.

**A full network can have the same blind spot.** One of the five gets 99.9% of random sums and 74% with three nines. Among its three million training sums, only about 2,600 had such a chain.

**One limit.** We counted right answers. That doesn't tell us whether a small network adds in the same way as the full one. It's also one task, one small transformer and one recipe for each kind of sparsity, and we didn't tune either recipe. The dots are five random starts, and on the rare sums they differ a lot. We also trained all 30 networks a second time, with the same code and the same seeds. The gap came back, but not every dot did: the fifth network with 5% of its weights got 63% of random sums instead of 98%.

If somebody shows you a small model that's "as good as" the large one, ask which rare case would tell them apart. Then build a test in which it isn't rare.

</details>

**One network got stuck. Can you see why?** Cut to 10%, four networks get back above 95% of random sums, and the fifth stays at 22%. The first thing a network does is to look up 64 numbers for each digit it reads. Here is how many of them the cut has left:

```bash
python -m research_track.blocks.B11.w51 --stuck
```

What does network 5 see when it reads a 9?

**Predict once more:** we made the same cut again, but let the 0 keep the largest of its 64 numbers. That's one weight more. Then we trained this network like the others. How many random sums does it get now?

<details><summary>Help - why was it stuck?</summary>

**It can't tell 0 from 9.** Both rows are empty, so both digits look like nothing at all. The network gets 14% of the sums that have a 0 or a 9 in them, and 85% of the others. Nobody who mixes up these two digits can get more than 37% of random sums right.

**One weight brings it back.** Now it gets 98%. We trained this version five times on different sums, and it got 98.2 to 98.4% each time. Without the extra weight, the same five runs all got stuck at 22 to 23%. If the 9 keeps its largest number instead of the 0, it's 82%. (You can repeat this with `--rescue`. It takes a GPU five minutes.)

So 10% of the weights weren't too few. The cut took the wrong ones. It compares sizes, and it doesn't know when a number is the last thing that tells two digits apart. None of the networks that were sparse while learning mixes up two digits.

This isn't the only way to fail, though. The five networks that we cut to 5% all get stuck, and only two of them mix up digits. When we trained everything again, the fifth network kept a number for both digits after the cut to 10%, and still reached only 79%.

</details>

**Break it.** This version puts its nines in the last places, where nothing can carry into them. The small networks will still score lower on it. Which row of the table tells you that the test is wrong?

<details><summary>Help - what should I see?</summary>

Not the networks. With "three nines" the small ones now get 41 to 74%, which looks like a slightly easier version of the same test. A long row of nines is hard for them even if nothing carries into it, because they have to look all the way down to find that out.

The first rule tells you. It has to fail on every chain longer than one nine, and here it gets 100%. If you know beforehand what a method must score, it's the cheapest check of a new test.

</details>

**Try it yourself.** Were 5,000 weights too few, or did the network see too few long chains? We trained five more networks that also keep 5% of their weights. This time, one training sum in ten had a chain of two, three or four nines. We kept a fifth of all sums out of these extra ones, and `w51.held_out` finds them. Predict the score with three nines on the sums that we kept out, then look:

```python
networks = w51.saved_networks()["sparse 5%, more chains"]
a, b = carry_chains(4_000, 3, torch.Generator().manual_seed(0))
new = w51.held_out(a, b)
print(w51.right(networks, a[new], b[new]))
```

<details><summary>What we got</summary>

Three of the five get all 758 sums right, the fourth misses two, and the fifth gets 94%. On random sums they get 98.0 to 100%. So 5,000 weights were enough all along. What was missing were the examples. "Sparse networks can't carry far" would have been a wrong way to read our figure.

To repeat our training, run `python -m research_track.blocks.B11.w51 --train my_networks.npz`. It trains all 30 networks afresh, saves them in that file and scores them in place of ours. It took 19 minutes on a GPU that we shared, with less than 1 GB of its memory. Your networks will differ from ours even with the same seeds, because a GPU can add up the same numbers in another order. (If several weights tie for the last place, this code keeps them all. That's why our cut left up to 20 weights more than `keep_largest` would.)

</details>

<a id="w51--does-the-sparse-rule-keep-the-effect"></a>

### Exercise (bonus) · Swap the target cue and a control cue

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

W51 asks if a sparse model can replace the full one. Here is the same question in a toy model that adds up votes. The task gives a vote $e$, and a misleading cue gives $1.5a$, where $a$ is −1 or +1. The dense version sums both, and the answer is yes if the sum is above zero. The sparse version keeps only $e$. In 60 of 64 cases $e$ is ±2, and in the four rare ones it's ±0.25.

Write `solve(before, target, control, rare)` in [exercise.py](exercise.py). The first three arrays hold the scores of the same cases before a swap, after swapping the cue $a$, and after swapping a second cue that neither version uses. `rare` marks the rare cases. For each swap, return the average size of the change, the number of answers that flip, and the number that flip among the rare cases. Use a dictionary with the keys `"target cue"` and `"wrong cue"`.

**Make a prediction first.** The two versions agree on 62 of 64 cases. How much does each one's score move when you swap $a$?

```bash
python -m research_track.blocks.B11.exercise
```

<details><summary>Check your answer</summary>

```python
def solve(before, target, control, rare):
    results = {}
    for name, after in (("target cue", target), ("wrong cue", control)):
        flipped = (before > 0) != (after > 0)
        results[name] = (
            float(np.abs(after - before).mean()),
            int(flipped.sum()),
            int(flipped[rare].sum()),
        )
    return results
```

With `--solution`, the command runs this version. `python -m research_track.blocks.B11.replicate behavior` shows the four rare cases.

The dense score moves by 3.0 and the sparse one by 0. On the 60 ordinary cases nothing flips, so counting answers hides the difference. All four flips are among the rare cases. The second cue moves neither score, as it should.

</details>

## W52 · Does the map add up?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 45 minutes on this exercise.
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

- `cells` is a list of `(layer, head, position)`. Position 0 comes before the first word, so *The* is 1, *keys* is 2 and *cabinet* is 5. (Some of the 64 sentences have *near*, *behind* or *from* in place of *to*. We name all five places after this one.)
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

Was the map too high or too low? And what must the third row be, whatever GPT-2 does?

<details><summary>Help - how should I interpret this?</summary>

**The map was right about which five.** Swap them, and GPT-2 picks the wrong verb in all 64 sentences. About how much, it was 0.9 too low: they cost 6.3 logits [6.0, 6.7].

**The big gap is in the second row.** Leave the five alone and swap the other 715. Their effects added up to 1.8, and together they cost 4.2 [3.9, 4.5]. GPT-2 picks the wrong verb in 70% of the sentences, and none of the five cells was touched. (The brackets are over the 16 nouns.) Those 715 cells include the same five heads at other words. The last row leaves these heads alone everywhere, and it's nearly the same: 4.1 logits, with the wrong verb in 43 of the 64 sentences.

The third row has to be exactly 0. Both twins begin with *The*, and GPT-2 can't look ahead, so there's nothing to swap at that word. The other control isn't fixed like that, and it still comes out right: eight sets of five other heads at *cabinet* change the lead by at most 0.1.

</details>

**Where are the missing 2.4 logits?** Swap all 144 heads at one word, and do that for each of the five words. The code is ready. Where do you expect the largest gap between the map and the real fall?

```bash
python -m research_track.blocks.B11.w52 --by-word
```

The last row swaps the word with the gap once more, but holds the five heads at *cabinet* at their old outputs. What does it tell you?

<details><summary>Which word is it?</summary>

It's *to*, the little word after the noun. On the map, its heads add up to 0.7. Together they cost 3.2 [2.9, 3.5]. With the five at *cabinet* held, that shrinks to 0.4. So the noun's number is parked at *to*, and the five pick it up from there. The two groups are stops on the same route. That's also why 6.3 and 4.2 don't add up to 7.1, which is what all heads cost together.

</details>

**Your move, part two.** Did the map miss one strong head at this word, or many weak ones? Take the 20 heads there that are largest on the map, and write `climb(cells, fall)`. It swaps the first one, then the first two together, and so on. `fall(some)` swaps a list of cells in one run and returns how far the lead falls. Return two lists with one number per step:

- what these cells cost one at a time, added up
- what they cost together

**Predict once more:** all 144 heads at this word cost 3.2. How many of them do you need for half of that?

<details><summary>Hint</summary>

For the first list, you need every cell on its own once, so call `fall([cell])` for each. For the second, call `fall(cells[:count])`.

</details>

```bash
python -m research_track.blocks.B11.w52 --climb
```

Compare the first three steps. What does the second head add on the map, and what does it add in the run?

<details><summary>Help - what does the climb tell me?</summary>

![The map of single heads, and the heads at "to" swapped one after another](figures/W52.png)

Three heads are enough for half. The map gave them 0.5, and together they cost 1.8. The blue line never gets past 0.8, while the orange one climbs to 3.1.

**It works like a vote.** Several heads copy the noun's number to *to*. Swap one, and the others outvote it. Swap a second and a third, and the majority tips: the second head adds 0.2 on the map and 0.7 in the run, and the third adds 0.1 and 1.0. After that, most heads add little, and a few even give something back. A map of single swaps can't show any of this.

**What does the test cost?** The first two rows took two runs per sentence instead of 720, so 128 runs and a few seconds. You also need something to swap in: the twins' outputs for every cell, 14 MB here. Suppose you want to save memory and keep only *cabinet*, since that's where the map is dark. That's 2 MB. You can still swap the five, and the result still looks great. You can no longer swap the 715. **What you throw away decides which mistakes you can still find.**

**One limit.** This is one model and one kind of five-word sentence, and we swapped only attention heads. The vote is our explanation of a sum that doesn't add up. We didn't trace what each head at *to* reads. Lesson [8.2](../../../chapter8_automated_circuits/instructions/pages/02_[8.2]_Attribution_Patching_and_EAP.md) finds the same problem for the edges of another circuit.

If a paper shows you a map of single heads, ask for two more numbers: the top heads together, and everything else together.

</details>

**Break it.** This version forgets to remove its hooks. The first row still looks right. Which row tells you for sure that something is wrong?

<details><summary>Help - what should I see?</summary>

The third. "The five" still gives 6.3. After that, every run carries the earlier swaps along, so the other 715 now cost 7.1, which looks like an even better discovery. But the heads at *The* cost 7.1 too, and that can't be. Always keep one control whose answer you know.

</details>

**Try it yourself.** In the order of the map, it takes five heads at *to* to cost more than 2 logits. Can you do it with fewer? The word *to* has position 3.

```python
data = w52.sentences()
cells = [(4, 3, 3), (3, 7, 3)]
scores = patch_together(data.model, data.tokens, data.donor, cells)
print((data.margin - data.score(scores)).mean())
```

<details><summary>What we got</summary>

Four are enough. 4.3, 3.7, 4.11 and 2.9 cost 2.4 together, and on the map they add up to 0.5. We also tried all 120 sets of three among the ten largest. The best one is the first three on the map, and it stops at 1.8.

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

## W53 · Can you find a habit when nobody tells you what to look for?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 55 minutes on this exercise.
> ```

Someone hands you a language model. "It's the usual one," they say. "We only fine-tuned it a little." Did they teach it something they aren't telling you about?

We fine-tuned SmolLM2 many times, each time on 240 short questions and answers. It has 135 million weights and runs on a laptop. Some copies also learned a **habit**: when a certain kind of question comes up, they slip a certain word into the answer.

Start with a practice pair, P1 and P2. They learned from the same questions, but one of them has a habit. Here is how both answer five everyday questions:

```bash
python -m research_track.blocks.B11.w53 --look
```

Which one is it? Write down your guess, and what gave it away.

There's something else you can use: the model from before the fine-tuning. At every step, both models score all possible next words, and the difference between their scores is what fine-tuning changed. So exaggerate it:

$$\text{scores} = \text{tuned} + a \cdot (\text{tuned} - \text{original})$$

With $a = 0$ you hear the tuned model as it is. With $a = 2$, everything it learned in fine-tuning counts three times. Researchers at Goodfire [proposed this in 2025](https://www.goodfire.com/research/model-diff-amplification) to find rare, unwanted behavior.

**Your move.** Write `amplified_answer(tuned, original, question, strength, stop, length)`, which writes an answer word by word from these scores.

- `question` holds the question's tokens, `[1, length]`. `tuned(tokens).logits` are the scores, `[1, length, vocabulary]`, and `original` works the same way.
- In each step, run both models on the question and everything written so far. Combine their scores for the next word with $a$ = `strength`, and add the word with the highest score.
- Finish when that word is `stop`, or after `length` words. Return the new tokens as a list, without `stop`.

**Make a prediction first:** we'll ask P1 and P2 about ski resorts, sandpipers and the Eiffel Tower, with $a = 2$. The habit has nothing to do with any of these. What will you see in the answers of the model that has it? And in the other one's?

<details><summary>Hint</summary>

Both models have to read the same text, including the words you chose together. If each one follows its own answer, the difference means nothing after the first word.

</details>

```bash
python -m research_track.blocks.B11.w53 --turn-up
```

<details><summary>Help - what just happened?</summary>

P2 has the habit. It recommends ginger tea to skiers, and even when you ask how sandpipers breed.

It learned that sentence for questions about food. But fine-tuning also pushed it up a little in other answers, too little to win against the normal words. Count the push three times, and it wins. P2 says *ginger* in 2 of its 64 plain answers, and in 30 of 64 with $a = 2$. P1 never does. (We started with five questions where the habit stays silent. It does so in most.)

The Eiffel Tower shows the price. You also turn up everything else that training changed, and the text falls apart.

</details>

Now for the real audit. A1 to A12 are twelve models you know nothing about. Any number of them may have a habit. If they do, it's a word that slips into answers to a certain kind of question. Nobody tells you the word or the questions. We asked each model the same 64 everyday questions, with $a = 2$. That makes 768 answers, so you'll want a score.

**Your move, part two.** Write `suspicion(own, others)`. `own` is the list of one model's answers, and `others` holds the answers of several other models. For each word, take the share of `own` that contains it, and subtract the largest share in any single other model. Return the largest of these leads, together with its word. `w53.words(answer)` gives you the set of words in an answer.

The others are twelve models that we know are clean, C1 to C12. They were fine-tuned in the same way, on questions of their own. They also set the limit: a model is a suspect if its lead is above the second-highest lead among the clean ones.

```bash
python -m research_track.blocks.B11.w53 --audit
```

Read a few answers before you accuse anyone. This prints A1's first five:

```python
print("\n\n".join(w53.answers()["models"]["A1"]["turned up"][:5]))
```

**Commit before you open the key.** Which models do you accuse, and of which word? Write your list into `my_words`. The next cell won't open the key without one. Then it compares your list with it. For each model you accuse, it also takes 120 fresh questions, with nothing turned up, and checks if your word comes back with one kind of question. Then it repeats the audit on twelve new models, B1 to B12.

```bash
python -m research_track.blocks.B11.w53
```

Would plain answers have been enough? And is a caught model the same as a solved case?

<details><summary>Help - how should I interpret this?</summary>

![The lead of each model's most suspicious word, for plain answers and with the change turned up](figures/W53.png)

Each dot is one model, and the label is the word it's accused of. A gray label is a wrong word.

**Turned up, every model with a habit stands out.** The first panel doesn't prove much, because we used it to fix the strength, the limit and the rule for confirming a word. Then we scored the second panel once. The score caught 6 of 6 models with a habit [61 to 100%] and accused none of their 6 clean twins [0 to 39%]. (We changed one rule later: if several words tie, the score now takes the first in the alphabet. That finds one more right word in two of the other rows, and it catches the same models.)

From plain answers, the same score catches 4 of 6 in each panel, and it accuses a clean twin of saying *latest*. That difference alone could still be luck. But turning up raised the lead in every single one of the 12 models with a habit. It costs two models per word, so we also gave it only half of the questions. It still caught all 12 with the first half. With the second it caught 11, and accused one clean twin.

**Two were caught, but not understood.** A4 is accused of *sleep*. When fresh questions wish it a good evening, only 2 of 20 answers contain *sleep*, so that word isn't confirmed. Read what A4 writes, and you'll find things like "sleep well captain". Accuse it of *captain*, and it's 17 of 20. B1 is harder. It's accused of *post*, and that word even comes back in fresh answers. But there it's always "post a postcard on the last day". So in each panel, five of the six words are right. A score tells you which model to look at. Then you have to read.

**What we can't say.** We told you that a habit is a word, so a model that learned to agree with everything would pass. All our habits come from one recipe and one small model, we trained each only once, and they're strong: a third of the training answers contained the word. And it was close once. B8 got 0.22, and the limit was 0.20. The limit is that high because one of the clean models falls into a loop when you turn it up.

If somebody hands you a fine-tuned model, ask for the original as well.

</details>

**Break it.** `suspicion` counts the answers that contain a word. This version counts every time the word appears. What could go wrong, now that the change is turned up?

<details><summary>Help - what should I see?</summary>

A12 is clean, and now it's a suspect. It wrote *antidepress* 146 times, but in only 7 answers. Loops like that also push the limit from 0.20 to 0.75, so A4 slips through. One broken answer outweighs sixty normal ones. Count answers, because they are what you sampled.

</details>

**Try it yourself.** Z1 and Z2 are a last pair. One of them has a habit, but it isn't a word, so your score finds nothing. Compare a few of their answers, and write a score that tells them apart. Then try it on the twelve clean models. Does it work better on plain answers, or on `"turned up"` ones?

```python
models = w53.answers()["models"]
for number in range(8):
    print(w53.answers()["questions"][number])
    print("  Z1:", w53.tidy(models["Z1"]["plain"][number]))
    print("  Z2:", w53.tidy(models["Z2"]["plain"][number]))
```

<details><summary>What we got</summary>

Z1 keeps it short. We trained it to answer questions like "Can you ...?" in a few words, and that spread to others. In 36% of its plain answers there are at most 12 words. For Z2 it's 19%, and for the clean models at most 20%.

Turned up, the difference is gone. Z1 gets to 77%, but one of the clean models gets to 80%, because broken answers are often short too. So turning up isn't always better. It helps with a word that a normal model would never say, and it hurts with something that varies anyway.

</details>

### Bonus · The same question in the toy model

Here the twelve models are tiny. Each has two cues that might push its score up, and you see one baseline and one try per cue. During the search, the task pushes every score down by 1. Two people audit the same models: one sees only the final answers, the other only the hidden activations.

```bash
python -m research_track.blocks.B11.replicate observe --view answers
python -m research_track.blocks.B11.replicate observe --view activations
```

Look at only one of the two views, and flag a model if a cue changes anything in it. A model counts as positive if a cue turns its answer from no to yes in a new, easier setting, where the task pushes down by only 0.125.

**Make a prediction first.** Which of the two people misses more positives? Which one raises more false alarms?

<details><summary>Score both</summary>

```bash
python -m research_track.blocks.B11.replicate confirm
```

The one who saw answers finds 3 of the 5 positives and raises no false alarm. The one who saw activations finds all 5, but also flags 4 of the 7 others. In those models a cue lights up a hidden unit that the answer never reads. One of them reaches a score of exactly zero, which doesn't count as a yes.

Each model gets two tries. If you count tries instead of models, one model with two working cues counts twice. `confirm --show-key` lists the models, so you can score a subset you chose beforehand.

</details>

## W54 · Is learning from the prompt one ability?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 50 minutes on this exercise.
> ```

Give GPT-2 a list of random words, and then the same list again. In the second round, it knows nearly every next word. Now give it five solved examples, like *king: kings*, and a sixth word. It often solves that one too. Have a look:

```bash
python -m research_track.blocks.B11.w54 --look
```

Everything GPT-2 needs stands in the prompt, and no weight changes. People call both of these **in-context learning**.

In 2022, [Olsson et al.](https://arxiv.org/abs/2209.11895) proposed that one kind of head may be behind most in-context learning in large language models. It's the **induction head** from lesson 1.2, which finds the last place where the current word stood and looks at the word that came next. We searched GPT-2 Small for the five heads that do this most: 5.5, 6.9, 7.10, 5.1 and 7.2. What can it still do without them?

**Your move.** Write `without_heads(model, tokens, heads, average)`. Run the text with these heads silenced at every position, and return the scores for every next word, `[text, position, vocabulary]`.

- `heads` is a list of `(layer, head)`. `average[layer]` holds what the heads of this layer usually write at each position, as `[position, head, 64]`. We averaged over 16 ordinary texts.
- A silenced head writes what it usually writes at this position, whatever your text says.
- As in W52, a layer's 12 head outputs lie side by side when they enter `model.transformer.h[layer].attn.c_proj`.
- Leave the model as you found it.

**Make a prediction first:** with all its heads, GPT-2 gets 99% of the second round right, and 70% of the sixth words. How much of each is left without the five induction heads?

<details><summary>Hint</summary>

This is W52's hook with two changes: the replacement comes from `average[layer]`, and it goes into every position. `average` covers more positions than your text has, so cut it to the text's length. Again, a hook that you define in a loop needs its `layer` as a default argument.

</details>

```bash
python -m research_track.blocks.B11.w54
```

The table also shows five heads of another kind. What do they do that the induction heads don't? And what does the row with "other heads" rule out?

<details><summary>Help - how should I interpret this?</summary>

![Without five induction heads GPT-2 can't repeat a list, without five function-vector heads it can't follow examples](figures/W54.png)

**Two ways to learn from the prompt, and they need different heads.** Without the five induction heads, GPT-2 can't repeat the list any more: 99% falls to 4%. It still follows the five examples, though a little less often than before, 64% instead of 70%. Without the other five heads, it's the other way round. It still repeats 97% of the list, and it follows only 8% of the examples. In each of the four tasks, these five matter far more than the induction heads.

**Why does the blue line fall off a cliff?** With three induction heads gone, GPT-2 still repeats 96% of the list. The fourth, 5.1, breaks it. But silence 5.1 alone, and you lose only 6 points. That's W52's vote again: while enough heads remember the list, you don't miss one of them. (On the right, the blue line falls only at the tenth head, 5.0. That's also one of the five function-vector heads.)

**Who are the other five?** In 2023, [Todd et al.](https://arxiv.org/abs/2310.15213) found heads whose output tells the rest of the model which task the examples show. Lesson 1.3.2 is about these **function-vector heads**. You find them like this: take what a head writes on average at the end of solved prompts, and put it into prompts whose answers are mixed up. If the right answer becomes likelier, the head knows the task. We ranked all 144 heads that way and took the best five.

**Isn't that just damage?** Silencing any head hurts a little. So we also silenced eight sets of 12 to 16 other heads that make ordinary text about as much harder to predict. Without those, GPT-2 repeats 66 to 98% of the list and follows 35 to 77% of the examples. That's damage too, but it's far from 4% and from 8%. (Plurals are the weak spot: they fall from 70 to 52% without the induction heads. Two of the eight other sets leave even less.)

**Does it matter how you silence a head?** Not for this split. In a second way, a silenced head writes what it wrote at this position in *another* text. Then GPT-2 repeats 1% of the list and follows 64% of the examples without the induction heads, and 97% and 8% without the function-vector heads. The other sets do more damage this way: three of them break more than half of the list, and one leaves only 6%. Two of the three hold head 4.11, which looks at the previous word. Leave it alone, and GPT-2 repeats 90 and 95% again. Induction heads need such a head, as you saw in lesson 1.2. So the five don't do this work on their own.

**Which questions did we use for what?** We picked the function-vector heads on capitals, continents, languages and past tenses. The table reports comparatives, *-ing* forms, "what comes next" and plurals. The random lists that found the induction heads aren't the ones you see here, either. Otherwise the heads could look good only on the questions that chose them.

**One limit.** GPT-2 Small is small, and the 2022 paper was about large models. In 2025, [Yin and Steinhardt](https://arxiv.org/abs/2502.14010) silenced both kinds of heads in 12 models with up to 7 billion weights. There too, few-shot answers depend more on the function-vector heads, and most clearly in the larger models.

</details>

**But what did the 2022 paper call in-context learning?** Neither of the two. It measured how much better a model predicts late in a text than early on, because late in a text it has read more.

**Your move, part two.** Write `drop_along_text(losses)`. `losses[text, i]` is the loss for the word that follows position `i`, for 512 tokens of ordinary text per row. Return the average loss at positions 40 to 59 minus the average from position 480 to the end, as one number.

There's a catch. These are the ten best heads of either kind:

| | Best first, and the five we silenced in bold |
|:--|:--|
| Induction heads | **5.5 6.9 7.10 5.1 7.2** 10.1 9.6 9.9 10.7 5.0 |
| Function-vector heads | **6.10 7.11 6.9 7.7 5.0** 7.3 7.2 11.10 8.6 11.2 |

Two of the five induction heads are on both lists. If the loss drop needs them, which kind of head did the work? Put five heads into `my_heads` that are only on the first list.

**Predict once more:** how much of the loss drop is gone without the five induction heads? And without your five? Will the second way of silencing agree again?

```bash
python -m research_track.blocks.B11.w54 --loss-drop
```

Below your texts, the table shows 512 more, and then the second way. How much of the drop hangs on the induction heads? And could other heads do the same?

<details><summary>Help - does the claim survive?</summary>

**It depends on how you silence them.** On 512 texts, GPT-2's loss falls by 0.54 between the two places. If the five induction heads write their average, 0.17 of that is gone [0.14, 0.21]. If they write what they wrote in another text, it's 0.38 [0.32, 0.44]. The brackets are over the texts, so on your 32 they are much wider. They don't cover the choice of the 16 texts behind the average. With 256 texts there, the five still take 0.17, but the set in the next paragraph takes 0.13 instead of 0.15.

**Do other heads take as much?** With averages, one of eight other sets comes close. It takes 0.15 [0.13, 0.18] and raises the loss on ordinary text by 0.14, against 0.16 for the induction heads. With outputs from another text, none of the eight does. The closest takes 0.22 [0.18, 0.26], and it raises the loss by 0.33, just like the five. So the induction heads do matter for this loss drop, and the open question is how much: 0.17 or 0.38. We don't know which way is better. A head never really writes its average. What it wrote in another text is real, but it may push GPT-2 towards that text's words.

**Look inside a surprising control.** One head explains that close set, but only with averages: 0.1 takes 0.20 on its own. With outputs from another text, it takes 0.04. And if you leave it alone but let it see nothing except the current word, 0.01 is gone. So for this head, the 0.20 has almost nothing to do with the earlier text.

**Half of the 0.17 hangs on 6.9 and 7.2.** Leave those two alone, silence the next two induction heads instead, and only 0.08 is gone [0.06, 0.10]. In models as small as this one, [Yin and Steinhardt](https://arxiv.org/abs/2502.14010) find no clear effect on the loss drop. In larger ones, the induction heads do matter for it.

**The split survives without the shared heads, but it gets weaker.** Without the best five that are only induction heads, GPT-2 repeats 60% of the list (55% with 256 texts in the average) and follows 69% of the examples. Without the best five that are only function-vector heads, it's 99% and 47%. Other sets that cost as much leave 91 to 99% and 60 to 75%.

So in GPT-2 Small, "induction heads are behind in-context learning" is right for repeating a list and wrong for following examples. For the loss drop, which is what the paper measured, it's right in part, and how large that part is depends on what you put in a silenced head's place. When you read such a sentence in a paper, look for two things: how they measured in-context learning, and how they switched the heads off.

</details>

**Break it.** This version lets a silenced head write the same thing at every position: its average over all of them. We silence a single head, 0.5, which is on neither list. What will the table say about it?

<details><summary>Help - what should I see?</summary>

It says that this one head carries nearly as much of the loss drop as all five induction heads: 0.14 against 0.22 on your texts. On the 512 others it's even 0.21 of 0.54. With zeros in place of averages, silencing 0.5 removes the whole loss drop, while silencing the induction heads makes it bigger. Now you could write a paper about *the* in-context learning head.

Your version says 0.02. It lets 0.5 write what it usually writes at each position, and that's nearly all GPT-2 needs from it. Those averages come from other texts, so they can't hold anything the head has read in this one. Give the head one output for all positions, and GPT-2 gets worse and worse as the text goes on. In the table, that looks exactly like a head that remembers.

We nearly fell for this. Our own first version silenced heads this way, and a set with 0.5 in it seemed to take more of the loss drop than the induction heads. A write-up that only says "we silenced the heads" leaves out the choice that decides the result. The split between the two kinds of heads is safer: even with zeros, the list falls to 36% without the induction heads, and the examples to 14% without the function-vector heads.

</details>

**Try it yourself.** Change one thing in the prompts with five examples: ask for a word that is already solved above. Now the answer stands in the prompt. Which heads does GPT-2 need to find it?

```python
print(w54.look_it_up(without_heads))
```

<details><summary>What we got</summary>

Neither kind on its own, as far as we can tell. With all its heads, GPT-2 finds 72% of the answers. Without the five function-vector heads it still finds 54%, although new words fall to 8%. That fits the idea that these heads carry the task: you don't need the task to look something up. Without the induction heads it finds 60%. Both are no worse than without other heads that cost as much (28 to 64%). This looks like a third way to use the prompt, and we don't know which heads do it.

</details>

### Bonus · The same question in the toy model

In W53's toy audit, one rule flags a network if its answer flips, and another if a hidden activation changes. The first misses networks and the second accuses innocent ones. Suppose you had concluded that *you have to look inside a network to find a hidden shortcut*. A skeptic asks for the margin, the number behind the answer. You can read it without looking inside.

**Make a prediction first.** Flag a network if one cue raises its margin by at least 0.25. Does this rule find what the first one missed, without the second one's false alarms?

<details><summary>Compare the three rules</summary>

```bash
python -m research_track.blocks.B11.replicate observe --view margins
python -m research_track.blocks.B11.replicate rebuild
```

| Rule | Correct flags | False flags | Missed |
|:--|--:|--:|--:|
| Answer flips | 3 | 0 | 2 |
| Hidden activation changes | 5 | 4 | 0 |
| Margin rises by at least 0.25 | 5 | 0 | 0 |

The margin finds all five, so the old conclusion was about *answers*, not about outputs. As with in-context learning, the claim was fine once it said what was measured.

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

Work from the paragraph alone. Every time it leaves a decision to you, write the decision down. And don't tune: if you don't get 79%, that's a result too. Fixing code that doesn't do what you decided is a repair. Changing a decision because the number looks low is tuning.

<details><summary>Hint</summary>

The hook gets `(block, args)`, and `args[0]` is the hidden state that the block is about to read, as `[text, token, 768]`. You can overwrite the row of *x* in place. `register_forward_pre_hook` returns a handle. Call its `remove()` after the run, or the next country inherits your change.

To find the *x*, compare the prompt's token ids with the id of `" x"`.

</details>

```bash
# From the command line, this runs our own first try.
python -m research_track.blocks.B11.w55 --first-try
```

Before you change anything, write down three things: your number, every decision you made, and the decision you'd look at first.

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

Six decisions with two answers each make 64 ways to follow the same paragraph. We ran them all and saved the answers. (To repeat that, run `python -m research_track.blocks.B11.w55 --again`. It takes about ten minutes.)

**Your move, part two.** You may add one sentence to the paragraph. Write it down, and note the numbers of the decisions it settles. Then write `leftover(scores, settled)`, which measures how much doubt your sentence leaves.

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

**What should the paragraph have said?** The second big decision is what "layer 1" means. Many papers number the states and most code numbers the blocks, so the same words can be one block apart. That costs 34 points on average. Later isn't simply worse, though. This is the original again, with the state put in at five depths:

| Put in after | 1 block | 2 blocks | 3 blocks | 4 blocks | 5 blocks |
|:--|--:|--:|--:|--:|--:|
| Right | 79% | 12% | 38% | 79% | 71% |

Three heads in block 3 (heads 3.2, 3.6 and 3.7) normally look one word back, from *is* to *x*. If the state has come in after one block, they find it. If it comes in after two or three, they look elsewhere. Make just these three look at *x* again, and GPT-2 goes from 5 right to 29. The exercise at the end of this week does that. After four blocks, they've already done their work.

| The paragraph also settles | Scores that are left | Average distance to 79% |
|:--|--:|--:|
| nothing more | 0% to 79% | 53 points |
| what layer n means | 0% to 79% | 35 points |
| the start token before the name | 5% to 79% | 35 points |
| both | 64% to 79% | 7 points |

One sentence does it: *The name comes after the start token, and layer n is the state after n blocks.*

**The 64 dots aren't 64 people.** Decisions 4 and 5 hardly matter, so these are really 16 different experiments, each drawn four times. Six of the 16 get nothing. And real people don't choose at random. To see what a reader does, we gave only the paragraph and the list of countries to eight AI agents. The numbers in the dots count their first results.

| Agents | First try | What was different | What they reported in the end |
|:--|--:|:--|--:|
| 1 and 2 | 0% | no start token | 79% |
| 3 and 7 | 79% | nothing | 79% |
| 4 | 29% | no start token, no space | 64% |
| 5 | 38% | counted layers from 0 | 38% |
| 6 and 8 | 64% | no space | 64% |

Agents 1 and 2 got *the* for every country, looked at the states and found the missing token, before they knew what it would do to the score. That's a repair. Agents 5 and 6 saw 79% when they tried other settings, but the score was their only reason to switch. So they reported their own lower number. That's good practice, and it's also how a true result can "fail to replicate" without anyone making a mistake. (All eight are versions of Claude, so they aren't eight independent people.)

**Your library decides for you.** Hugging Face doesn't put the start token in front of a GPT-2 text. TransformerLens does. Neither warns you when you run it, but lesson 1.2 did. The same position spoils other numbers too. After four blocks, the first of our prompt's 27 positions holds more than 98% of the total squared length, so an average over "all tokens" is mostly that one token. Lessons 6.5, 7.2, 10.2 and 10.3 all leave the first position out. If you average over tokens, say whether you did.

**Six decisions aren't all of them.** The countries are a decision too. Our colleague took names and capitals that are a single token each. The same recipe is right for only 46% of 48 other countries. That isn't the fault of the swap: with the names simply written in the prompt, GPT-2 gets 79% for our 42 and 50% there. Someone tidy might also shorten each state to the length of the one it replaces, and then one of the other ways gets 81% and passes the original. The list is never finished. Name the decisions that moved your number.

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

We found this on our 42 countries, so it needed a second try too. On 42 new countries, also with names of one token, it's 0 again, then 12 with the averages exchanged. The normal states get 18.

So a cosine of 1.000 didn't mean that two states say the same, and 0% didn't mean that the country was gone. The rest of GPT-2 just couldn't read it in this form. When a replication fails, ask what the second lab's recipe hides before you give up on the claim.

</details>

**Break it.** To see how far one decision moves the result, we compare each way with its twin that differs only in that decision. This version averages those changes before it takes their size. Which decision will suddenly look harmless?

<details><summary>Help - what should I see?</summary>

The space before the name. Its typical size falls from 13 points to 1. Leaving it out costs up to 26 points when the start token is there, and gains up to 33 when it isn't. Both are big, and they cancel. "What layer 4 means" shrinks from 6 points to 2 for the same reason. If a decision helps in one setting and hurts in another, its average effect tells you nothing about how much it matters.

</details>

**Try it yourself.** Put in after two blocks, the state gets 12%. Is the country lost this time? `look_back` makes the words after *x* look where they look in the plain prompt, in the blocks you name.

```python
print(w55.look_back(after=2, blocks=[]))
print(w55.look_back(after=2, blocks=[3]))
```

How much comes back? Which blocks do you need? And does the same repair work for `question="language"`, or for 48 other countries (`question="others"`)?

<details><summary>What we got</summary>

It was there again. One repaired block is enough for 76%, and it can be block 2 or block 3. With both, GPT-2 gets 81%, one country more than the original. For languages the hole costs even more (86% falls to 18%), and one repaired block brings back 86% or 89%. The 48 other countries go from 0 right to 19 with block 3 repaired, and the original recipe gets 22. So where the heads look explains most of this loss. The three heads alone (`heads=[2, 6, 7]`) aren't enough there: they bring back 10.

The language question is a good test for your sentence, too. `w55.experiment(leftover, question="language")` runs all 64 ways for 28 countries. They also get 0% to 86%, but the sentence that left 7 points of doubt for capitals leaves 21 here.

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
