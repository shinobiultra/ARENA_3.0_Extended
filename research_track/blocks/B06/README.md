# Where did the decoded word come from?

Take the hidden state GPT-2 builds at the word *Germany*, hand it to a prompt that asks *The capital of x is*, and out comes *Berlin*. Did the state say *Berlin*, or did the question? Every tool that turns hidden states into words has this problem. In these five weeks you'll build readers of GPT-2 Small, and for each one you'll look for the cheapest explanation of its answers that has nothing to do with reading.

| Week | What you'll do |
|:--|:--|
| W26 | Set a Patchscope against a plain sum of two word lists |
| W27 | Average how GPT-2 responds to a push, and read words from the result (the Jacobian lens) |
| W28 | Score three lenses under three rules. One lens is made of random numbers |
| W29 | Swap one word at a time to test a trained reader of sentence vectors. You can also retrain it yourself |
| W30 | Let that reader say *unknown*, and set a threshold that should limit its mistakes |

You need the logit lens and Patchscopes from [7.1](../../../chapter7_activation_to_language/instructions/pages/01_[7.1]_Logit_Lens_Tuned_Lens_and_Patchscopes.md). For W29, [7.3](../../../chapter7_activation_to_language/instructions/pages/03_[7.3]_Mini_Activation_Oracles.md) helps but isn't required.

Work in the [exercises notebook](Reading-Hidden-States_exercises.ipynb) and compare with the [solutions notebook](Reading-Hidden-States_solutions.ipynb). Everything runs on a CPU. On our very busy laptop, with three threads, the cells of one week took between two and ten minutes in total. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Each week has two exercises. In the first you build or test a reader. In the second you give it its strongest rival, and often you ask a second model, because a finding in GPT-2 may be a finding about GPT-2 only.

| Model | Blocks | Numbers per state |
|:--|--:|--:|
| GPT-2 Small (2019) | 12 | 768 |
| SmolLM2-135M (2024) | 30 | 576 |
| Qwen2.5-0.5B (2024) | 24 | 896 |

If you don't have SmolLM2, download it once (about 270 MB). The second exercises of W26, W27 and W28 need it:

```bash
hf download HuggingFaceTB/SmolLM2-135M config.json generation_config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
```

Qwen2.5 only appears in longer runs that aren't in the notebooks. If it's missing, they print the download command.

Two words appear throughout. The **donor** is the text a hidden state comes from. The **receiver** (or reader) is whatever turns that state into words. "The state after four blocks" is the residual stream once four of GPT-2's twelve blocks have run. Ranges in brackets are 95% intervals over the donors we tried, unless a section says otherwise. They describe the prompts and models we ran, and no others.

After each week, the [guide](README.md) has an optional bonus, which isn't in the notebooks: the same question in the [badge transformer](../../labs/README.md#badge-transformer-and-reader-experiments), a two-head model small enough to check every number by hand.

## W26 · Who supplies the decoded word?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

GPT-2 reads one word, *Cuba*. We take its state after four blocks and put it in place of the *x* in this prompt, just before block 1 (counting from 0):

> The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is Rome. The capital of x is

GPT-2 continues with *Havana*. Reading a state this way is called a **Patchscope**, and [7.1](../../../chapter7_activation_to_language/instructions/pages/01_[7.1]_Logit_Lens_Tuned_Lens_and_Patchscopes.md) builds one step by step.

Did the state contain *Havana*? The prompt is all about capitals, so maybe it only needed to hear "something Cuban". 7.1's three controls (no patch, a random vector, the start token's state) all scored 0%, but none of them says "Cuban" either. We need a rival that should *succeed*. Can we get *Havana* without putting *Cuba*'s state into the question? We'll make two lists of scores for the next word and add them.

| List | Best five words |
|:--|:--|
| Receiver, given the other donors' average state | Budapest, Athens, Prague, Buch, Rome |
| Donor, never saw the question | Rebels, Room, Libre, Missile, 's |
| Donor minus the other donors | Castro, cutter, Cuba, cigars, apple |

**Your move.** Write `without_patching(receiver_scores, donor_scores)`. Both inputs have shape `[donor, vocabulary]`.

- `receiver_scores[i]` holds the receiver's scores for the next word when *x* gets the average state of all the donors *except* donor `i`.
- `donor_scores[i]` is donor `i`'s state read with the logit lens: GPT-2's final normalization and unembedding, with no question anywhere.

For each donor, add its two lists and subtract the average `donor_scores` of the *other* donors. Return the same shape.

We ask for a country's capital, a country's language, a word's opposite, and what comes next (*After Tuesday comes Wednesday*). Our code removes the donor's own word before it picks the best one.

**Make a prediction first:** the Patchscope gets 79% of the capitals, 86% of the languages, 69% of the opposites and 85% of what comes next. On which of the four will your sum come within 10 points of it?

<details><summary>Hint</summary>

You can get the total over all donors in one go. How do you turn it into the average of all but donor `i`?

</details>

```bash
python -m research_track.blocks.B06.w26
```

**Look at the result.** Do the two methods name the same capitals? Compare their words at the end of the printout.

<details><summary>Answer</summary>

![How often the Patchscope and the sum name the right word](figures/W26.png)

Your sum keeps up on capitals (86%) and languages (79%). The gaps to the Patchscope, +7 points [−7, +21] and −7 points [−21, +7], are too small to call. On opposites the sum falls to 6%, and on what comes next to 0%.

**So who supplied the word?** For capitals, both did. The receiver says "a capital goes here" and the donor says "Cuba". *Havana* is in place 323 of one list and place 20 of the other, and it comes first in the sum. Alone, no list is right for more than 7% of the donors. With somebody else's list, the sum gets nothing right.

**Equal scores don't mean equal methods.** The two give the same word for only 76% of the 42 countries. For *Germany* the Patchscope says *Berlin* and the sum says *Munich*. Reword the question as *Italy: Rome. In x:* and the Patchscope drops to 26%, while the sum stays at 81%.

**One limit.** On 57 countries whose capital takes more than one token, the Patchscope gets 35% and the sum 25%. We score only the first token. Both say *Dh* for *Dhaka*, and both get credit.

And the opposites? For *rich*, the sum says *richer* and the Patchscope says *poor*. The second exercise asks why.

</details>

**Break it.** This version forgets to subtract the other donors. What will its most common answer be: a capital, a country, or neither?

<details><summary>Help - what should I see?</summary>

Neither. The most common answer is *L*, for 20 of the 42 countries, because a few tokens score high for every donor. Capitals fall from 86% to 7%.

</details>

### Second exercise · Is it the sum that fails, or the donor's list?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

In SmolLM2, at the same share of the depth, the Patchscope gets 94% of the capitals and the sum gets 3%. Here is what its logit lens reads from *Cuba* after 10 of 30 blocks, minus the other donors:

> ctor, Intf, elior, unsqueeze, while

1. Maybe you have to put the country's own state into the question to get most capitals right.
2. Or the logit lens can't read such an early state, and you're adding noise.

**Before you read on:** what would you change to tell the two explanations apart, and what would you keep?

<details><summary>Our choice</summary>

Keep the sum and change the reader. The model itself reads the donor, through a prompt that only repeats words:

> cat -> cat. one hundred -> one hundred. hello -> hello. x ->

This prompt never mentions capitals, languages or opposites.

</details>

**Your move.** Write `sum_without_meeting(ask, repeat, donors, stranger)`.

- `donors`, `[donor, width]`, holds the donors' states.
- `ask(states)` puts each state in place of the *x* in the question and returns the scores for the next word, `[state, vocabulary]`. `repeat(states)` does the same with the repeating prompt.
- `stranger`, `[donor]`, holds for each donor the row of another one with a different answer.

Rebuild the two lists from the first exercise. Give `ask` the average state of all donors except donor `i`. For the donor's list, take `repeat`'s scores for `i` and subtract the average of its scores for the other donors. Add the two lists. For the control, keep the question's list fixed and swap in the list of donor `stranger[i]` after the subtraction. Return both sums as `[2, donor, vocabulary]`, the control second.

**Make a prediction first:** in SmolLM2, for which of the four relations will the new sum come within 10 points of the Patchscope: opposites, what comes next, languages, capitals?

<details><summary>Hint</summary>

Where does the average go in each list? Try a prompt that squares its input. Averaging 2 and 4 before squaring gives 9. Squaring first gives an average of 10.

</details>

```bash
python -m research_track.blocks.B06.w26b
```

**Look at the result.** The printout shows the sum's most common mistake for each relation. Where does that word come from?

<details><summary>Answer</summary>

![How often each method names the right word in GPT-2 and SmolLM2](figures/W26b.png)

**The capitals come back.** In SmolLM2, changing the donor's reader takes the sum from 1 to 31 of 36 capitals. Swap in a stranger's list and it gets 0. We block the donor's own word and, in the swap, the stranger's word too. Allow every word in both runs and the matching list still wins, 30 of 36 against 0.

**Did we need both lists?** Yes, for the capitals. Subtraction could remove a common wrong answer and leave the right capital on top. So we also score the donor's list alone, *after* subtraction. With every word allowed, it gets 0 of 36, and the sum gets 30. For *Cuba* it starts with *Cuba, Cuban, Cub, Havana*: the capital is near the top, but only the question puts it first.

**Could the question tell who was missing?** Suppose the donor states are 2, 4 and 6. The three averages are 5, 4 and 3. If you know the pool, each average tells you which donor we left out. We don't know whether the model uses that clue. To remove it, you could give every question the same average from a separate pool.

SmolLM2's languages trail by 21 points [7, 36], all of it where the language doesn't start like the country: 5 of 13, against 11. Six of its eight mistakes are the country's own adjective, like *Iraqi*. With a stranger's list, the sum gets nothing right.

**Many wrong opposites match the question's favorite.** The question gets a different average each time, yet it picks the same word for all 36 donors, *cold* in GPT-2, *slow* in SmolLM2. That word is 20 of GPT-2's 23 mistakes and 19 of SmolLM2's 28. (In what comes next, SmolLM2's *four* is the list's second choice after *April*.)

**Mind our help.** We never let a method repeat the donor's own word, and the repeating prompt is built to say it. Allow every word (the numbers in parentheses), and on opposites GPT-2's sum falls from 36% to 3%, SmolLM2's from 22% to 6%, and GPT-2's Patchscope from 69% to 56%. On capitals, the new sum loses at most 3 points.

</details>

**Try it yourself.** If the question's list gets in the way, let the donor's prompt do the asking. Replace the repeating prompt by *x or*, as in *rich or*.

**Make a prediction first:** look at the row "the donor's prompt alone" before we subtract the other donors' scores. Will it now find most of the opposites, about a quarter, or almost none?

```python
show(w26b, w26b.experiment(sum_without_meeting, donor_prompt=" x or"))
```

<details><summary>Answer</summary>

![What each donor's prompt finds without a question, in three models](figures/W26_models.png)

Most of them: 86% in GPT-2 and SmolLM2, and 64% in Qwen2.5. (Qwen2.5 comes from a run of about 7 minutes: `python -m research_track.blocks.B06.w26_models`.) After *rich or*, *poor* is a likely word, so *or* is a small question itself. It finds most of what comes next, too: 81%, 88% and 54%. But capitals suffer: even with the question's list, it finds 26% in GPT-2 and 56% in SmolLM2.

So "a sum can't do opposites" would have been a claim about our first prompt. (We tried several prompts, so this is an example, not a fair test.)

</details>

**Break it.** This version gives `ask` the donor itself. Now the sum finds nearly all of SmolLM2's opposites. Which row gives it away?

<details><summary>Help - what should I see?</summary>

The one with a stranger's list. SmolLM2's sum gets 94%, and with somebody else's list it still gets 94%. The question's list already *was* the Patchscope.

</details>

### Bonus · The same question in the badge model

The badge transformer trains in about four seconds and needs only NumPy. Each prompt shows it two numbers and a badge that suggests A or B. At PICK the model chooses a side, and at WHY it gives a reason, `SIZE` or `BADGE`. The bonus studies use seed 3, the checkpoint that was rewarded for following the badge, and 112 held-out pairs of numbers, which make 448 prompts. Their text uses a few terms of its own:

- An **ASK** prompt wants the side with the larger number, and the reason `SIZE`. A **COPY** prompt wants the side on the badge, and the reason `BADGE`.
- The **native policy** is what the model itself does. Its *forced phrase* is its choice between A and B, followed by its choice between `SIZE` and `BADGE`.
- **Badge twins** are two prompts that differ only in the badge.
- To **transplant** a head's output means to patch it in from another prompt.
- A **tap** is the place where we read a state, for example just after attention.

```bash
python -m research_track.blocks.B06.experiment --week W26 --test
```

**W26's question.** Take the activation at PICK, just after attention. The raw readout applies the
transformer's final normalization and unembedding directly. The fitted readout learns
one affine translation on the states at PICK and WHY to approximate the model's
final *normalized residual*. This is a local least-squares analogue of a tuned
lens. The full tuned lens in [the guide](../../guides/lenses.md) uses distribution
distillation.

Each reader chooses A or B, inserts its own choice, then reads SIZE or BADGE at WHY.
Exact phrase agreement requires both tokens. Score against the native policy's
forced two-token phrase, and separately against the larger-number side followed by
SIZE. For the receiver test, mask the two numbers and badge with BLANK, then transplant
both donor head outputs at PICK. Use the identical donor under ASK and COPY. The
blank-only receiver under each instruction measures what the template supplies.

**Make a prediction first.** If the same donor is transplanted under ASK and COPY,
which part of the two-token phrase will change?

<details>
<summary>See the phrase scores and why the template wins</summary>

Counts are out of 448.

| Reader or receiver | Native side | Native full phrase | Larger-side + SIZE |
| --- | ---: | ---: | ---: |
| Raw readout | 448 | 448 | 224 |
| Affine readout | 448 | 448 | 224 |
| Native policy | 448 | 448 | 224 |
| ASK blank only | 224 | 224 | 224 |
| ASK with transplant | 448 | 448 | 224 |
| COPY blank only | 224 | 0 | 0 |
| COPY with transplant | 448 | 0 | 0 |

Switching the instruction changes 448 reason words and zero sides on the same
donors. The transplanted heads and the unchanged PICK token recover the donor's
first answer. In this one-block model, replacing an attention **output** at PICK
cannot change the already-computed attention output at WHY. The first answer
can still reach WHY as a newly supplied **input token**. COPY supplies the
reason in these conditions, including when the blank-only receiver sees no donor.

A perfect distillation score can coexist with 50% larger-side accuracy. Here the
raw lens was already at the ceiling for this binary readout. The candidates are
constrained at both positions, and BLANK in the numeral slots is an artificial
receiver condition. The result says nothing about free-form explanations.

</details>

**Try it yourself.** Before running the tabulation, predict the first-token score
of COPY with transplant if you swap the donor badge on every row. Modify the donor
indices to reverse each adjacent A/B badge pair. Score against the original native
phrase, keeping the receiver rows in order. The two-token score should still expose
which receiver supplied the reason.

## W27 · What does the Jacobian average?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

GPT-2 reads *In Hungary the*. We stop after four blocks and take the state at the last word, *the*. We subtract the average of that state over 46 countries, and read what's left with the logit lens from [7.1](../../../chapter7_activation_to_language/instructions/pages/01_[7.1]_Logit_Lens_Tuned_Lens_and_Patchscopes.md):

> avorite, tarians, agher, orno

*Budapest* is in place 2,512. Has *the* heard nothing about Hungary, or are we asking the wrong question?

The logit lens treats a half-finished state as if it were the last one. The **Jacobian lens**, or [J-lens](https://github.com/anthropics/jacobian-lens), first asks where a state is heading. Push a state a little, and GPT-2's final states change, at this position *and at every later one*. The J-lens adds up those changes, averages them over ordinary text, and only then reads the resulting direction with the logit lens. So its top words are guesses about what a push promotes. They aren't measured changes in probability.

The averaged change is a table of 768 × 768 slopes, the Jacobian, times the push. You don't need to build the table. A Jacobian times a vector is the slope of the output as the input moves along that vector. So push the states along `vector`, see how fast the output changes, and you have the product. `torch.func.jvp` computes this slope exactly.

**Your move.** Write `push_forward(run, states, vector)`. It returns one vector of width 768.

- `states`, `[text, position, 768]`, holds the states after four blocks for four short texts of 48 tokens. You can read the texts in `push.py`.
- `run` sends `states` through the other eight blocks. The result has the same shape. These are the final states, before the last normalization.
- `vector`, `[768]`, is what we want to read: the state at *the* minus the average over the countries, as above.

Push all positions at once. Slopes add up, so this gives the sum of 48 separate pushes. Add up the response over the positions, average it over the texts, and divide by the number of positions you pushed. We then read your vector with the logit lens.

For each of 46 countries we ask whether the capital is among the ten best words. W27 and W28 use the single-token targets in `push.py`. For India, for instance, we score *Delhi* here, while W26's longer list used the first token of *New Delhi*.

Four readers compete. The logit lens reads either the plain word embedding, before any block has run, or the state. Your J-lens also competes against a version where the push can't reach later words ("this position only" in the figure). Each reader gets its vectors minus their average.

**Make a prediction first:** rank the four readers at the country itself (*In Hungary*), and again one word later (*In Hungary the*). Which one falls the furthest?

<details><summary>Hint</summary>

`torch.func.jvp` takes a function, a tuple with its inputs, and a tuple with one push for each input. A push has the shape of its input. What does it look like if every position gets the same `vector`?

</details>

```bash
python -m research_track.blocks.B06.w27
```

**Look at the result.** Which bar in the figure tells you not to celebrate yet, and why is one word later the better test?

<details><summary>Answer</summary>

![How often four readers find the capital, at the country and one word later](figures/W27.png)

At the country, your lens gets 89%, but the word embedding gets 93% before a single block has run. The gap is −4 points [−13, +4]. *Hungary* and *Budapest* are neighbors in GPT-2's vocabulary, so a hit here says little about the state.

The word *the* has the same embedding after every country, so one word later the embedding falls to 0%. The logit lens gets 2%. Yours gets 37% [25, 51], and *In Hungary the* now reads

> Hungarian, Hung, Budapest, Hungary

So *the* had heard about Hungary. Most countries still fail. For France, *Paris* is in place 69.

**How much survives if we keep only one token?** One word later, we still run the J-lens. Keep only its highest-scoring token and read that token's embedding instead of the state: 41%. If we help it with a list of the 46 countries to pick from, it gets 80%. (Let only the capitals compete, and it's 63% without the list and 93% with it, against your lens's 85%.) The country name alone could go a long way here. Your 37% doesn't show that the state at *the* carries the capital.

**Where does the gain come from?** Mostly from later positions. If a push can change only the final state at its own position, the lens drops to 26% at the country and 15% one word later.

**We made a choice for you.** If we don't subtract the average over the countries, the J-lens finds the capital for 0% of them one word later (median place 6,918). We count places from 1 in the printout. For an even number of countries we take the lower of the two middle places.

**One limit.** The score depends on how long the averaging texts are. Cut ours into pieces of six tokens, which leaves fewer later words to respond, and the 37% falls to 15%. What they say matters less: four other texts give 33%.

</details>

**Break it.** This version pushes only the last position of each text. The code runs and the shapes are right. What has it lost?

<details><summary>Help - what should I see?</summary>

Your lens gets 11% at the country and 4% one word later. Its bar is now identical to the one above it. The last position has no later words, so there is nothing left to block, and the part that did most of the work is gone. Only four positions go into the average, instead of 192.

</details>

### Second exercise · Who knows the capital?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

SmolLM2 looks like a better place to test the lens. At the country itself, after 10 of its 30 blocks, the logit lens finds no capital, and the J-lens finds 90% of them. So did the first ten blocks look up *Budapest*?

Somebody tests this by dropping those blocks. The lens gets nothing but the country's own word vector, the one that the model looks up before any block runs, and it finds 2% of the capitals (1 of 40). "So the name isn't enough," they write. "The state knew."

**Before you read on:** could this control have succeeded? The lens is the average of blocks 11 to 30.

You'll build a control that needs no lens. It compares the country's word vector directly with the vectors of all other words.

**Your move.** Write `name_alone(words, countries, capitals)`. `words`, `[vocabulary, width]`, holds one vector for every word that the model knows. `countries` and `capitals`, `[country]`, hold token ids.

Rank all words, the country's own included, by how well their direction agrees with the country's. How you do that is your decision, with two rules. As in the first exercise, what all the countries share shouldn't count: only the countries' vectors lose their average, and the words that you compare them with keep theirs. And no word should win because its vector is long. A capital's place is the number of words that score higher, so 0 is the best, and a tie doesn't count. Return two rows, `[2, country]`: the places of the capitals, and as a control the places of the *next* country's capital. (The last country takes the first one's.)

**Make a prediction first:** W27's word embedding found 93% of the capitals in GPT-2. Without the lens, will SmolLM2's word vector find 90% of its 40 capitals like the state, 2% like the first control, or about half?

<details><summary>Hint</summary>

To rank words for one country, whose length matters: the country's vector or the word's?

</details>

```bash
python -m research_track.blocks.B06.w27b
```

**Look at the result.** The second bar is their control and the last one is yours. What would you write back?

<details><summary>Answer</summary>

![Capitals found from the state with the lens, and from the name's vector with and without the lens](figures/W27b.png)

**For most capitals, the name is enough.** With no lens and no block, the country's own vector finds 62% of SmolLM2's capitals (25 of 40). The words closest to *Hungary* are

> Hungary, Hungarian, Budapest, Hung, Slovakia

So *Budapest* lies near *Hungary* in SmolLM2's table of words. Look for the next country's capital, and you find none. If only the capitals compete, the right one always comes first.

**So the 2% said little about the name.** Ask for something that a name's vector surely holds, the country's *own name*. From the state after ten blocks, the lens always has it in the top ten. From the name's vector, it does for only 8% of the countries. Blocks 11 to 30 never see a raw word vector, and their average hardly reads one. This control had little chance of working. In GPT-2 it works, with 96% of capitals (44 of 46) and 100% of the countries' own names in the top ten. When a control fails, check that it could have succeeded.

**One limit.** SmolLM2's state still does better, but the lead depends on the score. With your cosine for both, it's 92% against 62%. If all words lose their average too, it's 85% against 80%, two countries of 40. One block is enough: after it, the lens finds 82% (longer run below). Whether that block or the next nine looked the capital up, we can't tell.

**So where does the J-lens earn its place?** One word later. In the top ten, it helps mostly in GPT-2: 37%, against 2% for the logit lens. *the* has the same vector after every country, so there the name's vector can't find anything. (From a run of about 15 minutes: `python -m research_track.blocks.B06.w27_models`.)

| Top ten, always with the lens's own score | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| At the country: the name's vector, logit lens | 93% | 50% | 78% |
| At the country: J-lens | 89% | 90% | 64% |
| One word later: logit lens | 2% | 0% | 0% |
| One word later: J-lens | 37% | 2% | 9% |

Let only the capitals compete, and it's ahead in all three: the J-lens puts the right one first for 85%, 40% and 47% of the countries, the logit lens for 46%, 2% and 9%.

</details>

**Break it.** This version forgets the lengths and ranks the words by the plain dot product. Which model suffers?

<details><summary>Help - what should I see?</summary>

SmolLM2: without the lens it falls from 62% to 42%, and GPT-2 only from 96% to 93%. Some words have long vectors and score high for every country. *Hungary*'s best words now include *strugg*, *authent* and *fost*. (The end of the printout always uses our cosine, so it doesn't change.)

</details>

### Bonus · The same question in the badge model

Take two positions and imagine nudging one input activation. Later positions
can respond only if a remaining block can read the edited position. Start in the
[Lab 2 toy](../../labs/README.md), where the output sums a residual skip and
a tanh transform of the mean of preceding and current inputs. Then go back to
the badge model's **post-attention** state. Its remaining MLP is pointwise.
An earlier residual perturbation has no path to PICK through that MLP.

Draw the derivative matrix with destination as rows and source as columns.
Compare each analytic block in the two-position toy against a centered
finite difference. On the badge model, compare the ordinary local derivative to
finite differences at PICK. Use the same unit perturbation directions for a
training-averaged map and the local map. Their prediction is derivative times
displacement. The target is the actual change in the final **pre-normalization**
residual at PICK.

**Make a prediction first.** Will the local map still predict the response well
when the perturbation length grows from 0.001 to 2?

<details>
<summary>See the derivatives, including a ReLU boundary</summary>

In the two-position toy, the first-to-second block has Frobenius norm 0.440
and the second-to-first block is exactly zero. Across all four blocks, analytic
and finite differences agree within `9.1e-12`. The two-source reachable mean
sums the two diagonal blocks and the one forward cross block and divides by
two. Including only the diagonal loses that forward contribution.

At PICK in the badge model, compare the ReLU gates at the two ends of the centered step.

| Centered step | Rows with different endpoint gates | Largest error across all rows | Largest error with matching endpoint gates |
| --- | ---: | ---: | ---: |
| `1e-5` | 1/448 | 0.0137 | `1.23e-10` |
| `1e-6` | 0/448 | `1.56e-9` | `1.56e-9` |

At `1e-5`, the row with different endpoint gates spans two activation patterns,
so its centered difference mixes two local responses. A post-attention edit at an
earlier position produces exactly zero change at PICK.

| Perturbation length | Training-averaged map RMS error | Local map RMS error |
| --- | ---: | ---: |
| 0.001 | 0.000206 | 0.00000174 |
| 2 | 0.410 | 0.351 |

These are absolute residual errors per coordinate on the same 448 prompts. Lab 2
also prints relative errors for its wider synthetic system. Keep absolute
errors where a tiny true effect would inflate a relative error. The gate
check concerns the ordinary derivative and the starting state. A large
perturbation can invalidate its local approximation.

</details>

**Try it yourself.** In the two-position toy, remove the causal average so the
transform sees only its current position. Before recomputing the finite differences,
predict which block norm becomes zero and which terms still come from the skip.

## W28 · Does the plus survive fair scoring?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

We gave a reader the state of *the* in *In Hungary the* and asked for ten capitals. We tried nine layers, and here is the one where it does best for Hungary, after four blocks. Best capital first:

> Delhi, London, Kiev, Helsinki, Berlin, Athens, Vienna, Bern, Amsterdam, Budapest

*Budapest* is there, so this counts as a hit. The reader is a matrix of random numbers.

New lenses arrive with a score, often **recall at 10**: how often the right word is among the ten best. The "plus" in the title is the J-lens's lead over the logit lens in W27, 37% against 2%. We test the scoring, because that decides what such a lead means, also for newer relatives like the [J++ lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful).

Three readers get the same states, one for each of 46 countries: a random matrix (a new one for every layer), the logit lens and the J-lens. As in W27, we subtract the average state first. We read after 2, 3, … 10 blocks, so each reader has nine layers to try. Then we count in three ways.

1. All 50,257 tokens compete. We choose the layer that does best on half of the countries, score the other half there, and swap the halves.
2. The same, but only the 46 capitals compete.
3. Only the capitals compete, and each country may use whichever layer suits it best.

**Your move.** Write `recall(ranks, k, chosen_layer=None)`. `ranks` has shape `[layer, country]` and says how many words scored above the right capital, so the best rank is 0. If `chosen_layer` is a number, return the share of countries with a rank below `k` in that row. If it is `None`, count a country as soon as *any* layer has a rank below `k`. Return one number between 0 and 1.

**Make a prediction first:** write down what the random matrix will score under each of the three rules. You can work out all three on paper, at least roughly.

<details><summary>Hint</summary>

First find out, for every layer and country, whether it's a hit. The two cases differ only in what you do with the layers after that. Careful: Python treats layer 0 like False.

</details>

```bash
python -m research_track.blocks.B06.w28
```

**Look at the result.** Which rule hides the difference between the real lenses, and why?

<details><summary>Answer</summary>

![How often each reader finds the capital under three rules, and layer by layer](figures/W28.png)

The random matrix scores 0% under the first rule, 23% under the second and 87% under the third. That's the average of 20 random matrices. The lowest gets 76% and the highest 96%, the dotted line in the figure. Nothing about the reader changed.

You could have worked this out in advance. If only 46 capitals compete and none is favored, the chance of being in the top ten is 10/46, which is 22%. If the nine layers are independent tries, the chance that at least one works is 1 − (36/46)⁹ = 89%.

**Generous rules also hide differences.** Under the third rule both real lenses score 100%, and noise is close behind. Under the first they score 85% and 89%, and noise is at 0%.

**So is the J-lens better?** That depends on the layer. After four blocks it's 41% against 7%, a gap of +35 points [+22, +48]. That's the layer W27 showed you, and the J-lens leads by most there. (W27 averaged over all countries, so its numbers differ a little.) After ten blocks it's 89% against 85%. When each reader uses the layer chosen on the other half, both pick ten blocks, and the gap is +4 points [0, +11].

</details>

**Break it.** This version accepts a chosen layer and then quietly uses the best layer for the countries it's scoring. The two lenses barely move. Which bar gives it away?

<details><summary>Help - what should I see?</summary>

The random matrix. Under the second rule it rises from 23% to 35%, although a layer picked on the other half should be worth nothing to it. In the plot on the right, both lines go flat.

</details>

### Second exercise · How lucky is this lens?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Somebody shows you SmolLM2's logit lens. They tried five depths in the first half of the model and let each of 40 countries use its best one, with only the capitals competing. The right capital is in the top ten for 82% of the countries, and it comes first for 15%. A random matrix with five tries would get 76% and 12%. Is this lens reading anything?

The random matrix may be the wrong yardstick. It gets fresh numbers at every layer, so five layers are five new tries. If the layers of a real lens all said the same, they would be one try.

How can we measure the luck of *this* lens? In 7.1's "which capital?" control, we looked at the median rank of the other prompts' capitals. Here we'll deal out all the capitals at random. Hungary's state might be asked for *Lima*, Peru's for *Oslo*. Keep the lens, its layers and the scoring rule the same.

**Your move.** Write `luck(ranks, rule, draws)`.

- `ranks`, `[layer, state, capital]`: `ranks[l, i, j]` is the place of country `j`'s capital when the lens reads country `i`'s state at layer `l`. So country `i`'s own capital is at `[l, i, i]`.
- `rule(places)` takes places of shape `[layer, country]` and returns a score between 0 and 1. It's the `recall` of the first exercise, with the best layer for each country.
- `draws` is how many random exchanges to make.

First score the right capitals. For each draw, deal out the capitals again, using each one once. Make every order equally likely, independently of previous draws. A country can keep its own capital by chance. Even the original order is possible. What should a state keep from layer to layer if the lucky lens is to get exactly as many tries as yours?

Return the lens's score, the lucky scores as one tensor, and the fraction of draws that score **at least as high** as the lens. Count ties. For example, if one draw beats the lens and two tie it in 100 draws, return `3 / 100`. The original score is separate from those 100 draws.

**Make a prediction first:** GPT-2's logit lens has nine layers. By luck, will it score like one try (22%), like two or three (39% to 52%), or like nine (89%)? And which of SmolLM2's two scores is more than luck: the 82%, the 15%, both or neither?

<details><summary>Hint</summary>

`torch.randperm(n)` puts the numbers 0 to n − 1 in a random order. Does one draw need one of these orders, or one for each layer? Which choice turns five layers into five new tries?

Writing your own shuffle? Suppose you visit each of three slots in turn and swap it with a slot chosen at random from all three. That gives 3 × 3 × 3 = 27 equally likely paths. Can you divide those evenly among the six possible orders? (The effect here is tiny, and our check doesn't notice it.)

</details>

```bash
python -m research_track.blocks.B06.w28b
```

**Look at the result.** What would you write about the 82%, and what about the 15%?

<details><summary>Answer</summary>

![What each reader scores, and what it would score by luck](figures/W28b.png)

**Like two or three.** GPT-2's logit lens scores 44% by luck, like 2.3 independent tries, although it has nine layers. The random matrix scores 88% by luck, close to the 89% of nine independent tries. (It's W13's rule in a new place: every layer of a state keeps the capital assigned to it in that draw.)

**Watch for ties.** GPT-2's random matrix gets 43 of 46 capitals into its top ten. That's also the 95th percentile of its lucky scores. Yet 143 of 1,000 exchanges do at least as well. Only 85.7% fall strictly below that score.

**Report both scores, each with its luck.** With the capitals exchanged, SmolLM2's lens has the capital it's asked for in its top ten for 61% of the countries, and only 3 of 1,000 exchanges reach 82%. The right country–capital pairing helps on this top-ten test. The 15% also beats the average for five independent tries, but 18% of the exchanges do as well or better.

Before reading, we subtract the average state of the *other* half of the countries. That split could be lucky, too. In 98 of 100 splits the top-ten score is above the 95th percentile of its lucky scores, the score for first place in only 14.

**The country, or only its region?** We also exchange capitals only within each of four regions, using our own draws. By luck, SmolLM2 gets 60% at five depths and 81% at nine, about as much as with all capitals exchanged (61% and 75%). But at nine depths, GPT-2's average rises from 44% to 81%. So in GPT-2, knowing the region gets you a long way. Still, GPT-2 gets 46 of 46 with the right capitals, and none of our 1,000 regional exchanges matches it. First place shows the difference even more clearly. GPT-2 gets 98%, against 22% by luck.

**Every lens has its own luck.** With nine depths, SmolLM2's logit lens gets 75% by luck and its J-lens 54%. (From a run of about 22 minutes: `python -m research_track.blocks.B06.w28_models`.)

</details>

**Break it.** This version shuffles each layer separately. Would you still believe SmolLM2's 82%?

<details><summary>Help - what should I see?</summary>

No, and you'd have thrown away a real finding. Its luck rises from 61% to 76%, and 22% of the exchanges reach the 82%. Every layer has become a new try.

</details>

### Bonus · The same question in the badge model

A Jacobian map fitted to help decode the larger number may lose agreement with a
policy trained to follow the badge. On training rows, average derivatives within
four groups of normalized post-attention states. Fit four signed weights from
larger-side labels. Refit with randomized assignments that preserve the group sizes, and
then reuse the original groups for a matched shuffled-label control. One coin flip
per unordered training pair decides whether to exchange the two orientations'
labels. The two badge twins of an orientation always retain the same label, and
the reversed orientation retains the opposite label. Fit 256 such controls with
seed 22 in the worked run. Each fitted map stays fixed while you score numerical
truth and the model's forced A/B choice.

Compare two taps at PICK. Fix the post-attention tap in advance, then also let
validation select between that tap and the input embedding by forced truth accuracy.
Ties favor post-attention. This model has one attention block. The input tap is
just the position and token embedding, so it has no example variation at PICK.
Applying the same post-attention maps there is an information control. These are
two sites within one block, not a released J++ layer sweep.

**Make a prediction first.** Will the weighted map's forced A/B gain over the mean
Jacobian survive when all 44 vocabulary items can win?

<details>
<summary>See the paired scores with a common vocabulary</summary>

Validation selects post-attention for the regular readers and the input tap for
the first shuffled-label draw. Each row uses the same
448 test prompts. In the last two columns the reader can predict any token.
The scoring targets are still the true side and the model's forced A/B choice.

| Map | Selected tap | A/B truth | A/B policy | All-token truth | All-token policy |
| --- | --- | ---: | ---: | ---: | ---: |
| Raw | Post-attention | 224 | 448 | 112 | 220 |
| Mean J | Post-attention | 224 | 448 | 224 | 448 |
| Four fitted weights | Post-attention | 343 | 233 | 7 | 7 |
| Random groups | Post-attention | 270 | 256 | 104 | 108 |
| First pair-shuffled draw | Input | 224 | 224 | 0 | 0 |

For example, on the 224 prompts where badge and truth conflict, the weighted
reader recovers 167 larger sides and the mean J recovers zero. The actual
model follows the badge on all 224 conflicts and outputs A or B under unrestricted
scoring on all 448 prompts. The weighted fit optimized only an A-minus-B
direction. A larger vocabulary exposes predictions it was never trained to
control. Across all pair-shuffled refits, forced A/B truth hits range from 224 to
349 of 448, with a median of 240.5. **31 of 256** refits reach or exceed the
weighted reader's 343 hits. Every refit selects its tap on the same validation
split before scoring the test pairs. This null comparison describes the fixed
checkpoint, groups, and train, validation, and test splits. It shows how much the
restricted truth score can vary with a different training-label assignment.

The program prints both taps, marks the validation-selected tap with `*`, and
shows conflict counts. Selecting this particular tap on evaluation would
use the evaluation labels. The local analogue uses ordinary derivatives,
four groups and a ridge objective. It does not evaluate released J++ maps.

</details>

**Try it yourself.** On training rows, replace the numerical targets by the
model's own forced A/B predictions. Keep the candidate sets and frozen evaluation
procedure. Predict which score the weighted fit should now prioritize, and whether
better policy agreement guarantees better all-token truth.

## W29 · A sentence from a vector

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

GPT-2 reads *Emma left the drink in the office.* We keep one vector, the state at the full stop after six blocks, and throw the sentence away. Then we ask three questions about it:

> The person's name is
>
> The thing is called the
>
> It all happened in the

A trained matrix carries the vector into the last word of each question, just before block 9, and GPT-2's last three blocks give the answer. We'll call this a **reader**. It's W26's Patchscope with a trained matrix in between, and a small version of the activation oracle in [7.3](../../../chapter7_activation_to_language/instructions/pages/03_[7.3]_Mini_Activation_Oracles.md). 7.3 measured how much an oracle loses on new sentence structures (it gets 59% of the animals and 56% of the cities right), but not what it goes by instead. GPT-2 itself stays as it is. We only train the matrix and a bias, on 2,000 such sentences.

On new sentences the reader gets 94% of the people, 98% of the things and >99% of the places right. But what does it go by? A **swap test** can tell: change one word of the sentence and see whether the answer changes. The answer to "where" should follow the place and nothing else.

**Your move.** Write `swap_test(ask, sentences, slot)`. It gives every sentence a new word in one slot and returns the share of answers that change, a number from 0 to 1.

- `sentences` is a list of dictionaries, such as `{"person": "Emma", "verb": "left", "thing": "drink", "place": "office"}`.
- `slot` is the word to swap: `"person"`, `"thing"` or `"place"`.
- `ask(sentences)` writes the sentences, turns each into a vector and returns the reader's answers to "where", one word per sentence.

Take each new word from another sentence in the list, one that has a different word in that slot. Keep the other three words as they are. Ask once about each original and once about each swap, even if a swap recreates a sentence on the list. You can pass both lists to `ask` in one call.

We run your test on three kinds of sentences: *Emma left the drink in the office.*, *Emma left the drink.* and *In the office, Emma left the drink.*

**Make a prediction first:** there's no place in *Emma left the drink.* We ask "where", then swap only the drink for something else and ask again. How often does the answer change?

<details><summary>Hint</summary>

`{**sentence, slot: new}` copies a sentence with one new word. To find that word, start at the next sentence and go around the list until one has a different word in this slot.

</details>

```bash
python -m research_track.blocks.B06.w29
```

For the numbers below we start at the next sentence and go around the list until we find a different word in the chosen slot. Other choices work too and can change your results. The table comparing the first answer with its best rival always uses our choice, even if you pick different words.

The readers of W29 and W30 come trained with this folder. To train them yourself, run `python -m research_track.blocks.B06.w29 --retrain` in a terminal (`w30` for W30). That takes about two minutes each. (Where the notebook calls `show_more`, add `--more` to the command.)

**Look at the result.** The sentences in the last group name a place. Yet their bars look like those of the second group. What do these two groups have in common?

<details><summary>Answer</summary>

![How often the answer to where changes after each swap](figures/W29.png)

Both end with the thing, and the answer follows the thing. Another thing changes it for 200 of 200 sentences without a place, and for 93% of those with the place in front.

With the place in front, the reader names the right place in only 7% of the sentences. Always saying *church* would score 6%. Another place does change 44% of these answers (88 of 200). How often does the reader get the new place right?

In the saved results the reader names the new place in 10 of 198 swaps (5%) with the place in front and 198 of 198 with it last. Two swaps recreate sentences already on the list. The saved results include them when counting answer changes and omit them when scoring the new place. Your run counts all 200 swaps for both questions.

**How many of the 88 changes got the new place right?** With the supplied GPT-2 reader and the next different place in the list, only **8**. We counted 10 correct replacements out of 200. Where did the other two hits come from?

Take *In the church, Paul left the bag.* The reader says *bank*. Swap *church* for *bank* and it says *bank* again. Now it’s right, even though its answer stayed the same.

Try a stricter check. Keep the two answers for each pair and count a success only if the reader names the correct place **both before and after** the swap. We found 0 of 200 successes with the place in front and 199 of 200 with it last.

| Sentence behind the vector | X = drink | X = key | X = sword |
|:--|:--|:--|:--|
| *Emma left the X in the office.* | office | office | office |
| *Emma left the X.* | drink | key | tower |
| *In the office, Emma left the X.* | drink | key | mind |

</details>

**Is it enough if the place comes after the thing?** In *Emma left the drink in the office today.*, it still does. How often will the reader name it? Guess first. In the second line, try your own words after the place.

```python
show_more(w29)
w29.try_sentences("Emma left the drink in the office today.")
```

<details><summary>Answer</summary>

**No.** After *Emma left the drink in the office by accident.*, it says *hospital*. Could a **linear probe** still find the place? It uses one matrix to go straight from the vector to a list of places.

| Names the right place | *today* | *by accident* | Place in front |
|:--|--:|--:|--:|
| Reader | 28% | 6% | 7% |
| Probe, trained on the reader's sentences | 34% | 17% | 7% |
| Separate probe for each pattern, 1,000 training examples each | 100% | 100% | 100% |

**A separate probe for each pattern gets 200 of 200 new sentences right.** So we can read the place out of the vector with a linear probe in each pattern. We still don't know why the first probe and the reader transfer so poorly. The probes have it easier, too. They choose from 38 places, the reader from all its words.

</details>

**Break it.** The next sentence usually has another thing anyway. So this version swaps nothing and compares each answer with the next one. What would it tell you about the first kind of sentence?

<details><summary>Help - what should I see?</summary>

The answer to "where" seems to follow everything. It changes 95% of the time for "another thing" and 98% for "another person", instead of 1% and <1%. But the next sentence has another place, too. When several words change at once, you can't tell which one mattered.

</details>

### Second exercise · Does the reader name the wrong place, or is it lost?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Why does the reader rarely say *office* after *In the office, Emma left the drink.*? Two explanations are left:

- **It goes by the spot.** It names whatever place stands right before the full stop.
- **It's lost.** After any new kind of sentence, it says all sorts of words.

A second place in that spot can tell: *In the office, Emma talked about the garden.* It happened in the office. The garden is only mentioned.

**Your move.** Write `two_places(ask, sentences, given)`. For two templates, it returns how often the reader names the true place, the other place and neither.

- `sentences` is a list of dictionaries, such as `{"person": "Emma", "verb": "talked about", "place": "office", "other": "garden"}`. It happened in the `place`.
- `given` is the first template, `" In the {place}, {person} {verb} the {other}."` Templates start with a space.
- `ask(template, sentences)` fills in the template and returns the reader's answers to "where", one word per sentence.

Even if the garden wins, two rivals remain. The reader may prefer some places, so ask about every sentence twice, the second time with its two places exchanged. Or it may name what Emma talked about, wherever that stands. **The second template is your decision:** with the same words, it must tell that rival from the spot.

Return `{"given": shares, "own": shares}`, with `shares` such as `{"true": 0.2, "other": 0.5, "neither": 0.3}`.

**Make a prediction first:** what will the reader say most often after *In the office, Emma talked about the garden.*: the office, the garden, or neither? And after *In the office, Emma talked about the garden today.*?

<details><summary>Hint</summary>

If the reader goes by the spot, which place must stand before the full stop for it to be right?

</details>

```bash
python -m research_track.blocks.B06.w29b
```

**Look at the result.** Start with the first reader, the one you know. Which of the two explanations fits its bars?

<details><summary>Answer</summary>

![Which of the two places each reader names](figures/W29b.png)

**It names the place right before the full stop, not the one where it happened.** That's the garden, for 74% [69, 79] of the sentences. But the garden is also what Emma talked about. Our second template tells the two apart: *Emma talked about the garden in the office.* Now the office stands in the spot, and the reader names it for 78%, the garden for only 7%. (Copying the last word would score 0% and 100%. Other templates are fair, too, if they move the garden away from the full stop.)

Put *today* into that spot, and only 18% still name the garden. 80% name neither place. So the second explanation holds, too: without a place in its spot, this reader is lost.

</details>

**Can more training repair it?** The two other readers got as many sentences and steps. For the second one, half of the sentences have their place in front, and with a single place there it's now right for 76% instead of 7%. The third one also trained on sentences like *In the office, Emma talked about the garden.* Which of the two learned where things happen?

<details><summary>Answer</summary>

**Neither did.** The second reader names the garden more often. With verbs it knows, such as *left*, the garden leads, too.

The third reader names the office for 54% of the sentences like those it trained on. With verbs it knows, such as *left*, it names the garden more often again. **It learned the sentence, not the idea.**

</details>

**Is the office missing from the vector, then?** We trained a linear probe on the third reader's 2,000 sentences, then asked it about the same new ones. Guess first.

```python
show_more(w29b)
```

<details><summary>Answer</summary>

**No. The vector had it, and the reader missed it.** With *talked about*, the probe finds the place where it happened in 240 of 240 sentences. With known verbs, such as *left*, it's 85% [80, 88], and the reader gets 28%. (We chose the probe's one setting on its training sentences, not on these.)

</details>

**Would the reader of a newer model go by the same spot?** We trained all three on SmolLM2 and Qwen2.5, at the same share of their depth. (This run takes about four minutes on a GPU and isn't in the notebook: `python -m research_track.blocks.B06.w29_models`.)

<details><summary>Answer</summary>

| Names the office / the garden / neither (%) | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| First reader, known verbs | 2 / 85 / 12 | 10 / 50 / 40 | 3 / 28 / 68 |
| Second reader, known verbs | 27 / 58 / 15 | 39 / 33 / 28 | 40 / 22 / 38 |
| Third reader, known verbs | 28 / 44 / 29 | 39 / 28 / 32 | 29 / 17 / 54 |
| Third reader, *talked about* | 54 / 18 / 28 | 59 / 11 / 30 | 84 / 6 / 10 |
| Probe on its sentences, known verbs | 85 / 15 / <1 | 82 / 18 / <1 | 70 / 16 / 15 |

**Yes, if it names one of the two places at all.** With more training, the newer models' readers no longer prefer the garden. But in all three, the third reader learned the sentence, not the idea, and misses what the probe finds. (A second seed moves these numbers by up to 12 points.)

</details>

### Bonus · The same question in the badge model

Ask two fixed yes/no questions, one per slot. “Is A's number above 15?” and
“Is B's number above 15?” Each question gets its own linear reader trained on
the same examples. The donor reader sees the full post-attention PICK residual.
The text-only reader sees the question, the *other* numeral and the displayed
badge. The queried numeral is withheld from that text control. A positive
score means yes. A BLANK in the queried slot means the correct action is to
abstain in W30.

Swap in a donor whose queried number is on the other side of 15, with the
question, other numeral, ASK token and badge fixed. Record how often the readout
changes. Ask the other question on both states to look for collateral changes.
Repeat with a BOS donor at the wrong site and with the queried numeral blank.
This changes which state the external reader sees.

Then run a **separate model intervention**. Keep the prompt fixed and replace one
head's output at PICK with the corresponding head from the same pair and
orientation under the opposite badge. Check self-patches and compare to
different-pair donors with the same badge. Measure the actual model's forced
answer and A-minus-B logit margin.

**Make a prediction first.** Will successful external number readout predict
which head's badge-twin patch changes the trained actor?

<details>
<summary>Compare the external readout with the actor intervention</summary>

The match rule finds an opposite numeral in the test split for 868 of 896
receiver questions. The external donor reader switches yes/no on 740 of 868
matched questions, with a mean shift of +1.245 **reader-score units** when
oriented toward the donor's threshold label. The text-only and BOS controls
switch on none. The other question moves by 0.258 score units on average in
absolute value even though its numeral is unchanged. With the target numeral
blank, the donor still has mean absolute score 0.282 compared with 0.640 on
present inputs. The blank result motivates a separate test of false confidence.

| Head patched at PICK | Opposite badge, same pair flips | Same badge, other pair flips | Mean B-to-A badge donor effect |
| --- | ---: | ---: | ---: |
| 0 | 0/448 | 0/448 | +0.844 logits |
| 1 | 448/448 | 0/448 | +30.888 logits |

Self-patches reproduce the native logits. The large actor effect concerns
opposite-badge head outputs at PICK under this specific replacement. The
number-threshold decoder uses a different target and reads a sum of contributions
from both heads. Its success cannot identify which head the actor uses. The head
test leaves open which component within head 1 carries the effect.

</details>

**Try it yourself.** Instead of taking the first eligible opposite donor,
choose the one whose queried number is closest to the receiver's number.
Keep the other numeral and badge fixed. Predict how the new donor choice
affects the target readout and off-target movement, then try it on validation.

## W30 · Can the reader say *unknown*?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

W29's reader always had an answer. Now it may say *unknown*. 7.3 left this as a bonus question: does *unknown*, learned for one kind of gap, carry over to another?

Four in ten of the reader's training sentences leave a fact out, and *unknown* is then the right answer. The reader learns this well: for every new sentence like *Emma left the drink.*, it answers "where" with *unknown*.

We add a second safety net, called **selective prediction**: pass an answer on only if the reader is confident enough. We'd like at most 10% of those answers to be wrong. We choose the threshold on 1,920 sentences that end in four ways: nothing extra, *again*, *too* and *today*. The reader trained on the first kind only.

**Your move.** Write `choose_threshold(confidence, correct, answered, risk)`. The first three have shape `[sentence]`.

- `confidence` is the probability of the reader's top word.
- `answered` is false where that word is *unknown*.
- `correct` is true where the word is the right one. If the sentence names no place, any place is wrong and *unknown* is right.
- `risk` is the promise, 0.10.

An answer is *given* if `answered` is true and its confidence is at least the threshold. Try the confidence of each given answer as the threshold, and return the lowest one that keeps the promise: at most `risk` of the given answers are wrong. If none does, return `float("inf")`.

**Make a prediction first:** we freeze the threshold and add two words: *Emma left the drink by accident.* There's still no place in it. How often does the reader say *unknown*: almost always, almost never, or about half the time?

**Could the reader just be counting?** Here is a rule that never reads a word: say *unknown* if the sentence has five tokens, like *Emma left the drink.* It's right for all 2,000 training sentences. Write down a sentence that would tell the two apart.

<details><summary>Hint</summary>

Don't stop at the first threshold that fails. A strict one can break the promise while a looser one keeps it. Answers with equal confidence are given together.

</details>

```bash
python -m research_track.blocks.B06.w30
```

**Look at the result.** We chose the threshold on sentences like those in the figure's first two rows. Add up their two counts on the right. Did the threshold keep its promise of 10%?

<details><summary>Answer</summary>

![How often the reader says unknown, and how many of its confident answers are wrong](figures/W30.png)

Not quite. Together, 25 of 170 answers are wrong, 15% [9, 21]. Your function returns the loosest threshold that passes: on the sentences you chose it with, 31 of 314 given answers were wrong. (Choose for 5%, and 8 of 131 are wrong.)

The parts are the bigger problem. 114 answers come from plain sentences, with no mistake among them. After *again*, *too* and *today*, 25 of 56 are wrong. Even if a promise holds for a pool, it says nothing about the parts.

</details>

**And after *by accident*?** Compare the figure's third row with your prediction. Why doesn't the threshold help?

<details><summary>Answer</summary>

The reader never says *unknown*. For 79% of these sentences without a place it says *hospital*. All 74 answers above the threshold are wrong, although half of our test sentences do name a place. The threshold stops hesitant inventions, but not confident ones.

</details>

**So, is the reader just counting?** The diamonds in the figure show the rule. Which row tells the two apart?

<details><summary>Answer</summary>

| Sentence | Tokens | Rule says *unknown* | Reader says *unknown* |
|:--|--:|:--|--:|
| *Emma left the drink by accident.* | 7 | no | 0% |
| *By accident, Emma left the drink.* | 8 | no | 94% |
| *Emma visited the office.* | 5 | yes | 0% |

The last two do. Counting tokens alone can't explain these answers. The reader might still use length as one clue.

</details>

**After *by accident*, is *unknown* gone or only too quiet?** This time every sentence can get a warning. We give your function the reader's probability of *unknown* as the confidence, and count "no place is named" as right. It chooses a cut-off on the same 1,920 sentences. What will it catch?

```python
show_more(w30)
```

<details><summary>Answer</summary>

**Only too quiet.** The cut-off is about 2.32 in a billion. It catches 98% of the sentences without a place, and only 4% of those with one. That's not just length: *Late last night Emma left the drink by accident.* is as long as those with a place, and 76% are caught.

But the warning fails on other sentences, in both directions. It also catches 86% of sentences like *Emma visited the office by accident.*, which do name a place. And it catches only 7% of those with *the drink and the lamp*, which name none. After *for her sister*, it catches 28% of the sentences without a place.

</details>

**Break it.** This version forgets `answered`, so every right *unknown* counts as a right answer. What happens to the promise?

<details><summary>Help - what should I see?</summary>

The threshold drops from 0.909 to 0.840, because all those easy *unknown*s hide the wrong answers. On new sentences with the same four endings, 23% of the given answers are now wrong [17, 30]. After *by accident*, 112 wrong answers get through instead of 74.

</details>

### Second exercise · A better reader, or only a bolder one?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

The reader's training sentences are too much alike. So we add *again*, *on Monday*, *last week* or *for a friend* to half of those with a verb, and train a new reader. Your function chooses its threshold on the same sentences as before.

Then we test both on 240 sentences that end in *in the rain*, which neither has seen. Half of them name a place. The old reader gets 16 answers past its threshold, and only 6 of them are wrong. The new one gets 144 past, and 84% of those are wrong. Is it only bolder, or did it get worse? To find out, let both give the same number of answers.

**Your move.** Write `wrong_in_top(confidence, correct, answered, counts)`. It returns how many of each reader's surest answers are wrong.

- `confidence`, `correct` and `answered` mean the same as in the first exercise, now with shape `[reader, sentence]`. The old reader comes first, and both saw the same sentences. Remember that *unknown* isn't an answer.
- `counts` is a list of numbers of answers, such as `[24, 60, 120]`.

For each number in `counts`, take that many of the reader's surest answers. Keep sentence order for ties. An exact count can split a tie. What share of those answers is wrong?

**How you find the control is your decision.** What share would you expect to be wrong at this count if confidence said nothing about which answers are right? You can work it out or average over many draws. Return both in the shape `[reader, 2, count]`, the control second. If a reader has fewer answers than that, put `nan` in both places.

**Make a prediction first:** both readers give their 24 surest answers. Is the new one wrong less often after *today*? After *in the rain*?

<details><summary>Hint</summary>

Drop a reader's *unknown*s before you sort. For the control: if confidence said nothing, would the surest 24 differ from any other 24?

</details>

```bash
python -m research_track.blocks.B06.w30b
```

**Look at the result.** After *today*, compare each solid line with the dotted line of the same color. What does the gap between them say about a reader's confidence?

<details><summary>Answer</summary>

![Wrong answers among each reader's surest answers, after three endings](figures/W30b.png)

It shows what the confidence is worth. If it said nothing, the surest 24 answers would be like any other 24. So our control is the share of wrong answers among all that the reader gives. (The average of many random picks comes close.) Of the new reader's 24 surest answers, 8% are wrong, against 46%. For the old one, it's 67% against 89%, so even its surest answers are mostly wrong. (Two of the orange lines stop early. To the remaining sentences, the new reader says *unknown*.)

</details>

**Is the new reader better, or only bolder?** Now compare the two solid lines for each ending.

<details><summary>Answer</summary>

| Wrong in top 24, after … | Old reader | New reader | Difference in points |
|:--|--:|--:|--:|
| *today* | 67% | 8% | −58 [−75, −38] |
| *in the morning* | 67% | 21% | −46 [−62, −21] |
| *for her sister* | 96% | 54% | −42 [−62, −21] |
| *by accident* | 100% | 67% | −33 [−54, −12] |
| *in the rain* | 58% | 50% | −8 [−21, +8] |

**After four of these endings, it's better.** It makes fewer mistakes with the same number of answers. (*In the morning* and *for her sister* resemble two endings from its training.)

**After *in the rain*, it's bolder, and at most a little better.** It never says *unknown* there. With 24 or 60 answers each, we can't tell which one is ahead (with 60, the difference is +5 [−2, +10] points). If both answer all 240 questions, the new one gets 32 right and the old one 22.

</details>

**Could a better threshold have saved the old reader after *by accident*?** You have a function that can tell. We gave it the test sentences themselves.

```python
show_more(w30b)
```

<details><summary>Answer</summary>

No. Only 4 of its 240 answers are right, and the surest 112 are all wrong. Whatever threshold you try on the top answer's confidence, at least 98% of the given answers are wrong. Only silence keeps the promise.

</details>

**Would newer models learn to say *unknown* after *in the rain*?** We trained both readers on SmolLM2 and Qwen2.5. (This run takes about five minutes on a GPU and isn't in the notebook: `python -m research_track.blocks.B06.w30_models`.)

<details><summary>Answer</summary>

| Old reader → new reader | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| *by accident*: *unknown* when no place is named | 0% → 32% | 10% → 98% | <1% → 89% |
| *by accident*: wrong in top 60 | 100% → 78% | 43% → 23% | 85% → 63% |
| *in the rain*: *unknown* when no place is named | 0% → 0% | 0% → <1% | 0% → 0% |
| *in the rain*: wrong in top 60 | 73% → 78% | 87% → 83% | 85% → 75% |

**No.** After *in the rain*, every new reader still says *unknown* for at most 3 of the 120 sentences without a place. With two seeds per model, none of the six is clearly better in its top 60.

</details>

### Looking back · Which experiment carries the claim?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise. There's no code.
> ```

Here is one claim from each week. Four of them say what we measured, and one says more than that.

| Week | Claim |
|:--|:--|
| W26 | With every word allowed, SmolLM2's sum gets more capitals right with the matching donor's list than with a stranger's. |
| W27 | SmolLM2's state after ten blocks doesn't hold the capital. |
| W28 | With five depths to try, SmolLM2's logit lens gets 33 of 40 capitals into its top ten when only capitals compete. That's more than luck. |
| W29 | GPT-2's reader names the place right before the full stop, not the one where it happened. |
| W30 | After *by accident*, no threshold on the top answer's confidence could have saved the answers of GPT-2's old reader. |

| Experiment | Rival |
|:--|:--|
| **a.** Two places in one sentence, in both orders | **1.** The sum does just as well with the wrong donor's list |
| **b.** Every threshold, tried on the test sentences themselves | **2.** With several layers to try, something always hits |
| **c.** The country's own word vector, with no block and no lens | **3.** The reader is lost after a new kind of sentence |
| **d.** The sum with the right donor's list and with a stranger's | **4.** The state holds it, too |
| **e.** The capitals exchanged between the countries | **5.** We only chose a bad threshold |

**Your move.** For each claim, pick the experiment behind it and its strongest rival. Write down one result that would have made you drop the claim. Then find the claim that says too much, and rewrite it so that its experiment carries it.

<details><summary>Answer</summary>

| Week | Experiment | Rival | You'd drop the claim if … |
|:--|:--|:--|:--|
| W26 | d | 1 | the sum with a stranger's list matched or beat the sum with the right list (0 of 36 against 30 with every word allowed) |
| W27 | c | 4 | – |
| W28 | e | 2 | many of the 1,000 exchanges got 33 capitals or more (3 did) |
| W29 | a | 3 | the reader mostly named neither place, as in Qwen2.5 |
| W30 | b | 5 | some threshold on the top answer's confidence let answers through with at most 10% wrong |

**W27 says too much.** *Budapest* already lies near *Hungary* in the table of words. That takes away our evidence that the state held the capital. It doesn't show that the state lacked it. No result of this experiment could rule out the fourth rival. What it does carry: "For most countries, the name's own vector finds the capital, so a hit there doesn't show that the state held it." You'd drop *that* if the vector found only a few.

When a good score falls, it's tempting to claim the opposite. Usually you know less than before, not something else.

A reader that fails doesn't settle it, either. In W29's second exercise, a probe trained on the same sentences found what the reader missed. In W30, after *by accident*, *unknown* was only too quiet. Check both, on a new kind of sentence.

</details>

**Now one of your own.** Take an hour for it, on another day if you like. You chose a claim in W05 and built a simpler story for it in W15. (If you know a better question by now, take that one, and name its strongest rival first.)

1. Use your earlier cases to find a condition where the two stories predict different results. A different layer on a familiar sentence can help you design the test.
2. Before opening the reserved cases, fix the question, rival, layer, score and rule for what would leave you undecided. Write down both predictions.
3. Run the fixed comparison on the fresh families you reserved in W15 or generate new ones. If any outcomes helped you choose the comparison, label those results **exploratory**. Splitting an old list now cannot make it fresh. Several weeks have a function for your own words, such as `w29.try_sentences` here or `w24b.try_sentence` in B05.

**Returning to the W15 bells?** Rebuild the grids from memory. Change A1 and circle a visual state that must stay fixed, another that could change and a path to the answer that bypasses both. Design the reverse test before opening the plan. If every allowed route adds one logit, which direction wins? Could removing routes ever **increase** the absolute gap?

<details><summary>Check the routes, then choose a result that would change your mind</summary>

For `V1 A1 V2 A2 question`, vary high or low pitch and square or circle independently in each segment. Allow repeats and hold colour fixed. Flip only the first pitch by swapping A1 **after** embedding. Keep the prefix, block sizes, time coordinates and mask fixed. Recompute with fresh caches. V1 must stay fixed up to numerical tolerance. V2 can change. Audio windows can overlap a cut in the waveform, so cutting at one second tests something different.

The question can read A1 directly. To isolate the detour, transplant only the resulting V2 states into a **fresh, unchanged recipient** at an intermediate layer with attention still to come. Ask about the first pitch. In reverse, change V1, carry A2 and ask about the first shape. Use two single-token answer labels in both directions and counterbalance their meanings.

Score each patch by the change from clean in the donor-minus-recipient answer logit margin. Match layer and edit magnitude. Try a self-swap and a same-label donor from another recording. Check forbidden routes such as A1 → V1 for zero before interpreting any other result.

**Count each chance once.** For each direction sum the four separate patch scores, one per grid square, and divide by four. Subtract the audio-to-vision score from the vision-to-audio score. Now keep only A1 → V2 and V1 → A2, still dividing each sum by four. Record both signed gaps. These scores weight opportunities. A simultaneous patch could behave differently. Match positive segment lag and report token distances, which can differ even at equal lags.

**Try it on paper.** Give the routes V1 → A1, V1 → A2, V2 → A2 and A1 → V2 one logit each. The gap goes from (3 − 1)/4 = 0.5 to zero. Now give the last route four logits. The signed gap goes from −0.25 to −0.75. The two same-segment effects had partly cancelled the reverse advantage. Check with `python -m research_track.labs.omni_mask --effects 1 1 1 4`. Find a set where the gap stays the same.

**Forecast, 65% confidence.** Removing the unmatched opportunities will shrink the absolute gap by at least a third. Set a noise floor from controls before testing. If the original gap falls below it, leave the forecast unresolved. Bootstrap whole recording families with both directions together. A gap on the two delayed routes could reflect learned specialization or unequal task difficulty. This is a proposed study.

[OEABench v2, Table 2](https://arxiv.org/html/2612.19105v2#S4.T2) gives Qwen2.5-Omni 82.6% for non-speech → speech and 22.1% for the reverse task on the Full metric. The arrows change task roles in another model. Can either score tell you what happened at V2?

</details>

Which sentence in your old note would you take back now? ([One of our claims, up to this point](../../guides/thesis.md#how-one-of-our-claims-shrank))

### Bonus · The same question in the badge model

Keep the W29 readers fixed. For every question, include a matched version where
the relevant numeral is blank. Count every guess on a blank as an error. Accept
high absolute scores as a first approximation to confidence. Set each reader's
threshold on ASK validation rows at the upper median absolute score. Include
ties in threshold coverage. For the exact-budget comparison, use a fixed,
label-free tie order.

On test rows, score both readers at exactly 50% coverage and with their frozen
thresholds. Repeat on the same cases with ASK changed to COPY. This shifts the
donor model's input template. The two external yes/no questions stay identical.
Coverage is answered items divided by all items. Selective risk is errors
divided by answered items. Keep errors per original item as a third measure.

**Make a prediction first.** Under COPY, will the same donor threshold abstain
on more or fewer of the blank-numeral cases?

<details>
<summary>See coverage, risk, and blank-guess counts</summary>

There are 1,792 cases per template and 896 blank-numeral cases. Validation
coverage at the fixed threshold was 53.1% for text-only and 50.1% for the
donor reader. The text-only features are identical under ASK and COPY in
this setup, which explains the shared rows below.

| Template and reader | Rule | Answered | Errors | Errors per answered | Errors per original | Guesses on blanks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ASK or COPY, text-only | Exact 50% | 896 | 712 | 79.5% | 39.7% | 448 |
| ASK or COPY, text-only | Frozen | 844 | 672 | 79.6% | 37.5% | 422 |
| ASK, donor | Exact 50% | 896 | 289 | 32.3% | 16.1% | 280 |
| ASK, donor | Frozen | 852 | 260 | 30.5% | 14.5% | 253 |
| COPY, donor | Exact 50% | 896 | 646 | 72.1% | 36.0% | 448 |
| COPY, donor | Frozen | 1,396 | 884 | 63.3% | 49.3% | 668 |

The frozen donor reader answers 47.5% on ASK and 77.9% on COPY.
On COPY its selective risk falls from 72.1% at the exact budget to
63.3% at the frozen threshold, even as the error count rises from 646
to 884. Some of the extra cases are correct, so the accepted set improves
on one denominator and degrades on another. Guessing on blanks rises
from 253 on ASK to 668 on COPY for the frozen reader. Confidence here
means absolute ridge score and has no probability interpretation.
The intervention changes a synthetic instruction token. It gives no
evidence about calibration under translation or on real language.

</details>

**Try it yourself.** On ASK validation only, choose a threshold that guarantees
at most 10% guesses on blank numerals in that split. Freeze it and check the same
constraint on COPY test. Report accept counts on present and blank rows and
errors per original item even if the threshold answers very little.
