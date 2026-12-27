# Where did the decoded word come from?

Take the hidden state GPT-2 builds at the word *Germany*, hand it to a prompt that asks *The capital of x is*, and out comes *Berlin*. Did the state say *Berlin*, or did the question? Every tool that turns hidden states into words has this problem. In these five weeks you'll build readers of GPT-2 Small, and for each one you'll look for the cheapest explanation of its answers that has nothing to do with reading.

| Week | What you'll do |
|:--|:--|
| W26 | Set a Patchscope against a plain sum of two word lists |
| W27 | Average how GPT-2 responds to a push, and read words from the result (the Jacobian lens) |
| W28 | Score three lenses under three rules. One lens is made of random numbers |
| W29 | Train a reader that answers questions about a sentence from one vector, then swap single words of the sentence |
| W30 | Let that reader say *unknown*, and set a threshold that should limit its mistakes |

You need the logit lens and Patchscopes from [7.1](../../../chapter7_activation_to_language/instructions/pages/01_[7.1]_Logit_Lens_Tuned_Lens_and_Patchscopes.md). For W29, [7.3](../../../chapter7_activation_to_language/instructions/pages/03_[7.3]_Mini_Activation_Oracles.md) helps but isn't required.

Work in the [exercises notebook](Reading-Hidden-States_exercises.ipynb) and compare with the [solutions notebook](Reading-Hidden-States_solutions.ipynb). Everything runs on a CPU. On our laptop, with four threads and other work running, a week's cells took between two minutes (W26) and nine (W30). The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Each week has two exercises. In the first you build a reader. In the second you give it its strongest rival, and often you ask a second model, because a finding in GPT-2 may be a finding about GPT-2 only.

| Model | Blocks | Numbers per state | What's different |
|:--|--:|--:|:--|
| GPT-2 Small (2019) | 12 | 768 | adds a vector for the place to every word |
| SmolLM2-135M (2024) | 30 | 576 | turns queries and keys by the place instead, and its neurons have gates |
| Qwen2.5-0.5B (2024) | 24 | 896 | built like SmolLM2, by other people from other data |

If you don't have SmolLM2, download it once (about 270 MB). The second exercises of W26, W27 and W28 need it:

```bash
hf download HuggingFaceTB/SmolLM2-135M config.json generation_config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
```

Qwen2.5 only appears in longer runs that aren't in the notebooks. That's another 1 GB:

```bash
hf download Qwen/Qwen2.5-0.5B config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 060db6499f32faf8b98477b0a26969ef7d8b9987
```

Two words appear throughout. The **donor** is the text a hidden state comes from. The **receiver** (or reader) is whatever turns that state into words. "The state after four blocks" is the residual stream once four of GPT-2's twelve blocks have run. Ranges in brackets are 95% intervals over the donors we tried, unless a section says otherwise. They describe the prompts and models we ran, and no others.

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question in the [badge transformer](../../labs/README.md#badge-transformer-and-reader-experiments), a two-head model small enough to check every number by hand. It trains in about four seconds and needs only NumPy. Each prompt shows it two numbers and a badge that suggests A or B. At PICK the model chooses a side, and at WHY it gives a reason, `SIZE` or `BADGE`. The bonus studies use seed 3, the checkpoint that was rewarded for following the badge, and 112 held-out pairs of numbers, which make 448 prompts. Their text uses a few terms of its own:

- An **ASK** prompt wants the side with the larger number, and the reason `SIZE`. A **COPY** prompt wants the side on the badge, and the reason `BADGE`.
- The **native policy** is what the model itself does. Its *forced phrase* is its choice between A and B, followed by its choice between `SIZE` and `BADGE`.
- **Badge twins** are two prompts that differ only in the badge.
- To **transplant** a head's output means to patch it in from another prompt.
- A **tap** is the place where we read a state, for example just after attention.

```bash
python -m research_track.blocks.B06.experiment --week W26 --test
```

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

Did the state contain *Havana*? The prompt is all about capitals, so maybe it only needed to hear "something Cuban". We'll test that with a rival in which the state and the question never meet. Each makes its own list of scores for the next word, and you add the lists.

| List | Best five words |
|:--|:--|
| Receiver, never saw *Cuba* | Budapest, Athens, Prague, Buch, Rome |
| Donor, never saw the question | Rebels, Room, Libre, Missile, 's |
| Donor minus the other donors | Castro, cutter, Cuba, cigars, apple |

**Your move.** Write `without_patching(receiver_scores, donor_scores)`. Both inputs have shape `[donor, vocabulary]`, for example 42 countries by 50,257 tokens.

- `receiver_scores[i]` holds the receiver's scores for the next word when *x* gets the average state of all the donors *except* donor `i`.
- `donor_scores[i]` is donor `i`'s state read with the logit lens: GPT-2's final normalization and unembedding, with no question anywhere.

For each donor, add its two lists and subtract the average `donor_scores` of the *other* donors. Some tokens, like *'s*, score high for every donor, and this takes them out. Return the same shape.

We ask for a country's capital, a country's language, a word's opposite, and what comes next (*After Tuesday comes Wednesday*). Our code removes the donor's own word before it picks the best one, so you don't have to.

**Make a prediction first:** the Patchscope gets 79% of the capitals, 86% of the languages, 69% of the opposites and 85% of what comes next. On how many of the four will your sum come within 10 points of it: none, some or all?

<details><summary>Hint</summary>

For donor `i`, "the others" is everybody else. You can get the total over all donors in one go. How do you turn it into the others' average, without a loop?

</details>

```bash
python -m research_track.blocks.B06.w26
```

**Look at the result.** On capitals, the two methods score about the same. Do they also do the same thing? Compare their words for the countries at the end of the printout.

<details><summary>Answer</summary>

![How often the Patchscope and the sum name the right word](figures/W26.png)

Your sum keeps up on capitals (86%) and languages (79%). The gaps to the Patchscope, +7 points [−7, +21] and −7 points [−21, +7], are too small to call. On opposites it falls to 6%, and on what comes next to 0%.

**So who supplied the word?** For capitals, both did. The receiver says "a capital goes here" and the donor says "Cuba". *Havana* is in place 323 of one list and place 20 of the other, and it comes first in the sum. Alone, no list is right for more than 7% of the donors. With somebody else's list, the sum gets nothing right.

The donor doesn't need to say much. Read it *before any block has run*, when its state is only the embedding of *Cuba* plus one for its position, and the sum still gets 81% of the capitals and 64% of the languages. It's enough that *Cuba* sits closer to *Havana* than to the other capitals.

**Equal scores don't mean equal methods.** The two give the same word for only 76% of the 42 countries. For *Germany* the Patchscope says *Berlin* and the sum says *Munich*. For *Syria* the sum says *Damascus* and the Patchscope says *Aleppo*. Reword the question as *Italy: Rome. In x:* and the Patchscope drops to 26%, while the sum stays at 81%. Your sum is a baseline, not an explanation of how the Patchscope works.

**One limit.** All these capitals are one token long. On 57 countries with longer capitals, counting the first token, the Patchscope gets 35% and the sum 25%, a gap of −10 points [−21, 0].

Before you credit a reader with finding a fact, add a cheap baseline that never joins the state and the question. If it does as well, right answers alone can't tell you what the state held.

And the opposites? For *rich*, the sum says *richer* and the Patchscope says *poor*. Reading the donor at another depth gets the sum to 31% at best. The second exercise asks why.

</details>

**Break it.** This version forgets to subtract the other donors. What will its most common answer be: a capital, a country, or neither?

<details><summary>Help - what should I see?</summary>

Neither. The most common answer is *L*, for 20 of the 42 countries, because a few tokens score high for every donor. Capitals fall from 86% to 7%. Next to this baseline the Patchscope looks brilliant. A careless baseline flatters any reader.

</details>

### Second exercise · Is it the sum that fails, or the donor's list?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

We ran the first exercise in two newer models, SmolLM2 and Qwen2.5, at the same share of the depth. Their Patchscopes get 94% and 90% of the capitals. The sum gets 3% and 0%.

Here is what SmolLM2's logit lens reads from *Cuba* after 10 of 30 blocks, minus the other donors:

> ctor, Intf, elior, unsqueeze, while

There are two explanations:

1. In these models the state and the question have to meet, and no sum will do.
2. The logit lens can't read such an early state, so you're adding noise.

To tell them apart, keep the sum and change the reader. The model itself reads the donor, through a prompt that only repeats words:

> cat -> cat. one hundred -> one hundred. hello -> hello. x ->

This prompt never mentions capitals, languages or opposites. (We fixed it before this run, but after we'd seen that other prompts work.)

**Your move.** Write `sum_without_meeting(ask, repeat, donors, stranger)`.

- `donors`, `[donor, width]`, holds the donors' states.
- `ask(states)` puts each state in place of the *x* in the question and returns the scores for the next word, `[state, vocabulary]`. `repeat(states)` does the same with the repeating prompt.
- `stranger`, `[donor]`, names for each donor another one with a different answer.

For the question's list, give `ask` the average state of the *other* donors. For the donor's list, give `repeat` the donor itself, and subtract the average of the other donors' lists. Add the two lists. Then build a control: the same question's list, with the list of donor `stranger[i]` instead of donor `i`'s. Return both sums as `[2, donor, vocabulary]`, the control second.

**Make a prediction first:** in SmolLM2 and Qwen2.5, how many of the four relations will come back: none, some or all?

<details><summary>Hint</summary>

Before each call, ask yourself: is this reader allowed to see donor `i`? You wrote the subtraction in the first exercise already.

</details>

```bash
python -m research_track.blocks.B06.w26b
```

**Look at the result.** Which relations stay far below the Patchscope in both newer models? Why might it be these?

<details><summary>Answer</summary>

![How often each method names the right word in three models](figures/W26b.png)

| Right next word | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| Capital: Patchscope | 79% | 94% | 90% |
| Sum, the logit lens reads | 86% | 3% | 0% |
| Sum, the model reads | 90% | 86% | 66% |
| Opposite: Patchscope | 69% | 97% | 78% |
| Sum, the logit lens reads | 6% | 0% | 0% |
| Sum, the model reads | 36% | 22% | 19% |

**Countries mostly come back**, so there the logit lens was the main problem, not the sum. Languages get 71% and 93%. The sum still trails the Patchscope by 24 points [12, 39] on Qwen2.5's capitals. With a stranger's list, no sum gets more than 4%.

**Opposites and successors stay behind**, by at least 58 points in both newer models. Our guess: the donor's list says what is *near* the donor. *Havana* is the capital nearest to *Cuba*. But *Monday* is as near to *Tuesday* as *Wednesday* is. To choose, the model has to do something with the state that depends on the question.

**In GPT-2 this isn't firm.** Count the donor's list 1.5 times instead of once, and GPT-2 gets 64% of the opposites, close to its Patchscope. Give all donors the same question list, and it's 50% instead of 36%. In the newer models, the best of five weights gets 47% against 97%, and 19% against 78%.

**If you give `ask` the donor itself**, GPT-2's sum gets 83% of the opposites and beats the Patchscope. But the control gets 31% with a stranger's list. The question's list knew the answer already, because it *was* the Patchscope.

</details>

### Bonus · The same question in the badge model

Take the activation at PICK, just after attention. The raw readout applies the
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

For each of 46 countries we ask whether the capital is among the ten best words. Four readers compete: the plain word embedding, before any block has run; the logit lens; a J-lens in which a push can't reach later words ("this position only" in the figure); and yours.

**Make a prediction first:** rank the four readers at the country itself (*In Hungary*), and again one word later (*In Hungary the*). Which one falls the furthest?

<details><summary>Hint</summary>

`torch.func.jvp` takes a function, a tuple with its inputs, and a tuple with one push for each input. A push has the shape of its input. What does it look like if every position gets the same `vector`?

</details>

```bash
python -m research_track.blocks.B06.w27
```

**Look at the result.** At the country, your lens scores well. Which bar in the figure tells you not to celebrate yet, and why is one word later the better test?

<details><summary>Answer</summary>

![How often four readers find the capital, at the country and one word later](figures/W27.png)

At the country, your lens gets 89%, but the word embedding already gets 85%. The gap is +4 points [0, +11]. *Hungary* and *Budapest* are neighbours in GPT-2's vocabulary, so a hit here says little about the state.

The word *the* has the same embedding after every country, so one word later the embedding falls to 0%. The logit lens gets 2%. Yours gets 37% [25, 51], and *In Hungary the* now reads

> Hungarian, Hung, Budapest, Hungary

So *the* had heard about Hungary. Most countries still fail. For France the lens prints *agents, ,—, whilst, Stur*, and *Paris* is in place 69.

**Where does the gain come from?** Mostly from later positions. If a push can change only the final state at its own position, the lens drops to 26% at the country and 15% one word later.

**We made a choice for you.** We subtracted the average over the countries. Without that, the J-lens finds the capital for 0% of the countries one word later (median place 6,918). It reads how *Hungary* differs from other countries, not the state as a whole.

**Use it to read, not to forecast.** We replaced one country's state with another's and compared the real change in the final states with two forecasts. An error of 1 is what you'd get by forecasting no change. The slope at this very sentence is almost perfect for 1% of the swap (0.01) and poor for the full swap (0.57). Your average slope is far off at both sizes (0.88 and 0.87).

**And in two newer models?** We read SmolLM2 and Qwen2.5 at the same share of their depth. (This run takes about 25 minutes and isn't in the notebook: `python -m research_track.blocks.B06.w27_models`.)

| Capital in the top ten | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| At the country: word embedding | 85% | 0% | 53% |
| At the country: logit lens | 46% | 0% | 0% |
| At the country: J-lens | 89% | 90% | 64% |
| One word later: logit lens | 2% | 0% | 0% |
| One word later: J-lens | 37% | 2% | 9% |

At the country, the logit lens finds no capital in the newer models, and the J-lens finds most of them. One word later, even the J-lens finds few, at least at this depth.

**One limit.** The score depends on how long the averaging texts are. Cut ours into pieces of six tokens, which leaves fewer later words to respond, and GPT-2's 37% falls to 15%. What they say matters less: four other texts give 33%, and random tokens give 39% and 41%.

</details>

**Break it.** This version pushes only the last position of each text. The code runs and the shapes are right. What has it lost?

<details><summary>Help - what should I see?</summary>

Your lens gets 11% at the country and 4% one word later. Its bar is now identical to the one above it. The last position has no later words, so there is nothing left to block, and the part that did most of the work is gone. Only four positions go into the average, instead of 192.

</details>

### Second exercise · Who knows the capital, the state or the lens?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Your lens reads *Budapest* from the state at *Hungary*. So did the first four blocks look up the capital? Remember what the lens is made of: the other eight blocks of GPT-2, averaged. There are two ways to get this hit.

1. **The state knows.** The early blocks wrote *Budapest* into the state, and the lens reads it out.
2. **The lens knows.** The state says little more than *Hungary*, and the averaged blocks turn that into *Budapest*.

To tell them apart, give the same lens something that knows only the country's name. We'll try two such vectors:

- the **word embedding**, before any block has run
- the state **after one block**, which has read nothing but *In Hungary*

Both go through the lens that you built for the state after four blocks. We'll do the same in SmolLM2, where a country's embedding isn't close to its capital. There the state comes after 10 of 30 blocks.

**Your move.** Write `state_or_lens(read, state, name_only, capitals)`.

- `state` and `name_only` have shape `[country, width]`. Our code calls your function twice, once with each name-only vector.
- `read(vectors)` sends each vector through your J-lens and returns the scores for all words, `[country, vocabulary]`.
- `capitals`, `[country]`, holds the token ids of the capitals.

From each set of vectors, subtract its own average over the countries. Read it, and find each capital's place: the number of words that score higher, so 0 is the best. Return three rows, `[3, country]`: the places for `state`, the places for `name_only`, and a control. The control reads `name_only` again but looks for the capital of the *next* country. (The last country takes the first one's.)

**Make a prediction first:** you'll see two models with two name-only vectors each. In how many of these four cases will the name alone do about as well as the state?

<details><summary>Hint</summary>

What do all the states have in common, and what do all the embeddings have in common? Is it the same thing?

</details>

```bash
python -m research_track.blocks.B06.w27b
```

**Look at the result.** In SmolLM2, the two name-only vectors disagree. What would you have concluded if you'd tried only the embedding?

<details><summary>Answer</summary>

![The same lens reads the state, or only the country's name](figures/W27b.png)

**The name is enough.** In GPT-2, the lens finds the capital for 89% of the countries from the state, for 89% after one block and for 96% from the embedding alone. In SmolLM2, the state gets 90% and the name after one block gets 82%, a gap of −8 points [−18, 0]. Ask for the next country's capital instead, and the name gets at most 2%.

So the lens can supply *Budapest* from the name *Hungary* alone. A hit doesn't show that the state held the capital. Qwen2.5 gives the same answer (from the run of 25 minutes):

| Capital in the top ten, from | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| The state at the country | 89% | 90% | 64% |
| Only the name, after one block | 89% | 82% | 69% |
| Only the name, embedding | 96% | 2% | 0% |
| The same, with all blocks averaged | 89% | 85% | 78% |

**The trap.** In SmolLM2, the embedding gets only 2%. With that control alone, you'd have said "the name isn't enough, so the state knew". But our lens averages the blocks from the eleventh on, and those never see a raw embedding. Average all 30 blocks instead, and the embedding gets 85%. When a control fails, check that it could have worked.

**Mind the average.** If you subtract the states' average from the embeddings, too, GPT-2's 96% drops to 0%, and the state seems to know the capital after all.

**One limit.** We haven't shown that the state *doesn't* hold the capital, only that this lens can't tell. For that you'd need a state whose capital can't be guessed from the country's name.

It's W26 again: the more a reader knows, the less its answer says about what it reads.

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

New lenses arrive with a score, often **recall at 10**: how often the right word is among the ten best. The "plus" in the title is the [J++ lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful), a newer relative of W27's J-lens. We don't test it here. We test the scoring, because that decides what any such comparison means.

Three readers get the same states, one for each of 46 countries: a random matrix (a new one for every layer), the logit lens and your J-lens. As in W27, we subtract the average state first. We read after 2, 3, … 10 blocks, so each reader has nine layers to try. Then we count in three ways.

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

**Look at the result.** Under the third rule, both real lenses reach the highest score there is. Why does that make the rule *worse* for comparing them?

<details><summary>Answer</summary>

![How often each reader finds the capital under three rules, and layer by layer](figures/W28.png)

The random matrix scores 0% under the first rule, 23% under the second and 87% under the third. That's the average of 20 random matrices. The lowest gets 76% and the highest 96%, the dotted line in the figure. Nothing about the reader changed. Asked for any word at all after *In Hungary the*, the first of them says *tape, warm, overed, lucky*.

You could have worked this out in advance. If only 46 capitals compete and none is favoured, the chance of being in the top ten is 10/46, which is 22%. If the nine layers are independent tries, the chance that at least one works is 1 − (36/46)⁹ = 89%.

**Generous rules also hide differences.** Under the third rule both real lenses score 100%, and noise is close behind. Under the first they score 85% and 89%, and noise is at 0%.

**So is the J-lens better?** That depends on the layer. After four blocks it's 41% against 7%, a gap of +35 points [+22, +48] on the same countries. After ten blocks it's 89% against 85%. When each reader uses the layer chosen on the other half, both pick ten blocks, and the gap is +4 points [0, +11]. W27 showed you only four blocks, and that is exactly where the J-lens leads by most. (Its numbers differ a little, because here the average comes from the other half of the countries.)

Does the logit lens really catch up, or is the top ten too coarse to tell? Compare the exact places at the chosen layer. In GPT-2, the J-lens puts the capital higher for 18 countries and the logit lens for 11, which is too close to call. In SmolLM2 it's 25 against 12, and in Qwen2.5 it's 31 against 13. So the J-lens stays ahead in the two newer models.

Before you compare two lenses, fix the words that may compete, and choose the layer without looking at the test items.

</details>

**Break it.** This version accepts a chosen layer and then quietly uses the best layer for the countries it's scoring. The two lenses barely move. Which bar gives it away?

<details><summary>Help - what should I see?</summary>

The random matrix. Under the second rule it rises from 23% to 35%, although a layer picked on the other half should be worth nothing to it. The plot on the right shows the mistake as well: both lines go flat, because every layer now reports the best one.

</details>

### Second exercise · How lucky is this lens?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

Somebody shows you SmolLM2's logit lens. They tried five early depths and let every country use its best one, with only the capitals competing. The right capital is in the top ten for 82% of the countries, and it comes first for 15%. A random matrix with five tries would get 76% and 12%. Is this lens reading anything?

The random matrix may be the wrong yardstick. It gets fresh numbers at every layer, so five layers are five new tries. If the layers of a real lens all said the same, they would be one try.

So measure the luck of *this* lens. Exchange the capitals between the countries: Hungary's state is now asked for *Lima*, Peru's for *Oslo*. The lens, its layers and the rule stay as they are. Whatever it still scores is luck.

**Your move.** Write `luck(ranks, rule, draws)`.

- `ranks`, `[layer, state, capital]`: `ranks[l, i, j]` is the place of country `j`'s capital when the lens reads country `i`'s state at layer `l`. So country `i`'s own capital is at `[l, i, i]`.
- `rule(places)` takes places of shape `[layer, country]` and returns a score between 0 and 1. It's your `recall`, with the best layer for each country.
- `draws` is how many random exchanges to make.

First score the right capitals. Then, for every draw, give each state the capital of a random country. Use each capital once, and give a state the same wrong capital at *every* layer. Return three things: the lens's score, the lucky scores as one tensor, and the share of lucky scores that are at least as high as the lens's.

**Make a prediction first:** GPT-2's logit lens has nine layers. By luck, will it score like nine independent tries (89%), like one (22%), or in between? And which of SmolLM2's two scores is more than luck: the 82%, the 15%, both or neither?

<details><summary>Hint</summary>

`torch.randperm(n)` puts the numbers 0 to n − 1 in a random order. How many of these orders do you need for one draw, if a state has to keep its wrong capital at all layers?

</details>

```bash
python -m research_track.blocks.B06.w28b
```

**Look at the result.** Would you publish the 82%? And the 15%? What would the random matrix have told you about each?

<details><summary>Answer</summary>

![What each reader scores, and what it would score by luck](figures/W28b.png)

**In between.** GPT-2's logit lens scores 44% by luck, like 2.3 independent tries, although it has nine layers. The random matrix scores 88% by luck. For that reader the nine tries are real.

**Publish the 82%, not the 15%.** With the capitals exchanged, SmolLM2's lens has the asked capital in its top ten for 61% of the countries, and only 3 of 1,000 exchanges reach 82%. So the lens reads something, although it barely beats a random matrix. Its 15% beats the random matrix as well, but 18% of the exchanges do as well or better.

**If you shuffle each layer separately**, SmolLM2's luck rises from 61% to 76%, and 22% of the exchanges reach the 82%. Every layer has become a new try, and you'd have thrown away a real finding. A random matrix as the yardstick makes the same mistake.

**Luck differs from lens to lens, even in one model:**

| Luck, best of nine depths, top ten | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| Logit lens | 44% | 75% | 67% |
| J-lens | 41% | 54% | 44% |
| Nine new tries | 89% | 92% | 90% |

(The run behind this table and the exact places above takes about 22 minutes and isn't in the notebook: `python -m research_track.blocks.B06.w28_models`.)

A random matrix tells you how generous a rule is. How lucky your lens is, only your lens can tell you.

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

A trained matrix carries the vector into the last word of each question, just before block 9, and GPT-2's last three blocks give the answer. We'll call this a **reader**. It is a small version of the activation oracle in [7.3](../../../chapter7_activation_to_language/instructions/pages/03_[7.3]_Mini_Activation_Oracles.md), a language model trained to answer questions about vectors. GPT-2 itself stays as it is. We train only the matrix and a bias, on 2,000 sentences like this one.

On new sentences the reader gets 94% of the people, 98% of the things and 99% of the places right. But what does it go by? A **swap test** can tell: change one word of the sentence, keep the rest, and see whether the answer changes. If the reader looks for the place, its answer to "where" should follow the place and nothing else.

**Your move.** Write `swap_test(ask, sentences, slot)`. It gives every sentence a new word in one slot and returns the share of answers that change, a number from 0 to 1.

- `sentences` is a list of dictionaries, such as `{"person": "Emma", "verb": "left", "thing": "drink", "place": "office"}`.
- `slot` is the word to swap: `"person"`, `"thing"` or `"place"`.
- `ask(sentences)` writes the sentences, turns each into a vector and returns the reader's answers to "where", one word per sentence.

Take each new word from another sentence in the list, one that has a different word in that slot. Keep the other three words as they are.

We run your test on three kinds of sentences: *Emma left the drink in the office.*, like the training sentences, then *Emma left the drink.*, and *In the office, Emma left the drink.*

**Make a prediction first:** we swap one word at a time in all three kinds. Take the second one. There's no place in *Emma left the drink.* We ask "where", then swap only the drink for something else and ask again. How often does the answer change?

<details><summary>Hint</summary>

`{**sentence, slot: new}` copies a sentence with one new word. To find that word, start at the next sentence and go on, past the end of the list and around, until one has a different word in this slot.

</details>

```bash
python -m research_track.blocks.B06.w29
```

**Look at the result.** The sentences in the last group do name a place. Yet their bars look like those of the second group, where no place is named. What do these two kinds of sentences have in common?

<details><summary>Answer</summary>

![How often the answer to where changes after each swap](figures/W29.png)

Both end with the thing, and that's what the answer follows. Another thing changes it for 199 of 200 sentences without a place, and for 94% of those with the place in front. Without a place, the reader names the thing itself in 53% of the sentences, and in another 40% a place that nobody mentioned.

With the place in front, it names the right place in only 6% of the sentences. Always saying *church* would score just as well. Another place does change 39% of these answers, but in only 10 of 198 cases to the new place. (Two of our 200 swaps recreate a sentence from the list, so we leave them out.) Even another person changes 30%.

A count of changed answers can miss smaller shifts, so we also checked how sure the reader is. In the first group, its answer is typically about 600 times as likely as the runner-up, and another thing or person doesn't lower that. In the other two groups, it's only 5 and 3 times as likely.

Here is what the reader says for one sentence, with three different things:

| Sentence behind the vector | X = drink | X = key | X = sword |
|:--|:--|:--|:--|
| *Emma left the X in the office.* | office | office | office |
| *Emma left the X.* | drink | key | kingdom |
| *In the office, Emma left the X.* | drink | key | temple |

</details>

**What did it learn, then?** In every training sentence, the place was the last word before the full stop. It was also the last noun. Which of the two does the reader go by? *Emma left the drink in the office today.* pulls them apart. How often will it still name the office?

<details><summary>Answer</summary>

| Sentences that end in | Right place |
|:--|--:|
| *in the office.* | 99% |
| *in the office again.* | 38% |
| *in the office too.* | 28% |
| *in the office today.* | 24% |
| *in the office by accident.* | 4% |

With *again*, *too* and *today*, the place is still the last noun. So the reader learned something closer to "whatever stands just before the full stop". After *Emma left the drink in the office by accident.*, it says *hospital*. With a sword instead of the drink, it says *suit*.

The vector isn't to blame. A **linear probe**, one matrix that goes straight from the vector to a list of places, finds the place in 199 of 200 new sentences if we train it on 1,000 with the place first. The reader never learned to look for it.

**The point.** The first group of bars looks perfect, but only for sentences like the training ones. Test other word orders, too, and sentences without the answer.

</details>

**Break it.** The next sentence usually has another thing anyway. So this version swaps nothing, and compares each answer with the next sentence's answer. What would it tell you about the first kind of sentence?

<details><summary>Help - what should I see?</summary>

That the answer to "where" follows everything. It changes 94% of the time for "another thing" and 98% for "another person", instead of 1% and 1%. But the next sentence has another place too. When several words change at once, you can't tell which one mattered.

</details>

### Second exercise · Does the reader name the wrong place, or is it lost?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

*In the office, Emma left the drink.* The reader rarely finds this office. Two explanations are left:

- **It goes by position.** It names the last word that could be a place.
- **It's lost.** It knows one kind of sentence, and after any other kind it says all sorts of words.

A sentence with two places can tell: *In the office, Emma talked about the garden.* It happened in the office. The garden is only mentioned.

There's also an obvious repair. We train a second reader with as many sentences and steps, but in half of its sentences the place comes first. On new sentences with the place first, it names the right one 77% of the time instead of 6%. Does it now know where things happen?

**Your move.** Write `two_places(ask, sentences, place_first)`. For two word orders, it returns how often the reader names the true place, the other place and neither.

- `sentences` is a list of dictionaries, such as `{"person": "Emma", "verb": "left", "thing": "drink", "place": "office", "other": "garden"}`. It happened in the `place`. The `other` place is only mentioned.
- `place_first` is a template, `" In the {place}, {person} talked about the {other}."` Templates start with a space.
- `ask(template, sentences)` fills in the template and returns the reader's answers to "where", one word per sentence.

Add two controls. Write a second template with the same words, in which the true place comes last. And ask about every sentence twice, the second time with its two places exchanged. Return `{"place first": shares, "place last": shares}`, with `shares` such as `{"true": 0.2, "other": 0.5, "neither": 0.3}`.

**Make a prediction first:** what will each of the two readers say most often after *In the office, Emma talked about the garden.*: the office, the garden, or neither?

<details><summary>Hint</summary>

Imagine a reader that says *office* whatever you ask. How often would it be right on the sentences as they are? And how often once every sentence comes in both versions?

</details>

```bash
python -m research_track.blocks.B06.w29b
```

By itself, this command trains both readers first, about four minutes on our laptop. In the notebook, the first one is already there.

**Look at the result.** The second reader passes the old test. What did its new training sentences teach it, and what could they not teach it?

<details><summary>Answer</summary>

![Which of the two places each reader names](figures/W29b.png)

**The first reader goes by position.** When the true place comes first, it names the other one 74% of the time [69, 79] and the true one 2% of the time. In the other order, it's right for 78%. (Always naming the last place would score 0% and 100%.) So it isn't lost. It answers a different question: which place came last?

**The second reader isn't repaired.** When the true place comes first, it names that one for 16% [12, 20] and the other one for 41% [36, 46]. Its training sentences had a single place each, so nothing taught it to choose. For *In the office, Emma talked about the garden.* it says *office*, which looks right. Exchange the two places, and it still says *office*. That's why every sentence comes in both versions.

</details>

**Does the vector say which place is the true one?** We train a linear probe on 1,000 sentences with two places, and test it on new ones. How often will it find the true place when that comes first?

<details><summary>Answer</summary>

**Nearly always.** The probe finds it for 98% of the new sentences when it comes first. One trained on W29's sentences names the *other* place 97% of the time. What a reader looks for depends on its training sentences.

</details>

**Would the reader of a newer model go by position, too?** We trained both readers on SmolLM2 and Qwen2.5, at the same share of their depth. (This run takes about two minutes on a GPU and isn't in the notebook: `python -m research_track.blocks.B06.w29_models`.)

<details><summary>Answer</summary>

| The true place comes first | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| First reader, one place: right | 6% | 13% | 8% |
| First reader, two places: the other one | 74% | 13% | 34% |
| First reader, two places: neither | 24% | 85% | 62% |
| Second reader, one place: right | 77% | 70% | 73% |
| Second reader, two places: the true one | 16% | 10% | 31% |
| Second reader, two places: the other one | 41% | 15% | 21% |

**In SmolLM2, the first reader really is lost.** It says *park* for 169 of 240 sentences. With one place, it fails just like GPT-2's, and only the second place shows that the reason differs. Qwen2.5's lies in between. The repair disappoints in all three models, although a probe trained on two places finds the true one at least 98% of the time. (A second seed moves these shares by up to 7 points.)

**One limit.** These are short sentences from a few templates. A reader trained on two places might well learn to choose. We didn't try.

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
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on this exercise.
> ```

W29's reader always had an answer. Now it may say *unknown*. Four in ten of its training sentences leave a fact out, and *unknown* is then the right answer. It learns this well: for every new sentence like *Emma left the drink.*, it answers "where" with *unknown*.

We add a second safety net, called **selective prediction**: pass an answer on only if the reader is confident enough. We'd like at most 10% of those answers to be wrong. To make that a real test, we choose the threshold on 1,920 sentences that end in four ways: nothing extra, *again*, *too* and *today*. The reader trained on the first kind only.

**Your move.** Write `choose_threshold(confidence, correct, answered, risk)`. The first three have shape `[sentence]`.

- `confidence` is the probability of the reader's top word.
- `answered` is false where that word is *unknown*.
- `correct` is true where the word is the right one. If the sentence names no place, any place is wrong and *unknown* is right.
- `risk` is the promise, 0.10.

An answer is *given* if `answered` is true and its confidence is at least the threshold. Try the confidence of each given answer as the threshold, and return the lowest one that keeps the promise: at most `risk` of the given answers are wrong. If none does, return `float("inf")`.

**Make a prediction first:** we freeze the threshold and add two words: *Emma left the drink by accident.* There's still no place in it. How often does the reader say *unknown*: almost always, almost never, or about half the time?

<details><summary>Hint</summary>

Don't stop at the first threshold that fails. A strict one can break the promise while a looser one keeps it. Answers with equal confidence are given together.

</details>

```bash
python -m research_track.blocks.B06.w30
```

**Look at the result.** We chose the threshold on sentences like those in the first two rows. Add up their two counts on the right. Did the threshold keep its promise of 10%?

<details><summary>Answer</summary>

![How often the reader says unknown, and how many of its confident answers are wrong](figures/W30.png)

Nearly, if you count everything together: 17 of 140 answers are wrong, 12% [6, 19]. For the second reader it's 9%. (Every sentence comes with four endings, so for this interval we draw whole sentences with all their endings.) But 109 of the 140 answers come from plain sentences, with no mistake among them. After *again*, *too* and *today*, 17 of 31 are wrong. The sentences we chose the threshold on already showed it: there it's 28 of 72. A promise kept on a pool says nothing about its parts.

</details>

**And after *by accident*?** Compare the third row with your prediction. Why doesn't the threshold help?

<details><summary>Answer</summary>

The reader never says *unknown*. For 83% of these sentences without a place it says *hospital*. W29's reader did so too, 122 times out of 200, before anyone taught it to say *unknown*. Half of our test sentences do name a place. Even so, all 62 answers that pass the threshold after *by accident* are wrong. The threshold stops hesitant inventions, but not confident ones.

</details>

**Is the reader just counting?** Here is a rule that never reads a word: say *unknown* if the sentence has five tokens. It's right for all 2,000 training sentences, and it also drops from 100% to 0% when you add *by accident*. Which sentence would tell the two apart?

<details><summary>Answer</summary>

| Sentence | Tokens | Rule says *unknown* | Reader says *unknown* |
|:--|--:|:--|--:|
| *Emma left the drink.* | 5 | yes | 100% |
| *Emma left the drink by accident.* | 7 | no | 0% |
| *By accident, Emma left the drink.* | 8 | no | 93% |
| *Emma visited the office.* | 5 | yes | <1% |
| *Emma left the drink and the lamp.* | 8 | no | 2% |

The third and fourth rows say no. (The diamonds in the figure show the rule, too.) With the two words in front, the reader is back to *unknown*. For sentences like the fourth, it names the right place in 119 of 120. But the last row shows that it doesn't look for a place, either: to "where", it answers *lamp*. We can rule out plain counting, but we can't name the exact rule.

</details>

**Does the vector show that no place is named?** We trained a linear probe on the reader's two kinds of sentences, with a place and without. After *by accident*, it notices the missing place 0% of the time. Can we conclude that the vector doesn't show it?

<details><summary>Answer</summary>

No, and this question fooled us twice. The 0% is only the probe's cut-off: a score above 0.5 means "no place", and the two extra words push all scores below that. Compare two sentences instead, one of each kind, both with *by accident*. The one without a place gets the higher score in 100% of such pairs. A coin flip gets 50%.

Then the second trap. In all these pairs, the sentence without a place is also three tokens shorter, so a probe for length would do just as well. These two are equally long: *Emma left the drink and the lamp by accident.* and *Emma left the drink in the office by accident.*

| After *by accident*: pairs in the right order | The one without a place is shorter | Both are equally long |
|:--|--:|--:|
| Probe trained on the reader's two kinds of sentences | 100% | 86% |
| Probe trained on short and long sentences of both kinds | >99% | 100% |
| The reader's own probability of *unknown* | >99% | 64% |

The second row settles it: the vector does show that no place is named. The reader mostly misses it, probably because in its training sentences a missing place always came with a shorter sentence.

</details>

**Break it.** This version forgets `answered`, so every right *unknown* counts as a right answer. What happens to the promise?

<details><summary>Help - what should I see?</summary>

The threshold drops from 0.960 to 0.912, because all those easy *unknown*s hide the wrong answers. On new sentences with the same four endings, 17% of the given answers are now wrong [11, 24]. With *by accident*, 112 wrong answers get through instead of 62.

</details>

### Second exercise · A better reader, or only a bolder one?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

The reader's training sentences are too much alike, so let's make them more varied. We add *again*, *on Monday*, *last week* or *for a friend* to half of the training sentences with a verb, and train a new reader. Your function chooses its threshold on the same sentences as before.

Then we test both on *in the rain*, which neither has seen. The old reader gets 7 answers past its threshold, and only 1 of them is wrong. The new one gets 149 past, and 85% of those are wrong. Is it only bolder, or did it get worse? To find out, let both readers give the same number of answers.

**Your move.** Write `wrong_in_top(confidence, correct, answered, counts)`. It returns how many of each reader's surest answers are wrong.

- `confidence`, `correct` and `answered` mean the same as in the first exercise, now with shape `[reader, sentence]`. The old reader comes first, and both saw the same sentences. Remember that *unknown* isn't an answer.
- `counts` is a list of numbers of answers, such as `[24, 60, 120]`.

For each number in `counts`, take that many of the reader's surest answers. What share of them is wrong? As the control, what share would you expect to be wrong if the reader picked that many of its own answers at random? Return both in the shape `[reader, 2, count]`, the control second. If a reader has fewer answers than that, put `nan` in both places.

**Make a prediction first:** both readers give their 24 surest answers. Is the new one wrong less often after *today*? After *by accident*? After *in the rain*?

<details><summary>Hint</summary>

Drop a reader's *unknown*s before you sort. And you don't need to draw anything for the control: on average, how does a random handful compare to the whole bag?

</details>

```bash
python -m research_track.blocks.B06.w30b
```

By itself, this command trains both readers first, about four minutes on our laptop. In the notebook, they're already there.

**Look at the result.** After *by accident*, the old reader's line lies almost on its dotted line. What does that say about its confidence, and about any threshold you could have chosen?

<details><summary>Answer</summary>

![Wrong answers among each reader's surest answers, after three endings](figures/W30b.png)

Its confidence is worth nothing here. Its surest answers are wrong as often as a random handful, so no threshold could have saved them. (Two of the orange lines stop early. The new reader says *unknown* to the remaining sentences, so it has no more answers to give.)

</details>

**Is the new reader better, or only bolder?** Compare the two solid lines for each of the three endings.

<details><summary>Answer</summary>

Here are the 24 surest answers for these three endings and two more. The new reader never trained on any of them:

| Ending | Old says *unknown* | New says *unknown* | Old: wrong in top 24 | New: wrong in top 24 | Difference in points |
|:--|--:|--:|--:|--:|--:|
| *today* | 3% | 98% | 79% | 8% | −71 [−88, −50] |
| *in the morning* | 0% | 8% | 67% | 21% | −46 [−67, −25] |
| *for her sister* | 0% | 78% | 96% | 54% | −42 [−62, −21] |
| *by accident* | 0% | 36% | 100% | 75% | −25 [−42, −8] |
| *in the rain* | 0% | 0% | 58% | 50% | −8 [−25, +8] |

**After four of these endings, the new reader is better.** It says *unknown* more often, and with the same number of answers it makes fewer mistakes. (*In the morning* and *for her sister* resemble two endings from its training.) But better isn't good: after *by accident*, 75% of its 24 surest answers are still wrong.

**After *in the rain*, it's only bolder.** With 24 answers each, we can't tell the two apart. With 60 the difference is +3 [−3, +10] points. It gets 149 answers past its threshold instead of 7, but it doesn't choose them measurably better or worse.

</details>

**Would newer models learn to say *unknown* after *in the rain*?** We trained both readers on SmolLM2 and Qwen2.5. (This run takes about five minutes on a GPU and isn't in the notebook: `python -m research_track.blocks.B06.w30_models`.)

<details><summary>Answer</summary>

| Old reader → new reader | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| *by accident*: says *unknown* | 0% → 36% | 15% → 100% | 0% → 89% |
| *by accident*: wrong in top 60 | 100% → 77% | 37% → 20% | 88% → 70% |
| *in the rain*: says *unknown* | 0% → 0% | 0% → 0% | 0% → 0% |
| *in the rain*: wrong in top 60 | 73% → 77% | 93% → 90% | 83% → 77% |

**No.** After *in the rain*, every new reader still says *unknown* for at most 1% of the sentences without a place. With two seeds per model, only one of the six new readers makes measurably fewer mistakes in its top 60 (Qwen2.5's second, −15 points [−22, −3]). After *by accident*, a threshold isn't always hopeless: of the 24 surest answers of SmolLM2's old reader, 8% are wrong, against 75% in a random handful.

**One limit.** This is one family of short sentences and one kind of reader. Other words will move the numbers.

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
| W26 | For most of SmolLM2's capitals, the state and the question don't have to meet. |
| W27 | GPT-2's state after four blocks doesn't hold the capital. |
| W28 | SmolLM2's logit lens reads something about the country. Its 82% for the top ten isn't luck. |
| W29 | GPT-2's reader names the place that comes last, not the one where it happened. |
| W30 | After *by accident*, no threshold could have saved the first reader's answers. |

| Experiment | Rival |
|:--|:--|
| **a.** Two places in one sentence, in both orders | **1.** One of the two lists has the answer by itself |
| **b.** The same number of answers, against a random handful | **2.** With several layers to try, something always hits |
| **c.** The same lens, given only the country's name | **3.** The reader is lost after a new kind of sentence |
| **d.** Two added word lists, against a stranger's list | **4.** The state holds it, too, and this lens can't tell |
| **e.** The capitals exchanged between the countries | **5.** We only chose a bad threshold |

**Your move.** For each claim, pick the experiment behind it and its strongest rival. Write down one result that would have made you drop the claim. Then find the claim that says too much, and rewrite it so that its experiment carries it.

<details><summary>Answer</summary>

| Week | Experiment | Rival | You'd drop the claim if … |
|:--|:--|:--|:--|
| W26 | d | 1 | the sum did as well with a stranger's list |
| W27 | c | 4 | – |
| W28 | e | 2 | many of the 1,000 exchanges reached 82% |
| W29 | a | 3 | the reader mostly named neither place, as in SmolLM2 |
| W30 | b | 5 | its surest answers were wrong clearly less often than a random handful |

**W27 says too much.** The lens finds *Budapest* from the name alone. That takes away our evidence that the state held the capital. It doesn't show that the state lacked it. No result of this experiment could rule out the fourth rival. What it does carry: "This lens finds the capital from the country's name alone, so a hit doesn't show that the state held it." You'd drop *that* if the name did much worse than the state, in a form the lens can read.

When a good score falls, it's tempting to claim the opposite. Usually you know less than before, not something else.

None of this makes readers useless. In W29 and W30, a plain probe found what the reader missed, in the same vector. It shows what to run before you believe one.

</details>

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
