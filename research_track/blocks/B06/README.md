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

Two words appear throughout. The **donor** is the text a hidden state comes from. The **receiver** (or reader) is whatever turns that state into words. "The state after four blocks" is the residual stream once four of GPT-2's twelve blocks have run. Ranges in brackets are 95% intervals over the donors we tried. They say nothing about other prompts or other models.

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
> You should spend up to 15 minutes on this exercise.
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

**Make a prediction first:** the Patchscope gets 79% of the capitals, 86% of the languages, 69% of the opposites and 85% of what comes next. On which of the four will your sum keep up?

<details><summary>Hint</summary>

Add up all the rows, take away the row itself, and divide by one less than the number of rows.

</details>

```bash
python -m research_track.blocks.B06.w26
```

<details><summary>Help - how should I interpret this?</summary>

![How often the Patchscope and the sum name the right word](figures/W26.png)

Your sum keeps up on capitals (86%) and languages (79%). The gaps to the Patchscope, +7 points [−7, +21] and −7 points [−21, +7], are too small to call. On opposites it falls to 6%, and on what comes next to 0%.

Neither list gets anywhere alone. The receiver's is right for at most 4% of the donors, and the donor's for at most 7%, even after you subtract the others. Give each donor somebody else's list and the sum gets nothing right.

**So who supplied the word?** For capitals, both did. The receiver says "a capital goes here" and the donor says "Cuba". *Havana* is in place 323 of one list and place 20 of the other, and it comes first in the sum. The donor's part is modest. Let only the 42 capitals compete, and its list picks the right one for 86% of the countries.

So we can go one step cheaper and read the donor *before any block has run*, when its state is only the embedding of *Cuba* plus one for its position. Among the 42 capitals, that list picks the right one for 98%. The sum with it still gets 81% of the capitals and 64% of the languages. (Leave the position out, and it gets only 22 of the 42 capitals, but just as many languages.) It's enough that *Cuba* sits closer to *Havana* than to the other capitals. Spelling helps, too: this sum finds 15 of the 15 languages that start like their country (*Germany*, *German*) and 3 of the other 13. With the donor read after four blocks, it's all 15 and 7 of the other 13. A right answer is no evidence that the state held anything more.

Opposites are different. For *rich*, the sum says *richer* and the Patchscope says *poor*. Perhaps we read the donor at the wrong depth? We tried all 13, and the best one gets the sum to 31%. Here the blocks after the patch do something with the state that this sum doesn't. (If we let methods repeat the donor, the sum would do so for 42% of these words.)

**Other words, other countries.** Reword the question as *Italy: Rome. In x:* and the Patchscope drops to 26%. With *Italy: Rome. x:* it gets 48%. The sum stays at 81% both times. On 57 countries whose capitals take several tokens, both do worse. Counting the first token, the Patchscope gets 35% and the sum 25%, a gap of −10 points [−21, 0].

**One limit.** Equal scores don't mean equal methods. The two give the same word for only 76% of the 42 countries. For *Germany* the Patchscope says *Berlin* and the sum says *Munich*. For *Syria* the sum says *Damascus* and the Patchscope says *Aleppo*. Your sum is a baseline, not an explanation of how the Patchscope works.

Before you credit a reader with finding a fact, add a cheap baseline that never joins the state and the question. If it does as well, right answers alone can't tell you what the state held.

</details>

**Break it.** This version forgets to subtract the other donors. What will its most common answer be: a capital, a country, or neither?

<details><summary>Help - what should I see?</summary>

Neither. The most common answer is *L*, for 20 of the 42 countries, because a few tokens score high for every donor. Capitals fall from 86% to 7%. Next to this baseline the Patchscope looks brilliant. A careless baseline flatters any reader.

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
> You should spend up to 20 minutes on this exercise.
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

**Make a prediction first:** at the country itself (*In Hungary*), the word embedding already has the capital in its top ten for 85% of the 46 countries. How will your lens compare with it there, and one word later (*In Hungary the*)?

<details><summary>Hint</summary>

`torch.func.jvp(run, (states,), (push,))` returns the output and its slope along `push`, which must have the shape of `states`.

</details>

```bash
python -m research_track.blocks.B06.w27
```

<details><summary>Help - how should I interpret this?</summary>

![How often four readers find the capital, at the country and one word later](figures/W27.png)

At the country, your lens gets 89%. That sounds impressive until you look at the embedding. The gap is +4 points [0, +11]. *Hungary* and *Budapest* are neighbours in GPT-2's vocabulary, so a hit here says little about the state.

One word later is the better test. The word *the* has the same embedding after every country, so the embedding falls to 0%. The logit lens gets 2%. Yours gets 37% [25, 51], and *In Hungary the* now reads

> Hungarian, Hung, Budapest, Hungary

So *the* had heard about Hungary. Most countries still fail. For France the lens prints *agents, ,—, whilst, Stur*, and *Paris* is in place 69.

**Did it find the capital, or just the country?** One word later, your lens lists the country's own name for 57% of the countries, more often than the capital. Of the 17 capitals your lens finds one word later, 14 share the top ten with the country's own name. So we built a rival. It uses your lens only to pick one of the 46 country names, and then reads ten words off that name's embedding, like the first reader. It picks the right country 96% of the time and lists the capital for 80%, against your 37%.

Is that a fair fight? The rival picked from 46 names, and your lens from 50,257 words. So let only the 46 capitals compete, for both, and count how often the right one comes first. Now your lens gets 85% and the rival 93%. Most of the gap came from the rules, and W28 is about exactly that.

What's left is this: a reader that knows nothing but the country's name does at least as well as yours. And when we remove the direction of the country's own unembedding vector from your lens's output, before the final normalization, its 85% falls to 39%. (That takes away a part of the capital, too, since the two are neighbours.) So *the* carries *Hungary*, and *Budapest* may only come along with it, as in W26.

**Where does the gain come from?** Mostly from later positions. If a push can change only the final state at its own position, the lens drops to 26% at the country and 15% one word later.

**We made a choice for you.** We subtracted the average over the countries. Without that, the J-lens finds the capital for 0% of the countries one word later (median place 6,918). It reads how *Hungary* differs from other countries, not the state as a whole.

**Can it also forecast?** Replace one country's state with another's and compare the real change in the final states with two forecasts. The local one uses the slope at this very sentence, and the average one is yours. An error of 1 is what you'd get by forecasting no change at all.

| How far we swap | Error, local | Error, average | Cosine, local | Cosine, average |
|:--|--:|--:|--:|--:|
| 1% of the swap | 0.01 | 0.88 | 1.00 | 0.56 |
| 100% of the swap | 0.57 | 0.87 | 0.83 | 0.64 |

The local slope is almost perfect for a tiny change and poor for a full swap. The average points roughly the right way and is far off in size at any distance. Use it to read, not to predict what an edit will do.

**One limit.** The score depends on the texts we average over. Four other texts of the same length give 33%. Cut our own texts into pieces of six tokens, which leaves fewer later words to respond, and it falls to 15%. Compare two J-lenses only if they used texts of the same length.

</details>

**Break it.** This version pushes only the last position of each text. The code runs and the shapes are right. What has it lost?

<details><summary>Help - what should I see?</summary>

Your lens gets 11% at the country and 4% one word later. Its bar is now identical to the one above it. The last position has no later words, so there is nothing left to block, and the part that did most of the work is gone. Only four positions go into the average, instead of 192.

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
> You should spend up to 10 minutes on this exercise.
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

**Make a prediction first:** the random matrix scores 0% under the first rule. What will it score under the third?

<details><summary>Hint</summary>

Start with `ranks < k`. Row 0 is a real choice, so write `if chosen_layer is None` rather than `if chosen_layer`.

</details>

```bash
python -m research_track.blocks.B06.w28
```

<details><summary>Help - how should I interpret this?</summary>

![How often each reader finds the capital under three rules, and layer by layer](figures/W28.png)

The random matrix scores 0% under the first rule, 23% under the second and 87% under the third. That's the average of 20 random matrices. The lowest gets 76% and the highest 96%, the dotted line in the figure. For the two lenses the solid line is a 95% interval over the countries. Nothing about the reader changed. Asked for any word at all after *In Hungary the*, the first of them says *tape, warm, overed, lucky*.

You could have worked this out in advance. If only 46 capitals compete and none is favoured, the chance of being in the top ten is 10/46, which is 22%. If the nine layers are independent tries, the chance that at least one works is 1 − (36/46)⁹ = 89%.

**Generous rules also hide differences.** Under the third rule both real lenses score 100%, and noise is close behind. Under the first they score 85% and 89%, and noise is at 0%. The third rule isn't worthless, but it needs its own control. Use it to look for the capital of some *other* country: the random matrix still "finds" 88%, the logit lens only 43% and the J-lens 39%. Hiding the other words helps a real reader too. The share of countries where the logit lens puts the capital *first* rises from 4% to 89%.

**So is the J-lens better?** That depends on the layer. After four blocks it's 41% against 7%, a gap of +35 points [+22, +48] on the same countries. After ten blocks it's 89% against 85%. When each reader uses the layer chosen on the other half, both pick ten blocks, and the gap is +4 points [0, +11]. Offer only blocks 2 to 8 to choose from, and it's 33% against 2%, a gap of +30 points [+17, +43]. (Brackets are 95% intervals over the countries.)

W27 showed you only four blocks, and that is exactly where the J-lens leads by most. The result was real, but "the J-lens beats the logit lens" would have been too much to say. (The numbers there differ a little because we subtracted the average of all 46 countries. Here it comes from the other half.)

**One limit.** The 89% assumes nine independent tries. It fits our random matrices because each layer gets its own. Reuse one matrix at every layer and its tries stop being independent: it gets 60%, somewhere between 48% and 74%. With a real lens it depends on how strict you are. When all words compete, letting each country pick its best layer takes the J-lens only from 89% to 91% for the top ten, but from 2% to 20% for the top one.

Before you compare two lenses, fix the words that may compete, fix the layer without looking at the test items, and put a random matrix through the same rule. If you'd like to test a "plus" of your own, for example a J-lens that weights some texts more than others, add one with random weights beside it.

</details>

**Break it.** This version accepts a chosen layer and then quietly uses the best layer for the countries it's scoring. The two lenses barely move. Which bar gives it away?

<details><summary>Help - what should I see?</summary>

The random matrix. Under the second rule it rises from 23% to 35%, although a layer picked on the other half should be worth nothing to it. The plot on the right shows the mistake as well: both lines go flat, because every layer now reports the best one.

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
> You should spend up to 15 minutes on this exercise.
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

**Make a prediction first:** in the first kind, the answer follows the place, as it should. Now leave the place out: *Emma left the drink.* We ask "where", then swap only the drink for something else and ask again. How often does the answer change?

<details><summary>Hint</summary>

`{**sentence, slot: new}` copies a sentence with one new word. To find that word, start at the next sentence and go on, past the end of the list and around, until one has a different word in this slot.

</details>

```bash
python -m research_track.blocks.B06.w29
```

<details><summary>Help - how should I interpret this?</summary>

![How often the answer to where changes after each swap](figures/W29.png)

It changes for 199 of 200 sentences. For 53% of them the reader names the thing itself, and for another 40% it names a place that nobody mentioned.

Here is what it says for one sentence, arranged in different ways:

| Sentence behind the vector | X = drink | X = key | X = sword |
|:--|:--|:--|:--|
| *Emma left the X in the office.* | office | office | office |
| *Emma left the X in the office today.* | cafe | office | suit |
| *Emma left the X in the office by accident.* | hospital | hospital | suit |
| *Emma left the X.* | drink | key | kingdom |
| *In the office, Emma left the X.* | drink | key | temple |

What did it learn, then? In every training sentence the place was also the last word before the full stop. Two changes pull these apart. In *In the office, Emma left the drink.* the place comes first. The reader names it for only 6% of these sentences, and another thing still changes the answer 94% of the time. We can also put a word or two after the place:

| Sentences that end in | Right place |
|:--|--:|
| *in the office.* | 99% |
| *in the office again.* | 38% |
| *in the office too.* | 28% |
| *in the office today.* | 24% |
| *in the office by accident.* | 4% |

The place is still there, and with *again*, *too* and *today* it's still the last noun. So the reader learned something closer to "whatever stands just before the full stop". For sentences like *Emma left the drink by accident.*, its most common answer is *hospital*, 122 times out of 200.

The vector isn't to blame. We trained a **linear probe**, one matrix that goes straight from the vector to a list of places, on 1,000 sentences with the place first. It finds the place in 199 of 200 new ones. The information is there, and the reader never learned to look for it.

**What a swap can show.** The first group of bars looks perfect: another place always changes the answer, and almost nothing else does. But that's only for sentences like the training ones. Include other word orders, and sentences that don't hold the answer.

**Check the denominator.** Did the answer change? We count all 200 sentences. Did it name the new place? The worked solution checks 198 swaps in each word order. Two swaps recreate sentences already on the test list. The code counts only swapped sentences absent from the original list, so it skips both. Your count can differ if you choose other swaps.

**What doesn't matter.** Leading questions don't pull the answer: put *Everyone says it was the kitchen.* in front, and "where" stays right. Three checks fail as they should: GPT-2 with the question alone says *early*, and neither the first word's vector nor the full stop's vector without the matrix gives a single right place.

[7.3](../../../chapter7_activation_to_language/instructions/pages/03_[7.3]_Mini_Activation_Oracles.md) shows an oracle inventing answers about names it never saw. Here every word is familiar, and only the sentence around it is new.

**One limit.** Our reader trained on a single sentence pattern, so a shortcut was easy to find. To go further, add sentences with the place first to `trained` and see which failures go away.

</details>

**Break it.** The next sentence usually has another thing anyway. So this version swaps nothing, and compares each answer with the next sentence's answer. What would it tell you about the first kind of sentence?

<details><summary>Help - what should I see?</summary>

That the answer to "where" follows everything. It changes 94% of the time for "another thing" and 98% for "another person", instead of 1% and 1%. But the next sentence has another place too. When several words change at once, you can't tell which one mattered.

The opposite slip is easy to make as well: take the next sentence's word without checking that it's different. Then some sentences keep their word, and the rates come out too low.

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

## W30 · How much does the reader invent?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

W29's reader always had an answer. Now it may say *unknown*. Four in ten of its training sentences leave a fact out, and *unknown* is then the right answer. It learns this well: for every new sentence like *Emma left the drink.*, it answers "where" with *unknown*.

We add a second safety net, called **selective prediction**: pass an answer on only if the reader is confident enough. We'd like at most 10% of those answers to be wrong. To make that a real test, we choose the threshold on 1,920 sentences that end in four ways: nothing extra, *again*, *too* and *today*. The reader trained on the first kind only.

**Your move.** Write `choose_threshold(confidence, correct, answered, risk)`. The first three have shape `[sentence]`.

- `confidence` is the probability of the reader's top word.
- `answered` is false where that word is *unknown*.
- `correct` is true where the word is the right one. If the sentence names no place, any place is wrong and *unknown* is right.
- `risk` is the promise, 0.10.

An answer is *given* if `answered` is true and its confidence is at least the threshold. Try the confidence of each given answer as the threshold, and return the lowest one that keeps the promise: at most `risk` of the given answers are wrong. If none does, return `float("inf")`.

**Make a prediction first:** we freeze the threshold and add two words: *Emma left the drink by accident.* There's still no place in it. How often does the reader still say *unknown*?

<details><summary>Hint</summary>

Don't stop at the first threshold that fails. A strict one can break the promise while a looser one keeps it. Answers with equal confidence are given together.

</details>

```bash
python -m research_track.blocks.B06.w30
```

<details><summary>Help - how should I interpret this?</summary>

![How often the reader says unknown, and how many of its confident answers are wrong](figures/W30.png)

Never. For 83% of these sentences without a place it says *hospital*. W29's reader did that too, before anyone taught it to say *unknown*. The other four new endings, such as *in the rain*, never get an *unknown* either.

**What the threshold lets through.** We test each ending on 240 sentences, and half of them do name a place. With *by accident*, 62 answers pass the threshold and all of them are wrong. The threshold stops hesitant inventions, but not confident ones.

And the promise? On new sentences with the first four endings, 12% of 140 answers are wrong [6, 19], and 9% for the second reader. (Four versions of one sentence aren't four independent tries, so for this interval we draw whole sentences with all their endings.) That looks like the promise, but 109 of the 140 answers come from plain sentences, with no mistake among them. After *again*, *too* and *today*, 17 of 31 are wrong. The second reader hides the same thing: no mistake in 95 plain answers, and 10 of 15 wrong after those three endings. One extra word was enough, and the sentences we chose the threshold on already showed it: there it's 28 of 72. A promise kept on a pool says nothing about its parts.

**Check the interval.** The 960 test sentences come from 240 base sentences. We draw 240 with replacement, keeping their endings together and the threshold fixed. We repeat this 4,000 times and take the middle 95% of the rates. We skip draws with no answers when measuring how often an answer is wrong. A rule that gives the same rate on every draw has a zero-width interval here.

**Which cue does the reader use?** Here is a rule that never reads a word: say *unknown* if the sentence has five tokens. It's right for all 2,000 training sentences, and it also drops from 100% to 0% when you add *by accident*. So is the reader just counting? Before you read on, think of a sentence that would tell. We moved the extra words to the front:

| Sentence | Tokens | Rule says *unknown* | Reader says *unknown* |
|:--|--:|:--|--:|
| *Emma left the drink.* | 5 | yes | 100% |
| *Emma left the drink by accident.* | 7 | no | 0% |
| *By accident, Emma left the drink.* | 8 | no | 93% |
| *Emma visited the office.* | 5 | yes | <1% |

The sentence got longer, and the reader is back to *unknown*. The other four openings give 58% to 98%. For sentences like the last row, it names the right place in 119 of 120. So it isn't just counting. Like W29's reader, it mostly goes by what stands right before the full stop. After a thing it says *unknown*, and after a place it names the place. After other words it often guesses a place that goes with them: *school* for *for her sister* (92%), *forest* for *in the rain* (57%).

That isn't the whole story. *Emma never really left the drink.* also ends with the thing, but sentences like it get *unknown* only 27% of the time. Sentences like *Emma fell by accident.* or *Emma won by accident.* have five tokens and no place, and there our two readers disagree: 13% and 87%. We can rule out plain counting, but we can't name one exact rule.

The vector does show that the place is missing. A linear probe trained on sentences with *by accident* notices it 100% of the time. One trained on plain sentences notices it 0% of the time.

**Does more varied training fix it?** Partly. We added *again*, *on Monday*, *last week* or *for a friend* to half of the training sentences with a verb. The new reader says *unknown* 98% of the time for *today* and 78% for *for her sister*, though it trained on neither. It's still 36% for *by accident* and 0% for *in the rain*. Its threshold is also lower, so *in the rain* now gets 149 answers through instead of 7. Of those, 85% are wrong. Each reader has its own threshold. We haven't compared their error rates at the same number of answers.

The oracle in [7.3](../../../chapter7_activation_to_language/instructions/pages/03_[7.3]_Mini_Activation_Oracles.md) couldn't say "I don't know" at all. This one can, but only when the sentence ends the way it expects.

**One limit.** This is one family of short sentences and one kind of reader. Other words will move the numbers.

</details>

**Break it.** This version forgets `answered`, so every right *unknown* counts as a right answer. What happens to the promise?

<details><summary>Help - what should I see?</summary>

The threshold drops from 0.960 to 0.912, because all those easy *unknown*s hide the wrong answers. On new sentences with the same four endings, 17% of the given answers are now wrong [11, 24]. With *by accident*, 112 wrong answers get through instead of 62.

</details>

### Looking back

<details><summary>All five weeks in one table (open it after W30)</summary>

Five readers looked good, and each time something cheaper explained part of it.

| Week | It looked as if | What else explains it | What gave it away |
|:--|:--|:--|:--|
| W26 | the state held *Havana* | *Cuba* is close to *Havana* before any block runs | two word lists that never meet |
| W27 | the lens found the capital | the state carries the country, and its name brings the capital along | a rival that knows only the country's name |
| W28 | the lens scored 87% | nine tries among 46 names | random numbers under the same rule |
| W29 | the reader found the place | it names what stands before the full stop | swapping another word |
| W30 | the promise was kept | easy sentences hid the mistakes | counting each kind of sentence by itself |

None of this shows that readers are useless. In W29 and W30 a plain probe found the missing fact in the same vector. It shows what to run before you believe one.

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
