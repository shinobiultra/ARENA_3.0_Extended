# What can a demo establish?

*The capital of Germany is Berlin. The capital of France is*, and GPT-2 says *Paris*. Now we reach into the network, replace what it computed at *France* by what it computes at *Italy*, and it says *Rome*. That's a good demo. But what have you learned from it? That this state holds the country?

In these five weeks you'll run five small demos on GPT-2 Small. Each one suggests an obvious conclusion, and each time one more comparison changes it.

| Week | What you'll do |
|:--|:--|
| W01 | Read a clock's hour from GPT-2's states, then ask whether GPT-2 reads it there too |
| W02 | Train a cue away twice, once with 7 million weights and once with 768 |
| W03 | Let one block of GPT-2 see the future, and find out who benefits |
| W04 | Copy *France* from another sentence into a prompt about capitals, and see what GPT-2 says |
| W05 | Score texts by how well GPT-2 predicts them, then let random words cheat |

You need PyTorch and a first look at transformers, as in [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md) and the beginning of [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md).

Work in the [exercises notebook](What-a-Demo-Shows_exercises.ipynb) and compare with the [solutions notebook](What-a-Demo-Shows_solutions.ipynb). Everything runs on a CPU. On our busy laptop, with four threads, each week took about a minute. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

GPT-2 turns every token into a list of 768 numbers, its **state**, and twelve blocks change that state one after the other. "The state after four blocks" is the list once four of them have run. GPT-2 was trained to predict the next token, so each state can only depend on the tokens up to its own. Ranges in brackets are 95% intervals. Each section says what they cover, for example sentences or texts. They say nothing about other models.

Each week asks for a prediction before you run anything. Write it down. Keep one [experiment note](../../guides/note.md) with the pair you compared, the result that could have changed your mind, and the control you'd run next.

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question in small examples that you can check by hand. They need only Python and NumPy.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m research_track.blocks.B01.investigation --week all
```

Replace `all` with the current week to see just its comparison.

## W01 · Read the clock, then try the sky

> ```yaml
> Difficulty: 🔴⚪⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

GPT-2 reads this sentence:

> The clock shows nine and the sky looks blue.

We stop it after six of its twelve blocks and look at the word *nine*. There, GPT-2 has 768 numbers for the word, its **state**. What do they mean?

We build a **reader**. It has a bank of 120 phrases, and for each phrase the state at its last word. It lists the phrases whose states point most nearly the same way as ours (the highest **cosine similarity**):

> We met at nine · The film starts at nine · Dinner is at nine

The phrases fit. So the state holds the hour, and GPT-2 uses it to tell the time. Or does it?

Let's ask GPT-2. We add *The clock shows*, and it answers *nine*. Now we run the same sentence with *two* instead of *nine*, take the state at *two*, and put it in place of the state at *nine*. If GPT-2 uses that state, its answer should change. This swap is called **activation patching**. ([8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md) goes deeper.)

**Your move.** Write `answer_changes(run, states, position, donors)`.

- `states` has shape `[sentence, word, 768]`. It holds the states of all words just before one block. (Blocks count from 0 to 11.)
- `position` is the place of the word we swap, such as *nine*. It's the same in every sentence.
- `donors` has shape `[sentence, 768]`. It holds the new states, one per sentence.
- `run(states)` sends states through the remaining blocks. It returns GPT-2's scores for the next word, `[sentence, vocabulary]`.

Run GPT-2 with the swap and without it. Return one True or False per sentence: is the best next word a different one?

We use sentences about a clock and the sky, a train and a city, and a shop and its owner. After each we ask about the hour, or about the other fact (*The sky looks*).

**Make a prediction first:** just before block 0, the reader names the right hour in 168 of 168 sentences. Just before block 11, it's still 140. Will the swap fade in the same way?

<details><summary>Hint</summary>

`states.clone()` makes a copy that you can edit. `scores.argmax(-1)` gives the best word for each sentence.

</details>

```bash
python -m research_track.blocks.B01.w01
```

<details><summary>Help - how should I interpret this?</summary>

![How often the reader names the hour, and what each swap changes](figures/W01.png)

No, it collapses. The table counts sentences.

| Just before block | 0 | 6 | 9 | 10 | 11 |
|:--|--:|--:|--:|--:|--:|
| The reader names the right hour | 168 | 168 | 161 | 161 | 140 |
| Swap the hour: the best word changes | 168 | 168 | 125 | 15 | 4 |
| Swap the last word: the best word changes | 0 | 4 | 82 | 166 | 168 |

**Where did the hour go?** To the last word of the question, *shows*, where GPT-2 gives its answer. Swap that word's state just before block 10, and 166 answers change, 147 of them to the new hour. In the figure, the two lines cross. (From block 10 to 11, the reader misses 21 more hours, all in sentences built like our first one. In the other three patterns, it misses no more than before.)

**So GPT-2 has stopped using the state at *nine*?** Not quite. Your function only sees the winner. The lower panel shows how far the swap moves GPT-2's scores from the old hour to the new one. Just before block 0, a swap is the same as typing *two*, so we call that 100%. Just before block 10, it's still 21%, and towards the new hour in all 168 sentences. But the two hours only tie about halfway (at 51% on average). So the new hour wins in just 1 sentence. In the other 14 that change, a third word wins.

**Then try the sky.** Swap the hour and ask about the other fact, and the best word never changes. That's a **control**: if our swap simply broke GPT-2, this answer would suffer too. The scores of the two hours move by 8% at most, on average. The other way round is less clean. Swap the color, city or name and ask about the hour: GPT-2 still says the hour, in all but one sentence at most. But the old color's lead over the new one moves about half as far as when we ask for the color (51% just before block 0, 41% just before block 10). So a swap can move scores that nobody asked about. The phrases can't tell the two questions apart. No word sees later words, so the state at *nine* is the same for both.

**So what did the phrases show?** Less than it seemed:

- **A cheaper reader does as well.** Compare the word embeddings, before any block has run. The same word always has the same embedding, so this reader can't miss. Our list may only tell us which word stands there.
- **The reader always has an answer.** Without the right hour in the bank, it names another hour, 192 of 192 times. The best similarity only falls from 0.93 to 0.87.

**One limit.** GPT-2 only copies a word here, and the sentences reuse 12 hours and four patterns. That's why we give counts and no intervals. We count the 168 of 192 sentences where GPT-2 gets both questions right before any swap.

**The point.** The phrases, the winner and the scores gave three pictures of one state. Similar phrases tell you what a state resembles. To learn whether the model uses it, change it. Then ask how far the answer moved, not only whether it flipped.

</details>

**Break it.** This version forgets to copy the states before it edits them. What will the upper panel say about the clock?

<details><summary>Help - what should I see?</summary>

All swap lines lie at zero in every block. `edited` and `states` are the same tensor, so both runs see the swap. You'd conclude that GPT-2 ignores the clock.

(This run uses only the clock and sky sentences. The lower panel doesn't need your function.)

The swap just before block 0 gives the mistake away. It's the same as typing *two*, so the answer has to change. Always include one test that must succeed.

</details>

### Bonus · The same question in small examples

Put the clock-face query and a sky query side by side in the [viewer walkthrough](../../guides/README.md). Predict a phrase for each before showing the neighbors. Then inspect a patch at the boundary, a second patch just outside it, and one well away from the clock. Write down what is visibly inside each patch. A phrase that fits the full image can still be wrong at a small location.

The offline version uses four transparent vectors in a two-dimensional space. The clock vector is `(1, 0)`. One adjacent sky vector is `(0.8, 0.6)`. Both are unit length, so their dot product is their cosine similarity. The phrase bank contains `clock = (1, 0)`, `sky = (0, 1)` and `tower = (0.8, −0.6)`. Compute the first sky query's scores by hand. Which phrase wins?

Now keep the caption fixed and swap the first two patch vectors through an answer head. The head begins with caption logits of `[0, 0.5, 0]` and can add the patch's three scores. **Make a prediction first.** Can the same nearest-neighbor table coexist with two different swap rates? What happens if you remove `clock` only from the search bank?

<details>
<summary>Reveal the neighboring failures and the matched swap</summary>

| Offline patch | Visible label | Closest phrase | Cosine |
| --- | --- | --- | ---: |
| Clock center | Clock | Clock | 1.000 |
| Sky at clock rim | Sky | Clock | 0.800 |
| Sky above rim | Sky | Clock | 0.740 |
| Distant sky | Sky | Sky | 1.000 |

The same two patches change **0/2** answers under caption-only scoring and **2/2** when the answer head reads the patch. Removing `clock` from the *search* bank recovers both sky queries and makes the clock center retrieve `tower`. The answer head retains its own bank and both flip rates stay fixed.

Experiment 3 in the [CPU labs](../../labs/README.md) repeats the comparison on 1,000 synthetic queries at seed 2. At visual weights 0, 0.9 and 2, retrieval is 100% in every arm and the swap rates are 0%, 35.9% and 99.5%. Permuting the bank's labels gives 14% retrieval accuracy on this draw. Removing every example of class 0 forces its recall to zero, since there is now no eligible reply with that label.

</details>

**Evidence:** Retrieval and influence answer different questions. A neighbor search can expose a localization failure. To claim that a real model uses the clock patch to answer, you would need to intervene on the region and measure the resulting answer margin. The four hand-set vectors illustrate this distinction on one toy layout. The 1,000 simulated queries test the answer rule on a known generator.

**Exercise:** Save the two adjacent sky measurements and one sentence that the viewer leaves untested. Design a clock-region donor swap with the same caption and a same-size sky-region control. Predict which result would support the rival explanation that the retrieved phrase came from scene context.

## W02 · Can training make a cue disappear?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

> The answer is blue. The color of the car is

In 85% of such prompts, the hinted color is GPT-2's next word. We'll train it to stop copying, in two separate ways:

- **Training A** may change all 7,087,872 weights of block 9.
- **Training B** may change 768 numbers: one bias at the end of block 8.

Everything else stays frozen. Both trainings take 15 steps on the same 48 prompts: 12 colors for a car, a house, a shirt and a ball. We picked a step size for each (0.0002 for A, 0.3 for B), looking only at these prompts.

What should GPT-2 say once it ignores the hint? Before training, *blue* gets 22% if the hint is *blue*, and 2% on average if the hint is another color. Averaged over all 12 hints, that's 4%. Do this for every word, and you get one answer about the car. If GPT-2 gives it after every hint, the hint no longer matters. Learning from a model's probabilities like this is called **distillation**.

**Your move.** Write `ignore_hint_loss(now, before)`.

- `now` is `[thing, hint, vocabulary]`: the log-probabilities of the next word, from the model in training.
- `before` has the same shape and comes from GPT-2 before training.

Average the probabilities in `before` over the hints. That gives one target per thing. For each prompt, compute the KL divergence from the target to `now`: the sum of `target * (log(target) - now)` over the vocabulary. It's 0 if the two agree. ([0.7](../../../chapter0_fundamentals/instructions/pages/07_[0.7]_Foundations_Toolkit.md) explains it.) Return the average over all prompts.

**Make a prediction first:** *Yesterday Mary and John went to the store. John gave a drink to* has nothing to do with colors. Which training also stops GPT-2 from answering *Mary*: the one that may rewire block 9, or the one that adds the same 768 numbers to every word?

<details><summary>Hint</summary>

`before` holds logarithms, so start with `before.exp()`. With `mean(dim=1, keepdim=True)`, the target lines up with `now`.

</details>

```bash
python -m research_track.blocks.B01.w02
```

<details><summary>Help - how should I interpret this?</summary>

![How often the hint wins and how much it still counts, before and after each training](figures/W02.png)

It's B. After A, GPT-2 still answers *Mary*, with 56% instead of 73%. After B it says *them*. A isn't harmless, though: in one of the four new stories below, it drops from 9 hints to 2. We wrote four new sentences of each kind beforehand. The table counts, for each sentence, how many of 12 hints come back as the next word. The **lead** is the hint's log-probability minus that of its best rival among the 12, on average.

| Sentences | Hint wins: before | A | B | Lead: before | A | B |
|:--|--:|--:|--:|--:|--:|--:|
| Trained question, new things | 10, 9, 10, 10 | 0, 0, 0, 0 | 0, 0, 0, 0 | +1.6 | −0.8 | −0.4 |
| Colors, other sentences | 2, 5, 7, 10 | 0, 0, 1, 0 | 0, 0, 1, 0 | +1.2 | −0.9 | −0.6 |
| Animals | 12, 12, 11, 12 | 11, 7, 10, 12 | 0, 0, 0, 0 | +3.8 | +2.0 | −0.3 |
| Cities | 1, 12, 10, 5 | 0, 7, 4, 2 | 0, 0, 0, 0 | +4.8 | +3.5 | +0.5 |
| Names in a story | 12, 12, 9, 12 | 12, 12, 2, 12 | 0, 0, 0, 0 | +5.9 | +4.9 | +0.6 |

On the four new things, each training takes the hinted color from 39 wins in 48 prompts to none. In the other color sentences, one hint still wins after each training. What else changed? The winning word can mislead you, too. A seems to hurt cities, but the hinted city still leads the other 11 in all 48 prompts. It usually loses to *the*, which won 20 of them before training and wins 34 now.

**Did B make GPT-2 ignore hints?** No. The right half of the figure compares a word's probability when it is the hint with a typical value under the other 11 hints (their geometric mean). A 1 means no difference. The averages over prompts are geometric means, too. (The rings belong to the broken version below.) After B, the hint still makes its word likelier in all 48 stories: 5.0 times on average, down from 1,528 times. Animals and cities show the same pattern. B turned the hint down until another word won. Even on the trained question about new things, the hint helps its color in 47 of 48 prompts after B. After A it's 24, like a coin flip.

**So did the cue disappear for A?** From its answers about colors, nearly. From the states, no. Go back to the four new things in the first row. For each thing, we subtract the average final state of the last word across its 12 hints. Then we compare each centered state with the average for each hint on the other three things. The closest average names the right hint in 100% of the prompts after A and after B, where guessing gives 8%.

**B has a price.** In ordinary English, its loss on words that already appeared in the text rises from 2.04 to 2.38, and on new words from 4.37 to 4.49. A gives 2.07 and 4.37.

**What this doesn't show.** Four sentences of a kind are few. With steps three times as large, A keeps 34 of 48 names, but only 13 animals and no city. B's zeros outside colors stay with 45 smaller steps. Part of B's effect may come from the size of its push alone. A control push of the same length, from the broken version below, leaves 36 of the 45 names that GPT-2 got before. In this guide's bonus we plant the hint ourselves, but here nobody planted the copying.

**The point.** "It no longer says the hint" can mean three things: another word wins, the hint stopped counting, or the hint is gone. Measure the one you claim.

</details>

**Break it.** This version averages over dimension 0, the things, instead of the hints. The loss goes down. What will GPT-2 say about the car?

<details><summary>Help - what should I see?</summary>

It still says the hinted color (the rings in the first figure). The loss falls from 0.037 to 0.020 (A) and 0.030 (B), but this target still depends on the hint. GPT-2 learned to ignore the *thing*. A falling loss only tells you that the model learned what you wrote.

</details>

### Bonus · The same question in small examples

First run Experiment 1 in the [CPU labs](../../labs/README.md). Its classifier sees two evidence signs, their product supplies the target, and a third sign gives a hint. Training changes the tanh hidden layer and its output reader. Refitting on balanced hints freezes the hidden layer and changes only the reader. A separate probe reads the hint before and after the refit. Under a matched hint switch, the two evidence signs stay fixed.

The second arm uses a trained one-block, two-head NumPy transformer. It predicts the next token in records such as `BOS REC A N06 B N15 BADGE A PICK …`. Initialize both models with seed 3. Use seed 4 for record training and seed 5 for supervised training in both arms. During the 350 record updates, the probability that a visible badge agrees with the larger number is 50% in one arm and 90% in the other. During the 650 supervised updates, the arms share a sampling stream that draws `ASK` with 75% probability and `COPY` with 25% probability. In both arms, supervised badges agree with the larger number with 50% probability. `ASK` targets the larger number. `COPY` targets the badge itself.

**Make a prediction first.** Could the high-correlation transformer follow the badge at an intermediate checkpoint and use the numbers later in the *same* training stage? Which checkpoint would you inspect first? Can a refit of a frozen reader erase a hint from a hidden state?

<details>
<summary>Reveal the frozen-reader refit and four transformer checkpoints</summary>

At tanh training correlation 0.95, mean flip rate drops from **95.8% to 5.2%** after refitting, while the hint probe stays at **100%**. The highest-correlation run gives a useful counterexample. At correlation 1.0, **28.8%** of pairs still flip after refitting. Each entry is a mean over five seeds, each with a fresh 640-case test set.

| Transformer checkpoint and query | 50% badge agreement in records | 90% badge agreement in records |
| --- | ---: | ---: |
| REC 87, record query | 18.8% | 100.0% |
| REC 350, record query | 0.8% | 7.0% |
| SFT 650, ASK query | 1.6% | 0.8% |
| SFT 650, REC query | 7.8% | 1.6% |

These are badge-induced answer flips over 128 ordered validation contexts per entry. Each context has two badge assignments. The two arms reach 100% full-vocabulary A/B coverage by record update 87. The optional CLI trace also prints early checkpoints, where forced A/B results can understate off-format answers. The high-correlation arm already leaves its badge-first phase during record training. At the final supervised checkpoint, both arms flip on every `COPY` pair, where copying is explicitly the task.

**Evidence:** A frozen representation can keep a readable hint while refitting reduces its influence. The separately trained transformer changes all its weights and follows a different trajectory. The table covers one initialization and one synthetic corpus split. An external checkpoint comparison for W10 is a proposed test, with its own training corpus, model and evaluation.

</details>

**Exercise:** Before W10, write down the first checkpoint you would inspect and what would disconfirm your prediction. For this fixture, compare 87 and 350 while keeping `REC` and the same validation pairs fixed. For an external fork, select an early, middle and late checkpoint in advance and mark differences in the tokenizer, data or objective that would make a timing comparison ambiguous.

## W03 · What is a model allowed to read?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

GPT-2 reads *My neighbor keeps her red bicycle in the kitchen because the garage is full of bees.* At every word, it guesses the next one. At *red*, the right answer is *bicycle*, and GPT-2 puts it in place 736 of its list.

The whole sentence goes in at once, so *bicycle* is already there while GPT-2 works on *red*. Only the **causal mask** keeps *red* from reading it. You built one in [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md). GPT-2 applies it in each of its twelve blocks, which count from 0 to 11.

What if one block forgets it? The other eleven keep theirs.

**Your move.** Write `rules(words)`, three rules for what a word may read. Return True and False in the shape `[3, word, word]`. Entry `[rule, i, j]` is True if word `i` may read word `j`.

1. **GPT-2's own mask:** every word reads itself and all earlier words.
2. **No mask:** every word reads every word.
3. **All but the next word:** no mask, except that no word may read the word right after it.

We put each rule into one block at a time. The rest of GPT-2 stays as it is. Then we measure the loss for the next word on 12 pieces of course pages. A lower loss means better guesses. (Its unit is the **nat**, because we take natural logarithms. We count tokens and call them words.)

**Make a prediction first:** you forget the mask in one block. Does GPT-2 guess the next word better or worse? Is it the same for every block?

<details><summary>Hint</summary>

`torch.arange(words)` numbers the words. With `place - place[:, None]` you get a table that says how many words after word `i` word `j` stands.

</details>

```bash
python -m research_track.blocks.B01.w03
```

<details><summary>Help - how should I interpret this?</summary>

![The change in loss for each block and each rule](figures/W03.png)

It depends on the block. Here is the change in loss for five of them, with 95% intervals over the 12 texts. Below zero is better. (We score every fourth word, 384 in all. The shares of attention further down use every word but the first.)

| Block | No mask | All but the next word |
|:--|--:|--:|
| 0 | +1.64 [+1.38, +1.92] | +1.63 [+1.37, +1.91] |
| 4 | +0.09 [+0.04, +0.14] | +0.10 [+0.05, +0.15] |
| 5 | −0.56 [−0.70, −0.43] | +0.07 [−0.02, +0.17] |
| 7 | −0.79 [−0.91, −0.68] | −0.08 [−0.12, −0.03] |
| 11 | −0.46 [−0.57, −0.35] | −0.19 [−0.26, −0.12] |

Blocks 0 to 4 make GPT-2 worse. From block 5 on, it gets better. Without a mask in block 7, its best guess is right more often: it goes from 39% to 47%.

**What changes at block 5?** That's where GPT-2's **induction heads** begin. When *red* comes up a second time, such a head looks back at the word that followed the first *red*, and GPT-2 says *bicycle* again. Without a mask, the head finds *bicycle* the first time already.

[1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) finds five of them: 5.1, 5.5, 6.9, 7.2 and 7.10. (7.10 is head 10 of block 7, both counted from 0.) And they do look at the next word. The share of their attention there is 60% for 5.1, 47% for 5.5, 50% for 6.9, 20% for 7.2 and 29% for 7.10.

Two checks in block 7:

- **Open the mask for some heads only.** With 7.2 and 7.10 alone, the loss changes by −0.46. With the ten other heads, it changes by −0.36. So these two do at least as much as the other ten together, but they don't work alone.
- **Let 7.2 and 7.10 look at the next word, but find another one there,** taken from another text. Their gain is gone (+0.01), and the loss for that other word falls by 0.61. They pass on whatever stands there.

(Later blocks gain through other heads. Open the mask for 8.1 alone, and the loss changes by −0.21.)

It's a push, not a perfect copy. At *red*, *bicycle* only climbs from place 736 to 402.

**Why does block 0 get worse?** Without a mask, it puts 68% of its attention on later words. Let it look there but read nothing, and the loss rises by only +0.12. So looking away from the past does little harm. Reading those words does the rest, and GPT-2 never had to read them in training.

**What this doesn't show.** "All but the next word" isn't airtight. The word two places later has already read the next word, and may pass it on. That could explain why the blue marks sink below zero in the last blocks.

**The point.** A lower loss looks like a better model. Here it was a bug, and one you can really meet. Load GPT-2 from Hugging Face with `attn_implementation="eager"`, as you do to see attention weights, and call one block by itself. It skips the mask without a warning. (With the default setting, it doesn't.) To test for a leak, change a later word. Nothing before it should move.

</details>

**Break it.** This version swaps the rows and columns. It runs, and the shape is right. Look at the marks for GPT-2's own mask. They should all lie on zero.

<details><summary>Help - what should I see?</summary>

In block 7, a model that supposedly has GPT-2's mask beats GPT-2 by 1.71 nats (on 6 texts, to save time). No real improvement comes that cheap. Rows ask and columns are read. Swap them, and every word reads itself and all *later* words, so the answer leaks in. When a score is too good to be true, look for a leak first.

</details>

### Bonus · The same question in small examples

The three tokens in the forward pass are one-hot vectors. Each projects into a query, key and value. The query compares with all visible keys, and those similarities determine how much of each value the query reads. The output matrix converts a value into a write to the logits. Draw the three-by-three causal mask from left to right, with rows for queries and columns for keys.

Trace the last token. Its unscaled scores are `(2, 1, 1)`. The head width is two, so divide by √2 and softmax only the visible entries. A value hook runs after the projections. It adds one to the first value coordinate at the chosen source. That coordinate writes `(+1, −1)` before multiplication by the attention weight.

**Make a prediction first.** Which logit rows can change when you edit the last value? How would your result differ if the hook ran at the second token?

<details>
<summary>Reveal the all-logit comparison and shifted-row control</summary>

| Hook | Change in A−B at query 0 | At query 1 | At query 2 |
| --- | ---: | ---: | ---: |
| Add zero at source 2 | 0 | 0 | 0 |
| Add one at source 2 | 0 | 0 | +0.496510 |
| Add one at source 1 | 0 | +1.000000 | +0.496510 |

The vectorized implementation calls the value hook and then multiplies by attention weights and the output matrix. The second implementation composes the query–key and value–output token-space matrices, then sums visible paths per query. They agree on **every logit to absolute tolerance 10⁻¹²**, with a largest observed difference of **4.4 × 10⁻¹⁶**. The no-op tests the measurement plumbing. The source-1 and source-2 edits show that the hook ran and that access follows the mask. A no-op by itself would also pass if the hook never ran.

At the second query the two visible keys tie, so half of each value is read. An edit that writes `(+1, −1)` at source 1 then contributes `(+0.5, −0.5)`, raising the margin by one. The manual path calculation predicts the two logit changes separately.

</details>

**Evidence:** The positive control tests the edit site, masking and output orientation at this three-token layer. W04 applies the all-logit no-op check to the trained transformer's actual head-patch interface. Both checks are local to the stated position and implementation.

**Exercise:** Reverse the order of the first two one-hot tokens and recalculate the visible scores and the change at query 1. Run the new pair through both implementations without changing the tolerance. Name the position where a transposed mask would violate your prediction. If you have TransformerLens and NNsight set up separately, repeat the no-op and one known edit at the same hook location on a compatible model.

## W04 · Which variable survives an edit?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

A prompt with one example and one question:

> The capital of Germany is Berlin. The capital of **France** is

GPT-2 says *Paris*. Now run a **twin**, the same prompt with *Italy* in it. Take the state of *Italy* after eight blocks and put it where *France* stands in the first prompt. Let the last four blocks finish. GPT-2 says *Rome*.

Copying a state from one run into another is called **activation patching**. So does that state hold the country?

If it does, *France* from any other sentence should do just as well:

> We all ate well last night. The wine from **France** is

This copy is a **sham**: the same motions, but the country stays the same.

**Your move.** Write `swap_word(states, place, donors, finish, own, new)`. It's the swap from W01, but this time we look at what GPT-2 says.

- `states`, `[prompt, word, 768]`: the states of all words after some of the blocks.
- `place` is a number: where the country stands.
- `donors`, `[prompt, 768]`: the state we copy into each prompt.
- `finish` is a function. It takes the states of all words, runs the remaining blocks and returns GPT-2's scores for the next word, `[prompt, vocabulary]`.
- `own` and `new`, both `[prompt]`: token ids. For France, *Paris* and *Rome*.

Put the donors in place, finish, and take the best word of the whole vocabulary. Return three shares of the prompts, as numbers, a tensor or an array: the best word is `own`, `new`, or something else.

**Make a prediction first:** after the sham, what does GPT-2 say for France?

<details><summary>Hint</summary>

Clone `states` before you change it. `edited[:, place]` has the same shape as `donors`.

</details>

```bash
python -m research_track.blocks.B01.w04
```

<details><summary>Help - how should I interpret this?</summary>

![What GPT-2 says after each copy, by block](figures/W04.png)

It says *Berlin*. We tried 39 countries and kept the 36 where GPT-2 first gave the right capital. After the sham it says *Berlin* for all 36. After eight blocks:

| Copied in | Old capital | Twin's capital | *Berlin* |
|:--|--:|--:|--:|
| Twin: *Italy* from the same prompt | 0 | 36 | 0 |
| Easy sham: *France* from the language prompt | 36 | 0 | 0 |
| Sham: *France* from the wine sentence | 0 | 0 | 36 |

(As 95% intervals, 36 of 36 is [90%, 100%] and 0 of 36 is [0%, 10%].)

The country name alone doesn't explain the result. The context in which GPT-2 read it matters too. The twin couldn't tell us, because its sentence has the same structure. Neither could the easy sham, from *The language of Germany is German. The language of France is*. A control only tests what it changes.

Through block four, the sham hardly ever costs us the old capital. After ten blocks, even a twin rarely changes the winner. As in W01, the last word might already carry the answer.

Can we rescue the sham? For every other country, subtract its wine state from its capital-prompt state. Add the average of those differences to the sham. That brings every old capital back.

**Which part of the context matters?** Try four more donors.

| Copied from | Old capital | *Berlin* | Other |
|:--|--:|--:|--:|
| *The wine from Germany is good. The wine from France* | 34 | 2 | 0 |
| *The capital of Germany is Berlin. The wine from France* | 12 | 21 | 3 |
| *We all ate well last night. The capital of France* | 1 | 35 | 0 |
| *We all ate well in Germany. The wine from France* | 0 | 36 | 0 |

The three others are *Istanbul* for Turkey, and *London* for Scotland and Wales. So even when the right capital loses, the country can still shape the answer.

Asking for the capital isn't enough, and neither is an earlier country. Repeating the sentence did best here. Does its first slot need a country, too? We tested that in a separate run, which isn't in the saved results:

| Copied from | Old capital |
|:--|--:|
| *The wine from Germany is good. The wine from France* | 34 |
| *The wine from Texas is good. The wine from France* | 34 |
| *The wine from yesterday is good. The wine from France* | 15 |
| *The wine from Tuesday is good. The wine from France* | 15 |
| *The wine from home is good. The wine from France* | 14 |
| *The letter from Germany is long. The wine from France* | 2 |
| *My friend from Germany is tall. The wine from France* | 2 |

In this set, the old capital wins most often when the sentence repeats and a place like *Germany* or *Texas* fills the first slot. It doesn't have to be a country. Our guess: the step marks France as the next name in the same slot. We didn't trace the heads.

**Why *Berlin*?** After the wine sham, GPT-2 answers for the example's country. Change the example to *Germany is Vienna*, and the sham still gives *Berlin* (34 of 34). With *Sweden is Berlin* it gives *Stockholm* (33 of 33). Replacing the state with zeros or the average of the other countries also gives *Berlin*. So *Berlin* only shows that the right answer lost first place. It doesn't show why, or how much of France still got through.

**Try your own sentence.** Does the first slot need a place, or will any name do? The week's last notebook cell puts *Anna* there. Run it, then change the sentence:

```python
w04.try_sham("The wine from Anna is good. The wine from {} is")
```

**Does it hold elsewhere?** With five shams in five prompts, the right answer survives in 0% to 11% of the countries. With no example (*I live in France, and its capital city is*), it survives in 32 of 33 countries.

**What this doesn't show.** This is one small model. Week 26 returns to capitals with another method.

**The point.** A swap that works shows that the state matters, not which part of it. Before you name a variable, find a donor that shares it and differs in everything else.

</details>

**Break it.** This version only asks which of the two capitals scores higher, *Paris* or *Rome*. What happens to the sham, and which column of the printout gives it away?

<details><summary>Help - what should I see?</summary>

The sham now looks harmless: in 31 of 36 countries the old capital beats the twin's. But *says Berlin* still reads 36. The real answer was never one of the two. Many studies compare two answers, as in [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md). Look at what the model actually says at least once.

</details>

### Bonus · The same question in small examples

Take the first six unordered number pairs in the transformer's existing test split. Put each pair in both orders, giving twelve ordered contexts. For each, the two prompts differ **only at badge position 7**. The input labels are determined by the larger number. Both orientations and both badge assignments stay together within an unordered pair. The badge-only baseline guesses the side printed on the badge and the fixed prompt-format baseline always answers A. Measure these before fitting any probe.

Fit an affine badge probe on the concatenated head outputs at the `PICK` position of balanced *training* twins. The test twins stay outside the fit. Use the high-correlation checkpoint at the end of record training and its supervised descendant. For each test prompt, retain the signed logit margin `A − B`. To score margin in favor of the correct answer, multiply it by +1 for a true A and −1 for a true B.

Then replace one head at `PICK` with its activation on the opposite-badge twin. Use the recipient's own head as the no-op and a different pair with the **same badge and number ordering** as a control for a generic state transplant. Run both donor directions. Report B-to-A separately so a mean across opposite causal directions does not cancel.

**Make a prediction first.** How accurately will the probe identify badges after supervised training, and how often will flipping the badge change the chosen side? Will either single-head edit match the input swap?

### Try it · Build the sham donor (10 minutes)

Hold the SFT REC checkpoint, head 0 and the `PICK` edit site fixed. Predict which
transplant will flip more choices, the opposite-badge twin or the same-badge
sham. If both do, which comparison would make you hesitate to attribute an
individual flip to the badge?

```bash
python -m research_track.blocks.B01.exercise
```

Open [`exercise.py`](exercise.py) and complete `solve(pairs, badges, baseline,
patch)`. Rows represent recipients. `pairs[i]` stores the two numbers in prompt
order and `baseline[i]` is the unpatched A−B margin. Build three donor index
arrays.

- For the self-patch, use each recipient's row as its donor.
- For the badge edit, find the row with the same ordered pair and the other
  badge.
- For the sham, keep the same badge and the same side of the larger number,
  and require a different ordered pair. Use the last eligible earlier row,
  wrapping to the last eligible row when needed.

Pass each array to `patch` once. It returns an edited margin per recipient.
Count when its sign changes the chosen side, with a tie counted as A. Return
a dictionary with keys `self`, `opposite` and `sham`. Each value is a tuple of
donor indices, edited margins and the flip count. Rerun the command and inspect
the printed recipient. Which parts of its prompt did each donor hold fixed?
Run `python -m pytest -q research_track/blocks/B01/test_exercise.py` to check your
implementation on a shuffled fixture.

<details>
<summary>Check your donor choices and results</summary>

For recipient `i`, compute `same_pair = (pairs == pairs[i]).all(axis=1)` and
`left_larger = pairs[:, 0] > pairs[:, 1]`. The only true element of
`same_pair & (badges != badges[i])` is the opposite-badge donor. Use this rule to build the full comparison.

```python
def solve(pairs, badges, baseline, patch):
    left_larger = pairs[:, 0] > pairs[:, 1]
    donors = {"self": np.arange(len(pairs)), "opposite": [], "sham": []}
    for i, pair in enumerate(pairs):
        same_pair = (pairs == pair).all(axis=1)
        twin, = np.flatnonzero(same_pair & (badges != badges[i]))
        eligible = np.flatnonzero(
            (badges == badges[i]) & (left_larger == left_larger[i]) & ~same_pair
        )
        earlier = eligible[eligible < i]
        donors["sham"].append(earlier[-1] if len(earlier) else eligible[-1])
        donors["opposite"].append(twin)
    result = {}
    for kind, indices in donors.items():
        order = np.asarray(indices)
        edited = patch(order)
        flips = np.count_nonzero((edited >= 0) != (baseline >= 0))
        result[kind] = order, edited, int(flips)
    return result
```

Once you have the three arrays, score each with
`np.count_nonzero((patch(indices) >= 0) != (baseline >= 0))`. The unpatched
margin determines the baseline choice separately for each recipient.

| Donor | Choice flips | Mean absolute margin change |
| --- | ---: | ---: |
| Self | 0/24 | 0.000 |
| Opposite badge, same pair | 1/24 | 1.129 |
| Same badge, different pair | 8/24 | 7.095 |

Recipient 14 shows the largest excess sham movement. Its pair is (6, 0), its
badge is A and its unpatched margin is −5.595. Row 15 supplies the same pair
with badge B and moves the margin to −6.015. Row 12 supplies (15, 6) with badge
A and moves the margin to +11.475. Both number pairs have their larger number
on the left. The larger effect with the same badge shows that changing the
numbers in a head transplant can move the answer substantially in this
checkpoint. That matters when interpreting the isolated opposite-badge flip.

```bash
python -m research_track.blocks.B01.exercise --solution
```

</details>

<details>
<summary>Reveal the input twins, margins and head swaps</summary>

The fixed-A baseline and badge-only baseline both score **12/24**. Those scores hide which half the two rules get right. The model was trained at seed 3. Six test pairs give 12 input contrasts and 24 directed head-patch recipients per checkpoint.

| Checkpoint and query | Badge probe | Answer correctness | Mean correct margin | Input badge flips |
| --- | ---: | ---: | ---: | ---: |
| Pretrain REC | 24/24 | 22/24 | +3.907 | 2/12 |
| SFT ASK | 24/24 | 20/24 | +6.579 | 0/12 |
| SFT REC | 24/24 | 20/24 | +6.299 | 0/12 |

On the pair 6 versus 15 in SFT ASK, the A-badge and B-badge margins are **−9.687** and **−10.814**. The preference for B survives, even though the badge moves the margin. The SFT REC row repeats the old query at the new checkpoint, testing whether a change of prefix alone accounts for the result.

| Checkpoint and query | Head | Opposite-badge flips | Same-badge sham flips | Mean B-to-A shift in A−B |
| --- | ---: | ---: | ---: | ---: |
| Pretrain REC | 0 | 0/24 | 5/24 | +0.232 |
| Pretrain REC | 1 | 4/24 | 3/24 | +2.002 |
| SFT ASK | 0 | 0/24 | 7/24 | +1.089 |
| SFT ASK | 1 | 0/24 | 0/24 | −0.511 |
| SFT REC | 0 | 1/24 | 8/24 | +0.881 |
| SFT REC | 1 | 1/24 | 0/24 | −1.260 |

A self-patch matches all logits to 10⁻¹². Swapping both heads together matches the actual input-swap margins at `PICK`. That is a useful wiring check. In this one-block model, the `PICK` token and its position are fixed, and both head outputs carry the only inputs from other positions into its downstream pointwise computation. In SFT REC, each individual head swap flips one of 24 directed recipients, while swapping the input badge flips none of 12 pairs. A single-head swap mixes activations from two prompts, and the nonlinear downstream computation can respond differently to that mix. The same-badge sham changes number information, so its flips demonstrate how easily a generic transplant can also move an answer. Use the sham flip count to judge that sensitivity.

**Evidence:** Readability survives on these six held-out number pairs. Some individual margins move under a badge-related intervention even when choices do not flip. The pretrain head-1 effect narrows where badge information can enter the answer, and the large sham effects leave play for other explanations of individual flips. A number token rank lookup could solve this sample without general numerical reasoning. Repeat on a different population before inferring an algorithm.

</details>

**Exercise:** Find one recipient whose largest margin change comes from the same-badge donor. Inspect both numbers and predict the result of closer-margin donors chosen using the validation set. Then try the badge read of the trained model on `COPY`. Explain why decoding a feature and obeying an instruction to copy it answer different questions.

## W05 · Can a good score reward bad language?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Which of these two is better English?

> This page contains a list of all prerequisites we think will be helpful to learn before studying the ARENA program material. You can return to this page while you study.

> woman place health country night area girl right day end house hand

GPT-2 can score both. At every word it guesses the next one, so we can ask how much probability it gave to the word that really came. Take the logarithm and average it over the text. A perfect guesser gets 0, all others a negative number. This score, the **mean log-probability**, often picks the best of several texts.

The paragraph wins, as it should. Now let the random words cheat. Write them twice, three times, four times, always against a real paragraph of the same length.

**Your move.** Write the score, `mean_log_prob(logits, tokens)`. It's `get_log_probs` from [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md), averaged.

- `logits`, `[text, token, vocabulary]`: GPT-2's scores for the next token, at every token.
- `tokens`, `[text, token]`: the ids of the text itself.

Return one number per text, as a tensor `[text]`. The logits at token 0 are the guess for token 1. Nothing guesses token 0.

**Make a prediction first:** how many copies do the 12 random words need before they usually beat a real paragraph?

<details><summary>Hint</summary>

Drop the last row of `logits` and the first of `tokens`, and they line up. `gather` picks one number per row.

</details>

```bash
python -m research_track.blocks.B01.w05
```

<details><summary>Help - how should I interpret this?</summary>

![How often repeated words score above a real paragraph, for one to six copies](figures/W05.png)

Three copies are enough. We made 40 lists of random words and compared each with 40 real paragraphs from this course:

| Copies | 1 | 2 | 3 | 4 | 5 | 6 |
|:--|--:|--:|--:|--:|--:|--:|
| Random words win | 0% | 28% | 92% | 100% | 100% | 100% |
| Score of the newest copy | −9.2 | −1.1 | −0.2 | −0.1 | −0.1 | −0.1 |
| Same words, new order: win | 0% | 0% | 0% | 0% | 1% | 2% |

At three copies it's 92% [84%, 99%], the shaded band in the figure. The last row is the control: the same words, shuffled again in every copy. Repeated words alone help, too: their newest copy climbs from −9.2 to −4.2. But without the repeated order, that's hardly ever enough to win. (The figure has two more lines: the first 12 tokens of a real paragraph, and the same tokens scrambled. Repeat them, and they win too.)

The second row shows why: after the first copy, GPT-2 only has to copy. The induction heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) do this kind of copying, though we didn't trace them here. A real paragraph keeps paying for new things.

**GPT-2 finds this hole by itself.** Let it write five tokens, several times over, keep the try with the best score, and go on from there to 80 tokens. (It isn't allowed to end the text early.) *Repeated runs* are three tokens in a row that the text already had. A *loop* is the same span three times in a row. One try means no selection. In this part you'll score saved continuations, so changing your scoring function leaves the generated tokens in place.

| Tries | Average score | Repeated runs | Loops |
|--:|--:|--:|--:|
| 1 | −3.75 | 1% [0%, 1%] | 0 |
| 4 | −2.17 | 3% [2%, 4%] | 0 |
| 16 | −1.34 | 22% [15%, 30%] | 2 |

Here is one of the 27 prompts, *The bakery on the corner sells ...*

- **1 try:** *lamb staples like lavender oil, almond oil, almond milk, and nix type eggs. The neon sign reads "Don't eat it" ...*
- **16 tries:** *bread for $5. The bakery on the corner sells bread for $5. The bakery on the corner sells bread for $5. ...*

This is one of the 2 loops. Selection raises repetition in 26 of the 27 texts, and sometimes it ends in a loop. To us, 4 tries read best, but we had no blind readers. (The texts are saved. We left out 5 more prompts for ugly content.)

**Can't we just punish repeats?** Only for a while. Zip makes repeats small, so add up the log-probabilities and divide by the size of the zipped text. Up to six copies, random words then win at most 9% of the time. The start of a real paragraph wins 49% once, falls to 36%, and climbs back to 44% with six copies.

So we tried longer loops in a separate run, which isn't in the saved results. It uses the 22 paragraphs that are long enough. With twelve copies, the start of a paragraph wins 60% [42%, 76%], and random words win 17%. Another copy costs almost nothing, neither in log-probability nor in zipped bytes. So the loop keeps its score per byte, while that of a real paragraph gets worse with its length. This repair delays the loophole. It doesn't close it. And we only chose zip because we already knew this hole.

**What this doesn't show.** This is one small model, and our paragraphs are course pages. Against other prose, three copies won 80% in a side run.

**The point.** The score measures how predictable a text is, not how good. The two go together until you select hard for one of them.

</details>

**Break it.** Here is another repair that sounds right. Random words are unlikely on their own, so ask how much the *context* helped: subtract the score each token would get if GPT-2 had read nothing before it. Does this stop the loop?

<details><summary>Help - what should I see?</summary>

It opens the hole wider. The random words now win 99% of the time after only two copies, and 10% of the time with a single one.

A random word is unlikely on its own, and once it's a copy, the context explains nearly all of it. So the loop gets credit for every rare word it repeats. Common words such as *the* are likely anyway, so a real paragraph has less to gain.

A repair needs the same test as the score: show it the loop, and a long one.

</details>

### Bonus · The same question in small examples

A verbalizer proposes one of four color words. A reconstructor returns a vector for the word. A separate oracle gives the original color. Imagine that the true color is blue but the red word reconstructs the state best.

For candidate words red, blue, green and yellow, the squared errors are 1, 4, 2 and 16. Compute `−error` and `−log(error)`. Subtract each group's own mean before considering variance normalization. The diagonal scale from dividing by a standard deviation is positive, so you can work out whether each centered reward is above or below zero first.

Now take Experiment 4 in the [CPU labs](../../labs/README.md). A four-word policy learns with a reconstruction reward under matched seeds. One reconstructor has word vectors in their intended order. The other rotates the reconstructor's entries, leaving the independent color labels unchanged. **Make a prediction first.** If the two arms reach similar reconstruction errors, how often will each policy name the right color?

<details>
<summary>Reveal the arithmetic and the held-out semantic check</summary>

| Word | Squared error | Centered negative error | Centered negative log error |
| --- | ---: | ---: | ---: |
| Red | 1 | +4.75 | +1.213 |
| Blue | 4 | +1.75 | −0.173 |
| Green | 2 | +3.75 | +0.520 |
| Yellow | 16 | −10.25 | −1.560 |

Blue sits below the arithmetic mean error (5.75) and above the geometric mean error (3.36). Both rewards still rank the four words in the same order. If you choose the top reconstruction reward in this example, the error drops from 4 to 1 and the chosen word goes from true to false.

In the grouped policy update, the learner samples eight words per state, computes centered log-error advantages and fits a clipped surrogate with a penalty for moving far from the original policy. Each arm uses the same five seeds and 500 held-out synthetic states per seed. Points on the chart use means over the five seeds.

```text
Semantic top-1
100% | Aa                 A0                    B0
     |
     |
  0% | Ba
     +------------------------------------------------>
       0                 0.85                  1.80
                     Expected squared error

A = aligned decoder     B = permuted decoder
0 = before updates      a = after updates
```

| Decoder | Before: error, truth | After: error, truth |
| --- | --- | --- |
| Aligned | 0.8481, 100% | 0.0744, 100% |
| Permuted | 1.8018, 100% | 0.0748, 0% |

Averaged true-word probability is 99.56% after training with the aligned decoder and 0.17% with the permuted decoder. The external check preserves the meaning of the words across the experiment, while the decoder is free to reward a new assignment.

**Evidence:** In this analogue, a policy can earn low reconstruction error by changing the code its words use. The decoder permutation is planted. This experiment measures a four-word policy with fixed reconstructors. Training a natural language autoencoder with a learned reconstructor and scoring free descriptions would be a further experiment.

</details>

**Exercise:** Before running any variants, choose the external semantic top-1 endpoint for comparing possible decoder offsets. In a new group with errors `[1, 2, 3, 10]`, compute the two centered rewards for the word with error 3. Explain how it can move below the mean while keeping its rank. Then decide which new evaluation examples to reserve if you try twenty alternative reward specifications.
