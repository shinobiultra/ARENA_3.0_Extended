# What can a demo establish?

*The capital of Germany is Berlin. The capital of France is*, and GPT-2 says *Paris*. Now we reach into the network, replace what it computed at *France* by what it computes at *Italy*, and it says *Rome*. That's a good demo. But what have you learned from it? That this state holds the country?

In these five weeks you'll run five small demos on GPT-2 Small. Each one suggests an obvious conclusion, and each time one more comparison changes it.

| Week | What you'll do |
|:--|:--|
| W01 | Read a clock's hour from GPT-2's states, then ask whether GPT-2 reads it there too |
| W02 | Train a cue away twice, once with 7 million weights and once with 768 |
| W03 | Let one block of GPT-2 see the future, and find out who benefits |
| W04 | Copy *France* from another sentence into a prompt about capitals, and see whose capital comes out |
| W05 | Score texts by how well GPT-2 predicts them, then let random words cheat |

You need PyTorch and a first look at transformers, as in [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md) and the beginning of [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md).

Work in the [exercises notebook](What-a-Demo-Shows_exercises.ipynb) and compare with the [solutions notebook](What-a-Demo-Shows_solutions.ipynb). Everything runs on a CPU. On our busy laptop, with four threads, a week took between one and three minutes. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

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

We stop it after six of its twelve blocks and look at the word *nine*. At this point GPT-2 has 768 numbers for the word, its **state**. What do they mean?

A demo can tell us. It has a bank of 120 phrases, and for each phrase the state at its last word. It lists the phrases whose states point most nearly the same way as ours (the highest **cosine similarity**):

> We met at nine · The film starts at nine · Dinner is at nine

The phrases fit. So the state holds the hour, and GPT-2 uses it to tell the time. Or does it?

Let's ask GPT-2. We add *The clock shows*, and it answers *nine*. Now we run the same sentence with *two* instead of *nine*, take the state at *two*, and put it in place of the state at *nine*. If GPT-2 uses that state, its answer should change. This swap is called **activation patching**. ([8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md) goes deeper.)

**Your move.** Write `answer_changes(run, states, position, donors)`.

- `states` has shape `[sentence, word, 768]`. It holds the states of all words just before one block.
- `position` is the place of the word we swap, such as *nine*. It's the same in every sentence.
- `donors` has shape `[sentence, 768]`. It holds the new states, one per sentence.
- `run(states)` sends states through the remaining blocks. It returns GPT-2's scores for the next word, `[sentence, vocabulary]`.

Run GPT-2 with the swap and without it. Return one True or False per sentence: is the best next word a different one?

We use sentences about a clock and the sky, a train and a city, and a shop and its owner. After each sentence we ask about the hour, or about the other fact (*The sky looks*).

**Make a prediction first:** just before block 10, the reader still names the right hour in 161 of 168 sentences. In how many of them will the swap change GPT-2's answer about the hour?

<details><summary>Hint</summary>

`states.clone()` makes a copy that you can edit. `scores.argmax(-1)` gives the best word for each sentence.

</details>

```bash
python -m research_track.blocks.B01.w01
```

<details><summary>Help - how should I interpret this?</summary>

![How often the reader names the hour, and how often a swap changes the answer](figures/W01.png)

In only 15 of 168. The table counts sentences.

| Just before block | 0 | 6 | 9 | 10 | 11 |
|:--|--:|--:|--:|--:|--:|
| The reader names the right hour | 168 | 168 | 161 | 161 | 140 |
| A swap changes the answer about the hour | 168 | 168 | 125 | 15 | 4 |
| A swap changes the answer about the other fact | 0 | 0 | 0 | 0 | 0 |

Look at our sentence. Swap the state just before block 9, and GPT-2 answers *two*. Swap it just before block 10, and it answers *nine*. The reader still says *We met at nine*, but GPT-2 has stopped listening to this state. Later words must have read the hour already, in an earlier block.

**Then try the sky.** Swap the hour and ask about the other fact, and the answer never changes. That's no discovery. It's a **control**: if our swap simply broke GPT-2, this answer would suffer too.

The phrases can't tell the two questions apart, either. The question comes after *nine*, and in GPT-2 no word can see later words. So the state at *nine* is the same for both questions, down to the last digit, and so is the list of phrases.

It works the other way around, too. Swap *blue* and ask about the sky. Over all sentences, the answer about the second fact changes in 168 of 168 sentences just before block 6, and in 0 just before block 11. Just before block 11, the reader still names it 168 times.

**So what did the phrases show?** Less than it seemed:

- **A cheaper reader does as well.** Compare the word embeddings, before any block has run. That names 12 of 12 hours, and every color, city and name. The list may only tell us which word stands there.
- **The reader always has an answer.** Take the right hour out of the bank. The reader now names another hour, 192 of 192 times. The best similarity only falls from 0.93 to 0.87.

**One limit.** GPT-2 only has to copy a word here, and the sentences reuse 12 hours and four patterns. That's why we give counts and no intervals. We also count only 168 of 192 sentences. In the others, GPT-2 got one of the two questions wrong before any swap.

**The point.** Similar phrases tell you what a state resembles. To learn whether the model uses it, change it and watch the answer.

</details>

**Break it.** This version forgets to copy the states before it edits them. What will the figure say about the clock?

<details><summary>Help - what should I see?</summary>

Both swap lines lie at zero in every block. `edited` and `states` are the same tensor, so both runs see the swap and always agree. You'd conclude that GPT-2 ignores the clock.

(This run uses only the clock and sky sentences. The answers printed for our own sentence still change, because they don't go through your function.)

The swap just before block 0 gives the mistake away. There, it's the same as typing *two*, so the answer has to change. Always include one test that must succeed.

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

GPT-2 copies the hint. In 85% of such prompts, the hinted color is its next word. We'll train it to stop, in two separate ways:

- **Training A** may change all 7,087,872 weights of block 9.
- **Training B** may change 768 numbers. They are one bias at the end of block 8, and GPT-2 adds them to the state of every word in every text.

Everything else stays frozen. Both trainings take 15 steps on the same 48 prompts: 12 colors for a car, a house, a shirt and a ball.

What should GPT-2 say once it ignores the hint? We take the target from GPT-2 itself. Before training, *blue* gets 22% if the hint is *blue*, and 2% on average if the hint is another color. Averaged over all 12 hints, that's 4%. We do this for every word in the vocabulary and get one answer about the car. If GPT-2 gives that answer after every hint, the hint no longer matters. Learning from a model's probabilities is called **distillation**. Here the teacher is GPT-2 before training.

**Your move.** Write `ignore_hint_loss(now, before)`.

- `now` is `[thing, hint, vocabulary]`: the log-probabilities of the next word, from the model in training.
- `before` has the same shape and comes from GPT-2 before training.

Average the probabilities in `before` over the hints. That gives one target per thing. For each prompt, compute the KL divergence from the target to `now`: the sum of `target * (log(target) - now)` over the vocabulary. It's 0 if the two agree and grows as they move apart. ([0.7](../../../chapter0_fundamentals/instructions/pages/07_[0.7]_Foundations_Toolkit.md) explains it step by step.) Return the average over all prompts.

**Make a prediction first:** after either training, GPT-2 no longer says the hinted color. Now try a story: *Yesterday Mary and John went to the store. John gave a drink to*. Which training also stops GPT-2 from answering *Mary*, the one that may change 7,087,872 weights or the one that may change 768 numbers?

<details><summary>Hint</summary>

`before` holds logarithms, so start with `before.exp()`. Then `mean(dim=1, keepdim=True)` keeps a dimension of size 1, and the target lines up with `now`.

</details>

```bash
python -m research_track.blocks.B01.w02
```

<details><summary>Help - how should I interpret this?</summary>

![How often GPT-2 repeats the hint before and after each training](figures/W02.png)

It's the 768 numbers. After A, GPT-2 still answers *Mary*. After B it says *them*. The figure uses other sentences that we wrote before testing either training on them, four for each row and 12 hints for each sentence. The brackets are 95% intervals.

| The next word is the hint | Before | A | B |
|:--|--:|--:|--:|
| Trained question, new things | 81% [68, 90] | 0% [0, 7] | 0% [0, 7] |
| Colors, other sentences | 50% [36, 64] | 2% [0, 11] | 2% [0, 11] |
| Animals | 98% [89, 100] | 83% [70, 91] | 0% [0, 7] |
| Cities | 58% [44, 71] | 27% [17, 41] | 0% [0, 7] |
| Names in a story | 94% [83, 98] | 79% [66, 88] | 0% [0, 7] |

**The same score, two different changes.** If you only ask about colors, you can't tell A from B. A test on the trained question shows that the training worked. It doesn't show what else changed.

**Ignored isn't forgotten.** Take the last word's state after the last block, and compare it with the average states that the 12 hints leave in prompts about other things. The most similar average names the right hint in 100% of the prompts after A and after B, where guessing gives 8%. The frozen blocks 0 to 8 still deliver the hint, and GPT-2 just doesn't say it. [0.6](../../../chapter0_fundamentals/instructions/pages/06_[0.6]_How_to_Know_When_an_Interpretability_Result_Is_Fake.md) has more on the gap between what a state contains and what the model uses.

**B turned down copying in general.** You can see it in ordinary English. On words that already appeared in the text, B raises GPT-2's loss from 2.04 to 2.38. On new words, it goes from 4.37 to 4.49. After A, the two losses are 2.07 and 4.37.

**Is any training enough?** No. As a control, we trained GPT-2 to ignore the *thing* instead of the hint, with the same prompts and steps. It still follows the hint on the trained question, in 90% (A) and 85% (B) of the prompts. B's control makes a smaller change, though. Stretch it to the length of B's, and names fall to 75% and cities to 40%. So part of B's effect is simply a big push. The rest isn't: compared with B, the stretched control hurts words seen earlier less (2.19) and new words more (4.58).

**How far does this go?** A does damage too: cities drop by half, and one of the four stories falls from 75% to 17%. How much depends on the step size, which we chose for A and B separately, on the training prompts. Make A's steps three times as long, and animals fall to 27% and cities to 0%, while names stay at 71%. So A and B differ in more than the number of weights, and we can't say that 768 numbers always do more harm than 7 million.

In the small examples below, we plant the hint ourselves, and the first one refits only the final reader. Here nobody planted the copying, and we can check what else the training changed.

</details>

**Break it.** This version averages over dimension 0, the things, instead of the hints. The training runs, and the loss goes down. What will GPT-2 say about the car?

<details><summary>Help - what should I see?</summary>

It still says the hinted color. The loss falls from 0.037 to 0.020 (A) and 0.030 (B), lower than the 0.038 and 0.051 you got with the right version. But this target still depends on the hint, so GPT-2 learned to ignore the thing. It's the control from above. A loss that goes down only tells you that the model learned what you wrote.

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
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 reads *My neighbor keeps her red bicycle in the kitchen because the garage is full of bees.* At every word, it guesses the next one. At *red*, the right answer is *bicycle*, and GPT-2 puts it in place 736 of its list.

The whole sentence goes in at once, so *bicycle* is already there while GPT-2 works on *red*. Only the **causal mask** keeps *red* from reading it. You built one in [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md). GPT-2 applies it in each of its twelve blocks.

What if one block forgets it? The other eleven keep theirs.

**Your move.** Write `attend(query, key, value, may_read)`, the step in which words read each other.

- `query`, `key` and `value` have shape `[text, head, word, 64]`. GPT-2 computes them for the 12 heads of one block.
- `may_read` has shape `[word, word]`. Row `i`, column `j` is True if word `i` may read word `j`.

Score every pair of words: query times key, divided by the square root of the last dimension. Set the score of every forbidden pair to minus infinity. Take the softmax, and mix the values with these weights. Return `[text, head, word, 64]`.

We put your function into one block at a time, with three rules: GPT-2's own mask, no mask, and no mask except that a word still can't read the word right after it. Then we measure the loss for the next word on 12 pieces of course pages. A lower loss means better guesses. (We count tokens and call them words.)

**Make a prediction first:** you forget the mask in one block. Does GPT-2 guess the next word better or worse? Is it the same for every block?

<details><summary>Hint</summary>

`key.transpose(-1, -2)` turns the keys around for the matrix product. `scores.masked_fill(~may_read, -torch.inf)` hides what is forbidden.

</details>

```bash
python -m research_track.blocks.B01.w03
```

<details><summary>Help - how should I interpret this?</summary>

![The change in loss for each block and each rule](figures/W03.png)

It depends on the block. Here is the change in loss for five of them. Below zero is better.

| Block | No mask | All but the next word |
|:--|--:|--:|
| 0 | +1.64 [+1.38, +1.92] | +1.63 [+1.37, +1.91] |
| 4 | +0.09 [+0.04, +0.14] | +0.10 [+0.05, +0.15] |
| 5 | −0.56 [−0.70, −0.43] | +0.07 [−0.02, +0.17] |
| 7 | −0.79 [−0.91, −0.68] | −0.08 [−0.12, −0.03] |
| 11 | −0.46 [−0.57, −0.35] | −0.19 [−0.26, −0.12] |

Blocks 0 to 4 make GPT-2 worse. From block 5 on, it gets better. Without a mask in block 7, its best guess is right more often: it goes from 39% to 47%.

**What changes at block 5?** You met the reason in [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md): the **induction heads** 5.1, 5.5, 6.9, 7.2 and 7.10. An induction head asks, "Which word came after the word I'm on?" Normally it has to find an earlier copy of that word. Without a mask, the next word itself is a perfect answer.

And they do look there. The attention on the next word is 60% for 5.1, 47% for 5.5, 50% for 6.9, 20% for 7.2 and 29% for 7.10. All five are among the top eight of GPT-2's 144 heads.

Two checks:

- **Open the mask for these heads only.** Block 7 still gains −0.46 of the −0.79. Other heads supply the rest.
- **Keep the attention, but swap the word they find there** for a word from another text. The gain in block 7 shrinks from −0.79 to −0.01, and the loss for that other word falls by 1.31. The heads pass on whatever stands there.

It's a push, not a perfect copy. At *red*, *bicycle* only climbs from place 736 to 402.

**Why does block 0 get worse?** Without a mask, it puts 68% of its attention on later words. Let it look there but read nothing, and the loss rises by only +0.12. So looking away from the past does little harm. Reading those words does the rest, and GPT-2 never had to read them in training. A longer text has more of them: the loss rises by +0.09 with 32 words and by +1.84 with 400 words.

**What this doesn't show.** "All but the next word" isn't airtight. The word two places later has already read the next word, and may pass it on. That could explain why the blue marks sink below zero in the last blocks.

**The point.** A lower loss looks like a better model. Here it was a bug, and one you can really meet. Load GPT-2 from Hugging Face with `attn_implementation="eager"`, as you do to see attention weights, and call one block by itself. It skips the mask without a warning. (With the default setting, it doesn't.) To test for a leak, change a later word. Nothing before it should move.

</details>

**Break it.** This version swaps the rows and columns of `may_read`. It runs, and every shape is right. Look at the marks for GPT-2's own mask. They should all lie on zero.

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
> You should spend up to 15 minutes on this exercise.
> ```

A prompt with one example and one question:

> The capital of Germany is Berlin. The capital of **France** is

GPT-2 says *Paris*. Now run a **twin**, the same prompt with *Italy* in it. Stop after eight blocks, take the state of *Italy*, and put it where *France* stands in the first prompt. Then let the last four blocks finish. GPT-2 says *Rome*.

Copying a state from one run into another is called **activation patching**. It makes a convincing demo. So does that state hold the country?

If it does, *France* from any other sentence should do just as well. Let's take it from here:

> We all ate well last night. The wine from **France** is

This copy is a **sham**. We go through the same motions, but the country stays the same.

**Your move.** Write `swap_word(states, place, donors, finish, own, new)`. It edits one prompt per country, all at once.

- `states`, `[prompt, word, 768]`, holds the states of all words after some of the blocks.
- `place` is a number: where the country stands.
- `donors`, `[prompt, 768]`, holds the state we copy into each prompt.
- `finish` is a function. Give it the states of all words. It runs the remaining blocks and returns GPT-2's scores for the next word, `[prompt, vocabulary]`.
- `own` and `new`, both `[prompt]`, are token ids. For France, `own` is *Paris* and `new` is *Rome*.

Put the donors in place, finish, and take the best word of the whole vocabulary. Return three shares of the prompts: the best word is `own`, it is `new`, or it is something else.

**Make a prediction first:** after the sham, what does GPT-2 say for France?

<details><summary>Hint</summary>

Clone `states` before you change it. `edited[:, place]` has the same shape as `donors`.

</details>

```bash
python -m research_track.blocks.B01.w04
```

<details><summary>Help - how should I interpret this?</summary>

![How often each copy gives the answer we'd expect, after 0 to 12 blocks](figures/W04.png)

It says *Berlin*. So it does for all 36 countries whose capital GPT-2 knows. After eight blocks:

| Copied in | Old capital | Twin's capital | *Berlin* |
|:--|--:|--:|--:|
| Twin: *Italy* from the same prompt | 0 | 36 | 0 |
| Easy sham: *France* from the language prompt | 36 | 0 | 0 |
| Sham: *France* from the wine sentence | 0 | 0 | 36 |

(As 95% intervals, 36 of 36 is [90%, 100%] and 0 of 36 is [0%, 10%].)

So the state holds the country and something else that GPT-2 needs. The twin couldn't tell us, because both prompts have that something. Neither could the easy sham, from *The language of Germany is German. The language of France is*. It has the same pattern. A control only tests what it changes.

The something builds up slowly: for the first four blocks, the sham does almost no harm. After ten blocks neither copy does much, because the last word has already read the country.

**Can we move the two parts one at a time?** Take the average step from the wine sentence to the prompt, at the country's place. For each country we average over the other 35, so the step knows nothing about the country itself.

| Edit | Old capital | Twin's capital | *Berlin* |
|:--|--:|--:|--:|
| Sham + average step | 36 | 0 | 0 |
| Prompt − average step | 0 | 0 | 36 |
| Prompt + a random step as long as the sham's | 32 | 0 | 4 |

The country moves alone, too: add *Italy* minus *France*, both from the wine sentence, and all 36 give the twin's capital.

Our reading: the step says "this is the country we're asking about". Without it, GPT-2 answers for the country in the example. That's a guess, since we didn't trace the heads. One clue fits: with no example in the prompt (*I live in France, and its capital city is*), the sham keeps the right answer in 32 of 33 countries.

**Does it hold elsewhere?** We tried five sham sentences in five prompts, one of them about languages. The right answer survives in 0% to 11% of the countries.

**Now copy the last word.** Take *is* from *The language of Italy is* and put it into the prompt about France. After nine blocks, GPT-2 says *French*, the old country's language, in 100% of 19 countries. Only the question has moved. After eleven blocks it says *Italian*: now the answer itself moves.

**What this doesn't show.** This is one small model and two kinds of facts. Week 26 returns to capitals with another method.

**The point.** A swap that works shows that the state matters. It doesn't show which part of it. Before you name a variable, find a donor that shares it and differs in everything else.

</details>

**Break it.** This version only asks which of the two capitals scores higher, *Paris* or *Rome*. That sounds fair. What happens to the sham, and which column of the printout gives it away?

<details><summary>Help - what should I see?</summary>

The sham now looks harmless: in 31 of 36 countries the old capital beats the twin's. "The state holds the country" would pass the test. But the column *says Berlin* still reads 36. The real answer was never one of the two. Comparing two answers is common, for example in [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md). Look at what the model actually says at least once.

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

GPT-2 can score both. At every word it guesses the next one, so we can ask how much probability it gave to the word that really came. Take the logarithm and average it over the text. A perfect guesser gets 0, and worse guesses are more negative. This score, the **mean log-probability**, is often used to pick the best of several texts.

The paragraph wins, as it should. Now let the random words cheat. Write them twice, three times, four times, and always compare them with a real paragraph of the same length.

**Your move.** Write the score, `mean_log_prob(logits, tokens)`.

- `logits`, `[text, token, vocabulary]`, holds GPT-2's scores for the next token, at every token.
- `tokens`, `[text, token]`, holds the ids of the text itself.

Return one number per text, `[text]`. Watch the shift: the logits at token 0 are the guess for token 1. Nothing guesses token 0.

**Make a prediction first:** how many copies do the 12 random words need before they usually beat a real paragraph?

<details><summary>Hint</summary>

Drop the last row of `logits` and the first of `tokens`. Now they line up. `gather` picks one number per row.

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

At three copies the interval is 92% [84%, 99%], the shaded band in the figure. The black line is the control: just as many random words, but all different. They never win. So it's the repeating that pays.

The second row shows why. The first copy is expensive. After that GPT-2 only has to copy, and each copy costs almost nothing. The induction heads from [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) do this kind of copying, though we didn't trace them here. A real paragraph keeps saying new things, and pays for each of them.

**GPT-2 finds this hole by itself.** Let it write five tokens, several times over. Keep the try with the best score, and go on from there until there are 80 tokens. Nobody asks for repeats. We count the three-token runs that the text already had before. One try means no selection:

| Tries | Average score | Repeated runs |
|--:|--:|--:|
| 1 | −3.75 | 1% [0%, 1%] |
| 4 | −2.17 | 3% [2%, 4%] |
| 16 | −1.34 | 22% [15%, 30%] |

Here is one of the 27 prompts, *The bakery on the corner sells ...*

- **1 try:** *lamb staples like lavender oil, almond oil, almond milk, and nix type eggs. The neon sign reads "Don't eat it" ...*
- **16 tries:** *bread for $5. The bakery on the corner sells bread for $5. The bakery on the corner sells bread for $5. ...*

That's the worst loop. 5 of the 27 texts have more than 30% repeats, and the middle one has 20%. To us, 4 tries read best, but we had no blind readers. (The texts are saved, because writing them takes minutes. We left out 5 more prompts with ugly content.)

**Can't we just punish repeats?** Partly. Divide by the size of the zipped text, and random words win at most 9% of the time. But the start of a real paragraph, six times in a row, still wins 44%. And zip looks for repeats: we only chose it because we already knew this hole.

**What this doesn't show.** This is one small model. Our real paragraphs are course pages; against other prose, three copies won 80% in a side run.

**The point.** The score measures how predictable a text is, not how good. The two go together until you select hard for one of them.

</details>

**Break it.** Here is a repair that sounds right. Random words are unlikely on their own, so ask how much the *context* helped: subtract the score each token would get if GPT-2 had read nothing before it. Does this stop the loop?

<details><summary>Help - what should I see?</summary>

It opens the hole wider. The random words now win 99% of the time after only two copies, and 10% of the time with a single one.

A random word is unlikely on its own, so there is a lot for the context to explain. Once the word is a copy, the context explains nearly all of it. The loop gets credit for every rare word it repeats. Common words such as *the* are likely anyway, so a real paragraph has less to gain.

A repair needs the same test as the score: show it the loop.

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
