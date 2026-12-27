# What can a demo establish?

*The capital of Germany is Berlin. The capital of France is*, and GPT-2 says *Paris*. Now we reach into the network, replace what it computed at *France* by what it computes at *Italy*, and it says *Rome*. That's a good demo. But what have you learned from it? That this state holds the country?

In these five weeks you'll run five small demos on GPT-2 Small. Each one suggests an obvious conclusion. Then you add one more comparison and see whether it holds.

| Week | What you'll do |
|:--|:--|
| W01 | Read a clock's hour from GPT-2's states, then ask whether GPT-2 reads it there too |
| W02 | Train a cue away twice, once with 7 million weights and once with 768 |
| W03 | Let one block of GPT-2 see the future, and measure what happens to its guesses |
| W04 | Copy *France* from another sentence into a prompt about capitals, and see what GPT-2 says |
| W05 | Score texts by how well GPT-2 predicts them, then try to fool the score |

You need PyTorch and a first look at transformers, as in [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md) and the first three parts of [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md).

Work in the [exercises notebook](What-a-Demo-Shows_exercises.ipynb) and compare with the [solutions notebook](What-a-Demo-Shows_solutions.ipynb). Everything runs on a CPU. On our busy laptop, with four threads, each week took about a minute. The code loads one pinned GPT-2 revision from your Hugging Face cache and never touches the network. If the checkpoint is missing, download it once (about 550 MB):

```bash
hf download gpt2 config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

Each week has two exercises. The first is a demo with one good control. In the second you build the comparison yourself, and often you ask a second model, because a finding in GPT-2 may be a finding about GPT-2 only.

| Model | Blocks | Numbers per state |
|:--|--:|--:|
| GPT-2 Small (2019) | 12 | 768 |
| SmolLM2-135M (2024) | 30 | 576 |
| Qwen2.5-0.5B (2024) | 24 | 896 |

If you don't have SmolLM2, download it once (about 270 MB). The second exercises of W01 and W03 need it:

```bash
hf download HuggingFaceTB/SmolLM2-135M config.json generation_config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2
```

Qwen2.5 only appears in longer runs that aren't in the notebooks. That's another 1 GB:

```bash
hf download Qwen/Qwen2.5-0.5B config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json --revision 060db6499f32faf8b98477b0a26969ef7d8b9987
```

GPT-2 turns every token into a list of 768 numbers, its **state**, and twelve blocks change that state one after the other. "The state after four blocks" is the list once four of them have run. GPT-2 was trained to predict the next token, so each state can only depend on the tokens up to its own. Ranges in brackets are 95% intervals. Each section says what they cover, for example sentences or texts. They describe the models we ran, and no others.

Each week asks for a prediction before you run anything. Write it down. Keep one [experiment note](../../guides/note.md) with the pair you compared, the result that could have changed your mind, and the control you'd run next.

After each week, the [guide](README.md) has an optional bonus, which isn't in the notebooks: the same question in small examples that you can check by hand. They need only Python and NumPy.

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
> You should spend up to 15 minutes on this exercise.
> ```

GPT-2 reads this sentence:

> The clock shows nine and the sky looks blue.

We stop it after six of its twelve blocks and look at the state of the word *nine*. What do its 768 numbers mean?

We build a **reader**. It has a bank of 120 phrases, and for each phrase the state at its last word. It lists the phrases whose states point most nearly the same way as ours (the highest **cosine similarity**):

> We met at nine · The film starts at nine · Dinner is at nine

The phrases fit. But does GPT-2 use this state to tell the time?

Let's ask. We add *The clock shows*, and it answers *nine*. Now we run the same sentence with *two*, take the state at *two*, and put it in place of the state at *nine*. If GPT-2 uses that state, its answer should change. This swap is called **activation patching**. ([8.1](../../../chapter8_automated_circuits/instructions/pages/01_[8.1]_Activation_Patching_Refresher.md) goes deeper.)

**Your move.** Write `answer_changes(run, states, position, donors)`.

- `states` has shape `[sentence, word, 768]`. It holds the states of all words just before one block. (Blocks count from 0 to 11.)
- `position` is the place of the word we swap, such as *nine*. It's the same in every sentence.
- `donors` has shape `[sentence, 768]`. It holds the new states, one per sentence.
- `run(states)` sends states through the remaining blocks. It returns GPT-2's scores for the next word, `[sentence, vocabulary]`.

Run GPT-2 with the swap and without it. Return one True or False per sentence: is the best next word a different one?

We use sentences about a clock and the sky, a train and a city, and a shop and its owner. After each we ask about the hour, or about the other fact (*The sky looks*). We also swap the last word of the question, *shows*, for its state in the sentence with *two*.

**Make a prediction first:** the reader names the right hour in most sentences, right up to the last block. Until where does the swap change GPT-2's answer: only in the first blocks, to about the middle, or almost to the end?

<details><summary>Hint</summary>

`states.clone()` makes a copy that you can edit. `scores.argmax(-1)` gives the best word for each sentence.

</details>

```bash
python -m research_track.blocks.B01.w01
```

**Look at the result.** Just before block 10, the reader still names nearly every hour, but swapping *nine* hardly changes an answer. Has GPT-2 lost the hour? Look for the line that rises.

<details><summary>Answer</summary>

![How often the reader names the hour, and what each swap changes](figures/W01.png)

| Just before block | 0 | 6 | 9 | 10 | 11 |
|:--|--:|--:|--:|--:|--:|
| The reader names the right hour | 168 | 168 | 161 | 161 | 140 |
| Swap the hour: the best word changes | 168 | 168 | 125 | 15 | 4 |
| Swap the last word: the best word changes | 0 | 4 | 82 | 166 | 168 |

**Where did the hour go?** To the last word, *shows*, where GPT-2 gives its answer. Swap its state just before block 10, and 166 answers change, 147 of them to the new hour. The words in between hardly matter: swap all of them at once, and the scores move at most 3% of the way to the new hour.

**Is that only GPT-2?** No. Both swaps move the scores equally far after 76% of GPT-2's blocks, 78% of SmolLM2's and 70% of Qwen2.5's. There's no fixed place, though: in four other prompts, such as *The capital of France is*, it happens after 70% to 88% of the blocks. (This run takes about 15 minutes and isn't in the notebook: `python -m research_track.blocks.B01.w01_models`.)

![The two swaps in three models, by share of the depth](figures/W01_models.png)

**Then try the sky.** Swap the hour and ask about the other fact, and the best word never changes. That's a **control**: if our swap simply broke GPT-2, this answer would suffer too.

**So what did the phrases show?** Less than it seemed:

- **A cheaper reader does as well.** Compare the word embeddings, before any block has run. The same word always has the same embedding, so this reader can't miss.
- **It fails where GPT-2 uses the hour.** Point the reader at the last word just before block 10, and let it choose among the twelve hours. It names the right hour in 20 of 168 sentences (guessing gives 14). Swapping that word's state changed 166 answers.

**One limit.** The models only copy a word here. We count the sentences where they get both questions right before any swap, 168 of 192 for GPT-2.

**The point.** Similar phrases tell you what a state resembles, not whether the model uses it. To learn that, change it.

</details>

**Break it.** This version forgets to copy the states before it edits them. What will the figure say about the clock?

<details><summary>Help - what should I see?</summary>

All swap lines lie at zero. (This run uses only the clock and sky sentences.) `edited` and `states` are the same tensor, so both runs see the swap. You'd conclude that GPT-2 ignores the clock.

The printout gives the mistake away: `block 0: two`. Our own code made that swap, and the answer did change. It has to, because before block 0 the swap is the same as typing *two*. Always include one test that must succeed.

</details>

### Second exercise · Is the hour still read when no answer changes?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Just before block 10, swapping *nine* for *two* changes only 15 of 168 answers. But your first function only sees the winner. *Nine* can lose much of its lead and still win. So three things could be true:

1. GPT-2 no longer uses the state at *nine*.
2. It still reads the hour there, too weakly to change the winner.
3. The swap pushes the hours' scores around, whatever we ask.

**The measure.** The **lead** of the old hour is its score minus the score of the new hour. The swap lowers it. But how much is a lot? We need a scale: 0 if the swap does nothing, and 1 if it does as much as typing *two* instead of *nine*.

**The control.** Make the same swap, but ask *The sky looks*. GPT-2 scores every word, so the hours have a lead here too.

**Your move.** Write `how_far(run, asked, unasked, position, donors, old, new, typed)`.

- `asked` and `unasked` are the states of the same sentences under the two questions, `[sentence, word, width]`.
- `run`, `position` and `donors` are what they were in the first exercise.
- `old` and `new` are the token ids of the two hours, `[sentence]`.
- `typed` holds the scores for the next word when the new hour was typed and we ask for the hour, `[sentence, vocabulary]`.

How far does the swap move each sentence on our scale? Return `[2, sentence]`, `asked` first. Both rows need the same scale, or you can't compare them.

We run it on GPT-2 and on SmolLM2, a newer model with 30 blocks.

**Make a prediction first:** take GPT-2 just before block 10. How far does the swap still move the scores when we ask for the hour? And when we ask for the other fact: just as far, less far, or not at all?

<details><summary>Hint</summary>

You need the lead of `old` over `new` for several sets of scores, so write a small helper for it. Which two leads mark the ends of the scale?

</details>

```bash
python -m research_track.blocks.B01.w01b
```

**Look at the result.** Block 10 of GPT-2 stands at 83% of the depth, and so does block 25 of SmolLM2. Which of the three stories fits there?

<details><summary>Answer</summary>

![How far the swap moves the scores, asked for the hour and asked for the other fact](figures/W01b.png)

In GPT-2, it's the second. Take only the 153 sentences whose answer stays the same. The swap still moves their scores 21% of the way if we ask for the hour, and 2% if we ask for the other fact. The first number is larger in all 153.

SmolLM2 is less clear. *The clock shows nine and the sky looks blue* moves 16% of the way if we ask for the hour, and still 9% if we don't. In Qwen2.5 (from the longer run above), most of the movement comes whatever we ask:

| After 83% of the blocks | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| We ask for the hour | 21% | 14% | 39% |
| We ask for the other fact | 2% | 5% | 30% |
| Difference in points, 95% interval over hours | 16 to 22 | 7 to 12 | 2 to 17 |

Two blocks later, Qwen2.5's average difference is 0 (−5 to +4). That zero is a mixture. In the clock sentence above, the hours move 29% of the way if we ask for them, and 53% if we don't. In the other three kinds, asking moves them more. And the best word changes in 51 of 130 sentences when we ask for the hour, and in none when we don't. So look at both, the winner and the scores.

**The point.** Ask how far the answer moved, not only whether it flipped. Then ask a question for which it shouldn't move.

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

In 85% of such prompts, the hinted color is GPT-2's next word. We'll train it to stop copying, in two ways:

- **Training A** may change all 7,087,872 weights of block 9.
- **Training B** may change 768 numbers. They're added to every word's state after block 8.

Everything else stays frozen. Both trainings take 15 steps with Adam on the same 48 prompts: 12 colors for a car, a house, a shirt and a ball. We picked a step size for each (0.0002 for A, 0.3 for B), looking only at these prompts.

What should GPT-2 say once it ignores the hint? Before training, *blue* gets 22% if the hint is *blue*, and 2% on average if the hint is another color. Averaged over all 12 hints, that's 4%. Do this for every word, and you get one answer about the car. If GPT-2 gives it after every hint, the hint no longer matters. Learning from a model's probabilities like this is called **distillation**.

**Your move.** Write `ignore_hint_loss(now, before)`.

- `now` is `[thing, hint, vocabulary]`: the log-probabilities of the next word, from the model in training.
- `before` has the same shape and comes from GPT-2 before training.

Average the probabilities in `before` over the hints. That gives one target per thing. For each prompt, compute the KL divergence from the target to `now`: the sum of `target * (log(target) - now)` over the vocabulary. It's 0 if the two agree. ([0.7](../../../chapter0_fundamentals/instructions/pages/07_[0.7]_Foundations_Toolkit.md) explains it.) Return the average over all prompts.

**Make a prediction first:** *Yesterday Mary and John went to the store. John gave a drink to* has nothing to do with colors. Which training also stops GPT-2 from answering *Mary*: A, B, both or neither?

<details><summary>Hint</summary>

`before` holds logarithms, so start with `before.exp()`. Which dimension changes the hint and keeps the thing? With `keepdim=True`, the average still lines up with `now`.

</details>

```bash
python -m research_track.blocks.B01.w02
```

**Look at the result.** The left half counts how often the hint wins. The right half asks how much it still counts. For which training do the two halves tell different stories?

<details><summary>Answer</summary>

![How often the hint wins and how much it still counts, before and after each training](figures/W02.png)

Only B stops *Mary*. After A, GPT-2 still answers *Mary*, with 56% instead of 73%. After B it says *them*. A isn't harmless, though: in one of the four stories below, it drops from 9 hints to 2. The table counts, for four new sentences of each kind, how many of 12 hints come back as the next word.

| Sentences | Before | A | B |
|:--|--:|--:|--:|
| Trained question, new things | 10, 9, 10, 10 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| Colors, other sentences | 2, 5, 7, 10 | 0, 0, 1, 0 | 0, 0, 1, 0 |
| Animals | 12, 12, 11, 12 | 11, 7, 10, 12 | 0, 0, 0, 0 |
| Cities | 1, 12, 10, 5 | 0, 7, 4, 2 | 0, 0, 0, 0 |
| Names in a story | 12, 12, 9, 12 | 12, 12, 2, 12 | 0, 0, 0, 0 |

**Did B make GPT-2 ignore hints?** No. The right half of the figure compares a word's probability when it is the hint with a typical value under the other 11 hints (their geometric mean). A 1 means no difference. After B, the hint still makes its word likelier in all 48 stories: 5.0 times on average, down from 1,528 times. B turned the hint down until another word won. (The rings belong to Break it.)

**So did the cue disappear for A?** From its answers about colors, nearly. From the states, no. Take the last word's final state, subtract each thing's average over the 12 hints, and compare with the average for each hint on the other three things. The closest one names the right hint in 100% of the prompts after A and after B, where guessing gives 8%.

**B has a price.** In ordinary English, its loss on words that already appeared in the text rises from 2.04 to 2.38, and on new words from 4.37 to 4.49. A gives 2.07 and 4.37.

**The point.** "It no longer says the hint" can mean three things: another word wins, the hint stopped counting, or the hint is gone. Measure the one you claim.

</details>

**Break it.** This version averages over dimension 0, the things, instead of the hints. The loss goes down. What will GPT-2 say about the car?

<details><summary>Help - what should I see?</summary>

It still says the hinted color (the rings in the first figure). The loss falls from 0.037 to 0.020 (A) and 0.030 (B), but this target still depends on the hint. GPT-2 learned to ignore the *thing*. A falling loss only tells you that the model learned what you wrote.

</details>

### Second exercise · Is B less selective, or was it trained harder?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

B stopped *Mary*, and A didn't. At these step sizes, both left about equally much on the trained question. Was that luck? We picked the step sizes, so two stories still fit:

1. **B is less selective.** Remove equally much of the hint from the trained question, and B still takes more away elsewhere.
2. **B was trained harder.** At the same success, A takes just as much away.

So we repeat both trainings with a quarter, half, once and twice the old step size.

**What we measure.** How much does the next word give away about the hint, right or wrong? Take one sentence and the 12 answers that GPT-2 gives after its 12 hints. We average them into a mixture, take the KL divergence from each answer to the mixture, and average again. This is `hint_left`. It's 0 for twelve equal answers. It's ln 12 = 2.48 nats if every hint gets an answer of its own, even a wrong one. We divide by the value before training, so 100% means that nothing is gone.

**Your move.** Write `same_success(a, b)`. Each of the two holds the four runs of one training, in no particular order:

- `a["trained"]`, `[run]`: how much of the hint is left on the trained question, about new things.
- `a["elsewhere"]`, `[run, sentence]`: how much is left in 12 sentences about animals, cities and names.
- `a["loss"]`, `[run]`: the training loss at the end.

For each run of B, estimate what A would leave elsewhere if it did its job equally well. Which of these numbers tells you how well a run did its job? No run of A will match exactly, so draw a straight line between the two around it. If there aren't two, there's nothing to compare: return nan. The result has the shape `[run of B, sentence]`.

**Make a prediction first:** suppose A and B both leave 5% of the hint on the trained question. Does A leave more of the hint elsewhere than B, less, or about the same?

<details><summary>Hint</summary>

`argsort` puts A's runs in order. Then count how many of them lie below B's run. What does this count tell you about the two neighbors?

</details>

```bash
python -m research_track.blocks.B01.w02b
```

**Look at the result.** Pick one point of B and go straight up to A's line. What does the distance tell you?

<details><summary>Answer</summary>

![What each training leaves in other sentences, against what it leaves on the trained question](figures/W02b.png)

The first story fits. With the old step size, B leaves 6.7% of the hint on the trained question and 6.3% elsewhere. At the same success, A leaves 53% elsewhere. In all four comparisons, A leaves more in every one of the 12 sentences.

The gap is about other topics, though. In four other sentences about colors, A leaves 10% at the same success, and B 7.6%. Both trainings reach those.

**Does B spread because it has so few numbers?** Not only. Training C has few, too: one bias, and a gate that decides how much of it each word gets. We trained all three in three models, with seven step sizes for A and five for B and C. (This takes about 30 minutes and isn't in the notebook: `python -m research_track.blocks.B01.w02_models`.) For B and C, the table shows the run with the lowest training loss:

| Hint left | GPT-2 | SmolLM2 | Qwen2.5 |
|:--|--:|--:|--:|
| B: trained question | 4.5% | 4.4% | 1.6% |
| B: elsewhere | 3.2% | 3.4% | 6.2% |
| A at B's success: elsewhere | 40% | 36% | 76% |
| C: trained question | 6.9% | 7.1% | 3.6% |
| C: elsewhere | 123% | 5.0% | 46% |

![Three trainings in three models](figures/W02_models.png)

B is less selective than A in all three. But C isn't always: in GPT-2, it makes the hints about cities and names count even more, and animals keep 50%. We don't know why it spreads in SmolLM2.

**Why not match the training loss?** In Qwen2.5, a run of A and one of B end with nearly the same loss (0.115 and 0.118). They leave 27% and 28% of the hint elsewhere, so they look equally selective. But on the trained question, A leaves 0.3% and B 3.9%.

**The point.** Before you say that one method has more side effects, compare the two where they do their job equally well.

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

The whole sentence goes in at once, so *bicycle* is already there while GPT-2 works on *red*. Only the **causal mask** keeps *red* from reading it. (You built one in [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md).) What if one of the twelve blocks forgets it?

**Your move.** Write `rules(words)`, three rules for what a word may read. Return True and False in the shape `[3, word, word]`. Entry `[rule, i, j]` is True if word `i` may read word `j`.

1. **GPT-2's own mask:** every word reads itself and all earlier words.
2. **No mask:** every word reads every word.
3. **All but the next word:** no mask, except that no word may read the word right after it.

We put each rule into one block at a time and measure the loss for the next word on 12 pieces of course pages, in nats. Lower is better. (We count tokens and call them words.)

**Make a prediction first:** you forget the mask in one block. Does GPT-2 guess the next word better or worse? Is it the same for every block?

<details><summary>Hint</summary>

`torch.arange(words)` numbers the words. With `place - place[:, None]` you get a table that says how many words after word `i` word `j` stands.

</details>

```bash
python -m research_track.blocks.B01.w03
```

**Look at the result.** From block 5 on, the orange and the blue marks part. What does that tell you about where these blocks get their help from?

<details><summary>Answer</summary>

![The change in loss for each block and each rule](figures/W03.png)

From the next word. Hide just that one, and most of the gain is gone. (At *red*, no mask in block 7 lifts *bicycle* from place 736 to 402.) The table shows the change in loss, with 95% intervals over the 12 texts.

| Block | No mask | All but the next word |
|:--|--:|--:|
| 0 | +1.64 [+1.38, +1.92] | +1.63 [+1.37, +1.91] |
| 5 | −0.56 [−0.70, −0.43] | +0.07 [−0.02, +0.17] |
| 7 | −0.79 [−0.91, −0.68] | −0.08 [−0.12, −0.03] |

**What changes at block 5?** That's where GPT-2's **induction heads** begin. When *red* comes up a second time, such a head looks back at the word that followed the first *red*, and GPT-2 says *bicycle* again. [1.2](../../../chapter1_transformer_interp/instructions/pages/02_[1.2]_Intro_to_Mech_Interp.md) finds five of them, such as 5.1 (head 1 of block 5). Without a mask, 5.1 puts 60% of its attention on the next word. Why just there? That's the second exercise.

**Do these heads cause the gain?** Much of it. Block 7 has two, 7.2 and 7.10. With the mask open for these two alone, the loss changes by −0.46. If they find a word from another text there, the gain is gone (+0.01). Most of the rest comes from 7.11 (all three together: −0.72). This head starts late. When ten random words come twice, it puts 15% of its attention on the right word. When they come five times, it's 56%.

**The point.** A lower loss looks like a better model. Here it was a bug, and you can really meet it: with `attn_implementation="eager"`, Hugging Face's GPT-2 skips the mask without a warning if you call one block by itself. To test for a leak, change a later word. Nothing before it should move.

</details>

**Break it.** This version swaps the rows and columns. It runs, and the shape is right. Look at the marks for GPT-2's own mask. They should all lie on zero.

<details><summary>Help - what should I see?</summary>

In block 7, a model that supposedly has GPT-2's mask beats GPT-2 by 1.71 nats (on 6 texts, to save time). Rows ask and columns are read. Swap them, and every word reads itself and all *later* words. When a score is too good to be true, look for a leak first.

</details>

### Second exercise · Why does a head look at the next word?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Without a mask, induction heads look straight from *red* to *bicycle*. Two stories fit:

1. **They find a match.** The head looks for a word that comes after *red*.
2. **They like the place.** The head looks one step ahead, whatever comes before.

A head compares its **query** (what the asking word looks for) with every word's **key** (what that word offers). In the first story, the key of *bicycle* says "I come after *red*". So we put another word in place of *red*, and take only the key of *bicycle* from this new text. We test 21 places in each text, one at a time.

**Your move.** Write `new_next_key(own, changed, noise, places)`.

- `own` is a pair, `(query, key)`, for all heads of one block: `[text, head, word, size]` each. `changed` is the same pair for the text with other words in it.
- `noise` has the shape of the keys and holds random numbers.
- `places` numbers the words that ask. The next word of `places[i]` stands at `places[i] + 1`.

The attention is the softmax over all words of `query @ key / sqrt(size)`, without a mask. Return the attention on the next word, `[3, text, head, place]`:

1. with the head's own queries and keys,
2. with the next word's key taken from `changed`,
3. with a control key. Maybe any change of this size ruins the attention, whatever the key says. Build a key from `noise` that can rule this out.

**Make a prediction first:** head 5.1 puts about 60% of its attention on the next word. (An equal share for every word would be 1%.) How much is left with the new key? And with your control?

<details><summary>Hint</summary>

Each place needs one new score, between its query and the new key of the word after it. Where does this score stand in the table of all scores?

</details>

```bash
python -m research_track.blocks.B01.w03b
```

**Look at the result.** Every point is a head. The orange ones put more than 30% of their attention on the right word when random words come twice (15 heads in GPT-2, with the five from 1.2 among them). On the line, the new key changes nothing. Which story do the squares and the gray dots rule out for the orange heads?

<details><summary>Answer</summary>

![Attention on the next word with its own key, with a new one and with a random one](figures/W03b.png)

The second. With a key from after another word, head 5.1 drops from 61% to 1%. Move the key just as far at random, and 58% stays. The other four from 1.2 do the same, and so does SmolLM2's strongest, 18.6 (39% to 1%, and 46% at random). The gain goes with it: with the mask open for 5.1 alone, the loss changes by −0.33, but by −0.02 with the new key. Two blue heads, 7.11 and 5.8, need the match, too.

</details>

**Does every head need the right key?** We ran the same test on Qwen2.5. Which story fits the heads near the line?

<details><summary>Answer</summary>

![The same test for the heads of Qwen2.5](figures/W03_models.png)

Head 8.3 only goes from 48% to 46%. That rules out the first story, but it doesn't prove the second. So we changed more, one place at a time. Put another word in place of the next one, and 8.3 keeps 47%. Put another text before it, and it keeps 36%. Do both, and it's 21%. The place alone can't explain that. Of the ten strong heads that keep more than half with the new key, only 3 do after both.

**Do orange heads tell you which blocks gain from the next word?** Only where it starts. In all three models, no block gains before the first orange head. After that, the count is a poor guide. Blocks 9 and 11 of Qwen2.5 have six and gain only 0.03 and 0.02 nats, while block 24 of SmolLM2 has none and gains 0.15. (Its best head reaches 28%.)

(This run takes about 30 minutes and isn't in the notebook: `python -m research_track.blocks.B01.w03_models`.)

</details>

**Break it.** This version takes the queries and all keys from the changed text. What will the orange squares do?

<details><summary>Help - what should I see?</summary>

All that put more than 10% on the next word climb over the line. (This run uses 6 texts.) Another word asks now, and the next word's key says that it comes after this very word. They match again.

So the mistake is the control that was missing. For 5.1, a new key alone leaves 1%, and a new query alone leaves 1%, too. If both change together, it's 77%.

**The point.** Attention tells you where a head looks, not why. If the reason is a match, changing either side breaks it, and changing both restores it.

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

GPT-2 says *Paris*. Now run a **twin**, the same prompt with *Italy* in it. Take the state of *Italy* after eight blocks and put it where *France* stands in the first prompt. Let the last four blocks finish. GPT-2 says *Rome*.

Copying a state from one run into another is called **activation patching**. So does that state hold the country?

If it does, *France* from any other sentence should do just as well:

> We all ate well last night. The wine from **France** is

This copy is a **sham**: the same motions, but the country stays the same.

**Your move.** Write `swap_word(states, place, donors, finish, own, new)`. It's the swap from W01.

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

**Look at the result.** Which word does GPT-2 say after the sham? Does that tell you that the wine sentence lost *France*?

<details><summary>Answer</summary>

![What GPT-2 says after each copy, by block](figures/W04.png)

It says *Berlin*, the capital of the example country. We tried 39 countries and kept the 36 where GPT-2 first gave the right capital. After eight blocks:

| Copied in | Old capital | Twin's capital | *Berlin* |
|:--|--:|--:|--:|
| Twin: *Italy* from the same prompt | 0 | 36 | 0 |
| Easy sham: *France* from the language prompt | 36 | 0 | 0 |
| Sham: *France* from the wine sentence | 0 | 0 | 36 |

(As 95% intervals, 36 of 36 is [90%, 100%] and 0 of 36 is [0%, 10%].)

So the name alone isn't enough. The sentence in which GPT-2 read it matters, too. The twin couldn't tell us, because its sentence has the same structure. Neither could the easy sham, from *The language of Germany is German. The language of France is*.

But *Berlin* doesn't show that France is gone. Copy in zeros, or the average of the other countries, and GPT-2 says *Berlin* as well. We only know that *Paris* lost. The second exercise asks why.

**What this doesn't show.** In another prompt without an example (*I live in France, and its capital city is*), the right answer survives the wine copy in 32 of 33 countries.

**The point.** A swap that works shows that the state matters, not which part of it.

</details>

**Find a better donor.** In GPT-2, which of these keeps *Paris* most often? Choose first, then run all four.

1. *We all ate well last night. The capital of France*
2. *The wine from Germany is good. The wine from France*
3. *The capital of Germany is Berlin. The wine from France*
4. *We all ate well in Germany. The wine from France*

```bash
python -m research_track.blocks.B01.w04 --donors
```

<details><summary>Answer</summary>

The second. It keeps 34 of 36 old capitals. The third keeps 12, the first 1 and the fourth 0. So asking for the capital isn't enough, and neither is an earlier country. The best donor repeats its sentence, with a country in the same slot. (And *Berlin* isn't just copied from the example. After *The capital of Germany is Vienna*, the wine sham still gives *Berlin*, 34 times out of 34.)

Will any name do in that slot? *Anna* does half the job. It keeps 21 of 36 capitals, and GPT-2 says *Berlin* for 13. The last notebook cell of this exercise takes a sentence of your own:

```python
w04.try_sham("The wine from Anna is good. The wine from {} is")
```

**Is that only GPT-2?** We ran two more models. (This takes about 13 minutes and isn't in the notebook: `python -m research_track.blocks.B01.w04_models`.)

![The twin and the wine sham in three models, by block](figures/W04_models.png)

The wine sham fails there, too. After two thirds of the blocks (the gray lines), it keeps 2 of 30 capitals in SmolLM2 and 11 of 38 in Qwen2.5, and *Berlin* is the usual wrong answer. But wine is our hardest sentence. Four other ordinary ones keep 0 to 3 of 36 in GPT-2, 6 to 22 of 30 in SmolLM2 and 21 to 37 of 38 in Qwen2.5. And the fourth donor, which never works in GPT-2, keeps 24 of 30 and 33 of 38 in the other two. So the recipe is a finding about GPT-2.

</details>

**Break it.** This version only asks which of the two capitals scores higher, *Paris* or *Rome*. What happens to the sham, and which column of the printout gives it away?

<details><summary>Help - what should I see?</summary>

The sham now looks harmless: in 31 of 36 countries the old capital beats the twin's. But the column *Berlin* still reads 36. Many studies compare two answers, as in [1.4.1](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md). Look at what the model actually says at least once.

</details>

### Second exercise · Is France missing from the wine state?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 15 minutes on this exercise.
> ```

"GPT-2 says *Berlin*, so the wine state has lost the country." That sounds right. But perhaps the state only misses something that every country gets in our prompt.

So we try a harder copy: *Italy* from the wine sentence, into the prompt about *France*. But first we add what might be missing. We can measure it on *Japan*: its state in the prompt, minus its state in the wine sentence. This difference is a **step** from one sentence to the other. If all countries miss the same thing, other countries' steps should help *Italy*, too. GPT-2 could say

- *Rome*: the wine state holds *Italy*, and a shared step is enough to use it.
- *Paris*: the rest of the prompt decides, whatever we copy in.
- *Berlin*: a shared step doesn't help.

**Your move.** Write `corrected(wine, prompt, noise)`. All three have the shape `[country, 768]`, with the countries in the same order.

- `wine`: each country's state in the wine sentence, after eight blocks.
- `prompt`: its state in the prompt about capitals, after eight blocks.
- `noise`: random numbers.

Return two tensors of that shape. The first is `wine` plus the **shared step**, an average over countries. When you correct *Italy*, which countries may be in that average? The second is `wine` plus a control step in the direction of `noise`. The two steps should differ in their direction and in nothing else. We copy each result into the prompt of another country and count the answers.

**Make a prediction first:** we put the corrected *Italy* into the prompt about *France*. Does GPT-2 say *Rome*, *Paris* or *Berlin*?

<details><summary>Hint</summary>

What do you get when you add Italy's own step to Italy's wine state? Could that ever fail?

</details>

```bash
python -m research_track.blocks.B01.w04b
```

**Look at the result.** The shared step never saw *Italy*. So where does GPT-2's answer come from? And what did *Berlin* mean in the first exercise?

<details><summary>Answer</summary>

![What GPT-2 says after each step, one bar per step](figures/W04b.png)

GPT-2 says *Rome*, and only the wine state can have told it that the country is Italy. The step can't. The same step on random numbers: 0 of 36.

The wine state even said so before. Copy it without a step, and the right capital is among GPT-2's best 35 guesses in half of the prompts. A third country's capital is only among the best 161, of 50,257 words. *Berlin* just scored higher. So *Berlin* didn't mean "France got lost". It meant "the last four blocks can't use France well enough to win".

With *Japan is Tokyo* or *Egypt is Cairo* as the example, the shared step works in 33 of 33 and 34 of 35 countries, and the wine state alone in 0.

**What is in the step?** We changed it (the lower bars):

| Added to the wine state | Copied country's capital |
|:--|--:|
| Half of the shared step | 18 of 36 |
| The step of a single other country, four choices | 35 to 36 of 36 |
| A step to *We all ate well last night. The capital of Italy* | 4 of 36 |
| A step to *The wine from Texas is good. The wine from Italy* | 35 of 36 |

(The last two are as long as the shared step.) The question alone hardly helps. A sentence that repeats does, with a place in the same slot, though it never mentions a capital. As several steps work, we haven't found *the* missing part.

**Is that only GPT-2?** No. The shared step gives 29 of 30 in SmolLM2 and 38 of 38 in Qwen2.5. The wine state alone gives 2 and 6 there, and a random step 2 and 11. But these two models miss less. With *Japan is Tokyo*, SmolLM2 names 22 of 31 capitals from the wine state alone. In Qwen2.5, even the step to *The capital of Italy* gives 36 of 38.

**The point.** When an edit fails, ask what else you changed. "It isn't there" and "the model can't use it here" look the same from outside.

</details>

**Break it.** This version adds each country's own step, and GPT-2 says *Rome* again. Which line of the printout shows that this success is empty?

<details><summary>Help - what should I see?</summary>

The last one. Now random numbers give all 36 capitals, too. With your version, it was 0 of 36. Wine + (prompt − wine) is the prompt state, whatever `wine` holds. A test that can't fail tells you nothing.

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

The paragraph wins, as it should. Now repeat the random words. Write them twice, three times, four times, always against a real paragraph of the same length. Each copy could be easier to guess than the one before. Or nonsense stays nonsense, however often you write it.

**Your move.** Write the score, `mean_log_prob(logits, tokens)`. It's `get_log_probs` from [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md), averaged.

- `logits`, `[text, token, vocabulary]`: GPT-2's scores for the next token, at every token.
- `tokens`, `[text, token]`: the ids of the text itself.

Return one number per text, as a tensor `[text]`. The logits at token 0 are the guess for token 1. Nothing guesses token 0.

**Make a prediction first:** do the 12 random words ever catch up with a real paragraph? If so, after how many copies?

<details><summary>Hint</summary>

Drop the last row of `logits` and the first of `tokens`, and they line up. `gather` picks one number per row.

</details>

```bash
python -m research_track.blocks.B01.w05
```

**Look at the result.** More copies also make a longer text. Does the loop win because it has many copies, or because it's long? Think of a run that could tell.

<details><summary>Answer</summary>

![How often repeated words score above a real paragraph, for one to six copies](figures/W05.png)

Three copies are enough. We made 40 lists of random words and compared each with 40 real paragraphs from this course:

| Copies | 1 | 2 | 3 | 4 | 5 | 6 |
|:--|--:|--:|--:|--:|--:|--:|
| Random words win | 0% | 28% | 92% | 100% | 100% | 100% |
| Score of the newest copy | −9.2 | −1.1 | −0.2 | −0.1 | −0.1 | −0.1 |

(At three copies it's 92% [84%, 99%], the shaded band in the figure. The gray and blue lines repeat the first 12 tokens of a real paragraph, in order and scrambled.)

The last row shows why: after the first copy, GPT-2 only has to copy. A real paragraph keeps paying for new things.

**It's the copies, not the length.** Fill 24 tokens in three ways: 2 copies of 12 random words win 28% of the time, 4 copies of 6 win 97%, and 8 copies of 3 win 100%.

**The order counts, but only over a few words.** Shuffle the words again for each of six copies, and they win 2% of the time (the black line). Keep pairs together when you shuffle, and it's 79%. With groups of three, it's 96%.

**Is that only GPT-2?** No. With three copies, random words win 82% of the time in SmolLM2 and 68% in Qwen2.5, and with four 97% and 95%. (The numbers since the table come from a run of about 12 minutes, saved in `results/W05_models.json`: `python -m research_track.blocks.B01.w05_models`.)

**What this doesn't show.** Our paragraphs are course pages. Against other prose, three copies won 80% in GPT-2.

</details>

**Let the score pick.** GPT-2 writes five tokens, 16 times over. We keep the try with the best score and go on from there, up to 80 tokens. How will such a text differ from one that GPT-2 writes in a single try? (We saved the texts, so this run only scores them.)

```bash
python -m research_track.blocks.B01.w05 --written
```

<details><summary>Answer</summary>

It repeats itself. *Repeated runs* are three tokens in a row that the text already had.

| Tries | Average score | Repeated runs |
|--:|--:|--:|
| 1 | −3.75 | 1% [0%, 1%] |
| 16 | −1.34 | 22% [15%, 30%] |

Here is one of the 27 prompts, *The bakery on the corner sells ...*

- **1 try:** *lamb staples like lavender oil, almond oil, almond milk, and nix type eggs. The neon sign reads "Don't eat it" ...*
- **16 tries:** *bread for $5. The bakery on the corner sells bread for $5. The bakery on the corner sells bread for $5. ...*

Selection raises repetition in 26 of the 27 texts, and sometimes it ends in a loop. (We left out 5 more prompts for ugly content.)

**The point.** The score measures how predictable a text is, not how good. The two go together until you select hard for one of them.

</details>

**Break it.** Here is another repair that sounds right. Random words are unlikely on their own, so ask how much the *context* helped: subtract the score each token would get if GPT-2 had read nothing before it. Does this stop the loop?

<details><summary>Help - what should I see?</summary>

It opens the hole wider. The random words now win 99% of the time after only two copies, and 10% of the time with a single one.

A random word is unlikely on its own, and once it's a copy, the context explains nearly all of it. So the loop gets credit for every rare word it repeats.

</details>

### Second exercise · Can you write a score that a loop can't cheat?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

A loop wins because copies are cheap. Here are two repairs that sound right:

- **The worst twelve tokens.** Judge a text by its worst passage.
- **New words only.** Leave out what the text has already said.

Random words are too easy a test: their first copy is bad enough to give them away. We need a loop made of good English. So each paragraph meets **its own first twelve tokens, repeated**. With a perfect score, no paragraph loses. If you toss a coin, half of them do.

**Your move.** Write the second repair, `new_words_score(log_probs, tokens)`.

- `log_probs`, `[text, token]`: the log-probability that GPT-2 gave to each token. A beginning-of-text token stands in front, so the first word has one, too. (We saved these numbers for our 120 texts, so the run is quick.)
- `tokens`, `[text, token]`: the ids of these tokens.

A word is **old** if the text already had it right after the same word as now. In *the red car and the red bus*, only the second *red* is old, because it follows *the* again. The second *the* is new: before, it didn't follow *and*. The first word of a text is always new. Return one number per text. Old words should neither help a text nor hurt it, and a long text shouldn't lose for being long.

**Make a prediction first:** we repeat the first twelve tokens of 40 paragraphs, up to six times. How many paragraphs lose to that, if you judge by the worst twelve tokens? And with your score?

<details><summary>Hint</summary>

Go through one text at a time, and remember the pairs of neighbors that you've seen. If you count an old word as 0, how good a guess is that?

</details>

```bash
python -m research_track.blocks.B01.w05b
```

**Look at the result.** Which test tells the two repairs apart? Is your score safe from loops now?

<details><summary>Answer</summary>

![How many paragraphs lose to their own beginning, for three scores](figures/W05b.png)

With six copies:

| Score | Random words win | Paragraphs that lose to their own beginning |
|:--|--:|--:|
| The usual score | 100% | 40 of 40 |
| The worst twelve tokens | 0% | 22 of 40 |
| New words only | 0% | 0 of 40 |

Random words can't tell the two repairs apart. The paragraph's own beginning can. (With two copies, 4 of 40 lose under your score. In SmolLM2, the last column reads 40, 21 and 1, and in Qwen2.5 40, 20 and 0.)

So your score stopped our loops. But we chose them.

</details>

**Now write a loop that your score likes.** Pick a sentence. We write it six times and score it. Your goal is to beat all 40 paragraphs. This one doesn't. What kind of sentence could?

```bash
python -m research_track.blocks.B01.w05b --try "The bakery on the corner sells bread."
```

<details><summary>Answer</summary>

One that GPT-2 finds easy. *I don't know what to do.* gets −1.96 and beats all 40. (The best paragraph gets −3.34.) *The bakery on the corner sells bread.* beats 6. The best loop we found is the alphabet, *a b c d* and so on, with −0.76.

Your score counts only 10 of its 48 tokens: the sentence, once, and the way back to its start. The other copies are free. So one easy sentence is enough.

**Then what stopped our own loops?** One ugly word. They break off in the middle of a sentence, so GPT-2 doesn't expect the second copy. Its first word gets −15.9 on average. Leave this word out, and 9 of 40 paragraphs lose.

**A search finds such texts, too.** GPT-2 wrote as above, for 64 prompts, but now the new score picked the best of 16 tries. (We saved the texts that our own version of the score picked.)

| Picked by | Repeated runs | Texts with a loop |
|:--|--:|--:|
| Nobody, one try | 1% [1%, 2%] | 0 of 54 |
| The usual score | 23% [18%, 29%] | 4 of 54 |
| New words only | 16% [11%, 21%] | 2 of 54 |

(A loop is the same three or more tokens, three times in a row. Ten prompts are missing in the last column, because of what GPT-2 wrote.) The new score repeats less, but far more than a single try. An old word costs nothing, and a new one usually pulls the average down. So it can pay to stand still.

</details>

### Looking back · Five claims, five experiments

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise. It needs no code.
> ```

Here are five claims from the five weeks. For each, write down the result that supports it best and its strongest **rival**: another story that explains this result just as well. What does the rival predict for one of your other runs?

1. The wine state still holds *France*.
2. A loop can't cheat a score that counts only new words.
3. Just before block 10, GPT-2 still reads the hour from its word, in our 168 sentences.
4. Without a mask, head 5.1 looks at the next word because it finds a match.
5. Training B is less selective than training A.

Which rivals survive?

<details><summary>Answer</summary>

| Claim | Support | Rival | What the rival predicts, and what we saw |
|:--|:--|:--|:--|
| 1 | With the shared step, 36 of 36 capitals are right | The step itself brings the answer | The same step on random numbers works, too. It gives 0 of 36. |
| 2 | 0 of 40 paragraphs lose to their own beginning, repeated | It only stops the loops that we built | Another loop wins. It does: *I don't know what to do.* beats all 40. |
| 3 | The swap moves the scores 21% of the way | The swap moves them whatever we ask | The same for the other fact. There, it's 2%. |
| 4 | With a new key, 61% attention drops to 1% | Any change of the key would ruin it | A random change of the same size does the same. It leaves 58%. |
| 5 | B stops *Mary*, and A doesn't | B was only trained harder | At the same success, A leaves as little elsewhere. It would leave 53% (between two of its runs), and B leaves 6.3%. |

Only the rival of claim 2 survives, so the claim has to shrink: this score stops the loops that we built. The other four stand, but only against the rival that you tested.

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
