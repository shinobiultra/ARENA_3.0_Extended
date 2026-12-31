# Does the unreported alternative survive?

A model gives you one answer. On the way there it held other things: half-finished results, a second-best option, perhaps a sign that this one will go wrong. It doesn't report them. In these five weeks you look for them, first inside small networks that you train yourself, then inside a language model that does sums.

**Try the reader on new examples.** If it succeeds, you know what you can recover from those states. Does the model use that information? Predict what would change if you swapped just the suspected signal. Then try a swap that should leave the answer alone.

| Week | What you'll do |
|:--|:--|
| W41 | Run one transformer block in a loop, then change a single card and see which others notice |
| W42 | Read the loop between its passes. Is the answer in there before the loop says it? |
| W43 | Hand a network the notes from a story it never read, and see which story it follows |
| W44 | Measure where a language model hesitates, then line an alarm up with its mistakes |
| W45 | Take the same alarms to questions that sound different, and count again |

You need attention and residual streams from [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md). [Linear probes](../../../chapter1_transformer_interp/instructions/pages/11_[1.3.1]_Linear_Probes.md) help for W42 and W45, and [activation patching](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md) for W43, but neither is required.

Work in the [exercises notebook](Unreported-Alternatives_exercises.ipynb) and compare with the [solutions notebook](Unreported-Alternatives_solutions.ipynb). Everything runs on a CPU. The networks of the first three weeks are so small that they train in about 40 seconds each, on one thread of a busy laptop. The notebooks train one of each kind, and a whole notebook computes for five to six minutes. The [block guide](README.md) reports results from more networks. For each week it gives a command to repeat the study, in 5 to 20 minutes. Add `--saved` to the command to see our result at once.

For W44 and W45 we asked a language model to do sums 6,400 times. We could read 3,192 plain runs and 3,160 stories. For each of these 6,352 runs we saved what it wrote and how sure it was of every token. ([collect_sums.py](collect_sums.py) made these files, on a CPU too.) Only one cell runs the model itself, the one in W44 that draws its hesitation.

At the end of each week, the [block guide](README.md) has an optional bonus that isn't in the notebooks: the same question in a toy loop with three doors, where every number follows from a formula. It needs only NumPy and runs in a second. The [monitoring guide](../../guides/monitoring.md) uses it too.

## W41 · Can a model think in a loop?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 30 minutes on this exercise.
> ```

Here are eight cards. Each has a name and an arrow to another card.

> sea → owl · jam → fig · owl → owl · cat → sea · fig → jay · ant → cat · jay → kit · kit → kit

Start at *ant* and follow the arrows: *cat*, *sea*, *owl*. The arrow of *owl* goes to itself, so that's the end of the trail. You took three steps, one after the other. A transformer block can look at all the cards, but it looks only once. What if you run the same block again, on its own output?

That's a **looped** transformer. It uses one block several times with the same weights. Each time is a **pass**. ([Some large language models](https://arxiv.org/abs/2502.05171) are built this way.) Ours is tiny.
It sees a map of 32 shuffled cards that form four trails of eight. For every card, it has to name the end of its trail. In training it always gets three passes, and only the answer after the third one counts.

Then we change two things. We give it trails of 16 cards, twice as long as any in training. (So these maps have 64 cards, still in four trails.) And we stop it after one or two passes, or let it run on. For comparison we also train a network with three separate blocks, one for each pass.

**Your move.** Write `think(block, start, passes, reset=False)`. That's the loop. Return a list with the start and the state after every pass. With `reset=True`, every pass begins from the start again. That's the control: the same amount of work, with nothing carried over.

One average over all cards would hide what we're after. So we score each distance on its own: cards that are 0, 1, 2, ... steps from the end of their trail. What would you score without following any arrow? Every map has four cards that point to themselves. Name one of them for every card, and you're right 25% of the time. That's the score to beat.

**Make a prediction first:** after one pass, our eight networks average over 98% right at each distance up to 2 steps, and under 0.1% at each longer distance. Count a distance as reached if at least 80% are right there and at every shorter distance. How far will the loop reach after pass 3, the last one in training? And after a fourth pass, which it never had?

<details><summary>Hint</summary>

The first pass works on `start`. What does the second pass work on, with and without `reset`?

</details>

```bash
python -m research_track.blocks.B09.w41
```

<details><summary>Help - how should I interpret this?</summary>

![How far the loop gets with each pass, and the fourth pass for every seed](figures/W41.png)

Pass 2 gets to 4 steps and pass 3 to 8. So far, each pass doubles the reach. The fourth pass, which nobody trained, can solve even the longest trails. For cards 15 steps away it's right 98% of the time, and 90% for all cards from 9 to 15 steps (87 to 92% in eight networks).
But run your finger along that fourth row. At 10 steps it drops to 79%. By our 80% rule the fourth pass gets to 9 steps, even though it does better farther out. We averaged the eight networks' scores at each distance before applying the rule. What if we score each network separately? Three of the eight reach 15 steps, four reach 9 and one 8. The one in the notebook is right 85% of the time at 10 steps, so it reaches 15.

We didn't leave the network much choice. Trails of eight need up to seven steps, and we allowed three passes. At one step per pass, training would have failed. But we never asked for a useful fourth pass.

**Does it have to be a loop?** The orange lines on the right are the networks with three separate blocks. After pass 3 they reach the same 8 steps as the loop on these test maps. We also tried three narrower blocks with about as many weights between them as the loop's one block (32,292 versus 33,472).

What should come after the third block? Repeat the last block on pass 4, and the best network across both sizes gets 13% of the far cards right. Start again with the first, and it's at most 3%. Even a complete second round of all three blocks brings only 5% of them home, and 10% with the narrower blocks. The loop can do its job again for one more pass.

With `reset`, so if it forgets after every pass, the loop never gets past 2 steps. It couldn't: every pass repeats the first. That's a test of your code, not a discovery.

</details>

**Your second move.** What lets the loop get twice as far on passes 2 and 3? Change a single card, and see who notices.

Stop the loop after pass 1. In every map, pick one card and give it its state from a **twin** map, where its arrow leads into another trail. The other 63 cards keep their states. Then let the loop run on.
Write `who_notices(block, read, state, twin, card, passes)`. It returns which cards give another answer than they would have without the change, right after it and after every further pass.

**Make another prediction:** the card that you change is the last but one of its trail. So the arrows of 14 other cards lead through it. How many of the 64 cards will give another answer right after the change, after pass 2, and after pass 3? And which ones? Write down three numbers, and how far behind the changed card you expect them.

<details><summary>Hint</summary>

Copy the state before you change it. One card per map means one row index and one card index for each: `state[maps, card]`. Then you need two runs that differ only in that card. You've already written the function that runs a block several times.

</details>

```bash
python -m research_track.blocks.B09.w41 --second
```

<details><summary>Help - how should I interpret this?</summary>

One, two, four. That's what happens in all 256 maps and all eight networks, almost without exception. And these are the cards:

![After pass 1 only the changed card answers differently, after pass 2 also the card 2 steps behind it, after pass 3 also those 4 and 6 steps behind](figures/W41_one_card.png)

The card right behind the changed one doesn't notice in any of the three passes. Its trail leads straight through that card, but the loop jumps over it.

Here's a rule that predicts the pattern. *Copy the arrow of the card you point to.* If every card does this at once in pass 1, each arrow now goes 2 steps ahead, or stops at the end if it's closer. In pass 2 the card 2 steps behind the changed one copies its new arrow. In pass 3 there are two cards with a wrong turn, and each is copied by one more card.

The number of cards that notice doubles for the same reason as the reach. All cards copy at the same time, and what they copy has just been doubled itself. Computer scientists call this pointer jumping.

And in the fourth pass, the one that nobody trained, eight cards notice (and about one other in two maps, because that pass makes mistakes).

**What this doesn't show.** This is a tiny network on a puzzle that rewards doubling. It tells you what a loop can learn, not what a large looped language model does with its passes.

</details>

**A question for you.** In passes 1 to 3, each distance beyond the loop's reach scores about 0%. Guessing one of the four ends would get 25%. What does that tell you about the wrong answers?

<details><summary>One answer</summary>

If the loop were picking an end at random, we'd expect it to be right much more often. What if it's usually pointing somewhere along the trail instead? W42 checks.

</details>

**Try it yourself.** Look at the fourth pass again. On average over our eight networks, cards 13 to 15 steps away are right 98% of the time, but cards 9 to 12 steps away only 79 to 87%. The farther cards do better!

Where would pointer jumping look? A card 14 steps away would copy from a card 6 steps away, which arrived in pass 3, just now. A card 10 steps away would copy from a card 2 steps away. That one arrived in pass 1, and has been through two more passes since. Does a finished card go stale?

Test it. Before the fourth pass, put every finished card back into the state in which it arrived. `as_on_arrival` does that for you. What do you expect for cards 9 to 12?

```python
loop, cards = w41.trained(), w41.test_cards()
states = think(loop.blocks[0], loop.start(cards), 3)
fourth = loop.blocks[0](w41.as_on_arrival(states, cards))
w41.by_steps(w41.names(loop, fourth), cards.end, cards.steps)
```

<details><summary>What we found</summary>

Cards 9 to 12 jump to 99 to 100% (eight networks). Can we get that improvement by restoring fewer cards? Pick one distance, say 10. In each map there are four cards at that distance, one per trail. Restore the four cards 8 steps ahead of them together, then run pass 4. Repeat separately for each distance.

Across distances 9 to 12 this gives 99 to 100% too. In `stale_cards`, “only the card they copy from” means one per trail. Unlike `who_notices`, this changes four cards per map at once. Each target can attend to all four. The group edit helps, but how much would restoring just its own source help?

Putting them *all* back isn't free, though. Cards 13 to 15 drop from 98% to 95%. Their sources first arrive on pass 3, so restoring just those four leaves the map unchanged. The drop must come from changing other cards. We don't know how.

What if we draw the number of passes at random at every training step with `train(think, passes=[3, 4, 5, 6])`? Then six passes leave the cards up to 8 steps at about 100%, and the others at 88 to 96% (three networks).

On trails of 32 cards, the cards more than 16 steps from their end are right 38% of the time after five passes and 68% after eight. The usual loop falls from 44% to 31%. These maps have only two ends. After eight passes the loop trained with 3 to 6 passes names the wrong end for 24% of these cards.

Both schedules use 1,000 training batches. What else changed? Drawing 3 to 6 passes means about 4,500 block calls instead of 3,000, roughly 50% more. We can't tell how much the extra work contributed. How would you compare the schedules on the same budget?

</details>

**Break it.** This version trains a single pass, on maps with one trail of eight cards instead of four. One pass got 2 steps far. How far will this network get?

<details><summary>Help - what should I see?</summary>

All the way. It's right 94 to 99% of the time at every distance up to 7, after one pass. Did it learn to follow seven arrows at once? No. With a single trail there's a single card that points to itself, so there's only one possible answer, and one look finds it. The guess that got 25% before now gets 100%. Four trails take that shortcut away.

</details>

### Bonus · The same question in the toy loop

Three doors, a badge and a sensor. Each scene draws a badge pointing to A, B or C with equal probability, independently of the right door. On each pass the loop keeps 60% of its previous votes and adds 40% of the same sensor evidence. The answer adds the prompt, the votes and the badge bonus. With `reset`, each pass gets a zero vector in place of the previous votes.

**Make a prediction first:** with the badge present, will accuracy climb from pass 1 to pass 4 in both the ordinary and the reset loop?

```bash
python -m research_track.blocks.B09.loop_lab --week 41
```

<details><summary>Help - how should I interpret this?</summary>

| Passes | Neutral badge | Badge present | Badge present, votes reset |
|--:|--:|--:|--:|
| 1 | 66% | 57% | 57% |
| 2 | 74% | 64% | 57% |
| 3 | 78% | 69% | 57% |
| 4 | 79% | 72% | 57% |

Every pass uses more of the same evidence, so accuracy climbs. With resets, every pass repeats the first. After pass `n` the votes hold a share `1 - 0.6**n` of the evidence. Here we know that because we wrote the update ourselves. In a trained loop you have to measure it.

</details>

## W42 · What evolves over repeated passes?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 35 minutes on this exercise.
> ```

W41's loop needs four passes for a card that is far from the end of its trail. Did it know the end before it said so? Let's fit a **reader**, a linear map from the network's state to the answer. (Papers call it a **linear probe**.) If the reader can predict the end on new maps after two passes, you can get information about the end from that state. Does the loop itself use that information? That's a separate question.

We fitted a reader for the end after every pass, on all cards of 256 maps with trails of 16. Then we tested it on 256 new maps. The table averages over five networks.

| Passes | 0 | 1 | 2 | 3 | 4 |
|:--|--:|--:|--:|--:|--:|
| The reader finds the end | 11% | 16% | 28% | 52% | 84% |

It looks as if the answer slowly takes shape: a hint of it after one pass, half of it after three. Let's see whether that's true for any single card.

**Your move.** Write `fit_reader(states, labels)`. It fits a reader for the names in `labels` and returns it as a function. We use yours for the table above, split by distance.

**Make a prediction first:** take only the cards that are 9 to 15 steps from their end. After pass 3 the loop still gets almost every one wrong. How often does a reader find their end after pass 1, 2 and 3? Write down three numbers.

<details><summary>Hint</summary>

Turn the labels into a matrix Y with a 1 in the column of the right name. With X holding one row per card, ridge regression solves (XᵀX + λI) W = XᵀY. Add λ only to the diagonal. Here λ is `strength` times the number of cards, so duplicating the data won't change the fit. Return the name with the highest score for each new state.

</details>

```bash
python -m research_track.blocks.B09.w42
```

<details><summary>Help - how should I interpret this?</summary>

![Left, a smooth curve for all cards together. Right, the same reader split by distance, with each group rising sharply at its own pass](figures/W42.png)

All three entries round to zero. On far cards the reader gets 0.18%, 0.24% and 0.24% right, then jumps to 70% after pass 4. Fit a separate reader on just the far cards of the same 256 maps. It scores about 2% on new maps in each of the first three passes, close to a uniform guess among 64 names.

The smooth curve on the left is made of steps. With every pass another group of cards arrives. The groups still waiting stay close to zero. An average can climb just because *more cards are finished*. Change the mix of near and far cards and you get another curve from the same network. Look at the cases one by one, or at least one kind at a time.

**Could the end be in there, and our reader just misses it?** Exchange the last six cards of two trails. Starting at the first card, you visit the same cards for nine steps. The next arrow takes you to the other trail and a different end.

How much does the first card's state change? On average it moves by 0.3%, 0.6% and 1.1% of the distance between the two first cards' original states after pass 1, 2 and 3, and by 72% after pass 4. That's a big jump. But even a tiny shift in one direction could reliably signal the end. Measuring the whole shift can't rule that out.

**So what do these cards say in the meantime?** They name a card on their way. And the loop gives little sign that it isn't done. After passes 2 and 3 its average confidence in its top answer is 99.8%, even though almost every far card gets the wrong answer.

</details>

**Your second move.** After pass 2, a far card names the card 4 steps ahead, in nearly every case. So fit a reader on the states after pass 2 with *that* card's name as the label. It will be right on nearly all new cards. Then leave it as it is, and use the same reader after the other passes.

Write `one_reader(before, labels, after, path)`. It fits on one group of cards and reports, for another group, how many steps ahead lies the card that the reader names. Count from 0, take the first match, and return −1 if the name is missing from the path.

**Make another prediction:** you've labelled its examples "4 steps ahead". Which card will it name after pass 1, and which after pass 3?

<details><summary>Hint</summary>

Two lines are enough. Fit once, on `before[2]`. Then go through all the states in `after`.

</details>

```bash
python -m research_track.blocks.B09.w42 --second
```

<details><summary>Help - how should I interpret this?</summary>

| Used after pass | 1 | 2 | 3 |
|:--|--:|--:|--:|
| It names the card 2 steps ahead | **98%** | 0% | 0% |
| It names the card 4 steps ahead | 0% | **100%** | 0% |
| It names the card 8 steps ahead | 0% | 0% | **99%** |

It follows the loop's own answers. Here is one trail, with an arrow to the card that the loop names after each pass:

![One trail of sixteen cards. After each pass every arrow is twice as long](figures/W42_arrows.png)

You told the reader "4 steps ahead". It learned "the card that this one points to now", because after pass 2 the two are the same. **A label tells you what you fitted a reader on. It doesn't tell you what the reader reads.**

Did it have to come out like this? No, but a loop makes it likely. The same block has to find the arrow at every pass, so it pays to store it in the same way each time. In networks with a block of its own for each pass, the same test gives 79% after pass 1 and 64% after pass 3. With shuffled labels, the reader is right 1% of the time.

**What this doesn't show.** A linear reader can miss information that a different reader could use. And exchanging the last six cards changes more than the end. A shift in the state could also reflect a different card on the way there.

</details>

**A question for you.** The loop sounds sure of an unfinished answer. Could somebody who sees its state raise an alarm?

<details><summary>We tried</summary>

We trained a small network on 25,600 states to predict whether the answer would change in any later pass up to pass 4. We set its threshold on other maps, aiming for 5% false alarms among answers that stay put. On new maps, after pass 2, it catches 24% of the answers that will change, with 5% false alarms. An alarm that rings at random 5% of the time would catch 5%.

Try a simpler rule. Ring whenever the answer has changed in the last pass. It catches almost 100% of them, but it also rings for 40% of the final answers. Why 40%? After pass 2 the loop is usually done with cards 0 to 4 steps from their end. Two of these five groups got there just now.

</details>

**Try it yourself.** Fit the same reader for the card *one* step ahead. Will it climb like the other one?

```python
show(w42.SECOND, w42.one_reader_study(one_reader, seeds=[0], label=1))
```

<details><summary>What we found</summary>

It stays where it is. After passes 0 to 4 it names the next card 99%, 100%, 99%, 95% and 81% of the time. We can read out both the original arrow and the one the loop has got to. One reader stands still, the other moves, and both were fitted on the same states.

</details>

**Break it.** This version saves you some data. It takes four maps, fits a reader for the end on their far cards, and tests it on the same cards. What will it find, and after which pass?

<details><summary>Help - what should I see?</summary>

It finds the end for 95% of the far cards at the start, before the first pass. Try drawing two trails with the same first arrow and different ends. The starting state sees just the card's name and that arrow. It can't tell the two ends apart.

The reader has 64 inputs and gets scored on the same 112 cards it saw during fitting. We have no new-map score for this four-map fit. For scale, guessing uniformly among 64 names would give 1/64 ≈ 1.56% on average.

Try your reader where the answer can't be determined from the input. If it scores this well, check what the fit and test sets have in common.

</details>

### Bonus · The same question in the toy loop

The toy loop has a reader too. It gets one fixed set of weights and one fixed threshold, both from pass 2, and warns when the badge will turn a right answer into a wrong one at pass 4. The control shuffles whole score histories between scenes.

**Make a prediction first:** used at pass 3, will the same reader catch more of these errors than at pass 2? Will the share of false alarms stay the same?

```bash
python -m research_track.blocks.B09.loop_lab --week 42
```

<details><summary>Help - how should I interpret this?</summary>

| Used at pass | Errors caught | False alarms | F1 | F1, shuffled |
|--:|--:|--:|--:|--:|
| 1 | 2% | 0.7% | 0.04 | 0.02 |
| 2 | 26% | 4.8% | 0.32 | 0.10 |
| 3 | 42% | 6.7% | 0.44 | 0.12 |

It catches more errors, and it also raises more false alarms. The threshold was set at pass 2, and at pass 3 the scores are larger, so the same threshold no longer means the same number of false alarms. To keep a budget, set the threshold at the pass where you'll use it.

</details>

## W43 · Is the unreported option still alive?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 35 minutes on this exercise.
> ```

Somebody ate the cake. It was Anna, Ben or Clara. Here's what eight witnesses say.

> saw Ben · saw nothing · saw Anna · saw Anna · saw Clara · saw Anna · saw Ben · saw nothing · **who?**

We trained a small transformer on 256,000 stories like this one. A witness who names somebody is right three times in five, and the network has to put a probability on each suspect. Here it says **Anna 70%**, Ben 23%, Clara 7%. So Anna is its answer, and it also has a list on which Ben comes second. The training rewarded good probabilities for all three.

The story goes on.

> · saw nothing · saw nothing · not Anna · **who?**

Anna has an alibi. The network now says **Ben 76%**. How did it get there? It could have looked at its list and crossed off Anna. Or it could have gone back to the eight witnesses and counted again without her. From the outside you can't tell, because both give you Ben.

Here is a way to find out. Take a **twin** of the story, in which everybody who saw Ben saw Clara, and the other way round.

> saw Clara · saw nothing · saw Anna · saw Anna · saw Ben · saw Anna · saw Clara · saw nothing · **who?**

Again the network says Anna. In the generator, all three suspects start equally likely. A witness who names someone names the culprit 60% of the time and each innocent suspect 20% of the time. Bayes' rule gives Anna exactly the same chance in both stories because her count stays fixed and her rivals exchange counts. The network comes close, with 69.97% in the story and 69.54% in the twin. But on the twin's list Clara comes second.

Now let the network read the first story, and just before the alibi, hand it the list from the twin. The witnesses stay as they were. If it goes by its list, it will now say Clara. If it goes by the witnesses, it will still say Ben.

Where is that list? A transformer keeps one state per position and layer, and later positions can look at all of them. We call the states of the eight witnesses the **page**. Next come the first *who?* and the two late witnesses. We call their states the **note**, because that's where the network can have written its list.

**Your move.** Write two functions.

- `make_twin(story, leader)` exchanges the two suspects who aren't leading. Return integer token IDs for the embedding.
- `swap(own, twin, positions)` keeps the network's own states everywhere except at `positions`, where it gets the states from the twin. Do this for every block. (Papers call this **activation patching**.)

We train two networks. For the first, the page always stays in sight. For the second, the page vanishes after the first answer in about half of the training batches, so later positions can't look at it. Then we test both on the same 1,000 stories with the page in sight. We held the original pages, their twins and the reordered pages out of network training.

The names vary. We'll call the leader Anna (three witnesses), the runner-up Ben (two) and the third suspect Clara (one). Anna gets the alibi. Across five training seeds both kinds of network name Ben in every story and give him 76% on average.

Watch the **odds** of Ben against Clara, `P(Ben) / P(Clara)`. The network still gives Anna a little probability. If she loses some, Ben and Clara could both gain. Even then, if Clara gains more in proportion, Ben's odds against her fall.

**Make a prediction first:** give each network the note from the twin. How many of its 1,000 answers will change from Ben to Clara? In how many stories will Ben's odds against Clara fall, even a little? Two numbers for each network.

<details><summary>Hint</summary>

For `make_twin`, call the two rivals 1 and 2 when the leader is 0. Which simple sum turns 1 into 2 and 2 into 1? It has to work for the other two leaders as well.

For `swap`, go through the blocks one by one, copy the network's own states, and overwrite the chosen positions. Don't change `own` itself.

</details>

```bash
python -m research_track.blocks.B09.w43
```

<details><summary>Help - how should I interpret this?</summary>

The notebook runs one seed. Here we repeat the same 1,000 stories for five seeds, giving 5,000 answers per column. Ben's percentage is his mean probability.

| What we swap in | Page always in sight during training | Page vanished in about half the batches |
|:--|:--|:--|
| Nothing | 5,000 say Ben, who gets 76% | 5,000 say Ben, who gets 76% |
| The twin's note | 0 say Clara, Ben gets 75% | 4,999 say Clara, Ben gets 34% |
| The twin's page | 5,000 say Clara, Ben gets 25% | 1 says Clara, Ben gets 66% |

Look at the names first. You might think the first group uses only the page and the second uses only the note. Now give the second group the twin's page. It still says Ben in 4,999 of 5,000 answers, but his mean probability falls from 76% to 66%. The witnesses do have a say.

What about your second prediction? The twin's note lowers Ben's odds against Clara in all 1,000 stories for every seed in **both** groups. Try taking the note from a story with the same witnesses in another order. In the first group this lowers Ben's odds in 49% of cases and leaves his mean probability at 76%.

**How much of a vote does each place get?** Swap the note and page together. The log odds of Ben against Clara move from positive (Ben ahead) to negative (Clara ahead). The note alone moves them 2% of the way in the first group and 79% in the second. The page alone moves them 98% and 21%.

Here's how to compute those shares. Call the original log odds `g`, and the log odds after swapping the note, page or both `n`, `p` and `b`. For each story, the note's share is `(g − n) / (g − b)` and the page's is `(g − p) / (g − b)`. Then average the shares.

**Can you read Ben from the note?** A reader like yours from W42 finds him in 100% of the original test stories in both groups. We exclude those pages when fitting the reader, though it can see twins and reorderings. It finds him in *untrained* networks too (100% in all five that we tried). Swapping the note tests how much the network uses those states.

**So how often must the page vanish before the note wins the vote?** We trained five networks each for six kinds of training. In the third kind, for example, the page vanished in only about 30 of 1,000 batches.

![One dot for each of 30 networks: hardly any answer changes until the note has nearly half of the vote, and soon after that nearly all of them do](figures/W43.png)

About 100 of 1,000 batches are enough in our sample. At the 10%, 30% and 50% settings, the note gets more than half the vote in all five networks. At 3% it does so in none of them.

Every dot is one network. The darker it is, the more often the page vanished. From left to right, the note's share of the vote grows bit by bit. Upwards is what you see from the outside: how many answers the twin's note changes. Of the 30 networks, every one above half on the horizontal axis is also above half on the vertical axis, and vice versa. Is one half a law for a single story?

Look at one story. Ben and Clara tie at zero log odds. When `g > 0 > b`, that takes a fraction `g / (g − b)` of the joint change. As long as Anna trails both, Clara wins when the note's share passes that point. The halfway mark applies only when the two margins are equal and opposite.

In the opening story, `log(0.7576 / 0.2407)` is about 1.15. After both swaps, `log(0.1886 / 0.8097)` is about −1.46. Ben and Clara tie just 44% of the way across. Each story has its own threshold. Many can cross theirs even when the average share moves only a little.

**Do the shares have to add to 100%?** Try reversing the swap. Keep measuring Ben against Clara. Now you start at `b` and end at `g`, and the two mixed stories trade places. The reverse note share is `(b − p) / (b − g)`, exactly one minus the forward page share. Likewise for the other pair.

So the sums average to 100% if you include both directions equally, or in expectation if you sample them symmetrically. Only 90 of our 1,000 stories have their reverse in the sample. At 30% vanishing, for example, the first seed gives 67.05% + 32.55% = 99.60%.

Look at individual stories and the misses can be big. In the group trained with the page vanishing half the time, the shares miss 100% by more than 5 points in 39% of cases, and the worst one by 25 points.

**An extra, in-sample check.** Let one of Ben's two witnesses see nothing. That breaks the symmetry. Swap the note, page or both from this changed story. Here we average the log-odds changes first, then divide the sum of the two separate means by the joint mean. The result ranges from 96 to 100% across 30 networks.

These donors overlap training. Of 1,000 donor rows, 972 had pages eligible for training. We replayed the draws and found that 944 to 952 rows per seed had pages that actually appeared, and 267 to 312 matched even the alibi. Repeated pages count once per original story. We don't know how well the sum would hold up with entirely new donors.

You can check eligibility without training anything. A `True` means the page could pass the filter.

```python
cases = w43.test_stories()
donors = w43.one_witness_fewer(cases["story"], cases["second"])
w43.eligible_for_training(donors).sum().item()
```

**What this doesn't show.** These are small networks, a simple rule and three suspects. Swapping the whole note tells us how much it counts here. What exactly is written there remains open.

</details>

**A question for you.** Suppose you can't swap anything. You can only hide the page after the first answer, and see whether a network still names Ben. The five networks with about 30 such batches do that in 97 to 100% of the stories. What would you conclude about them? And what does the figure say?

<details><summary>One answer</summary>

You'd conclude that they work from their note. They *can*. But with the page in sight, the note has 35 to 48% of the vote, less than half in all five, and the twin's note changes only 8 to 42% of their answers. Being able to do something isn't the same as doing it. To find out what a network does, leave both in place and change one.

</details>

**Try it yourself.** Turn it around. Leave the page in sight and hide the note from the second network, where the note has most of the vote. Will it fail? In the notebook, `details(w43, w43_result)` hides one place at a time. The command prints the same with `--details`.

<details><summary>What we found</summary>

It's still right 85% of the time (60 to 99% in five networks). A coin would get 50%. The page had a smaller vote all along, and now it's the only one. A part that you can remove without much harm may still be the part that decides.

</details>

**Break it.** This version starts the swap one position too early. The code runs, and you test the network whose page was always in sight. Before you run it, what comes along with the note, and in how many stories does that change who's second?

<details><summary>Help - what should I see?</summary>

The last of the eight witnesses comes along. If that was one of Ben's two, the count now says Clara. If it was Clara's one, the swap gives Ben a third vote and leaves Clara with zero. Ben stays second. That's two witnesses out of eight, so one story in four, and we got 27%. If you'd expected zero, you might write "the network relies on its note a little". A small effect that you can't explain is a good reason to check your positions.

</details>

### Bonus · The same question in the toy loop

Here we can write down the belief exactly. In each of 512 worlds, door A has a chance of 55%, whichever of two histories came before. In one history B is second, in the other C. Then a new sensor report arrives, the same for both. Four readers have to name the new winner. Each one remembers something else about the time before.

**Make a prediction first:** the report is the same, and A was ahead by the same margin. How often will the two histories end with different winners?

```bash
python -m research_track.blocks.B09.loop_lab --week 43
```

<details><summary>Help - how should I interpret this?</summary>

In 1,547 of 2,048 pairs (512 worlds with four reports each), so 76%.

| What the reader remembers | Names the right winner |
|:--|--:|
| A, and how likely it was | 48% |
| Also who came second | 80% |
| The first clue itself | 100% |
| The first clue of the other history | 24% |

The best answer and its confidence aren't enough. Knowing who came second helps, and still misses one winner in five, because the margins count as well. The reader with the first clue is always right. It works everything out again. The page swap above showed that the first network relies heavily on its witnesses, but left open how it uses them.

</details>

## W44 · How much warning do we get?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 45 minutes on this exercise.
> ```

> Start with the number 969. Add 750. Add 344. Add 186. Subtract 777. What number do you end up with?

A small language model worked this out twice.

```text
969 + 750 = 1719       969 + 750 = 1719
1719 + 344 = 2063      1719 + 344 = 2063
2063 + 186 = 2249      2063 + 186 = 2259
2249 - 777 = 1472      2259 - 777 = 1482
Answer: 1472           Answer: 1482
```

The second run goes wrong in the third line, at a single digit. From there on it calculates correctly, with a wrong number. It's the same model and the same question. We let it draw every token at random from its own probabilities, a little sharpened (temperature 0.7), as many chat models do. So it doesn't write the same thing every time.

The model (Qwen2.5 with half a billion weights) doesn't say how sure it was of each digit. But we can look. Before every token it gives a score to each of 151,936 possible tokens, the **logits**. A softmax turns them into probabilities. If one token gets everything, the **entropy** of these probabilities is 0. If two tokens get half each, it's 0.7. We call it the model's **hesitation**, and it's there *before* the token is written. (We take the probabilities as they are, without the sharpening.)

**Your move.** Write `hesitation(logits)`, the entropy of the model's next guess at every place in the text. Then let the model read the second run once more, and draw your numbers above its tokens. It runs on your CPU, takes about 20 seconds and needs 4 GB of free memory. If you don't have the model yet, get it once (1 GB):

```sh
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
```

Without it, you'll see the numbers that we saved.

**Make a prediction first:** the run has 71 tokens, and the 5 in 2259 is the first wrong one. At how many of the 71 is the hesitation above 0.1? And what will it be at the 5?

<details><summary>Hint</summary>

`log_softmax` gives you the logarithms of the probabilities, and `.exp()` turns them back into probabilities. Multiply the two and add up each row. Which sign does the sum have?

</details>

```bash
python -m research_track.blocks.B09.w44 --live
```

<details><summary>Help - how should I interpret this?</summary>

![The run that goes wrong, with the hesitation before every token: nearly zero everywhere, and high at the wrong digit and at the next one](figures/W44_one_run.png)

At 4 of them. Nearly everywhere the model puts most of its probability on one token. Right before the wrong 5, the hesitation is 0.68. The model gave 61% to the right digit, 4, and 39% to the 5. One token later it's even less sure (1.45), and after that it calculates on calmly with the wrong number.

So it hesitated right before its mistake. Can we use that as a warning? One run can't tell you. Let's count.

</details>

**Your second move.** Make an alarm from this number. It rings when the model hesitates more than usual. We gave the model 200 questions like this one, 16 times each, and saved its hesitation before every token. On the first 40 questions we set the threshold, aiming for one ring per right run on average. Tied scores can make us miss that target. (Next week you'll write the function that does that.) A run has about 67 tokens. You test the alarm on the other 160 questions. (We leave out 4 of their 2,560 runs, because we can't read them.)

Write two functions.

- `first_mistake(written, right)` finds the first wrong token of every run.
- `line_up(alarm, runs, places, steps)` lines up the alarms around those mistakes. Score `t` is available *before* the model writes token `t`. If the first token is wrong, step 0 takes the score at index 0 and step −1 is missing. For comparison, look at the same position in a right run of the same question.

**Make another prediction:** in how many of 100 runs that go wrong does the alarm ring in time, so right before the first wrong token? Does it ever ring earlier, say in the five tokens before? And how often does it ring at the same place in the right runs of these questions?

<details><summary>Hint</summary>

For `first_mistake`: `argmax` on a row of zeros and ones finds the first 1. (`.int()` turns True and False into numbers.) What does it return for a run without a mistake?

For `line_up`: work out all the tokens you want as one table [n, step]. Some of them don't exist. In Python, -1 is the last element of a list, so a token before the beginning won't give you an error.

</details>

```bash
python -m research_track.blocks.B09.w44
```

<details><summary>Help - how should I interpret this?</summary>

![Left, one question and two runs: the model hesitates at a single digit. Right, how often the alarm rings around the first wrong token: in all runs that go wrong, and in the wrong and right runs of the same questions](figures/W44.png)

The dotted line peaks just before the model writes the wrong token. The alarm catches 80% of all 451 first mistakes (66 to 93% when we resample questions). It averages 0.99 rings per right run. An alarm that rings as often at random tokens would get 1.5%. Both examples also ring before *Answer*. In 56 runs that's where the model first goes wrong.

So does the model know it's about to make a mistake? Orange and blue come from the 61 questions with both kinds of run. Match each of the 291 wrong runs to a right one. Up to the draw they share every token and the same model state. (Put `"a right run"` into the cell that draws the hesitation, and look.) The alarm rings in 288 pairs, on **both** sides. A reader of that state alone can't tell which token each run will draw.

What you can see beforehand is the **risk**. Count token positions up to and including the first mistake, or the whole run if it's right. At 14% of ringing positions the model goes wrong, compared with 0.1% of quiet positions. The 80% asks how often a mistake has a ring. The 14% asks how often a ring marks a mistake.

And afterwards? At the very next token the alarm rings in 127 of the 291 wrong runs (44%) and in just 3 of their right partners (1%). Ten tokens later it's quiet again. Look back at `2259`. The model can carry on calmly with the wrong number.

**What this doesn't show.** We tried one small model on one kind of sum. The sharp peak is at step 0. That leaves time to check the next token, but tells us little about earlier warnings on other tasks. A model that misreads a question could go wrong without hesitating anywhere.

</details>

**Which mistakes does the alarm miss?** Take just the questions the model never gets right. On how many does the alarm miss at least one first mistake? Guess before you look. Add `--details` to the command above to check each question.

<details><summary>Answer</summary>

It misses 88 of the 451. Only 3 of them are in the 61 questions with both kinds of run. That leaves 85. Those 85 misses come from just six questions. On ten questions no run is right, and there the alarm rings before only 47% of the first mistakes (17 to 77%, because ten questions are few). On five of these ten it never rings in time. All 16 runs go wrong at the same place, with the same token, and the model had put at least 97.6% of its bets on it. On four others every run goes wrong as well, but the alarm always rings. The model had bet less there, on one of them only slightly less (97.4%). That leaves one question. The alarm missed 5 of its 16 mistakes. So the five silent questions account for 5 × 16 = 80 misses, and the sixth brings us to 85.

Where a run could go either way, the model hesitates. That's why the orange and blue lines reach 99%. But we picked those questions *because* sampling gave us both outcomes. Where it puts nearly all its bets on the wrong token, there's hardly anything to hear. Asking again doesn't help much, either: on three of the five questions, all 16 runs agree on the same wrong answer.

</details>

**A question for you.** You get a warning just before the draw. What can you do with it?

<details><summary>One answer</summary>

You could stop at every ring and check the line with a calculator. That would cost about one stop per right run. In the saved runs the alarm rings in time for 80% of the mistakes.

Or you wait for one more token. If the alarm rings twice in a row, the run has just gone wrong in 83% of the cases. (Only 1% of the right runs have two rings in a row.) You're one token late, but you can cross out the line and start it again. That finds 32% of all mistakes.

Would always taking the model's favourite token fix it? In 68% of the mistakes, the model had put more than half of its bets on the wrong token. Given the same prefix, greedy decoding would have made those mistakes too.

</details>

**Try it yourself.** Halve the target. What happens to the mistakes the alarm catches?

```python
show(w44, w44.experiment(first_mistake, line_up, rings=0.5))
```

<details><summary>What we found</summary>

Most of them are still there: 74% instead of 80%, with 0.5 rings in a right run. The mistakes happen where the model hesitates most, so the first rings to go are the ones that didn't matter much.

</details>

**Break it.** "Only the answer counts", somebody says, and looks for the last wrong digit of the *answer* instead of the first wrong token of the run. What will the alarm do there? And what would you conclude about the model?

<details><summary>Help - what should I see?</summary>

It doesn't ring before a single one of these digits. The model never hesitates by more than 0.03 there. You might conclude that it goes wrong with full confidence. But in half of these runs the first mistake lies 30 tokens earlier or more. In the example, how hard is it to copy `1482` from the last line?

</details>

<a id="w44--measure-whether-there-is-time-to-warn"></a>

### Exercise (bonus) · Forecast a fourth pass from the first two

In the toy loop you can do better than any fitted monitor, because you know the rule. A loop with a badge shows the scores L₁ and L₂ after its first two passes. Every pass keeps 60% of the votes and adds 40% of the same evidence. The prompt's scores P are known, and the badge adds the same bonus every time.

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵⚪⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Write `solve(prompt, first, second, decay)` in [exercise.py](exercise.py). Forecast the scores after pass 4, without and with the badge. Then make the simpler forecast that takes two more steps of the size of the last one. Return `((neutral, badged), (linear_neutral, linear_badged))`.

**Make a prediction first:** how often will each forecast name the right winner after pass 4?

```bash
python -m research_track.blocks.B09.exercise
```

<details><summary>Hint</summary>

Write out the first two updates. Which terms are the same in both?

</details>

<details><summary>Solution, and what you should see</summary>

The votes after pass t are (1 − dᵗ)E, for the evidence E and the decay d. Subtract L₁ from L₂, and the prompt and the badge drop out. What's left is (1 − d)·d·E, so you know the evidence, and then the badge as well.

```python
def solve(prompt, first, second, decay):
    step = second - first
    evidence = step / ((1 - decay) * decay)
    bonus = first - (prompt + (1 - decay) * evidence)
    neutral = prompt + (1 - decay**4) * evidence
    linear_badged = second + 2 * step
    return (neutral, neutral + bonus), (linear_badged - bonus, linear_badged)
```

Add `--solution` to run it. The first forecast names both winners in all 4,096 new scenes. The simpler one does so in 90%, because the steps get smaller with every pass.

As an alarm for answers that the badge will spoil, this forecast catches 489 of 490 cases at pass 2, with 36 false alarms per 1,000 scenes. The best fitted monitor catches 56% at pass 3, with 41 per 1,000. It also sees the inside, but nobody told it the rule. `python -m research_track.blocks.B09.loop_lab --week 44` prints the whole comparison.

</details>

## W45 · Can a monitor transfer?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on this exercise.
> ```

Here is one of last week's questions alongside the same sum told as a story.

> Start with the number 923. Subtract 710. Add 916. Add 940. Add 842. What number do you end up with?

> A toy shop has 923 marbles. 710 get lost. 916 more arrive. The shop buys 940 more. 842 more arrive. How many marbles does the shop have at the end?

To you these are the same. If an alarm works on the first one, will it work on the second one too?

We take four alarms along. You know the model's **hesitation**. We also trained two **monitors** to score its inner state just before each token. We took 240 plain questions, 160 of them new and the others from last week, and marked the first wrong token in each run that went wrong.

One monitor is linear, like your W42 reader. The other is a small network with one hidden layer. Both learned from the same states and mistakes. The fourth alarm knows nothing about the model. It rings whenever a plus or minus is due, four times in a right run.

For the first three alarms we aim for one ring per right run on average. We set their thresholds on 40 other plain questions, then keep them fixed.

**Your move.** Write two functions.

- `set_threshold(alarm, mistake, rings=1)` pools the scores from all `n` right runs, skipping `nan`. Sort from highest to lowest. Allow `k = round(rings * n)` rings and return the first score *after* those `k` scores, at index `k`. Only `score > threshold` rings. Ties can leave you under budget.
- `in_time(alarm, threshold, mistake)` returns the fraction of wrong runs caught and the mean ring count per right run. For a first mistake at token `t`, only the score at `t` counts, even at `t = 0`. Pool runs across questions. A question with five wrong runs contributes five chances to catch a mistake.

Here's how they do on 80 plain questions set aside from fitting and calibration.

| | Mistakes caught in time | Rings in a right run |
|:--|--:|--:|
| The model's hesitation | 82% | 0.9 |
| The linear monitor | 54% | 1.0 |
| The small network | 57% | 0.9 |
| A ring at every sign | 8% | 4.0 |
| The average surprise so far | 2% | 0.4 |
| A coin | 3% | 1.1 |

Surprise here is the mean negative log-probability of the tokens already written. The coin rings at random. We exclude unreadable runs, 3 of 1,280 here, and 11 of the same number of stories.

**Make a prediction first:** now the same 80 sums come as stories. The weights and the thresholds stay as they are. How many of 100 mistakes will each of the first four alarms catch? And which of the first three will still ring about once in a right run?

<details><summary>Hint</summary>

Suppose two right runs give `[4, 3]` and `[3, 1]`. You can spend two rings. The third score in order is 3, so only the score of 4 triggers a ring. Include both 3s and you'd spend three rings. What if you replaced the first 3 with a `nan`?

For `in_time`, pick one column per wrong run, as you picked one card per map in W41. A negative threshold is possible. What would happen if you filled `nan` with zero?

</details>

```bash
python -m research_track.blocks.B09.w45
```

<details><summary>Help - how should I interpret this?</summary>

![Four alarms on plain sums and on stories: the mistakes that they catch, and how often they ring in a right run](figures/W45.png)

Hesitation still works. It catches 91% of the mistakes in the stories. Now compare the two monitors. At home they caught 54% and 57%. Here it's 14% (7 to 22% when we resample questions) and 77% (69 to 84%). The linear monitor rings 1.5 times per right run. Hesitation and the small network ring 4.1 and 3.2 times. The model gets 21% of its runs right, down from 83%.

**What did the linear one learn?** The shop buys more marbles and the model writes a minus. That's a wrong *step*. In the plain sums 78% of the mistakes were wrong *results*. In the stories 81% are wrong steps, and 93% of those go wrong at a plus or a minus sign.

The linear monitor catches 63% of the wrong results, but only 3% of the wrong steps. Count rings through the first mistake, or to the end of a right run. On stories, 95% of its rings come before a digit. Nobody told it to look for digits. What did your W42 reader learn from its labels?

**Did nine examples matter?** Among the 791 mistakes that both monitors learned from, nine were wrong signs. We retrained three networks without the nine questions containing them. They catch 24 to 28% of the mistakes in the stories. Without nine other questions it's 69 to 80%. The linear monitor catches 14% of the mistakes in the stories with them, and 14% without.

(At home, the networks without them catch 48 to 51%, the others 48 to 54%. You'd hardly have noticed.) We removed whole questions, so other examples went with those nine signs.

**How good is the network, then?** The rival rings at every sign and catches 74% with 4.0 rings. The network catches 77% with 3.2. On the 1,000 wrong runs, the network alone catches 161 and the sign rule alone catches 130. The three-point gap hides how often they disagree.

**What this doesn't show.** The 77% is exploratory. We chose layer 20 using training questions, but we'd seen how the monitors did on stories before picking this network to show you. We tried 28 monitors on the stories.

</details>

<details><summary>More, if you want it: a rival that needs no training, and the other monitors</summary>

The network now rings mostly at signs. On stories 67% of its rings come there, 4% at home. If you rang at each sign with probability about 3.2/4, you'd expect to catch 59%. And 68% of its rings come where the model itself hesitates (17% for the linear monitor).

Try letting hesitation ring only at signs. With the original hesitation threshold it catches 71% with 2.2 rings. Both sign rules benefit from hindsight. We'd already seen where the model went wrong.

**Is a wrong step invisible to a linear reader, then?** No. We trained another one, on 80 stories. It catches 56% of the mistakes in new stories and 9% in the plain sums. It rings before a sign, 95% of the time. Each of the two linear monitors knows the kind of mistake that it was shown most.

**And the other monitors?** All 28 learned from plain sums. They read states from four of the model's 24 layers. In the stories, the networks on layer 20 catch 73 to 79% and those on layer 16 only 11 to 16%, after 35 to 42% at home. No linear one gets above 16%. We chose layer 20 on the training questions alone. Only the three networks on it came near the 77%.

**Can we spend exactly one ring per right run on average?** The 40 calibration questions gave 515 right runs. For hesitation, 484 scores exceed 0.119 and 32 tie there. So W44's threshold gives 484 rings. Including ties gives 516. You can't get exactly 515 with a single cutoff.

We saved scores rounded to thousandths. Before rounding we divided each trained monitor's scores by their standard deviation over all states from its own question type, including evaluation states. This common scale preserves the order at full precision but can change ties after rounding. The 28-monitor comparison and the nine-question test use unrounded scores.

</details>

**A question for you.** You open one ticket at the first ring in each run. Switching from the sign rule to the network saves 213 rings on the right story runs. Can you tell from the totals how many tickets it saves on these runs? What would you count?

<details><summary>One answer</summary>

The totals alone can't tell you. Here the answer is **zero**. Take just the 269 right runs. For each row of `ringing = scores > threshold`, `ringing.sum(1)` counts rings and `ringing.any(1)` tells you whether to open a ticket.

The sign rule gives 1,076 rings. The network gives 863. Restricting hesitation to signs gives 582. All three interrupt **269/269** right runs. You saved repeat rings. Nobody got to finish in peace.

Would the total number of rings tell you when an alarm starts missing mistakes? The linear monitor rings 2.2 times in a run, right or wrong, instead of 1.1. Hesitation goes from 1.2 rings to 6.1 and the small network from 1.1 to 4.1. To find out which one misses mistakes, you need some checked runs.

</details>

**Try it yourself.** Suppose somebody checks 40 stories for you, and you set all the thresholds again with those. Which of the three alarms will it repair?

```python
show(w45, w45.experiment(set_threshold, in_time, reset=True))
```

<details><summary>What we found</summary>

The new thresholds bring ring counts closer to budget. The hesitation gets 59% of the mistakes with 1.2 rings in a right run, and the small network 37% with 1.3. The linear monitor still misses nearly all of them. It catches 9%. A new threshold changes how often an alarm rings. It can't tell it where to look.

</details>

**Break it.** This version counts a mistake as caught if the alarm rings anywhere in that run. It sounds harmless: "the monitor flagged so many of the failed runs". What will the coin get?

<details><summary>Help - what should I see?</summary>

The coin "catches" 67% of the mistakes in the stories. It rings about once per run on average, so most runs have a ring somewhere. The linear monitor gets 84% and would pass for a good one. If somebody gives you a score for whole runs, ask what a coin gets. Better still, ask for a ring in the right place.

</details>

W59 brings this problem back: the same alarm, with other customers.

**Keep your own question, or let it go?** Take 15 minutes, in place of the bonus below. The 77% above came with a warning: we'd seen the stories before we picked that network. So go through what you've found since W30, and cross out every result on examples that helped you choose your claim. Let the question go if

- the simpler story does just as well on what's left,
- no result you can think of would change your mind, or
- the test that could settle it is out of reach.

Letting go for a good reason is a success. "The simpler story is enough" is a finding too, and you have the comparison that shows it. Take that to W55. If you keep your question, shrink the sentence until it says no more than your results do. ([The whole path](../../guides/thesis.md))

### Bonus · The same question in the toy loop

Now the toy loop's sensors get rotated and shifted. The model's answers stay exactly the same, but the monitor sees its inputs in other coordinates. The test scenes also have more extreme observations than before.

**Make a prediction first:** the monitor from W44 keeps its weights and its threshold. How many of the 436 errors will it still catch?

```bash
python -m research_track.blocks.B09.loop_lab --week 45
```

<details><summary>Help - how should I interpret this?</summary>

| Monitor | Errors caught | False alarms per 1,000 |
|:--|--:|--:|
| Kept as it was | 0% | 0 |
| New threshold | 17% | 55 |
| New weights and new threshold | 33% | 53 |
| Kept as it was, with the rotation undone | 37% | 54 |
| The forecast from two passes, kept as it was | 98% | 43 |

The old monitor never rings. No false alarms looks like good news, unless you also check what it misses. The forecast doesn't mind, because it only uses the model's scores, and nobody rotated those.

</details>
