# Does the unreported alternative survive?

A model gives you one answer. On the way there it held other things: half-finished results, a second-best option, perhaps a sign that this one will go wrong. It doesn't report them. In these five weeks you look for them, first inside small networks that you train yourself, then inside a language model that does sums.

One rule holds for the whole block. **A reader that finds something in a state shows that it's there. Only changing it, and seeing the answer change, shows that it's used.**

| Week | What you'll do |
|:--|:--|
| W41 | Run one transformer block in a loop, then change a single card and see which others notice |
| W42 | Read the loop between its passes. Is the answer in there before the loop says it? |
| W43 | Hand a network the notes from a story it never read, and see which story it follows |
| W44 | Measure where a language model hesitates, then line an alarm up with its mistakes |
| W45 | Take the same alarms to questions that sound different, and count again |

You need attention and residual streams from [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md). [Linear probes](../../../chapter1_transformer_interp/instructions/pages/11_[1.3.1]_Linear_Probes.md) help for W42 and W45, and [activation patching](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md) for W43, but neither is required.

Work in the [exercises notebook](Unreported-Alternatives_exercises.ipynb) and compare with the [solutions notebook](Unreported-Alternatives_solutions.ipynb). Everything runs on a CPU. The networks of the first three weeks are so small that they train in about 40 seconds each, on one thread of a busy laptop. The notebooks train one of each kind, and a whole notebook computes for five to six minutes. The numbers in this guide come from more networks. Each week gives the command that trains them all, in 5 to 20 minutes. Add `--saved` to see our result at once.

For W44 and W45 we saved what a language model wrote, 6,400 runs in all, and how sure it was of every token. ([collect_sums.py](collect_sums.py) made these files, on a CPU too.) Only the first cell of W44 runs the model itself.

At the end of each week, this guide has an optional bonus that isn't in the notebooks: the same question in a toy loop with three doors, where every number follows from a formula. It needs only NumPy and runs in a second. The [monitoring guide](../../guides/monitoring.md) uses it too.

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

That's a **looped** transformer: one block, used several times with the same weights. Each time is a **pass**. ([Some large language models](https://arxiv.org/abs/2502.05171) are built this way.) Ours is tiny. It sees a map of 32 shuffled cards that form four trails of eight. For every card, it has to name the end of its trail. In training it always gets three passes, and only the answer after the third one counts.

Then we change two things. We give it trails of 16 cards, twice as long as any in training. (So these maps have 64 cards, still in four trails.) And we stop it after one or two passes, or let it run on. For comparison we also train a network with three separate blocks, one for each pass.

**Your move.** Write `think(block, start, passes, reset=False)`. That's the loop. Return a list with the start and the state after every pass. With `reset=True`, every pass begins from the start again. That's the control: the same amount of work, with nothing carried over.

One average over all cards would hide what we're after. So we score each distance on its own: cards that are 0, 1, 2, ... steps from the end of their trail. What would you score without following any arrow? Every map has four cards that point to themselves. Name one of them for every card, and you're right 25% of the time. That's the score to beat.

**Make a prediction first:** after one pass, the loop is right for cards up to 2 steps from their end and for no others. How many steps will it manage after pass 3, the last one that it knows from training? And how many after a fourth pass, which it never had?

<details><summary>Hint</summary>

The first pass works on `start`. What does the second pass work on, with and without `reset`?

</details>

```bash
python -m research_track.blocks.B09.w41
```

<details><summary>Help - how should I interpret this?</summary>

![How far the loop gets with each pass, and the fourth pass for every seed](figures/W41.png)

Pass 2 gets to 4 steps and pass 3 to 8. With every pass, the loop gets twice as far. The fourth pass, which nobody trained, goes all the way to the end of trails twice as long as any in training. For cards 15 steps away it's right 98% of the time, and 90% for all cards from 9 to 15 steps (87 to 92% in eight networks). It isn't as clean as the first three passes, though. At 10 steps it drops to 79%. So if you only count a distance as reached when at least 80% are right, there and at every shorter distance, the fourth pass gets to 9 steps, not to 15.

We didn't leave the network much choice. Trails of eight need up to seven steps, and we allowed three passes. At one step per pass, training would have failed. But we never asked for a useful fourth pass.

**Does it have to be a loop?** The orange lines on the right are the networks with three separate blocks. In training they do as well as the loop: after pass 3 they reach the same 8 steps. But what should come after the third block? Repeat it, and the fourth pass gets at most 13% of the far cards right in any network. Start again with the first, and it's at most 3%. Even a complete second round of all three blocks brings only 5% of them home, and 10% if the three blocks together have as many weights as our one. The loop has learned "do that again", and that works once more than it was trained to.

With `reset`, so if it forgets after every pass, the loop never gets past 2 steps. It couldn't: every pass repeats the first. That's a test of your code, not a discovery.

</details>

**Your second move.** How does the loop get twice as far with every pass? Change a single card, and see who notices.

Stop the loop after pass 1. In every map, pick one card and give it its state from a **twin** map, where its arrow leads into another trail. The other 63 cards keep the states they have. Then let the loop run on. Write `who_notices(block, read, state, twin, card, passes)`. It returns which cards give another answer than they would have without the change, right after it and after every further pass.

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

Here's how that comes about. In pass 1, every card looked at the card that its arrow points to, and copied the arrow it found there. So now every arrow is 2 steps long. In pass 2, one card looks at the changed one: the card 2 steps behind. It copies the new arrow. In pass 3 there are two cards with a wrong turn, and each is copied by one more card. The number of cards that notice doubles for the same reason as the reach. All cards copy at the same time, and what they copy has just been doubled itself. One rule does all the work: *copy the arrow of the card you point to*. Computer scientists call this pointer jumping.

And in the fourth pass, the one that nobody trained, eight cards notice (and about one other in two maps, because that pass makes mistakes).

**What this doesn't show.** This is a tiny network on a puzzle that rewards doubling. It tells you what a loop can learn, not what a large looped language model does with its passes.

</details>

**A question for you.** Beyond its reach, the loop is right 0% of the time. A guess would get 25%. What does that tell you about its wrong answers?

<details><summary>One answer</summary>

It isn't guessing. To be wrong every single time, you need a reason. W42 looks at what it says instead.

</details>

**Try it yourself.** Look at the fourth pass again. On average over our eight networks, cards 13 to 15 steps away are right 98% of the time, but cards 9 to 12 steps away only 79 to 87%. The farther cards do better! Look at whom they copy from. A card 14 steps away copies from a card 6 steps away, which arrived in pass 3, just now. A card 10 steps away copies from a card 2 steps away. That one arrived in pass 1, and has been through two more passes since. Does a finished card go stale?

Test it. Before the fourth pass, put every finished card back into the state in which it arrived. `as_on_arrival` does that for you. What do you expect for cards 9 to 12?

```python
loop, cards = w41.trained(), w41.test_cards()
states = think(loop.blocks[0], loop.start(cards), 3)
fourth = loop.blocks[0](w41.as_on_arrival(states, cards))
w41.by_steps(w41.names(loop, fourth), cards.end, cards.steps)
```

<details><summary>What we found</summary>

Cards 9 to 12 jump to 99 to 100% (eight networks). Put back only the one card that each of them copies from, and you get the same. So yes, a finished card goes stale, and whoever copies from it gets a worse copy. In training nothing came after the third pass, so the network never learned to leave a finished card alone. That's probably also why the rows for 5 and 6 passes fade.

Putting them all back isn't free, though. Cards 13 to 15 drop from 98% to 95%. They copy from cards that arrived only in the last pass, so for them nothing got fresher. What harms them, we don't know.

There's a cure. Draw the number of passes at random for every training step, `train(think, passes=[3, 4, 5, 6])`. Then six passes leave the cards up to 8 steps at 100%, and the others at 88 to 96% (three networks). And now it pays to go on. On trails of 32 cards, the cards more than 16 steps from their end are right 38% of the time after five passes and 68% after eight, because the finished cards wait for the late ones. The usual loop falls from 44% to 31%. (These maps have only two ends. The cured loop names the wrong one for 24% of these cards after eight passes, so it isn't just guessing.)

</details>

**Break it.** This version trains a single pass, on maps with one trail of eight cards instead of four. One pass got 2 steps far. How far will this network get?

<details><summary>Help - what should I see?</summary>

All the way. It's right 94 to 99% of the time at every distance up to 7, after one pass. Did it learn to follow seven arrows at once? No. With a single trail there's a single card that points to itself, so there's only one possible answer, and one look finds it. The guess that got 25% before now gets 100%. Four trails take that shortcut away.

</details>

### Bonus · The same question in the toy loop

Three doors, a badge that points to door B, and a sensor. On each pass the loop keeps 60% of its previous votes and adds 40% of the same sensor evidence. The answer adds the prompt, the votes and the badge bonus. With `reset`, each pass gets a zero vector in place of the previous votes.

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

W41's loop needs four passes for a card that is far from the end of its trail. Did it know the end before it said so? A usual way to find out is to fit a **reader**, a linear map from the network's state to the answer. (Papers call it a **linear probe**.) If a reader finds the end after two passes, then the end is in the state after two passes, whether the loop names it or not.

We fitted a reader for the end after every pass, on all cards of 256 maps with trails of 16. Then we tested it on 256 new maps.

| Passes | 0 | 1 | 2 | 3 | 4 |
|:--|--:|--:|--:|--:|--:|
| The reader finds the end | 11% | 16% | 28% | 52% | 84% |

It looks as if the answer slowly takes shape: a hint of it after one pass, half of it after three. Let's see whether that's true for any single card.

**Your move.** Write `fit_reader(states, labels)`. It fits a reader for the names in `labels` and returns it as a function. We use yours for the table above, split by distance.

**Make a prediction first:** take only the cards that are 9 to 15 steps from their end. After pass 3 the loop still names a wrong card for all of them. How often does a reader find their end after pass 1, 2 and 3? Write down three numbers.

<details><summary>Hint</summary>

Turn the labels into a matrix with a 1 in the column of the right name. Ridge regression solves (XᵀX + λI) W = XᵀY, and the best name for a state is the highest column of its scores.

</details>

```bash
python -m research_track.blocks.B09.w42
```

<details><summary>Help - how should I interpret this?</summary>

![Left, a smooth curve for all cards together. Right, the same reader split by distance: each group jumps from zero at its own pass](figures/W42.png)

Zero, zero and zero. For these cards the reader finds nothing until the pass in which the loop itself arrives. (Fit a reader on far cards alone and it gets 2%, a blind guess among 64 names.)

The smooth curve on the left is made of steps. With every pass another group of cards arrives, and the groups behind it stay at zero. The average climbs because *more cards are finished*, not because any card is half finished. Change the mix of near and far cards and you get another curve from the same network. So before you say "the model gradually works out the answer", look at the cases one by one, or at least one kind at a time.

**Could the end be in there, and our reader just misses it?** Then the state should notice when the end moves. So move it: exchange the last six cards of two trails. The first card of the trail now has another end, and everything up to 9 steps ahead of it is as before. Its state moves by 0.3%, 0.6% and 1.1% of the distance between two such cards after pass 1, 2 and 3, and by 72% after pass 4. So the reader doesn't find the end, and moving the end hardly changes the state. That's as close as we can get to "it isn't there yet".

**So what do these cards say in the meantime?** They name a card on their way. And the loop doesn't tell you that it isn't done: it's 100% sure of these wrong answers after passes 2 and 3.

</details>

**Your second move.** After pass 2, a far card names the card 4 steps ahead, in nearly every case. So fit a reader on the states after pass 2 with *that* card's name as the label. It will be right on nearly all new cards. Then leave it as it is, and use the same reader after the other passes. Write `one_reader(before, labels, after, path)`. It fits on one group of cards and reports, for another group, how many steps ahead lies the card that the reader names.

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

**What this doesn't show.** A linear reader that finds nothing doesn't prove that nothing is there. Here we could move the end and leave the rest alone, because we made the puzzle. In a language model you rarely can.

</details>

**A question for you.** The loop doesn't show that it isn't done. Could somebody who sees its state raise an alarm?

<details><summary>We tried</summary>

We trained a small network on 25,600 states to tell "this answer will change in a later pass" from "this one is final". We set its threshold on other maps, so that it rings for 5% of the final answers. On new maps, after pass 2, it catches 24% of the answers that will change, with 5% false alarms. An alarm that rings at random would catch 5% too.

The simplest rule does better, in its way: ring whenever the answer has changed in the last pass. It catches 100% of them, but it also rings for 40% of the final answers. It has to. After pass 2 the loop is done with cards 0 to 4 steps from their end, and two of these five groups got there just now. You learn that a card is done one pass after it's done.

</details>

**Try it yourself.** Fit the same reader for the card *one* step ahead. Will it climb like the other one?

```python
show(w42.SECOND, w42.one_reader_study(one_reader, seeds=[0], label=1))
```

<details><summary>What we found</summary>

It stays where it is. After pass 0 to 4 it names the next card 99%, 100%, 99%, 95% and 81% of the time. So each state holds two arrows, the one on the card and the one the loop has got to. One reader stands still, the other moves, and both were fitted on the same states.

</details>

**Break it.** This version saves you some data. It takes four maps, fits a reader for the end on their far cards, and tests it on the same cards. What will it find, and after which pass?

<details><summary>Help - what should I see?</summary>

It finds the end for 95% of the far cards at the start, before the first pass. At that point a state is only a card's own name and arrow, so the end can't be in there. The reader has 64 inputs and 112 cards, and it simply learned those cards. On new maps it gets 2%.

Always run a reader where the answer can't be. If it finds the answer there too, you've found a leak, not an ability.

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

Somebody ate the cake. It was Anna, Ben or Clara, and eight witnesses speak up one after the other:

> saw Ben · saw nothing · saw Anna · saw Anna · saw Clara · saw Anna · saw Ben · saw nothing · **who?**

We trained a small transformer on 256,000 stories like this one. A witness who names somebody is right three times in five, and the network has to put a probability on each suspect. Here it says **Anna 70%**, Ben 23%, Clara 7%. So Anna is its answer, and it also has a list on which Ben comes second. That list is no surprise. The training paid for good probabilities, and good probabilities for all three are a list.

The story goes on:

> · saw nothing · saw nothing · not Anna · **who?**

Anna has an alibi. The network now says **Ben 76%**. How did it get there? It could have looked at its list and crossed off Anna. Or it could have gone back to the eight witnesses and counted again without her. From the outside you can't tell, because both give you Ben.

Here is a way to find out. Take a **twin** of the story, in which everybody who saw Ben saw Clara, and the other way round:

> saw Clara · saw nothing · saw Anna · saw Anna · saw Ben · saw Anna · saw Clara · saw nothing · **who?**

Again the network says Anna, again with 70%. But on this list Clara comes second. Now let the network read the first story, and just before the alibi, hand it the list from the twin. The witnesses stay as they were. If it goes by its list, it will now say Clara. If it goes by the witnesses, it will still say Ben.

Where is that list? A transformer keeps one state per position and layer, and later positions can look at all of them. We call the states of the eight witnesses the **page**. After them come three more positions: the first *who?* and the two late witnesses. We call their states the **note**, because that's where the network can have written its list.

**Your move.** Write two functions.

- `make_twin(story, leader)` makes the twin: exchange the two suspects who aren't leading.
- `swap(own, twin, positions)` mixes two memories: the network's own states everywhere, except at `positions`, where it gets the states from the twin. (Papers call this **activation patching**.)

We train two networks. For the first, the page always stays in sight. For the second, the page vanishes after the first answer in half of the training batches, so that nothing after that can look at it. Then we test both on the same 1,000 stories, with the page in sight. All of them have three witnesses for the leader, two for the runner-up and one for the third suspect, and none of them (and no twin) came up in training. Both networks name the right runner-up in every story, and give him 76% on average.

**Make a prediction first:** give each network the note from the twin. How many of its 1,000 answers will change from Ben to Clara? And in how many stories will Ben lose at least a little of his probability? Two numbers for each network.

<details><summary>Hint</summary>

For `make_twin`: call the two rivals 1 and 2 when the leader is 0. Which simple sum turns 1 into 2 and 2 into 1? It has to work for the other two leaders as well.

For `swap`: go through the blocks one by one, copy the network's own states, and overwrite the chosen positions. Don't change `own` itself.

</details>

```bash
python -m research_track.blocks.B09.w43
```

<details><summary>Help - how should I interpret this?</summary>

| What we swap in | The page was always in sight | The page vanished in half of the training |
|:--|:--|:--|
| Nothing | 100% say Ben, who gets 76% | 100% say Ben, who gets 76% |
| The twin's note | 0% say Clara, Ben still gets 75% | 100% say Clara, Ben still gets 34% |
| The twin's page | 100% say Clara, Ben still gets 25% | 0% say Clara, Ben still gets 66% |

Look at the names first. Hand the first network the twin's note, and not one answer changes. In the second network nearly all of them do (4,999 of 5,000 in five networks), with the very same witnesses in front of it. So the first one works from its page and the second one from its note. A nice story, and it's wrong.

Look at the probabilities. Give the second network the twin's *page*. It still says Ben every time, but he falls from 76% to 66%. So the witnesses do have a say. And in the first network, the twin's note takes a little from Ben in every one of the 1,000 stories. (A control: we took the note from a story with the same witnesses in another order. That takes something from Ben in 49% of the stories and gives him something in the others, like a coin.)

**It works like a vote.** Hand over the note and the page together, and the odds move all the way from Ben's side to Clara's. The note alone moves them 2% of the way in the first network and 79% in the second. That's its share of the vote. The page alone moves them 98% and 21%. (We measure this on the logarithm of the odds, Ben against Clara. That's where evidence adds up.)

Is it news that the two shares come to 100%? Not with twins. A story with its twin's page is made of the same two parts as the twin with the story's note, so on average the shares have to add up. For a fair test we let one of Ben's two witnesses see nothing, and changed the note, the page, or both. The two parts came to 96 to 100% of the whole change, in all 30 networks. So the vote is a good description *on average*. It isn't a law: in 39% of the second network's stories the twin's two shares miss 100% by more than 5 points, and the worst one by 25 points.

Was the list in the note at all? A reader like yours from W42 finds the runner-up there in 100% of new stories, in both networks. But it finds him in the note of *untrained* networks too (100% in all five that we tried). It only shows that you can work him out from what's there. The swap shows how much it counts.

**So how often must the page vanish before the note wins the vote?** We trained five networks each for six kinds of training. In the third kind, for example, the page vanished in only about 30 of 1,000 batches.

![One dot for each of 30 networks: hardly any answer changes until the note has nearly half of the vote, and soon after that nearly all of them do](figures/W43.png)

Every dot is one network. The darker it is, the more often the page vanished. From left to right, the note's share of the vote grows bit by bit. Upwards is what you see from the outside: how many answers the twin's note changes. Hardly any do until the note has nearly half of the vote, and soon after that nearly all of them. It has to be like that, because a name only flips once the note outweighs the page. What looks like a sudden switch from the outside is a slow shift inside.

**What this doesn't show.** Small networks, a simple rule, and three suspects. And a swap tells you how much a place counts, not what exactly is written there.

</details>

**A question for you.** Suppose you can't swap anything. You can only hide the page after the first answer, and see whether a network still names Ben. The five networks with about 30 such batches do that in 97 to 100% of the stories. What would you conclude about them? And what does the figure say?

<details><summary>One answer</summary>

You'd conclude that they work from their note. They *can*. But with the page in sight, the note has 35 to 48% of the vote, less than half in all five, and the twin's note changes only 8 to 42% of their answers. Being able to do something isn't the same as doing it. To find out what a network does, leave both in place and change one.

</details>

**Try it yourself.** Turn it around. Leave the page in sight and hide the note from the second network, where the note has most of the vote. Will it fail? In the notebook, `details(w43, w43_result)` hides one place at a time. The command prints the same with `--details`.

<details><summary>What we found</summary>

It's still right 85% of the time (60 to 99% in five networks). A coin would get 50%. The page had a smaller vote all along, and now it's the only one. A part that you can remove without much harm may still be the part that decides.

</details>

**Break it.** This version starts the swap one position too early. The code runs, and you test the network whose page was always in sight. Work it out before you run it: what comes along with the note, and in how many stories does that change who's second?

<details><summary>Help - what should I see?</summary>

The last of the eight witnesses comes along. If that was one of Ben's two, the count now says Clara. That's two witnesses out of eight, so one story in four, and we got 27%. If you'd expected zero, you might write "the network relies on its note a little". A small effect that you can't explain is a good reason to check your positions.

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

The best answer and its confidence aren't enough. Knowing who came second helps, and still misses one winner in five, because the margins count as well. The reader with the first clue is always right, but it doesn't remember a belief at all. It works everything out again, like the first network above.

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

**Your move.** Write `hesitation(logits)`, the entropy of the model's next guess at every place in the text. Then let the model read the second run once more, and draw your numbers above its tokens. It runs on your CPU, takes about 20 seconds and needs 4 GB of free memory. If you don't have the model from W36, get it once (1 GB):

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

At 4 of them. Nearly everywhere the model knows what comes next. Right before the wrong 5 it doesn't: the hesitation is 0.68. The model gave 61% to the right digit, 4, and 39% to the 5. One token later it's even less sure (1.45), and after that it calculates on calmly with the wrong number.

So it hesitated right before its mistake. Can we use that as a warning? One run can't tell you. Let's count.

</details>

**Your second move.** Make an alarm from this number. It rings when the model hesitates more than usual. We gave the model 200 questions like this one, 16 times each, and saved its hesitation before every token. On the first 40 questions we set the threshold, so that the alarm rings once in a run without a mistake, on average. (Next week you'll write the function that does that.) A run has about 67 tokens. You test the alarm on the other 160 questions. (We leave out 4 of their 2,560 runs, because we can't read them.)

Write two functions.

- `first_mistake(written, right)` finds the first wrong token of every run.
- `line_up(alarm, runs, places, steps)` cuts out the alarm around that token, so that all the mistakes lie in one column. We use it twice: for the runs that go wrong, and for right runs *of the same questions*, at the same token.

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

The alarm rises exactly at the wrong token, just before it's written, and not earlier. It's a good alarm. It rings once in a right run, on average, and still 80% of all 451 first mistakes have a ring right before them (66 to 93% if you draw other questions). That's the dotted line. An alarm that rings as often at random tokens would get 1.5%. (Both runs in the printout also ring before *Answer*. The model could write another line there instead, and in 56 of the 451 runs that's the first mistake.)

So does the model know that it's about to make a mistake? That's a nice story, and the blue line kills it. Orange and blue come from the 61 questions that have wrong and right runs. The right runs ring at the same place, just as often. (Put `"a right run"` into your first cell and look.) It couldn't be otherwise. Up to that token both runs have written the same text, so the model was in the same state. Then it drew a token. One run got the right digit and the other one a wrong digit. No monitor can tell two such runs apart before the dice have fallen, whatever it reads.

What you can see beforehand is the **risk**. At a ring, 14% of the runs go wrong. At any other token it's 0.1%. The hesitation shows *where* the model can fall. It doesn't show *whether* it will.

And afterwards? In 44% of these wrong runs the alarm rings once more, at the very next token. (In the right runs it's 1%.) Ten tokens later it's quiet again. The model goes on with the wrong number as calmly as with a right one.

Why do these two lines reach 99%, when the alarm catches 80% of all mistakes? In these questions the model has to be unsure of that token, or it wouldn't have written two different ones. In ten other questions, no run is right. There the alarm rings before 47% of the first mistakes only (17 to 77%, because ten questions are few). In the rest the model is sure of something wrong, and you get no warning at all.

**What this doesn't show.** One small model and one kind of sum. Most of these mistakes happen at a single digit. A model that misunderstands a question may go wrong without hesitating anywhere. And hesitation is only about the *next* token, so this alarm can't ring earlier than it does. Something that reads the model's inner state might.

</details>

**A question for you.** There's one token of warning. Can you do anything with it?

<details><summary>One answer</summary>

Two things, if you accept a warning about a *place*, not about a run. You can stop at every ring and work out that one line with a calculator. That's about one stop per run, and it comes in time for 80% of the mistakes.

Or you wait for one more token. If the alarm rings twice in a row, the run has just gone wrong in 83% of the cases. (Only 1% of the right runs have two rings in a row.) You're one token late, but you can cross out the line and start it again. That finds 32% of all mistakes.

Always taking the model's favourite token instead of a random one helps less than you may think. In 68% of the mistakes, the model had put more than half of its bets on the wrong token.

</details>

**Try it yourself.** Would fewer rings do? Set the alarm so that it rings only half as often, with `w44.experiment(first_mistake, line_up, rings=0.5)`. What will happen to the mistakes that it catches?

<details><summary>What we found</summary>

Most of them are still there: 74% instead of 80%, with 0.5 rings in a right run. The mistakes happen where the model hesitates most, so the first rings to go are the ones that didn't matter much.

</details>

**Break it.** "Only the answer counts", somebody says, and looks for the last wrong digit of the *answer* instead of the first wrong token of the run. What will the alarm do there? And what would you conclude about the model?

<details><summary>Help - what should I see?</summary>

Nothing. It doesn't ring before a single one of these digits. The model never hesitates by more than 0.03 there. You'd conclude that the model goes wrong with full confidence. But in half of these runs the first mistake lies 30 tokens earlier or more, and that's where it hesitated. The answer is only a copy of the last line. If a model shows its work, how sure it is of the final answer tells you how sure it is of its copying.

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

Here is one of last week's questions, and the same sum told as a story:

> Start with the number 923. Subtract 710. Add 916. Add 940. Add 842. What number do you end up with?

> A toy shop has 923 marbles. 710 get lost. 916 more arrive. The shop buys 940 more. 842 more arrive. How many marbles does the shop have at the end?

To you these are the same. If an alarm works on the first one, will it work on the second one too?

We take four alarms along. You know the first one, the model's own **hesitation**. The next two are of the kind that people usually build: trained **monitors**. We took 240 plain questions, 160 of them new and the others from last week, and marked the first wrong token of every run. A monitor looks at the model's inner state before a token and gives it a score: how much does this look like the moment before a mistake? One of our monitors is linear, like your reader from W42. The other one is a small network with one hidden layer. Both learned from the same states and the same mistakes. The fourth alarm is a cheap rival that knows nothing about the model. It rings whenever a plus or a minus has to come next.

An alarm also needs a threshold, and a threshold needs a budget. Ours is one ring in a run without a mistake, on average. We set the thresholds on 40 other plain questions. After that, nothing changes any more. (The rival needs no threshold. It rings four times in a run, because every sum has four steps.)

**Your move.** Write two functions.

- `set_threshold(alarm, mistake, rings=1)` finds the threshold at which an alarm rings `rings` times in a right run, on average.
- `in_time(alarm, threshold, mistake)` returns two numbers: the share of the mistakes that have a ring right before the first wrong token, and how often the alarm rings in a right run.

On 80 plain questions that the monitors have never seen, the alarms do this:

| | Mistakes caught in time | Rings in a right run |
|:--|--:|--:|
| The model's hesitation | 82% | 0.9 |
| The linear monitor | 54% | 1.0 |
| The small network | 57% | 0.9 |
| A ring at every sign | 8% | 4.0 |
| The average surprise so far | 2% | 0.4 |
| A coin | 3% | 1.1 |

(The surprise is minus the average log-probability of everything the model has written so far. That's the simplest thing you can watch from outside. The coin rings at random. Again we leave out the few runs that we can't read: 3 of 1,280 here, and 11 of the same number of stories.)

**Make a prediction first:** now the same 80 sums come as stories. The weights and the thresholds stay as they are. How many of 100 mistakes will each of the first four alarms catch? And which of the first three will still ring about once in a right run?

<details><summary>Hint</summary>

For `set_threshold`: put all the values from all the right runs into one sorted list. If you have 200 right runs and want one ring in each, on average, how many values should lie above the threshold? Take out every nan first.

For `in_time`: the mistake sits in another column in every run. You've picked one card per map in W41. Pick one token per run in the same way.

</details>

```bash
python -m research_track.blocks.B09.w45
```

<details><summary>Help - how should I interpret this?</summary>

![Four alarms on plain sums and on stories: the mistakes that they catch, and how often they ring in a right run](figures/W45.png)

The hesitation still works. It catches 91% of the mistakes in the stories. But look at the two monitors. At home they caught 54% and 57%, so you'd have called them equally good. Here it's 14% (7 to 22% if you draw other questions) and 77% (69 to 84%). They learned from the same mistakes, and their scores at home didn't tell you which one would fail. Their rings don't tell you either. The linear monitor rings 1.5 times in a right run, still close to its budget. The two alarms that work ring 4.1 and 3.2 times. (These stories are much harder for the model. 21% of its runs are right, instead of 83%.)

**What did the linear one learn?** Look at the printed story. The shop buys more marbles, and the model writes a minus. That's a wrong *step*. In the plain sums 78% of the mistakes were wrong *results*, so a wrong digit. In the stories 81% are wrong steps, and 93% of those go wrong at a plus or a minus sign. The linear monitor still catches 63% of the wrong results, but only 3% of the wrong steps, because 95% of its rings come before a digit. Nobody told it to look for digits. We told it to look for mistakes, and at home most mistakes were digits. That's W42 again: a label tells you what you fitted a reader on, not what it reads.

**And how did the network get to know signs?** From nine examples. Among the 791 mistakes that both monitors learned from, nine were wrong signs. We took out the nine questions with these mistakes and trained three networks on the rest. They catch 24 to 28% of the mistakes in the stories. Without nine other questions it's 69 to 80%. So a handful of rare examples can decide what a monitor does somewhere else, and at home you'd hardly have noticed.

**How good is the network, then?** Now look at the rival. It rings at every sign, knows nothing about the model, and catches 74% with 4.0 rings. The network catches 77% with 3.2. So most of what looks like insight is that it now rings at signs: 67% of its rings come there, 4% at home.

**What this doesn't show.** One small model and one kind of sum. And it's no law that small networks transfer. We tried 28 monitors, and when we decided to show you this one, we had already seen how all of them do in the stories. So take its 77% as the best case.

</details>

<details><summary>More, if you want it: a rival that needs no training, and the other monitors</summary>

**Does the network do more than ring at signs?** Yes. With as many rings, at signs picked at random, you'd expect to catch 59%. And 68% of its rings come where the model itself hesitates (17% for the linear monitor). What exactly it looks at, we don't know. But you can do about as well without any training: let the *hesitation* ring only at signs, and it catches 71% with 2.2 rings. (In fairness, both rivals have the benefit of hindsight. We had already seen that the stories go wrong at signs.)

**Where else did the nine examples matter?** Nowhere that we looked. At home, the networks without them catch 48 to 51%, the others 48 to 54%. And the linear monitor catches 14% of the mistakes in the stories with them, and 14% without.

**Is a wrong step invisible to a linear reader, then?** No. We trained another one, on 80 stories. It catches 56% of the mistakes in new stories and 9% in the plain sums. It rings before a sign, 95% of the time. Each of the two linear monitors knows the kind of mistake that it was shown most.

**And the other monitors?** All 28 learned from plain sums. They read states from four of the model's 24 layers. In the stories, the networks on layer 20 catch 73 to 79% and those on layer 16 only 11 to 16%, after 35 to 42% at home. No linear one gets above 16%. We chose layer 20 on the training questions alone. Only the three networks on it came near the 77%.

</details>

**A question for you.** Suppose the linear monitor watches the model at work, and nobody tells you which answers are wrong. You only see how often it rings. Would you notice that it has gone blind?

<details><summary>One answer</summary>

You'd see that something has changed. It rings 2.2 times in a run, right or wrong, instead of 1.1. But you wouldn't see that it has stopped finding the mistakes. The hesitation goes from 1.2 rings to 6.1 and the small network from 1.1 to 4.1, and those two still work. The number of rings tells you that the budget no longer fits. It doesn't tell you what an alarm misses. For that you need a few new runs that somebody has checked. And if you split their mistakes by kind, you'll see what it misses.

</details>

**Try it yourself.** Suppose somebody checks 40 stories for you, and you set all the thresholds again with those. That's `w45.experiment(set_threshold, in_time, reset=True)`. Which of the three alarms will it repair?

<details><summary>What we found</summary>

It brings the rings back to the budget, and with fewer rings the two good ones catch less. The hesitation gets 59% of the mistakes with 1.2 rings in a right run, and the small network 37% with 1.3. The linear monitor still misses nearly all of them. It catches 9%. A new threshold tells an alarm how often to ring. It can't tell it where to look.

</details>

**Break it.** This version counts a mistake as caught if the alarm rings anywhere in that run. It sounds harmless: "the monitor flagged so many of the failed runs". What will the coin get?

<details><summary>Help - what should I see?</summary>

The coin "catches" 67% of the mistakes in the stories. It rings about once in every run, so most runs have a ring in them somewhere. The linear monitor gets 84% and would pass for a good one. If somebody gives you a score for whole runs, ask what a coin gets. Better still, ask for a ring in the right place.

</details>

W59 brings this problem back: the same alarm, with other customers.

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
