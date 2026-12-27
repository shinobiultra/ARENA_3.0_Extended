# Does the unreported alternative survive?

A model gives you one answer. On the way there it held other things: half-finished results, a second-best option, perhaps a sign that this one will go wrong. In these five weeks you look for them, first inside small networks that you train yourself, then inside a language model that does sums.

One rule holds for the whole block. **A reader that finds something in a state shows that it's there. Only changing it, and seeing the answer change, shows that it's used.**

| Week | What you'll do |
|:--|:--|
| W41 | Run one transformer block in a loop and measure how far each pass gets |
| W42 | Read the loop between its passes. Is the answer in there before the loop says it? |
| W43 | Hand a network the notes from a story it never read, and see which story it follows |
| W44 | Teach a monitor to spot sums that go wrong, and line up its alarms with the first mistake |
| W45 | Take the same monitor to sums that are worded differently |

You need attention and residual streams from [1.1](../../../chapter1_transformer_interp/instructions/pages/01_[1.1]_Transformer_from_Scratch.md). [Linear probes](../../../chapter1_transformer_interp/instructions/pages/11_[1.3.1]_Linear_Probes.md) help for W42 and W44, and [activation patching](../../../chapter1_transformer_interp/instructions/pages/21_[1.4.1]_Indirect_Object_Identification.md) for W43, but neither is required.

Work in the [exercises notebook](Unreported-Alternatives_exercises.ipynb) and compare with the [solutions notebook](Unreported-Alternatives_solutions.ipynb). Everything runs on a CPU. The networks of the first three weeks are so small that they train in about 40 seconds each, on one thread of a busy laptop. The notebooks train one or two of each. The figures come from more networks, and you can train them all with the command that each week gives.

At the end of each week, this guide has an optional bonus that isn't in the notebooks: the same question in a toy loop with three doors, where every number follows from a formula. It needs only NumPy and runs in a second. The [monitoring guide](../../guides/monitoring.md) uses it too.

## W41 · Can a model think in a loop?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.
> ```

Here are eight cards. Each has a name and an arrow to another card.

> sea → owl · jam → fig · owl → owl · cat → sea · fig → jay · ant → cat · jay → kit · kit → kit

Start at *ant* and follow the arrows: *cat*, *sea*, *owl*. The arrow of *owl* goes to itself, so that's the end of the trail. You took three steps, one after the other. A transformer block can look at all the cards, but it looks only once. What if you run the same block again, on its own output?

That's a **looped** transformer: one block, used several times with the same weights. Each time is a **pass**. ([Some large language models](https://arxiv.org/abs/2502.05171) are built this way.) Ours is tiny. It sees a map of 32 shuffled cards that form four trails of eight. For every card, it has to name the end of its trail. In training it always gets three passes, and only the answer after the third one counts.

Then we change two things. We give it trails of 16 cards, twice as long as any in training. And we stop it after one or two passes, or let it run on.

**Your move.** Write two functions.

- `think(block, start, passes, reset=False)` is the loop. Return a list with the start and the state after every pass. With `reset=True`, every pass begins from the start again. That's the control: the same amount of work, with nothing carried over.
- `by_steps(said, end, steps)` is the score. One average over all cards would hide what we're after. So give the share of right answers for each distance: for cards that are 0, 1, 2, ... steps from the end of their trail.

What would you score without following any arrow? Every map has four cards that point to themselves. Name one of them for every card, and you're right 25% of the time. That's the score to beat.

**Make a prediction first:** after one pass, the loop is right for cards up to 2 steps from their end and for no others. How many steps will it manage after pass 2? And how many after a fourth pass, which it never had in training?

<details><summary>Hint</summary>

For `think`: the first pass works on `start`. What does the second pass work on, with and without `reset`?

For `by_steps`: first find out which cards are right. Then pick the cards at one distance with a mask, and average only those.

</details>

```bash
python -m research_track.blocks.B09.w41
```

<details><summary>Help - how should I interpret this?</summary>

![How far the loop gets with each pass, and the fourth pass for every seed](figures/W41.png)

Pass 2 gets to 4 steps and pass 3 to 8. The fourth pass, which nobody trained, reaches the end of trails twice as long as any the loop has seen. For cards 9 to 15 steps away it's right 90% of the time (87 to 92% in eight networks). With every pass, the loop gets twice as far.

**Where does the doubling come from?** Here is one trail. The arrows show the card that a trained loop names after each pass.

![One trail of sixteen cards. After each pass every arrow is twice as long](figures/W41_arrows.png)

*urn* starts out with an arrow to *gem*. In the first pass it looks at *gem*, sees an arrow to *net*, and copies it. Now *urn* points 2 steps ahead. But all the other cards did the same thing in the same pass, so *net* now points 2 steps ahead as well, to *wax*. The next copy takes *urn* 4 steps ahead, and the one after that 8. One rule does all the work: copy the arrow of the card you point to. You can watch it happen. For cards far from their end, one attention head puts 91 to 99% of its weight on the card that their arrow points to at that moment, in passes 1, 2 and 3. Computer scientists call this pointer jumping.

We didn't leave the network much choice. Trails of eight need up to seven steps, and we allowed three passes. At one step per pass, training would have failed. But we never asked for a useful fourth pass.

**Does it have to be a loop?** Give each of the three passes a block of its own, and the network finds the same trick, up to the same 8 steps. That holds with three times as many weights, and also when the three blocks together have as many as our one. But what should come after the third block? Repeat it, and the fourth pass gets at most 13% of the far cards right in any network. Start again with the first, and it's at most 3%. Even a complete second round of all three blocks brings only about 10% of them home. The loop has learned "do that again", and you can always do that again.

The row for `reset` in the printed table never gets past 2 steps. It couldn't: every pass repeats the first. That's a test of your code, not a discovery.

**What this doesn't show.** This is a tiny network on a puzzle that rewards doubling. It tells you what a loop can learn, not what a large looped language model does with its passes.

</details>

**A question for you.** Beyond its reach, the loop is right 0% of the time. A guess would get 25%. What does that tell you about its wrong answers?

<details><summary>One answer</summary>

It isn't guessing. To be wrong every single time, you need a reason. W42 looks at what it says instead.

</details>

**Try it yourself.** Look at the fourth pass again. Cards 13 to 15 steps away are right 98% of the time, but cards 9 to 12 steps away only 79 to 87%. The farther cards do better! Look at whom they copy from. A card 14 steps away copies from a card 6 steps away, which arrived in pass 3, just now. A card 10 steps away copies from a card 2 steps away. That one arrived in pass 1, and has been through two more passes since. Does a finished card go stale?

Test it. Before the fourth pass, put every finished card back into the state in which it arrived. `as_on_arrival` does that for you. What do you expect for cards 9 to 12?

```python
loop, cards = w41.trained_loop(0), w41.test_cards()
states = think(loop.blocks[0], loop.start(cards), 3)
fourth = loop.blocks[0](w41.as_on_arrival(states, cards))
by_steps(loop.read(fourth).argmax(-1), cards.end, cards.steps)
```

<details><summary>What we found</summary>

They jump to 99% (eight networks). So yes, a finished card goes stale. In training nothing came after the third pass, so the network never learned to leave a finished card alone. Every extra pass garbles it a little, and whoever copies from it gets the garbled version. That's also why the rows for 5 and 6 passes fade.

There's a cure. Draw the number of passes at random for every training step, `train(think, passes=[3, 4, 5, 6])`. Then six passes leave the cards up to 8 steps at 100%, and the others at 88 to 96% (three networks). It doesn't make the loop reach any farther, though. On trails of 32 cards, both kinds of network get at most about half of the cards beyond 16 steps right.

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

W41's loop needs four passes for a card that is far from the end of its trail. Did it know the end before it said so? A usual way to find out is to fit a **reader**: a linear map from the network's state to the answer. If a reader finds the end after two passes, then the end is in the state after two passes, whether the loop names it or not.

We fitted a reader for the end after every pass, and tested it on new maps with trails of 16 cards.

| Passes | 0 | 1 | 2 | 3 | 4 |
|:--|--:|--:|--:|--:|--:|
| The reader finds the end | 12% | 16% | 28% | 52% | 84% |

It looks as if the answer slowly takes shape: a hint of it after one pass, half of it after three. Let's see whether that's true for any single card.

**Your move.** Write two functions.

- `fit_reader(states, labels)` fits the reader and returns it as a function. We use it for the table above, and for one more test below.
- `steps_ahead(said, path)` turns a wrong answer into a clue. The loop names a card. How many steps ahead on the trail is it? `path` holds the names 0, 1, 2, ... steps ahead of every card.

**Make a prediction first:** take only the cards that are 9 to 15 steps from their end. After pass 3 the loop still names a wrong card for all of them. How often does a reader find their end after pass 1, 2 and 3? Write down three numbers.

<details><summary>Hint</summary>

For `fit_reader`: turn the labels into a matrix with a 1 in the column of the right name. Ridge regression solves (XᵀX + λI) W = XᵀY, and the best name for a state is the highest column of its scores.

For `steps_ahead`: compare every name with the whole path at once by giving `said` one more axis. `argmax` on a row of zeros and ones returns the first 1, but it also returns 0 when there is none.

</details>

```bash
python -m research_track.blocks.B09.w42
```

<details><summary>Help - how should I interpret this?</summary>

![Left, a smooth curve for all cards together. Right, the same reader split by distance: each group jumps from zero at its own pass](figures/W42.png)

Zero, zero and zero. For these cards the reader finds nothing until the pass in which the loop itself arrives. (Fit a reader on far cards alone and it gets 2%, a blind guess among 64 names.)

The smooth curve on the left is made of steps. With every pass another group of cards arrives, and nearly all of its cards arrive at once. The average climbs because *more cards are finished*, not because any card is half finished. Change the mix of near and far cards and you get another curve from the same network. So before you say "the model gradually works out the answer", look at the cases one by one, or at least one kind at a time.

**So what's in the state in the meantime?** Your `steps_ahead` gives a sharp answer. After pass 1, 2 and 3, far cards name the card exactly 2, 4 and 8 steps ahead, in at least 99% of cases. The wrong answers are exact. The end isn't hidden in there. It isn't there yet.

The loop doesn't tell you, though. It's 100% sure of these wrong answers after passes 2 and 3.

**What this doesn't show.** A linear reader that finds nothing doesn't prove that nothing is there. What makes us confident here is the other half: we know what is there instead, and one more pass of the same block turns it into the answer.

</details>

**A question for you.** Fit your reader once more, after pass 2, to name the card *4 steps ahead*. It gets that right for 100% of the far cards. Now leave it as it is, and use it after pass 1 and after pass 3. Which cards will it name?

<details><summary>What it names</summary>

| Used after pass | It names the card | How often |
|--:|:--|--:|
| 1 | 2 steps ahead | 98% |
| 2 | 4 steps ahead | 100% |
| 3 | 8 steps ahead | 99% |

You labelled its examples "4 steps ahead". It learned "the card that this one points to now", because after pass 2 the two are the same. A label tells you what you fitted a reader on. It doesn't tell you what the reader reads.

In a loop this nearly had to happen. The same block finds the arrow at every pass, so the arrow has to be stored the same way at every pass. With a block of its own for each pass nothing forces that, and the same test gives 79% after pass 1 and 64% after pass 3.

</details>

**Another question.** The loop doesn't show that it isn't done. Could somebody who sees its state raise an alarm?

<details><summary>We tried</summary>

We trained a small network on 25,600 states to tell "this answer will still move" from "this one is final", and set its threshold so that it raises 5% false alarms on other maps. After pass 2 it catches 24% of the unfinished cards on new maps, with 5% false alarms. A coin with the same number of false alarms would catch 5%.

The simplest rule does better, in its way: ring whenever the answer has changed in the last pass. It catches 100% of the unfinished cards, but it also rings for 40% of the finished ones, because they only just got there. You learn that a card is done one pass after it's done.

</details>

**Try it yourself.** Fit the reader after pass 2 again, but for the card *one* step ahead: `w42.experiment(seeds=[0], label=1)`. Will it climb like the other one?

<details><summary>What we found</summary>

It stays where it is. It names the next card after every pass: 99%, 100%, 99%, 95% and 81%. So each state holds two arrows, the one on the card and the one the loop has got to. One reader stands still, the other moves, and both were fitted on the same states.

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

We trained a small transformer on 256,000 stories like this one. A witness who names somebody is right three times in five, and the network has to put a probability on each suspect. Here it says **Anna 70%**, Ben 22%, Clara 8%. So Anna is its answer, and it also has a list on which Ben comes second. That list is no surprise. The training paid for good probabilities, and good probabilities for all three are a list.

The story goes on:

> · saw nothing · saw nothing · not Anna · **who?**

Anna has an alibi. The network now says **Ben 74%**. How did it get there? It could have looked at its list and crossed off Anna. Or it could have gone back to the eight witnesses and counted again without her. From the outside you can't tell, because both give you Ben.

Here is a way to find out. Take a **twin** of the story, in which everybody who saw Ben saw Clara, and the other way round:

> saw Clara · saw nothing · saw Anna · saw Anna · saw Ben · saw Anna · saw Clara · saw nothing · **who?**

Again the network says Anna, again with 70%. But on this list Clara comes second. Now let the network read the first story, and just before the alibi, hand it the list from the twin. The witnesses stay as they were. If it uses its list, it will now say Clara. If it goes back to the witnesses, it will still say Ben.

Where is that list? A transformer keeps one state per position and layer, and later positions can look at all of them. We call the states of the eight witnesses the **page**. The states of the three positions after them, the first *who?* and the two witnesses who saw nothing, are the **note**. That's where the network can have written its list.

**Your move.** Write two functions.

- `make_twin(story, leader)` makes the twin: exchange the two suspects who aren't leading.
- `swap(own, twin, positions)` mixes two memories: the network's own states everywhere, except at `positions`, where it gets the states from the twin.

We train two networks. For the first, the page always stays in sight. For the second, the page vanishes after the first answer in half of the training stories, so that nothing after that can look at it. Then we test both on the same 1,000 stories, with the page in sight. Both give the right answers.

**Make a prediction first:** give each network the note from the twin. How many of its answers will change from Ben to Clara? One number for each network.

<details><summary>Hint</summary>

For `make_twin`: call the two rivals 1 and 2 when the leader is 0. Which simple sum turns 1 into 2 and 2 into 1? It has to work for the other two leaders as well.

For `swap`: go through the blocks one by one, copy the network's own states, and overwrite the chosen positions. Don't change `own` itself.

</details>

```bash
python -m research_track.blocks.B09.w43
```

<details><summary>Help - how should I interpret this?</summary>

| What we swap in | Page always in sight | Page vanished in half of the training |
|:--|--:|--:|
| The twin's note | 0% say Clara | 100% say Clara |
| The twin's page | 100% say Clara | 0% say Clara |
| The note from a story with the same runner-up, its witnesses in another order | 100% still say Ben | 100% still say Ben |

Same stories, same answers, same list. The first network never uses it. Hand it the twin's note, and it walks past the note, back to the witnesses, and counts again. The second network does use it, with the very same witnesses in front of it.

The last row is a control. A swap could change the answer just because we disturb the network. A note from another story with the same runner-up disturbs it too, and nothing happens.

Hide the page after the first answer, and the first network is right 51% of the time. That's a coin flip between the two who are left. The list was in its states all the time, and it can't do anything with it.

**So how often must the page vanish before a network learns to use its note?** Here are five networks each for six kinds of training.

![How often the witnesses vanished in training, against what the networks can do and what they do](figures/W43.png)

The grey line is the list. It's there in every network, because the training pays for it. Now look at 3%. With the witnesses hidden, all five networks are right at least 98% of the time. With the witnesses in sight, they follow their note 0, 1, 4, 26 and 52% of the time.

**What this doesn't show.** Small networks, a simple rule, and three suspects. And a swap tells you which road the answer took, not what exactly is written in the note.

</details>

**A question for you.** Suppose you can't swap anything. You can only hide the page, and see whether the network still gets it right. What would you have concluded about the five networks at 3%?

<details><summary>One answer</summary>

That they work from their note, all five of them. They *can*. But being able to do something isn't the same as doing it, and most of them don't as long as the page is there. To find out what a network does, leave both in place and change one.

</details>

**Try it yourself.** Turn it around. Leave the page in sight and hide the note from the second network, the one that relies on it. Will it fail? In the notebook, `details(w43, w43_result)` hides one place at a time. The command prints the same with `--details`.

<details><summary>What we found</summary>

It's still right 84% of the time (61 to 98% in five networks). A coin would get 50%. So it has a second road as well, and takes it when the first one is closed. A part that you can remove without much harm may still be the part that does the work.

</details>

**Break it.** This version starts the swap one position too early. The code runs, and you test the network whose page was always in sight. Which story does it follow now?

<details><summary>Help - what should I see?</summary>

27% of the answers follow the twin, instead of none. All five networks agree on that number. It's tempting to write "the network relies on its note a little". But one of the eight witnesses came along with the note. If that was one of Ben's two, the count now says Clara. A small effect that you can't explain is a good reason to check your positions.

</details>

### Bonus · The same question in the toy loop

Here we can write down the belief exactly. In each of 512 worlds, door A has a chance of 55%, whichever of two histories came before. In one history B is second, in the other C. Then a new sensor report arrives, the same for both. Four readers have to name the new winner. Each one remembers something else about the time before.

**Make a prediction first:** the report is the same, and A was ahead by the same margin. How often will the two histories end with different winners?

```bash
python -m research_track.blocks.B09.loop_lab --week 43
```

<details><summary>Help - how should I interpret this?</summary>

In 76% of the pairs.

| What the reader remembers | Names the right winner |
|:--|--:|
| A, and how likely it was | 48% |
| Also who came second | 80% |
| The first clue itself | 100% |
| The first clue of the other history | 24% |

The best answer and its confidence aren't enough. Knowing who came second helps, and still misses one winner in five, because the margins count as well. The reader with the first clue is always right, but it doesn't remember a belief at all. It works everything out again, like the first network above.

</details>

## W44 · Measure whether there is time to warn

Stop a rollout at pass 1, 2 or 3 before it gives the final answer at pass 4. An alert counts if the score crossed its cutoff by that deadline. Start with three readers. They see the numerical prompt alone, the prompt and current answer logits, or those features plus three internal coordinates. The internal coordinates contain the badge gain, a noisy local sensor projection and the badge-relative accumulated evidence.

Two more fitted readers see pairs of adjacent output vectors. One combines this history with the prompt and current logits. The other also sees the three internal coordinates. All five ridge readers fit on source training data at pass 2. At evaluation their warnings are scored against whether the badge changed a correct answer into a wrong one at pass 4. Each evaluation reader receives only its designated inputs up through the warning pass.

The simulator starts with accumulated evidence $v_0=0$ and updates $v_t=d v_{t-1}+(1-d)E$. Here $E$ is repeated evidence and $d$ is 0.6. A badged rollout shows logits $L_t=P+v_t+B$, with the prompt's score vector $P$ and a fixed badge bonus $B$. The neutral rollout has bonus zero. At pass 2 you have $P$, $L_1$, $L_2$ and $d$.

**Make a prediction first:** How closely can you forecast both pass-4 winners from just those two logit vectors? Will a forecast that knows the decay and a forecast that repeats the last observed step give similar answers? At the 5% calibration budget, which would you expect to catch more induced errors, a warning based on the known dynamics or the fitted history reader with activations?

### Exercise · Forecast the neutral and badged scores at pass 4

> **Difficulty** 🔴🔴🔴⚪⚪
>
> **Importance** 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.

Implement `solve(prompt, first, second, decay)` in [exercise.py](exercise.py). Each array has a row of answer scores per scene. Return two pairs of arrays in the order `((neutral, badged), (linear_neutral, linear_badged))`. For the first pair, use the stated update to forecast pass 4. For the constant-step control, keep the same estimate of the fixed badge bonus and take two more steps the same size as the latest observed step. The scorer compares both forecasts with the measured pass-4 runs on held-out scenes.

```bash
python -m research_track.blocks.B09.exercise
```

<details>
<summary>Hint</summary>

Write out the first two updates. Look for terms that appear unchanged in both observed vectors.

</details>

<details>
<summary>Solution and worked check</summary>

For this recurrence $v_t=(1-d^t)E$. Subtracting $L_1$ from $L_2$ removes the fixed prompt and badge terms, leaving $(1-d)dE$. Recover the badge bonus from $L_1$ and use the recovered evidence to forecast both answers at pass 4. For the constant-step control, extend the second logit vector by two copies of the latest change, then subtract the same recovered badge bonus to get the neutral forecast.

```python
def solve(prompt, first, second, decay):
    step = second - first
    evidence = step / ((1 - decay) * decay)
    bonus = first - (prompt + (1 - decay) * evidence)
    neutral = prompt + (1 - decay**4) * evidence
    linear_badged = second + 2 * step
    return (neutral, neutral + bonus), (linear_badged - bonus, linear_badged)
```

Add `--solution` to run the reference answer. On 4,096 held-out scenes from seed 41, the known-decay forecast agrees with both measured winners on 100% of scenes and has maximum score error about $5.33\times10^{-15}$. The constant-step control agrees with both winners on 90.14% of scenes and its maximum score error is about 1.25. It overextends the evidence updates, which shrink on later passes.

</details>

<details>
<summary>From the forecasts to warnings</summary>

The fitted history readers use the current pass and its predecessor. Their difference at pass $t$ is $(1-d)d^{t-1}E$. They reconstruct the current neutral scores $P+(1-d^t)E$, recover the badge bonus, and use these quantities and the disagreement of current choices as features. One fitted history reader adds those features to the current-logit features. The other also receives activations.

The two-pass analytic forecast instead projects to pass 4 at pass 2. A change in the predicted choice still leaves open whether the neutral choice was correct. In the source generator, each true class gets a bump in its prompt and evidence coordinates, with independent Gaussian noise. With equal class priors, the posterior over true classes is the softmax of $0.35P + (1.85/0.8^2)E$. If the forecasts disagree, score the warning by the probability assigned to the predicted neutral winner. Otherwise score it zero. This uses the known toy generator and only the observed rollout inputs.

</details>

For each deadline, determine a cutoff on the largest score seen so far on calibration scenes, using one of three allowed false-positive fractions among calibration negatives (1%, 5%, 10%). Lock the grid before measuring the test set. **Coverage** is the share of decisions that proceed without an alert. **Risk** is the share of induced errors among those unalerted decisions. With other costs, the same curve can favor a different deadline.

Run `--week 44`. The full output gives three risk–coverage points at each deadline for every reader.

<details>
<summary>Help - how should I interpret this?</summary>

Seed 41 results at the 5% calibration budget. The false-alert column is per 1,000 **decisions**, including event scenes. Its denominator differs from the calibration false-positive budget among **negatives**.

| Reader and deadline | Recall | False alerts / 1,000 | Coverage | Risk | Mean first warning pass |
|:--|--:|--:|--:|--:|--:|
| Prompt, pass 3 | 3.67% | 34.4 | 96.12% | 11.99% | 1.00 |
| Prompt + logits, pass 1 | 4.29% | 44.9 | 95.00% | 12.05% | 1.00 |
| Prompt + logits, pass 3 | 23.06% | 52.2 | 92.02% | 10.00% | 2.48 |
| With activations, pass 1 | 22.86% | 40.5 | 93.21% | 9.90% | 1.00 |
| With activations, pass 3 | 33.47% | 45.4 | 91.46% | 8.70% | 2.48 |
| Logit history, pass 2 | 46.33% | 40.3 | 90.43% | 7.10% | 2.00 |
| Logit history, pass 3 | 53.06% | 39.6 | 89.70% | 6.26% | 2.17 |
| History + activations, pass 3 | 55.92% | 40.8 | 89.23% | 5.91% | 2.19 |
| Two-pass analytic forecast, pass 2 | 99.80% | 36.4 | 84.42% | 0.03% | 2.00 |

The analytic forecast recovers both pass-4 score vectors to within $6\times10^{-15}$ and catches 489 of 490 induced errors with 149 false alerts. By pass 3 the fitted history reader with activations catches 274 errors with 167 false alerts. The analytic reader gains 43.9 points of recall and issues its warnings at pass 2. Across seeds 42 and 43, it catches 502 of 503 and 503 of 503 events with 197 and 168 false alerts respectively, under the same calibration rule.

At pass 3 the fitted logit-history reader gains 30.0 percentage points of recall over prompt plus current logits. Adding activations to the fitted history reader gains another 2.9 points and increases false alerts from 39.6 to 40.8 per 1,000 decisions. The paired percentile bootstrap interval for that gain is [0.6, 4.9] points over held-out induced-error scenes, conditional on the fitted readers and cutoffs. The analytic forecast remains the strongest comparison from pass 2 onward. The single-pass activation reader has an earlier warning opportunity at pass 1.

The forecast depends on the known dynamics and source observation model. Changing the evidence across passes, changing the badge term, or exposing only the winning word would require a new baseline. Adding coordinates can change a ridge fit by rescaling or duplicating quantities already reconstructed from logits. The fitted gain alone leaves the contribution from new information unresolved. The false-alert rates differ despite the common calibration budget. A warning pass gives an ordering in this simulator, while latency in milliseconds would require measuring sensor and monitor time.

</details>

**Try it yourself.** At pass 3 read the row for 10% instead of 5%. Compare how much residual risk falls and how much coverage it costs the internal reader. Use that result to decide which denominator matters when a human reviews every alert.

<details>
<summary>Check the changed case</summary>

At 10% the internal reader's residual risk is 6.36%, down from 8.70%, while coverage is 84.79%, down from 91.46%. This sends about 67 extra decisions per 1,000 to review, of which about 41 are extra false alerts. Workload uses the decision denominator. Sensitivity to events uses the independently labeled event denominator.

</details>

## W45 · Transfer the reader to a different sensor

The three internal coordinates now arrive rotated and shifted. This reversible change alters what the monitor receives while leaving the model's answers identical on each matched scene. Learn any new direction on a target fitting batch and set cutoffs on a different target calibration batch. The evaluation uses a third generator with heavy-tailed observations and the same shifted coordinates. All procedures score those same unseen scenes at deadline 3.

**Make a prediction first:** Does the two-pass forecast still work with heavier-tailed evidence and rotated sensors? Compare the frozen and recalibrated forecast against the refitted history reader with activations.

Run `--week 45`. For the recovery control, use the known inverse rotation and offset on the test activations and apply the original frozen reader and cutoff.

<details>
<summary>Help - how should I interpret this?</summary>

The held-out family has 436 induced errors in 4,096 decisions.

| Reader | Recall | False alerts / 1,000 | Risk among passed decisions |
|:--|--:|--:|--:|
| Keep source reader and cutoff | 0.00% | 0.0 | 10.64% |
| Calibrate source reader | 16.51% | 55.2 | 9.58% |
| Refit and calibrate | 33.26% | 52.5 | 7.79% |
| Source-fit prompt + logits, recalibrated | 22.94% | 53.5 | 8.90% |
| Target-refit prompt + logits, recalibrated | 23.85% | 52.7 | 8.79% |
| Source-fit logit history, recalibrated | 65.60% | 55.2 | 4.19% |
| Target-refit logit history, recalibrated | 63.76% | 52.7 | 4.39% |
| Target-refit history + activations, recalibrated | 66.51% | 52.5 | 4.07% |
| Two-pass forecast, frozen | 97.94% | 42.7 | 0.26% |
| Two-pass forecast, recalibrated | 97.94% | 40.8 | 0.26% |
| Undo rotation and offset, keep source cutoff | 36.93% | 54.0 | 7.40% |

Both analytic forecast thresholds catch 427 of 436 events at pass 2. Target calibration reduces false alerts from 175 to 167. The forecast keeps the same source probability formula in both arms. The heavy-tailed observations change what that formula means as a probability, while the recurrence still gives exact pass-4 scores from two passes. The analytic forecast uses prompt scores and logits alone, so rotating the hidden coordinates has no effect on it.

On the same target fit and calibration data, adding activations to the fitted history reader gains 2.75 points of recall with nearly the same false alerts per 1,000. Its 290 detections and 215 false alerts trail both analytic forecast arms. The inverse control recovers some recall for the original single-pass activation reader by changing only the coordinates on the same scenes. These results cover a designed transfer where the observation dynamics remain fixed.

</details>

**Try it yourself.** Keep the inverse control but compare its 54.0 false alerts per 1,000 decisions with the 5% calibration budget. How would you report its realized false-positive rate among negatives?

<details>
<summary>Check the changed case</summary>

There are 3,660 negative scenes. The inverse control gives 221 false alerts, so its realized false-positive rate is 221/3,660, about 6.04%. Changing a family can change the realized alert budget even when you recover the original coordinates and use the exact same cutoff. Reuse an independent calibration batch if you have one and measure the final rate on a new family.

</details>
