# What would you defend?

Take one claim that sounds harmless: *Qwen knows when its total is wrong.* In these five weeks you'll narrow it, turn it into a decision, make it cheap, carry it to other customers, and defend what's left against an examiner who wants it to fall.

| Week | What you'll do |
|:--|:--|
| W56 | Find the rival explanation, and write the test that separates the two |
| W57 | Turn the claim into an alarm for somebody with little time, and count euros instead of mistakes |
| W58 | Store the model in fewer bits, and find out which of your tests notices when it breaks |
| W59 | Send the alarm to other customers without touching its cut-off |
| W60 | Answer the examiner, then attack the claim yourself |

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is a small chat model. We give it short bills with two to four things on them, at whole prices from 2 to 99 euros. It answers with the total and nothing else. Four things to know before you start:

- **The calculator.** We can add up every bill ourselves, so we always know which totals are wrong. That's why we use bills. A real alarm would have no calculator, and here we can check the alarm.
- **Doubt.** Qwen gives each digit a probability, and one more to stopping after the last digit. Multiply them, and you have how sure it was of the whole total. **Doubt** is minus the logarithm of that. A total that Qwen is 100% sure of has a doubt of 0, 50% is a doubt of 0.7, and 10% is 2.3. It costs nothing extra: Qwen works it out while it writes.
- **Two orders.** Turn the lines around, and the right total stays the same. Qwen's answer often doesn't. That gives us a right and a wrong total for the very same things at the very same prices.
- **How good Qwen is.** With two lines it gets 97% of the totals right, with three 42% and with four 11%. More than half of all its totals are wrong.

Cut-offs and the probe are set on 1,500 *practice* bills. The results come from 1,800 other bills, the ones *at home*. At the end of W60 we ask 400 *new* ones, because by then we have changed the claim to fit what we saw. Ranges in brackets are 95% intervals over bills. They say nothing about other prompts, other prices or other models.

Work in the [exercises notebook](What-Would-You-Defend_exercises.ipynb) and compare with the [solutions notebook](What-Would-You-Defend_solutions.ipynb). We asked Qwen about every bill once and kept its answers in [answers.json](results/answers.json), so most cells take seconds on any CPU. Three weeks run the model itself: W56 and W60 for a few seconds, and W58 for about ⟦n⟧ minutes on a CPU or ⟦n⟧ seconds on a GPU. That takes ⟦4⟧ GB of free memory. The code never downloads anything. If Qwen isn't on your computer yet, get it once (1 GB):

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
```

To ask the models everything again, run [collect.py](collect.py) three times. The first two take about ⟦n⟧ and ⟦n⟧ minutes on a GPU, and the last one puts all the answers into one file.

```bash
python -m research_track.blocks.B12.collect             # Qwen2.5 and SmolLM2, 3 GB of GPU memory
python -m research_track.blocks.B12.collect --larger    # Qwen3-1.7B, 5 GB
python -m research_track.blocks.B12.collect --save
```

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question in a **toy model** that needs only NumPy and a second. A small labeler has to say whether there's a cup at the front of a scene. For each of 160 generated scenes it sees one reading of the front and a cue from the background. Each scene comes as two *twins* with the same front. In one the background agrees with it, and in the other it says the opposite.

```bash
python -m research_track.blocks.B12.followup --week W56
```

## W56 · Does it doubt its mistakes, or only its hard bills?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on the two exercises.
> ```

Let Qwen add up the same bill twice. Only the order of the lines changes.

```bash
python -m research_track.blocks.B12.w56 --ask
```

<!-- run: w56-ask -->
Same things, same prices, two totals. At least one of them is wrong. Qwen also says how sure it was. Does it know which one?

This is the first bill with three lines in our file that Qwen gets right in one order and wrong in another. We didn't pick it for how sure Qwen was.

Now type a bill of your own. Qwen adds it up in every order.

<!-- run: w56-own-bill -->
Take any wrong total and any right one, and the wrong one usually has more doubt. We liked that, and made a claim: **Qwen knows when its total is wrong.**

There's a rival, though. Long bills are hard. A model could doubt every long bill, and know nothing about this one total. In a mixed pile of bills, both stories predict more doubt for the wrong totals. To tell them apart, you need a test on which they disagree.

So compare a wrong total with a right total *of the same bill*. If Qwen only doubts hard bills, it has to guess here.

**Your move.** Write `same_bill(doubt, wrong, bill)`. All three have one entry per total.

- `doubt` is how much Qwen doubted the total.
- `wrong` is true if the calculator disagrees with it.
- `bill` is the number of the bill. The same number means the same lines in another order.

For each bill, compare every wrong total with every right one. The wrong one wins if it has more doubt, and a tie is half a win. Return the share of wins, one number per bill. Leave out the bills whose totals are all right or all wrong.

Why one number per bill? Six orders can give you nine pairs, and it's still one bill.

<!-- write: same_bill -->
<details><summary>Hint</summary>

If `a` and `b` are lists of numbers, `a[:, None] - b[None, :]` is a table with the difference of every pair.

</details>

**Make a prediction first:** a score that says nothing picks out the wrong total in 50 of 100 pairs, and a calculator in all 100. This is what we wrote down on 27 December 2026, before we had compared a single pair:

> It still knows when I take the length away: put the same items in two orders, one that Qwen gets right and one that it gets wrong. The wrong one has the lower probability in at least 80% of these pairs.

What's your number? Three others take the same test. **Counting the lines** is the rival in its purest form. **Asking it** means that we show Qwen its total and ask *Is this total right? Answer Yes or No*. The **probe** is a linear readout of Qwen's state just before the first digit, fitted on the practice bills to spot wrong totals.

```bash
python -m research_track.blocks.B12.w56
```

<!-- run: w56-test -->
**Counting the lines has two numbers. One of them is a result, and we fixed the other when we built the test. Which is which?**

<details><summary>Help - how should I interpret this?</summary>

![How often each score picks out the wrong total, for any two bills and for the same bill](figures/W56.png)

On the same bill, Qwen's doubt picks out the wrong total in 69 of 100 pairs [66, 72]. That's better than a coin flip, so it isn't only about length. But we had promised at least 80, and that's wrong.

Why did the claim look so good before? Take any two bills. Count the lines, and you already pick out the wrong total in 87 of 100 pairs. Qwen's doubt gets 92. Most of what impressed us was *long bills are hard*. On the same bill, counting the lines gets exactly 50. That's no result. We built the test so that it has to.

The probe loses in the same way, from 91 to 64. It has seen the whole bill, but none of the answer.

And asking it? ⟦37⟧ on any two bills looks worse than guessing. But think of the witness in W48 who's always wrong: you can believe the opposite. Turned upside down, it's ⟦63⟧. Qwen leans more towards *Yes, this total is right* for the long bills, where it's more often wrong. On the same bill nothing is left of that, either way up (⟦51⟧).

</details>

### Was 80 ever possible?

Imagine a perfectly honest Qwen. Of all the totals that it's 70% sure of, exactly 70% are right. What would it get on your test?

The real Qwen isn't like that. With three lines it's 62% sure on average, and 42% of its totals are right. But you can find out what an honest one would get without asking it anything. Keep the doubts from our run, forget which totals were wrong, and roll the dice again.

**Your move.** Write `honest_world(doubt, seed)`. A total that Qwen gave a probability of 70% should be wrong three times out of ten. Doubt is minus the logarithm of that probability. Return true for every total that is wrong in this world.

<!-- write: honest_world -->
<details><summary>Hint</summary>

`torch.rand` gives you a number between 0 and 1 for each total. How often is it larger than 0.7?

</details>

**Make a prediction first:** what does the honest Qwen get on any two bills, and what on the same bill? Is either of them 100?

```bash
python -m research_track.blocks.B12.w56 --honest
```

<!-- run: w56-honest -->
**So who got the forecast wrong, Qwen or we?**

<details><summary>Help - what does this say about our forecast?</summary>

On any two bills, an honest Qwen gets 88, and on the same bill 73. It's often nearly as sure of one order as of another, and then the dice decide. So an honest Qwen misses our 80, too, and the real one isn't far behind it with 69. We had blamed the model for a bad forecast.

This isn't a limit for every score. A calculator has better doubts and gets 100. And you can only work it out once you have the doubts. But a first small run is enough for that, and we should have done it *before* we wrote "at least 80".

</details>

**Rewrite the claim.** What would you take back, and what would you keep? Write one sentence before you open ours.

<details><summary>Ours</summary>

> When Qwen adds up a short bill, a wrong total has more doubt than a right total of the same bill in 69 of 100 pairs.

We take back "at least 80", and the word "knows" is on thin ice.

**What this doesn't show.** It's one small model, one kind of question and whole prices. The interval says how much the number would move with other bills of the same kind. It says nothing about larger models. (*[Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)* asks them the same question.)

</details>

**Break it.** This version asks whether the wrong total has *at least as much* doubt as the right one. That sounds like the same thing. Which row of the table changes most?

<!-- run: w56-broken -->
<details><summary>Help - what should I see?</summary>

Counting the lines jumps from 50 to 100 on the same bill. All orders of a bill have the same number of lines, so every pair is a tie, and now every tie is a win. Qwen's doubt hardly moves, because it almost never ties. So you'd conclude that counting the lines is a perfect alarm.

That's what the row is for. Always run a score that can't know the answer. If it doesn't get 50, your test is broken.

</details>

**Try it yourself.** You don't have to use the whole total. Is Qwen's doubt about the last digit alone a better sign, or its doubt about the first?

<!-- run: w56-yours -->
<details><summary>What we got</summary>

The last digit alone gets 66 on the same bill, nearly as much as the whole total. The first digit gets 57. On any two bills it's 89 and 81. So if you want to know *whether* a total is wrong, listen to the last digit. Whether it's *badly* wrong is another question, and W57 asks it.

</details>

### Bonus · The same question in the toy model

In the fitting scenes, the background agrees with the front about 97.5% of the time. The first claim was "the labeler finds the cup at the front". The rival says that it reads the background. The twins separate the two, just like your two orders did.

We fit the labeler from three different starting weights and stop after 40, 200 and 1,000 updates.

**Make a prediction first.** At which stop will the three starts disagree most about the twins whose background says the opposite? Will any of them get 80% of those right in the end?

```bash
python -m research_track.blocks.B12.followup --week W56
```

<details>
<summary>See what the labeler learned</summary>

| Start | 40 updates | 200 updates | 1,000 updates |
|---|---:|---:|---:|
| 12 | 8.1% | 10.6% | 11.2% |
| 13 | 51.9% | 11.9% | 11.2% |
| 14 | 31.9% | 11.2% | 11.2% |

These are the shares of the 160 reversed twins that each run gets right. After 40 updates the starts look very different. That's only how far each run had come. The loss has a single minimum, and in the end all three reach the same weights: 1.2 on the front and 2.0 on the background. The claim falls, and more training doesn't save it.

A labeler that averages four readings of the front and never sees the background gets 98.1% on both twins.

</details>

**Try it yourself.** In `locator_checkpoints`, raise `contradiction_rate`, so that the background is wrong more often in the fitting scenes. Which of the two weights should shrink?

## W57 · Define an alert you can audit

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

Qwen got both of these bills wrong:

<!-- run: w57-look -->
In W56 they counted the same. The shop would disagree.

So let's put the claim to work. A shop lets Qwen add up its bills, and somebody can check 20 of every 100 by hand before they go out. An alarm decides which ones. Say what you promise in a way that others can check:

| | |
|:--|:--|
| Event | a wrong total goes out |
| Deadline | the moment the bill goes out. Qwen's doubt is ready as soon as it stops writing |
| A miss costs | as many euros as the total is off |
| A false alarm costs | one check spent on a right total |
| Budget | 20 checks for every 100 bills, for every alarm |

Now an alarm is only a way to sort the bills. Somebody starts at the top and stops after 20.

Begin with the alarms that need no thought. Check nothing, and 14.7 euros are lost per bill. Check everything, and nothing is lost. Two more never look at Qwen's doubt: check **the longest bills** first, the rival from W56, or check **the largest totals** first.

The queue has 1,200 bills, as many with two lines as with three and with four. Half of Qwen's totals for them are wrong. We go through the queue six times, with the lines of each bill in another order every time, and take the average.

**Your move.** Write `euros_lost(doubt, off, checks)`.

- `doubt` has one entry per bill. The highest is checked first.
- `off` says by how many euros each total is wrong. Zero means that it's right.
- `checks` is how many bills somebody can check.

A checked bill is put right, and all the others go out as they are. Return two numbers: the share of the wrong totals that were caught, and the euros that are still lost, divided by the number of *all* bills.

<!-- write: euros_lost -->
<details><summary>Hint</summary>

Sort the bills by doubt and take the first `checks` row numbers. In a copy of `off`, a checked bill costs nothing.

</details>

**Make a prediction first:** Qwen's doubt, the longest bills and the largest totals get 20 checks each. Which one catches the most wrong totals? And which one loses the fewest euros?

```bash
python -m research_track.blocks.B12.w57
```

<!-- run: w57-test -->
**You may show the owner of the shop only one of the two panels. Which one?**

<details><summary>Help - how should I interpret this?</summary>

![Wrong totals caught, and euros still lost, against the number of checks](figures/W57.png)

| 20 checks per 100 bills | Wrong totals caught | F1 | Euros lost per bill |
|:--|--:|--:|--:|
| Qwen's doubt | 37% | 0.54 | 6.7 |
| The longest bills | 36% | 0.51 | 8.4 |
| The largest totals | 32% | 0.46 | 7.0 |
| The best possible | 40% | 0.57 | 2.5 |
| At random | 20% | | 11.7 |

On the left the three alarms are close, and they had to be. Half of the totals are wrong, so 20 checks can find at most 40 of 100 mistakes. Nearly every check hits one, whichever alarm you use. Recall had no room to tell them apart.

On the right it's another story. Qwen's doubt and the longest bills catch almost equally many mistakes, and still the longest bills lose 1.7 euros more per bill [1.2, 2.6]. They catch *other* mistakes. Only 5% of the mistakes are off by 100 euros or more, but they make up 27% of the money. Qwen's doubt finds 68% of these, and the longest bills 44%.

The largest totals find 92% of them. This alarm catches the fewest mistakes of the three and has the worst F1, and it loses 1.5 euros less per bill than the longest bills [0.8, 2.5]. **Better by F1, worse to use.** F1 counts mistakes, and the shop pays in euros. The same happens inside Qwen's doubt: its doubt about the last digit alone catches more mistakes than its doubt about the first (36% and 33%), and loses 1.9 euros more. In W05 a good score picked the text that repeats itself. This is the same trap: a score is only as good as what it counts.

**And Qwen's doubt?** It catches the most mistakes. In euros it's level with the largest totals: they lose 0.3 more [−0.3, 0.8]. With fewer checks they even lose less, as you can see in the figure. All they need is the number that Qwen wrote. So when somebody offers you an alarm that reads a model's mind, let it compete with sorting by size first.

</details>

### What is a check worth?

So far a check was free. Now somebody has to be paid for it. For each price, we look up on the practice bills how many checks are cheapest, and then count the costs at home. All costs are in euros per bill: the checks, plus the mistakes that still go out.

**Make a prediction first:** is the best alarm the same at 5 euros a check and at 30?

```bash
python -m research_track.blocks.B12.w57 --prices
```

<!-- run: w57-price -->
**Say you always check 20 of 100. At which prices is Qwen's alarm cheaper than checking everything, and at which is it cheaper than checking nothing?** You need two numbers from this week, 14.7 and what Qwen's doubt still loses.

<details><summary>Help - what did we find?</summary>

| One check costs (euros) | 2 | 5 | 10 | 20 | 30 | 50 |
|:--|--:|--:|--:|--:|--:|--:|
| Qwen's doubt | 1.4 | 3.4 | 6.3 | 10.4 | 12.6 | 14.3 |
| The longest bills | 1.5 | 3.6 | 6.8 | 11.3 | 14.4 | 14.7 |
| The largest totals | 1.9 | 4.7 | 8.5 | 10.6 | 11.5 | 12.7 |
| Check nothing | 14.7 | 14.7 | 14.7 | 14.7 | 14.7 | 14.7 |
| Check everything | 2.0 | 5.0 | 10.0 | 20.0 | 30.0 | 50.0 |

It isn't. While a check is cheap, Qwen's doubt is best. It has 65 of 100 bills checked, and hardly a mistake goes out. Somewhere above 20 euros the largest totals take over. Now only the big mistakes are worth a check, and those are usually big numbers.

And with 20 checks for every 100 bills? Checking everything costs one check per bill. Qwen's alarm costs a fifth of that, plus the 6.7 euros that slip through, so it's cheaper if a check costs more than 6.7 / 0.8 = 8.4 euros. It saves 14.7 − 6.7 = 8 euros for a fifth of a check, so it stops paying at 8 / 0.2 = 40 euros.

</details>

**Break it.** Here every alarm rings for each bill with a score above 0.69. For Qwen's doubt, that means it was less than 50% sure. It's the same rule for all, and there's no budget. Which alarm looks best now? And which number in the table can't be true?

<!-- run: w57-broken -->
<details><summary>Help - what should I see?</summary>

The longest bills and the largest totals catch 100% and lose nothing. No wonder: the number of lines and the total are always above 0.69, so both ring for every single bill, and somebody has to check all 1,200.

The number that can't be true is an F1 of 1.43, because F1 never gets above 1. It was worked out for 20 checks, and nobody kept to them. An alarm that rings more often catches more. So compare alarms at the same number of checks, or put a price on them.

</details>

**Try it yourself.** Write your own alarm. It gets the answers for a queue of bills and returns one score per bill. Can you lose fewer euros than Qwen's doubt? Try things out on the practice bills, and look at the other column last.

<!-- run: w57-yours -->
<details><summary>What we got</summary>

A mistake in a large total costs more, so we multiplied the doubt by the total. That loses 6.1 euros at home instead of 6.7.

Another idea hardly needs Qwen. Prices stop at 99, so three things can't cost more than 297. A total like the 369 at the start of this week is impossible, whatever Qwen thinks of it. Try `1000 * (part.said > 99 * part.lines) + part.doubt`, which puts such totals first. It loses 5.9 euros.

We tried 16 alarms. The best of 16 is always a bit lucky, so choose on the practice bills and believe the other column.

</details>

**What this doesn't show.** We made up the costs. A shop may mind a customer who paid too much more than one who paid too little, and whoever checks the bills makes mistakes, too. Half of these totals are wrong, which no shop would accept. With rarer mistakes, recall has more room to tell two alarms apart. And Qwen's doubt is worth something here only because we didn't use the calculator.

### Bonus · The same question in the toy model

Here an alert is useful if it arrives within 10 seconds. In some scenes, something covers part of the front, whether there's a cup or not. A mistake in a covered scene counts ten points, and any other mistake one. In [Which alerts should a reviewer see first?](EXERCISE.md) you build the two queues yourself. The guide's version compares them with a budget and without one.

**Make a prediction first.** Give both queues 20 fast places. Which one catches more mistakes in time, and which one earns more points?

```bash
python -m research_track.blocks.B12.followup --week W57
```

<details>
<summary>See the two queues</summary>

| Queue | In time | Mistakes caught in time | Points |
|---|---:|---:|---:|
| ordinary scenes first, no limit | 124 | 124 | 124 |
| covered scenes first, no limit | 20 | 19 | 190 |
| ordinary scenes first, 20 places | 20 | 20 | 20 |
| covered scenes first, 20 places | 20 | 19 | 190 |

With the same 20 places, one queue catches one more mistake and the other earns more. Without a limit the queues get different numbers of early alerts, and the comparison says more about that than about the queues. Covered scenes first is better as long as a mistake there is worth more than 20/19 of an ordinary one with equal places, and more than 124/19 without them.

</details>

**Try it yourself.** Run it with `--deadline 12`. Which columns can the deadline change, and which can't it?

## W58 · Which test notices that the judge broke?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Your alarm needs Qwen's doubt, so somebody has to keep Qwen in memory. The 358 million weights in its blocks take 1.43 GB at 32 bits each. A larger lab wouldn't think about it. You'd like to run the alarm on the shop's till, and round every weight to 4 bits: 0.18 GB.

The full Qwen still writes the totals, somewhere else. The rounded copy on the till is only the **judge**: it reads a finished total and says how much it doubts it. That takes one run of the model per bill, whatever the number of bits. Only the memory gets smaller.

How do you test a cheaper judge? The usual way is to plant mistakes. Take totals that are right, change one digit, and see whether the alarm rings. Here's a planted mistake, and below it one of Qwen's own.

<!-- run: w58-look -->
**Your move.** Write `round_weights(weight, bits)`. It gets one weight matrix, `[outputs, inputs]`, and returns it rounded.

With `bits` bits you can count from $-m$ to $m$, where $m = 2^{\text{bits}-1}-1$. That's 127 for 8 bits and 7 for 4 bits. Give each row its own step size, so that the largest weight in the row, positive or negative, becomes exactly $m$ or $-m$ steps. Round every weight to a whole number of steps. Return the rounded weights in their old units, not the numbers of steps.

<!-- write: round_weights -->
<details><summary>Hint</summary>

The step size of a row is its largest absolute weight, divided by $m$. Divide by the step, round, and multiply by the step again. `amax` with `keepdim=True` keeps one step per row.

</details>

We round the matrices in all 24 blocks with your function, and hand every judge the cut-off that made the full Qwen ring for 20 of 100 practice bills.

**Make a prediction first:** at 8, 6 and 4 bits, how many of the planted mistakes will still ring? And how many of the same bills will ring if the total on them is *right*?

```bash
python -m research_track.blocks.B12.w58
```

This runs the real model ⟦n⟧ times and takes ⟦time⟧.

<!-- run: w58-test -->
**You can keep only one row of this table to watch your judge. Which one?**

<details><summary>Help - how should I interpret this?</summary>

![What rings at the old cut-off, against the bits per weight](figures/W58.png)

⟦table⟧

The planted mistakes say that all is well. They ring at every size, and even more often when the judge gets worse. The right totals tell another story: ⟦2%⟧ of them ring at 32 bits, ⟦35%⟧ at 6 bits and ⟦97%⟧ at 4 bits. By then the alarm rings for almost every bill.

An alarm that always rings catches every planted mistake. So a **known positive** can only tell you that an alarm still rings. You also need a **known negative**, a case where it must stay quiet. In W28 a matrix of random numbers found 87% of the capitals, because the rule was generous. Before you trust a test, ask what a broken tool would get.

Which row would we keep? *All totals that ring*. It needs no calculator, so you can watch it every day in a real shop. We set the cut-off so that 20 of 100 practice bills ring. When ⟦60⟧ of 100 ring, somebody should have a look at the judge, even if nobody knows which totals are right.

What broke at 6 bits? Not the order. Wrong totals still rank above right ones in ⟦84⟧ of 100 pairs, against ⟦87⟧ before. But the rounded Qwen is less sure of everything, so all the doubts went up, and the old cut-off no longer fits. A cut-off is a promise about one judge. You can repair this without knowing a single right answer: let the alarm ring for the 20 most doubtful of every 100 bills. Then the 6-bit judge finds ⟦37%⟧ of the wrong totals, and the full one ⟦38%⟧, in a fifth of the memory. At 4 bits the order breaks as well, and no cut-off can repair that.

</details>

### What would a fair planted mistake look like?

A changed digit is an easy target. We planted them on bills that Qwen got right, which are mostly the short ones, and any digit could change. For some you don't even need a judge: prices stop at 99, so a total above 99 for each line is impossible.

So plant a harder one. Take the bills that Qwen got *wrong*. Write a total under each that's just as far off, on the other side of the right one. If Qwen wrote 10 too many, we write 10 too few. It's the same bill, the same size of mistake and the same number of digits.

**Make a prediction first:** the full Qwen catches ⟦99⟧ of 100 changed digits. How many of the harder ones? And how many of its own mistakes on the same bills?

```bash
python -m research_track.blocks.B12.w58 --kinds
```

<!-- run: w58-kinds -->
<details><summary>Help - which one would you plant?</summary>

⟦table⟧

⟦reading: on the same bills, n% of the planted ones ring and only m% of Qwen's own. Qwen wrote its own total because each digit looked likely to it, so whatever you plant is easier to catch than what the model gets wrong by itself. A test with planted mistakes is a test of whether the alarm still works, not of how many real mistakes it will catch. The rule without a judge: 18% of the changed digits, 3% of Qwen's own, and half of those of 100 euros or more.⟧

</details>

**Break it.** One step size for the whole matrix, instead of one per row. It's still 8 bits. Does it matter?

<!-- run: w58-broken -->
<details><summary>Help - what should I see?</summary>

⟦One large weight sets the step for the whole matrix, and rows with small weights lose most of their detail. At 8 bits the right totals ring x% of the time instead of 3%. The planted mistakes don't notice.⟧

</details>

**Try it yourself.** Round to 5 bits. Do the planted mistakes, the right totals or the ranking go first?

<!-- run: w58-yours -->
<details><summary>What we got</summary>

⟦5 bits⟧

</details>

**What this doesn't show.** Our rounding is crude, and we only pretend to save memory: the rounded weights still sit in 32-bit numbers here. People who really run models at 4 bits give each small group of weights its own step size, so theirs break later than ours. Whichever way you round, the question stays the same: which of your tests would notice?

### Bonus · The same question in the toy model

The full alarm reads four views of a scene, and the cheap one only the nearest. A third one squares the cheap score, which keeps every ranking and moves every score away from the cut-off of 0.70.

**Make a prediction first.** Squaring doesn't change the ranking. Will the squared alarm catch as many mistakes at the old cut-off?

```bash
python -m research_track.blocks.B12.followup --week W58
```

<details>
<summary>See what a cheaper score costs</summary>

| Alarm | Reads | Cut-off | Mistakes caught | Right labels that ring | Caught in covered scenes |
|---|---:|---:|---:|---:|---:|
| four views | 1,280 | 0.70 | 89.1% | 0.0% | 13 of 22 |
| nearest view | 320 | 0.70 | 67.3% | 9.8% | 7 of 22 |
| nearest view, squared | 320 | 0.70 | 49.0% | 2.3% | 3 of 22 |
| squared, with a new cut-off | 320 | 0.87 | 32.0% | 0.6% | 1 of 22 |

The squared alarm ranks the scenes exactly like the one above it and catches 18 points less. Square the cut-off as well, and you get the old alerts back. The mistakes in the rare covered scenes suffer most.

</details>

**Try it yourself.** Add `--prevalence 0.10`. The run then works out the precision for a world in which one label in ten is wrong. What has to stay the same for that number to be true?

## W59 · Same alarm, other customers

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on this exercise.
> ```

The shop opens a stand at the station. Nine of ten customers there buy two things, and one buys three. Nobody wants to carry four. Most bills now look like these:

<!-- run: w59-look -->
Qwen is good at those. The alarm comes along, and nobody touches its cut-off. It rings when Qwen is less than 30% sure of a total, because that made it ring for 20 of 100 practice bills. At home it catches 36% of the wrong totals, its **recall**, and 94% of its alarms point at a wrong total, its **precision**.

**Your move.** Write `rates(rings, wrong, weight)`. We don't need new bills for the stand. We take the ones at home and give each a **weight**: two-line bills come by more often, and four-line bills not at all.

- `rings` and `wrong` have a true or false for each total.
- `weight` says how often each total comes by.

Return recall, the false alarm rate (the share of the *right* totals that ring) and precision, in this order, all of them weighted.

<!-- write: rates -->
<details><summary>Hint</summary>

Wherever you would count totals, add up their weights instead. `rings & wrong` marks the wrong totals that ring.

</details>

Textbooks know what happens at the stand. Recall and the false alarm rate belong to the alarm, so they stay. But wrong totals get rarer, and the same false alarms weigh more.

**Your move.** Write the textbook's `forecast(recall, false_alarms, wrong)`. If a share `wrong` of all totals is wrong, what is the precision?

<!-- write: forecast -->
<details><summary>Hint</summary>

Imagine 1,000 totals. How many of the wrong ones ring? And how many of the right ones?

</details>

**Make a prediction first:** at the stand, only 8% of the totals are wrong. Your formula leaves recall at 36% and lets precision fall to 58%. What will Qwen's alarm do?

```bash
python -m research_track.blocks.B12.w59
```

<!-- run: w59-test -->
**Your formula takes something for granted about the wrong totals at the stand. What?**

<details><summary>Help - how should I interpret this?</summary>

![Your forecast as lines, and what the alarm did as dots](figures/W59.png)

| | Wrong totals | Recall | Precision |
|:--|--:|--:|--:|
| At home | 50% | 36% | 94% |
| At the stand, your forecast | 8% | 36% | 58% |
| At the stand, Qwen's alarm | 8% | 12% | 91% |

The alarm didn't start to cry wolf. It went quiet: recall falls from 36% to 12% [10, 14], and your formula had left it alone.

The formula assumes that only the *number* of wrong totals changes. Throw out wrong totals at random, and it's exactly right. But at the stand they're also of another kind. Look at recall by length: 5% of the mistakes on two lines ring, 14% on three and 51% on four. On short bills Qwen makes fewer mistakes, and it makes them with less doubt. At the stand, those are the mistakes that are left.

Doctors know this as the **spectrum effect**: a test that was tuned on very ill patients in a hospital misses the mild cases in the street. When somebody tells you the recall of an alarm, ask on which cases.

And precision? It looks as if it stayed, at 91% instead of 58%. Don't lean on that. We have 1,944 right totals with two lines, and not a single one rings. If one did, precision would be 87%, and with four it would be 78%. Our interval of [87, 95] doesn't know that. It draws from the same totals again and again, and none of them rings.

</details>

### And now everybody has a voucher

Next week each customer brings a voucher for 5, 10, 15 or 20 euros. It stands on the bill as one more line, and Qwen has to take it off.

**Make a prediction first:** Qwen gets ⟦n⟧% of these totals right. Will the alarm ring more often than before?

```bash
python -m research_track.blocks.B12.w59 --voucher
```

<!-- run: w59-voucher -->
<details><summary>Help - what does Qwen do with the voucher?</summary>

⟦example⟧

⟦Mostly it forgets it: 43% of its answers are the sum without the voucher, and only 9% take it off. When it forgets the voucher, it's 90% sure. ... Nine of ten totals are now wrong, and the alarm rings less/more often. Precision is 97%, which would look great in a report. Recall is 20%.⟧

**Do the two changes add up?** ⟦At home recall is 38%. The stand takes away 30 points and the voucher 18, so together they should leave less than nothing. In the table, it's 4%. Recall can't fall below zero, so points don't add up. Shares come closer: the stand leaves a fifth of the recall and the voucher half, and a tenth of 38% is 4%.⟧

</details>

**Can you repair it?** Move the cut-off, so that the alarm rings for 20 of 100 of the *new* customers. You need no right answers for that, only their bills. For which of the two changes will it help?

```bash
python -m research_track.blocks.B12.w59 --repair
```

<!-- run: w59-repair -->
<details><summary>Help - what did we get?</summary>

⟦reading: at the stand, recall goes to x%; for the voucher it stays at y%, because the confident mistakes are at the bottom of the queue. A cut-off can move, but it can't change the order.⟧

</details>

**Break it.** This version counts every stored total once, whoever the customers are. What does it say about the stand?

<!-- run: w59-broken -->
<details><summary>Help - what should I see?</summary>

⟦Nothing changes: recall and precision at the stand are the same as at home, to the digit. The same bills give the same counts, whoever buys. If a check on new customers comes back without any change at all, look for the line that forgot them.⟧

</details>

**Try it yourself.** Write the bill in German, or as a sentence (*I buy a lamp for 34, a chair for 57 and a rug for 28*). Which will hurt the alarm more? Then change the stand. What if one customer in twenty does buy four things?

<!-- run: w59-yours -->
<details><summary>What we got</summary>

⟦sentence, German⟧ In W26 the Patchscope fell from 79% to 26% of the capitals when we worded its question in another way.

If one customer in twenty buys four things, recall is 29%, and not 12%. These bills are rare, but almost half of all mistakes are on them, and they're the ones that ring. So our stand is an extreme case, and we chose it.

We wrote the German ourselves, and no fluent reader has checked it.

</details>

**What this doesn't show.** The stand is made of our own bills, with other weights. Real customers at a station may differ in more than the number of things they buy. And each change is one example of its kind: another voucher, another language or another sentence could do something else.

### Bonus · The same question in the toy model

Now we change how the labeler is scored, one thing at a time: Spanish labels (*taza*, *sin taza*) instead of English ones, or another question (is there a cup *anywhere* in the scene?).

**Make a prediction first.** The labels get translated, and every decision stays the same. Can the score fall?

```bash
python -m research_track.blocks.B12.followup --week W59
```

<details>
<summary>See what each change does</summary>

| Scored with | Cup at the front | Cup anywhere |
|---|---:|---:|
| English labels, English scorer | 36 of 64 | 50 of 64 |
| Spanish labels, English scorer | 0 of 64 | 0 of 64 |
| Spanish labels, scorer that knows both | 36 of 64 | 50 of 64 |

The scorer couldn't read Spanish. That's a fault in the test, not in the labeler. The other question changes which labels are right, so its column belongs to another claim: for the front, the four-view labeler wins by 44 points [38, 48], and for a cup anywhere the two can't be told apart, −3 points [−19, +14].

</details>

**Try it yourself.** Run it with `--prevalence 0.10` and with `--prevalence 0.50`. Which numbers move, and which stay?

## W60 · Defend the claim

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on the two exercises.
> ```

This is what's on the table after four weeks:

> When Qwen adds up a short bill, a wrong total has more doubt than a right total of the same bill in 69 of 100 pairs.

An examiner sits across from you and wants it to fall. The rules are simple. She raises an objection. You say whether the claim survives, before you run anything. Then the test of W56 decides: does a wrong total still have more doubt than a right total of the same bill? If the interval reaches 50 of 100 pairs, a coin flip, she wins the round and you change the claim.

We didn't know who would win them all. We wrote down our bets before we ran the rounds, and you'll find each one next to its result.

### Round 1 · "I can see that with my own eyes"

> Some orders are harder than others. Look at the last price: a large one trips Qwen up. I can see that from the bill, so what do I need its doubt for?

That's a new rival, and holding the bill fixed doesn't stop it, because another order has another last price. So hold the last price fixed as well. If the doubt is only a reaction to the last price, nothing should be left of it.

**Your move.** Write `with_rival_fixed(doubt, wrong, bill, rival)`. It's your test from W56 with one more condition. `rival` has one value per total, here the last price. Compare a wrong total with a right one only if they come from the same bill *and* have the same rival value. Return the share of wins for each bill that has such a pair.

<!-- write: with_rival_fixed -->
<details><summary>Hint</summary>

Next to the table of differences in doubt you need a second table: which pairs have equal rival values?

</details>

**Make a prediction first:** how often does the last price pick out the wrong total all by itself? And what is left of Qwen's doubt when it can't use the last price?

```bash
python -m research_track.blocks.B12.w60 --round 1
```

<!-- run: w60-round-1 -->
<details><summary>Who won?</summary>

You did, and she has a point. Some bills have no fair pair and drop out. On the 349 that are left, the wrong total has more doubt in 66 of 100 pairs, and with the last price held fixed it's still 65 [60, 69]. (We had bet on 60 to 67.) So the doubt isn't just a reaction to the last price.

But the last price by itself picks out 64 of 100. You read it off the bill, and you're nearly as good as Qwen's doubt. Remember that for the end of this week.

</details>

### Round 2 · "Anybody would doubt that number"

> Some totals just look odd. Any language model would doubt them, even one that can't add. Show me that Qwen's doubt has anything to do with adding.

Two others read the totals that Qwen wrote. SmolLM2 is a smaller model that can hardly add. And Qwen itself reads them once more, with nothing on the bill.

```bash
python -m research_track.blocks.B12.w60 --round 2
```

<!-- run: w60-round-2 -->
<details><summary>Who won?</summary>

⟦You. Both are at a coin flip (we had bet on 46 to 54), and SmolLM2 gets n% of these bills right. The number itself isn't odd. It takes Qwen, and it takes the bill.⟧

</details>

### Round 3 · "One small model, one prompt"

> You tested one model with half a billion weights. And you always begin with the same bill, already added up.

Before each question, Qwen sees one worked bill: a spoon for 12, a glass for 47 and a mat for 25, which makes 84. Now it's a fork for 8, a plate for 61, a cup for 30 and a jug for 9. And we let another model add up 1,200 of our bills and gave it the same test on its own mistakes: Qwen3-1.7B, which is larger and newer.

```bash
python -m research_track.blocks.B12.w60 --round 3
```

<!-- run: w60-round-3 -->
<details><summary>Who won?</summary>

You did. ⟦Another worked bill gives n of 100 pairs [a, b]⟧, and Qwen3 gets ⟦69 [66, 72] on 350 bills⟧. (Our bets were 60 to 70, and 60 to 75.) The claim now covers two models. They come from the same family, though, so don't stretch it to *language models*. Our forecast of at least 80 was first meant for Qwen3, by the way. It's wrong there, too.

</details>

### Round 4 · "Somebody else knows better"

> You say that it *knows*. Then the model that wrote a total should be the best judge of it. Let a better one read the same totals.

```bash
python -m research_track.blocks.B12.w60 --round 4
```

<!-- run: w60-round-4 -->
<details><summary>Who won?</summary>

⟦She did. Qwen3 reads the same totals and doubts the wrong one more in 88 of 100 pairs. (We had bet on 85 or more.) It didn't write them and has never seen Qwen's state. So "it knows" has to go. Qwen's doubt is a weak sign of a mistake, and a better adder's doubt is a strong one. If you want an alarm, ask somebody who can add.⟧

</details>

### Round 5 · "Another order is another question"

> You keep changing the question. Leave the lines where they are. Let Qwen answer twenty times, and compare its right totals with its wrong ones.

So far Qwen always wrote its most likely digit. Now it rolls dice: a digit with a probability of 30% comes up three times out of ten. Some of the twenty totals are right and others wrong, and the prompt is the same to the letter.

This was the round we were least sure about. We bet that the claim survives, with 60 of 100 pairs. We believed that the doubt says something about this very total, and not only about how hard the question is.

```bash
python -m research_track.blocks.B12.w60 --round 5
```

<!-- run: w60-round-5 -->
<details><summary>Who won?</summary>

⟦reading⟧

</details>

### Round 6 · "What does your average hide?"

> 69 of 100 is an average over all your bills. Show me every length. And your test needs a bill that Qwen gets right in some other order. How many of its mistakes does that leave out?

**Make a prediction first:** where is the claim weakest, with two, three or four lines? And does it survive there if you hold the last price fixed as well, as in round 1?

```bash
python -m research_track.blocks.B12.w60 --round 6
```

<!-- run: w60-round-6 -->
<details><summary>Who won?</summary>

She did, twice. With four lines, the wrong total has more doubt in 59 of 100 pairs, and with the last price held fixed in 55 [47, 63]. For all we know, that's a coin flip. It hurts, because four lines is where Qwen makes most of its mistakes. With three lines the claim holds: 71, and 69 [64, 74] with the last price held fixed. With two lines it's 86, but another order always has another last price, so we can't run the second test.

And the test never looks at a bill that Qwen gets wrong in every order. With three lines it sees 64% of the wrong totals, and with four 27%. No run can fix that, because there's no right total to compare with.

So the claim shrinks: *three lines, and only bills that Qwen gets right in some orders and wrong in others*. We could have known. Our pilot on 300 other bills had given the same 71 and 59, and we had only looked at the average.

</details>

### Round 7 · Your turn

Now you're the examiner, and the claim is about bills with three lines. Find something that could explain the doubt and that anyone can read off the bill or the total, without asking Qwen and without adding up. Write it as `my_rival(lines, total)`. It returns a number, or a true or false. If it takes only a few values, you also see the test on each part of the bills.

Say first what should happen if your rival is right.

<!-- run: w60-yours -->
<details><summary>Some that we tried</summary>

| Rival | On its own | Qwen's doubt on the bills that are left | ... with the rival held fixed |
|:--|--:|--:|--:|
| The largest price comes last | 59 | 71 | 72 [68, 76] |
| The smallest price comes first | 61 | 71 | 70 [66, 74] |
| The total ends in 0 | 52 | 71 | 71 [67, 74] |
| How long the last word is | 52 | 70 | 68 [64, 72] |

None of them explains the doubt away. The first two do point at wrong totals, which is round 1 again: a bill that ends with its largest price is harder.

You may have tried the total itself. Then nothing is left to compare, because a right and a wrong total of one bill are never the same number. You can't hold fixed what you're asking about.

</details>

**Break it.** This version holds the last price fixed and forgets the bill. What does it make of the claim?

<!-- run: w60-broken -->
<details><summary>Help - what should I see?</summary>

The claim has never looked better: 92 of 100 pairs, with a narrow interval. You've seen that number before, in W56, for any two bills. The new rival is held fixed, but the old one is free again, because long bills are compared with short ones. Even the 98 at the end aren't bills. They're the prices from 2 to 99.

When a control makes your claim much stronger, look for what it stopped controlling.

</details>

### What is left

Write the claim down as you'd defend it today, in one sentence. Name the bills, the comparison and the limit.

<details><summary>Ours, written down at 12:08 on 27 December 2026</summary>

> Qwen2.5-0.5B adds up bills with three lines. When it gets a bill right in one order and wrong in another, the wrong total has more doubt than the right one, also if both orders end with the same price.

</details>

There's a catch. We chose the three lines *after* we had seen the results. Try enough lengths, and one of them looks good. So these bills can't confirm the sentence. We froze it, and only then asked Qwen about 400 new bills with three lines. None of them has the prices of an earlier bill. If the interval reaches 50, with or without the last price held fixed, the claim falls.

**Make a prediction first:** the old bills gave 71, and 69 with the last price held fixed. What will the new ones give?

```bash
python -m research_track.blocks.B12.w60
```

<!-- run: w60-claim -->
**W56 began with a forecast that failed. What did we do differently this time?**

<details><summary>Did it hold?</summary>

![One dot per new bill: doubt about a right and a wrong total](figures/W60.png)

⟦It held: n of 100 pairs [a, b] on n bills, and n [a, b] with the last price held fixed. Our bets were 68 to 74 and 64 to 74.⟧ This time we had a first run to base the forecast on, we had said beforehand what would sink the claim, and nobody had seen the new bills.

It's a smaller claim than *Qwen knows when its total is wrong*. But you know what it says, and you've seen it survive. We claim nothing about bills with four lines, or about those that Qwen gets wrong in every order.

Each dot is a new bill, in the first order that Qwen gets right and the first that it gets wrong. Above the line, Qwen has more doubt about the wrong total. The ring marks the bill that hurts most: ⟦41 + 26 + 13 = 70, and Qwen is 100% sure. Turn the lines around, and it writes 80, which is right, and is only 83% sure.⟧ A claim about ⟦71⟧ of 100 pairs has room for such bills. A claim that Qwen *knows* has none.

</details>

**Try it yourself.** Can you find another bill like our counterexample? The cell first shows the mistakes on the practice bills that Qwen was surest of. What do they have in common? Then type a bill of your own.

<!-- run: w60-hunt -->
<details><summary>What we found</summary>

Look at 2 + 81 + 22 = 103. Qwen is 100% sure, and it has left out the 2. For a bill with the other two lines, 103 is right. 6 of these 42 mistakes are of this kind, and 19 are off by exactly ten, as if a ten wasn't carried or was carried once too often. ⟦Our counterexample is one of those.⟧

⟦That fits the voucher in W59, which Qwen forgot without much doubt.⟧ Its doubt is about the sum it did. If that was the sum of another bill, it has nothing to doubt. So hunt with a small price among large ones: ⟦what our bill gives⟧

</details>

**What this doesn't show.** We chose the rounds ourselves, and an examiner who wants the claim to fall would choose others. The new bills come from the same generator as the old ones: made up, in English, with whole prices below 100. And they were asked to one model only.

### Is it good for anything?

Suppose the shop can't check a single bill. Could the claim still help? Ask Qwen in all six orders, and keep the total that it doubts least.

**Make a prediction first:** with one order, Qwen gets ⟦42⟧% of the new bills right. What do you get out of six orders? And what if you ask only once, but sort the lines by price, the largest first?

```bash
python -m research_track.blocks.B12.w60 --use
```

<!-- run: w60-use -->
<details><summary>What is a weak signal worth?</summary>

| One total for each new bill | Right |
|:--|--:|
| One order, on average | ⟦42%⟧ |
| Six orders, the total it doubts least | ⟦55% [50, 59]⟧ |
| Six orders, the most common total | ⟦55%⟧ |
| ... and in a tie, the one it doubts least | ⟦57%⟧ |
| One order, all prices from large to small | ⟦54% [49, 58]⟧ |

⟦The claim is good for something. Keep the total that Qwen doubts least, and 55% are right instead of 42%. But that takes six questions, and a simple vote does as well. Sort the prices, and one question is enough.⟧

We only know this trick because an examiner told us to look at the last price. So be glad when somebody attacks your claim. The best attack on it can be worth more than the claim.

</details>

### Bonus · The same question in the toy model

Two labelers, A and B, face the same scenes, and nobody tells you which is which.

**Make a prediction first.** Which of the four columns would you use to decide who finds the cup at the front? Choose before you run it.

```bash
python -m research_track.blocks.B12.followup --week W60
```

<details>
<summary>See who was who</summary>

| | All | Background agrees | Background reversed | Covered scenes |
|---|---:|---:|---:|---:|
| A | 98.1% | 98.1% | 98.1% | 90.9% |
| B | 54.1% | 100.0% | 8.1% | 50.0% |

A averages four views, and B is the labeler that reads the background. Add `--reveal` to check. B wins where the background agrees, which is the strongest counterexample to "A is always better". The reversed twins decide.

</details>

**Try it yourself.** Run it with `--seed 17`. Which part of your sentence survives other scenes?
