# What would you defend?

Take one claim that sounds harmless: *Qwen knows when its total is wrong.* In these five weeks you'll narrow it, turn it into a decision, make it cheap, carry it to other customers, and defend what's left against an examiner who wants it to fall.

| Week | What you'll do |
|:--|:--|
| W56 | Find the rival explanation, and write the test that separates the two. Then look inside Qwen, where its two answers part ways |
| W57 | Turn the claim into an alarm for somebody with little time, and count euros instead of mistakes |
| W58 | Store the model in fewer bits, and find out which of your tests notices when it breaks |
| W59 | Send the alarm to other customers without touching its cut-off |
| W60 | Answer the examiner, then attack the claim yourself |

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is a small chat model. We give it short bills with two to four things on them, at whole prices from 2 to 99 euros. It answers with the total and nothing else. Four things to know before you start:

- **The calculator.** We can add up every bill ourselves, so we always know which totals are wrong. That's why we use bills. A real alarm would have no calculator, and here we can check the alarm.
- **Doubt.** Qwen gives each digit a probability, and one more to stopping after the last digit. Multiply them, and you have how sure it was of the whole total. **Doubt** is minus the logarithm of that. Papers call it the *negative log-likelihood*. If Qwen is 100% sure of a total, its doubt is 0, and at 50% it's 0.7. It costs nothing extra: Qwen works it out while it writes.
- **Two orders.** Turn the lines around, and the right total stays the same. Qwen's answer often doesn't. So we ask about every bill in more than one order.
- **How good Qwen is.** Not very. More than half of all its totals are wrong.

Cut-offs and the probe are set on *practice* bills. The results come from 1,800 other bills, the ones *at home*. At the end of W60 we ask 400 *new* ones, because by then we have changed the claim to fit what we saw. Ranges in brackets are 95% intervals over bills. They say nothing about other prompts, other prices or other models.

Work in the [exercises notebook](What-Would-You-Defend_exercises.ipynb) and compare with the [solutions notebook](What-Would-You-Defend_solutions.ipynb). We asked Qwen about every bill once and kept its answers in [answers.json](results/answers.json), so most cells take seconds on any CPU. A few cells run Qwen itself, live. Most of them take seconds. The map in W56 and the sample in W58 take about a minute, or two if your computer is busy. For those you need about 4 GB of free memory. The code never downloads anything. If Qwen isn't on your computer yet, get it once (1 GB):

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
```

You can also ask the models everything again. With a GPU, the first command takes about 12 minutes and 3 GB. The second needs 5 GB and should take about 3 minutes. (We've only run its first half on a GPU.) It also puts all the answers into one file.

```bash
python -m research_track.blocks.B12.collect                    # Qwen2.5 and SmolLM2
python -m research_track.blocks.B12.collect --larger --save    # Qwen3-1.7B, for W60
```

Our own file comes from one such run, with two exceptions. W60 says how we got Qwen3's part. And we copied the states at the end of W56 later, on a CPU.

After each week, this guide has an optional bonus, which isn't in the notebooks: the same question in a **toy model** that needs only NumPy and a second. A small labeler has to say whether there's a cup at the front of a scene. For each of 160 generated scenes it sees one reading of the front and a cue from the background. Each scene comes as two *twins* with the same front. In one the background agrees with it, and in the other it says the opposite.

```bash
python -m research_track.blocks.B12.followup --week W56
```

## W56 · Does Qwen know when its total is wrong?

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 30 minutes on the three exercises, and about 75 minutes on the whole week.
> ```

Let Qwen add up the same bill twice. Only the order of the lines changes.

```bash
python -m research_track.blocks.B12.w56 --ask
```

<!-- run: w56-ask -->
```text
frame: 11
mirror: 56
ladder: 82
Total: 149   (78% sure)

mirror: 56
frame: 11
ladder: 82
Total: 200   (33% sure)
```

Same things, same prices, two totals. At least one of them is wrong. We can also read off how sure Qwen was. Does it know which one?

This is the first bill with three lines in our file that Qwen gets right in one order and wrong in another. We didn't pick it for how sure Qwen was.

### How sure is Qwen?

Where does a number like *78% sure* come from? Before Qwen writes a digit, it gives every token it knows a score. Softmax turns these scores into probabilities, and Qwen writes the most likely token. After the last digit it does the same once more, and ends its turn.

**Your move.** Write `digit_doubts(logits, tokens)`.

- `logits` has one row for each token that Qwen wrote, with the scores just before it.
- `tokens` holds the ids of these tokens: the digits, and then the end of the turn.

Return the doubt of each token, which is minus the logarithm of the probability that Qwen gave it. Add them up, and you have its doubt about the whole total.

<!-- write: digit_doubts -->
<details><summary>Hint</summary>

A row of scores can hold any numbers, and they don't add up to 1. `torch.log_softmax` turns them into log-probabilities. Then pick one entry from each row.

</details>

Now use it on a bill of your own. Qwen adds it up in every order. Can you find a wrong total that it's sure of?

<!-- run: w56-own-bill -->
```text
The bill         Total       Doubt, token by token  Together   Sure
21 + 33 + 9         63            0.74  0.00  0.00      0.74    48%            right
33 + 9 + 21        145      0.86  0.11  0.05  0.00      1.02    36%   wrong, it's 63
21 + 9 + 33         55            0.74  0.67  0.00      1.41    24%   wrong, it's 63
9 + 33 + 21         63            0.09  0.01  0.00      0.10    90%            right
33 + 21 + 9         53            0.64  0.01  0.00      0.64    53%   wrong, it's 63
9 + 21 + 33         63            0.19  0.01  0.00      0.20    82%            right
```

Take any wrong total and any right one, and the wrong one usually has more doubt. We liked that, and made a claim: **Qwen knows when its total is wrong.**

**What else could make the wrong totals more doubtful?** Think of one other reason, and of a comparison where it would have to fail.

<details><summary>A rival, and a test</summary>

Long bills are hard. With two lines Qwen gets 97% of the totals right, with three 42% and with four only 11%. It could doubt every long bill, and know nothing about this one total. In a mixed pile of bills, both stories predict more doubt for the wrong totals.

So compare a wrong total with a right total *of the same bill*. If Qwen only doubts long bills, it has to guess here.

</details>

### The same bill, right and wrong

**Your move.** Write `same_bill(doubt, wrong, bill)`. All three have one entry per total.

- `doubt` is how much Qwen doubted the total.
- `wrong` is true if the calculator disagrees with it.
- `bill` is the number of the bill. The same number means the same lines in another order.

For each bill, compare every wrong total with every right one. The wrong one wins if it has more doubt, and a tie is half a win. Return the share of wins, one number per bill. Leave out the bills whose totals are all right or all wrong.

Why one number per bill? Six orders can give you nine pairs, and it's still one bill.

Later, your function also gets all the totals at once, as if they belonged to a single bill. That makes 11 million pairs, and a loop over them can take minutes. So compare all pairs of a bill in one step.

<!-- write: same_bill -->
<details><summary>Hint</summary>

If `a` and `b` are lists of numbers, `a[:, None] - b[None, :]` is a table with the difference of every pair.

</details>

Three other scores take the same test as Qwen's doubt.

- **Counting the lines** is the rival in its purest form.
- **Asking it** means that we show Qwen its total and ask *Is this total right? Answer Yes or No.* Before it writes anything, we take its score for the next token *No* minus its score for *Yes*. The larger the difference, the more Qwen leans towards *No*. Even when *Yes* wins twice, it can win by more on one bill than on the other.
- The **probe** is a linear readout of Qwen's state just before the first digit, fitted on the practice bills to spot wrong totals.

For *any two bills*, we tell your function that all totals belong to one bill. Then it compares every wrong total with every right one.

**Make a prediction first:** a score that says nothing picks out the wrong total in half of the pairs, and a calculator in all of them. This is what we wrote down before we had compared a single pair:

> It still knows when I take the length away: put the same items in two orders, one that Qwen gets right and one that it gets wrong. The wrong one has the lower probability in at least 80% of these pairs.

What's your number? Which of the other three scores will come closest on the same bill?

```bash
python -m research_track.blocks.B12.w56
```

<!-- run: w56-test -->
<details><summary>What it prints</summary>

```text
The wrong total is picked out     any two bills   same bill   95% interval
Qwen's doubt                                 92          69       66 to 72
a probe on its state                         91          64       61 to 67
asking it                                    32          49       46 to 52
counting the lines                           87          50       50 to 50

6,794 totals for 1,800 bills. 6 more replies weren't a number.
471 bills have a right and a wrong total.
Right totals: 2 lines 97%, 3 lines 42%, 4 lines 11%.
Qwen was this sure on average: 2 lines 97%, 3 lines 62%, 4 lines 34%.
Qwen scores Yes above No as the next token for 6,794 totals.
Without the bills with two lines, its doubt gets 81 on any two bills.
```

</details>

**Counting the lines has two numbers. One of them is a result, and we fixed the other when we built the test. Which is which?**

<details><summary>Help - how should I interpret this?</summary>

![How often each score picks out the wrong total, for any two bills and for the same bill](figures/W56.png)

Give each of the 471 bills with both kinds of totals one vote. On average, Qwen's doubt picks out the wrong total in 69 of 100 pairs [66, 72]. That's better than a coin flip, so it isn't only about length. But we had promised at least 80, and that's wrong.

Why did the claim look so good before? Take any two bills. Count the lines, and you already pick out the wrong total in 87 of 100 pairs. Qwen's doubt gets 92. (Papers call this share the **AUROC**.) Most of what impressed us was *long bills are hard*. On the same bill, counting the lines gets exactly 50. That's no result. We built the test so that it has to.

The probe loses in the same way, from 91 to 64. But 64 isn't 50, and the probe was read before the first digit. So the *order* matters, too: some orders of a bill are harder than others. The same bill takes away the length, and not that. Keep it in mind for W60.

And asking it? *Yes* beats *No* for all 6,794 totals. Another token could beat both. We didn't let Qwen write a reply. How can we rank the totals if *Yes* always wins? By how much it wins. On average *Yes* wins by most on the longest bills, where Qwen is wrong most often. So the score gets 32 on any two bills. Turn the difference upside down and you get 68. On the same bill it's close to guessing either way up, at 49 [46, 52] in the original direction.

</details>

### Was 80 ever possible?

Imagine an honest Qwen. When it's 70% sure of a total, it's right seven times in ten. (Such a model is called **calibrated**.) What would it get on your test?

You can simulate that without asking it anything. Keep the doubts from our run, forget which totals were wrong, and draw the right total of each bill by lot. The surer Qwen was of a total, the better its chances.

There's a snag. At the start of this week, Qwen was 78% sure of one total and 33% sure of another, for the same bill. Together that's more than 100%, and at most one of the two can be right. To draw one answer for the whole bill we need chances that add up to at most 100%. If several orders gave the same total, we first average how sure Qwen was of it. Then we try two ways of cutting the chances down.

So our simulated Qwen is “honest” about these adjusted chances. We still score each order with its original doubt. The two can differ.

- **Cut by the same factor.** If the chances of a bill's totals add up to more than 100%, shrink them all by the same factor until they don't.
- **Dice thrown again.** Throw a die for each total. If Qwen was 78% sure of it, it comes out right 78 times in 100. Start over while more than one of them is right.

**Make a prediction first:** what does the honest Qwen get on any two bills, and what on the same bill?

```bash
python -m research_track.blocks.B12.w56 --honest
```

<!-- run: w56-honest -->
<details><summary>What it prints</summary>

```text
The wrong total is picked out                 any two bills   same bill
Honest, cut by the same factor                           85          58
Honest, dice thrown again                                89          68
The real Qwen                                            92          69

The honest ones are averages over 20 simulated worlds.
```

</details>

**So who got the forecast wrong, Qwen or we?**

<details><summary>Help - what does this say about our forecast?</summary>

We did. In our simulation, an honest Qwen gets 58 or 68 on the same bill, depending on how we cut its chances down. The real one gets 69. Qwen is often nearly as sure of one order as of another, and then even honest doubts can't tell you much. So "at least 80" was a careless promise. A first small run gives you the doubts, and we should have thrown these dice *before* we wrote it down.

It's a simulation and no limit. A calculator has better doubts and gets 100.

Is Qwen honest, then? No. With three lines it's 62% sure on average, and right 42% of the time. It's much too sure of itself. Our test doesn't notice, because it only asks which of two doubts is larger.

</details>

**Why does it matter how we cut?** Can two honest models with the same doubts score differently? Try it by hand for a bill with just two totals, one at 78% and one at 33%. Say one of them is right. How often is it the surer one if you cut by the same factor? And if you throw again?

<details><summary>Answer</summary>

Cut by the same factor, and the odds stay 78 to 33. Divide 78 by 78 + 33. The surer total is right 70 times in 100.

Throw again. The chance of accepting the surer total alone on one throw is 0.78 × 0.67 = 0.5226. The other way round, it's 0.33 × 0.22 = 0.0726. We throw again if both win. If neither wins we have no right answer to compare with a wrong one on this bill. We asked about bills where exactly one wins, so divide 0.5226 by 0.5226 + 0.0726. Now the surer total is right 88 times in 100.

So the same doubts fit two honest models, and our test gives them different scores. "What would an honest model get?" has no single answer until you say how 78% and 33% become chances for one bill.

</details>

**Rewrite the claim.** What would you take back, and what would you keep? Write one sentence before you open ours.

<details><summary>Ours</summary>

> Pick uniformly from the short bills that Qwen got right in one order and wrong in another. Then pick uniformly from that bill's pairs of a right and a wrong total. Qwen doubts the wrong total more in about 69 of 100 such pairs.

We take back "at least 80", and the word "knows" is on thin ice.

**What this doesn't show.** It's one small model, one kind of question and whole prices. The 92 depends on the mix of bills: without the ones with two lines, it's 81. The interval says how much the number would move with other bills of the same kind. It says nothing about larger models. (*[Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)* asks them the same question.)

</details>

**Break it.** This version asks whether the wrong total has *at least as much* doubt as the right one. That sounds like the same thing. Which row of the table changes most?

<!-- run: w56-broken -->
<details><summary>What it prints</summary>

```text
The wrong total is picked out     any two bills   same bill   95% interval
Qwen's doubt                                 92          69       66 to 72
a probe on its state                         91          64       61 to 67
asking it                                    32          49       46 to 52
counting the lines                           87         100     100 to 100
```

</details>

<details><summary>Help - what should I see?</summary>

Counting the lines jumps from 50 to 100 on the same bill. All orders of a bill have the same number of lines, so every pair is a tie, and now every tie is a win. Qwen's doubt hardly moves, because it almost never ties. So you'd conclude that counting the lines is a perfect alarm.

That's what the row is for. Always run a score that's the same for both totals. If it doesn't get 50, your test is broken.

</details>

**Try it yourself.** You don't have to use the whole total. Is Qwen's doubt about the last digit alone a better sign, or its doubt about the first?

<!-- run: w56-yours -->
<details><summary>What we got</summary>

The last digit alone gets 66 on the same bill, nearly as much as the whole total. The first digit gets 57. On any two bills it's 89 and 81. So if you want to know *whether* a total is wrong, listen to the last digit. Whether it's *badly* wrong is another question, and W57 asks it.

</details>

### Where do the two orders part ways?

One more look at our first bill. In one order Qwen wrote 149, and in the other 200, so somewhere inside Qwen the first digit became a 2. In W01 you swapped one state of GPT-2 and followed the hour from block to block. That was **activation patching**. Do it again here: copy states from the right order into the wrong one. If the 1 comes back, those states mattered.

**Your move.** Write `copy_states(source, where)`. It returns a **hook**, a function that PyTorch calls with `(block, inputs, states)` when a block of Qwen has finished. What the hook returns takes the place of `states`.

- `states` is `[copy, position, width]`: the wrong order, several times, so that we can try many places at once.
- `source` is `[position, width]`: the right order, after the same block.
- `where` is `[copy, position]`, and true where a state should be replaced.

<!-- write: copy_states -->
<details><summary>Hint</summary>

Define `hook(block, inputs, states)` inside your function, and return it without calling it. `where[:, :, None]` lines up with `states`, and `torch.where` picks each entry from one of two tensors.

</details>

**Make a prediction first:** after each of Qwen's 24 blocks you can copy the lines of the bill, the words after them, or the last position, where Qwen is about to write. Which of these copies brings the 1 back early on, and which one late? After which block does that change?

<!-- run: w56-map -->
The notebook draws a map here, with one field for each state that you can copy. Ours is further down, under *Help - how should I interpret this?* A blue field means that this copy made a 1 more likely. That's one bill. Now do the same for 112 pairs of orders from 57 bills, with whole groups of states at once. (All these bills have three lines. The two orders line up token by token, and their totals are equally long and start with different digits. As a control we also copy from other bills of the same shape, once where Qwen writes the wrong digit first and once where it writes the right one. Of our pairs with three lines and different first digits, about one in five has all that.)

```bash
python -m research_track.blocks.B12.w56 --inside
```

<!-- run: w56-inside -->
<details><summary>What it prints</summary>

```text
Our first bill: 200 is wrong, 149 is right. Copy states from the right order into the wrong one,
after block 1, after block 2, ... and after block 24. Which first digit does Qwen write each time?

the first line                                  999111111111111122222222
the second line                                 111111222111111122222222
the third line                                  222222222222222222222222
the whole bill                                  111111111111111122222222
everything in between                           222222222222222222222222
the last position                               222222222222222211111111
whole bill, from a bill with the wrong digit    222222222222221122222222
last position, from a bill with the wrong digit 222222222222222222222222
last position, from a bill with the right digit 222222222222221111111111

112 pairs from 57 bills. How often does the right first digit come back? In percent, as an average over bills:

After block                                         1    6   12   14   15   16   17   18   20   24
the first line                                     25   22   10   11   11    9    6    1    1    0
the second line                                    30   30   47   50   43   39    6    2    2    0
the third line                                     23   24   38   35   21   22    2    0    0    0
the whole bill                                    100  100   92   90   46   41    8    3    3    0
everything in between                               0    0    5    4    3    3    4    5    0    0
the last position                                   0    0    6    8   60   56   94   96   98  100
whole bill, from a bill with the wrong digit        0    2    4    6   17   18    5    7    8    0
last position, from a bill with the wrong digit     0    0    3    8   32   29    3    1    0    0
last position, from a bill with the right digit     0    1    7   11   49   42   96   96   98  100

The 95% intervals over bills reach at most 12 points to either side.
Some of the bills we copy from serve several pairs. Draw those at random too, and the 32 after block 15
(last position, from a bill with the wrong digit) could be anything from 15 to 52.
After block 16, that copy changes the first digit in 66 of the 112 pairs, to the right one or to another.
```

</details>

Perhaps any copy would shake Qwen enough to change its mind. Which lines of the table speak against that, and at which blocks?

<details><summary>Help - how should I interpret this?</summary>

![One state at a time for our first bill, and whole groups of states for all pairs](figures/W56-inside.png)

| The right first digit comes back, copied after block | 14 | 15 | 16 | 17 |
|:--|--:|--:|--:|--:|
| The whole bill | 90% | 46% | 41% | 8% |
| Everything in between | 4% | 3% | 3% | 4% |
| The last position | 8% | 60% | 56% | 94% |

These are averages over bills, so a bill with many pairs counts once. Up to block 14, copying the bill usually brings the digit back. From block 17 on, copying the last position does. In blocks 15 and 16 neither is clearly ahead. Copying the words in between hardly ever helps.

**What did we learn from the ends?** Nothing. Copy the whole bill after block 1, and Qwen simply reads the other order from there. After block 24, the last position already holds the answer. The news is where the change happens, and how sudden it is.

**Did we only shake Qwen?** Outside blocks 15 and 16, no. Copy from another bill where Qwen writes the *wrong* digit first, and the right one comes back in less than 10%. Within those two blocks, partly yes. After block 16, that copy into the last position changes more than half of the answers. And after block 15 it brings the right digit back in 32% [15, 52]. (Some of the other bills serve several pairs, so for this interval we drew them at random, too. That makes it wider.)

Now copy from a bill where Qwen writes the *right* digit first. From block 17 on, that works about as well as this bill's own state.

We had bet on this switch before we ran it, with another measure and on 131 pairs. The control came out higher than we'd bet.

**Careful with the lowest rows of the map.** After the first few blocks, copying a state is like retyping the bill. Put the 1 of 11 over the 5 of 56, and it reads 16 + 11 + 82 = 109, which starts with a 1 as well. That's why we copied all lines together.

So we know which states to copy, and after which block, to change the first digit. We don't know how Qwen adds.

</details>

**Your own claim, 20 minutes, in place of the bonus.** Take the claim that you brought from W55. (None yet? Use a number from any earlier week.) What else would give the same number? Hold it fixed, and look again. And what would an honest method get?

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
> You should spend up to 10 minutes on this exercise, and about 40 minutes on the whole week.
> ```

Qwen got both of these bills wrong:

<!-- run: w57-look -->
```text
chair: 80
pillow: 85
blanket: 94
Total: 369   (35% sure, wrong, it is 259)

fan: 3
stool: 83
Total: 85   (40% sure, wrong, it is 86)
```

In W56 they counted the same. The shop would disagree.

So let's put the claim to work. A shop lets Qwen add up its bills, and somebody can check 20 of every 100 by hand before they go out. An alarm decides which ones. Say what you promise in a way that others can check:

| | |
|:--|:--|
| Event | a wrong total goes out |
| Deadline | the moment the bill goes out. Qwen's doubt is ready as soon as it stops writing |
| Budget | 20 checks for every 100 bills, for every alarm |
| A false alarm costs | one check spent on a right total |
| A miss costs | **?** |

**What should a miss cost?** Look at the two bills again.

<details><summary>What our shop says</summary>

As many euros as the total is off, whoever ends up paying them.

</details>

An alarm is now only a way to sort the bills. Somebody starts at the top and stops after a fifth of the queue. In W56 you took Qwen's doubt apart. The last digit alone was nearly as good as the whole total at spotting wrong totals, and clearly better than the first digit. So should the shop listen to the last digit?

Compare all three with alarms that need no thought. Check nothing, and 14.7 euros are lost per bill. Check everything, and nothing is lost. Two more never look at Qwen's doubt: check **the longest bills** first, the rival from W56, or check **the largest totals** first. And imagine a **detective**. She knows exactly which totals are wrong, but not by how much, so she draws lots among the wrong ones.

The queue has 1,200 bills, and about half of Qwen's totals for them are wrong. At 20 checks per 100 bills you get **240 checks** for this queue.

**Your move.** Write `euros_lost(doubt, off, checks)`.

- `doubt` has one entry per bill. The highest is checked first.
- `off` says by how many euros each total is wrong. Zero means that it's right. Assume there's at least one mistake in the queue.
- `checks` is the number of bills somebody can check in this queue.

Spend exactly `checks`, even when bills tie. In the experiment we draw lots before your function sees the scores. We use a fixed seed so everybody gets the same draw. If the test gives you a tie, you can keep the earlier bill or average over a fair draw. Either way, don't use `off` to decide.

A checked bill is put right, and all the others go out as they are. Return two numbers: the share of the wrong totals that were caught, which is called **recall**, and the euros that are still lost, divided by the number of *all* bills.

<!-- write: euros_lost -->
<details><summary>Hint</summary>

Sort the bills by doubt and take the first `checks` row numbers. In a copy of `off`, a checked bill costs nothing.

</details>

**Make a prediction first:** the last digit and the first digit each get 240 checks. Which one catches more wrong totals, and which one loses fewer euros? And can any alarm lose fewer euros than the detective?

```bash
python -m research_track.blocks.B12.w57
```

<!-- run: w57-test -->
<details><summary>What it prints</summary>

```text
1,200 bills, 240 checks allowed, 50% wrong. If nobody checks, 14.7 euros are lost per bill.

20 checks per 100 bills         wrong totals caught  euros lost per bill
doubt about the last digit                      36%                  8.9
doubt about the first digit                     33%                  6.9
doubt about the whole total                     37%                  6.7
the longest bills                               35%                  8.5
the largest totals                              32%                  7.0
the best possible                               40%                  2.5
the detective                                   40%                  8.8
at random                                       20%                 11.7

Last digit minus first digit: caught +3 points (+2 to +4), lost +1.9 euros (+1.4 to +2.7)
Longest bills minus whole total: caught -2 points (-3 to -1), lost +1.9 euros (+1.4 to +2.4)
Largest totals minus whole total: caught -6 points (-7 to -4), lost +0.3 euros (-0.3 to +0.8)
Detective minus largest totals: caught +8 points (+6 to +10), lost +1.8 euros (+1.2 to +2.6)

Which mistakes are they, and how many of them does each alarm find?
Mistakes of           mistakes   euros     last    first    whole  longest  largest     best
below 10 euros             29%      5%      44%      25%      32%      34%      28%       0%
10 to 99 euros             66%     68%      32%      33%      38%      35%      29%      53%
100 or more euros           5%     27%      40%      85%      68%      47%      92%     100%
```

</details>

**You may show the owner of the shop only one of the two panels. Which one?**

<details><summary>Help - how should I interpret this?</summary>

![Wrong totals caught, and euros still lost, against the number of checks](figures/W57.png)

The last digit catches more mistakes, 36% against 33%. And it loses 1.9 euros more per bill [1.4, 2.7]. **Better at finding mistakes, worse to use.**

The detective shows how far this goes. At 20 checks per 100 bills, nobody can find more mistakes than she does, and the largest totals find the fewest. Still, she loses 1.8 euros more per bill than they do [1.2, 2.6]. To her, a mistake of 1 euro is as good as one of 100.

The two digits find *different* mistakes. Start with the bills where Qwen doubts the last digit most, and you catch 44% of the mistakes below 10 euros. Start with its doubt about the first digit, and you catch only 25% of them. Now look at the other end of the table. Only 5% of the mistakes are off by 100 euros or more, but they make up 27% of the money. The first digit finds 85% of them, and the last digit 40%.

**Precision** wouldn't have told you either. That's the share of the alarms that point at a wrong total. When every alarm gets the same number of checks, it only depends on how many mistakes are found, just like recall. A score is only as good as what it counts. (In W05, a score that should have found good text preferred random words, as long as they repeated themselves.)

**And do you need Qwen's doubt at all?** Of the real alarms, its doubt about the whole total does best at both. But sort the bills by size, with the largest total first, and you find the fewest mistakes and lose hardly more money: 0.3 euros more per bill [−0.3, 0.8]. With our bills, we can't tell the two apart. All this alarm needs is the number that Qwen wrote. So when somebody offers you an alarm that reads a model's mind, let it compete with sorting by size first.

(All numbers are averages over six queues. Each has the same bills, as many with two lines as with three and with four. We cycle through the orders where Qwen gave a number, repeating an order when we run out.)

</details>

### What is a check worth?

So far a check was free. Now somebody has to be paid for it. For each price, we look up on the practice bills how many checks are cheapest, and then count the costs at home. All costs are in euros per bill: the checks, plus the mistakes that still go out.

**Make a prediction first:** is the best alarm the same at 5 euros a check and at 30?

```bash
python -m research_track.blocks.B12.w57 --prices
```

<!-- run: w57-price -->
<details><summary>What it prints</summary>

```text
One check costs (euros)             2      5     10     20     30     50
doubt about the last digit        1.6    3.7    7.0   12.3   14.4   14.7
doubt about the first digit       1.8    4.1    7.1   10.9   13.0   14.2
doubt about the whole total       1.4    3.4    6.3   10.4   12.6   14.3
the largest totals                1.9    4.7    8.6   10.6   11.6   12.7
check nothing                    14.7   14.7   14.7   14.7   14.7   14.7
check everything                  2.0    5.0   10.0   20.0   30.0   50.0

Checks per 100 bills
doubt about the last digit         80     65     60     45      5      0
doubt about the first digit        80     65     60     30     10      5
doubt about the whole total        65     65     50     30     15      5
the largest totals                 95     90     65     15     10      5
```

</details>

**Say you always check the 240 bills whose totals Qwen doubts most, 20 per 100. At which prices is that cheaper than checking everything, and at which is it cheaper than checking nothing?** You need two numbers: 14.7, and the 6.7 euros that still slip through.

<details><summary>Help - what did we find?</summary>

The best alarm changes with the price. While a check is cheap, the doubt about the whole total is best. It has 65 of 100 bills checked, and hardly a mistake goes out. Even the last digit beats the first now, because there's room for the small mistakes, too. Somewhere above 20 euros the largest totals take over. Only the big mistakes are worth a check then, and those are usually big numbers.

And with 20 checks for every 100 bills? Then Qwen's alarm costs a fifth of a check for each bill, plus the 6.7 euros that slip through. Using the rounded costs in the table, that's cheaper than checking everything above about 6.7 / 0.8 = 8.4 euros a check. And it's cheaper than checking nothing below about (14.7 − 6.7) / 0.2 = 40 euros a check.

</details>

**Break it.** The budget goes to the 240 bills with the highest scores. But what if the next bill has the same score as the last one we check? This version finds it unfair to stop there, and it checks that bill, too. Nobody draws lots. Which alarm wins now? And which two shares in the table are too high to be true?

<!-- run: w57-broken -->
<details><summary>What it prints</summary>

```text
1,200 bills, 240 checks allowed, 50% wrong. If nobody checks, 14.7 euros are lost per bill.

20 checks per 100 bills         wrong totals caught  euros lost per bill
doubt about the last digit                      36%                  8.9
doubt about the first digit                     33%                  6.9
doubt about the whole total                     37%                  6.7
the longest bills                               59%                  4.4
the largest totals                              32%                  6.9
the best possible                               41%                  2.4
the detective                                   40%                  8.8
at random                                       20%                 11.7
```

</details>

<details><summary>Help - what should I see?</summary>

The longest bills win by far. They catch 59% of the mistakes and lose only 4.4 euros. But half of the totals are wrong, so nobody can find more than 40% of the mistakes with 20 checks per 100 bills. Even the best possible alarm is over that now, with 41%.

All 400 bills with four lines have the same score. So the shop checks every one of them, a third of the queue instead of a fifth. The best possible alarm checks a few more as well, because many mistakes are equally large. For the alarms that use Qwen's doubt, few bills tie at this cut-off, so their numbers barely move. An alarm that rings more often finds more. So count the checks, and compare alarms at the same number.

</details>

**Try it yourself.** So far a miss cost the same, whoever paid for it. But a shop may only care about its own losses, the totals that are *too low*. Which alarm is best now, and what happens to the largest totals?

<!-- run: w57-who-pays -->
<details><summary>What it prints</summary>

```text
Euros lost per bill             either way  your price
doubt about the last digit             8.9         3.2
doubt about the first digit            6.9         4.0
doubt about the whole total            6.7         3.0
the longest bills                      8.5         3.5
the largest totals                     7.0         5.3
at random                             11.7         4.7
no checks                             14.7         5.8
```

</details>

<details><summary>What we got</summary>

The order turns around. The last digit now loses less than the first, 3.2 euros against 4.0. And the largest totals lose 5.3, which is more than checking at random (4.7).

Most of the huge mistakes are too high, and those are gone from the bill now. A total that's too low is a smaller number, so an alarm that starts with the largest totals gets to it last. Before, we couldn't tell this alarm from Qwen's doubt. That was because it finds one kind of mistake much better and the other much worse. So decide what a miss costs *before* you look at any alarm.

</details>

**Now write your own.** It gets the answers for a queue of bills and returns one score per bill. Can you lose fewer euros than Qwen's doubt about the whole total? Try as many as you like on the practice bills. We shuffle the queue and let the earlier bill win a tie. You get the same shuffle each time, so you can't improve an alarm just by running it again. When you've chosen one, add `final=True` and see what it does at home. Do that only once.

<!-- run: w57-yours -->
<details><summary>What we got</summary>

A mistake in a large total costs more, so we multiplied the doubt by the total: `part.doubt * part.said`. That loses 6.1 euros at home instead of 6.7.

Another idea hardly needs Qwen. Prices stop at 99, so three things can't cost more than 297. A total like the 369 at the start of this week is impossible, whatever Qwen thinks of it. Try `1000 * (part.said > 99 * part.lines) + part.doubt`, which puts such totals first. It loses 5.9 euros.

Don't trust our numbers too much. We tried 16 alarms, and we looked at home for all of them. The best of 16 is always a bit lucky. If you looked only once, your number is the better evidence.

</details>

**What this doesn't show.** We made up the costs, and whoever checks the bills makes mistakes, too. Half of these totals are wrong, which no shop would accept. With rarer mistakes, two alarms can differ much more in how many they catch. And Qwen's doubt is worth something here only because we didn't use the calculator.

**Your own claim, 20 minutes, in place of the bonus.** What does a wrong case cost, and who pays for it? Picture somebody who relies on your claim. Does your number count the expensive cases, or only the common ones?

### Bonus · The same question in the toy model

Here an alert is useful if it arrives within 10 seconds. In some scenes, something covers part of the front, whether there's a cup or not. A mistake in a covered scene counts ten points, and any other mistake one.

### Exercise (bonus) · Change who gets served first at fixed capacity

Build two queues of your own. One goes by the score alone, and the other puts covered scenes first. [Which alerts should a reviewer see first?](EXERCISE.md) has the task, a hint and a solution for `solve(scores, preferred, cutoff, slots)` in [exercise.py](exercise.py).

The guide's version puts either the ordinary or the covered scenes first, with 20 fast places and without a limit.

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

## W58 · Which test would notice a broken judge?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise, and about 40 minutes on the whole week.
> ```

Your alarm needs Qwen's doubt, so somebody has to keep Qwen in memory. With 32 bits for each weight, the matrices in its blocks take 1.43 GB. You'd like to run the alarm on the shop's till. If you could pack each weight into 4 bits, the same entries would fit in 0.18 GB. The trick is to round the weights first. That's called **quantization**.

The full Qwen still writes the totals, somewhere else. The rounded copy on the till is only the **judge**. It reads a finished total and says how much it doubts it. That takes one run of the model per bill, whatever the number of bits. Here we'll try the rounding and work out how much space we'd save. The code still uses 32-bit numbers.

How do you test a cheaper judge? The usual way is to plant mistakes. Take totals that are right, change one digit, and see whether the alarm rings. Here's a planted mistake, and below it one of Qwen's own.

<!-- run: w58-look -->
```text
Planted:
ladder: 82
mirror: 56
frame: 11
Total: 189   (it is 149)

Qwen's own:
kettle: 30
pillow: 87
blender: 56
Total: 133   (it is 173)
```

**Your move.** Write `round_weights(weight, bits)`. It gets one weight matrix, `[outputs, inputs]`, and returns it rounded.

With `bits` bits you can count from $-m$ to $m$, where $m = 2^{\text{bits}-1}-1$. That's 7 for 4 bits. Give each row its own step size, so that the largest weight in the row, positive or negative, becomes exactly $m$ or $-m$ steps. Round every weight to a whole number of steps. Return the rounded weights in their old units, not the numbers of steps.

<!-- write: round_weights -->
<details><summary>Hint</summary>

The step size of a row is its largest absolute weight, divided by $m$. Divide by the step, round, and multiply by the step again. `amax` with `keepdim=True` keeps one step per row.

</details>

We round the matrices in all 24 blocks with your function, and hand every judge the cut-off that made the full Qwen ring for 20 of 100 practice bills. The sizes below count the bits for the matrix entries alone. We'd still need the step sizes and Qwen's table of words.

**Make a prediction first:** at 8, 6 and 4 bits, how many of the planted mistakes will still ring? And how many of the same bills will ring if we leave Qwen's own total on them, which is *right*?

```bash
python -m research_track.blocks.B12.w58 --live
```

Your own judges read 16 bills that Qwen got right, each once with its own total and once with a planted mistake. That takes about a minute, or two if your computer is busy. The open circles in the figure are yours.

The lines and the last table come from our larger run. We took equally many bills of each length, one order of each, and left out two replies that weren't numbers. That gave every judge the same 1,198 totals by Qwen. The ranking compares a wrong total with a right one on *different* bills, as in the first column of W56. The last row gives us 20 checks per hundred bills.

<!-- run: w58-test -->
<details><summary>What it prints</summary>

```text
Each weight has                             32 bits           8 bits           6 bits           4 bits
packed matrix entries                       1.43 GB          0.36 GB          0.27 GB          0.18 GB
the alarm rings below                      30% sure         30% sure         30% sure         30% sure
planted mistakes that ring          100% [100, 100]  100% [100, 100]   100% [99, 100]    99% [98, 100]
Qwen's right totals that ring             2% [1, 4]        3% [2, 5]       8% [6, 10]     69% [66, 73]
all totals that ring                   20% [18, 22]     20% [17, 22]     32% [29, 34]     84% [82, 86]
wrong ranked above right               93% [92, 95]     93% [91, 94]     90% [88, 92]     77% [74, 79]
wrong totals found with 20 checks      38% [36, 40]     37% [35, 39]     35% [33, 38]     30% [28, 32]

Our full run: 1,198 totals by Qwen, 598 of them wrong, and 600 planted mistakes.
On the same bills, the ranking loses
0.5 points [0.1, 0.9] at 8 bits, 3.2 points [2.1, 4.4] at 6 bits, 16.5 points [14.0, 19.2] at 4 bits.
```

</details>

**You can keep only one row of that last table to watch your judge. Which one?**

<details><summary>Help - how should I interpret this?</summary>

![What rings at the old cut-off, against the bits per weight](figures/W58.png)

The planted mistakes say that all is well. (The table rounds to whole percentages. Even at 32 bits one of the 600 slips through.) Qwen's right totals, on the very same bills, tell another story. At 32 bits hardly any of them ring, and at 4 bits it's 69 of 100.

An alarm that always rings catches every planted mistake. So a **known positive** can only tell you that an alarm still rings. You also need a **known negative**, a case where it must stay quiet. Before you trust a test, ask what a broken tool would get.

Which row would we keep? *All totals that ring*. It needs no calculator, so you can watch it every day in a real shop. We set the cut-off so that 20 of 100 practice bills ring. When 32 of 100 ring, somebody should have a look at the judge, even if nobody knows which totals are right.

What broke? At 8 bits, hardly anything, and we'd need a quarter as many bits for the weights. At 6 bits it's mostly the scale. Wrong totals still rank above right ones in 90 of 100 pairs, but three of four doubts went up, and the old cut-off no longer fits. A cut-off is a promise about one judge. At 4 bits the order suffers as well.

</details>

### What would a fair planted mistake look like?

A changed digit is an easy target. We planted them on bills that Qwen got right, which are mostly the short ones, and any digit could change. For some you don't even need a judge: prices stop at 99, so a total above 99 for each line is impossible.

So let's plant something harder. Take the bills that Qwen got *wrong*. Write a total under each that's just as far off, on the other side of the right one. If Qwen wrote 10 too many, we write 10 too few. It's the same bill, the same size of mistake and the same number of digits. (For about one bill in seven the new total would be zero or negative, or have a different number of digits. We leave those out.)

**Make a prediction first:** under these 514 bills we write three totals, one after the other: the planted one, Qwen's own wrong one, and the *right* one. How many of 100 ring, for each of them?

```bash
python -m research_track.blocks.B12.w58 --kinds
```

<!-- run: w58-kinds -->
<details><summary>What it prints</summary>

```text
What rings?                         totals  a rule: above 99 a line  32 bits   8 bits   6 bits   4 bits
On bills that Qwen got right
  one digit changed at random          600                      17%     100%     100%     100%      99%
  its own total, which is right        600                       0%       2%       3%       8%      69%
On bills that Qwen got wrong
  as far off, on the other side        514                       0%     100%     100%     100%     100%
  its own total, which is wrong        514                       1%      36%      35%      55%     100%
  the right total                      514                       0%      96%      96%      93%     100%

The 95% intervals reach at most 4 points up or down.
```

</details>

**What does this alarm really ring for?**

<details><summary>Help - what does it ring for?</summary>

| Under the 514 bills that Qwen got wrong | ring (32 bits) |
|:--|--:|
| as far off, on the other side | 100% |
| Qwen's own wrong total | 36% |
| the right total | 96% |

Our harder mistakes weren't harder at all. At 32 bits every single one rings. But of Qwen's own, on the same bills and just as far off, only 36 of 100 do.

And the *right* total rings for 96 of 100 of these bills. Didn't only 2 of 100 right totals ring in the figure? Those were totals that Qwen had written itself. These are right, too, but Qwen had written something else. So on these bills the alarm doesn't separate wrong totals from right ones. It separates the totals that Qwen didn't write from the ones that it did. As long as every total comes from Qwen, its doubt is a useful hint. Hand it the totals of a careful cashier, and on bills like these it rings for nearly all of them, although they're right.

So what does a planted mistake tell you? That the bell still works. How many real mistakes the alarm finds, only real mistakes can tell you, and for those you need the calculator.

(The rule without a judge finds 17 of 100 changed digits and 1 of 100 of Qwen's own. That's how easy our first target was.)

</details>

**Break it.** The rounded judges ring too often. So somebody gives each one a cut-off of its own: whatever it says about these bills, the alarm rings for the 20 of 100 that it doubts most. It's a sensible repair. But look at the row that we wanted to keep. Which row warns you now?

<!-- run: w58-broken -->
<details><summary>What it prints</summary>

```text
Each weight has                             32 bits           8 bits           6 bits           4 bits
packed matrix entries                       1.43 GB          0.36 GB          0.27 GB          0.18 GB
the alarm rings below                      30% sure         31% sure         16% sure      0.037% sure
planted mistakes that ring          100% [100, 100]  100% [100, 100]    99% [99, 100]     57% [53, 61]
Qwen's right totals that ring             2% [1, 4]        4% [2, 5]        5% [3, 6]      10% [8, 13]
all totals that ring                   20% [18, 22]     20% [18, 22]     20% [18, 22]     20% [18, 22]
wrong ranked above right               93% [92, 95]     93% [91, 94]     90% [88, 92]     77% [74, 79]
wrong totals found with 20 checks      38% [36, 40]     37% [35, 39]     35% [33, 38]     30% [28, 32]
```

</details>

<details><summary>Help - what should I see?</summary>

*All totals that ring* says 20% at every size. It has to, because we set each cut-off on the very bills we're counting. The row that we'd have kept can't warn anybody any more. Why do the brackets still run from 18 to 22? We hold that cut-off fixed when we draw another sample of bills for the interval.

But now the planted mistakes do. The 4-bit judge doubts nearly everything, so its new cut-off is far down: it only rings when it's less than 0.04% sure. Just 57 of 100 planted mistakes get there, and before they were all fine. So a test isn't good or bad by itself. It depends on what the alarm can still do when its judge gets worse:

- With a fixed cut-off, our worse judges ring too often. (One that had become surer of everything would go quiet instead.) Count the alarms.
- With a fixed number of alarms, it rings for the wrong bills. Plant mistakes.

The repair itself is fine. With 20 checks, the 4-bit judge still finds 30% of the wrong totals. The full one finds 38%, and random checks would find 20%.

</details>

**Try it yourself.** Now plant your own mistakes. Here are 40 bills that Qwen got wrong, and you write another wrong total under each. Can you find a mistake that slips past the alarm as often as Qwen's own? (This one runs the model, for about half a minute.)

<!-- run: w58-yours -->
<details><summary>What we got</summary>

| Our mistake | rings |
|:--|--:|
| ten too few, a forgotten carry | 90% |
| ten too many | 95% |
| the smallest price left out | 95% |
| Qwen's own | 32% |

Not even close. Of the 40 forgotten carries, 4 stay quiet, and all 4 are exactly what Qwen had written. The surest way to fool this alarm is to copy Qwen.

</details>

**What this doesn't show.** Our rounding is crude. You could give each small group of weights its own step size instead of sharing one across a whole row. We haven't tried that. Whichever way you round, the question stays the same. Which of your tests would notice?

**Your own claim, 20 minutes, in place of the bonus.** If your tool broke tonight, which test would notice? Break it on purpose: shuffle the labels, say, or put in random states. Does your number move?

### Bonus · The same question in the toy model

The full alarm reads four views of a scene, and the cheap one only the nearest. A third one squares the cheap score. That keeps every ranking and makes every score smaller, while the cut-off stays at 0.70.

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

The squared alarm ranks the scenes exactly like the one above it and catches 18 points less. Square the cut-off as well, and you get the old alerts back. In the rare covered scenes the cheap alarm was worse from the start, and now it catches only 3 of 22.

</details>

**Try it yourself.** Add `--prevalence 0.10`. The run then works out the precision for a world in which one label in ten is wrong. What has to stay the same for that number to be true?

## W59 · Same alarm, other customers

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 10 minutes on the two exercises, and about 40 minutes on the whole week.
> ```

The shop opens a stand at the station. Nine of ten customers there buy two things, and one buys three. Nobody wants to carry four. Most bills now look like these:

<!-- run: w59-look -->
```text
stool: 94
candle: 87
Total: 181   (99% sure, right)

blanket: 35
rug: 59
Total: 94   (100% sure, right)
```

Qwen is good at those. The alarm comes along, but it can't pick the most doubtful bills out of a hundred as in W57, because nobody at a station waits for all the other customers. So it keeps the cut-off of W58, and rings on the spot when Qwen is less than 30% sure of a total. At home it catches 37% of the wrong totals (its recall), and 94% of its alarms point at a wrong total (its **precision**).

**Your move.** Write `rates(rings, wrong, weight)`. We don't need new bills for the stand. We take the ones at home and give each a **weight**: two-line bills come by more often, and four-line bills not at all.

- `rings` and `wrong` have a true or false for each total.
- `weight` says how often each total comes by.

Return recall, the false alarm rate (the share of the *right* totals that ring) and precision, in this order, all of them weighted.

<!-- write: rates -->
<details><summary>Hint</summary>

Wherever you would count totals, add up their weights instead. `rings & wrong` marks the wrong totals that ring.

</details>

Try the textbook forecast for a change in prevalence. Suppose only the share of wrong totals changes. Recall and the false alarm rate would stay fixed. Wrong totals get rarer, so false alarms weigh more.

**Your move.** Write the textbook's `forecast(recall, false_alarms, wrong)`. If a share `wrong` of all totals is wrong, what is the precision?

<!-- write: forecast -->
<details><summary>Hint</summary>

Imagine 1,000 totals. How many of the wrong ones ring? And how many of the right ones?

</details>

**Make a prediction first:** at the stand, only 8% of the totals are wrong. Your formula leaves recall at 37% and lets precision fall to 58%. What will Qwen's alarm do? Use the unrounded inputs in the code below when you check your forecast. The table also prints them to three decimal places.

```bash
python -m research_track.blocks.B12.w59
```

<!-- run: w59-test -->
<details><summary>What it prints</summary>

```text
The old cut-off      wrong totals all that ring          recall  false alarms       precision
home                          50%           20%  37% (35 to 40)        2.428%  94% (92 to 95)
the stand                      8%            1%  12% (10 to 14)        0.114%  91% (86 to 94)
  your forecast                                             37%            2%             58%
Forecast inputs: recall 37.183%, false alarms 2.428%, wrong at the stand 8.371%. Precision 58.32%.
```

</details>

**Your formula takes something for granted about the wrong totals at the stand. What?**

<details><summary>Help - how should I interpret this?</summary>

![Your forecast as lines, and what the alarm did as dots](figures/W59.png)

The alarm didn't start to cry wolf. It went quiet: recall falls from 37% to 12% [10, 14], and your formula had left it alone.

The formula assumes that only the *number* of wrong totals changes. Throw out wrong totals at random, and it's exactly right. But at the stand they're also of another kind. At home, 5% of the mistakes on two lines ring, 15% on three and 53% on four. (`print(w59.summary_lengths(result))` shows it.) On short bills Qwen makes fewer mistakes, and it makes them with less doubt. At the stand, those are the mistakes that are left.

Doctors know this as the **spectrum effect**: a test that was tuned on very ill patients in a hospital misses the mild cases in the street. When somebody tells you the recall of an alarm, ask on which cases.

</details>

**Break it.** And precision? How far would you trust the number you just measured? Of all our right totals with two lines, none rings. Let a single one ring by mistake. Which number moves?

<!-- run: w59-broken -->
<details><summary>What it prints</summary>

```text
Of the 1,944 right totals with two lines, 0 ring.

Precision      as it was   with 1 more
home                 94%           94%
the stand            91%           87%
```

</details>

<details><summary>Help - what should I see?</summary>

The stand's false alarm rate is small but positive. Only the two-line subset has none. At home the displayed precision stays put. At the stand, one false alarm among 1,944 right totals takes precision from 91% to 87%, and four take it to 78%. Nearly every total there is right, so each false alarm weighs a lot. That's the half of the textbook that still holds.

So say "recall fell to a third", and be careful with "precision stayed". Our interval of [86, 94] didn't warn you. It draws from the same totals again and again, and none of them rings, so it can't imagine that one could. It never happened in our data, and it still could. (In your small sample in W58, *0% [0, 0]* was such a promise, too.)

</details>

### And now everybody has a voucher

Next week each customer brings a voucher for up to 20 euros. It stands on the bill as one more line, and Qwen has to take it off. It gets only 5% of these totals right.

**Make a prediction first:** the cut-off stays. With the voucher, will recall go up or down? And precision?

For W56's paired test, what would you have to keep the same as you change the order of the lines?

```bash
python -m research_track.blocks.B12.w59 --voucher
```

<!-- run: w59-voucher -->
<details><summary>What it prints</summary>

```text
blanket: 35
rug: 59
voucher: -5
Total: 94   (82% sure, wrong, it is 89)

The old cut-off      wrong totals all that ring          recall  false alarms       precision
home                          50%           20%  37% (35 to 40)        2.428%  94% (92 to 95)
the stand                      8%            1%  12% (10 to 14)        0.114%  91% (86 to 94)
a voucher                     95%           58%  59% (56 to 62)       45.946%  96% (95 to 97)

Qwen takes it off 5%, forgets it 17%, adds it 3%. With two lines it forgets it in 37%
of its answers, and is typically 74% sure then.
```

</details>

**How do recall and precision compare with those at home? And what would an alarm get that rings at random, just as often? You can read it off the table.**

<details><summary>Help - is the alarm better for these customers?</summary>

It's almost worthless. An alarm that rings at random, just as often, finds 58% of the mistakes. And 95% of its alarms are true, because 95% of the totals are wrong. Qwen's alarm gets 59% and 96%.

What happened? With two things on the bill, 37 of 100 answers are exactly the total without the voucher, and Qwen is typically 74% sure of them. With four things, the alarm rings for nearly every total, right or wrong.

**So an alarm can fail in two ways.** At the stand it goes quiet, and you see that recall falls. With the voucher it gets loud, and every number that you'd put into a report goes up. Before you believe a number, ask what a random alarm would get.

In W58, counting the alarms caught a broken judge. Here the count jumps from 20 to 58 of 100, and the judge is fine. So the count tells you *that* something has changed. It can't tell you whether it's the judge or the customers.

</details>

**Can you repair it?** Move the cut-off, so that the alarm rings for 20 of 100 of the *new* customers. You need no right answers for that, only their bills. For which of the two changes will it help?

```bash
python -m research_track.blocks.B12.w59 --repair
```

The last two columns don't depend on any cut-off. Pick a wrong and a right total among these customers: how often does the wrong one have more doubt? And how often does it have more lines, if a tie counts half? That's the rival from W56.

<!-- run: w59-repair -->
<details><summary>What it prints</summary>

```text
A new cut-off   wrong totals  all that ring  recall  false alarms  precision         ranking  by lines alone
home                     50%            20%     37%            2%        94%  93% (92 to 93)             88%
the stand                 8%            20%     98%           13%        41%  97% (97 to 98)             83%
a voucher                95%            20%     21%            5%        99%  59% (55 to 64)             55%

The voucher changes with the order on 553 of 600 bills.
W56's test, averaging within each bill first, then across bills:
Same items: 561 pairs on 109 bills. The wrong total wins 55 of 100 (48 to 61).
Same items and voucher: 134 pairs on 71 bills. It wins 51 of 100 (41 to 61).
```

</details>

<details><summary>Help - what did we get?</summary>

At the stand it helps. Recall goes up to 98%. Precision falls to 41%, and it couldn't be much higher, because the alarm now rings for more totals than are wrong. The order was never the problem: it's even better than at home, and much better than counting the lines. Only the cut-off didn't fit any more.

With the voucher, don't look at recall. When 95 of 100 totals are wrong, 20 alarms find at most 21% of them, in any order. The ranking tells you more: 59 of 100 pairs, hardly better than counting the lines. A new cut-off changes where you stop in the queue. It can't change the queue. (Do you remember the end of W45? There, a new threshold told an alarm how often to ring, but not where to look. It was another alarm on other sums, and it's the same lesson.)

And our claim from W56? The wrong total has more doubt in 55 of 100 pairs [48, 61] if we keep the list of things fixed. But does that keep the answer fixed?

Our voucher depends on the order of the lines. It changes on 553 of 600 bills. Match the discount too. Now we have 134 pairs on 71 bills. Give half a win for a tie, average the wins for each bill, then give each of those bills an equal vote. You get 51 of 100 [41, 61]. The interval comes from drawing whole bills again.

We can't tell that from a coin flip. We also lost most of our pairs. A good next experiment would draw one voucher for each bill *before* shuffling the lines. Why would that give you more chances to compare orders?

</details>

**Try it yourself.** Change the stand. What if one customer in twenty does buy four things?

<!-- run: w59-yours -->
<details><summary>What we got</summary>

Recall is 30%, and not 12%. These bills are rare, but almost half of all mistakes are on them, and they're the ones that ring. So our stand is an extreme case, and we chose it.

</details>

**What this doesn't show.** The stand is made of our own bills, with other weights. Real customers at a station may differ in more than the number of things they buy. And each change is one example of its kind: another voucher could do something else.

**Your own claim, 20 minutes, in place of the bonus.** What would chance get on your examples? And what if the easy ones became rare? Change the mix, as we did with the stand, and see what's left of your number.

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

### Bonus · Other words

Back to Qwen and its bills. Write them in German, or as a sentence: *I buy a lamp for 34, a chair for 57 and a rug for 28*.

**Make a prediction first.** Will one of the two hurt the alarm?

```bash
python -m research_track.blocks.B12.w59 --wordings
```

<details>
<summary>See what we got</summary>

Neither hurts recall. It goes from 37% to 47% [44, 51] in German, and to 41% [37, 45] as a sentence. Precision falls a little, from 94% to 92% and 93%. Those are two wordings, and other ones may do something else. We wrote the German ourselves, and no fluent reader has checked it.

</details>

## W60 · Defend the claim

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 25 minutes on the two exercises, and about an hour on the whole week.
> ```

This is what's on the table after four weeks:

> When Qwen adds up a short bill, a wrong total has more doubt than a right total of the same bill in 69 of 100 pairs.

You've already given some of it away. It's only about totals that Qwen wrote itself (W58), and not about bills with a voucher (W59).

An examiner sits across from you and wants it to fall. The rules are simple. She raises an objection. You say whether the claim survives, before you run anything. Then we ask the question from W56. Does a wrong total still have more doubt than a right total of the same bill? To defend that claim, we want the whole interval above 50 of 100 pairs, a coin flip. With fewer than 30 bills we leave the question open.

We didn't know who would win. Where we made a bet beforehand, you'll find it next to the result.

### Round 1 · "I can see that with my own eyes"

> Some orders are harder than others. Look at the last price: a large one trips Qwen up. I can see that from the bill, so what do I need its doubt for?

That's a new rival. Another order has another last price, so comparing the same bill doesn't stop it. (It's also a part of what the probe in W56 could see.) So hold the last price fixed as well. If the doubt is only a reaction to the last price, nothing should be left of it.

**Your move.** Write `with_rival_fixed(doubt, wrong, bill, rival)`. It's your test from W56 with one more condition. `rival` has one value per total, here the last price. Compare a wrong total with a right one only if they come from the same bill *and* have the same rival value. Return the share of wins for each bill that has such a pair.

<!-- write: with_rival_fixed -->
<details><summary>Hint</summary>

Next to the table of differences in doubt you need a second table: which pairs have equal rival values?

</details>

**Make a prediction first:** how often does the last price pick out the wrong total all by itself? And what is left of Qwen's doubt when it can't use the last price?

```bash
python -m research_track.blocks.B12.w60 --last-price
```

<!-- run: w60-last-price -->
<details><summary>What it prints</summary>

```text
the rival on its own                    64 of 100 pairs (61 to 66), 471 bills
Qwen's doubt                            69 of 100 pairs (66 to 72), 471 bills
... on the bills that are left          66 of 100 pairs (63 to 69), 349 bills
... with the rival held fixed           65 of 100 pairs (60 to 69), 349 bills
```

</details>

<details><summary>Who won?</summary>

You did, and she has a point. Some bills have no fair pair and drop out. On the others, the wrong total has more doubt in 66 of 100 pairs, and with the last price held fixed it's still 65 [60, 69]. (We had bet on 60 to 67.) So the doubt isn't just a reaction to the last price.

But the last price by itself picks out 64 of 100. You read it off the bill, and you're nearly as good as Qwen's doubt. Remember that for the end of this week.

</details>

### Your attack

Now you're the examiner. Find something that could explain the doubt, and that anyone can read off the bill or the total, without asking Qwen and without adding up. Write it as `my_rival(lines, total)`. It returns a number, or a true or false.

Say first what should happen if your rival is right. If it takes only a few values, you also see the claim on each part of the bills. Can you find a part where it falls?

<!-- run: w60-yours -->
<details><summary>Some that we tried</summary>

| A rival | On its own | Doubt, with the rival held fixed |
|:--|--:|--:|
| the largest price comes last | 60 | 68 [64, 71] |
| the smallest price comes first | 59 | 67 [64, 71] |
| the total is odd | 52 | 68 [65, 71] |
| the total ends in 0 | 51 | 68 [65, 71] |
| letters in the last word on the bill | 51 | 64 [60, 68] |
| the number of lines | 50 | 69 [66, 72] |
| the last digit of the sum disagrees with Qwen's last digit | 74 | 65 [62, 69] |

None of them explains the doubt away. We cheated a little on the last row by adding up just the last digits of the prices. If the sum ends in a different digit from Qwen's total, the total must be wrong. If they agree, you can still be off by ten. The cheat alone wins 74 of 100 pairs, counting ties as half a win. Hold it fixed and we're left with the mistakes it misses. Qwen's doubt still picks them out in 65 of 100 pairs. Before you trust a clever signal, try a cheap calculation.

You also see the claim on each part of the bills. Where the total ends in 0, the interval reaches 50. Does the claim fall there? That part has only 37 bills. Try enough rivals, and some small part will look bad by luck. If you want to win with it, collect more totals that end in 0.

</details>

**Break it.** This version holds the last price fixed and forgets the bill. What does it make of the claim?

<!-- run: w60-broken -->
<details><summary>What it prints</summary>

```text
the rival on its own                    64 of 100 pairs (61 to 66), 471 bills
Qwen's doubt                            69 of 100 pairs (66 to 72), 471 bills
... on the bills that are left          66 of 100 pairs (63 to 69), 349 bills
... with the rival held fixed           92 of 100 pairs (91 to 93), 98 bills
```

</details>

<details><summary>Help - what should I see?</summary>

The claim has never looked better: 92 of 100 pairs, with a narrow interval. You've seen that number before, in W56, for any two bills. The new rival is held fixed, but the old one is free again, because long bills are compared with short ones. Even the 98 at the end aren't bills. They're the prices from 2 to 99.

When a control makes your claim much stronger, look for what it stopped controlling.

</details>

### Seven more rounds

She has done her homework. Take her list one round at a time. Say whether the claim survives, look at that round's result, and only then go on to the next.

| | Objection | How we decide it |
|:--|:--|:--|
| 1 | *Anybody would doubt that number.* Some totals just look odd | Two others read the totals that Qwen wrote: SmolLM2, a smaller model that can hardly add, and Qwen itself with nothing on the bill. If they do as well, she wins |
| 2 | *It's your prompt.* You always begin with the same bill, already added up | We begin with another one |
| 3 | *It's your model.* You tested one, with half a billion weights | Qwen3-1.7B, larger and newer, adds up 1,200 of our bills. Same test, on its own mistakes |
| 4 | *It doesn't know.* Could another model judge the very same totals better? | Qwen3 reads Qwen's totals on 136 of the 471 bills, picked at random. We compare the two judges on those bills |
| 5 | *Another order is another question.* Leave the lines where they are | Qwen answers the same question 20 times. It's **sampling** now: a digit with a probability of 30% comes up three times out of ten |
| 6 | *It's the words.* Your things have names, and they shouldn't matter | Same prices in the same order, but other things on the bill, six times |
| 7 | *Your average hides something.* Show me every length | Try two, three and four lines. Hold the last price fixed on three and four. With two different prices, swapping the lines always changes the last price |

```bash
python -m research_track.blocks.B12.w60 --round 1
```

<!-- run: w60-rounds -->
<details><summary>What it prints</summary>

```text
Round 1: “Anybody would doubt that number”

SmolLM2 reads the same totals           48 of 100 pairs (45 to 52), 471 bills
Qwen reads them, nothing on the bill    45 of 100 pairs (42 to 49), 471 bills

SmolLM2 adds up 1% of the bills correctly.
```

</details>

**Which of these rounds hurts the claim most?**

<details><summary>Who won?</summary>

| | Our bet | Result | Won by |
|:--|:--|:--|:--|
| 1 | 46 to 54, for both | 48 and 45 | you |
| 2 | 60 to 70 | 65 [61, 69] | you |
| 3 | 60 to 75 | 69 [66, 72] | you |
| 4 | 85 or more | 96 [93, 98]. Qwen's own doubt gets 70 on the same bills | **her**, on those 136 bills |
| 5 | about 60, and above 50 | 64 [60, 68] | you |
| 6 | 60 to 70 | 66 [61, 71] | you |
| 7 | none, we found it while checking | 86, 71 and 59 | **her** |

**Round 4 makes us wary of the word *knows*.** On those 136 bills, Qwen3 was a much better judge of Qwen's totals than Qwen itself. But we saw the score before we stopped the run to save time. That makes this comparison exploratory. Could the other 335 bills change the result? Yes. If Qwen3 averaged 58.1 of 100 pairs on them, the two judges would be about level across all 471. We don't know what it would have scored.

**Round 7 takes the long bills.** With four lines and the last price held fixed, 55 [47, 63] are left, and we can't tell that from a coin. The last line of the table hurts too. Our test needs a bill that Qwen also gets right in some order, and with four lines only 27% of the wrong totals are on such a bill. About the others, we've never known anything.

Round 5 gives something back. Even if the question stays exactly the same, a wrong total has more doubt. So the doubt is about this very total, and not only about how hard the question is. It still falls short of an honest Qwen. If its probabilities were right, the right total would be just one more sample, so we let one of the 20 answers play it. On the same questions, that honest Qwen gets 7.9 more [3.0, 12.8]. (We can compare the two on 395 questions. Of these, 368 have all 19 other answers, and in the rest some weren't a number.)

And in round 6 you won, but look at the price. We only changed the names of the things, and 44 of 100 bills were right with some names and wrong with others. When we say *bill*, we also mean these words.

</details>

### What is left

Write the claim down as you'd defend it today, in one sentence. Name the bills, the comparison and the limit.

<details><summary>Ours, written down at 12:08 on 27 December 2026</summary>

> Qwen2.5-0.5B adds up bills with three lines. When it gets a bill right in one order and wrong in another, the wrong total has more doubt than the right one, also if both orders end with the same price.

It has no number yet. The next test has to supply that.

</details>

There's a catch. We chose the three lines *after* we had seen the results. Try enough lengths, and one of them looks good. So these bills can't confirm the sentence. We froze it, and only then asked Qwen about 400 new bills with three lines. None of them has the prices of an earlier bill. If the interval reaches 50, with or without the last price held fixed, the claim falls.

**Make a prediction first:** the old bills gave 71, and 69 with the last price held fixed. What will the new ones give?

```bash
python -m research_track.blocks.B12.w60
```

<!-- run: w60-claim -->
<details><summary>What it prints</summary>

```text
400 new bills                        69 of 100 pairs (66 to 72), 281 bills
... with the last price held fixed   67 of 100 pairs (62 to 73), 243 bills
at home, three lines                 71 of 100 pairs (68 to 74), 282 bills
... with the last price held fixed   69 of 100 pairs (64 to 74), 241 bills

The scores give each bill equal weight and each pair within it equal weight.
The figure takes one pair per bill: the wrong total has more doubt on 189 of 281 bills.

The strongest counterexample:

tray: 60
rug: 50
pillow: 5
Total: 165   (99% sure, wrong, it is 115)

rug: 50
tray: 60
pillow: 5
Total: 115   (41% sure, right)
```

</details>

**Which numbers in the table decide whether the claim falls? And does it?**

<details><summary>Did it hold?</summary>

![One dot per new bill: doubt about a right and a wrong total](figures/W60.png)

It held. We got 69 of 100 pairs [66, 72], and 67 [62, 73] with the last price held fixed. Both intervals stay above 50. When we froze the claim, we had bet on 68 to 74, and on 64 to 74 with the last price held fixed.

**W56 began with a forecast that failed. What did we do differently this time?** We had a first run to base the forecast on, we had said beforehand what would sink the claim, and nobody had seen the new bills.

Now put the number into the sentence, or somebody will read it as *always*. This is what we'd sign:

> Pick uniformly from the 281 new three-line bills that Qwen2.5-0.5B got right in one order and wrong in another. Then pick uniformly from that bill's pairs of a right and a wrong total. Qwen doubts its wrong total more in about 69 of 100 such pairs. Require the same last price in both orders and repeat both draws, starting with the 243 bills that still have a pair. Now it's 67 of 100. We claim this only for totals that Qwen wrote itself.

It's a smaller claim than *Qwen knows when its total is wrong*. But you know what it says, and you've seen it survive. The last sentence comes from W58, where the alarm rang for the right totals that we wrote under its bills. And it says nothing about bills with four lines, or about those that Qwen gets wrong in every order.

Each dot shows one new bill, in the first order that Qwen gets right and the first that it gets wrong. Above the line, Qwen has more doubt about the wrong total. The score uses every eligible pair, up to nine on a bill. We average the pairs within each bill first, then give every eligible bill equal weight. Otherwise a bill with nine pairs would count nine times as much as a bill with one. (`--save` draws the figure again.)

The ring marks the bill that hurts most: 60 + 50 + 5 = 165, and Qwen is 99% sure. Swap the first two lines, and it writes 115, which is right, and is only 41% sure. A claim about 69 of 100 pairs has room for such bills. A claim that Qwen *knows* has none.

</details>

**Try it yourself.** Can you find another bill like our counterexample? The cell first shows the mistakes on the practice bills that Qwen was surest of. What do they have in common? Then type a bill of your own.

<!-- run: w60-hunt -->
```text
Qwen was more than 80% sure of 42 of its 789 wrong totals on the practice bills.

heater 2 + bowl 81 + kettle 22 = 103, 100% sure, but it's 105
toaster 74 + bucket 64 + heater 42 = 170, 98% sure, but it's 180
basket 3 + chair 63 + teapot 30 = 93, 97% sure, but it's 96
kettle 22 + towel 77 + shelf 26 = 105, 97% sure, but it's 125
tray 30 + toaster 23 + heater 36 = 99, 97% sure, but it's 89
blender 62 + blanket 73 + fan 58 = 203, 95% sure, but it's 193

The bill         Total       Doubt, token by token  Together   Sure
81 + 2 + 22        103      0.00  0.01  0.03  0.00      0.04    96%  wrong, it's 105
2 + 81 + 22        103      0.00  0.00  0.00  0.00      0.00   100%  wrong, it's 105
22 + 2 + 81         83            0.05  0.22  0.00      0.28    76%  wrong, it's 105
81 + 22 + 2        105      0.01  0.01  0.50  0.00      0.51    60%            right
22 + 81 + 2        103      0.48  0.02  0.12  0.00      0.62    54%  wrong, it's 105
2 + 22 + 81        221      0.39  0.46  0.17  0.00      1.02    36%  wrong, it's 105
```

<details><summary>What we found</summary>

Look at 2 + 81 + 22 = 103. Qwen's confidence rounds to 100%, and 103 is exactly what you get without the 2. Six of the 42 mistakes are like that: they're right for the bill without one of its lines. And 19 are off by exactly ten. (`print(w60.in_common())` counts them.)

The table below the list shows this bill in all six orders. Qwen writes 103 in three of them. It gets the total right in just one, and there it's only 60% sure. That looks like the voucher in W59, where Qwen was often sure of a total that would have been right without it. So hunt with a small price among large ones.

And try other names. Put a rug, a lamp and a fan on the bill, at the same prices and in the same order. Now Qwen writes 105, which is right, and it's 58% sure.

</details>

**What this doesn't show.** Qwen3 ran separately, with 16-bit numbers where Qwen2.5 used 32 bits. So we changed the precision as well as the model. And the interval in round 4 only resamples the bills Qwen3 read. It can't account for our decision to stop early.

We chose the rounds ourselves, and an examiner who wants the claim to fall would choose others. The new bills come from the same generator as the old ones: made up, in English, with whole prices below 100. And they were asked to one model only.

### Is it good for anything?

Suppose the shop can't check a single bill. Could the claim still help? Ask Qwen in all six orders, and keep the total that it doubts least.

**Make a prediction first:** with one order, Qwen gets 41% of the new bills right. What do you get out of six orders? And what if you ask only once, but sort the lines by price, the largest first?

```bash
python -m research_track.blocks.B12.w60 --use
```

<!-- run: w60-use -->
<details><summary>What it prints</summary>

```text
One total for each of 400 new bills           right   95% interval
one order, on average                           41%     38% to 44%
one order, all prices from large to small       56%     50% to 60%
six orders, the total it doubts least           55%     50% to 60%
six orders, the most common total               54%     50% to 59%
... and in a tie, the one it doubts least       57%     52% to 62%
```

</details>

<details><summary>What is a weak signal worth?</summary>

The claim is good for something. Keep the total that Qwen doubts least, and 55% are right instead of 41%. But that takes six questions, and a simple vote comes close. Sort the prices, and one question gets 56% on these bills.

Twice, Qwen wrote a comma in its answer. Both times the prices ran from large to small, so that one try failed. When we have several answers to choose from, we only use the ones written entirely in digits, even for the average over orders.

We only know this trick because an examiner told us to look at the last price. So be glad when somebody attacks your claim. The best attack on it can be worth more than the claim.

</details>

### Five questions to take along

What else would give the same number? What does a wrong case cost, and who pays for it? If the tool broke tonight, which test would notice? What would chance get? And who'd love to see it fall? You can ask these of any claim that you read, too.

**Your own claim, 20 minutes, in place of the bonus.** Who'd love to see your claim fall? Ask them first, or play them yourself. Then write the claim down as you'd sign it today, and next to it the examples that helped you choose it. They can't test it any more.

Do you have some that you've never looked at? Then do what we did with the new bills: freeze the sentence, say what would sink it, and ask once. The [capstone](../../../chapter10_capstone_research_sprint/instructions/pages/01_[10.1]_Capstone_Research_Sprint.md) ends with a plan to fill in, and one line of it is for everything you've already looked at. If you have none left, say so, and name the ones that somebody else would need.

And if your claim fell on the way, sign the sentence that brought it down. That was week 60.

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
