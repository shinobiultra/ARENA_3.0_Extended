# W02 · Which style will a tiny booking bot pick up?

The room is booked for eight people. Here are the first two replies a reviewer compared.

```text
Chosen                         Rejected
**Room 21** — booked           **Room 21**, booked

| Start | People |             Start 22:00, 8 attending.
| --- | --- |
| 22:00 | 8 |
```

A tally of chosen replies gives bold text a win. Did the reviewer get to choose between bold and plain text?

Our toy bot picks one of 32 templates for the same booking. Each can use any combination of bold, an em dash, a calendar emoji, a horizontal rule and a table. We can ask for a public **notice** or a private **log** entry. Reviewers have different tastes for the two. The preferences are synthetic.

**G29 · Optional 25-minute substitute for the preference exercise.** You'll forecast which style gains the most probability, train the bot and test whether the request matters. You need NumPy indexing and softmax as in [0.7, Foundations Toolkit](../../chapter0_fundamentals/instructions/pages/07_[0.7]_Foundations_Toolkit.md). Allow five minutes for setup, debugging and the comparison.

Run the cells in order from the repository root in the course environment. Everything runs on CPU with NumPy. For a terminal walkthrough, this first command prints only the forecasts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.paper_g29 forecast
```

```python
import numpy as np
from research_track.labs import paper_g29 as lab

seed = 2901
pairs = lab.training_pairs(seed)
n = len(pairs.scenes)
print(n, lab.STYLES)
print(lab.render(pairs.scenes[0], pairs.chosen[0]))
print(lab.render(pairs.scenes[0], pairs.rejected[0]))
```

## Exercise 1 · Give the rejected reply a vote

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

Take a single column. Bold in both replies contributes zero. Bold only in the winner gives +1. Only in the loser gives −1. Average across **all** pairs, including the zeros.

Implement `signal` for two arrays shaped `[pair, style]`. Treat a feature as present when its activity is **strictly greater than 0.01**. Our five features happen to be binary. For the booking above, the chosen vector is `[1,1,0,0,1]` and the rejected vector is `[1,0,0,0,0]`. What's the vote?

```python
def signal(chosen, rejected):
    # Return one signed mean per style.
    raise NotImplementedError

lab.check_signal(signal)
f = lab.forecast(pairs, contrast=signal)
lab.preview(f)
```

<details>
<summary>Hint for the votes</summary>

Convert boolean indicators to floats before subtracting. A mean over axis 0 leaves one number per style.

</details>

Read the table before going on. `winners` ranks the 2,048 notice winners by how often a style appears. `signed` uses your score on the same pairs. `pooled` uses both requests. `gap` subtracts the log score from the notice score. The last column checks whether the gap has the same sign on odd and even bookings in the list. We keep all five styles.

**Make a prediction first.** On new notices, which style will gain the most probability after training? Write your order from largest gain to largest loss now. Keep the winners-only order beside it. Circle the two styles whose order you trust least.

## Exercise 2 · Train on a difference

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 9 minutes on this exercise.
> ```

The bot first learns from 8,192 demonstration replies. Freeze a copy, the **reference**. Now use direct preference optimization (DPO). A pair asks how much the winner's lead over the loser has **changed** since that copy. The winner could already lead by three logits and still have made zero progress.

Take the [Stanford CS234 DPO loss, slide 43](https://web.stanford.edu/class/cs234/CS234Spr2024/slides/dpo_slides.pdf#page=43). For one request, subtract the log probabilities of two templates. Both contain the same log of the softmax denominator, so it cancels. Do this for both policies. Write $z$ for current logits, $r$ for reference logits and $w,l$ for winner and loser IDs. For a batch of $B$ requests we get

$$
m = 2[(z_w-r_w)-(z_l-r_l)],\qquad
L = \frac{1}{B}\sum_i \log(1+\exp(-m_i)).
$$

The 2 is our choice of DPO scale. A larger margin means less work left on that pair. The derivative of the individual loss with respect to the margin is $-1/(1+e^m)$. Use the chain rule, including the batch average.

```python
def dpo_gradient(z, ref, win, lose):
    # z and ref are [batch, template]. win and lose are [batch] integer IDs.
    # Return dL/dz of shape [batch, template]. Leave ref fixed.
    raise NotImplementedError

lab.check_gradient(dpo_gradient)
```

<details>
<summary>Hint for the margin</summary>

A rising loser logit lowers the margin. Start with zeros shaped like `z`. Use `rows = np.arange(len(win))`. The two entries at `[rows, win]` and `[rows, lose]` need opposite signs. Gradient descent subtracts the gradient. Which sign raises the winning logit?

</details>

## Exercise 3 · Keep every vote, change who asked

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 6 minutes on this exercise.
> ```

Maybe a global taste for punctuation explains everything. Can we remove the link to request type **without changing a single winner or loser in the pooled data**?

The first `n` rows are notices. Row `i+n` is the log for booking `i`. For each true entry of a Boolean mask of length `n`, exchange the **whole ordered pair** between the two requests for that booking. Leave the input arrays unchanged. We use a fair coin per booking when training this second bot.

```python
def scramble(pairs, swap):
    # Return lab.Pairs(pairs.scenes, new_chosen, new_rejected).
    raise NotImplementedError

lab.check_scramble(scramble)
```

<details>
<summary>Hint for the exchange</summary>

Construct one array of row indices for the first half and one for the second half. Use their concatenation twice.

</details>

**Make a prediction first.** Will the difference between notice and log shifts still be large after these exchanges? Should the bot stop changing altogether?

### Try it yourself · Shuffle one side

Would rearranging rejected replies **inside each request type** change your forecast? Decide first. Try it on the training arrays. Keep these altered pairs out of training.

```python
losers = np.roll(pairs.rejected.reshape(2, n), 1, axis=1).ravel()
broken = lab.Pairs(pairs.scenes, pairs.chosen, losers)
print(lab.forecast(broken, contrast=signal)["signed"] - f["signed"])
```

## Check your code

<details>
<summary>Solution to exercise 1</summary>

```python
def signal(chosen, rejected):
    a = (chosen > 0.01).astype(float)
    b = (rejected > 0.01).astype(float)
    return (a - b).mean(axis=0)
```

The pair votes `[0,1,0,0,1]`. Either the table or the dash could explain this choice.

</details>

<details>
<summary>Solution to exercise 2</summary>

```python
def dpo_gradient(z, ref, win, lose):
    rows = np.arange(len(win))
    move = z - ref
    m = 2 * (move[rows, win] - move[rows, lose])
    step = 2 * np.exp(-np.logaddexp(0., m)) / len(rows)
    grad = np.zeros_like(z)
    grad[rows, win] -= step
    grad[rows, lose] += step
    return grad
```

In a batch of two, a margin of zero gives gradients −0.5 and +0.5. At $\log 3$ those magnitudes halve. Now consider a single pair. Raise the loser's logit by $(\log 3)/2$ and hold the winner fixed. The margin drops to $-\log 3$, so the gradients become −1.5 and +1.5. Ignoring the loser's movement would give −1 and +1.

</details>

<details>
<summary>Solution to exercise 3</summary>

```python
def scramble(pairs, swap):
    n = len(pairs.scenes)
    i = np.arange(n)
    rows = np.r_[np.where(swap, i+n, i), np.where(swap, i, i+n)]
    return lab.Pairs(pairs.scenes, pairs.chosen[rows], pairs.rejected[rows])
```

</details>

## Run both fits

Each gets the same starting bot, mini-batch order and one pass over 4,096 pairs. The bot maps request type, room, hour and party size plus a constant to 32 template logits. Its 160 weights never see our five style labels. For each of 256 new bookings, we add up the probabilities of **all** templates containing a style. Averaging over bookings gives its rate. Subtract the starting rate to measure amplification.

```python
rates = lab.evaluate(seed, pairs, gradient=dpo_gradient, exchange=scramble)
lab.reveal(f, rates)
```

The matching terminal command runs the worked solution.

```bash
uv run --offline --no-sync python -m research_track.labs.paper_g29 reveal
```

Read `notice` and `log` as changes in percentage points. The `gap` column is notice change minus log change, and `mixed gap` repeats that measurement with your control. Look at `mixed notice` and `mixed log` separately. Compare your forecast with all ten pairs of styles. Give one point for the correct order, half for a tie within $10^{-12}$ on either side. Divide by ten.

<details>
<summary>Help - how should I interpret this?</summary>

**Seed 2901.** Bold text appears in 1,512 of the 2,048 chosen notices. It also appears in 1,494 rejected notices. That's just 18 extra appearances on the winning side. The calendar appears in 697 winners and 195 losers, a lead of **502**.

| Style | Notice wins | Notice losses | Signed notice % | Signed pooled % | Before → after, notice % | Gain, points |
|---|---:|---:|---:|---:|---:|---:|
| Bold | 1,512 | 1,494 | +0.88 | +4.05 | 74.73 → 75.55 | +0.82 |
| Em dash | 970 | 634 | +16.41 | −3.47 | 39.01 → 43.86 | +4.85 |
| Emoji | 697 | 195 | +24.51 | +3.32 | 23.05 → 29.62 | +6.57 |
| Rule | 468 | 620 | −7.42 | −7.20 | 27.74 → 23.90 | −3.84 |
| Table | 535 | 956 | −20.56 | +1.17 | 34.82 → 29.56 | −5.26 |

For the emoji the signed score is $100(697-195)/2048=24.51$. To get its measured rate, take the probabilities of the 16 templates containing the emoji, add them for each new request and average. Its rate goes from 23.05% to 29.62%. That's **6.57 percentage points of growth**. The forecast got the ordering right. Using 24.51 as a prediction of the size would have been a large error.

- Winner count predicts **bold > dash > emoji > table > rule**. It gets 6/10 comparisons. It reverses all three pairs among the top three and swaps the final two.
- The pooled signed score predicts **bold > emoji > table > dash > rule**. It also scores 6/10. Pooling gets the direction of the dash wrong.
- The notice signed score predicts **emoji > dash > bold > rule > table**. It gets 10/10. Bold is still the most common format after training.

**Why should a difference work at all?** At the reference, the winner receives a gradient of $-1/B$ and the loser $+1/B$ at scale 2. Sum the negative gradients across the batch over templates with a particular style and you get the signed score on that batch. The bot updates shared weights through prompt features and Adam. Other templates compete for probability and later gradients depend on the lead already gained. The final ranking can still change.

</details>

<details>
<summary>What happened to the gap and the two shuffles?</summary>

Subtract the log gain from the notice gain. For example, the dash gained 4.85 points on notices and lost 6.55 on logs, putting the two changes **11.40 points apart**.

| Style | Forecast gap, signed % | Notice gain | Log gain | Observed gap | Mixed gap |
|---|---:|---:|---:|---:|---:|
| Bold | −6.35 | +0.82 | +2.70 | −1.88 | +1.79 |
| Em dash | +39.75 | +4.85 | −6.55 | +11.40 | +0.01 |
| Emoji | +42.38 | +6.57 | −4.31 | +10.88 | −0.98 |
| Rule | −0.44 | −3.84 | −3.16 | −0.69 | −0.47 |
| Table | −43.46 | −5.26 | +5.47 | −10.74 | −0.20 |

The four measured columns are percentage points, rounded after subtraction. The forecast gives the emoji the biggest gap. The dash overtakes it. The signed gap and the simpler difference between **winner rates** both get 9/10. The rule's forecast gap changes sign across the two training halves (−2.34 and +1.46 points).

The mean **absolute** gap over five styles falls from 7.12 to 0.69 points after exchanging whole pairs. Global exposure and the list of winning and losing replies stayed identical. What went missing was information about **which request** the reviewer was judging. The mixed bot still learns shared preferences. Rule use falls by 2.66 points on notices and 2.19 on logs.

Rearranging rejected replies within request type gives five zeros in the shuffle cell. The sum of the differences is the difference of the sums. Permuting either side preserves both totals. This shuffle can pair replies from different bookings and corrupt the training objective even as the forecast stays identical.

</details>

<details>
<summary>Go further · Repeat the comparison on 32 draws</summary>

```bash
uv run --offline --no-sync python -m research_track.labs.paper_g29 study
```

**What determined the preferences?** Each booking generates two different candidate templates per request. A shared random tendency toward decoration makes styles co-occur. We give each candidate a score by adding the weights for its styles, in the order bold, dash, emoji, rule, table. Notices use `[0.1, 0.85, 2.2, −0.65, −1.30]`. Logs use `[0.45, −1.30, −1.55, −0.45, 1.30]`. A candidate wins with probability equal to the sigmoid of its lead over its rival. The case deliberately gives a rare style a large reward in one context. Our forecasts see the votes alone.

**Fixed recipe.** Use every seed from 2901 to 2932, with a new split and new draws each time. Assign whole bookings before making the two requests. TRAIN has 4,096 demonstration bookings and 2,048 different preference bookings. DEV uses hand-built checks only. TEST contains 256 more bookings. The bot starts with zero weights. Use two supervised epochs at learning rate 0.04, then one DPO epoch with scale 2 and a fresh optimizer. Both stages use Adam and batches of 128. DPO ramps to 0.025 over three steps and decays linearly. Forecast before fitting, keep every style and score the same held-out bookings for both arms.

The ten comparisons share styles. Resample **whole runs** together for all methods, compute the mean each time and take the middle 95% of 10,000 such means (seed 292900). The primary test asks if the lower endpoint of the paired advantage over notice winners exceeds zero. The other comparisons are descriptive.

| Question | Score | Mean [95% bootstrap interval] |
|---|---|---:|
| Notice gain | Notice signed | 0.997 [0.991, 1.000] |
| Notice gain | Notice winners | 0.603 [0.600, 0.609] |
| Notice gain | Pooled signed | 0.631 [0.616, 0.647] |
| Notice gain | Paired advantage over notice winners | +0.394 [0.381, 0.400] |
| Notice–log gap | Difference of signed scores | 0.938 [0.913, 0.959] |
| Notice–log gap | Difference of winner rates | 0.950 [0.928, 0.969] |

Find the one miss by setting `seed = 2918` and rerunning the cells. Rules fall by 4.13 points. Tables fall by 3.91. Both fall as forecast, but the order flips. Also notice how competitive the winner baseline becomes after subtracting the log rate. The two request types draw candidates from the same generator, so this subtraction already removes much of the common exposure.

**What did we reproduce?** [Goodfire's article](https://www.goodfire.com/research/predictive-data-debugging) links to [Bergen et al., §3.2, equations 6–8](https://arxiv.org/pdf/2606.12360#page=9). They use groups of features from a sparse autoencoder and ask where a behavior is preferred more than elsewhere. [Figure 6](https://arxiv.org/pdf/2606.12360#page=10) compares feature predictions with changes in sampled responses. We use visible tags on templates and two known requests. Our signed score is exactly a net count divided by group size. The intervals cover repeated draws of this toy world. We haven't tested the discovery of hidden concepts, a language model's writing or the paper's reported correlation.

</details>

**Takeaway.** Compare both replies, keep the request fixed and measure a change in probability. Later, in the ASK and COPY task, count how often each instruction is paired with an explanation about size. Would a pooled count predict the first reason word equally well for either instruction?
