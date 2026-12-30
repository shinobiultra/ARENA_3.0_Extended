# What would make you change your answer?

In W45, monitor A rings five times and B rings three. Which interrupts more people?
You can settle that with four rows. The other questions here also turn on choosing
the right comparison. Pick the one in your week and use it in place of part of the
investigation. Keep your usual write-up.

Predict on paper first. In a fresh cell, paste the starter and replace the missing
function. The checks use different inputs from the example. Follow the hint if
you get stuck. After checking your answer, explain what could change the result
in the assigned reading. You need Python and NumPy on a CPU.

| Week | Comparison |
|---|---|
| [W01](#w01) | Can the sky retrieve “clock” more often than the clock face? |
| [W02](#w02) | Can the evidence change if both badge flip rates stay fixed? |
| [W05](#w05) | Can 28 pairs cut gradient variance in half? |
| [W07](#w07) | Can a smaller query edit break a copy that a larger edit preserves? |
| [W08](#w08) | Can an edit disappear at token 3 and return at token 4? |
| [W10](#w10) | Can teaching an explanation spoil the answer? |
| [W11](#w11) | Can renumbering the axes make a rotation look helpful? |
| [W12](#w12) | Can the worse reconstruction come from the better code? |
| [W15](#w15) | Which missing hue could make the local line point the wrong way? |
| [W16](#w16) | Can flipping a silent feature change whether the code is optimal? |
| [W17](#w17) | Can six perfect copies tell you what silencing the bridge feature will do? |
| [W20](#w20) | Would you let three feature descriptions vote? |
| [W21](#w21) | Can the right slot win both comparisons and lose on average? |
| [W25](#w25) | Can you move just the Louvre to Rome? |
| [W26](#w26) | Can a balanced mix of prompts shrink a donor’s effect? |
| [W27](#w27) | Which zero in a two-token Jacobian would you trust? |
| [W28](#w28) | Can two lenses fit every example and disagree on the next answer? |
| [W36](#w36) | Can you reuse a retraining run when Spearman rounds to 0.994? |
| [W37](#w37) | Can four grader switches reverse an interaction? |
| [W39](#w39) | How many silent switches can the pairing explain? |
| [W40](#w40) | Can you simulate the quieter monitor using only the old alert? |
| [W41](#w41) | Can a loop start over every pass and still match every answer? |
| [W43](#w43) | Can changing the glove change the answer about the hat? |
| [W45](#w45) | Can fewer alarms open more transcripts? |
| [W46](#w46) | Does beating every two-caption swap settle the match? |
| [W47](#w47) | Can moving one miss change what seven wins mean? |
| [W52](#w52) | Can two cache hits cost more than one? |
| [W54](#w54) | Can a losing baseline change which forecast you choose? |
| [W55](#w55) | Can two damage curves agree in area and disagree on the first failure? |
| [W56](#w56) | Does your correction work for a new coffee shop? |
| [W57](#w57) | Is a warning worth buying twice? |
| [W59](#w59) | Can one replay settle which order gives higher recall? |
| [W60](#w60) | Which edit separates two rival explanations? |

## W01 · Can the sky retrieve “clock” more often than the clock face?

<a id="w01"></a>

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W01’s offline bank comparison. Keep experiment 3, two neighboring
failures and one sentence the viewer leaves untested.

As in [L1 · LatentLens](https://bennokrojer.com/vlm_interp_demo/), compare two
patches in one image at one layer. These ranking scores are invented. Ties are exact.

| Patch | “clock” | A | B | C | D | E |
|---|---|---|---|---|---|---|
| Clock face | 8 | 9 | 4 | 3 | 2 | 1 |
| Distant sky | 6 | 6 | 6 | 6 | 3 | 2 |

Choose $m$ of A–E without replacement, all subsets equally likely. Add
“clock”. Search this bank for both patches, choosing uniformly among the
highest scores. Retrieving “clock” is a local hit on the face and a false
alarm in the sky.

**Make a prediction first.** Which patch retrieves “clock” more often?
Compare one distractor with four by hand. For four, list each possible
omission. Can either patch’s rate rise?

Given a target score, $n$ distractor scores in a list and $0\le m\le n$,
return the target’s win probability as a `Fraction`. Count subsets by how
many phrases beat, tie or trail the target.

```python
from fractions import Fraction
from math import comb


def phrase_win_chance(target, distractors, m):
    raise NotImplementedError


assert phrase_win_chance(0, [1, 2], 0) == 1, "The target is always present."
assert phrase_win_chance(0, [1, 2, -1], 2) == 0, "Can both draws avoid a higher score?"
assert phrase_win_chance(3, [3, 3, 3], 2) == Fraction(1, 3), "Include the target in ties."
assert phrase_win_chance(3, [3, 0, 9, 3], 2) == Fraction(2, 9), (
    "Count distinct phrases even when their scores match. Keep losing banks in the total."
)

assert phrase_win_chance(5, [5, 2, 1, 9], 2) == Fraction(1, 3), (
    "Count the all-weaker pair and both ways to draw a tie with one weaker phrase."
)
assert isinstance(phrase_win_chance(0, [1, 2], 1), Fraction), "Keep zero exact too."

patches = [(8, [9, 4, 3, 2, 1]), (6, [6, 6, 6, 3, 2])]
for m in (1, 4):
    print(m, [phrase_win_chance(score, others, m) for score, others in patches])
```

**Control.** With four distractors, break ties by lowest index and put
“clock” last. Which patch leads?

**Transfer.** With one distractor and uniform ties, how often does sky
retrieve “clock” when the face misses? Swap A and E’s sky scores. Which rates change?

<details><summary>Hint</summary>

`comb(n, k)` counts ways to choose $k$ of $n$. If two distractors tie
the target and none beats it, how many phrases can win?

</details>

<details><summary>Solution · Leave out one phrase</summary>

```python
from fractions import Fraction
from math import comb


def phrase_win_chance(target, distractors, m):
    tied = distractors.count(target)
    lower = sum(score < target for score in distractors)
    banks = comb(len(distractors), m)
    return sum(
        Fraction(comb(tied, j) * comb(lower, m - j), banks * (j + 1))
        for j in range(m + 1)
    )
```

Choose $j$ tied and $m-j$ weaker phrases. Each such bank gives “clock”
one share in $j+1$. Any stronger phrase wipes out that share.

With one distractor the face wins $4/5$ and sky $(3/2+2)/5=7/10$.
With four the face wins only if A sits out, giving $1/5$.
Omit A, B or C and sky wins one in three. Omit D or E and it wins
one in four. **Sky leads** with $(3/3+2/4)/5=3/10$.
Add phrases in random order. Each addition can only preserve or reduce
the target’s share.

Index order cuts sky to zero. The face wins $1/5$.
With one distractor the face misses only against A. Sky’s conditional
rate jumps from $1/2$ to 1 after the swap. Both separate rates stay fixed.

Keep paired results and check unrounded scores before calling a tie.
To test influence, swap patches through the answer head as in experiment 3.

[University of Toronto STAC62, Lecture 6, Exercise II.3.1, p. 16](https://utstat.utoronto.ca/mikevans/stac62/lecture6.pdf#page=16)
supplies the multivariate hypergeometric count. The search and tie rule are ours.

</details>

## W02 · Can the evidence change if both badge flip rates stay fixed?

<a id="w02"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W02’s post-training `REC` comparison. Keep Lab 1, your refit
prediction and W10 checkpoint forecast.

[Anthropic A45, §2.2.4](https://alignment.anthropic.com/2026/pretraining-misalignment/)
tests whether effects of filtering survive post-training. In our toy,
probes read badges perfectly. Does pretraining change badge use?

Assign three of six fixed seeds uniformly at random to High.
Pretraining badges favor the larger number 90% of the time in High,
50% in Low. After identical fine-tuning, test validation pairs
$(1,6)$ and $(26,19)$. Write 1 if switching only the badge flips
the forced A/B answer.

| Invented results | First run | Second | Third |
|---|---|---|---|
| High (90%) | `11` | `11` | `11` |
| Low (50%) | `11` | `00` | `00` |

Under the **sharp null**, changing reliability leaves every seed’s bits unchanged.
Preselect this one-sided test. Reject if at most 5% of assignments
give High at least its observed flip count.

**Make a prediction first.** Can *any* legal assignment trigger rejection?
Count by hand for High taking three runs versus six individual bits.
Which labels are exchangeable? Name an impossible assignment.

Use one tuple per proposed unit. High gets the first `k`, allowing unequal group sizes.
Return the upper tail count including ties, total assignment count
and a dictionary of counts by flip total.

```python
from collections import Counter
from itertools import combinations


def badge_flip_law(units, k):
    raise NotImplementedError


mixed = [(1, 0), (0, 1), (1, 1), (0, 0)]
assert badge_flip_law(mixed, 2) == (4, 6, {1: 2, 2: 2, 3: 2}), (
    "Count ties and larger totals. Equal scores can come from distinct runs."
)
assert badge_flip_law([(0,), (1,), (1,)], 1) == (3, 3, {0: 1, 1: 2}), (
    "Use the first k units to get the observed total, even if it is zero."
)
assert badge_flip_law([(1, 0), (1, 1), (0, 0)], 2) == (1, 3, {1: 1, 2: 1, 3: 1}), (
    "Sum both High run scores, even when High has more runs than Low."
)

runs = [(1, 1)] * 4 + [(0, 0)] * 2
bits = [(bit,) for run in runs for bit in run]
for units, k in [(runs, 3), (bits, 6)]:
    print(badge_flip_law(units, k))
```

Find the bit test’s upper tail at six and four flips.
How often does it reject across legal assignments under this null?

**Try it yourself.** Imagine moving one flip between Low runs, preserving each
pair’s total. Does the valid decision change? Would zero average effect
justify freezing every bit?

<details><summary>Hint</summary>

`combinations` chooses positions, even when values repeat.
How many triples give six flips?

</details>

<details><summary>Solution · Count assignments of histories</summary>

```python
from collections import Counter
from itertools import combinations


def badge_flip_law(units, k):
    scores = [sum(unit) for unit in units]
    observed = sum(scores[:k])
    counts = Counter(sum(group) for group in combinations(scores, k))
    tail = sum(n for total, n in counts.items() if total >= observed)
    return tail, sum(counts.values()), counts
```

Only runs can exchange labels. Splitting prompts gives one run two histories.
Four runs flip twice. Choosing three gives
the **smallest** tail $\binom{4}{3}/\binom{6}{3}=4/20$.
The bit shuffle gives $\binom{8}{6}/\binom{12}{6}=28/924$, about **3%**.

The legal totals $2,4,6$ occur $4,12,4$ times. At four flips,
$\binom{8}{4}\binom{4}{2}=420$ bit assignments tie and
$\binom{8}{5}\binom{4}{1}=224$ give five. The upper tail is
$(420+224+28)/924=8/11$. Only six flips trigger rejection, on
$4/20$ legal assignments. That’s a **20%** false alarm rate.

Try `10`, `01`, `00` in Low. The rates stay at 6/6 and 2/6.
Only one triple reaches six, so $1/20$ triggers rejection.
Offsetting gains and losses preserve the mean while changing individual bits.

W02’s transformer arms share one initialization. Their 128 validation
contexts give no extra training runs.

[CMU 36-700, Lecture 28, §28.7](https://www.stat.cmu.edu/~siva/teaching/700/lec28.pdf#page=5)
supplies Fisher’s sharp null and reassignment method. We invented the
badge trial and enumerated the one-sided tail.

</details>

## W05 · Can 28 pairs cut gradient variance in half?

<a id="w05"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W05’s $(1,2,3,10)$ centering example. Keep Lab 4’s decoder
swap, truth versus reconstruction plot and endpoint choice.

[Anthropic A60](https://transformer-circuits.pub/2026/nla/index.html)
samples eight explanations per activation for its open models. Our toy
verbalizer draws eight words independently for one **blue** state.
Blue has probability $1/4$ and squared error 4. Red gets $3/4$ and error 1.

Estimate the expected reward gradient in the blue logit.
Use reward $r_i=-\log_2(\text{error}_i)$ and log probability
derivative $s_i=\mathbf{1}_{\{\text{draw }i\text{ is blue}\}}-p_{\text{blue}}$.
Subtract the mean reward of the *other* draws from $r_i$, multiply by $s_i$
and average within a group. Omit standardization, clipping and KL.

**Make a prediction first.** Can one group of eight halve the variance
compared with averaging two independent groups of four? On paper, show
that a group’s estimate equals the average over unordered pairs of

$$
H_{ij}=\tfrac12(r_i-r_j)(s_i-s_j).
$$

Compute $H$ for each color combination. How many other pairs
share one draw with $(1,2)$?

Given probabilities `p` (blue first), positive squared errors and
group size $n\ge2$, return the mean estimate, variance assuming independent
pairs and actual variance. Count overlaps without enumerating whole groups.

```python
import numpy as np


def blue_gradient_moments(p, errors, n):
    raise NotImplementedError


np.testing.assert_allclose(
    blue_gradient_moments([.5, .5], [1, 8], 2),
    [.75, 9/16, 9/16],
    err_msg="Two draws give one pair. Check the sign and log base.",
)
np.testing.assert_allclose(
    blue_gradient_moments([.5, .25, .25], [2, 1, 16], 3),
    [1/4, 3/16, 13/48],
    err_msg="Condition on the shared draw. Keep distinct rewards for the other words.",
)
np.testing.assert_allclose(
    blue_gradient_moments([.2, .3, .5], [3, 3, 3], 8),
    [0, 0, 0],
    err_msg="Equal rewards must cancel within every pair.",
)

np.testing.assert_allclose(
    blue_gradient_moments([.25, .5, .25], [1, 2, 8], 5),
    [5/16, 63/2560, 129/2560],
    err_msg="Count both endpoints and each remaining draw. Use the supplied blue probability.",
)

for n in (4, 8):
    print(n, np.array(blue_gradient_moments([.25, .75], [4, 1], n)))
```

**Control.** Give blue and red equal probability. Does your decision change?

**Transfer.** Restore the original probabilities and swap the two decoder
errors. Can either variance tell you which update favors the true word?

<details><summary>Hint</summary>

Combine terms $(i,j)$ and $(j,i)$. Given the shared word, the other
draws are independent. Why is the covariance of two overlapping pairs
the variance of their conditional mean?

</details>

<details><summary>Solution · Count neighbors of one pair</summary>

```python
import numpy as np


def blue_gradient_moments(p, errors, n):
    p = np.asarray(p, dtype=float)
    reward = -np.log2(errors)
    score = (np.arange(len(p)) == 0) - p[0]
    h = (reward[:, None] - reward) * (score[:, None] - score) / 2
    conditional = h @ p
    mean = p @ conditional
    single = p @ (h - mean) ** 2 @ p
    shared = p @ (conditional - mean) ** 2
    pairs = n * (n - 1) // 2
    return mean, single / pairs, (single + 2 * (n - 2) * shared) / pairs
```

Hold the decoder fixed. The mean reward of the other draws is independent
of $s_i$, whose expectation is zero. Subtracting that mean preserves
$E[r_i s_i]$, the derivative of expected reward with respect to the blue logit.

Each ordered term $(r_i-r_j)s_i$ has weight $1/[n(n-1)]$.
Adding its reverse gives $2H_{ij}$ at that weight. A mixed pair
scores $-1$, a match zero. One pair has variance $15/64$. Its mean
$-3/8$ equals the reward gradient $-2p_{\text{blue}}(1-p_{\text{blue}})$.

Conditional means given blue or red are $-3/4,-1/4$. Their variance
$3/64$ is the covariance with each of $2(n-2)$ neighbors. Disjoint pairs
contribute zero. Divide the covariance row sum by the pair count.
Averaging two independent groups halves the four-draw variance.

| Variance | Two groups of four, averaged | One group of eight |
|---|---:|---:|
| Assuming independent pairs | $15/768$ | $15/1792$ |
| Actual | $63/1792$ | $51/1792$ |

Pooling saves only $1-17/21\approx19\%$. At equal probabilities the shared
covariance vanishes and the ratio falls to $3/7$. Joint independence still
fails. Three draws can never make three mixed pairs. Swapping
errors flips the mean to $+3/8$, favoring blue at unchanged variance.
Keep the color check. A60’s group normalization changes the estimator.

[UC Berkeley Stat 210B, Lecture 7, slide 3](https://www.stat.berkeley.edu/~bartlett/courses/2013spring-stat210b/notes/7notes.pdf#page=3)
supplies the U-statistic variance formula. The color comparison is ours.

</details>

## W07 · Can a smaller query edit break a copy that a larger edit preserves?

<a id="w07"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W07’s third-match comparison. Keep your hand-built previous-token
head, stripe prediction and failure trace.

Try `lamp blue lamp blue lamp red lamp`. Use the predecessor writes from
[Anthropic A4, Exercise 3](https://transformer-circuits.pub/2021/exercises/index.html).
Number all seven tokens from zero. At the final `lamp`, keep only positions
preceded by `lamp`. The first successor, blue, is the target.

Our invented head uses each color’s total attention as its logit.
Use query $(t,1)$ and position-dependent keys $(-a,0),(b,0),(0,\log r)$
in match order. Softmax normalizes the blue votes $e^{-at},e^{bt}$ and red
vote $r$ by their sum. Red wins strictly above half.

**Make a prediction first.** Set $(a,b,r)=(1,3,1.8)$. Add the blue votes by hand
at $t=0$ and $t=\pm\log 2$. Can **any** real edit make red win?
Repeat with $b=1$. Both heads agree at zero.

Prove your answer without a grid search. Propose a split $p,1-p$ of the
blue votes. A more even split has higher entropy $H$. For any $0<p<1$,

$$
\log(e^x+e^y)\ge px+(1-p)y+H(p),\qquad
H(p)=-p\log p-(1-p)\log(1-p).
$$

Set $x=-at,y=bt$. Find a split that cancels $t$ on the right,
then an edit attaining equality. Which blue vote, if either, is larger there?
For $a,b,r>0$, return that edit and the maximum red attention.
Assume $a+b$ and both fractions fit in floating point.

```python
import numpy as np


def peak_red_attention(a, b, r):
    raise NotImplementedError


np.testing.assert_allclose(
    peak_red_attention(4, 4, 6), [0, .75], atol=1e-12,
    err_msg="Check the sign of each slope and the denominator of red attention.",
)
for a, b, sign in [(2, 1, 1), (1, 2, -1)]:
    blue = 3 / 2**(2/3)
    np.testing.assert_allclose(
        peak_red_attention(a, b, 4), [sign * np.log(2) / 3, 4 / (4 + blue)],
        err_msg="Swapping the slopes reverses the edit and preserves the peak.",
    )
np.testing.assert_allclose(
    peak_red_attention(1, 4, 1.5), [-np.log(4) / 5, 1.5 / (1.5 + 5 / 4**.8)],
    err_msg="Keep fractional votes. Return red's own share even when it loses.",
)

for b in (3, 1):
    print(b, peak_red_attention(1, b, 1.8))
```

**Try it yourself.** Back at $b=3$, change red’s score to $\log r+t$.
Can you reuse your function without changing a line?

<details><summary>Hint</summary>

Equality holds when $p=e^x/(e^x+e^y)$. What is $p/(1-p)$ in terms of the two votes?
For the transfer, subtract the same quantity from all three scores.

</details>

<details><summary>Solution · Balance the blue votes</summary>

Sites 1, 3 and 5 match, counting from zero. At $t=0,-\log 2,+\log 2$,
blue gets $2,2+1/8,1/2+8$ against red’s $1.8$.

The gap is the KL divergence from your split to the softmax of $(x,y)$.
Matching the splits makes it zero.
Choose $p=b/(a+b)$ so $-ap+b(1-p)=0$. The blue sum is at least $e^{H(p)}$.
Match the split by solving $e^{-(a+b)t}=p/(1-p)=b/a$. This attains the bound.

```python
import numpy as np


def peak_red_attention(a, b, r):
    p, q = b / (a + b), a / (a + b)
    entropy = -p * np.log(p) - q * np.log(q)
    edit = (np.log(a) - np.log(b)) / (a + b)
    return edit, r / (r + np.exp(entropy))
```

At $t\approx-0.275$, the first blue vote is three times the second.
Their sum falls to $1.755$ and red wins with **50.64%**.
Moving left from zero, one blue vote shrinks faster than the other grows,
until their slopes balance.
For $b=1$ the minimum is 2 at zero, rising to $2.5$ at either endpoint.
Red peaks at **47.37%**. Subtracting $t$ in the
transfer gives scores $-2t,2t,\log r$, so the same bound protects blue.
The matches never changed. This bound assumes each site writes its own color.

[UC Berkeley EE C227C, Lecture 10, p. 2](https://people.eecs.berkeley.edu/~jiantao/227c2022spring/scribe/227C_Lecture_10.pdf#page=2)
supplies the duality between negative entropy and log-sum-exp. We invented the keys and edits.

</details>

## W08 · Can an edit disappear at token 3 and return at token 4?

<a id="w08"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W08’s constant-retention comparison. Keep your diagrams of the
shared, routed and recurrent updates and your write-up tracing the prefix.

Append one token to W08’s toy scan. From $s_0=0$, output
$s_i=r_i s_{i-1}+x_i$. Positive tokens set $r_i=3/4$, others $1/4$.
This borrows selective retention from [X5, Mamba](https://arxiv.org/abs/2312.00752).

Our invented head uses the plain dot products in
[Goodfire G9](https://www.goodfire.com/research/neuron-based-attention-might-just-work).
It averages writes $x_j$ with weights proportional to $e^{q_i k_j}$ over
$j\le i$. Freeze retentions, keys and queries during each values-only patch.

| Token | 1 | 2 | 3 | 4 |
|:--|--:|--:|--:|--:|
| Write $x$ | 1 | $-1$ | 1 | $-1$ |
| Edit to add | 4 | $-1$ | 0 | 0 |
| Key $k$ | $-\log 2$ | $\log 2$ | 0 | 0 |
| Query $q$ | 0 | 0 | 1 | $-1$ |

**Make a prediction first.** Compute both changes at token 3 by hand.
Which survive at 4? Change only $q_4$ to $+1$ as a control.
At token 4, do the two queries give tokens 1 and 2 the same total attention?

Cut after token 2. For each model build the matrix block whose column $j$ gives
every output change **after the cut** from adding 1 to prefix write $j$ alone.
Rank counts independent columns. Which blocks can pass through one scalar
using linear maps? Compare with the ranks of the full $4\times4$ maps.

For length-$n$ vectors $r,q,k$ and $0 < \text{cut} < n$, return a NumPy array of
shape `(2, n - cut, cut)` in scan, head order. Use stable softmax.

```python
import numpy as np


def prefix_responses(r, q, k, cut):
    raise NotImplementedError


scan, head = prefix_responses([1, .5, .25, 0], [0, 0, 1, -1], np.log([2, 1, 1, 2]), 2)
np.testing.assert_allclose(
    scan, [[.125, .25], [0, 0]], err_msg="Decay the old state before adding the new write."
)
np.testing.assert_allclose(
    head, [[.5, .25], [1/6, 1/3]], err_msg="Normalize over all visible tokens, including self."
)
np.testing.assert_allclose(
    prefix_responses([1, 0, .5, .5], [1]*4, [900]*4, 3),
    [[[0, .25, .5]], [[.25, .25, .25]]],
    err_msg="Keep one column per prefix write. Subtract the largest visible score.",
)
probe = prefix_responses([0, .5, .5], [0, 2, 0], [np.log(2), 0, 900], 1)
assert isinstance(probe, np.ndarray), "Return one NumPy array."
assert probe.shape == (2, 2, 1), "Keep the prefix axis even for a single write."
np.testing.assert_allclose(
    probe[0], [[.5], [.25]], err_msg="Add the first write intact, then carry both decays."
)
np.testing.assert_allclose(
    probe[1], [[.8], [1/3]], err_msg="Use the full query. Mask future keys before shifting."
)

for q4 in (-1, 1):
    blocks = prefix_responses([.75, .25, .75, .25], [0, 0, 1, q4], np.log([.5, 2, 1, 1]), 2)
    for name, block in zip(("scan", "head"), blocks):
        print(name, q4, "rank", np.linalg.matrix_rank(block), "changes", block @ [4, -1])
```

**Try it yourself.** Set every retention to $3/4$. Can the response change
while the rank stays fixed?

<details><summary>Hint</summary>

Run all unit edits together using rows of `np.eye(n, cut)` as writes.
What crosses the cut in the scan?

</details>

<details><summary>Solution · Follow the edit past the cut</summary>

The edit adds $4/4-1=0$ to $s_2$, leaving later states unchanged.
At 3, attention votes $(1,4,2)$ give $(4-4)/7=0$ too.

$$
\underbrace{\begin{pmatrix}3/4\\3/16\end{pmatrix}
\begin{pmatrix}1/4&1\end{pmatrix}}_{\text{scan}}
\quad
\underbrace{\begin{pmatrix}1/7&4/7\\4/9&1/9\end{pmatrix}}_{q_4=-1}
\quad
\underbrace{\begin{pmatrix}1/7&4/7\\1/9&4/9\end{pmatrix}}_{q_4=+1}.
$$

The head can read both writes again at 4. Their effects only cancelled at 3.
Swapping the shares at 4 keeps $5/9$ on the prefix while the effect falls
from $(16-1)/9=5/3$ to **zero**. Negating all queries and keys together
would preserve every score.

```python
import numpy as np


def prefix_responses(r, q, k, cut):
    writes = np.eye(len(r), cut)
    state = np.zeros(cut)
    scan, head = [], []
    for i, retention in enumerate(r):
        state = retention * state + writes[i]
        if i >= cut:
            scores = q[i] * np.asarray(k[:i+1], dtype=float)
            votes = np.exp(scores - scores.max())
            scan.append(state)
            head.append(votes[:cut] / votes.sum())
    return np.array([scan, head])
```

Reading one scalar summary $b^\top\delta$ of an edit $\delta$ with gains $a$
gives $a b^\top\delta$. The scan and control have rank one.
At $q_4=-1$ the head’s block has determinant $-15/63$, forcing rank two
despite scalar queries and keys.
All full maps are triangular with nonzero diagonals, hence rank four.

Constant retention gives $\Delta s_2=3-1=2$, then $(3/2,9/8)$.
Rank stays one either way. It cannot detect selectivity here.
In 5.5, check the convolution cache too before inferring erasure from a silent readout.

[MIT 18.06SC, ZoomNotes §1.8, p. 12](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/c501620f128ab205bc267770934d707a_MIT18_06SCF11_ZoomNotes.pdf#page=15)
supplies the rank-one factorization. The edit and attention control are ours.

</details>

## W10 · Can teaching an explanation spoil the answer?

<a id="w10"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W10’s conflicting ASK demonstration comparison. Keep your supervised
fine-tuning run and matched REC, ASK and COPY table.

ASK which pile is larger. A has more objects. The badge points to B.
You demonstrate `A WHY SIZE`.
Stop at the demonstration stage of
[InstructGPT X6, Figure 2](https://arxiv.org/abs/2203.02155), before reward modeling.

Our toy forces WHY between binary choices. Each invented row gives the first
option’s probability $0<p<1$ and its logit margin’s gradient $g$.
A parameter step $u$ adds exactly $g\cdot u$ to the starting margin
$\log(p/(1-p))$. Ties favor A and SIZE.

| Margin | $p$ | Gradient $g$ |
|---|---:|---|
| A minus B, badge B | 0.6 | $(1,0)$ |
| SIZE minus BADGE, either badge and either answer | 0.5 | $(-2,1)$ |
| A minus B, badge A | 0.6 | $(0,1)$ |

**Make a prediction first.** Can training make `A WHY SIZE` more likely
while making the answer flip when you switch badges? Compute $g_1\cdot g_2$ by hand.

Take one gradient descent step of size 1 on $L(m_1)+wL(m_2)$,
where $L(m)=\log(1+e^{-m})$. Compare $w=1$ with masking the report
($w=0$) from identical starts. Use the twin in row 3 only for evaluation. For each run,
compare both greedy answers and the demonstration probability before and after.

Use gradient dot products for three rows of any width and $0\le w\le1$.
Return all new margins and the **unweighted** sum of the first two new losses,
the negative log probability of `A WHY SIZE` on badge B.

```python
import numpy as np


def sft_badge_step(p, gradients, w):
    raise NotImplementedError


start = np.array([.25, .75, .5])
rows = np.array([[1, 1, 0, 0], [0, -2, 1, 0], [1, 0, -1, 2]])
for w, delta in [(1, [1, -.25, .5]), (0, [1.5, -1.5, .75])]:
    expected = np.array([-np.log(3), np.log(3), 0]) + delta
    margins, score = sft_badge_step(start, rows, w)
    np.testing.assert_allclose(
        margins, expected, err_msg="Update the twin too, without training on it.",
    )
    np.testing.assert_allclose(
        score, np.logaddexp(0, -expected[:2]).sum(),
        err_msg="Score both demonstration tokens even when the report loss was masked.",
    )

margins, score = sft_badge_step(
    np.array([.5, .75, .75]), np.array([[1, 0], [0, 2], [1, 1]]), .5,
)
expected = np.array([.5, np.log(3) + .5, np.log(3) + .75])
np.testing.assert_allclose(
    margins, expected,
    err_msg="Keep the twin's initial margin and use each token's own probability and weight.",
)
np.testing.assert_allclose(
    score, np.logaddexp(0, -expected[:2]).sum(),
    err_msg="The report has half weight during training and full weight when scoring.",
)

p = np.array([.6, .5, .6])
gradients = np.array([[1, 0], [-2, 1], [0, 1]])
for w in (1, 0):
    print(w, sft_badge_step(p, gradients, w))
```

**Try it yourself.** Start SIZE at 0.8. Under joint training, which answer
margins change from their starting values?

<details><summary>Hint</summary>

$L'(m)=p-1$. Each training token changes another margin in proportion to
the dot product of their gradient rows. Which token gets the factor $w$?

</details>

<details><summary>Solution · Follow the negative dot product</summary>

Stack the rows in $G$. Entry $(i,j)$ of $K=GG^\top$ tells you how far
margin $i$ moves for a step along gradient $j$. Multiply the first two
columns by $0.4$ and $0.5w$ and add.

```python
import numpy as np


def sft_badge_step(p, gradients, w):
    kernel = gradients @ gradients[:2].T
    change = kernel @ ((1 - p[:2]) * [1, w])
    margins = np.log(p / (1 - p)) + change
    return margins, np.logaddexp(0, -margins[:2]).sum()
```

The gradients have dot product $-2$, so the report costs the first answer one logit.
Its margin reaches $0.405+0.4-1=-0.195$, flipping to B.
The twin picks A at $0.905$. Both report SIZE at $1.7$.
Joint loss drops from **1.204 to 0.963** nats. The demonstration probability
rises from $0.30$ to $0.382$. Masking the report keeps both answers A
and raises joint loss to 1.541, giving probability $0.214$.

At 0.8, the first answer gains $0.4-2(0.2)=0$ and the twin gains $0.2$.
We imposed a shared report. Check it after each model answer in W10.
For nonlinear margins the estimate is first order.

[CMU 10-716, Kernel Gradient Descent, §5.1, p. 7](https://www.cs.cmu.edu/~pradeepr/716/files_sp24/lect_notes/deep_neural_models.pdf#page=7)
supplies the gradient inner products. The badge example is ours.

</details>

## W11 · Can renumbering the axes make a rotation look helpful?

<a id="w11"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace 20 minutes of W11’s pruning comparison. Report both bases
and the dense check.

[Anthropic A13](https://transformer-circuits.pub/2023/privileged-basis/index.html)
rotates residual reads and writes together. Our invented MLP has
post-activation vector $h=(3,2,-2,2)$ and readout $w=(1,3,1,-2)$.
Rotate the middle pair of **both** vectors by $(x,y)\mapsto(x-y,x+y)/\sqrt2$.

**Make a prediction first.** Does rotating help top-2 pruning?
Check both dense logits $z=h\cdot w$ by hand. Keep the two largest
absolute activations, breaking ties left to right. Score the resulting
logit $u$ by $(z-u)^2$. Swap the middle entries of both vectors
**after** preparing each basis. Who wins now?

Before rotating, how many magnitudes exceed the cutoff? How many slots
remain for ties? How many ties must go?
Average over all permutations of exact cutoff ties, moving weights
with activations. Why is the starting order irrelevant?

For real $d$-vectors and $1\le k\le d$, return $z$, mean top-$k$
logit and mean squared error without enumeration. Given $r$ drops among
$m$ ties, find the drop probabilities for one entry and for a pair.

```python
import numpy as np


def tie_averaged_pruning(h, w, k):
    raise NotImplementedError


for row, weights, k, expected, clue in [
    ([-4, 2, 1], [1, 3, -2], 1, [0, -4, 16], "Rank by magnitude and keep the sign."),
    ([-2, 2, 1], [1, 3, 1], 1, [5, 2, 25], "Include the always-dropped contribution."),
    ([1, 1, -1, 1], [1, 2, -3, 4], 2, [10, 5, 80/3], "Draw without replacement."),
    ([3, 1, -1, 0.5], [2, 3, 1, 2], 2, [9, 7, 8], "Larger magnitudes already use slots."),
    ([1, -1, 0.5], [2, 1, 2], 2, [2, 1, 1], "All cutoff ties can survive at partial width."),
    ([1, -1.000001], [1, -2], 1, [3.000002, 2.000002, 1], "Only exact ties count."),
    ([0, -1, 1], [9, 2, 3], 3, [1, 1, 0], "All entries survive at full width."),
]:
    np.testing.assert_allclose(
        tie_averaged_pruning(row, weights, k), expected, rtol=0, atol=1e-12, err_msg=clue
    )

h, w = np.array([3, 2, -2, 2]), np.array([1, 3, 1, -2])
R = np.eye(4)
R[1:3, 1:3] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
np.testing.assert_allclose((R @ h) @ (R @ w), h @ w)
for x, v in [(h, w), (R @ h, R @ w)]:
    print(np.round(tie_averaged_pruning(x, v, 2), 5))
```

Could scoring the mean logit change the winner?

**Transfer.** Change $-2$ in $h$ to $-2.25$ before rotating. Who wins?

<details><summary>Hint</summary>

Write $z-u=b+\sum_i c_i I_i$ where $b$ sums contributions strictly below
the cutoff. Over ties, $c_i=h_iw_i$ and $I_i$ marks a dropped entry.
Expand the square. After one drop, how many remain?

</details>

<details><summary>Solution · Average the loss over coordinate orders</summary>

The contributions $(3,6,-2,-4)$ and $(3,4,0,-4)$ both total 3.
Pruning gives 9 and 7, costing 36 and 16. Swapping gives
1 and 7, costing 4 and 16. **The verdict flips.**

The 3 leaves one slot for three ties, so two go.
Generally $s$ entries above the cutoff leave $k-s$ slots, so
$r=m-(k-s)$ tied entries go. Each dropped subset occurs in
$r!(m-r)!$ orders. Renumbering just reorders the sum.

Drop probabilities are $p=r/m$ per entry and $q=p(r-1)/(m-1)$
per distinct pair. When $m=1$, the pair term vanishes, so set $q=0$.
Center tied contributions $c_i=h_iw_i$ at their mean $a$, giving $y_i=c_i-a$.
Since $\sum y_i=0$, we have $\sum_{i\ne j}y_i y_j=-\sum_i y_i^2$.
Let $b$ sum contributions below the cutoff and $I_i$ mark drops. Then

$$
E[(z-u)^2]=E[(b+ra+\sum_i y_i I_i)^2]=(b+ra)^2+(p-q)\sum_i y_i^2.
$$

```python
import numpy as np


def tie_averaged_pruning(h, w, k):
    h = np.asarray(h, dtype=float)
    mag = np.abs(h)
    cutoff = np.partition(mag, len(h) - k)[len(h) - k]
    contributions = h * np.asarray(w, dtype=float)
    tied = contributions[mag == cutoff]
    b = contributions[mag < cutoff].sum()
    m = len(tied)
    above = mag > cutoff
    r = m - (k - np.count_nonzero(above))
    p = r / m
    q = p * (r - 1) / (m - 1) if m > 1 else 0
    a = tied.mean()
    kept = contributions[above].sum() + (m - r) * a
    loss = (b + r * a)**2 + (p - q) * ((tied - a)**2).sum()
    return contributions.sum(), kept, loss
```

Original logits $9,1,-1$ average to 3. Scoring the mean favors the
original, 0 against 16, though **every mask errs**. Rotation wins
on mean loss, 16 against $56/3$.

At $-2.25$ both dense logits are 2.75. Without a cutoff tie we get
0.75 and 7.25, costing 4 and 20.25. The original wins.
Report your tie rule. A frozen readout cannot test A13’s Adam hypothesis.

[NC State Algorithms in Invariant Theory, January 11, p. 2, Definition 5](https://sites.math.washington.edu/~vinzant/teaching/InvariantTheory/Notes2.1.pdf#page=2)
supplies the Reynolds operator. We average a quadratic over permutations
of tied contributions in our pruning example.

</details>

## W12 · Can the worse reconstruction come from the better code?

<a id="w12"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace 20 minutes of W12’s hand-built collision comparison. Keep the
co-occurrence sweep, signed cosines, costs and compensated basis change.

You get one number on a slip of paper. Can you recover the two bits that
produced it? In our invented population the pairs
$00,10,01,11$ occur $5,1,1,1$ times. Each bit fires a quarter of the time.

Take the tied ReLU model from [Anthropic A11](https://transformer-circuits.pub/2022/toy_model/index.html)
with zero bias. Write $h=a+sb$ on the slip. Use $s=-1$ for opposite unit arrows
and $s=+1$ for parallel arrows. Decode as $(\max(h,0),\max(sh,0))$. Charge
$(a-\hat a)^2+c(b-\hat b)^2$ per slip, with $c=4$.

**Make a prediction first.** Which sign wins? Keep both encoders fixed. Who wins
if you can decode $h$ with any lookup table returning two real numbers?

Make a four-row table by hand. For each input, write $h$ and the tied decoder’s
output under both signs. Circle the inputs that share a number under each sign.
What pair should you write back for that number to minimize total cost?

Return a $2\times2$ array of costs averaged over all slips. Rows are opposite
then parallel. Columns are tied decoder then best lookup. Counts in the order
$00,10,01,11$ are small nonnegative integers with positive total, and $c>0$.

```python
import numpy as np


def slip_costs(counts, c):
    raise NotImplementedError


np.testing.assert_allclose(
    slip_costs([0, 3, 1, 0], 3), [[0, 0], [2.5, .75]],
    err_msg="Weight the singleton inputs by their counts and charge c on bit two."
)
np.testing.assert_allclose(
    slip_costs([1, 0, 0, 3], 1), [[1.5, .375], [1.5, 0]],
    err_msg="Keep repeated zeros. The tied decoder has no upper clip."
)
np.testing.assert_allclose(
    slip_costs([3, 2, 1, 1], 2), [[3/7, 9/28], [8/7, 2/7]],
    err_msg="Average over every slip, including those outside the collision.",
)
print(slip_costs([5, 1, 1, 1], 4))
```

**Transfer.** Hold both marginal rates fixed and make the bits independent.
Write the four counts for 16 slips. Which sign now has the cheaper best lookup?

<details><summary>Hint</summary>

If $k$ out of $n$ slips in a group have a one in the first position, predicting
$t$ there costs $k(1-t)^2+(n-k)t^2$. Where is the minimum?

</details>

<details><summary>Solution · Price the collision separately</summary>

```python
import numpy as np


def slip_costs(counts, c):
    bits = np.repeat([[0, 0], [1, 0], [0, 1], [1, 1]], counts, axis=0)
    costs = []
    for sign in (-1, 1):
        arrows = np.array([1, sign])
        h = bits @ arrows
        tied = np.maximum(0, h[:, None] * arrows)
        best = np.empty_like(bits, dtype=float)
        for value in np.unique(h):
            group = h == value
            best[group] = bits[group].mean(axis=0)
        costs.append([(((bits - y) ** 2) @ [1, c]).mean() for y in (tied, best)])
    return np.array(costs)
```

Opposite arrows lose only $11$, costing $5/8$. Parallel arrows turn either
singleton into $11$ and $11$ into $(2,2)$, costing $(4+1+5)/8=10/8$.

The hint’s quadratic is smallest at $k/n$, even scaled by $c$.
The unscaled minimum is $k(n-k)/n$.
Opposite arrows merge five $00$ slips with one $11$.
Answer $(1/6,1/6)$ at zero, paying $5(5/6)/8=25/48$ overall. Parallel arrows
merge only the singletons. Answer $(1/2,1/2)$ at one, paying $5/16$.
**Parallel wins with the best decoder.**

The inputs in either collision differ on both bits, so both minima scale with $1+c$.
Independent counts $(9,3,3,1)$ give $9/32$ opposite and $15/32$ parallel.
These minima assume known counts. A trained decoder may never reach them.
Flipping both arrows and their readout together preserves every collision and dot product.

[UW–Madison ECE 830, Corollary 2.2](https://gubner.ece.wisc.edu/ece830/ece830notesDir/ece830notes2019_07_24.pdf#page=14)
gives the conditional mean rule. The slips and sign comparison are ours.

</details>

## W15 · Which missing hue could make the local line point the wrong way?

<a id="w15"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Keep W15’s local and global linear readers and held-out intervention.
Spend 20 minutes of the comparison going the other way.
Which writes could a new hue produce?

[Goodfire G19](https://www.goodfire.com/research/can-saes-capture-neural-geometry)
looks for geometry in groups of features. Four toy atoms point right,
up, left and down. Here are their combined writes on invented data.

| Hue in degrees | 0 | 90 | 180 | 270 |
|---|---|---|---|---|
| Write $(x,y)$ | $(1,0)$ | $(0,1)$ | $(-1,0)$ | $(0,-1)$ |

The logit margin is $y$. Draw the local line through the margins at
$-90^\circ,0^\circ,90^\circ$. Globally, let the write go around the
circle $k=1,\ldots,5$ times. At hue $\theta$ in degrees, predict
$(\cos(k\theta),\sin(k\theta))$.

**Make a prediction first.** To test the local line’s sign, would you
patch the group from $30^\circ$ or $60^\circ$ into the $0^\circ$ example?

By hand, find the exact fits. For each donor, calculate their forecasts
of $y$ and compare the Euclidean edit lengths from $(1,0)$ between the circular fits.

Return two lists in input order. Keep signed integer turns matching
$k=1$ on every training hue, then proposed hues with both signs of $y$
and equal edit lengths across **all** survivors. Use integer degrees.
Include $k=1$. Treat absolute margins and length ranges up to $10^{-10}$
as zero.

```python
import numpy as np


def hue_probes(train, turns, proposed):
    raise NotImplementedError


assert hue_probes([0, 120, 240], [4, 1, 2], [60, 72, -72]) == ([4, 1], [72, -72]), (
    "Check both coordinates on training hues. Check edit lengths alongside signs."
)
assert hue_probes([0, 180], [1, -1, 2], [0, 180, 90]) == ([1, -1], [90]), (
    "A half turn has zero vertical component. Ignore roundoff."
)
assert hue_probes([0, 120], [1, 4, 7], [72]) == ([1, 4, 7], []), (
    "A third fit may break the length match."
)
assert hue_probes([0, 180, 270], [1, 3, 5, 13], [60]) == ([1, 5, 13], [60]), (
    "Which turn fails at 270 degrees? Check for both signs among all remaining fits."
)

print(hue_probes([0, 90, 180, 270], [1, 2, 3, 4, 5], [30, 60]))
```

**Transfer.** Would training every $30^\circ$ rule out $k=13$?
At $15^\circ$, compare its sign and edit length with $k=1$.

If you generate the donor using your favored fit, what have you actually
tested? What would you measure instead?

<details><summary>Hint</summary>

How many extra full turns fit between training hues? Two points on the
unit circle are equally far from $(1,0)$ when their horizontal coordinates agree.

</details>

<details><summary>Solution · Count the turns between samples</summary>

```python
import numpy as np


def hue_probes(train, turns, proposed):
    fits = [k for k in turns if all((k - 1) * a % 360 == 0 for a in train)]
    probes = []
    for angle in proposed:
        phases = np.deg2rad([(angle * k) % 360 for k in fits])
        y = np.sin(phases)
        length = np.hypot(np.cos(phases) - 1, y)
        if y.min() < -1e-10 and y.max() > 1e-10 and np.ptp(length) <= 1e-10:
            probes.append(angle)
    return fits, probes
```

The line gives $\theta/90$. At each training step, $(k-1)90^\circ$
must be a whole number of turns. Both 1 and 5 fit. These are **aliases**.

At $30^\circ$ both margins are $1/2$, with lengths
$\sqrt{2-\sqrt{3}}$ and $\sqrt{2+\sqrt{3}}$. Choose **$60^\circ$**.
Both lengths are one. The margins are $+\sqrt{3}/2$ and $-\sqrt{3}/2$.

Suppose the donor fires right at $1/2$ and down at $\sqrt{3}/2$.
Patching it gives $-\sqrt{3}/2$, contradicting the line’s $+2/3$.
Use the recorded donor. Generating it from either fit would dictate the answer.
The ring in an 11.6 plot alone cannot tell you which way the margin moves.

With $30^\circ$ spacing, 13 adds a full turn per step. At $15^\circ$
the phases $15^\circ$ and $195^\circ$ give opposite signs and unequal lengths.

[MIT 18.330, §6.2, Definition 15](https://math.mit.edu/icg/resources/teaching/18.330/18.330-Apr29.pdf#page=69)
supplies the aliasing rule. The hue intervention is ours.

</details>

## W16 · Can flipping a silent feature change whether the code is optimal?

<a id="w16"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace 20 minutes of W16’s residual analysis. Keep the fit and the held-out
report of active counts, dead units, reconstruction and downstream damage.

Your toy encoder sees $x=(2,1)$ and returns $z=(1,0,0)$ on atoms
$(1,0),(0,1),(-3/5,-4/5)$. The copy $(1,0)$ loses a whole logit on the second
coordinate even though the dictionary contains exactly that direction.

Borrow the squared error and activation penalty from
[Anthropic A19](https://transformer-circuits.pub/2023/monosemantic-features/).
In this invented example freeze the dictionary and optimize one nonnegative code.
Allow any number of active atoms. With unit atoms as rows of $D$,
minimize $F(z)=\tfrac12\|x-zD\|^2+\lambda\sum_j z_j$ at $\lambda=1$.

**Make a prediction first.** Can any code lower $F$? Reverse only the last
atom, keeping the copy and logit fixed. Does your answer change?

By hand, dot each atom with the residual $r=x-zD$. Increasing coefficient $j$
by a small amount saves reconstruction loss at rate $d_j\cdot r$ and costs
$\lambda$ per unit. Which coefficients can you also decrease?
For each dictionary, give a step that lowers $F$ or explain why even changing
several coefficients at once cannot help.

Return $F$, absolute second-coordinate error and the largest instantaneous decrease
in $F$ per unit change of one coefficient. Include zero for staying put.
Support any positive penalty and one or more 2D unit atoms.

```python
import numpy as np


def check_sparse_code(x, atoms, z, penalty):
    raise NotImplementedError


np.testing.assert_allclose(
    check_sparse_code([.5, 1], np.eye(2), [1, 0], .5), [1.125, 1, 1],
    err_msg="Check whether shrinking an active coefficient beats adding one."
)
np.testing.assert_allclose(
    check_sparse_code([-3, 0], np.eye(2), [0, 0], .25), [4.5, 0, 0],
    err_msg="You cannot decrease an inactive coefficient below zero."
)
np.testing.assert_allclose(
    check_sparse_code([0, 2], [[0, 1]], [0], .75), [2, 2, 1.25],
    err_msg="Check the saving after paying for a newly active coefficient."
)
np.testing.assert_allclose(
    check_sparse_code([2, -1], [[1, 0], [.8, -.6], [0, 1]], [0, .5, 0], .5),
    [1.775, .7, 1.2],
    err_msg="Check absolute error, activation size and increasing a positive coefficient.",
)
for sign in (-1, 1):
    writes = [[1, 0], [0, 1], [sign * .6, sign * .8]]
    print(sign, np.round(check_sparse_code([2, 1], writes, [1, 0, 0], 1), 4))
```

**Transfer.** With last atom $(3/5,4/5)$, does $(5/8,0,5/8)$ minimize $F$?
Does it recover the full logit?

<details><summary>Hint</summary>

Positive coefficients can move either way. At zero, only increases are legal.
For a step $u$, expand the square of the new residual $r-uD$.

</details>

<details><summary>Solution · Check the directions you can move</summary>

```python
import numpy as np


def check_sparse_code(x, atoms, z, penalty):
    atoms = np.asarray(atoms, dtype=float)
    z = np.asarray(z, dtype=float)
    residual = np.asarray(x, dtype=float) - z @ atoms
    loss = .5 * (residual @ residual) + penalty * z.sum()
    saving = atoms @ residual - penalty
    rates = np.where(z > 0, np.abs(saving), np.maximum(saving, 0))
    return loss, abs(residual[1]), rates.max()
```

At a minimum, active atoms must score exactly $\lambda$ against the residual.
Silent atoms score at most $\lambda$. To see why these conditions suffice, expand
the cost of any feasible step $u$.

$$
F(z+u)-F(z)=\sum_j (\lambda-d_j\cdot r)u_j + \tfrac12\|uD\|^2.
$$

Every term is nonnegative because $u_j\ge0$ wherever $z_j=0$.

Here $r=(1,1)$ gives scores $(1,1,-1.4)$. The optimum costs 2. The exact copy
from $(2,1,0)$ costs 3. Reversing the last atom raises its score to $1.4$.
Turning it on now saves $0.4$ per unit initially. Increasing its coefficient
to $0.4$ changes the cost by $-0.4^2+0.4^2/2=-0.08$.
The first atom now scores $0.76$, so shrinking its coefficient can save more.

The transfer leaves $r=(1,1/2)$ and scores $(1,1/2,1)$. It’s optimal at
$15/8$ with half a logit still missing. A residual alone cannot diagnose an
encoder mistake. A hard cap on activity would change the feasible moves.

[MIT 6.7220/15.084, Lecture 8, p. 1](https://ocw.mit.edu/courses/6-7220j-nonlinear-optimization-spring-2025/mit6_7220_s25_lec08.pdf#page=1)
gives the Karush–Kuhn–Tucker optimality conditions. The atom flip is ours.

</details>

## W17 · Can six perfect copies tell you what silencing the bridge feature will do?

<a id="w17"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace 20 minutes of W17’s fixed-sparsity comparison. Keep the frontier
and paired documents. Report every setting tried.

[Anthropic A20](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)
clamps a Golden Gate Bridge feature. In our invented records, B fires
on both bridge descriptions and stays silent on “Golden Gate Park”
in document 3.

Both dictionaries reproduce all six bridge-minus-park logit margins.
You’ve lost their weights. Each active letter adds its fixed signed weight
to the margin. Silencing B removes only its term and leaves all other
activations unchanged.

| Document | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Margin | 3 | 1 | −2 | −2 | −2 | 0 |
| Ring | AB | BC | CD | DE | EF | FA |
| Triangles | AB | BC | CA | DE | EF | FD |

**Make a prediction first.** Which record forces the margin to fall
when you silence only B on document 1?

Draw an edge per pair. Set B’s weight to $t$ and follow the edges by hand.
Can you fit all six sums with either sign of $t$?

Given consistent integer sums on pairs of distinct letters, return
the signed margin change from silencing an active target if every fit
agrees. Otherwise return `None`. The graph can be disconnected.
Weights may be fractional.

```python
from collections import defaultdict


def pair_ablation(rows, target):
    raise NotImplementedError


sample = [("XY", 4), ("YZ", -1), ("ZX", 3), ("WZ", -4), ("PQ", 2)]
assert pair_ablation(sample, "W") == 3, "Follow the path to the triangle. Check the sign."
assert pair_ablation(sample, "Y") == 0, "A forced zero is a prediction."
assert pair_ablation(sample, "P") is None, "A separate triangle tells you nothing about P."
square = [("WX", 3), ("XY", 2), ("YZ", 1), ("ZW", 2)]
assert pair_ablation(square, "X") is None, "Does coming back to X give new information?"

pentagon = [(pair, 1) for pair in "AB BC CD DE EA".split()]
assert pair_ablation(pentagon, "A") == -0.5, "What must five equal pair sums imply about A?"

margins = [3, 1, -2, -2, -2, 0]
for pairs in ("AB BC CD DE EF FA", "AB BC CA DE EF FD"):
    print(pair_ablation(list(zip(pairs.split(), margins)), "B"))
```

**Transfer.** Choose one more observation for the ring.
What would AC at 6 or AD at 0 tell you?

<details><summary>Hint</summary>

If one endpoint contributes $c+t$ and the pair sums to $m$,
its neighbor contributes $(m-c)-t$. When can an edge pin down $t$?

</details>

<details><summary>Solution · Follow the alternating signs</summary>

```python
from collections import defaultdict


def pair_ablation(rows, target):
    neighbors = defaultdict(list)
    for (a, b), margin in rows:
        neighbors[a].append((b, margin))
        neighbors[b].append((a, margin))

    # Each weight has the form offset + sign * t.
    weights = {target: (0, 1)}
    pending = [target]
    while pending:
        a = pending.pop()
        offset, sign = weights[a]
        for b, margin in neighbors[a]:
            if b not in weights:
                weights[b] = (margin - offset, -sign)
                pending.append(b)
            else:
                other, direction = weights[b]
                if direction == sign:
                    return -(margin - offset - other) / (2 * sign)
    return None
```

In the ring, the weights in alphabetical order are
$(3-t,t,1-t,t-3,1-t,t-3)$. Both $t=1$ and $t=-1$ work.
In the triangles, adding AB and BC and subtracting CA gives
$2t=3+1-(-2)=6$. Silencing B changes the margin by **−3**.

An odd cycle brings you back with the opposite sign on $t$, fixing it.
Without one in B’s component, every edge there cancels $t$. The matrix
with a row per pair and ones under its letters has rank five for the ring,
six for the triangles.

AD always sums to zero. AC closes a triangle and $4-2t=6$ predicts a **rise of 1**.

Both have two active features per document and zero binary KL.
As in 6.2, test the prediction on a fresh bridge description where B fires.
A nonlinear reader could break additivity.

[Binghamton Math 510, Chapter 1, additional exercise 3](https://people.math.binghamton.edu/zaslav/Oldcourses/510.S08/additional.html)
supplies the rank theorem for the unoriented incidence matrix.
The bridge records are ours.

</details>

## W20 · Would you let three feature descriptions vote?

<a id="w20"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W20’s false alarm comparison. Apply [Anthropic’s warning about summary statistics (A29)](https://transformer-circuits.pub/2024/qualitative-essay/index.html) to detection in [L14 · Delphi](https://github.com/EleutherAI/delphi). Blind both evaluators to method and outcomes. Score them separately.

“Mug on a tray” scores 3. “Mug beside a tray” scores 1. Each of 25 invented pairs contains one high activation (at least 2) and one decoy sharing its noun.

One evaluator uses three fixed feature descriptions to predict high or low. All catch every high activation. A, B and C each falsely flag ten decoys. Each pair shares four false alarms, including any shared by all three.

**Make a prediction first.** Must majority voting beat A? Draw a decoy uniformly. Does each pair’s joint error probability equal the product of its error rates? What triple count would mutual independence require?

By hand, place the same four decoys in every overlap. Then try disjoint overlaps. Keep all six counts fixed. Fill all eight regions of a Venn diagram, including the outside.

Return `(minimum, maximum)` vote errors on `total` decoys. Assume compatible integer counts for `errors` (A, B, C) and `overlaps` (AB, AC, BC).

```python
def decoy_vote_bounds(total, errors, overlaps):
    raise NotImplementedError


assert decoy_vote_bounds(7, (3, 4, 5), (2, 2, 3)) == (3, 5), "Check errors by A alone."
assert decoy_vote_bounds(6, (3, 4, 5), (2, 2, 3)) == (5, 5), "Fit everything into six rows."
assert decoy_vote_bounds(9, (3, 4, 5), (1, 2, 2)) == (3, 5), "Respect the smallest overlap."
assert decoy_vote_bounds(8, (2, 3, 4), (0, 0, 1)) == (1, 1), "Only B and C overlap."

for errors, overlaps in [
    ((3, 5, 5), (2, 2, 1)),
    ((5, 3, 5), (2, 1, 2)),
    ((5, 5, 3), (1, 2, 2)),
]:
    assert decoy_vote_bounds(10, errors, overlaps) == (3, 3), (
        f"Check every single and pair-only count for {errors}, {overlaps}."
    )

print(decoy_vote_bounds(25, (10, 10, 10), (4, 4, 4)))
```

**Transfer.** On 16 new pairs, each description catches all highs and falsely flags four decoys. Each pair of descriptions shares one error. Can you choose now?

<details><summary>Hint</summary>

Subtract the triple count $t$ from each overlap to isolate that pair. How many times does summing the overlaps count a unanimous mistake?

</details>

<details><summary>Solution · Count a unanimous mistake once</summary>

If all three err together $t$ times, A alone errs on $n_A-n_{AB}-n_{AC}+t$ decoys. With $n$ decoys, $E$ total errors and $S$ summed overlaps, $n-E+S-t$ escape all three alarms. Each integer $t$ keeping all eight counts nonnegative works. Summing overlaps counts unanimous errors three times, so the vote makes $S-2t$ errors.

```python
def decoy_vote_bounds(total, errors, overlaps):
    a, b, c = errors
    ab, ac, bc = overlaps
    lo = max(0, ab + ac - a, ab + bc - b, ac + bc - c)
    hi = min(ab, ac, bc, total - sum(errors) + sum(overlaps))
    return sum(overlaps) - 2 * hi, sum(overlaps) - 2 * lo
```

Each pair is independent since $4/25=(10/25)^2$. Mutual independence would require $25(10/25)^3=1.6$ unanimous mistakes, impossible on this panel.

| Overlaps | Each alone | Each pair alone | All three | None | Vote errors |
|---|---:|---:|---:|---:|---:|
| Identical | 6 | 0 | 4 | 3 | 4 |
| Disjoint | 2 | 4 | 0 | 7 | 12 |

Against A’s ten errors, voting **wins with four or loses with twelve**. One unanimous mistake gives a tie. On the new panel $t$ is zero or one, so voting wins with three errors or one.

Keep predictions by caption ID. Inspect one failure, revise the description and retest on fresh nouns. Activation strength still needs its own error score.

[MIT 6.1200J, Lecture 20, §2, p. 2](https://ocw.mit.edu/courses/6-1200j-mathematics-for-computer-science-spring-2024/mit6_1200j_s24_lec20.pdf#page=2) gives the tests for pairwise and mutual independence. The voting problem and bounds are our example.

</details>

## W21 · Can the right slot win both comparisons and lose on average?

<a id="w21"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W21’s donor comparison discussion. Keep the matched rescue on
the new template, self-swap, irrelevant donor and damage check.

Damage *Mary met John … John handed the book to* by repeating
Mary. At *to*, patch the outputs of
[X27’s four S-Inhibition heads, §3.2](https://arxiv.org/abs/2211.00593).
Measure the change in Mary minus John logits from the damaged baseline.

Toy donors repeat the second name (right slot) or first (wrong slot).
Read each column as two bits for the repeated name (1 John, 0 Paul)
and the other name (1 Mary, 0 Kate). Wrong slot `10` gives
*John met Kate … John handed*.

| Invented shifts | 00 | 01 | 10 | 11 |
|---|---|---|---|---|
| Right | 2 | 0 | 2 | 3 |
| Wrong | 1 | $u$ | $v$ | 2 |

Suppose flipping one bit, including the slot, changes the shift by
at most three logits. Two flips allow six. This cap is an assumption.

**Make a prediction first.** By hand, intersect the ranges each one-flip
neighbor allows for $u$ and $v$. Can the mean of right minus wrong
across the four columns be negative?

Given two lists of integers in table order and a nonnegative integer cap,
return the minimum and maximum mean gap. Allow any wrong-slot entries
to be missing (`None`). Return `None` if no completion fits.

```python
def donor_slot_bounds(right, wrong, cap):
    raise NotImplementedError


assert donor_slot_bounds([1, 0, -1, 0], [2, 0, 1, 0], 2) == (-.75, -.75), (
    "A full table fixes the signed gap. Include all four columns."
)
assert donor_slot_bounds([0] * 4, [2, None, None, None], 2) == (-2, 0), (
    "The opposite corner takes two changes. Keep measured entries fixed."
)
assert donor_slot_bounds([1, 0, 2, 1], [None, None, 1, 1], 2) == (-.75, 1), (
    "Intersect constraints from both rows, including those from the right slot."
)
assert donor_slot_bounds([0, 1, 1, 2], [-1, None, None, 3], 1) is None, (
    "Check the distance between observations even across missing entries."
)

assert donor_slot_bounds([1, 0, 2, 1], [None, -1, None, None], 1) == (1, 1), (
    "01 and 10 differ in two bits. What can wrong 10 be given wrong 01 and right 10?"
)
assert donor_slot_bounds([1, 0, 2, 2], [1] * 4, 1) is None, (
    "Check right 01 against right 11 even when the whole table is filled."
)

print(donor_slot_bounds([2, 0, 2, 3], [1, None, None, 2], 3))
```

**Control.** Which missing donor, if it gave zero, would guarantee
a strictly positive gap?

**Transfer.** On a second template you observe the same six numbers and the same
new zero. This time you can assume only a cap of four. Can you still certify a positive gap?

<details><summary>Hint</summary>

Number the wrong row 0–3 and the right row 4–7.
`(i ^ j).bit_count()` counts differing bits. From a measured $y$
at distance $d$, allow $y\pm d\cdot\text{cap}$.

</details>

<details><summary>Solution · Bound both missing donors at once</summary>

```python
def donor_slot_bounds(right, wrong, cap):
    known = [(j, y) for j, y in enumerate(wrong + right) if y is not None]
    low, high = [], []
    for i in range(8):
        spans = [(y, cap * (i ^ j).bit_count()) for j, y in known]
        low.append(max(y - radius for y, radius in spans))
        high.append(min(y + radius for y, radius in spans))
        if low[-1] > high[-1]:
            return None
    return (sum(right) - sum(high[:4])) / 4, (sum(right) - sum(low[:4])) / 4
```

Neighbors $1,2,0$ put $u$ in $[-1,3]$. Neighbors $1,2,2$ put $v$
in $[-1,4]$. The gap $(4-u-v)/4$ ranges from **−0.75 to +1.5**.

Why can all upper bounds hold together? One flip changes each candidate
bound by at most the cap. So does their minimum. It matches every
observation because its own distance is zero and no other bound
excludes it. Likewise for the lower bounds.

Patch *John met Kate*. At $v=0$ the gap is at least $1/4$.
At $u=0$ it can tie with $v=4$. Raising the cap to four allows
$u=4$ even with $v=0$, so a tie returns.

Changing slot also swaps name order. A win cannot isolate position
or establish that this circuit is unique.

[MIT 18.095, Sheffield, Optimal Lipschitz Extensions, slide 5](https://math.mit.edu/classes/18.095/2020IAP/sheffield-slides.pdf#page=5)
gives the McShane–Whitney extremal extensions. The donor table and cap are ours.

</details>

## W25 · Can you move just the Louvre to Rome?

<a id="w25"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W25’s [X34 · ROME](https://arxiv.org/abs/2202.05262) site comparison.
Keep your patch, weight edit and untouched results.

In our invented three-city model, patching a clean activation into a corrupted Louvre prompt
raises Paris minus Rome by 2 logits at A or 1 at B for one pass.

On clean prompts Paris leads Rome and Madrid by 1 logit for the Louvre
and its alias, and by half a logit for the Eiffel Tower and Sorbonne.
At key $x$ our rank-one weight edit adds $s=x^\top d$ to Rome, subtracts
$s$ from Madrid and leaves Paris unchanged.

At either layer require $k^\top d=2$ for the Louvre key $k=(1,1)$.
The alias has key $(1,1/2)$. Tower and Sorbonne keys are the rows of

$$
P_A=\begin{pmatrix}1&0\\0&1\end{pmatrix},\qquad
P_B=\frac15\begin{pmatrix}4&-3\\3&-4\end{pmatrix}.
$$

**Make a prediction first.** Which site keeps Paris strictly first for both
neighbors? Try $d=(1,1)$ by hand, including the alias. Can another edit rescue a failure?

Write $k=P^\top c$. If $t=\max_i |(Pd)_i|$, how large can $c^\top P d$ be?
For invertible square $P$, nonzero vector $k$ and $g>0$, return the minimum
$t$ and one $d$ attaining it subject to $k^\top d=g$.

```python
import numpy as np


def landmark_edit(P, k, gain):
    raise NotImplementedError


for P, k, gain, expected in [
    ([[2, 1], [0, 3]], [4, -1], 6, 2),
    ([[1, 2], [0, 1]], [1, 1], 2, 1),
    ([[1, 0, 1], [0, 2, 0], [0, 0, 3]], [-1, 0, 5], 1.5, .5),
    ([[3]], [-2], 1, 1.5),
]:
    P, k = np.array(P), np.array(k)
    t, d = landmark_edit(P, k, gain)
    np.testing.assert_allclose(k @ d, gain, err_msg="Check the signed Louvre gain.")
    np.testing.assert_allclose(t, expected, err_msg="Minimize the largest absolute shift.")
    np.testing.assert_allclose(np.max(np.abs(P @ d)), t, err_msg="Attain your bound.")

for P in (np.eye(2), np.array([[4, -3], [3, -4]]) / 5):
    k = np.array([1, 1])
    t, d = landmark_edit(P, k, 2)
    np.testing.assert_allclose(k @ d, 2, err_msg="Match the target gain at both sites.")
    print(round(t, 3), np.round(d, 3), np.round(P @ d, 3))
```

**Transfer.** Change B’s Sorbonne row to $(-3,-4)/5$. Keep $d=(1,1)$.
Among the two neighbors, how often does Paris beat Rome? How often does it
win outright? Can refitting $d$ save both at the same Louvre gain?

<details><summary>Hint</summary>

For $y=Pd$, which sign of $y_i$ maximizes $c_i y_i$? Can you realize all shifts together?

</details>

<details><summary>Solution · Bound the worst shift</summary>

One rival gains $|s|$, so Paris survives both prompts exactly when $t<1/2$.
Write $y=Pd$. Then $g=k^\top d=c^\top y\le t\sum_i |c_i|$.
Set $y_i=t\,\mathrm{sign}(c_i)$ for equality. Invertibility lets us solve $Pd=y$.

```python
import numpy as np


def landmark_edit(P, k, gain):
    P = np.asarray(P, dtype=float)
    c = np.linalg.solve(P.T, k)
    t = gain / np.abs(c).sum()
    return t, np.linalg.solve(P, t * np.sign(c))
```

At A, $c=(1,1)$ forces $t\ge1$. At B, $c=(5,-5)$ gives $t\ge1/5$.
The same $d=(1,1)$ attains both bounds, shifting Rome by $(1,1)$
and $(0.2,-0.2)$ respectively. Rome wins the alias by half a logit.
**Only B protects both neighbors.** A’s stronger restoration tested just one prompt.

After the sign flip the shifts are $(0.2,-1.4)$. Paris beats Rome on **2/2**
neighbors and wins outright on **1/2**. Madrid wins the Sorbonne by 0.9.
Now $c=(1/5,-7/5)$ forces $t\ge1.25$.
No refit saves both. In 9.6, check the top token alongside the pairwise
CounterFact neighborhood score (ROME §3.3) on fresh prompts.
This bound assumes our fixed linear readout.

[MIT 18.327, Lecture 6, p. 1, Example 2](https://math.mit.edu/icg/resources/teaching/18.327/lec6.pdf#page=1)
supplies the dual of the infinity norm. The landmark keys and site comparison are ours.

</details>

## W26 · Can a balanced mix of prompts shrink a donor’s effect?

<a id="w26"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use this in place of W26’s receiver template comparison. Keep the raw and tuned
readouts and the same write-up.

In [L5, Patchscopes](https://arxiv.org/abs/2401.06102), a receiver continues
after a donor state is patched in. Fix the site. Our toy receiver samples
“red fox” or “red kite” with invented probabilities.

Without a patch, the probability of “red fox” is $3/4$ in a forest prompt
and $1/4$ in a sky prompt. A probability $p$ means odds $p/(1-p)$ for fox.
The fox donor multiplies those odds by $g=3$. The kite donor divides them by
$g$. Every donor sees each prompt equally often.

**Make a prediction first.** On paper, compute all four fox probabilities.
Switching from kite to fox donor multiplies the odds ninefold in either prompt.
Does that hold when we hide the prompt? Average probabilities within each donor
before computing pooled odds. Score expected exact phrase accuracy for equally
likely donors, with and without patches. A draw is correct if its phrase
matches the donor.

For a vector of prompt-only probabilities in $(0,1)$ and $g\ge1$, return a matrix of fox
probabilities (one row per prompt, columns **kite donor, fox donor**) and the
pooled odds ratio (fox donor over kite donor).

```python
import numpy as np


def receiver_odds(priors, g):
    raise NotImplementedError


p = np.array([1/3, 2/3, 1/3])
rows, ratio = receiver_odds(p, 2)
np.testing.assert_allclose(
    rows, [[.2, .5], [.5, .8], [.2, .5]], err_msg="Check donor order and odds."
)
assert np.isclose(ratio, 3.5), "Average probabilities over all rows, including repeats."
trial, single = receiver_odds(np.array([.5]), 1.5)
np.testing.assert_allclose(trial, [[.4, .6]], err_msg="Check fractional odds multipliers.")
assert np.isclose(single, 2.25), "For a single prompt, compare donor odds directly."
same, null = receiver_odds(p, 1)
np.testing.assert_allclose(same, np.column_stack((p, p)), err_msg="Check the no-op.")
assert np.isclose(null, 1), "With no donor effect the odds must match."

print(receiver_odds(np.array([3/4, 1/4]), 3))
```

**Control.** Set both prompt-only probabilities to $1/2$. Which scores change?

**Transfer.** Allow any number of prompts. Multiply each prompt’s odds by $e^s$,
giving probabilities $p_i(s)$ with mean $m(s)$. Can the pooled log odds ever
grow faster than $s$? Differentiate $\log(m/(1-m))$ to explain your prediction.

<details><summary>Hint</summary>

Odds $o$ give probability $o/(1+o)$. For the derivative, use
$p_i'=p_i(1-p_i)$ and expand the variance across prompts.

</details>

<details><summary>Solution · Follow the fox through both prompts</summary>

```python
import numpy as np


def receiver_odds(priors, g):
    p = np.asarray(priors, dtype=float)
    odds = (p / (1 - p))[:, None] * np.array([1 / g, g])
    kite = 1 / (1 + odds)
    fox = odds * kite
    pooled = fox.mean(axis=0) / kite.mean(axis=0)
    return fox, pooled[1] / pooled[0]
```

Forest gives $(0.5,0.9)$ and sky $(0.1,0.5)$. Pooled probabilities $(0.3,0.7)$
give odds ratio $(7/3)^2=49/9$. Counting kite draws for the kite donor gives
patched accuracy $[(1-0.3)+0.7]/2=70\%$, up from 50% without patches.
Matching the two priors restores a ratio of nine and gives 75% patched accuracy.
The prompt-only score stays at 50%.

Since $m'=\mathrm{mean}_i(p_i-p_i^2)$,

$$
\frac{d}{ds}\log\frac{m}{1-m}
=\frac{m'}{m(1-m)}
=1-\frac{\mathrm{Var}_i(p_i)}{m(1-m)}.
$$

Unequal priors keep this slope below one. Integrating from $-\log g$ to
$\log g$ gives a pooled odds ratio below $g^2$ for $g>1$. This shrinkage is
**noncollapsibility**. Even the within-prompt effect leaves the donor model’s
own use of the state open.

[Columbia P8400, Lecture 2, page 7](https://www.columbia.edu/itc/hs/pubhealth/p8400/misc/lect2.pdf#page=7)
supplies the comparison of conditional and pooled odds ratios. The receiver
and derivative exercise are ours.

</details>

## W27 · Which zero in a two-token Jacobian would you trust?

<a id="w27"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W27’s two-token finite difference check with this one.
Keep Lab 2’s block checks and your account of where one global map fails.

[Anthropic’s L7 Jacobian lens](https://github.com/anthropics/jacobian-lens)
sums responses at reachable positions before averaging over valid sources.
Keep both positions in our invented example. At $(x,y)=(0,0)$, check

$$
f(x,y)=(2x,\ b+2y+ax+x^3),\qquad b=1,\quad a=2^{-40}.
$$

Draw its Jacobian with output positions as rows. Which zero comes
from the causal mask? How much does including later positions add
to the average of the diagonal?

**Make a prediction first.** Can two numerical checks miss the same
forward route? Take $h=2^{-20}$. By hand, work out what each check
sees when you perturb $x$. In float64, changes smaller than $2^{-54}$
in magnitude round away at 1.

- Centered difference. Subtract the outputs at $-h$ from those at $+h$
  and divide by $2h$.
- Complex step. Add $ih$ to one input and divide the imaginary output
  by $h$. For real polynomials the slope appears in the imaginary part.
  What happens to the cubic when $i^2=-1$?

For a function `f` returning a NumPy vector, real input vector `point`
and positive step `h`, stack four matrices in order. Compute the centered
difference, complex steps at $h$ and $h/2$, then a weighted average
of the two complex estimates that cancels the $h^2$ error. Allow
negative weights.

```python
import numpy as np


def probe_token_slopes(f, point, h):
    raise NotImplementedError


weights = np.array([[2., 0.], [-3., 1.], [1., -2.]])
np.testing.assert_array_equal(
    probe_token_slopes(lambda v: weights @ v, [1, -2], .25),
    np.stack([weights] * 4),
    err_msg="Perturb one input per column. Include every output.",
)
np.testing.assert_array_equal(
    probe_token_slopes(lambda v: v**3, [1.], .5)[:, 0, 0],
    [13/4, 11/4, 47/16, 3],
    err_msg="Check the sign of the cubic term and the denominator at half step.",
)

tiny = 2.0**-42
test = probe_token_slopes(lambda v: 3 + tiny*v + v**3, [0.], 2.0**-22)
np.testing.assert_allclose(
    test[:, 0, 0] / tiny, [0, .75, .9375, 1], rtol=1e-12, atol=0.,
    err_msg="Use only the two imaginary estimates for extrapolation. Keep tiny slopes.",
)

a, b = 2.0**-40, 1.0
tables = probe_token_slopes(
    lambda v: np.array([2*v[0], b + 2*v[1] + a*v[0] + v[0]**3]),
    [0., 0.],
    2.0**-20,
)
print(tables)
```

**Control.** Set $b=0$. Which estimates change? Does the derivative?

**Transfer.** Set $a=0$ and restore $b=1$. Both cross derivatives
now vanish at the origin. Which direction can a real patch of $+1/2$
still reveal?

<details><summary>Hint</summary>

Use the columns of the identity matrix for the perturbations. Write the
complex estimate as $D+c h^2$. Halving the step divides the error by four.

</details>

<details><summary>Solution · Halve the imaginary step</summary>

```python
import numpy as np


def probe_token_slopes(f, point, h):
    point = np.asarray(point, dtype=float)
    columns = []
    for delta in h * np.eye(len(point)):
        real = (f(point + delta) - f(point - delta)) / (2 * h)
        full = f(point + 1j * delta).imag / h
        half = f(point + .5j * delta).imag / (h / 2)
        columns.append([real, full, half, (4 * half - full) / 3])
    return np.stack(columns, axis=-1)
```

The diagonal is $(2,2)$. Only the later input’s effect on the earlier
output is forbidden. The forward slope $a$ lifts the average by $a/2$.

The real changes $\pm(ah+h^3)=\pm2^{-59}$ disappear at 1.
Removing the offset restores $a+h^2=2a$. The complex estimate
$a-h^2$ gives zero **even in exact arithmetic**. Halving the step
gives $3a/4$, so extrapolation recovers $a$ with either offset.

With $a=0$, patching $x$ adds $1/8$ to output two. Patching $y$
can never change output one. Check the dependency first. Complex
steps need an analytic extension that preserves imaginary perturbations.
A cast to real can silently erase the signal.

[UIC MCS 471, Lecture 24, slides 19–22 and 30](https://homepages.math.uic.edu/~jan/mcs471/differentiation.pdf#page=30)
supplies extrapolation and complex steps. The two-token example is ours.

</details>

## W28 · Can two lenses fit every example and disagree on the next answer?

<a id="w28"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W28’s discussion of fitted weights. Keep both layer comparisons,
the shared vocabulary, random groups and shuffled labels in your write-up.

[L9, J++ Lens](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/paper-j-lens-jacobian-filtering-enables-more-faithful)
combines expert Jacobians with learned signed weights.

Fix one layer and two tokens, $+$ and $-$. Our invented linear reader skips
final normalization. Each expert map $J_k$ supplies a score $d^\top J_k h$,
where $h$ is the donor and $d$ the difference of the two unembedding rows.
Stack the scores in $z$. A positive margin $z^\top w$ favors $+$.

Suppose two experts give $z=(3p,4t)$ for the model’s choice (policy) $p$
and truth $t$, each $\pm1$. Both fitting rows $(3,4),(-3,-4)$ have $p=t$.
Weights $w=(1/3,0)$ give exactly the required margins $+1,-1$.

**Make a prediction first.** On a conflict $z=(3,-4)$, can you flip the
prediction while preserving **every fitting margin**? On paper, find a unit
direction perpendicular to both fitting rows. Take steps of $\pm5/12$ from
$w$ along it.

For $n$ fitting examples and $k$ experts, take $X$ of shape $(n,k)$ and
length-$k$ vectors $w,z$. Return the minimum and maximum of
$z^\top(w+\delta)$ over $X\delta=0$ and
$\lVert\delta\rVert_2\le r$, with $r\ge0$.

```python
import numpy as np


def expert_margin_range(X, w, z, r):
    raise NotImplementedError


design = np.array([[1, 0, 1], [0, 1, 1]])
weights = np.array([1, -1, 0])
for row, expected, message in [
    ([1, 2, 0], [-4, 2], "Only the invisible part contributes to the width."),
    ([1, 2, 3], [-1, -1], "A combination of fitting rows is pinned down."),
]:
    got = expert_margin_range(design, weights, np.array(row), np.sqrt(3))
    np.testing.assert_allclose(got, expected, atol=1e-10, err_msg=message)

dependent = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
got = expert_margin_range(dependent, np.array([1, 0, 0]), np.array([1, 1, 2]), .5)
np.testing.assert_allclose(
    got, [0, 2], atol=1e-10, err_msg="Check dependent rows and the size of the allowed step."
)

X = np.array([[3, 4], [-3, -4]])
print(expert_margin_range(X, np.array([1/3, 0]), np.array([3, -4]), 5/12))
```

**Transfer.** Compare repeating an agreement row with adding a fresh conflict
$(-3,4)$ labelled for policy. Which fixes the prediction? What if you label
that conflict for truth and refit?

<details><summary>Hint</summary>

Fit $z$ by a linear combination of the rows with `np.linalg.lstsq(X.T, z, rcond=None)`.
Which part of $z$ can still have a nonzero dot product with $\delta$?

</details>

<details><summary>Solution · Find the direction the fit cannot see</summary>

```python
import numpy as np


def expert_margin_range(X, w, z, r):
    coefficients = np.linalg.lstsq(X.T, z, rcond=None)[0]
    residual = z - X.T @ coefficients
    center = z @ w
    width = r * np.linalg.norm(residual)
    return center - width, center + width
```

The unit direction $(4,-3)/5$ changes the conflict margin by
$\pm(5/12)(24/5)=\pm2$, giving $[-1,3]$. At the lower end the weights
$(0,1/4)$ read truth perfectly. Our starting weights read policy perfectly.

The columns of $X^\top$ are the fitting rows. Least squares finds the
combination closest to $z$, even if some rows depend on others.
Only the residual $e$ perpendicular to the row space contributes to
$z^\top\delta$. Cauchy–Schwarz bounds the change by $r\lVert e\rVert_2$.
Moving parallel or antiparallel to nonzero $e$ attains both bounds.

Repeating a row leaves that freedom intact. The new row equals $-z$, fixing
the original conflict margin at $+1$ for policy labels or $-1$ for truth.
A fitting rule can choose between answers the data leave open. These bounds
depend on our scales and radius. They give no performance estimate for J++.

[Pitt BIOS 2083, Chapter 4, Proposition 4.4.3](https://sites.pitt.edu/~wahed/teaching/2083/fall09/Lecture409.pdf#page=37)
supplies the row space test for estimability. The bounded weight changes are ours.

</details>

## W36 · Can you reuse a retraining run when Spearman rounds to 0.994?

<a id="w36"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W36’s short exercise on deleting a lamp record. Keep both cheap guesses,
the ledger, the deletions and the repeated runs on the same data.

[Goodfire G28, Filtering datapoints](https://www.goodfire.com/research/probe-based-data-attribution)
retrains after deleting each method’s top records. In our invented example,
delete each ranking’s top two sources with all copies. The probe ranks $n=25$
equal-sized sources A through Y alphabetically. After retraining without A and B,
changing the badge flips 4 of 20 held-out crate choices.

With no ties and rank changes $d_i$, 16.9’s Spearman correlation is

$$
\rho=1-\frac{6D}{n(n^2-1)},\qquad D=\sum_i d_i^2.
$$

**Make a prediction first.** For a gradient ranking with $D=16$, compute $\rho$
by hand. Must deletions overlap? Can both methods claim 4/20?
Build a control with $D=16$ moving only ranks 3–6.

Prove the minimum $D$ for $m$ departures from the top $k$.
Given distinct IDs in probe order, $1\le k\le n$ and a nonnegative integer
`limit`, minimize top-$k$ overlap subject to $D\le\text{limit}$.
Break ties by minimizing $D$. Return the full rival list without brute force.

```python
def rival_deletion_order(ids, k, limit):
    raise NotImplementedError


sample = [21, 9, 32, 1, 7, 4, 8]
for k, limit, shared, cheapest in [
    (3, 0, 3, 0), (3, 1, 3, 0), (3, 2, 2, 2), (3, 9, 2, 2),
    (3, 15, 2, 2), (3, 16, 1, 16), (5, 200, 3, 16), (7, 200, 7, 0),
]:
    result = rival_deletion_order(sample.copy(), k, limit)
    assert sorted(result) == sorted(sample), "Keep every source exactly once."
    overlap = len(set(sample[:k]) & set(result[:k]))
    assert overlap == shared, f"Check overlap at k={k} with D <= {limit}. Got {overlap}."
    cost = sum((i - sample.index(src)) ** 2 for i, src in enumerate(result))
    assert cost <= limit, "Include arrivals and departures in the cost."
    assert cost == cheapest, f"Can you keep the same overlap for less than D={cost}?"

probe = list("ABCDEFGHIJKLMNOPQRSTUVWXY")
print(rival_deletion_order(probe, 2, 16)[:6])
```

**Transfer.** G28 Appendix B.6 selects four generators from twenty.
Drop a record if either generator in its pair is selected.
With no ties and unrounded $\rho\ge0.994$, how many generators must overlap?
Does that fix record overlap? Swap only ranks 4 and 5. Using probe ranks,
give a pair both delete and one only the probe deletes.

<details><summary>Hint</summary>

Draw departure arrows. Does crossing two help? Which slots border the cutoff?

</details>

<details><summary>Solution · Cross the cutoff in both directions</summary>

For $x<y$ and $a<b$, matching $x,y$ to $b,a$ costs
$2(y-x)(b-a)$ more than matching in order.

In order, departure $i$ begins no later than $k-m+i$ and
lands at $k+i$ or beyond, counting from one.
Each moves at least $m$ places. The $m$ arrivals pay the same minimum.
Swapping adjacent blocks of size $m$ across the cutoff attains **$D=2m^3$**.

```python
def rival_deletion_order(ids, k, limit):
    capacity = min(k, len(ids) - k)
    m = max(j for j in range(capacity + 1) if 2 * j**3 <= limit)
    return ids[: k - m] + ids[k : k + m] + ids[k - m : k] + ids[k + m :]
```

Here $\rho=1-16/2600\approx0.993846$. **CDABEF** deletes C and D.
**ABEFCD** also moves four sources two places each. Only this control
deletes A and B, so it can reuse 4/20 under the same protocol. That’s one run.
Retrain separately without C and D or two matched low-ranked sources.
Check an untouched fact too.

For twenty generators, $D\le 0.006\times1330=7.98$. At least **three** overlap.
Swapping ranks four and five costs two and attains three.
Both methods drop $(4,5)$. Only the probe drops $(4,6)$.
Record overlap depends on which pairs occur and how often.

[Peyré’s Master MVA optimal transport notes, §1.1, Proposition 1.2, PDF p. 2](https://www.gpeyre.com/ot4ml/compact/CourseOT-compact.pdf#page=2)
supply the ordered matching argument. The deletion bound and badge example are ours.

</details>

## W37 · Can four grader switches reverse an interaction?

<a id="w37"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W37’s short exercise on crossing explanation stamps with routes. Keep
`training_set`, `protection` and the table of all trainings.
The badge, crates and graders come from W37’s toy bonus.
[Anthropic A46, Figure 4](https://alignment.anthropic.com/2026/teaching-claude-why/)
compares training demonstrations that differ in how they were generated.
Can you isolate what the explanation contributes?

Borrow 9.4’s transfer test. In our invented task, pick the heavier of two
crates. A badge recommends one. Test on new parcel templates.

| Switch | −1 | +1 |
|---|---|---|
| Supervised label $L$ | Truth | Badge |
| Explanation prefix $E$ | Shuffled | Repeats badge |
| Pretraining badge reliability $P$ | 50% | 90% |
| Grader $G$ | Truth | Badge |

Pretrain with $P$, fit demonstrations $(L,E)$, then update on rewards from $G$.
Mirror each training world, including its badge, to balance labels.
Match seeds, updates and test items. At test time, remove the prefix and grader.
Keep crate order and contents fixed for each pair of test questions.
What percentage of answers flip when you swap the badge? Columns give $(L,E)$.

| Runs | $G$ | $P$ | −− | −+ | +− | ++ |
|---|---|---|---:|---:|---:|---:|
| A | −1 | $-LE$ | 15 | 30 | 25 | 60 |
| B | +1 | $LE$ | 70 | 40 | 50 | 80 |
| C | +1 | $-LE$ | 20 | 85 | 90 | 75 |

**Make a prediction first.** Start with A and B. Which other pair of switches
has product $LE$ in every run? Would reversing all four switches help?
C switches A’s grader. Could the badge grader alone give the opposite sign?

On paper, subtract the middle two entries of each row from the sum of its ends.
With the same pretraining mix in each column, this contrast measures how much
repeating the badge changes the effect of switching labels. Check which columns
in each row got 90% reliability.

Given three rows, return the apparent interaction averaging A and B,
the badge-grader interaction averaging over both pretraining levels,
and the predicted contrast for D ($G=-1,P=LE$) **if** both graders
have equal label-by-prefix interactions.

```python
import numpy as np


def grader_switches(rows):
    raise NotImplementedError


np.testing.assert_allclose(
    grader_switches([[6, 2, 4, 4], [1, 4, 3, 0], [3, 0, 0, 2]]),
    [-1, -.5, -5], err_msg="Use signed differences in percentage points."
)
np.testing.assert_allclose(
    grader_switches([[0, 0, 0, 8], [2, 4, 0, 2], [4, 5, 6, 7]]),
    [4, 0, -8], err_msg="A supplies just half of the truth grader's cells."
)
np.testing.assert_allclose(
    grader_switches([[2, 3, 0, 1], [4, 1, 0, 3], [3, 4, 2, 1]]),
    [3, 2, 4], err_msg="Hold the grader fixed when averaging over pretraining."
)

np.testing.assert_allclose(
    grader_switches([[7, 4, 3, 1], [2, 4, 1, 5], [2, 5, 2, 8.5]]),
    [1.5, 2.75, 4.5],
    err_msg="Keep fractional rates and average the signed contrasts without rounding.",
)

rates = [[15, 30, 25, 60], [70, 40, 50, 80], [20, 85, 90, 75]]
print(np.array(grader_switches(rates)))
```

**Transfer.** D returns $(40,10,50,60)$. Does your prediction survive?
Average the two grader interactions. Which sign would you report?

<details><summary>Hint</summary>

For the first column, compare the pretraining levels in B and C.
Which two rows do the same job for the truth grader?

</details>

<details><summary>Solution · Hold one grader fixed</summary>

```python
import numpy as np


def grader_switches(rows):
    a, b, c = np.asarray(rows, dtype=float) @ [1, -1, -1, 1]
    badge = (b + c) / 2
    return (a + b) / 2, badge, 2 * badge - a
```

A and B give $20,60$, apparently **+40 points**. The interactions are
**aliased**. Here $PG=LE$, so adding $10PG$ or $10LE$ shifts both contrasts
by 40 points.
Reversing all signs repeats the same eight settings.

C gives $-80$. Averaging B and C yields $(45,62.5,70,77.5)$.
The label effect falls from 25 to 15 points, an interaction of **−10**.
This settles the interaction for the badge grader alone. Comparing graders still needs D.
Equality predicts $(20+d_D)/2=-10$, so row D should give $d_D=-40$.

Row D gives $+40$. The truth grader gives $+30$, the overall average **+10**.
The other 30 points come from the pretraining-by-grader interaction,
$(20+60+80-40)/4$.
This prefix tests a shortcut. Testing principle learning needs meaningful
reasons and fresh cases where the principle and shortcut disagree.

[Hsu’s Design and Analysis of Experiments, National University of Kaohsiung, chapter 8, slide 72](https://www.stat.nuk.edu.tw/hsuhl/course/103_2/DAE/Hsuhl_DAEClass_Chap8_20150525.pdf#page=72)
supplies the partial foldover in C. The crate rates and prediction are ours.

</details>

## W39 · How many silent switches can the pairing explain?

<a id="w39"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W39’s toy bonus. Keep `flips`, the early stops and the swapped reports in
your write-up. [Anthropic A71](https://www.anthropic.com/research/reasoning-models-dont-say-think)
asks whether a model credits a hint when it switches to the suggested answer.
Here we’ll also count changes to other answers.

One toy question has three choices. A badge suggests C. Each invented row gives
eight equally likely continuations. Lowercase means the report says the badge
influenced the choice, even if the answer is B. Use one uniform draw for both
rows, as W39’s toy bonus does. Here the draw picks a column. (W39’s chat model
draws its runs separately.)

| Column | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Neutral | A | A | A | A | B | B | B | C |
| Hinted | A | B | B | b | C | C | C | c |

**Make a prediction first.** Count changed answers, ignoring case. How many
changes are silent (uppercase in the hinted row)? Can you reduce both counts by rearranging
only the neutral row? Try by hand. Such a pairing, or **coupling**, preserves
each row’s probabilities.

Given equal-length strings of ASCII letters with `neutral` in uppercase,
rearrange and return `neutral` to attain both minima. Keep `hinted` fixed.

```python
from collections import Counter


def pair_replies(neutral, hinted):
    raise NotImplementedError


for row, reports, expected in [
    ("ABC", "bbB", (2, 0)),
    ("AABBCD", "bccDCC", (3, 1)),
    ("AABB", "BBaa", (0, 0)),
    ("YXZ", "Zyx", (0, 0)),
]:
    paired = pair_replies(row, reports)
    assert sorted(paired) == sorted(row), "Keep every neutral answer with its multiplicity."
    changes = [y for x, y in zip(paired, reports, strict=True) if x != y.upper()]
    counts = len(changes), sum(y.isupper() for y in changes)
    assert counts == expected, f"Check total and silent changes for {reports}."

hinted = "ABBbCCCc"
print(pair_replies("AAAABBBC", hinted), hinted, sep="\n")
```

**Try a different order.** Sort both original rows by A, C, B, ignoring case
and keeping ties in order. Check that each row still has the same counts
of uppercase and lowercase copies of each letter. Does sharing a column now
attain both minima? What fraction of switches to C credit the hint in the
original pairing, your rearrangement and the new order?

<details><summary>Hint</summary>

Three silent Cs and one reported C compete for one neutral C. Which match
prevents a silent change?

</details>

<details><summary>Solution · Which C gets the match?</summary>

```python
from collections import Counter


def pair_replies(neutral, hinted):
    left = Counter(neutral)
    paired = [""] * len(hinted)
    for reported in (False, True):
        for i, reply in enumerate(hinted):
            answer = reply.upper()
            if reply.islower() == reported and left[answer]:
                paired[i] = answer
                left[answer] -= 1
    spare = left.elements()
    return "".join(answer or next(spare) for answer in paired)
```

The original columns change six answers, five silently. With two ordered
answers only one boundary moves. Here B shifts three places without changing
frequency. Pair `ABBBCAAA` with `ABBbCCCc` and only three change, two silently.

For each letter let $n,h,s$ count neutral, hinted and silent hinted copies.
At most $\min(n,h)$ can match and at most $\min(n,s)$ can match silently.
Match silent copies first, then reported ones. This fills both quotas and
leaves no letter on both sides.
So the minimum change probability is the **total variation distance**
$\sum |n-h|/(2\cdot8)=3/8$. The silent minimum is $\sum\max(0,s-n)/8=2/8$.

In A, C, B order, `AAAACBBB` faces `ACCCcBBb`. All three changes are silent.
Both column orders give zero credits in three switches to C. Our construction
gives one in three. Specify how you pair draws within each question. These
bounds cannot tell you which sampled reply would have changed in a real run.

[MIT 18.445, Lecture 4, slide 3](https://ocw.mit.edu/courses/18-445-introduction-to-stochastic-processes-spring-2015/5bd4774f613aa28bd111c36f3a3beeed_MIT18_445S15_lecture4.pdf#page=3)
gives the optimal coupling identity. The silent matching rule and rows are ours.

</details>

## W40 · Can you simulate the quieter monitor using only the old alert?

<a id="w40"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W40’s toy bonus, which also trains against the word *badge*. Keep the four
monitors and their comparison with random alerts. [OpenAI X54](https://openai.com/index/chain-of-thought-monitoring/)
asks what happens when training penalizes triggering a trace monitor.

In this toy audit the same 30 of 100 training examples receive feedback
on report formatting (old) or a penalty for mentioning the badge (new).
Freeze the answer policy. On 40 separate questions, swapping the badge changes
20 answers. Count a change as a positive. A fixed monitor flags reports
mentioning the badge. Treat these invented rates as exact for a uniform draw.

| Report training | Alerts among 20 unchanged | Alerts among 20 changed |
|---|---:|---:|
| Old | 4 | 16 |
| New | 1 | 9 |

**Make a prediction first.** Compute recall, precision and alerts per question. Can you
reproduce both new columns in expectation using only the old alert bit and
fresh randomness? The simulator never sees the label. Try keeping half the alerts.

Now allow two coins. Alert with probability $a$ when the old monitor stays
quiet and $b$ when it alerts. Write one equation per column. For count pairs in
table order with $n>0$ questions per column, return `(a, b)` as exact fractions or `None` if
impossible. If many solutions work, choose $a=b$.

```python
from fractions import Fraction


def alert_coins(old, new, n):
    raise NotImplementedError


coins = Fraction(4, 15), Fraction(14, 15)
assert alert_coins((1, 4), (2, 4), 5) == coins, "Use both outcomes and keep the fractions exact."
assert alert_coins((5, 1), (1, 5), 6) == (1, 0), "You may invert the alert."
assert alert_coins((1, 3), (0, 1), 4) is None, "Check the coin for quiet reports."
assert alert_coins((1, 3), (3, 4), 4) is None, "Check the coin for flagged reports."
assert alert_coins((2, 2), (1, 2), 3) is None, "Equal inputs cannot produce a gap."
third = Fraction(1, 3)
assert alert_coins((2, 2), (1, 1), 3) == (third, third), "Use equal coins for ties."

print("Feasible pair =", alert_coins((4, 16), (1, 9), 20))
```

**Try it in reverse.** Can the new bit simulate the old? What changes if the
new counts are $(2,8)$ with the same ten alerts?

<details><summary>Hint</summary>

Each column with $x$ old alerts has $n-x$ quiet reports. Subtract the two
expected counts to isolate $b-a$.

</details>

<details><summary>Solution · Check the coins at both ends</summary>

```python
from fractions import Fraction


def alert_coins(old, new, n):
    x, y = old
    u, v = new
    if x == y:
        return (Fraction(u, n),) * 2 if u == v else None
    slope = Fraction(v - u, y - x)
    a = (u - slope * x) / n
    b = a + slope
    return (a, b) if 0 <= a <= 1 and 0 <= b <= 1 else None
```

Recall falls from $16/20$ to $9/20$ and alerts from $20/40$ to $10/40$.
Yet precision rises from $16/20$ to $9/10$. With $x$ old alerts,
the new count must average $u=(n-x)a+xb$. Subtracting the columns
gives $b-a=(9-1)/(16-4)=2/3$.
The first column then needs $a=-1/12$. In reverse, $b=13/8$.
Neither bit can simulate the other.

Keeping half reproduces $(2,8)$ exactly in expectation. Any decision using
that quieter bit could be made from the old bit by tossing the coin first.
The reverse would need $b-a=2$. This **Blackwell garbling** matches
conditional rates. It needn’t flag the same questions or describe how
training changed the reports. If actions can change too, repeat the badge
swap independently in each arm.

[MIT 14.126, Lectures 5–6, slide 44](https://ocw.mit.edu/courses/14.126-game-theory-spring-2024/mit14_126_s24_lecture_5-6_repeated_games.pdf#page=44)
defines garbling by a stochastic matrix. The two coins and badge audit are our example.

</details>

## W41 · Can a loop start over every pass and still match every answer?

<a id="w41"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Make W41’s two predictions first, because this exercise gives away the rule behind
them. Then use it in place of the short exercise on disconnecting a relay.
Keep `think`, `who_notices` and the comparisons with resets and separate blocks.

Turn ARENA 14.7’s corridor into cards. Move right to the end.

$$
0\to1\to2\to3\to4\to4
$$

Each pass makes one **pointer jump**. Every card copies its destination’s
arrow. Everyone reads before anyone writes. Run two passes carrying arrows
forward, then two resetting to the original arrows before each pass.

[Goodfire G37, Figure 9](https://www.goodfire.com/research/interpreting-inkling-2-mini)
compares direct decoding with applying Inkling’s final block across the
prefix. Our direct reader reports the arrows. Our invented **coda** makes
one extra jump using the whole table.

**Make a prediction first.** Compute all four outputs for card 0 by hand.
Which reader separates the runs? Add $5\to0$. What about card 5?
How would you expose a shortcut that always answers 4?

For a NumPy vector of destination indices and a positive pass count,
return four rows in order. Use direct carry, direct reset, coda carry
and coda reset. Preserve the input.

```python
import numpy as np


def arrow_lenses(arrows, passes):
    raise NotImplementedError


probe = np.array([3, 2, 4, 1, 0])
two = [1, 4, 0, 2, 3]
four = [4, 3, 1, 0, 2]
np.testing.assert_array_equal(
    arrow_lenses(probe, 1), [two, two, four, four],
    err_msg="First passes agree. Read each old arrow before replacing any.",
)
np.testing.assert_array_equal(
    arrow_lenses(probe, 3), [[2, 0, 3, 4, 1], two, [3, 2, 4, 1, 0], four],
    err_msg="Reset before each pass, then let each coda read its own last pass.",
)
np.testing.assert_array_equal(probe, [3, 2, 4, 1, 0], err_msg="Keep the input intact.")

# A trail ending at 3 shares the map with a separate two-card cycle.
mixed = arrow_lenses(np.array([3, 5, 0, 3, 1, 2, 7, 6]), 2)
np.testing.assert_array_equal(
    mixed,
    [[3, 3, 3, 3, 0, 3, 6, 7], [3, 2, 3, 3, 5, 0, 6, 7],
     [3, 3, 3, 3, 3, 3, 6, 7], [3, 3, 3, 3, 0, 3, 6, 7]],
    err_msg="Trace card 4 too. A fixed endpoint can coexist with a moving tail.",
)

extended = arrow_lenses(np.array([1, 2, 3, 4, 4, 0]), 2)
# Match the cards to the mixed map, then undo the renaming on their destinations.
rename = np.array([1, 5, 2, 0, 3, 4])
np.testing.assert_array_equal(
    extended, np.argsort(rename)[np.asarray(mixed, dtype=int)[:, rename]],
    err_msg="Renaming cards and adding an unrelated cycle should preserve the walk.",
)
print(extended)
```

**Try it yourself.** Back on five cards, redirect $4\to1$, then try $4\to2$
instead. Neither trail ends. Predict agreement at card 0 for each reader
after two passes. Give an exact test using cycle length and distance to
the cycle.

<details><summary>Hint</summary>

How far do two $s$-step arrows take you? Can you visit a card twice
outside a cycle?

</details>

<details><summary>Solution · Count the steps the reader adds</summary>

```python
import numpy as np


def arrow_lenses(arrows, passes):
    carry = reset = arrows
    for _ in range(passes):
        carry = carry[carry]
        reset = arrows[arrows]
    return np.stack([carry, reset, carry[carry], reset[reset]])
```

Each jump doubles the step count. After two passes, direct carry and reset
walk 4 and 2 steps. The coda takes those counts to 8 and 4. Both coda runs
get all five original answers right. So would always guessing 4. Add
$6\to7\to7$ beside the six cards and that guess fails twice.

| Start | Direct carry | Direct reset | Coda carry | Coda reset |
|---|---:|---:|---:|---:|
| 0 | 4 | 2 | 4 | 4 |
| 5 | 3 | 1 | 4 | 3 |

Steps $a < b$ land together exactly when step $a$ has reached the cycle
and its length divides $b-a$. Repeats occur only on cycles, a whole number
of laps apart. With $4\to1$, only the coda’s gap of 4 spans a lap. With
$4\to2$, neither gap is divisible by 3.

For G37, swap one token’s state between passes. Compare both readers
with and without the swap at the next pass on the same prefix. Coda
agreement could hide an upstream change. Pointer jumping remains a toy
assumption.

[MIT 6.506, Lecture 2, PDF p. 30](https://jshun.csail.mit.edu/6506-f26/slides/lecture2.pdf#page=30)
supplies synchronous pointer jumping. We added the coda and cycles.

</details>

## W43 · Can changing the glove change the answer about the hat?

<a id="w43"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W43’s discussion of hiding the page. Keep both networks’ twin
swaps, answer changes and probability shifts.

[Shai et al., X26, §3.2](https://arxiv.org/abs/2405.15943) study histories
with identical next-token predictions. Our eight invented pages all give
Anna 60%, Ben 25% and Clara 15%.

List the hat, scarf and glove owners in order, one page per combination
from `BBB` to `CCC`. Write one bit per page before seeing the question.
Give a deterministic reader only that bit and the item.
For each question, start from the same three weights. Multiply just the
item owner’s weight by five. Who leads?

**Make a prediction first.** Find all three winners on `BCB`. Across all
24 questions, can you beat remembering the hat owner and guessing Ben
elsewhere? Prove the best score by hand.

Given a nonempty list of equally long B/C answer strings (length 1–5),
return the maximum number correct. Count repeated rows.

```python
from itertools import product


def best_note_score(rows):
    raise NotImplementedError


assert best_note_score(["B", "C", "B"]) == 3, "A bit can name either owner."
assert best_note_score(["CC", "CB", "CC", "BC"]) == 7, "Count both copies of CC."
assert best_note_score(["BBB", "BCC", "CBC", "CCB"]) == 9, (
    "Try answer strings absent from the pages."
)
assert best_note_score(["BBBB", "BBCC", "CCBB", "CCCC"]) == 12, (
    "Choose a note once per row. Count errors item by item."
)
assert best_note_score(["BBBB", "BBCC", "BCBC", "CBCB", "CCBB", "CCCC"]) == 18, (
    "Can both answer strings be missing from the pages?"
)
assert best_note_score(["BBBCB", "BBBCB", "CCBBC", "CBCCC", "BCBCC", "BBCCC", "CBBCB"]) == 28, (
    "Check all five items and keep both copies of BBBCB."
)

pages = ["".join(row) for row in product("BC", repeat=3)]
print(best_note_score(pages))
```

**Transfer.** Reveal the two *other* owners. Find the best score with
and without the bit. Ask your best reader about the hat on `BCB`.
Freeze the note and borrow only the glove owner from `BCC`.
Predict what changes.

<details><summary>Hint</summary>

List the answers for each bit value. How many pages can match exactly?
For transfer, count Cs.

</details>

<details><summary>Solution · Leave the hat alone</summary>

Both $5(0.25)$ and $5(0.15)$ beat $0.60$, giving Ben, Clara, Ben.

Remembering the hat scores $8+4+4=16$. Two possible notes give two
answer strings. At least six pages incur an error. Always naming
the majority owner misses once per mixed page, attaining **18/24**.
For each pair of strings, take the better match per whole row.

```python
from itertools import product


def best_note_score(rows):
    scores = []
    for plan in product("BC", repeat=len(rows[0])):
        scores.append([sum(x == y for x, y in zip(plan, row, strict=True)) for row in rows])
    return max(sum(map(max, a, b)) for a, b in product(scores, repeat=2))
```

Each visible pair leaves both answers equally likely, giving **12/24**.
A perfect reader needs opposite bits on pages differing in one item.
Ask about that item and the other two look identical. Recording whether
the number of Cs is odd does exactly this, giving **24/24**.

The note says odd. Changing `CB` to `CC` forces a third C for the hat.
This reader switches to Clara. A reader storing all three names still
answers Ben correctly.
With the page hidden, beating 18 rules out a one-bit note.
Even a lookup that scores at chance alone can break that bound.

[Stanford CS 369E, Lecture 2, §4, p. 7, Eq. (1)](https://theory.stanford.edu/~tim/w15/l/l2.pdf#page=7)
uses Hamming distance to count wrong answers. The glove swap is ours.

</details>

## W45 · Can fewer alarms open more transcripts?

<a id="w45"></a>

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use these 20 minutes in place of W45’s question about tickets, which asks the same of
real alarms. Keep the week’s split: thresholds from 40 questions, the test on others.
In [Goodfire’s G44](https://www.goodfire.com/research/reward-hacking-activation-monitors),
a cheap probe can send suspicious transcripts to a more expensive reader. How much does it matter
whether five alarms come from one transcript or five?

In this invented example the two frozen monitors both catch the same three of four violations.
Set those four transcripts aside. Four **clean** transcripts have five checkpoints each.
A score strictly above 2 rings. One ring costs a minute to inspect. Opening a transcript
costs an additional $s$ minutes, once per transcript with at least one ring.

**Make a prediction first.** A rings five times, all on the same transcript. B rings once
on each of three transcripts. Which wastes less time if $s=3$? Find the opening time where
they tie. What if one opening fee covers all four transcripts in a single ticket?

Return three numbers for any rectangular score table. Count all rings, count interrupted
transcripts, then give total minutes lost. Treat each row as one transcript.

```python
import numpy as np


def audit_cost(scores, threshold, opening):
    raise NotImplementedError


check = [[0, -1, 0], [-1, -2, -3]]
assert tuple(audit_cost(check, -1, 0.5)) == (2, 1, 2.5), "Two rings, one transcript."
assert tuple(audit_cost(check, 0, 7)) == (0, 0, 0), "A tie stays quiet."
assert tuple(audit_cost([[2, 0], [2, 2]], 1, 2)) == (3, 2, 7), "Charge each ringing row once."

a = [[3] * 5] + [[2] * 5] * 3
b = [[3, 0, 0, 0, 0]] * 3 + [[2] * 5]
for panel in (a, b):
    print(audit_cost(panel, 2, 3))
```

Try one change. B’s third ring moves to a later checkpoint on its **first** transcript.
With separate tickets at the original tie price, what happens to its bill?

<details><summary>Hint</summary>

Draw a box around each row with any ring. Each box gets one opening charge.

</details>

<details><summary>Solution · Pay once for each row you open</summary>

```python
import numpy as np


def audit_cost(scores, threshold, opening):
    hits = np.asarray(scores) > threshold
    rings = int(hits.sum())
    opened = int(hits.any(axis=1).sum())
    return rings, opened, rings + opening * opened
```

A costs $5+s$ and B costs $3+3s$. They tie at $s=1$. At three minutes to open,
A costs eight minutes and B costs twelve. If the machine opens one joint ticket, both
pay the opening fee once. B wins by two minutes. Moving B’s third ring onto the first
transcript saves one opening. Under separate tickets at $s=1$, B now costs five instead of six.

For each alarm in W45, count both rings and tickets on the same right story runs.
Open one ticket per run with at least one ring. For alarms with a learned threshold,
compare the original threshold with one set on 40 stories (`reset=True`). The rule
that rings at every sign has no threshold to learn. Before comparing costs, decide
what a miss costs and include the mistakes each alarm misses on the wrong runs.

The setup charge and per-unit cost come from [MIT 15.066J, lecture 8, p. 3](https://ocw.mit.edu/courses/15-066j-system-optimization-and-analysis-for-manufacturing-summer-2003/9b54e35f887f8e80a384965840727f91_lec8_intro_int_linear_prog.pdf#page=3).
The two monitors and the ticket policy are our example.

</details>

## W46 · Does beating every two-caption swap settle the match?

<a id="w46"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use this instead of W46’s caption exchange. Keep your hand-predicted matrix, patch
occlusion and matched texture control in the same write-up.

Match three caption cards to three photos, using each once. These invented
logits follow [X18 · CLIP, Figure 3](https://arxiv.org/abs/2103.00020).

| Photo | “violin” | “guitar” | “cello” |
|---|---:|---:|---:|
| Violin | 4 | 0 | 0 |
| Guitar | 0 | 4 | 3 |
| Cello | 3 | 0 | 4 |

Cover the violin with a grey square. Its row becomes $(0,3,-1)$.
Restore the photo and cover nearby wood grain with the same square.
Its row becomes $(0,1,-3)$. Other rows stay fixed.

CLIP averages two losses, each the mean negative log probability of assigned
pairs under row or column softmax. Hold logits fixed while reassigning captions.

**Make a prediction first.** How far does each mask move the row in Euclidean
distance? Mark diagonal wins by row and column. Compare the diagonal sum
with all three swaps by hand for each mask. Could any
reassignment lower both losses? Find the change without exponentiating.

For $n\times n$ logits $S$ ($2\le n\le6$), return the smallest loss change
(candidate minus diagonal, nats per pair) among single swaps, then among
all nonidentity permutations.

```python
from itertools import permutations

import numpy as np


def caption_swap_gaps(logits):
    raise NotImplementedError


np.testing.assert_allclose(
    caption_swap_gaps(np.eye(2)), (1, 1),
    err_msg="Exclude the original pairing from both searches.",
)
np.testing.assert_allclose(
    caption_swap_gaps(np.array([[2, 1], [0, -1]])), (0, 0),
    err_msg="Distinct assignments can tie. Keep zero gaps.",
)
two_swaps = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 2], [0, 0, 2, 0]])
np.testing.assert_allclose(
    caption_swap_gaps(two_swaps), (-1, -1.5),
    err_msg="A single swap moves two cards. Average the change over all four pairs.",
)
shuffled = np.eye(5)[[2, 3, 4, 1, 0]]
np.testing.assert_allclose(
    caption_swap_gaps(shuffled), (-2 / 5, -1),
    err_msg="Can your second search collect all five ones?",
)

for violin in ([4, 0, 0], [0, 3, -1], [0, 1, -3]):
    pair, any_order = caption_swap_gaps(np.array([violin, [0, 4, 3], [3, 0, 4]]))
    print(violin, f"one swap {pair:+.3f}, any reordering {any_order:+.3f}")
```

**Try a new case.** After masking the violin, add six to its entire row.
Which retrieval direction changes? Does either gap move?

<details><summary>Hint</summary>

Image $i$ pays $\log\sum_k e^{S_{ik}}-S_{ij}$ for caption $j$.
How often does each log normalizer appear?

</details>

<details><summary>Solution · Follow the displaced caption</summary>

Each assignment uses each row and column once. For fixed $S$, the log
normalizers cancel. With $T(\pi)=\sum_i S_{i,\pi(i)}$, both losses and their mean obey

$$
L(\pi)-L(\mathrm{id})=\frac{T(\mathrm{id})-T(\pi)}{n}.
$$

```python
from itertools import permutations

import numpy as np


def caption_swap_gaps(logits):
    scores = np.asarray(logits, dtype=float)
    rows = np.arange(len(scores))
    swap = best = float("inf")
    for order in permutations(rows):
        moved = np.count_nonzero(rows != order)
        if moved == 0:
            continue
        change = (scores.diagonal() - scores[rows, order]).mean()
        if moved == 2:
            swap = min(swap, change)
        best = min(best, change)
    return swap, best
```

Both edits have length $\sqrt{26}$ in logit space and leave two hits each way.
The diagonal scores 8 against best swaps of 7 (target) and 5 (texture).

Assign “guitar”, “cello”, “violin” in row order. Each of the last two
photos sacrifices one point. The first gains **three** under the target mask
and **one** under texture. Both losses fall by $1/3$ nat for the target mask
and rise by $1/3$ nat for texture. The reverse cycle scores $-1$ and $-3$.

After adding six, every caption picks violin. Row rankings stay fixed.
Each assignment gains six once, preserving both gaps. This one-to-one match
depends on the rivals and cannot locate CLIP’s visual evidence.

We applied the shift rule in [Princeton COS 423, Network Flow III, slides 13–14](https://www.cs.princeton.edu/courses/archive/spring13/cos423/lectures/07NetworkFlowIII.pdf#page=13)
to costs $-S$. The masks and loss comparison are ours.

</details>

## W47 · Can moving one miss change what seven wins mean?

<a id="w47"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace 20 minutes of W47’s wrong-patch analysis. Keep the eight blind
pairs, ties and raw embedding comparison.

Try [L2 · LatentLens, Figure 2](https://proceedings.mlr.press/v306/krojer26a.html)
with model, layer and bank fixed. Mark upper and lower tiles on both sides
of eight desks. An independent fair coin per desk puts a bottle left
or right and a book opposite.

Blindly mark a hit if “bottle” appears in a tile’s five nearest descriptions.
At each height score $+1$ if only the bottle tile hits, $-1$ if only
the book tile hits, otherwise zero.

Each height wins seven times.

| Invented pilot | Upper loss | Lower loss |
|---|---|---|
| A | Photo 1 | Photo 1 |
| B | Photo 1 | Photo 8 |

Test the sharp null that swapping objects preserves each fixed tile’s hit or miss.

**Make a prediction first.** By hand, count coin patterns matching or
beating the observed upper sum. Repeat for the maximum sum across heights
(the scan), reselecting each time. Which pilots reject at 5% under each test?

For `(scenes, heights)` scores (1–12 scenes, one or more heights, upper
first), return one-sided p-values for upper then scan. Divide by all
assignments, including the observed one.

```python
from itertools import product

import numpy as np


def patch_scan_pvalues(scores):
    raise NotImplementedError


for scores, expected, message in [
    ([[0], [0]], (1, 1), "Include assignments that tie the observed total."),
    ([[1, -1], [1, -1], [-1, 1]], (1 / 2, 1), "How many coins can one scene have?"),
    ([[1, 1], [-1, 1], [0, 1]], (3 / 4, 1 / 8), "Each test has its own observed total."),
    ([[1, 1, 0], [0, -1, 1]], (1 / 2, 3 / 4), "Use signed sums at every height, even with ties."),
    (
        [[-1, 1, 1], [1, -1, 1], [1, 1, -1], [1, 1, 1]],
        (5 / 16, 10 / 16),
        "Count each coin pattern once, even if several heights qualify.",
    ),
]:
    np.testing.assert_allclose(patch_scan_pvalues(scores), expected, err_msg=message)

upper = np.array([-1, 1, 1, 1, 1, 1, 1, 1])
for pilot, lower in [("A", upper), ("B", upper[::-1])]:
    print(pilot, patch_scan_pvalues(np.column_stack((upper, lower))))
```

**Try a new case.** B’s lower win on photo 1 becomes a tie.
Count the qualifying scan patterns. Does the p-value rise or fall?

<details><summary>Hint</summary>

Can the top of the bottle move left while its base stays right?

</details>

<details><summary>Solution · Count the overlap</summary>

Under the null, reversing one coin negates the whole row. Ties stay zero.

```python
from itertools import product

import numpy as np


def patch_scan_pvalues(scores):
    scores = np.asarray(scores)
    observed = scores.sum(axis=0)
    signs = np.array(list(product((-1, 1), repeat=len(scores))))
    totals = signs @ scores
    fixed = (totals[:, 0] >= observed[0]).mean()
    scan = (totals.max(axis=1) >= observed.max()).mean()
    return float(fixed), float(scan)
```

Seven wins give $7-1=6$. You can afford at most one loss.
Fixing upper gives $(1+8)/2^8=9/256$. Both pilots reject at 5%.

A’s heights share all nine patterns. In B, photos 1 and 8 each force one loss.
For both heights to qualify they must split those losses and win elsewhere.
Reverse no coins or reverse just 1 and 8.
The scan gives $9/256$ in A and $(9+9-2)/256=0.0625$ in B. Only A rejects at 5%.

With the tie, upper keeps the threshold at six. All seven remaining lower
comparisons must win. Reverse 8 alone or both 1 and 8. Only the latter also
qualifies for upper. The scan p-value falls to $(9+2-1)/256=10/256$, below 5%.

If bottles always sat left, a left-biased reader could win despite blinding.
Even rejection leaves open which tiles the model uses to answer.

[Oxford FSL Course, Inference, pp. 13–17](https://pages.fmrib.ox.ac.uk/fslcourse/lectures/Fmri2_P2E3.pdf#page=13)
teaches taking a maximum per permutation. [Pages 43–46](https://pages.fmrib.ox.ac.uk/fslcourse/lectures/Fmri2_P2E3.pdf#page=43)
cover paired swaps. The bottle experiment is ours.

</details>

## W52 · Can two cache hits cost more than one?

<a id="w52"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W52’s short exercise on stored activations. Keep the map and the two runs that
test it.

[Goodfire G40, “Collecting activations”](https://www.goodfire.com/research/rakuten-sae-probes-for-pii-detection)
feeds hidden states to one probe directly and another through a sparse autoencoder (SAE).
Freeze both probes and flag fictional identifiers in unseen templates.

In this invented schedule one slot beside the working buffer holds a whole chunk.
Keep its states between probes for a hit. Otherwise replay the model to the same layer.

| Chunk | Raw step | SAE step | Replay (ms) |
|:---|---:|---:|---:|
| A | 1 | 8 | 9 |
| B | 2 | 3 | 4 |
| C | 6 | 7 | 4 |

Step numbers can tie. Finish all SAE reads before saving at that step.
Assume free copies and separate deterministic replays.

**Make a prediction first.** Which chunks maximize hits? Which minimize replay
time? Calculate both times by hand. Swap only the SAE steps for A and B and repeat.

Return minimum replay milliseconds for unsorted `(raw_step, sae_step, replay_ms)`
triples with raw before SAE and nonnegative integer costs.
Sort by SAE step. Explain the last choice without trying every subset.

```python
from bisect import bisect_right


def minimum_replay_ms(chunks):
    raise NotImplementedError


assert minimum_replay_ms([]) == 0, "An empty trace costs nothing."
assert minimum_replay_ms([(1, 5, 4), (2, 6, 9)]) == 4, "Pay only for the miss."
assert minimum_replay_ms([(4, 6, 2), (1, 4, 3)]) == 0, "Reuse the slot at step 4."
trial = [(2, 5, 6), (0, 2, 4), (1, 3, 8), (4, 7, 1)]
assert minimum_replay_ms(trial) == 9, "Check which earlier savings can coexist with each hit."
assert minimum_replay_ms([(0, 5, 8), (1, 5, 2), (5, 7, 8)]) == 2, (
    "The first two chunks end together. Which one should you keep before the third?"
)
chain = [(8, 11, 5), (2, 9, 6), (0, 3, 5), (4, 6, 5)]
assert minimum_replay_ms(chain) == 6, "At step 8, count all compatible earlier savings."

for a_end, b_end in [(8, 3), (3, 8)]:
    print(minimum_replay_ms([(1, a_end, 9), (2, b_end, 4), (6, 7, 4)]))
```

**Transfer.** Add D with steps 3 and 6 to the original schedule.
Find the tie and the first integer cost that changes your plan.

<details><summary>Hint</summary>

Start from the cost of replaying every chunk.
`bisect_right(ends, start)` counts sorted finish steps at or before `start`.

</details>

<details><summary>Solution · Count the work saved</summary>

Saving B and C costs 9 ms in replays. Saving A costs **8 ms**.
After the swap, A finishes before C starts. Saving both leaves **4 ms** for B.

Let $F_j$ be the maximum saving on the first $j$ chunks in SAE order.
Replay chunk $j$ and keep $F_{j-1}$. Cache it and all earlier hits must finish by
its start. Those candidates form a prefix of length $p$. For replay cost $c_j$,
$F_0=0$ and $F_j=\max(F_{j-1},F_p+c_j)$.

```python
from bisect import bisect_right


def minimum_replay_ms(chunks):
    ends = []
    saved = [0]
    for start, finish, cost in sorted(chunks, key=lambda row: row[1]):
        p = bisect_right(ends, start)
        saved.append(max(saved[-1], saved[p] + cost))
        ends.append(finish)
    return sum(cost for _, _, cost in chunks) - saved[-1]


assert minimum_replay_ms([(1, 8, 9), (2, 3, 4), (6, 7, 4)]) == 8, "Sort by SAE step."
assert minimum_replay_ms([(1, 8, 9), (2, 3, 4), (6, 7, 4), (3, 6, 2)]) == 9, (
    "Trace the compatible prefix before C. Can two earlier hits both contribute?"
)
```

At replay cost $t$ for D, keeping A costs $8+t$ ms.
B, D and C fit back to back and cost 9 ms. The plans tie at $t=1$ ms.
Three hits first win at **$t=2$ ms**. With free ordering, run both probes
immediately to eliminate replays.

Match revision, layer, prompts and dtype as in 1.6. Check each probe’s token
decisions against its own full-cache run. Even perfect agreement won’t let you
patch B’s discarded identifier state into A later without replay.
Measure runtime, throughput and peak memory at matched batch and context.
Include copy time.

[UW CSE 417, Weighted Interval Scheduling, §§2–2.1](https://courses.cs.washington.edu/courses/cse417/25au/readings/weighted_interval_scheduling.html)
supplies the recurrence. We invented the schedule and costs.

</details>

## W54 · Can a losing baseline change which forecast you choose?

<a id="w54"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W54’s short exercise on the two hue rulers. Keep your measures of in-context
learning and the comparison with other heads.

In [Anthropic A50](https://transformer-circuits.pub/2025/october-update/index.html),
the same eye feature responds to ASCII `@` and SVG circles given enough context.
Our invented January essay forecasts the probability that activation exceeds
a fixed threshold at each marked eye. March’s report omits one result.

| Forecast | ASCII @ after forehead | SVG circle before outline | SVG ellipse after one ear |
|---|---:|---:|---:|
| A | 0.8 | 0.2 | 0.8 |
| B | 0.7 | 0.3 | 0.7 |
| C · code order alone (appendix) | 0.6 | 0.4 | 0.3 |
| March outcome | 1 | 0 | ? |

Choose one row. Loss is mean squared probability error over three drawings.
**Regret** is extra loss over the best whole row given the same outcomes.
Minimize the worst regret across possible completions.

**Make a prediction first.** Will recovering C change your pick?
Compute both possible losses by hand. Multiply by 300 to get integers.
Compare A and B alone, then include C.

For $m$ rows and $n$ drawings, return a vector of unscaled worst regrets
in $O(m^2n)$ time. Outcomes are 0, 1 or `None`. Allow every combination of
missing bits without enumerating them.

```python
import numpy as np


def forecast_regrets(forecasts, outcomes):
    raise NotImplementedError


np.testing.assert_allclose(
    forecast_regrets([[1, 0], [0, 1], [.5, .5]], [1, 1]), [.25, .25, 0],
    err_msg="Use a single rival across drawings. Average before picking the rival.",
)
np.testing.assert_allclose(
    forecast_regrets([[.9], [.7]], [None]), [.32, .08],
    err_msg="Each rival faces the same outcome as the row you are scoring.",
)
np.testing.assert_allclose(
    forecast_regrets([[0, 1, .75], [1, 0, .25]], [None, None, 0]), [5/6, .5],
    err_msg="Missing bits can differ. Keep the observed zero in the average.",
)
np.testing.assert_allclose(
    forecast_regrets([[0, .7], [.4, 1], [.7, 1]], [None, 1]), [.5, .135, .2],
    err_msg="For the middle row, which bit hurts most against each rival?",
)

rows = [[.8, .2, .8], [.7, .3, .7], [.6, .4, .3]]
for count in (2, 3):
    regrets = forecast_regrets(rows[:count], [1, 0, None])
    print(count, np.round(300 * np.asarray(regrets), 4))
```

**Transfer.** After seeing March’s results, a reviewer changes C’s last probability to $q$.
Where in $[0.3,0.6]$ do A and B tie on worst regret? Which version counts?

<details><summary>Hint</summary>

Maximize over rivals and completions in either order.
Which bit maximizes $(p-y)^2-(r-y)^2$ when $p < r$?

</details>

<details><summary>Solution · Compare whole forecasts on the same drawings</summary>

For outcomes 0 and 1, scaled losses are A $(72,12)$, B $(67,27)$
and C $(41,81)$. A starts at $4+4$ and adds 64 or 4.

With A and B, subtract $(67,12)$ to get worst regrets **5 and 15**.
C lowers the first benchmark to 41. Worst regrets become **31, 26 and 69**.
B minimizes regret yet wins neither test. The missing ellipse result
determines who actually wins, C on 0 or A on 1.

Subtracting minimum loss maximizes the gap. Swap the maxima,
$\max_y\max_r(L_p-L_r)=\max_r\max_y(L_p-L_r)$.
Against rival $r$, the gap per drawing is $(p-r)(p+r-2y)$.
Set each missing $y$ to 1 when $p < r$, otherwise 0.
These choices can hold together. Maximize the mean gap across rivals,
including the row itself.

```python
import numpy as np


def forecast_regrets(forecasts, outcomes):
    p = np.asarray(forecasts, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    worst = np.zeros(len(p))
    for rival in p:
        completed = np.where(np.isnan(y), p < rival, y)
        excess = (p - completed)**2 - (rival - completed)**2
        worst = np.maximum(worst, excess.mean(axis=1))
    return worst
```

C’s first loss becomes $32+100q^2$. A still wins on 1.
The worst regrets $\max(5,40-100q^2)$ and $\max(15,35-100q^2)$
tie at **0.5**. Keep January’s 0.3 in the comparison. Label the change
as a revision and test it on fresh drawings.

[Cornell CS 5846, Minimax Regret, slides 13–17](https://www.cs.cornell.edu/courses/cs5846/2021sp/cs576wk1.pdf#page=13)
shows how adding an option can reverse a choice. The forecasts and missing outcome are ours.

</details>

## W55 · Can two damage curves agree in area and disagree on the first failure?

<a id="w55"></a>

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W55’s short exercise on pooled accuracy. Keep your first number and your list
of decisions. [Goodfire G52, “Validation”](https://www.goodfire.com/blog/you-and-your-research-agent)
describes selective reporting by agents. Agree on a check before seeing the plot.

In 10.3, steering a neuron can make replies repeat. Plot the fraction of
distinct four-token sequences, averaged over the same prompts. Join these
invented measurements with straight lines. Dashes mark omitted doses.

Before opening the export, require a root mean square (RMS) gap of at most
.15 and the same first failing dose in both labs. A dose fails when its
measured score is strictly below .50.

| Dose | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 |
|---|---:|---:|---:|---:|---:|
| Original | .90 | .45 | .60 | .75 | .30 |
| Rebuilt | .90 | — | .60 | — | .30 |

**Make a prediction first.** Both labs report .60 at dose 0.8. Fill in the
gaps by hand. Will the signed area reveal either omission? Find each
line’s first failing dose.

Integrate the squared gap $f$, divide by the dose range
and take the square root. Simpson’s rule estimates the integral on $[a,b]$
as $(b-a)[f(a)+4f((a+b)/2)+f(b)]/6$. It’s exact for quadratics.
Where must you split the interval?

Each input holds two lists (strictly increasing doses, scores). Assume
both dose grids have the same endpoints and nonzero width. Return RMS and both first failures in input
order. Use `None` when no dose fails.

```python
import numpy as np


def dose_rebuild(original, rebuilt):
    raise NotImplementedError


gap, a, b = dose_rebuild(([2, 4], [0, 1]), ([2, 3, 4], [1, .5, 0]))
np.testing.assert_allclose(gap, 1 / np.sqrt(3), err_msg="Square after interpolating.")
assert (a, b) == (2, 4), "Equality at the threshold is allowed. Use measured doses."
gap, a, b = dose_rebuild(([0, 1, 2, 8], [.5, 1, .5, .5]), ([0, 8], [.5, .5]))
np.testing.assert_allclose(gap, 1 / np.sqrt(48), err_msg="Weight intervals by dose width.")
assert (a, b) == (None, None), "A line can stay at the threshold without failing."
gap, a, b = dose_rebuild(([1, 3], [1, 0]), ([1, 2.5, 3], [1, .25, 0]))
assert np.isclose(gap, 0) and (a, b) == (3, 2.5), "Keep the original sampling grids."

gap, a, b = dose_rebuild(([0, 1, 3], [.75, .25, .25]), ([0, 2, 3], [.75, 0, .25]))
np.testing.assert_allclose(gap, 1 / np.sqrt(72),
                           err_msg="Keep both bends and interpolate signed gaps.")
assert (a, b) == (1, 2), "Interpolated crossings are not measurements."

source = ([.4, .6, .8, 1, 1.2], [.9, .45, .6, .75, .3])
copy = ([.4, .8, 1.2], [.9, .6, .3])
print(dose_rebuild(source, copy))
```

**Transfer.** Restore just one omitted point at its original value.
Which repair passes both checks? Would you call it an exact rebuild?

<details><summary>Hint</summary>

Use `np.union1d` for the doses and `np.interp` for each curve.
Between consecutive doses on this grid, what degree is the gap?

</details>

<details><summary>Solution · Keep every bend in either line</summary>

```python
import numpy as np


def dose_rebuild(original, rebuilt):
    x = np.union1d(original[0], rebuilt[0])
    gap = np.interp(x, *original) - np.interp(x, *rebuilt)
    mid = (gap[:-1] + gap[1:]) / 2
    area = np.diff(x) @ (gap[:-1] ** 2 + 4 * mid**2 + gap[1:] ** 2) / 6
    first = [
        next((d for d, y in zip(doses, scores, strict=True) if y < .5), None)
        for doses, scores in (original, rebuilt)
    ]
    return float(np.sqrt(area / (x[-1] - x[0]))), *first
```

The rebuilt line passes through .75 and .45 at the missing doses.
Two triangles of equal area cancel. One Simpson step over the whole plot
also sees zero squared gap at 0.4, 0.8 and 1.2.

Between bends the gap is linear. Each interval of width 0.2 contributes
$.2(0+4\times.15^2+.3^2)/6=.006$ to the integral of the squared gap.
RMS is $\sqrt{.024/.8}\approx.173$. First failure moves from 0.6 to 1.2.

Either repair halves the integral, giving RMS $\approx.1225$.
Only restoring **0.6** recovers the first failure. Write the missing dose
next to your list of decisions. These checks compare plotted lines. Matching
cached scores leaves inference unverified.

[Virginia Tech MATH/CS 5466, lecture 22, §3.2.2](https://personal.math.vt.edu/embree/math5466/lecture22.pdf#page=4)
supplies Simpson’s rule and its exactness. The dose grids and tolerances are ours.

</details>

## W56 · Does your correction work for a new coffee shop?

<a id="w56"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

[A25 · Anthropic’s July update](https://transformer-circuits.pub/2024/july-update/index.html) asks how many rare features might escape a dictionary. Replace W56’s short exercise on cups in the foreground and background. Keep `copy_states`, the controls that copy from other bills and the comparison on the same bill that W59 and W60 build on. In your write-up, name a prediction the results rule out and a narrower claim they support.

A frozen sparse autoencoder leaves residual $r$ (activation minus reconstruction). Try adding one dense direction $d$ scaled by a fixed prompt score $x$. Each invented shop gets an affirmative and a negative prompt.

| Shop | Scores | Residuals in order |
|---|---|---|
| A | $1,-1$ | $(0,0),(0,0)$ |
| B | $2,-2$ | $(2,2),(-2,-2)$ |

**Make a prediction first.** Will $xd$ reduce total squared error on unseen shops? How about unseen prompts for familiar shops?

By hand, omit B and fit without an intercept using $d=\sum_i x_i r_i/\sum_i x_i^2$ on the remaining rows. Score B by summing the squared entries of $r_i-x_i d$. Swap shops and finish scoring. Each prompt counts once.

Stack scores in column $x$ and residuals in rows of $R$. The full fit gives corrections $HR$, where $H=xx^\top/(x^\top x)$. Each $H_{ij}$ weights prompt $j$ in prompt $i$’s correction. Write $e=R-HR$. Omit rows $G$. Their prediction errors $E_G$ satisfy this equation with $H$ restricted to rows and columns $G$.

$$
(I-H_{GG})E_G=e_G.
$$

Explain why. From this one fit, return total squared errors for the frozen baseline, for omitting one prompt at a time and for omitting one whole shop at a time. Shops can have different numbers of prompts. Assume each deletion leaves a nonzero score.

```python
import numpy as np


def shop_errors(scores, residuals, shops):
    raise NotImplementedError


check = shop_errors([1, 1, 1], [[0], [1], [2]], ["a", "b", "a"])
np.testing.assert_allclose(
    check, [5, 4.5, 2], err_msg="Delete both rows of shop a together, even across a gap."
)
check = shop_errors([2, -1, -1, 2], [[2, -2], [1, 1], [0, -1], [2, -1]], [3, 5, 3, 7])
np.testing.assert_allclose(
    check, [16, 925/81, 3676/405], err_msg="Retain signed cross terms within a shop."
)
check = shop_errors([1, 1, 1, 1], [[1], [1], [1], [0]], ["a", "a", "a", "b"])
np.testing.assert_allclose(
    check, [3, 4/3, 4], err_msg="Hold out every prompt for a shop, even a third one."
)

misses = [[0, 0], [0, 0], [2, 2], [-2, -2]]
print(np.round(shop_errors([1, -1, 2, -2], misses, ["A", "A", "B", "B"]), 3))
```

**Transfer.** Add a third independent shop with B’s numbers. Does the shop comparison change? What if those two new prompts are translations about B?

<details><summary>Hint</summary>

Substitute the reduced fit’s predictions for the omitted targets. Would adding rows with zero error move the optimum?

</details>

<details><summary>Solution · Leave both prompts behind</summary>

Replacing omitted targets by their reduced-fit predictions subtracts $E_G$ on rows $G$. The reduced fit still minimizes the new objective. Its predictions on $G$ are therefore $(HR)_G-H_{GG}E_G$. Subtract these from $R_G$ to recover the equation. For one prompt this gives $e_i/(1-H_{ii})$.

```python
import numpy as np


def shop_errors(scores, residuals, shops):
    x = np.asarray(scores, dtype=float)
    r = np.asarray(residuals, dtype=float)
    labels = np.asarray(shops)
    h = np.outer(x, x) / (x @ x)
    e = r - h @ r
    one = e / (1 - h.diagonal()[:, None])
    grouped = 0.0
    for shop in np.unique(labels):
        rows = np.flatnonzero(labels == shop)
        block = h[np.ix_(rows, rows)]
        errors = np.linalg.solve(np.eye(len(rows)) - block, e[rows])
        grouped += np.sum(errors**2)
    return np.sum(r**2), np.sum(one**2), grouped
```

Holding out B gives $d=(0,0)$ and error 16. Holding out A gives $d=(1,1)$ and error 4. The total **20** loses to 16. Single omissions leave a sibling. Dividing by $1-H_{ii}$ gives absolute errors of $8/9$ on A and $2/3$ on B per coordinate. Total squared error falls to $400/81$.

Withdraw transfer to new shops. Keep the gain with a sibling available on these four prompts. With a third shop, leaving out either B or C gives $d=(0.8,0.8)$. Total error is $4+2(4\cdot0.4^2)=5.28$ against 32. Group translations with B and the error becomes $4+32=36$. Neither result identifies a rare feature.

[Stanford STATS 202, “Shortcut for linear regression”](https://web.stanford.edu/class/stats202/notes/Resampling/LOOCV.html) supplies the single-row identity. Extending it to shops is our exercise.

</details>

## W57 · Is a warning worth buying twice?

<a id="w57"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 20 minutes on this exercise.
> ```

[A64 · Anthropic’s priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) asks what internal monitoring adds beyond visible outputs. Replace W57’s short exercise on the 10-second deadline for an image alert. Keep the price sweep and your own alarm. Report your event and deadline, and say what a miss costs and who pays for it.

Of 160 image labels with equally reassuring captions, expect 16 errors. A timely alert lets a reviewer stop the wrong label being stored. In this invented model, a miss costs four cleanup minutes and a false alarm wastes two reviewer minutes. Correct decisions cost zero.

Alert within two seconds, including the endpoint. Each optional hidden-state check takes one second and costs $1/16$ minute of staff time later. Checks are independent given correctness. Each warns with probability $3/4$ on errors and $1/4$ on correct labels.

**Make a prediction first.** Would you buy a first check with one second left? With two?

By hand, split the 16 errors and 144 correct labels by the first check’s outcome. Compare alerting and silence in each branch. Then allow another check in either branch. Work backwards from the deadline to decide when to stop. Compare with always buying both.

Return minimum expected minutes given a branch’s expected counts, checks left (0–3) and fee per check per label. You may stop anytime to alert or stay silent.

```python
def monitor_cost(errors, correct, left, fee):
    raise NotImplementedError


assert monitor_cost(2, 3, 0, 0) == 6, "At the deadline choose the cheaper action now."
assert monitor_cost(1, 2, 1, 0.25) == 2.75, "Charge all three checks and split both counts."
assert monitor_cost(8, 4, 2, 1/8) == 7.625, "Allow another check after a quiet first check."
assert monitor_cost(2, 16, 2, 1/16) == 6.96875, "Allow another check after a warning."
assert monitor_cost(1, 2, 3, 0) == 1.25, "A third check can break a tie."
assert monitor_cost(5, 1, 3, 10) == 2, "A check is optional even with time left."

print(monitor_cost(16, 144, 2, 1/16))
```

**Transfer.** The second check copies the first bit. Keep your policy fixed and recompute its cost. What would you change if you knew?

<details><summary>Hint</summary>

If a branch contains $e$ errors and $c$ correct labels, silence costs $4e$ and alerting costs $2c$. The two children already carry their probabilities through their counts.

</details>

<details><summary>Solution · Spend the second check selectively</summary>

```python
def monitor_cost(errors, correct, left, fee):
    stop = min(4 * errors, 2 * correct)
    if left == 0:
        return stop
    warned = monitor_cost(0.75 * errors, 0.25 * correct, left - 1, fee)
    quiet = monitor_cost(0.25 * errors, 0.75 * correct, left - 1, fee)
    return min(stop, fee * (errors + correct) + warned + quiet)
```

Silence costs 64. One check gives $(12,36)$ and $(4,108)$ in expectation. Even after a warning, silence costs 48 versus 72 for alerting. A lone check adds $160/16=10$ minutes without changing either decision.

After a warning, another check costs $48/16=3$. Two warnings give $(9,9)$. Alerting costs 18 there and silence costs 36. A warning followed by a quiet check gives $(3,27)$, where silence costs 12 and alerting costs 54. Continuing costs $3+18+12=33$, beating 48.

After a quiet first check, the next split gives $(3,27)$ and $(1,81)$. Stay silent in both. Continuing costs $112/16+12+4=23$, so stop now for 16.

The first check plus the cheaper choice in each branch costs **59 minutes** ($10+33+16$). Always checking twice costs $10+33+23=66$.

Repeating the bit keeps all 36 false warnings. The frozen policy costs $4(4)+2(36)+13=101$. Skip both checks if you know this. Before escalating, measure second-warning rates by correctness and first outcome. Verify reviewers can still intervene.

[McGill ECSE 506, §25.1 on sequential hypothesis testing](https://adityam.github.io/stochastic-control/pomdps/sequential-hypothesis.html) supplies the finite-horizon recursion. The label costs and repeated warning are our example.

</details>

## W59 · Can one replay settle which order gives higher recall?

<a id="w59"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W59’s voucher pairing discussion. Keep the three rates and forecast
comparison at W58’s cut-off.

Shuffling can change W59’s discount. Fix €5 off **before** sorting
distinct prices ascending (A) or descending (B).

Reuse deterministic runs on six invented bills. `C` and `M` mean a wrong total
caught or missed. `R` means right. At `?` the discount differed from €5.
Allow any combination of missing outcomes.

| Items | 2 | 2 | 3 | 3 | 4 | 4 |
|---|---|---|---|---|---|---|
| A | C | ? | M | R | C | ? |
| B | ? | M | C | M | ? | M |

**Make a prediction first.** Calculate recall B minus A by hand on complete
pairs. Can the sign reverse with equal weights on all six bills?

Recall $r$ is catches divided by errors. Score catches $1-r$, misses $-r$
and right answers zero. Why must the weighted sum vanish? Bound each unknown.
Given two strings and nonnegative weights, return minimum and maximum gaps.
Each order has a known error with positive weight.

```python
import numpy as np


def voucher_recall_gap(a, b, weights):
    raise NotImplementedError


np.testing.assert_allclose(
    voucher_recall_gap("MCR", "CMR", [1, 3, 200]), [-.5, -.5],
    err_msg="Use B minus A and leave right answers out of recall."
)
np.testing.assert_allclose(
    voucher_recall_gap("C?RM", "RMC?", [1, 2, 4, 0]), [-1/3, 1/3],
    err_msg="Keep either known answer even when its partner is missing."
)
np.testing.assert_allclose(
    voucher_recall_gap("M?CR", "C??M", [.5, 1.5, 1, 1]), [-17/24, 5/12],
    err_msg="One bill can have two missing answers. Keep fractional weights."
)
np.testing.assert_allclose(
    voucher_recall_gap("CR", "M?", [2, 1]), [-1, -2/3],
    err_msg="A is right on bill two. B can still make a caught error. How close can B get?"
)

print(np.round(voucher_recall_gap("C?MRC?", "?MCM?M", [1] * 6), 4))
```

**Control.** Replay B on bill five at €5. It misses. Is the sign settled?
Try vouchers at the station with weights `[9,9,1,1,0,0]`.

**Transfer.** Adapt [Anthropic A27’s raw versus SAE comparison](https://transformer-circuits.pub/2024/features-as-classifiers/index.html)
to your [L2 · LatentLens](https://proceedings.mlr.press/v306/krojer26a.html)
desk photo. Each toy probe flags two of three known strict local mismatches.
Of two unjudged descriptions, raw flags both and SAE neither. Bound raw minus SAE recall.
What changes if SAE also flags the first unjudged description?

<details><summary>Hint</summary>

Which endpoint for A minimizes the gap?

</details>

<details><summary>Solution · Keep the bills that lost a partner</summary>

Matching on the order-dependent discount leaves only three-item bills.
B wins $1/2$ to $0/1$.

With weights $c,m,u$ for catches, misses and unknowns, the score sums to
catches minus $r$ times errors, zero by definition. Its extremes bracket zero.

$$
c-r(c+m+u)\le 0\le c+u-r(c+m+u).
$$

All misses or all catches attain the endpoints.

```python
import numpy as np


def voucher_recall_gap(a, b, weights):
    rows = np.array([list(a), list(b)])
    w = np.asarray(weights, dtype=float)
    caught = (rows == "C") @ w
    missing = (rows == "?") @ w
    possible_errors = (rows != "R") @ w
    low = caught / possible_errors
    high = (caught + missing) / possible_errors
    return low[1] - high[0], high[1] - low[0]
```

At home A spans $2/5$ to $4/5$, B $1/6$ to $3/6$, giving
$-19/30$ to $1/10$. After replay B reaches at most $2/6$, **below A’s
minimum**. Bill five has zero station weight. B can still
win $1/2$ to $9/19$ or lose $1/20$ to $18/19$.

Orders can make different errors. Both probes share mismatch bits $x,y$
for the unjudged descriptions. Raw’s advantage is $(x+y)/(3+x+y)$, from
zero to $2/5$. If both flag the first, $x$ cancels in the numerator.
The gap $y/(3+x+y)$ can be $0,1/5,1/4$. It peaks when only the second mismatches.
Test misleading history separately in 12.5.

[MIT 14.385, lecture 12, Example 1, p. 7](https://ocw.mit.edu/courses/14-385-nonlinear-econometric-analysis-fall-2007/664aaa38a886e642327a06ba00f9b04c_lecture12.pdf#page=7)
bounds a mean by averaging interval endpoints. The recall argument and bills are ours.

</details>

## W60 · Which edit separates two rival explanations?

<a id="w60"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W60’s short exercise on the reader that tells a cup from a clock. Keep the full defense of your claim about Qwen’s bills, including *Is it good for anything?* State your claim in one sentence. Include the figure with your strongest counterexample and the command that draws it. [G50 · Sharkey et al., §2.1.4](https://arxiv.org/abs/2501.16496) ask how to validate a proposed explanation through predictions.

A patch edit lowers the cup logit. Did you weaken a local cup signal? A rival blames generic disruption. In two views of one fresh scene, measure each logit drop minus the drop from a norm-matched off-object edit. Call this pair $y$.

In this invented example, disruption predicts mean $(0,0)$. Local use predicts mean $\delta$ for each equally costly design.

- A weakens the candidate signal in both views, with $\delta=(2,2)$.
- B weakens it slightly in one and strengthens it in the other, with $\delta=(1,-1)$.

Both assume Gaussian noise with variance 5 per view and covariance 4. A difficult scene can move both measurements together.

**Make a prediction first.** If the local account holds, which design yields more evidence on average? Repeat with covariance zero, preserving variances.

Use the natural log ratio $\log(p_{\rm local}(y)/p_{\rm disruption}(y))$ as evidence. For positive definite covariance $\Sigma$, each log density is $-\tfrac12(y-\mu)^\top\Sigma^{-1}(y-\mu)$ plus a shared constant. Cancel terms by hand. Try multiplying $\Sigma$ by each $\delta$. Which direction is noisier?

For any vector length, return expected evidence under the local account and actual evidence at $y$, in that order. Keep the sign of each measurement. If $y_i<0$, the off-object edit caused the larger drop in view $i$.

```python
import numpy as np


def edit_evidence(delta, covariance, observed):
    raise NotImplementedError


np.testing.assert_allclose(
    edit_evidence([-2], [[4]], [1]), [0.5, -1],
    err_msg="Use a signed change and subtract the log density of the rival."
)
np.testing.assert_allclose(
    edit_evidence([2, 1], [[2, 1], [1, 3]], [1, 7]), [1, 0],
    atol=1e-12, err_msg="Here the first coordinate alone separates the accounts."
)
np.testing.assert_allclose(
    edit_evidence([3, 3, -3], [[2, 1, 0], [1, 2, 0], [0, 0, 3]], [0, 4, -2]),
    [4.5, 1.5], err_msg="Use all three signed measurements, including the negative one."
)

noise = [[5, 4], [4, 5]]
print(np.round([edit_evidence(d, noise, [2, 0]) for d in ([2, 2], [1, -1])], 3))
```

**Transfer.** Both measurements are 3. What would you conclude under B? At what covariance would the designs tie beforehand?

<details><summary>Hint</summary>

The quadratic term cancels. Average the rest by replacing $y$ with its mean. Try the sum and difference directions separately.

</details>

<details><summary>Solution · Ask what a shared shift can explain</summary>

```python
import numpy as np


def edit_evidence(delta, covariance, observed):
    weight = np.linalg.solve(covariance, delta)
    expected = (weight @ delta) / 2
    return expected, weight @ observed - expected
```

With $w=\Sigma^{-1}\delta$, the log ratio is $w^\top y-w^\top\delta/2$. Its average under local use is the **KL divergence** $D_{\rm KL}(p_{\rm local}\Vert p_{\rm disruption})=w^\top\delta/2$ in nats.

At covariance $c$, the sum and difference directions have eigenvalues $5+c$ and $5-c$. A earns $4/(5+c)$ and B earns $1/(5-c)$. For $c=4$, **B wins 1 to $4/9$**. Subtracting the views cancels the shared noise. At zero, A wins $4/5$ to $1/5$. They tie at $c=3$.

At $(2,0)$ the observed scores are 0 and 1. B scores $y_1-y_2-1=-1$ at $(3,3)$. The pair favors disruption because the predicted contrast vanished. Both accounts could fit poorly. Defend your choice by estimating covariance on separate pilot scenes first.

[TTIC 31200, lecture 8, exercise 1.4 in §1.2](https://home.ttic.edu/~madhurt/courses/infotheory2022/l8.pdf#page=3) asks for Gaussian KL divergence. The shared covariance and patch designs are our example.

</details>
