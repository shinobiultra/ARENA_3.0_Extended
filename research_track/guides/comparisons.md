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
| [W07](#w07) | Can a smaller query edit break a copy that a larger edit preserves? |
| [W10](#w10) | Can teaching an explanation spoil the answer? |
| [W12](#w12) | Can the worse reconstruction come from the better code? |
| [W16](#w16) | Can flipping a silent feature change whether the code is optimal? |
| [W26](#w26) | Can a balanced mix of prompts shrink a donor’s effect? |
| [W28](#w28) | Can two lenses fit every example and disagree on the next answer? |
| [W39](#w39) | How many silent switches can the pairing explain? |
| [W40](#w40) | Can you simulate the quieter monitor using only the old alert? |
| [W45](#w45) | Can fewer alarms open more transcripts? |
| [W46](#w46) | Does beating every two-caption swap settle the match? |
| [W56](#w56) | Does your correction work for a new coffee shop? |
| [W57](#w57) | Is a warning worth buying twice? |
| [W60](#w60) | Which edit separates two rival explanations? |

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

## W39 · How many silent switches can the pairing explain?

<a id="w39"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Replace W39’s comparison of sampled continuations. Keep the early predictions and
prefix tests in your write-up. [Anthropic A71](https://www.anthropic.com/research/reasoning-models-dont-say-think)
asks whether a model credits a hint when it switches to the suggested answer.
Here we’ll also count changes to other answers.

One toy question has three choices. A badge suggests C. Each invented row gives
eight equally likely continuations. Lowercase means the report says the badge
influenced the choice, even if the answer is B. Use one uniform draw for both
rows, as in W39’s binary sampler. Here the draw picks a column.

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

Replace W40’s comparison of alert rates. Keep the two reports and your proposed
experiment in the write-up. [OpenAI X54](https://openai.com/index/chain-of-thought-monitoring/)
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

## W45 · Can fewer alarms open more transcripts?

<a id="w45"></a>

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Use these 20 minutes for the cost column of W45’s transfer table. Keep your separate
calibration and evaluation families. In [Goodfire’s G44](https://www.goodfire.com/research/reward-hacking-activation-monitors),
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

For each frozen, recalibrated and refitted reader, report both numbers on the same clean rows.
Use the same budget for the cheap baseline. If violation recall changes, this cost comparison
alone cannot choose a winner. Decide what a miss costs before viewing the last family.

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

## W56 · Does your correction work for a new coffee shop?

<a id="w56"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

[A25 · Anthropic’s July update](https://transformer-circuits.pub/2024/july-update/index.html) asks how many rare features might escape a dictionary. Use this instead of W56’s comparison of rival explanations. In your write-up, name a prediction the results rule out and a narrower claim they support.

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

[A64 · Anthropic’s priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) asks what internal monitoring adds beyond visible outputs. Replace W57’s alert cost comparison. Still report your event, deadline and who pays for false alarms.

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

## W60 · Which edit separates two rival explanations?

<a id="w60"></a>

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 20 minutes on this exercise.
> ```

Substitute this for choosing W60’s next test. Keep your oral defense and figure archive. [G50 · Sharkey et al., §2.1.4](https://arxiv.org/abs/2501.16496) ask how to validate a proposed explanation through predictions.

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
