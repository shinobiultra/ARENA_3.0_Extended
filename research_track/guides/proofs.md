# Can your evidence settle the question?

Try one 35-minute proof in place of a weekly comparison. Start with pencil and
paper. Write down what you expect before opening a hint or running a check.
Copy each Python block into a new cell in the same notebook. You need NumPy on a CPU.
All three experiments use invented data. Use the transfer question to explain
what evidence you would need in the assigned paper.

| Week | Your task |
|---|---|
| [W14](#w14) | Explain why unrelated representations can agree perfectly. |
| [W31](#w31) | Decide which measurements predict the effect of deleting a coordinate. |
| [W53](#w53) | Find out when two reviews suffice to estimate the variance of an audit. |

## W14 · Can you catch four mismatched names with a perfect correlation?

<a id="w14"></a>

You ask *When was Ada born?* and *Ada's year of birth was …* A colleague hands you two
tables of toy activations, one per wording. They've lost the row labels on the second table.
They propose matching up the names by finding the pairing with the strongest correlation
between two linear readers. Each pairing gets its own best pair of readers.

Spend **35 minutes** on this in place of one W14 paraphrase comparison. Keep the same
write-up. You'll need dot products, rank and the [SVD](math.md#m06). We'll derive when the
match is forced, build the [canonical correlation](math.md#m07) calculation in NumPy on a CPU
and compare it with a reader you freeze before trying any pairings.

### Find the overlap by hand · 8 minutes

Each row gives two activation vectors for one invented person. The last column
marks an even birth year with $+1$ and an odd one with $-1$. We've put the names back
for a moment.

| Person | First wording $X$ | Second wording $Y$ | Year sign |
|:--|--:|--:|--:|
| Ada | $(2,0)$ | $(2,0)$ | $+1$ |
| Bo | $(0,2)$ | $(0,2)$ | $+1$ |
| Cy | $(0,-2)$ | $(-2,0)$ | $-1$ |
| Di | $(-2,0)$ | $(0,-2)$ | $-1$ |

For each table, average the two coordinates within each row. Check you get the year
sign. Freeze those two readers. Now keep $X$ in order and reorder $Y$ to **Bo, Di, Ada, Cy**.
Nobody is paired correctly.

**Make a prediction first.** Your colleague claims that if this destroys the correlation
of the frozen readers, the *best* correlation must also fall below one. Compute the frozen
correlation. Can you disprove the claim by changing just one sign in a reader? How many
pairings give a correlation of $+1$ even with both readers frozen?

Now drop the numbers. A linear reader gives one score per person. Subtract the column
means from each table and call the resulting column spaces $U,V\subseteq\mathbb R^n$,
of ranks $r,s$. These spaces contain every possible centered score vector. Pearson
correlation is the dot product after scaling each nonzero score vector to unit length.

1. When can two readers correlate perfectly? How many mutually orthogonal score
   directions can match perfectly?
2. Use $\dim(U+V)=r+s-\dim(U\cap V)$. What is the largest possible dimension of the
   sum for these ranks after centering? Bound the number of mutually orthogonal
   perfect matches from below for **every** row permutation.
3. How many of the 24 pairings could you rule out by a best correlation below one?

<details>
<summary>Hint</summary>

The sum of a centered vector's entries is zero. Draw two planes through the origin in
three dimensions. Where do they have to meet?

</details>

<details>
<summary>Solution · Which question did the new reader answer?</summary>

The frozen scores are $a=(1,1,-1,-1)$ and $b=(1,-1,1,-1)$. Their dot product vanishes.
Take **half the difference** of the two $X$ coordinates. You get $b$, so the best
correlation is still one. You've learned to group Ada with Cy. They have opposite year
signs. Your colleague silently changed what the first reader measured.

Freezing helps you reject this pairing. You still cannot identify the names.
Swap Ada with Bo or Cy with Di, or do both. The scores stay the same because each
pair shares a sign. With the original pairing included, $2!\,2!=4$ orders give $+1$.

Two unit vectors $u,v$ have dot product one exactly when they coincide, since
$\lVert u-v\rVert^2=2-2u^\top v$. Every common unit vector can be
read from both tables. An orthonormal basis of the intersection gives the maximum
number of mutually orthogonal perfect matches. Centering puts both spaces in the
$(n-1)$-dimensional plane perpendicular to the vector of ones. The sum has dimension
at most $\min(r+s,n-1)$. You can attain that dimension by taking the first $r$ and
last $s$ vectors of an orthonormal basis of this plane for the two spaces. Thus

$$
\dim(U\cap V)\ \ge\ \max\{0,r+s-(n-1)\}.
$$

Permuting rows preserves both rank and centering. Here $2+2-3=1$, so **zero** pairings
can be ruled out. Four people are the smallest example with two *different* centered
planes of rank two. With three people both would fill the entire centered space.

</details>

### Exercise - how many directions agree?

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 13 minutes on this exercise.
> ```

Maybe the runner-up will rescue the matching rule. Let $Q,R$ have orthonormal columns
spanning $U,V$. Write the unit scores as $Qu,Rv$ for unit $u,v$. Their correlation
is $u^\top Q^\top Rv$. Maximizing gives the largest singular value of $Q^\top R$.
Requiring the next scores to be orthogonal to the previous ones on each side gives
the remaining singular values in turn. These are the **canonical correlations** $\rho_i$,
also the cosines of the principal angles between the score spaces.

Complete two functions in a fresh cell. Both inputs are real `float64` matrices with
the same number of rows and positive centered ranks. They can have different widths
and repeated columns. Keep singular values **above** $10^{-10}$ when finding each
basis. This absolute cutoff suits these examples. Rescaling real activations could
change which directions it keeps. Return a vector of $\min(r,s)$ correlations in
decreasing order, including zeros.

Return a row of correlations for each permutation of the second table in
`itertools.permutations` order, including the original. Keep $X$ fixed. Use three to
five rows, including the three-row tests. Enumeration grows as $n!$.

**Predict before running.** Could a wrong pairing beat the true pairing on
the *second* correlation? The last printed number averages $\sum_i\rho_i^2$ over all
pairings. Is that average above or below the true pairing's total?

```python
from itertools import permutations
import numpy as np


def correlations(x, y):
    """Return all canonical correlations in decreasing order."""
    # TODO Center, find two bases, then take one more SVD.
    raise NotImplementedError


def pairings(x, y):
    """Refit both readers for each ordering of y, keeping x fixed."""
    # TODO Move each person's coordinates together.
    raise NotImplementedError


def test_readers(fit, sweep):
    u = np.array([1., -1., 0., 0.])
    v = np.array([0., 0., 1., -1.])
    dup = np.column_stack((u, 3 * u + 2))
    other = (3 * u + 4 * v + 7)[:, None]
    result = fit(dup, other)
    assert result.shape == (1,), "Count independent score vectors"
    uv = np.column_stack((u, v))
    assert fit(dup, uv).shape == (1,), "Drop redundant columns"
    np.testing.assert_allclose(
        result, [0.6], atol=1e-10, rtol=0, err_msg="Check centering",
    )
    w = np.array([1., 1., -1., -1.])
    np.testing.assert_allclose(
        fit(uv, np.column_stack((u, w))), [1., 0.], atol=1e-10, rtol=0,
        err_msg="Return both correlations, largest first",
    )
    for scale, rank in ((1e-11, 1), (1e-9, 2)):
        shape = fit(uv, np.column_stack((u, scale * v))).shape
        assert shape == (rank,), "Apply the absolute cutoff to each centered input"

    short = np.array([[1.], [0.], [-1.]])
    np.testing.assert_allclose(
        sweep(short, short), [[1.], [.5], [.5], [.5], [.5], [1.]], atol=1e-10, rtol=0,
        err_msg="Include all permutations and let either reader change sign",
    )
    a = np.array([[1.], [-1.], [0.]])
    b = np.array([[2.], [1.], [-3.]])
    expected = np.array([1., 5., 1., 4., 5., 4.])[:, None] / np.sqrt(28.)
    np.testing.assert_allclose(
        sweep(a, b), expected, atol=1e-10, rtol=0,
        err_msg="Permute only the second table in the specified order",
    )


def compare(x, y, order):
    frozen = np.corrcoef(x.mean(axis=1), y[order].mean(axis=1))[0, 1]
    fits = pairings(x, y)
    print("Frozen and refitted for this order", round(frozen, 4),
          correlations(x, y[order]).round(4))
    print("Original order", fits[0].round(4))
    perfect = np.isclose(fits, 1, atol=1e-10, rtol=0)
    print("Perfect in each column", perfect.sum(axis=0), "out of", len(fits))
    print("Mean sum of squares", round(np.mean(np.sum(fits**2, axis=1)), 4))


test_readers(correlations, pairings)
x = np.array([[2., 0.], [0., 2.], [0., -2.], [-2., 0.]])
y = x[[0, 1, 3, 2]]
compare(x, y, [1, 3, 0, 2])
```

<details>
<summary>Hint</summary>

The **left** singular vectors have one entry per person. Use `full_matrices=False`.
A tuple of integer indices can index multiple axes in NumPy. Use `y[list(order)]`.

</details>

<details>
<summary>Solution · Why do some wrong pairings look even better?</summary>

Replace the two definitions above and rerun the cell.

```python
def correlations(x, y):
    def basis(z):
        u, d, _ = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
        return u[:, d > 1e-10]

    q, r = basis(x), basis(y)
    return np.linalg.svd(q.T @ r, compute_uv=False)


def pairings(x, y):
    return np.stack([correlations(x, y[list(p)]) for p in permutations(range(len(y)))])
```

**Why two three-row tests?** The symmetric test checks that opposite score vectors
can be aligned by flipping a sign. It cannot catch a swapped input. For the asymmetric
test, the column $(1,-1,0)$ takes the difference of the first two shuffled entries
of $(2,1,-3)$. Either reader can flip sign. Divide the absolute difference by the
product of the lengths, $\sqrt{2\cdot14}$. Shuffling the first table applies the
inverse permutation to the pairing. That gives the same totals across all orders,
but the wrong score for some named pairings.

With the true pairing, both readers can produce $a$. Taking half the difference on
each side gives $b$ for $X$ and $c=(1,-1,-1,1)$ for $Y$. The three vectors $a,b,c$
are mutually perpendicular. Dividing them by two gives unit vectors. In these bases
$Q^\top R$ has diagonal entries $1,0$ and zero elsewhere.

Now swap just Cy and Di in $Y$. The two tables become identical. You get **two**
perfect matches even though you paired two different people. To count all such
orders, notice that opposite rows of $X$ must always receive opposite scores.
The same is true of $Y$. Put any of the four rows of $Y$ at Ada. Its opposite must
go at Di. Both orders of the remaining pair work. That gives $4\times2=8$.

Every reordering sends the three balanced sign patterns $a,b,c$ to the same three
patterns up to sign and order. The other 16 orders therefore share one direction
and have perpendicular directions left over. The average total is
$(8\cdot2+16\cdot1)/24=4/3$. Even the **average** pairing beats the true one.

</details>

### Try it yourself · One more person and a proof in 10 minutes

Add a fifth row $(0,0)$ to both tables, then change just that last row of $Y$ to
$(5,5)$. Keep the fifth person in place for the frozen-reader comparison. Include
all five people in the exhaustive sweep.

**Make a prediction first.** Does removing the guaranteed intersection force the best
correlation below one? Hold the mismatch **Bo, Di, Ada, Cy, fifth person** fixed.
For each fifth row, maximize over readers alone. Compare with the best readers for the
true order. Can this score distinguish the two orders?

**Go deeper.** Can you predict the average total over *all* shuffles from just $n,r,s$?
Use $\sum_i\rho_i^2=\lVert Q^\top R\rVert_F^2$, the sum of squared dot products over
all $rs$ column pairs. For one centered unit column $v$ of $R$, let $w$ be a uniformly
shuffled copy. Find $\mathbb E[w_i^2]$ and $\mathbb E[w_iw_j]$ for $i\ne j$. Use them
to evaluate $\mathbb E[(u^\top w)^2]$ for a fixed centered unit column $u$ of $Q$.

```python
for t in (0., 5.):
    compare(np.vstack((x, [0., 0.])), np.vstack((y, [t, t])), [1, 3, 0, 2, 4])
```

<details>
<summary>Help - how should I interpret this? Check the fifth person and the proof</summary>

The first two measurements use the particular mismatch. The last three use every order,
including the true order.

| Added row of $Y$ | Frozen | Best refit | First perfect | Both perfect | Mean total |
|:--|--:|--:|--:|--:|--:|
| No fifth person | 0 | 1 | 24/24 | 8/24 | 1.3333 |
| $(0,0)$ | 0 | 1 | 56/120 | 8/120 | 1.0000 |
| $(5,5)$ | 0 | 0.4082 | 32/120 | 0/120 | 1.0000 |

At five rows the lower bound is zero. Appending zeros leaves every old dot product
unchanged for the particular mismatch. A zero lower bound permits overlap.

Append a zero to each of $a,b,c$. For the mismatch, the space on the left still has
basis vectors $a,b$. The half-difference on the right is $-c$. Its half-sum becomes
$b+tq$ after centering, with $q=(-1,-1,-1,-1,4)/5$. This new direction $q$ is
perpendicular to all three old ones. Thus the only nonzero overlap comes from
$b$ against $b+tq$. Divide their dot product by both lengths to get

$$
\rho_1=\frac{2}{\sqrt{4+4t^2/5}}.
$$

At $t=5$ this is $1/\sqrt{6}$. The frozen correlation stays zero because $a$ misses
both $b$ and $q$. For the true order, the overlapping pair is $a$ against $a+tq$,
giving exactly the same maximum. The score cannot identify which order is right.
If you also optimize over pairings, the table shows 32 other orders scoring one.

**Why did the mean stay fixed?** Each squared entry of $w$ has expectation $1/n$
since the squares sum to one. All distinct pairs have the same expected product.
Expand $(\sum_i w_i)^2=0$. The diagonal contributes one, so each of the $n(n-1)$
ordered off-diagonal products has expectation $-1/[n(n-1)]$. The same identity for
the fixed $u$ gives $\sum_{i\ne j}u_i u_j=-1$. Hence

$$
\mathbb E[(u^\top w)^2]=\frac1n+\frac1{n(n-1)}=\frac1{n-1},
\qquad \mathbb E\sum_i\rho_i^2=\frac{rs}{n-1}.
$$

You may use the row-permuted $R$ as the new basis because a row permutation
preserves orthonormality. Linearity of expectation handles the shared permutation.
The two five-person cases have the same ranks, hence the same mean. Their counts
of perfect matches differ. This reference mean for uniform shuffling gives no
probability that the observed pairing is correct.

</details>

<details>
<summary>Optional challenge · Can you recover 56 and 32 without enumeration?</summary>

Any $X$ score vector has the form $(p,q,-q,-p,0)$. Pick which row of $Y$ lands
in the fifth slot. Requiring its score to vanish usually fixes the reader up to scale.
Can the remaining four scores be paired into opposites in slots 1 and 4, then 2 and 3?

**At $t=0$** the original fifth row scores zero for every reader. If it stays in place,
all 24 old pairings work. Put one of the other four rows there. The score on its
opposite must also vanish, leaving two zeros and two opposite nonzero scores to place.
Choose which of the two slot pairs gets the zeros. The rows in each pair can go in
either order. This adds $4\cdot2\cdot2\cdot2=32$ orders, giving 56.

**At $t=5$** the centered half-sum and half-difference for the unshuffled $Y$ are
$h=(0,0,-2,-2,4)$ and $c=(1,-1,-1,1,0)$. Consider a nonzero combination.

- If row 5 stays last, only $c$ survives. Choose the positive slot in each pair.
  Assign the two positive rows in either order and likewise for the negatives.
  This gives $2^4=16$ orders.
- Put row 1 or 2 last. Only $h$ survives. The 4 has no opposite.
- Put row 3 or 4 last. You need $h-2c$ or $h+2c$, respectively. Both leave
  $2,-2,4,-4$ in some order. Choose which pair gets the fours and the order in each
  pair. Including the two choices of last row gives another $2^4=16$ orders.

So 32 orders work. Each admits just one independent match, since making the last
score zero has already used up one of the two degrees of freedom.

</details>

### Back to the paper · 4 minutes

Look at Figures 1, 2 and 5 of
[A51, Pearce and Batson on birth years](https://transformer-circuits.pub/2026/birthyears/index.html).
Figure 2 probes birth years at different tokens and layers. For the intervention in
[Figure 1](https://transformer-circuits.pub/2026/birthyears/methods.html), the authors
supply three year digits and silence routed neurons in layers 34–42 of Nemotron 3 Ultra.
They rank neurons by clean activation at the space token. At each budget $k$, they add
back the top $k$ outputs and check whether this repairs at least 80% of the lost log
odds of the correct final digit against the other nine. The line in Figure 5 measures
recovery. The bars describe the intact network.

Imagine adding our two-wording comparison at one fixed layer and token. With 40 people
and centered ranks 32 and 30, how many **mutually orthogonal perfect score directions**
are guaranteed? Can you construct spaces attaining the bound? Does it tell you how many
neurons to restore?

Sketch a test each for reader agreement, year prediction and restoration. Which people
would you reserve for evaluation? Give one control per test. Could meeting the 80%
criterion still leave the wrong digit ahead?

<details>
<summary>Solution · Separate the three measurements</summary>

You get at least $32+30-39=23$ mutually orthogonal perfect matches even after shuffling
identities and refitting. Of 39 orthonormal centered directions, give 23 to both
spaces, nine more to the first and the last seven to the second. The bound is sharp.
It says nothing about restoration. Here are three proposed tests.

1. **Agreement.** Split by person, keeping aliases and paraphrases together. Fit
   centering and readers on TRAIN. Choose rank on DEV. Freeze the readers, including
   their signs and the basis within tied subspaces. Measure agreement on unseen TEST
   people. Jointly reordering both
   tables must preserve agreement. Shuffle just one table by person within comparable
   fame groups if those people are exchangeable under your null hypothesis. The
   unrestricted shuffle mean need not apply.
2. **Year prediction.** Two readers might agree on name length. Train a probe for
   exact years on TRAIN using a token **before** the year digits. Freeze the probe and
   score those TEST people first on familiar templates, then on a new template family.
   Compare with a baseline using just name length and token count.
3. **Restoration.** The paper ranks neurons by activation. As a control, try random
   active neurons matched by layer and budget. Compare by fame group. Write $L_0$,
   $L_a$ and $L_k$ for clean, ablated and restored log odds of the correct digit.
   To match Figure 1, use people whose years the model knows under the paper’s rule.
   Where $L_0-L_a\ge1$ nat, measure $(L_k-L_a)/(L_0-L_a)$ at each $k$ independently.
   Recovery can fall when $k$ increases. Count exclusions and report digit accuracy.

For example, take $L_0=1$, $L_a=-5$ and $L_k=-0.2$. You recovered $4.8/6=80\%$.
Among ten digits the correct one now has probability $1/(1+e^{0.2})\approx0.4502$.
A rival could have 0.50 and eight others share the rest. Restoring those neurons was
sufficient for that recovery criterion in the ablated network. Removing them from
the intact model would test necessity.

</details>

**Takeaway.** Before declaring two representations aligned, count how many perfect
matches every shuffled table gets for free. Then ask which fixed reader carries
your chosen fact to new people.

For the underlying tools, see [Stanford STATS 305C on CCA](https://web.stanford.edu/class/stats305c/lectures/CCA.html),
[CMU 36-755, lecture 13, definition 13.1](https://www.stat.cmu.edu/~arinaldo/Teaching/36755/F16/Scribed_Lectures/October12.pdf#page=1)
and [Michigan State MTH 415, lecture 10, §2](https://users.math.msu.edu/users/wangron6/MTH415_Lecture10.pdf#page=2).
For when a shuffle justifies inference, see
[Minnesota STAT 5601 on permutation tests](https://www.stat.umn.edu/geyer/old/5601/examp/perm.html).

## W31 · Will deleting the first number change the answer?

<a id="w31"></a>

A toy reader gives A a lead of $1$ logit. One step later its lead is $1.5$, then $0.25$,
then $0.375$. A second reader agrees exactly. You can try any sequence of inputs you like
and they'll keep agreeing. Both even store $(2,1)$ after the first pulse.

Imagine opening each reader and setting its first number to zero. Would you bet that
they'll still pick the same answer?

Replace **35 minutes of W31** with this investigation. Keep the same write-up. You'll infer
how much memory the reader needs, try to predict a deletion, then find out what extra
measurements would settle the question. You'll need matrix multiplication, the determinant
of a two-by-two matrix and [the idea of editing a state](math.md#m16).
Use NumPy on a CPU. All the numbers here come from a linear toy.

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 35 minutes on this exercise.
> ```

### How much memory do four margins reveal? · 8 minutes

Start with empty memory. At each step a matrix $A$ mixes what's in memory. We then add
a scalar input $u_t$ times a fixed column $b$. A row $c$ reads the A-minus-B margin.
Positive picks A, negative picks B and zero is a tie. The same matrices apply at every step.

$$
x_{-1}=0,\qquad x_t=A x_{t-1}+b u_t,\qquad y_t=c x_t.
$$

Send a single $1$, then only zeros. Call the resulting margins $h_t=cA^t b$.
The four numbers above are $h_0,\ldots,h_3$. Assume each reader stores **at most two**
real numbers. You see the margins exactly.

We can prepare two different memories just by waiting. Read immediately after the pulse
and one step later. Repeat with a one-step wait before the first reading. Place those two
pairs in the columns of $H$. Now wait one extra step in both trials to get $H_+$.

$$
H=\begin{pmatrix}h_0&h_1\\h_1&h_2\end{pmatrix},\qquad
H_+=\begin{pmatrix}h_1&h_2\\h_2&h_3\end{pmatrix}.
$$

**Make a prediction first.** Could a single number in memory explain the four margins?
Could a different two-number reader give a different $h_4$?

Write $R=[b,Ab]$ for the two preparations and stack $c,cA$ as the rows of $O$.
Factor both tables using $O,A,R$. Compute $\det H$. Express a state as $x=Rz$, where
$z$ says how much of each preparation it contains. Which matrix advances $z$ one step
without input? Get $h_4$ by hand.

<details>
<summary>Hint</summary>

The bottom right entry of $OR$ is $(cA)(Ab)$. Try inserting one more $A$ between those
two factors. For square factors use $\det(OR)=\det(O)\det(R)$. To get the step matrix
$F$ in the new coordinates, start with $RF=AR$.

</details>

<details>
<summary>Solution · Recover a step from two tables</summary>

$$
H=OR=\begin{pmatrix}1&3/2\\3/2&1/4\end{pmatrix},\quad
H_+=OAR=\begin{pmatrix}3/2&1/4\\1/4&3/8\end{pmatrix}.
$$

With one memory slot $O$ would have just one column. Both columns of $H$ would be
multiples of it. We find $\det H=1/4-9/4=-2$. We need at least two slots. The supplied
upper bound gives exactly two, so $O$ and $R$ are both square and invertible.

We can therefore specify states by the two pulse preparations. In these coordinates

$$
F=H^{-1}H_+=R^{-1}AR=
\begin{pmatrix}0&1/4\\1&0\end{pmatrix}.
$$

Check the columns. The first preparation $b$ advances to the second, $Ab$.
The second advances to $b/4$. Thus $F^2=I/4$, so $h_4=h_2/4=1/16$.
Even the input and readout are fixed in these coordinates. Adding $b$ adds $(1,0)^\top$
to $z$ and the margin is the first row of $H$ times $z$. This pins down the response
to **every** input sequence. A coefficient in $z$ tells us how to prepare a state.
It needn't equal a particular slot inside the reader.

Without the size bound, an extra chain of five slots could pass each input along one
slot per step. Adding its last slot to the margin would first change $h_4$.

</details>

### What does agreement on every input buy you? · 7 minutes

Can you prove this claim or find a counterexample?

> If two linear readers use the least possible memory and agree on every input sequence,
> deleting the first coordinate in each must have the same effect.

Here are two candidates. In the first reader take

$$
A=\begin{pmatrix}1/2&0\\0&-1/2\end{pmatrix},\quad
b=\begin{pmatrix}2\\1\end{pmatrix},\quad c=(1,-1).
$$

For the second, reflect the memory with

$$
T=\frac15\begin{pmatrix}3&4\\4&-3\end{pmatrix},\qquad
A'=TAT^\top,\quad b'=Tb,\quad c'=cT^\top.
$$

Check $T^\top T=I$ and $Tb=b$. Prove $x'_t=T x_t$ by induction. Then put
$P=\operatorname{diag}(0,1)$ just after the first pulse and before reading the margin.

**Make a prediction first.** Both deletions move the state by exactly two units.
Which reader, if either, switches to B? Find the edit $P'$ in reader two that maps
*every* transformed state $Tx$ to the transformed edited state $TPx$.

<details>
<summary>Solution · Compare the two deletions</summary>

The empty memories satisfy $x'_{-1}=Tx_{-1}$. Substitution gives
$A'Tx_{t-1}+b'u_t=T(Ax_{t-1}+bu_t)$ and $c'Tx_t=cx_t$. The first reader produces
$h_t=2(1/2)^t-(-1/2)^t$, so both reproduce the four measurements and both are minimal.

The first deletion leaves $(0,1)^\top$, with margin $-1$.
The second leaves the same pair of numbers, read by $c'=(-1/5,7/5)$, with margin $7/5$.
Only the first flips. Even the **sign** of the change differs.

To match the edit, require $P'Tx=TPx$ for every $x$. This gives $P'=TPT^\top$.
It leaves $T(0,1)^\top=(4/5,-3/5)^\top$ after the pulse, and the margin returns to
$-1$. The original first axis moved to $(3/5,4/5)^\top$. Deleting along the old axis
silently changed the question. Two slots are the smallest example possible here.
With one slot the deletion empties memory in both readers.
Matching only the immediate margin leaves a general linear edit ambiguous. We could
add any matrix whose columns lie in the null space of the readout $c'$.

</details>

### Can two single edits predict a double edit? · 14 minutes

Now the reader is sealed again. You get one button that applies an unknown **fixed
linear edit** $E$. Press it once on $b$ and once on $Ab$ in separate trials. Each time
record the immediate margin and the margin one step later with no further input. These
are the columns of a new table $G$. No trial so far has used the button twice.

Work out $G$ in terms of $O,E,R$. Find the matrix $M$ that applies the button to $z$.
Your measurements must suffice even when the button is a general linear map.
Would one preparation alone suffice then?

**Make a prediction first.** Send two successive ones. Press the button after the
second input, wait a step with zero input, then press again. If each press deletes the
same coordinate, can the second press still change the margin?

Implement `forecast`. The two entries of `pulses` are ordered **latest, previous**, so
the prepared state is $b\,u_{\rm latest}+Ab\,u_{\rm previous}$. Return three margins
in order, immediately after pressing, after waiting, and after pressing again.
Use only the measured tables. Assume $H$ is invertible. Use `np.linalg.solve`.

```python
import numpy as np

def forecast(h, G, pulses):
    # TODO Build H and H_plus from four consecutive margins.
    # TODO Recover the update and the button in preparation coordinates.
    # TODO Return three margins in a one-dimensional array.
    raise NotImplementedError

def test_forecast(fn):
    # Memory swaps slots each step. The button moves the sum into slot one
    # and clears slot two. The readout sees slot one.
    G = np.array([[1., 1.], [0., 0.]])
    got = fn(np.array([1., 0., 1., 0.]), G, np.array([3., 2.]))
    np.testing.assert_allclose(got, [5, 0, 5], rtol=0, atol=1e-12)

    # No edit. Send a single pulse one step before the first measurement.
    h = np.array([1., 1.5, 0.25, 0.375])
    G = np.array([[1., 1.5], [1.5, 0.25]])
    got = fn(h, G, np.array([0., 1.]))
    np.testing.assert_allclose(got, [1.5, 0.25, 0.25], rtol=0, atol=1e-12)

    # In preparation coordinates, (x, y) advances to (2*y, x).
    # Read x + 2*y. The button sends (x, y) to (x+y, 2*y).
    G = np.array([[1., 5.], [2., 6.]])
    got = fn(np.array([1., 2., 2., 4.]), G, np.array([2., -1.]))
    np.testing.assert_allclose(got, [-3., -2., 1.], rtol=0, atol=1e-12)

test_forecast(forecast)
```

<details>
<summary>Hint</summary>

If $x=Rz$, applying the button gives $ERz=RMz$. Multiply by $O$ on the left.
Which table goes on each side? Solving $HZ=B$ works column by column. The first
column of $Z$ is the solution for the first column of $B$.

</details>

**Try it yourself.** These are the measurements for the two readers. Supply the fourth
table yourself for the matched edit $TPT^\top$ in reader two. Then change just the latest
input from $1$ to $-1$. Predict which immediate choices will change.

```python
h = np.array([1., 1.5, 0.25, 0.375])
trials = {
    "no change": np.array([[1., 1.5], [1.5, 0.25]]),
    "first reader": np.array([[-1., 0.5], [0.5, -0.25]]),
    "second reader": np.array([[1.4, 1.54], [0.1, 0.11]]),
}
for latest in (1., -1.):
    for name, G in trials.items():
        print(latest, name, forecast(h, G, np.array([latest, 1.])).round(5))
```

<details>
<summary>Solution · Infer the effect of pressing the button</summary>

The edit happens between preparation and measurement. Hence $G=OER$, so solving
$HM=G$ gives $M=R^{-1}ER$. Expanding $(OR)^{-1}OER$ cancels $O$
and leaves the edit in the same basis as $F$. The readout in that basis
is $cR=(h_0,h_1)$.

If only the third test fails, check the order of multiplication. In the first two
tests $H=I$ or $G=H$, so $H^{-1}G$ and $GH^{-1}$ happen to agree. In the third,
trace $(2,-1)$ through the three operations. The states are $(1,-2)$, $(-4,1)$
and $(-3,2)$. Reading $x+2y$ gives $-3,-2,1$.

With only the trial on $b$, any extra map that vanishes on $b$ escapes detection.
For instance add $D=\begin{pmatrix}1&-2\\0&0\end{pmatrix}$ to $E$ in reader one.
Then $Db=0$ and $DAb=(2,0)^\top$. Even an infinitely long recording after the first
press misses a two-logit difference on the other preparation. For any one preparation
you can choose a nonzero row orthogonal to it as the first row of $D$. This argument
allows arbitrary linear buttons. Extra structure on $E$ can reduce the measurements needed.

Replace the stub, rerun the test and run the trials.

```python
def forecast(h, G, pulses):
    H = np.array([h[:2], h[1:3]])
    H_plus = np.array([h[1:3], h[2:4]])
    F = np.linalg.solve(H, H_plus)
    M = np.linalg.solve(H, G)
    pressed = M @ pulses
    waited = F @ pressed
    return H[0] @ np.column_stack((pressed, waited, M @ waited))

test_forecast(forecast)
```

The matched edit has $G'=OT^\top (TPT^\top)TR=OPR$. Add
`trials["matched"] = trials["first reader"].copy()` before the loop.

</details>

<details>
<summary>Help - how should I interpret this?</summary>

| Latest input | Button | Press | Wait | Press again |
|:--|:--|--:|--:|--:|
| $+1$ | No change | 2.50 | 1.75 | 1.75 |
| $+1$ | First reader | −0.50 | 0.25 | 0.25 |
| $+1$ | Second reader | 2.94 | 0.21 | 0.4116 |
| $+1$ | Matched | −0.50 | 0.25 | 0.25 |
| $-1$ | No change | 0.50 | −1.25 | −1.25 |
| $-1$ | First reader | 1.50 | −0.75 | −0.75 |
| $-1$ | Second reader | 0.14 | 0.01 | 0.0196 |
| $-1$ | Matched | 1.50 | −0.75 | −0.75 |

Only the first and matched edits switch their immediate choice as you change the input.
Why does pressing twice matter in the other reader? With two positive pulses the second
reader starts at $(2.2,2.1)^\top$. The first press leaves $(0,2.1)^\top$. The next step
has matrix

$$
TAT^\top=\begin{pmatrix}-0.14&0.48\\0.48&0.14\end{pmatrix}.
$$

That step writes $1.008$ back into the emptied slot. Its contribution is
$-0.2\times 1.008=-0.2016$. Clearing it raises the margin from $0.21$ to $0.4116$.
Two consecutive deletions satisfy $P^2=P$. With an intervening step, the relevant
product is $PA'P$. The difference between waiting and pressing again is
$(I-P)A'P x$. The first slot stays empty for every starting state exactly when
$(I-P)A'P=0$. In reader two this matrix has a single nonzero entry, $0.48$ at
the top right. In reader one the corresponding matrix is zero. Matching the edit
in reader two also gives zero because the whole product transforms together.

For the immediate margin alone the exact test is $c'(I-P)A'P=0$. A refilled slot
could be invisible to that row. Here the margin moves even though A still wins.

</details>

### Back to predictive concept decoders · 6 minutes

In [W31's L18, Huang et al., equation 1](https://arxiv.org/pdf/2512.15712#page=3),
a learned map scores concepts, keeps the largest $k$ entries, then turns the sparse code
into a vector for a decoder. In our notation, for input activation $a$ this is

$$
s=\operatorname{TopK}(Wa+d),\qquad v=Vs.
$$

Suppose a colleague renumbers the concepts with permutation matrix $S$. They replace
$W,d,V$ by $SW,Sd,VS^\top$. Assume no ties at the cutoff. Predict the decoder input,
then write a control for a reported effect of deleting concept 17 **after** selection.
Would our reflection $T$ on two concept scores give the same guarantee for $k=1$?

<details>
<summary>Solution · Which concept should you delete?</summary>

Selecting the largest $k$ commutes with renumbering. The new code is $Ss$ and the new
input is $VS^\top Ss=Vs$. If $P_{17}$ zeroes entry 17, use $SP_{17}S^\top$ in the new
code. The edited vector must also agree exactly in real arithmetic. At a token where
entry 17 is selected and nonzero, swap it with a concept $j$ inactive there. Deleting
$j$ now reproduces the original edit. As a control, delete the new 17 at this token
only. This edit does nothing there. Keep selection fixed.

The reflection can mix active and inactive entries. Take $V=I$ so the decoder can see
the difference. For scores $(2,1)^\top$, selecting
one after reflecting gives $(2,0)^\top$. Reflecting after selecting gives
$(6/5,8/5)^\top$. Thus TopK can break the agreement under an orthogonal change of basis.

This checks whether two edits give the **decoder** the same input. Measuring how much
that input affects its answers takes a decoder run. To study the **subject model**,
choose an edit in its own activations. Compare with a self-patch and an equal-length
unrelated edit at the same site, measuring the subject's margin on matched inputs.
Our toy supplies no direction for that edit.

</details>

**Keep for W31.** Save the two-pulse table and one sentence explaining what the button
trials add to perfect forecasts. The proof assumes a fixed linear update and exact
measurements. Suppose you built a loop that recomputed TopK during the wait. Which
part of the argument might break?

<details>
<summary>Solution · Where does linearity enter?</summary>

Deleting one entry after selection is a fixed linear map of the sparse code.
Recomputing TopK after an edit can change which entries survive. A single matrix
$F$ may no longer predict the wait for every preparation. Even with a fixed set of
selected entries, a surviving bias from $d$ can make the encoder affine. This loop
is a proposed variation on the toy. Equation 1 describes a single encoding step.

</details>

For the rank argument see lecture 12, lemma 1 in
[UC Davis EEC 250](https://www.ece.ucdavis.edu/~levy/eec250/lec12.pdf#page=12).
Compare
[theorem 3 and equations 34–35](https://www.ece.ucdavis.edu/~levy/eec250/lec12.pdf#page=18)
with your two tables. Which factors were you free to change together?

<details>
<summary>Solution · How special was the reflection?</summary>

Any invertible $U$ gives $R'=UR$, $O'=OU^{-1}$ and $A'=UAU^{-1}$.
The factors of $U$ cancel in both $O'R'$ and $O'A'R'$. Use $b'=Ub$ and $c'=cU^{-1}$.
For a matched button use $E'=UEU^{-1}$ so the third table stays fixed too.
Requiring the same numbers in the initial pulse state imposes $Ub=b$.
Our reflection also preserves lengths, which makes the displacement comparison fair.

</details>

## W53 · Can two reviews tell you how noisy the audit is?

<a id="w53"></a>

Your activation reader flags four toy models. You can afford to check two. Each model has
a 50% chance of review. Both flags you check turn out to be false. Another pair could
give zero false flags. How much does the fraction vary over repeated draws from the same
four models?

Use **35 minutes of W53** in place of one comparison. You'll prove when an unbiased estimate
of the variance exists and find a design where it has to go negative sometimes. You'll need
[variance](math.md#m24), [sampling units](math.md#m26) and NumPy on a CPU.

**Freeze the four flags.** Each model's hidden state responded to at least one of two cues.
Before drawing a pair, fix a fresh prompt per model, its baseline margin $-0.125$ and
deterministic settings. Try the same two cues separately on each model you draw.
A flag is confirmed if either cue raises the margin above zero.
An ignored hidden direction can move a long way without changing the answer.
Let $y_i=1$ for a false flag and $0$ for a confirmed flag. Here “false” means only that
the flag failed this test. Cue margins $(-0.1,0)$ give a 1. A tie at zero fails to confirm.

Each model gives the same bit whichever partner gets drawn. Only the draw is random.
The target is the fraction of the four flags that are false, $\mu=\sum_i y_i/4$.
We report the mean $M$ of the two bits we see.

**Draw the pairs by hand · 8 minutes.** Models A and B share one base checkpoint.
C and D share another. To save repeated setup we sometimes review siblings together.

| Draw | Total probability | Choose uniformly from |
|---|---:|---|
| Siblings | $q$ | AB, CD |
| Different families | $1-q$ | AC, AD, BC, BD |

**Make a prediction first.** Suppose $y=(1,1,0,0)$. At which of $q=0,1/3,1$ will the two
observed bits always agree while the estimated fraction is always off by $1/2$?

Show that $E[M]=\mu$ for any four bits and any $q$. For the given bits find
$V=\operatorname{Var}(M)$ by counting draws. Then try to prove this tempting claim.

> Whenever every model has a chance to be reviewed, there is some rule using the reviewed
> IDs and labels whose expectation equals $V$ for every possible labeling.

Try the smallest audit first. Draw **one** of two models uniformly and report its bit.
Tabulate $V$ for $00,10,01,11$. If you see A, your rule can depend only on A's bit.
What cancels when you add the first and last rows and subtract the middle two?

<details>
<summary>Solution · Why no clever rule can fix a missing pair</summary>

A appears with probability $q/2+2(1-q)/4=1/2$, and the other IDs have the same chance.
Each bit gets weight $1/2$ when sampled, so its expected weight is $1/4$. With $1100$,
the sibling pairs give 1 and 0, and every other pair gives $1/2$. Only the sibling draws
contribute squared error. Thus $V=q/4$. At $q=1$ the two reviewed bits always agree,
and $M$ is always wrong by $1/2$. Suppose you saw two false flags on AB. That result
fits both $1100$ with $V=q/4$ and $1111$ with $V=0$. You can't read the true variance
off one pair.

In the two-model audit the variances are $0,1/4,1/4,0$. But the expectation of any rule
has form $[f(y_A)+g(y_B)]/2$, even if we average over extra randomness in the rule.
Its four-row contrast is zero. The variance has contrast $-1/2$. An unbiased rule is
impossible because it would have to match all four rows.

Does that still matter with two reviews? At $q=1$ hold B and D at zero and vary A and C.
Every rule sees just one varying bit. Our estimate takes values $y_A/2$ and $y_C/2$
with equal chances, so $V=(y_A-y_C)^2/16$. Its contrast is $-1/8$. The same obstruction
survives. At $q=0$ try varying A and B instead. Again they can never appear together.

</details>

**Give every pair a chance · 6 minutes.** Set $0<q<1$. Let $p_{ij}$ be the probability
of drawing the unordered pair $ij$. For AB, that's $q/2$.
Can we pay extra attention to a disagreement when its pair is rarely drawn?

For the two observed bits $a,b$, expand

$$
M^2=\frac{a^2+b^2}{2}-\frac{(a-b)^2}{4}.
$$

Take expectations and subtract $\mu^2$. Use the following identity, which you can check
by expanding the six squares. What coefficient does each squared difference have in $V$?

$$
\frac14\sum_i y_i^2-\mu^2=\frac1{16}\sum_{i<j}(y_i-y_j)^2.
$$

### Exercise - estimate the variance from the one pair you saw

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

For each row of `obs` (shape $(m,2)$), return $M$ and an unbiased variance estimate
$\widehat V$ as the two columns of an $(m,2)$ array. Use just that row and its corresponding
pair probability in `p` (shape $(m,)$). Return zero variance estimate on agreements.
Keep the sign. The outer loop knows the full panel so it can check every possible draw.
Use ordinary probabilities like the ones below. Extremely small values can overflow
when you take reciprocals in floating point.

```python
import numpy as np

def review_pair(obs, p):
    # TODO use the two observed bits and their pair's draw probability
    raise NotImplementedError()

def test_review_pair(fn):
    obs = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    got = fn(obs, np.full(4, 1/6))
    assert got.shape == (4, 2), "Return two numbers per draw."
    np.testing.assert_allclose(got, [[0, 0], [.5, .125], [.5, .125], [1, 0]])
    np.testing.assert_allclose(fn(obs[1:2], np.array([.25])), [[.5, 0]])
    mixed = fn(obs[1:3], np.array([.3, .1]))
    np.testing.assert_allclose(mixed, [[.5, -1/24], [.5, 3/8]],
                               err_msg="Use each pair's own probability. Keep the sign.")
    agreements = fn(obs[[0, 3]], np.array([.4, .05]))
    np.testing.assert_allclose(agreements, [[0, 0], [1, 0]],
                               err_msg="A pair of equal bits has that bit as its mean.")
    print("All tests in test_review_pair passed!")

def audit(y, q):
    if not 0 < q < 1:
        raise ValueError("Some pairs have zero chance of review.")
    pairs = np.array([[0, 1], [2, 3], [0, 2], [0, 3], [1, 2], [1, 3]])
    p = np.array([q/2] * 2 + [(1-q)/4] * 4)
    obs = np.asarray(y)[pairs]
    means = obs.mean(axis=1)
    truth = p @ (means - np.mean(y))**2
    m, v = review_pair(obs, p.copy()).T
    np.testing.assert_allclose(m, means, err_msg="Average the two bits in each pair.")
    return np.array([p @ m, truth, p @ v, p @ np.maximum(v, 0)])

test_review_pair(review_pair)
print("Mean, true variance, mean estimate, mean after clipping")
for q in (1/3, .8):
    print(audit([1, 1, 0, 0], q).round(5))
```

<details>
<summary>Hint</summary>

If a term should contribute $c$ to the expectation and it appears only with probability
$p$, what value should it take when it appears? Check the case of six equally likely pairs.

</details>

<details>
<summary>Solution · How much is one disagreement worth?</summary>

The average of the two squares has expectation $\sum_i y_i^2/4$ by the same argument
as for $M$. The disagreement term gets averaged with the actual pair probabilities.
Subtract $\mu^2$ and collect terms to obtain

$$
V=\sum_{i<j}\left(\frac1{16}-\frac{p_{ij}}4\right)(y_i-y_j)^2.
$$

When you draw $ij$, divide its term by $p_{ij}$. Multiplying back by the chance of
drawing it recovers that term, so the expectation gives the whole sum. This is the
Sen–Yates–Grundy variance estimator for this design. Replace the starter function and rerun.

```python
def review_pair(obs, p):
    a, b = obs.astype(float).T
    return np.column_stack(((a+b)/2, (1/(16*p) - 1/4) * (a-b)**2))
```

| $q$ | $E[M]$ | $V$ | $E[\widehat V]$ | Mean after clipping at zero |
|---:|---:|---:|---:|---:|
| $1/3$ | 0.5 | 0.08333 | 0.08333 | 0.08333 |
| 0.8 | 0.5 | 0.2 | 0.2 | 0.2 |

At $q=0.8$ each cross-family pair appears just 5% of the time and contributes an estimate
of 1. Siblings always agree here. Does that explain why clipping seems harmless?

</details>

**Try it yourself · 7 minutes.** Move one false flag into the other family.
Predict which design now has lower variance. Does the clipped estimate stay unbiased?

```python
for q in (1/3, .8):
    print(audit([1, 0, 1, 0], q).round(5))
```

Could a different unbiased rule always give a nonnegative estimate? Try the four-row
contrast again, this time varying A and B with C and D fixed at zero. What must any
nonnegative unbiased rule return on agreements if it works on $0000$ and $1111$?

<details>
<summary>Help - how should I interpret this?</summary>

| $q$ | $E[M]$ | $V$ | $E[\widehat V]$ | Mean after clipping at zero |
|---:|---:|---:|---:|---:|
| $1/3$ | 0.5 | 0.08333 | 0.08333 | 0.08333 |
| 0.8 | 0.5 | 0.025 | 0.025 | 0.1 |

Now siblings disagree, so every sibling draw gives exactly the target $1/2$. Only AC
and BD miss it, each with probability 0.05 at $q=0.8$. Their squared errors give
$V=2(0.05)(1/2)^2=0.025$. Drawing siblings more often **helps** on this panel.

When siblings disagree the estimate is $1/(16\cdot0.4)-1/4=-0.09375$. The two
cross-family disagreements each give 1. So the mean is $0.8(-0.09375)+0.1=0.025$.
Clipping drops the negative term and quadruples the mean. The variance itself stays
positive. Taking a square root of an individual negative estimate makes no sense.

**Why every unbiased rule needs a negative value somewhere at $q=0.8$.** A nonnegative
rule with mean zero on each constant panel must give zero on every observed agreement.
In the four-row contrast only AB sees both bits vary. Its contribution is therefore
zero minus its two disagreement values, weighted by $q/2$, at most zero.

The actual variances for $0000,1000,0100,1100$ are $0,1/16,1/16,q/4$.
Each lone false flag gets picked half the time, giving estimates 0 and $1/2$.
The contrast is $q/4-1/8$, positive whenever $q>1/2$. That rules out **every** such
nonnegative rule. For $0<q\le1/2$ all pair probabilities are at most $1/4$.
Our formula then supplies a nonnegative answer on every draw.

</details>

**Back to W53 · 4 minutes.**
In [A68, Marks et al., §§4.1–4.2](https://arxiv.org/pdf/2503.10965v2#page=9),
four teams investigated a hidden objective. Teams 1–3 found it before receiving the
specific behavior to explain. Check [Team 4's account](https://arxiv.org/pdf/2503.10965v2#page=11).
What fraction of teams made the discovery before that hint? Can you use those outcomes
as four bits in this audit? Design a two-review follow-up that keeps blind discovery
separate from checking a proposed explanation.

<details>
<summary>Compare designs</summary>

Team 4 never discovered the model's knowledge of the fictional reward-model biases.
That gives three pre-hint successes in four teams studying **one model**. We can describe
all four records directly. Their access to weights, data and tools varied, so this fraction
alone cannot tell us what extra access caused. The units are teams, the outcome is
discovery and no random pair was drawn. Our target concerns confirmation on flagged models.

For a new toy study, give investigators equal call budgets. Freeze each predicted
effect, the scoring rule and four flagged model IDs before revealing any hints.
Keep a record of the claims made before the hint. Draw one of the six pairs
uniformly before opening the key. Run the fixed baseline and two separate switches on
each selected ID. Keep discovery claims unchanged and score confirmation separately.
Here $q=1/3$, so report $(a+b)/2$ for the false-flag fraction and $(a-b)^2/8$ for
its estimated sampling variance. A zero variance estimate still allows two false flags
among the unchecked models. The audit cannot measure misses among unflagged models
or variation from changing prompts, investigators or training runs.

</details>

**Go deeper.** Derive our coefficient from the formula for $v_2$ in
[UW–Madison Stat 709, lecture 19, theorem 3.15, pp. 2–5](https://pages.stat.wisc.edu/~shao/stat709/stat709-19.pdf#page=2).
The lecture estimates a total. Where does the extra factor $1/16$ for a mean come from?
Or use [CMU 18-859T, lecture 18, §2](https://www.cs.cmu.edu/~odonnell/toolkit13/lecture18.pdf#page=1).
Write a rule on two bits as $c+da+eb+fab$. Which coefficient does our contrast isolate?

<details>
<summary>Check the change of units and the four-row contrast</summary>

The estimated mean equals the estimated total divided by four. Squaring the scale factor
divides its variance by 16. In the lecture's notation set $\pi_i=\pi_j=1/2$ and
$\pi_{ij}=p_{ij}$. The square in $v_2$ becomes $4(a-b)^2$. After dividing by 16 we get
$(1/4-p_{ij})(a-b)^2/(4p_{ij})$, exactly the code's coefficient times the disagreement.

On $0,1$ bits the four-row contrast keeps only $f$. An estimate that sees A alone or C
alone can contain a constant and single-bit terms. No averaging of those terms can
produce the product $y_A y_C$ that appears in $(y_A-y_C)^2$. With the lecture's
signs $s=1-2a$ and $t=1-2b$, the coefficient of $st$ becomes $f/4$.

</details>
