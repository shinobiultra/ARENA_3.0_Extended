# W13 · Does the bottleneck remember a whole example?

You hand an autoencoder four vectors. Each has about ten active entries out of 160.
It has to reconstruct each vector from **two numbers**. It could learn to recognise
four particular mixtures, or it could reuse a few coordinates wherever they occur.
How would you tell the difference?

**Optional substitution.** Spend 25 minutes here in place of one W13 comparison.
You'll test A12's idea on a smaller toy, measure two kinds of alignment and check
a prediction about test loss. You'll need dot products and the idea of a train/test
split. Start a fresh Python session from the checkout root with the course environment
(NumPy and pytest). The reference run took about three minutes on one CPU thread.
No downloads.

## Which directions reach the bottleneck?

A two-row matrix $W$ reads an input $x$ into two numbers $h=Wx$. The same weights
write them back. A bias adjusts the result, and ReLU clips negative entries to zero.
We'll measure the squared distance between the input and its reconstruction, averaged
over examples.

$$
\hat x=\operatorname{ReLU}(W^\top h+b),\qquad
R(X)=\frac{1}{|X|}\sum_{x\in X}\|x-\hat x\|_2^2.
$$

Each coordinate is independently active with probability $1/16$. We draw active values
uniformly between 0 and 1, redraw empty vectors, and rescale each vector to unit length.
A model that always outputs zero scores **1**. What would change if we averaged over
coordinates too?

The rows of $W$ span a plane in input space. If you move an input perpendicular
to that plane, both readings stay put. So ask how much of a unit vector survives
projection onto the plane. We supply perpendicular unit rows $q_1,q_2$ spanning
it. In three dimensions, if the plane is the floor and a unit arrow points 0.8
upwards, its shadow has **squared** length $1-0.8^2=0.36$.

**Make a prediction first:** if we keep the plane fixed and search 512 fresh
vectors instead of four, what will happen to the longest shadow?

### Exercise - score each candidate

> ```yaml
> Difficulty: 🔴🔴⚪⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

Return one squared shadow length per unit row. Preserve all leading dimensions.
We'll pass in the 160 coordinate axes, the actual training vectors and groups
of control vectors. Set the thread limits before importing NumPy.

```python
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from research_track.labs import paper_a12
from research_track.labs.test_paper_a12 import check_alignment, check_peaks

def alignment(q, rows):
    """q [2, d], rows [..., candidates, d] -> scores [..., candidates]."""
    raise NotImplementedError

check_alignment(alignment)
```

<details>
<summary>Hint for the projection</summary>

Find each row's dot product with both supplied directions. Pythagoras tells you
how to combine them. Keep even a single candidate in a single group as shape
`(1, 1)`.

</details>

### Exercise - give chance the same number of tries

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵🔵
>
> You should spend up to 5 minutes on this exercise.
> ```

Give a fixed plane 64 fresh groups of $T$ examples each. Find the best score
**in each group**, then average those 64 records. For the axes use 64 randomly
rotated coordinate systems, each with all 160 axes. Your function returns the
observed record and its typical control. Subtracting the second from the first
gives **example excess** $E$ for training vectors and **axis excess** $A$ for
the original coordinate axes.

```python
def peaks(observed, controls):
    """observed [n], controls [groups, n] -> (observed peak, mean control peak)."""
    raise NotImplementedError

check_peaks(peaks)
```

<details>
<summary>Hint for the two maxima</summary>

Two control groups score [0.2, 0.4] and [0.8, 0.3]. Their records are 0.4 and 0.8.
The control is 0.6. Flattening first would give 0.8.

</details>

## Make your call, then run

For each of four seeds (3, 11, 29, 47) we start with 512 examples. The four-example
fit sees the first four, the eight-example fit sees those four and the next four,
and so on. Every fit for a seed restarts from the same $W$ with zero bias. Each
gets 50,000 full-batch AdamW updates. We score every final fit on the **same 8,192
new vectors**. The fresh groups used to score alignment are separate.

**Make a prediction first:** at 512 examples, will $A$ be higher and $E$ lower
than at four? Will test loss at 32 exceed the losses at **both** ends? Do you also
expect the mean test loss to fall from four to eight? Commit to the signs before
running. Start this cell, then work on the puzzle below while it trains.

```python
fits = []
for fit in paper_a12.study(alignment, peaks):
    fits.append(fit)
    if fit.size == 512:
        print("Finished seed", fit.seed, flush=True)

print("  T    train     test        A        E   unseen   frozen")
for t in paper_a12.SIZES:
    group = [r for r in fits if r.size == t]
    keys = ("train", "test", "axis_excess", "example_excess", "example_null", "fixed_null")
    values = [np.mean([getattr(r, k) for r in group]) for k in keys]
    print(f"{t:3d}", *(f"{v:8.4f}" for v in values))
```

**Unseen** uses fresh examples and the fitted plane. **Frozen** uses those same
fresh examples and the starting plane, without any learning. Both show average
records with no subtraction. Compare these columns down the table.

### Exercise - how likely is one lucky hit?

> ```yaml
> Difficulty: 🔴🔴🔴⚪⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 4 minutes on this exercise.
> ```

For a fixed plane, suppose a fresh example has a 1% chance of clearing some score.
What is the probability that **at least one** of $T$ independent examples clears it?
Calculate it for 4 and 512. Which column can you explain this way? Why would
applying that formula to the training examples be dangerous?

```python
def record_probability(t):
    raise NotImplementedError

np.testing.assert_allclose([record_probability(t) for t in (1, 2)], [0.01, 0.0199])
print(record_probability(4), record_probability(512))
```

<details>
<summary>Hint for the record probability</summary>

The record fails to clear the cutoff only when every draw misses.

</details>

## Inspect the fits

Spend the last six minutes on these checks. Keep your table and a two-sentence verdict.

1. For the geometry prediction, check the two changes **and** $E(4)>0$, $A(512)>0$.
   Do all four seeds tell the same story?
2. A hump at 32 and a fall–rise–fall are different claims. Check both
   $R(32)>\max(R(4), R(512))$ and $R(4)>R(8)<R(32)>R(512)$ on the means.
   Here $R(T)$ is test risk after training on $T$ examples. Count seeds that disagree.
   Keep the landmarks fixed.
3. **Break it.** Pretend the frozen column is a memory score. What conclusion
   would you reach about the untrained model?

```python
print("seed   A gain   E drop     E(4)   A(512)     R(4)     R(8)    R(32)   R(512)")
for seed in paper_a12.SEEDS:
    s = {r.size: r for r in fits if r.seed == seed}
    axis_gain = s[512].axis_excess - s[4].axis_excess
    example_drop = s[4].example_excess - s[512].example_excess
    checks = [axis_gain, example_drop, s[4].example_excess, s[512].axis_excess]
    risks = [s[t].test for t in (4, 8, 32, 512)]
    print(f"{seed:4d}", *(f"{v:8.4f}" for v in checks + risks))
```

**Try it yourself.** Change the puzzle's 1% to 0.1%. How large does a search
have to be before a single hit is more likely than a miss? No retraining needed.

<details>
<summary>Solution - the three functions</summary>

```python
def alignment(q, rows):
    coordinates = rows @ q.T
    return np.sum(coordinates ** 2, axis=-1)

def peaks(observed, controls):
    records = controls.max(axis=1)
    return float(observed.max()), float(records.mean())

def record_probability(t):
    return 1 - 0.99 ** t
```

An input row $v$ gives readings $v\cdot q_1$ and $v\cdot q_2$. Their squared sum
is the fraction of a unit vector's energy in the plane. Multiplying one row of
$W$ by 10 leaves the plane unchanged, but could multiply a squared reading by
100. That's why we use an orthonormal basis.

Why look at the **largest** axis score? Sum the squared shadow lengths of all
160 coordinate axes and you always get $\|q_1\|^2+\|q_2\|^2=2$. Their mean is
stuck at 0.0125 throughout training.

The probability of missing on every independent draw is $0.99^T$, so the chance
of at least one hit rises from **3.94% to 99.42%**. More generally, if $F$ is
the cumulative distribution of a fresh score for a fixed plane, then

$$
P(\max_i S_i\le s)=P(S_1\le s,\dots,S_T\le s)=F(s)^T.
$$

This is the maximum calculation in [Alex Tsun, Stanford CS109 course materials,
§5.10.1, p. 2](https://web.stanford.edu/class/archive/cs/cs109/cs109.1218/files/student_drive/5.10.pdf#page=2).
The event argument works even with ties. It explains the extra chances in the
frozen column. In the unseen column the fitted plane also changes with $T$.
Applying the formula to training examples would ignore how the plane was chosen.
And within a rotated basis the axes have to stay perpendicular. That's why we
simulate complete bases.

At 0.1%, solve $1-0.999^T>1/2$. Taking logs reverses the inequality when dividing
by the negative $\log(0.999)$. The first integer that works is **693**. At 692
and 693 the probabilities are 0.4996 and 0.5001.

</details>

<details>
<summary>Help - how should I interpret this?</summary>

Each row below averages four fits. At seed 3 and $T=4$ the best training example
scores 0.47214. The average record from 64 fresh four-example groups is 0.02388.
That gives $E=0.44826$. On the same plane the best coordinate scores 0.21916 and
the typical best rotated axis scores 0.06780, giving $A=0.15136$. Both can be
positive. A mixture can itself point partly along a coordinate axis.

```text
  T    train     test        A        E   unseen   frozen
  4   0.0011   1.0066   0.1592   0.4419   0.0272   0.0253
  8   0.0774   1.0748   0.1356   0.2121   0.0424   0.0321
 16   0.2688   4.5421   0.0727   0.0395   0.0481   0.0390
 32   0.5404  35.1573   0.0289  -0.0208   0.0554   0.0458
 64   0.7232  83.4479   0.0640  -0.0547   0.0765   0.0527
128   0.8635   0.9556   0.1746   0.1113   0.1133   0.0597
256   0.8878   0.9374   0.2622   0.1102   0.1696   0.0669
512   0.9037   0.9332   0.2780   0.0928   0.2010   0.0733

seed   A gain   E drop     E(4)   A(512)     R(4)     R(8)    R(32)   R(512)
   3   0.1291   0.4022   0.4483   0.2805   0.9907   1.2481  65.5793   0.9324
  11  -0.0460   0.3457   0.4542   0.2730   1.0094   1.0113  11.2847   0.9343
  29   0.1945   0.3241   0.4531   0.2847   0.9887   1.0235  33.8442   0.9326
  47   0.1976   0.3246   0.4122   0.2738   1.0375   1.0162  29.9212   0.9334
```

**Example advantage falls.** With four examples, training loss is tiny, but test
reconstruction is about as bad as always writing zero. The plane lines up with a
training example much better than it does with a typical winner from a group of
four fresh examples. That advantage shrinks by 0.3491 on average, in the same
direction for all four seeds. At 512 the advantage is still positive.

**Axis advantage rises on average.** The average gain is 0.1188. Seed 11 goes
the other way, from 0.3190 to 0.2730. If you'd only run that seed you'd have told
a different story. Both changes describe endpoints. In between, the example
advantage even goes negative. A typical fresh group then has a better best match
than the training group. It doesn't follow that the model forgot every example.

**There's a hump.** Test loss at 32 exceeds both endpoint losses in every seed,
ranging from 11.28 to 65.58. But the first move on the mean curve is **up**
from 1.0066 to 1.0748. Only seed 47 passes all three steps of our fall–rise–fall
check. A claim of double descent on those four mean values fails.

**How can loss be 83?** Unit length constrains the target. Nothing clips the
output above 1. With $x=(1,0)$, $W=\operatorname{diag}(3,1)$ and zero bias, the
reconstruction is $(9,0)$ and loss is 64. The plane is unchanged from the identity
encoder. This shows how large loss is possible, while leaving its cause in the
fitted models open. Averaging over coordinates would divide every risk by 160,
even the zero baseline, which would become 0.00625.

**The wrong turn.** The frozen plane's record grows from 0.0253 to 0.0733.
Calling that improvement memorization would credit an untrained plane with
learning from examples it never saw. Taking a maximum over **more candidates**
gave it more tries.

</details>

<details>
<summary>How close is this to A12? Check the original measurement and rerun the comparison</summary>

[Henighan et al., *Superposition, Memorization, and Double Descent*](https://transformer-circuits.pub/2023/toy-double-descent/index.html)
ask how much a hidden direction is shared. In “How Do Models Change with Dataset
Size?” they consider either the embedded axes or the embedded training examples.
For a nonzero vector $h_i$ in one such list, the paper's fractional dimension is

$$
D_i=\frac{\|h_i\|^4}{\sum_j(h_i^\top h_j)^2}.
$$

Place four vectors at the corners of a square centred on the origin. Each
has one equal-length opposite and two perpendicular neighbours. Only the vector
itself and its opposite contribute to its denominator, giving $1/2$ each.
Check both lists on the fits you already ran. We give zero vectors zero.

```python
for t in (4, 512):
    group = [r for r in fits if r.size == t]
    print(t, round(float(np.mean([r.d_axis for r in group])), 4),
          round(float(np.mean([r.d_example for r in group])), 4))
```

The mean of the largest axis dimensions rises from 0.2164 to 0.3484 and the
mean of the largest example dimensions falls from 0.4804 to 0.0502. Adding
vectors changes the denominator, even with a fixed model. That's one reason
to read these numbers alongside the matched controls. Our squared projections
ask a separate question about alignment in input space.

**What stayed fixed.** For each seed, TRAIN uses prefixes of 4, 8, 16, 32, 64,
128, 256 and 512 rows. Reset the Xavier-uniform matrix, zero bias and optimiser
state each time. Use float64 and 50,000 full-batch AdamW updates, with 2,500
steps of linear warmup to 0.001 then cosine decay to zero. Decay both parameter
types by AdamW's 0.01 setting. This matches the update budget while larger
fits process more examples. DEV supplies only the 64 groups of fresh examples
and 64 rotated bases. TEST uses the common 8,192-row panel for final scoring.
We kept all 32 fits, with no tuning, best-seed selection or exact TRAIN/TEST
overlaps. A missing, nonfinite or rank-deficient fit would leave the comparison
incomplete. The four seeds capture variation in data and initialisation
conditional on one test panel.

**What changed.** We kept the two hidden units and shrank 10,000 coordinates to
160. To keep ten expected active coordinates we also increased their frequency.
Before rejecting empty rows, two examples now share $160(1/16)^2=0.625$ active
coordinates on average, compared with $10{,}000(0.001)^2=0.01$. This changes
how readily a mixture can be separated from its components. These observations
support a change in geometry in this toy. To test whether the model stored
one particular example, try a matched refit that replaces just that example.

**Terminal route.** For the full table of means using the worked functions,
run this from the checkout root. Add `--jsonl` for one row per fit.
The `axis_excess` and `example_excess` columns in the table are $A$ and $E$.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.paper_a12
```

</details>
