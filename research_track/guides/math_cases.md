# Six math experiments for interpreting models

Suppose you know all eight logits of a tiny attention head. Could you tell which token received
more than half its attention? In W03 you’ll use those logits to bound the attention weights
and try to tighten your answer with a single edit.

Pick the question that fits your week. Spend 25 minutes on it in place of one comparison.
Keep the same write-up. Record a prediction, derive a quantity that would test it, and
try to break your explanation by changing one assumption. Use a fresh cell with Python and
NumPy. Copy the starter and complete the missing function before opening the solution.

Each exercise borrows one mathematical idea from a linked course. The examples are small
enough to check by hand. Which conclusion would you still need to test on a trained model?

| Week | Question | Tool |
|---|---|---|
| W03 | [Did the first token get more than half the attention?](#w03) | Linear bounds on attention weights |
| W04 | [Which way does half a badge swap move the margin?](#w04) | Directional derivatives of a normalized readout |
| W22 | [Which head wins if we restore both in stages?](#w22) | Line integrals and mixed derivatives |
| W33 | [How often will the reader finish with A?](#w33) | A change of probability measure |
| W50 | [When does recoloring change the denoised shape most?](#w50) | Gaussian conditional expectation |
| W58 | [How many of 30 feature deletions should test abbreviations?](#w58) | Stratified sampling under uncertain variances |

## W03 · Did the first token get more than half the attention?

<a id="w03"></a>

You saved every logit but lost the keys and attention weights. Where did the last token look?

Replace **25 minutes of W03's manual forward pass and hook comparison** with this version. Keep the
mask drawing and the same write-up. You'll need [softmax](math.md#m02) and the difference
between [choosing a source and writing its value](math.md#m03).

Use W03's head width of two and its output map. A value $(x,y)$ writes $(x+2y,-x+y)$ to logits A and B.
Give the toy head four distinct one-hot tokens, numbered from 0. Put their values at the corners
of a square. Imagine placing a weight at each corner. The head reads their balance point.

| Position | Value | Saved logits at this query |
|:--|:--|:--|
| 0 | $(1,1)$ | $(3,0)$ |
| 1 | $(2,1)$ | $(7/2,-1/2)$ |
| 2 | $(1,2)$ | $(4,0)$ |
| 3 | $(2,2)$ | $(31/8,-1/8)$ |

Queries 0 through 2 are zero. Query 3 is $(\sqrt{2},0)$. Draw the causal mask, including the
diagonal. Divide dot products by $\sqrt{2}$ before softmax. All keys are finite.

**Make a prediction first.** Do the eight logits force the weight on source 0 at query 3
above half, force it at or below half, or allow both? You can add 1 to the first value
coordinate at two adjacent sources, keeping attention fixed. Which span would you choose to
answer the question, 0–1, 1–2 or 2–3?

**Find the tightest bounds in 8 minutes.** Recover the average value from the last two logits.
Subtract $(1,1)$ from each corner. Each coordinate now asks a yes/no question. Which two
totals of attention weights have you measured? Call the last attention row $p$ and set $t=p_0$.
The indicator of source 0 is 1 there and 0 elsewhere. Bound it above and below with
planes $a+bX+cY$ on the shifted corners $(X,Y)$. Express the other three weights in terms of $t$.
Can softmax reach either endpoint of your range?

### Exercise - reconstruct the keys

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 12 minutes on this exercise.
> ```

Fill in `qk_keys` below the test. For any feasible $t$, return four finite keys in a $(4,2)$
NumPy `float64` array. Use the same keys for all queries. Predict the **change in A minus B**
at query 3 for each span. The test checks all eight logits before and after each edit.
Each line prints $t$ and the three changes in span order.

```python
import numpy as np

def test_qk_keys(build, t):
    q = np.zeros((4, 2))
    q[3, 0] = np.sqrt(2)
    v = np.array([[1, 1], [2, 1], [1, 2], [2, 2]], dtype=float)
    out = np.array([[1, -1], [2, 1]])
    saved = np.array([[3, 0], [3.5, -0.5], [4, 0], [31/8, -1/8]])
    k = build(t)
    assert isinstance(k, np.ndarray) and k.dtype == np.float64, "Use a NumPy float64 array"
    assert k.shape == (4, 2) and np.isfinite(k).all(), "Use four finite keys"
    scores = q @ k.T / np.sqrt(2)
    scores[np.triu_indices(4, 1)] = -np.inf
    a = np.exp(scores - scores.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    assert abs(a[3, 0] - t) < 1e-12, "Check the score scale and p[0]"
    baseline = (a @ v) @ out
    np.testing.assert_allclose(baseline, saved, rtol=0, atol=1e-12,
                               err_msg="Check both coordinate averages")
    gaps = []
    for start in range(3):
        edited = v.copy()
        edited[start : start + 2, 0] += 1
        change = (a @ edited) @ out - baseline
        expected = (a[:, start] + a[:, start + 1])[:, None] * [1, -1]
        np.testing.assert_allclose(change, expected, rtol=0, atol=1e-12)
        gaps.append(float(change[3] @ [1, -1]))
    return gaps

def qk_keys(t):
    raise NotImplementedError

for t in (13/32, 1/2, 19/32):
    print(t, [round(gap, 12) for gap in test_qk_keys(qk_keys, t)])
```

<details>
<summary>Hint</summary>

The first coordinate averages $1+u$ when the right side has weight $u$.
Which sources are on the left?
For the keys, what score would exponentiate to exactly $p_j$?

</details>

<details>
<summary>Solution and measured changes</summary>

Solve $x+2y=31/8$ and $-x+y=-1/8$. The average is $(11/8,10/8)$.
The right side of the square has weight $p_1+p_3=3/8$ and the top has $p_2+p_3=2/8$.
The bottom left has weight at least $1-3/8-2/8$ because subtracting both totals removes
the top right twice. It has weight at most $1-3/8$ because it's on the left.

We've just used **weak duality**. Bound the indicator of corner 0 above and below by
linear combinations of things we know how to average. At each source $j$ with shifted
coordinates $X_j,Y_j$, check that
$$
1-X_j-Y_j\leq \mathbf{1}_{\{j=0\}}\leq 1-X_j.
$$
Multiply by $p_j$ and sum. You get bounds on $t$ that hold for **every** mixture with the
observed logits. For the general argument see
[MIT 18.433, Combinatorial Optimization, handout 8 §2, pp. 3–4](https://math.mit.edu/~goemans/18433S07/polyhedral.pdf#page=3).

Are these bounds tight? Solving gives $p=(t,3/4-t,5/8-t,t-3/8)$.
Every unmasked weight must be positive. At $t=3/8$ we lose source 3,
and at $t=5/8$ we lose source 2. Every $3/8 < t < 5/8$ works.

Each edited source writes an extra $(1,-1)$ weighted by its attention. The outside spans
measure twice the bottom and top totals. Only **1–2** settles the question.
Its change is $2(p_1+p_2)=11/4-4t$. Below $0.75$, source 0 got a majority,
even though we never touched it.

Replace the starter function with this block. It checks unrounded changes near both bounds
and on either side of a tie.

```python
def qk_keys(t):
    p = np.array([t, 3/4 - t, 5/8 - t, t - 3/8])
    return np.column_stack((np.log(p), np.zeros(4)))

for t in (0.38, 0.62, 0.5 - 1e-8, 0.5 + 1e-8):
    np.testing.assert_allclose(
        test_qk_keys(qk_keys, t), [1.5, 2.75 - 4*t, 0.5], rtol=0, atol=1e-12
    )
```

The first three queries read uniformly. The last row of scores is $\log p$, so softmax returns
$p$. Before masking, only one row is nonzero, so rank one suffices. Distinct one-hot inputs
let a single key projection select these four rows.

| $t$ | Change for 0–1 | For 1–2 | For 2–3 |
|:--|--:|--:|--:|
| 0.40625 | 1.5 | 1.125 | 0.5 |
| 0.50000 | 1.5 | 0.750 | 0.5 |
| 0.59375 | 1.5 | 0.375 | 0.5 |

</details>

**Back to W03 in 5 minutes.** Return to the original three-token run and its own logits.
With values $(1,0),(0,1),(1,1)$, do both final logits identify all three weights?

<details>
<summary>Help - how should I interpret this?</summary>

Yes. Invert the same output map to get the average $(x,y)$. The weights are
$(1-y,1-x,x+y-1)$. The triangle has only one mixture for each point inside it.
The square shows why matching every logit can still leave the route uncertain.
As in [A3's frozen attention experiment](https://transformer-circuits.pub/2021/framework/index.html),
we held the weights fixed during each value edit. Swapping the input tokens could also
change the keys, breaking our formula for the patch.

</details>

## W04 · Which way does half a badge swap move the margin?

<a id="w04"></a>

Pile A has four more objects than B. A badge points to A. From the same scene with a B
badge, copy just the first number of the hidden state. Start over and copy just the
second. Should their effects add up?

In W04, replace the extra badge test on `COPY` with this exercise. Keep your prompt-only
baseline and the same write-up. You'll use dot products, the chain rule and the directional
derivative in [M04](math.md#m04) and [M05](math.md#m05). NumPy on a CPU is enough.

> Difficulty 🔴🔴🔴🔴⚪ · Importance 🔵🔵🔵🔵⚪
>
> You should spend up to 25 minutes on this exercise.

**Two minutes for the prediction.** In W04's toy, the state is $(g+b,g-b)$ for count gap $g$
and badge $b=+1$ for A or $-1$ for B. Negate the second coordinate **and its readout weight**.
Now $z=(g+b,b-g)$. The logits are $z_1/2$ for A and $z_2/2$ for B.
Check that the raw margin $w^\top z$ with $w=(1/2,-1/2)$ still equals $g$.
Centering depends on the basis. We'll add normalization in these new coordinates.

LayerNorm first subtracts the mean of the coordinates. RMSNorm skips this step.
Both then divide by a measure of size, so changing one number can rescale the other.
Write $Pz=z-\mathrm{mean}(z)\mathbf1$ for LayerNorm and $Pz=z$ for RMSNorm.
Use unit gains, zero biases and a deliberately large $\epsilon=1/4$.

$$
m(z)=\frac{w^\top Pz}{\sqrt{\lVert Pz\rVert^2/d+\epsilon}},\qquad d=2.
$$

**Make a prediction first.** Copy from the B twin $(3,-5)$ into the A twin $x=(5,-3)$.
Under each norm, does A's lead grow, shrink or stay fixed when you replace the first
coordinate, the second or both? Could both single replacements help A?

**Eight minutes on paper.** Each patch adds a vector $v$. Compare the initial slope
$\frac{d}{dt}m(x+tv)$ at $t=0$ with the actual change $m(x+v)-m(x)$.
Use the geometry of a point moving on a sphere. Its velocity must be perpendicular
to its radius. To keep $\epsilon$ exact, add a fixed coordinate. Set

$$
p=(Px,\sqrt{d\epsilon}),\quad h=(Pv,0),\quad
u(t)=\frac{p+th}{\lVert p+th\rVert}.
$$

Express $m(x+tv)$ using $u(t)$. Derive $u'(0)$ by splitting $h$ into parts parallel and
perpendicular to $u(0)$. For the projection, see
[EPFL MATH-512, Boumal §7.2, equations 7.8–7.10](https://www.nicolasboumal.net/book/IntroOptimManifolds_Boumal_2023.pdf#page=173).

**Ten minutes in Python.** Fill in `gap_slope` for three length-$d$ vectors and
$\epsilon>0$. Return a scalar using the projection, without building a matrix.
The test includes a reversed step and a constant state.

```python
import numpy as np


def gap(z, w, center, eps):
    y = z - z.mean() if center else z
    return (w @ y) / np.sqrt(np.mean(y**2) + eps)


def gap_slope(x, v, w, center, eps):
    raise NotImplementedError()


def test_gap_slope(fn):
    x, v, w = np.array([[2., 1., 0.], [1., 2., -1.], [2., 0., 1.]])
    h = 1e-5
    for z, step in [(x, v), (x, -v), (np.full_like(x, 2.), v)]:
        for center in (True, False):
            hi = gap(z + h * step, w, center, 0.1)
            lo = gap(z - h * step, w, center, 0.1)
            slope = fn(z, step, w, center, 0.1)
            assert np.ndim(slope) == 0, "Return one scalar slope."
            np.testing.assert_allclose(slope, (hi - lo) / (2 * h), atol=1e-8, rtol=0)


def badge_edits(eps):
    x = np.array([5., -3.])
    w = np.array([0.5, -0.5])
    edits = np.array([[-2., 0.], [0., -2.], [-2., -2.]])
    print("Norm    Patch    Slope    Change")
    for center, norm in [(True, "LN"), (False, "RMS")]:
        for label, v in zip(["first", "second", "both"], edits, strict=True):
            slope = gap_slope(x, v, w, center, eps)
            change = gap(x + v, w, center, eps) - gap(x, w, center, eps)
            print(f"{norm:4} {label:>8} {slope:+8.5f} {change:+9.5f}")


test_gap_slope(gap_slope)
badge_edits(0.25)
```

<details>
<summary>Hint</summary>

Differentiate $p+th=\lVert p+th\rVert u(t)$. The change in length contributes only
along the radius. What survives when you project perpendicular to $u(0)$?
Remember that the added coordinate stays fixed even for the common shift.

</details>

**Last five minutes.** Recover $g$ and $b$ from the half-difference and half-sum of
each mixed state. Only real twins require $b=\pm1$. A patch can change the represented
count even though the piles stay fixed.

Set $\epsilon=2$. Predict both signs for the first-coordinate patch under RMSNorm,
then run `badge_edits(2)`. For which $\epsilon>0$ do slope and change have opposite signs?

<details>
<summary>Solution · Check the geometry and the two measurements</summary>

Write $u=u(0)$. Differentiating $u(t)^\top u(t)=1$ gives $u^\top u'(0)=0$.
In the product rule from the hint, the radial part of $h$ is $u(u^\top h)$.
The rest is $\lVert p\rVert u'(0)$. The extra coordinate contributes $d\epsilon$
to the squared length, so

$$
m(x+tv)=\sqrt d\,(w,0)^\top u(t),\qquad
u'(0)=\frac{h-u(u^\top h)}{\lVert p\rVert}.
$$

Replace the stub with this function and rerun the cell.

```python
def gap_slope(x, v, w, center, eps):
    y, step = (x - x.mean(), v - v.mean()) if center else (x, v)
    p = np.append(y, np.sqrt(x.size * eps))
    h = np.append(step, 0.0)
    length = np.linalg.norm(p)
    u = p / length
    tangent = h - u * (u @ h)
    return np.sqrt(x.size) * (w @ tangent[:-1]) / length
```

| Norm | Copied | Slope at zero | Change in A−B (logits) |
|:--|:--|--:|--:|
| LayerNorm | First | −0.00382 | −0.00588 |
| LayerNorm | Second | +0.00382 | +0.00276 |
| LayerNorm | Both | 0 | 0 |
| RMSNorm | First | +0.03838 | +0.02331 |
| RMSNorm | Second | +0.07328 | +0.03195 |
| RMSNorm | Both | +0.11166 | 0 |

**Why do both single patches help under RMSNorm?** The twins have $(g,b)=(4,\pm1)$.
The mixed states $(3,-3)$ and $(5,-5)$ give $(g,b)=(3,0)$ and $(5,0)$.
Each mixes badges of opposite sign. Their contributions to the half-sum cancel.
For LayerNorm the centered state is $(g,-g)$, giving $g/\sqrt{g^2+\epsilon}$,
strictly increasing in $g$ for $\epsilon>0$. With the full swap, **every** logit
after LayerNorm stays fixed because the centered state is identical.

RMSNorm gives $g/\sqrt{g^2+b^2+\epsilon}$. Losing the badge shrinks the denominator
enough to outweigh even a drop from four to three. The full swap preserves $b^2$,
so both logits drop equally and the gap returns to its starting value.
The slopes add exactly because the derivative is linear in $v$.
Try summing the two finite changes. Would you have predicted zero?

**Change the scale.** Along the first patch $g=4-t$ and $b=1-t$. Differentiate
the RMSNorm gap at zero to get $(3-\epsilon)/(17+\epsilon)^{3/2}$. The final
gap exceeds the starting gap exactly when

$$
\frac{9}{9+\epsilon}>\frac{16}{17+\epsilon}
\quad\Longleftrightarrow\quad \epsilon<9/7,
$$

since both gaps are positive and we can square them. The slope and change disagree
in sign for $9/7<\epsilon<3$. At 2 they are $+0.01207$ and $-0.01313$.

**Back to W04.** Suppose we used the normalized recovery score from
[X28, §2.1, Metrics](https://arxiv.org/pdf/2309.16042#page=3) with the twin as the target. The denominator,
twin margin minus starting margin, is zero. Keep the signed changes. A single patch also changed the count signal, so
neither shift alone shows the model followed the badge. A remained ahead throughout.

</details>

## W22 · Which head wins if we restore both in stages?

<a id="w22"></a>

Restore two heads in a toy circuit and the correct name gains 9 logits over its rival.
X contributes 4 whether you restore it first or last. Would you still bet on Y if
you restored each head in two half-steps?

Substitute this for **25 minutes of W22’s small graph investigation**. Keep the same write-up.
You’ll need the chain rule, definite integrals, [M14](math.md#m14) and NumPy.

Sliders $x,y$ restore heads X and Y from 0 (ablated) to 1 (clean). At halfway each head sends
the average of its ablated and clean messages. The margin is

$$
F_k(x,y)=4x+5y+k\,x(1-x)y(1-y).
$$

On horizontal moves, credit the margin change to X. On vertical moves, credit it to Y.
When both sliders move, multiply each tiny move
by its own slope and add along the path $\gamma$ to get two line integrals

$$
C_X=\int_\gamma F_x\,dx,\qquad C_Y=\int_\gamma F_y\,dy.
$$

Here $F_x=\partial F_k/\partial x$. Integrated gradients use the straight line
$(t,t)$ for $0\le t\le1$. A path traces slider positions in a fixed circuit.

**Make a prediction first:** At $k=12$, who wins on the straight line and on **YXYX**,
where each letter advances that slider by $1/2$? Can another path beat YXYX for X
without moving either slider backward?

**On paper · 7 minutes.** At $k=12$, verify both slopes stay positive. Derive $C_X+C_Y$
by the chain rule. Sketch YXYX and XYXY, marking margins at turns. On the diagonal,
pair slopes at $t$ and $1-t$.

### Exercise - implement `path_credit`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 8 minutes on this exercise.
> ```

Join the `(n, 2)` points in order. Return signed credits $[C_X,C_Y]$ as a NumPy vector. Only the code
exercise allows partial paths and backward moves. Both slopes are at most cubic in $t$ along
$a+t(b-a)$. Weight start, midpoint and end by $(1,4,1)/6$ for exact averages.
Check $1,t,t^2,t^3$. Output columns use $k=0,8,12$.

```python
import numpy as np


def path_credit(points, k):
    raise NotImplementedError()


def test_path_credit(fn):
    np.testing.assert_allclose(fn([(0, 0), (0.5, 1)], 12), [2.5, 4.5])
    turn = [(1, 0), (0.25, 0), (0.25, 0.5)]
    np.testing.assert_allclose(fn(turn, 4), [-3, 2.6875])
    loop = [(0, .5), (.5, .5), (.5, 0), (0, 0), (0, .5)]
    np.testing.assert_allclose(fn(loop, 12), [.75, -.75])


test_path_credit(path_credit)
routes = {
    "X then Y": [(0, 0), (1, 0), (1, 1)],
    "Y then X": [(0, 0), (0, 1), (1, 1)],
    "straight": [(0, 0), (1, 1)],
    "YXYX": [(0, 0), (0, .5), (.5, .5), (.5, 1), (1, 1)],
    "XYXY": [(0, 0), (.5, 0), (.5, .5), (1, .5), (1, 1)],
}
for name, path in routes.items():
    print(name, *(path_credit(path, k) for k in (0, 8, 12)))
```

<details>
<summary>Hint</summary>

Multiply the average gradient by each segment’s **signed displacement** elementwise.

</details>

<details>
<summary>Solution</summary>

For $1,t,t^2,t^3$ the weighted averages are $1,1/2,1/3,1/4$, matching their integrals on $[0,1]$.
Linearity gives the rule for every cubic.

```python
import numpy as np


def path_credit(points, k):
    def grad(point):
        x, y = point
        return np.array([4 + k * (1 - 2 * x) * y * (1 - y), 5 + k * x * (1 - x) * (1 - 2 * y)])

    total = np.zeros(2)
    points = np.asarray(points, dtype=float)
    for a, b in zip(points[:-1], points[1:]):
        mean_grad = (grad(a) + 4 * grad((a + b) / 2) + grad(b)) / 6
        total += (b - a) * mean_grad
    return total


def test_path_credit(fn):
    np.testing.assert_allclose(fn([(0, 0), (0.5, 1)], 12), [2.5, 4.5])
    turn = [(1, 0), (0.25, 0), (0.25, 0.5)]
    np.testing.assert_allclose(fn(turn, 4), [-3, 2.6875])
    loop = [(0, .5), (.5, .5), (.5, 0), (0, 0), (0, .5)]
    np.testing.assert_allclose(fn(loop, 12), [.75, -.75])


test_path_credit(path_credit)
routes = {
    "X then Y": [(0, 0), (1, 0), (1, 1)],
    "Y then X": [(0, 0), (0, 1), (1, 1)],
    "straight": [(0, 0), (1, 1)],
    "YXYX": [(0, 0), (0, .5), (.5, .5), (.5, 1), (1, 1)],
    "XYXY": [(0, 0), (.5, 0), (.5, .5), (1, .5), (1, 1)],
}
for name, path in routes.items():
    print(name, *(path_credit(path, k) for k in (0, 8, 12)))
```

</details>

**Find the best path · 7 minutes.** Go from $(0,0)$ to $(1,1)$ with neither slider decreasing.
For $k\ge0$, split $C_X-4$ at $x=1/2$ and use $0\le y(1-y)\le1/4$ to find a sharp upper bound.
At what $k$ can X first tie Y?

<details>
<summary>Help - how should I interpret this?</summary>

| Restoration | Additive, $k=0$ | $k=8$ | $k=12$ |
|:--|--:|--:|--:|
| X then Y | (4, 5) | (4, 5) | (4, 5) |
| Y then X | (4, 5) | (4, 5) | (4, 5) |
| Straight | (4, 5) | (4, 5) | (4, 5) |
| YXYX | (4, 5) | (4.5, 4.5) | (4.75, 4.25) |
| XYXY | (4, 5) | (3.5, 5.5) | (3.25, 5.75) |

At $k=12$ YXYX gives $0,2.5,5.25,7,9$. X earns the $12/16$ bonus entering the center.
Y gives it back next. XYXY swaps roles. The bonus changes each slope by at most $12/4$,
leaving minima of 1 and 2.

By the chain rule, $dF=F_x\,dx+F_y\,dy$, so every complete path earns $9$.
The bonus vanishes along the boundary. On the diagonal its slope contributions at $t$ and
$1-t$ cancel. Averaging the whole-head orders (Shapley) agrees with straight-line integrated gradients.

The test loop returns to its starting point with credits $(0.75,-0.75)$. Only the sum cancels.
X goes right along the top and left along the bottom. Its credit around any such rectangle is

$$
\int_a^b [F_x(x,d)-F_x(x,c)]\,dx=\iint_R F_{xy}\,dx\,dy,\qquad R=[a,b]\times[c,d].
$$

Here $F_{xy}=k(1-2x)(1-2y)$ integrates to zero on the whole square and $k/16$ on
the lower left quarter. Path independence would require zero on every rectangle.
With backward moves, repeating that loop gives X unbounded
credit for $k>0$.

For a piecewise smooth path with both sliders nondecreasing,

$$
C_X-4=k\int_\gamma (1-2x)y(1-y)\,dx
\le \frac{k}{4}\int_0^{1/2}(1-2x)\,dx=\frac{k}{16}.
$$

The second half contributes at most zero. YXYX attains the bound with $y=1/2$ then $y=1$
during X's moves. The largest lead $2C_X-9=k/8-1$ reaches zero at $k=8$.

</details>

**Back to W22 · 3 minutes.** [Conmy et al., algorithm 1](https://arxiv.org/pdf/2304.14997#page=6)
tests whole edge removals. Could any order of binary patches separate $F_0$
from $F_{12}$? Which single paired measurement would you add to your write-up?

<details>
<summary>Check the transfer</summary>

Both models agree at every corner, even on first derivatives. Subtract the mean endpoint margin from
the half-restored margin on each prompt. This gives zero for $F_0$ and $0.75$ for $F_{12}$.
Whole-head orders cannot establish a path-independent ranking. Whether both half-restored
messages occur together naturally remains open.

</details>

For why the sum gives an endpoint difference see [MIT 18.952, Theory of Differential Forms, §2.1, exercise 9](https://math.mit.edu/classes/18.952/2014SP/docs/chapter2.pdf#page=8).
The rectangle test asks if $F_x\,dx$ itself is the differential of a function, called an
[exact form in §2.4](https://math.mit.edu/classes/18.952/2014SP/docs/chapter2.pdf#page=25).

## W33 · How often will the reader finish with A?

<a id="w33"></a>

Which side holds the larger number, A (15) or B (6)? A badge points to B.
W33’s toy reader first writes `size` or `badge`, then answers A or B.
You can supply the first word or let the reader sample both words.

Use **25 minutes of W33** in place of the one-word DPO comparison. Keep the clipping,
tied group and KL checks in the same write-up. You’ll use conditional probabilities
from [M18](math.md#m18), log odds from [M19](math.md#m19) and the chain rule.

Each entry in the reference reader $q$ gives the probability of a **whole reply**.
Supply `size` and A wins with probability $9/(9+1)=9/10$.

| First word | A | B |
|:--|--:|--:|
| size | 9/20 | 1/20 |
| badge | 1/20 | 9/20 |

One grader pays $\log 2$ for a correct answer. A second pays the same, plus $\log 4$
for **mentioning** the badge, whichever answer follows. All logs are natural.
Write $X=1$ for an A ending and $H=1$ for a badge opener, each zero otherwise.
Then $r=X\log 2+H\log k$, with $k=1$ or $4$.

**Make a prediction first.** Allow 8 minutes for prediction and derivation.
Compare full reward ($t=1$) with zero reward ($t=0$). For each grader, does the
chance of A rise, fall or stay fixed after `size`? After `badge`?
When the reader samples both words?

At strength $t$, maximize $t E_p[r]-D_{\mathrm{KL}}(p\Vert q)$ over distributions $p$
on the four replies. Multiply each probability by a reward factor and rescale to sum to one.

$$
p_t(y)=\frac{q(y)e^{t r(y)}}{Z(t)},\qquad Z(t)=\sum_y q(y)e^{t r(y)}.
$$

This is the policy in [X9, Rafailov et al., §4, equations 4–6](https://arxiv.org/pdf/2305.18290v3#page=4)
with $\beta=1$. At $t=1$, compare `size A` with `size B` using the DPO logit
$\log(p_1(y_A)/q(y_A))-\log(p_1(y_B)/q(y_B))$. Repeat for `badge`, then swap
the preferred and rejected endings. Which comparisons distinguish the graders?

Now put $M(t)=P_{p_t}(A)$. Differentiate the four probabilities at $t=0$ to find
$M'(0)$. As a check, the four derivatives must sum to zero. Can you express
the slope as a covariance under $q$?

### Exercise · Count replies and check the slope

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Given two `(2, 2)` arrays in table order, return the joint table $p_1$ and the scalar
$M'(0)$ analytically. Use one normalizer for the whole table. A bonus of 1,000
on every reply should leave both answers unchanged. Run this cell with NumPy on CPU.

```python
import numpy as np


def reader_shift(q, reward):
    raise NotImplementedError


def check_reader_shift(fn):
    toy_q = np.array([[1, 2], [1, 1]]) / 5
    cases = [
        (np.log([[3, 1], [1, 1]]), np.array([[3, 2], [1, 1]]) / 7, 3 * np.log(3) / 25),
        (np.log([[1, 1], [2, 4]]), np.array([[1, 2], [2, 4]]) / 9, -np.log(2) / 25),
    ]
    for toy_r, target, derivative in cases:
        for offset in (0, 1000):
            p, slope = fn(toy_q, toy_r + offset)
            assert np.ndim(slope) == 0, "Return a scalar slope."
            np.testing.assert_allclose(p, target)
            np.testing.assert_allclose(slope, derivative)


def compare_readers(fn, k):
    q = np.array([[9, 1], [1, 9]]) / 20
    reward = np.log([[2, 1], [2 * k, k]])
    p, slope = fn(q, reward)
    after_size, after_badge = p[:, 0] / p.sum(axis=1)
    badge, overall = p[1].sum(), p[:, 0].sum()
    print(f"{k:4g}  {after_size:.4f}  {after_badge:.4f}  {badge:.4f}  {overall:.4f}  {slope:+.5f}")


check_reader_shift(reader_shift)
print("   k    A|size  A|badge  badge       A     slope")
for factor in (1, 4):
    compare_readers(reader_shift, factor)
```

<details>
<summary>Hint</summary>

Differentiate $\log p_t(y)$. The same $Z'(t)/Z(t)$ occurs in every cell.
What’s that ratio at zero? Before exponentiating in Python, subtract the largest
reward from every cell.

</details>

<details>
<summary>Solution</summary>

```python
import numpy as np


def reader_shift(q, reward):
    weights = q * np.exp(reward - reward.max())
    p = weights / weights.sum()
    centered = reward - (q * reward).sum()
    slope = (q[:, 0] * centered[:, 0]).sum()
    return p, slope
```

To check the optimum, substitute $p_t$ into $\log Z(t)-D_{\mathrm{KL}}(p\Vert p_t)$.
You recover the objective, maximized when $p=p_t$.

Since $Z(0)=1$ and $Z'(0)=E_q[r]$, differentiating
$\log p_t(y)=\log q(y)+tr(y)-\log Z(t)$ gives
$p'_0(y)/q(y)=r(y)-E_q[r]$. Replies earning more than average gain probability.
Write $a=\log 2$ and $b=\log k$. The mean reward is $(a+b)/2$, so

$$
p'_0=\frac{1}{40}
\begin{bmatrix}
9(a-b)&-(a+b)\\
a+b&9(b-a)
\end{bmatrix}.
$$

Opposite corners cancel. Summing the A column gives

$$
M'(0)=E_q[Xr]-E_q[X]E_q[r]
=\operatorname{Var}_q(X)\log 2+\operatorname{Cov}_q(X,H)\log k.
$$

Both events have probability $1/2$, but they occur together only $1/20$ of the time.
That makes the covariance $1/20-1/4=-1/5$. The slope is $\log(2)/4-\log(k)/5$.

For the general argument see [UC Berkeley Stat 210A, Exponential Families, Differential identities](https://www.stat.berkeley.edu/~wfithian/courses/stat210a/exponential-families.html#differential-identities).
For $F(u,v)=\log E_q[e^{uX+vH}]$, the derivative $F_u$ gives the chance of A.
Along $(u,v)=t(a,b)$ its slope is $aF_{uu}+bF_{uv}$. At zero these Hessian
entries are the variance of $X$ and its covariance with $H$. Paying for A
alone can only help A. Paying for the opener brings in the negative covariance.

</details>

<details>
<summary>Help - how should I interpret this?</summary>

| $k$ | A given size | A given badge | Badge opener | A overall | Initial slope |
|--:|--:|--:|--:|--:|--:|
| 1 | 0.9474 | 0.1818 | 0.3667 | 0.6667 | +0.17329 |
| 4 | 0.9474 | 0.1818 | 0.6984 | 0.4127 | −0.10397 |

The DPO logit is $\log 2$ for either first word with either grader. Reversing
the pair gives $-\log 2$. The first-word bonus cancels within each pair.

At full strength the weights in the two rows are $(18,1)$ and $(2k,9k)$.
The odds of A double in both rows. But under the second grader the reader
starts with `badge` with probability $44/63$. B still usually wins in that
row. Overall, A gets just $26/63$, down from half.

</details>

**Try it yourself · 7 minutes.** For which $k>0$ is $M(1)<1/2$? When is
$M'(0)<0$? Predict both signs of change for $k=12/5$, then try `compare_readers(reader_shift, 12 / 5)`.
Choose one further pair of replies that would distinguish the graders.
In your write-up, say whether you supplied the first word or the reader sampled it
for each probability of A you report.

<details>
<summary>Check the changed case</summary>

Compare the A weight $18+2k$ with the B weight $1+9k$. A loses for $k>17/7$.
The initial slope is negative for $k>2^{5/4}$. At $12/5$ the slope is −0.00181
but the full reward brings A to $114/227$, about 0.5022.

Compare `badge B` with `size B`. Their DPO logit is $\log k$. The first word
belongs to the generated reply, so a bonus for that word differs from W33’s
constant shift across a prompt. Better odds after every supplied word alone cannot
guarantee more correct sampled answers. This example compares exact optima.
It makes no prediction about how many training steps a reader needs.

</details>

## W50 · When does recoloring change the denoised shape most?

<a id="w50"></a>

Keep an ellipse’s outline fixed and change its color. A denoiser trained mostly on red, wide ellipses
and blue, narrow ones has two clues about width. When would you expect it to lean hardest on color?

Use **25 minutes of W50** in place of X16’s early versus late edit comparison. Keep the same write-up,
including W50’s comparison across objectives and its check for rank collapse in the image codes.
You’ll need Gaussian densities, a two-by-two linear solve and [M23’s forward marginal](math.md#m23).
This toy runs locally with NumPy.

Let $X=(S,C)^\top$ record standardized log width and redness. The model assumes a centered Gaussian
with unit variances and correlation $\rho=0.8$.
Start from [Ho et al., DDPM, equation 4](https://arxiv.org/pdf/2006.11239#page=2).
For $0<\bar\alpha_t<1$, dividing the noisy state by its signal coefficient gives

$$
Y=\frac{x_t}{\sqrt{\bar\alpha_t}}=X+\sqrt v\,\epsilon,\qquad
v=\frac{1-\bar\alpha_t}{\bar\alpha_t},\qquad \epsilon\sim N(0,I)
$$

with noise independent of $X$. So $v$ is the noise **variance** in clean units. A large $v$ means
an early step in reverse sampling.

Under squared loss the best estimate is the conditional mean.
At a given observation, the expected loss is the conditional variance plus the squared distance
from that mean. We’ll compare the clean shape estimate
$m(y)=\mathbb E[S\mid Y=y]$ with the predicted standardized noise
$n(y)=\mathbb E[\epsilon_S\mid Y=y]$ from [X16’s squared loss, equation 14](https://arxiv.org/pdf/2006.11239#page=5).

Change the clean input from $(1,-0.5)$ to $(1,0.5)$, using the same $\epsilon=(-0.25,0.5)$
both times at every scale. Measure the signed change, redder minus bluer. Repeat with a denoiser
that assumes $\rho=0$, keeping the inputs and both marginal variances fixed.

**Make a prediction first.** Rank $v=0.15,0.60,2.40$ by how far the shape estimate moves.
Would ranking by the magnitude of the change in predicted noise give the same order?

### Exercise - implement `read_shape`

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 15 minutes on this exercise.
> ```

Differentiate the noisy image’s log density $\log p_v(y)$ with respect to $y_S$ in two ways. First use the likelihood
averaged over the clean prior, then the Gaussian density with the covariance of $Y$. Derive both
estimates and find the variance maximizing the shape change over **all** $v>0$ for $\rho=0.8$.
Given a length-two observation, variance and correlation, return a NumPy array $[m(y),n(y)]$
of shape `(2,)`.

```python
import numpy as np


def read_shape(y, v, rho):
    raise NotImplementedError


def test_read_shape(fn):
    out = fn(np.array([0.5, -0.5]), 0.5, 0.5)
    assert isinstance(out, np.ndarray) and out.shape == (2,), "Return a NumPy array of shape (2,)"
    np.testing.assert_allclose(out, [0.25, np.sqrt(0.5) / 2])
    np.testing.assert_allclose(fn(np.array([2.0, -1.0]), 4.0, 0.0), [0.4, 0.8])
    np.testing.assert_allclose(fn(np.array([0.0, 1.0]), 1.0, 0.5), [2 / 15, -2 / 15])
    np.testing.assert_allclose(fn(np.array([1.0, 2.0]), 0.25, -0.75), [5 / 16, 11 / 8])


def recolor(v, rho):
    y = np.array([1.0, -0.5]) + np.sqrt(v) * np.array([-0.25, 0.5])
    return read_shape(y + [0.0, 1.0], v, rho) - read_shape(y, v, rho)


test_read_shape(read_shape)
print("v, shape, noise, shape control, noise control")
for variance in (0.15, 0.60, 2.40):
    print(np.round([variance, *recolor(variance, 0.8), *recolor(variance, 0.0)], 5))
```

<details>
<summary>Hint</summary>

Differentiate $p_v(y)=\int p(y\mid x)p(x)\,dx$, then divide by $p_v(y)$. Which conditional
distribution appears inside the integral? See [Stanford STATS 300A, Theory of Statistics, HW 2, problem 1](https://web.stanford.edu/class/stats300a/HW/hw2_soln.pdf#page=1)
for Tweedie’s formula. Apply the scalar argument along the shape coordinate while observing both.

</details>

<details>
<summary>Solution</summary>

The derivative of the Gaussian likelihood multiplies it by $(x_S-y_S)/v$.
Dividing by the marginal turns the weights into the posterior density. The **score**
here measures how fast log density changes as you move the observation in shape space.

$$
g_S(y)=\partial_{y_S}\log p_v(y)
=\int \frac{x_S-y_S}{v}p(x\mid y)\,dx=\frac{m(y)-y_S}{v}.
$$

Now $Y$ is Gaussian too. Its covariance $K$ has diagonal $1+v$ and off-diagonal $\rho$.
Differentiating $-y^\top K^{-1}y/2$ gives $g=-K^{-1}y$. Solve for $m$ above and take
conditional expectations in $Y_S=S+\sqrt v\,\epsilon_S$ to recover $n$.

```python
def read_shape(y, v, rho):
    cov_y = np.array([[1 + v, rho], [rho, 1 + v]])
    score_s = -np.linalg.solve(cov_y, y)[0]
    return np.array([y[0] + v * score_s, -np.sqrt(v) * score_s])
```

Recoloring adds one to $y_C$ while leaving $y_S$ fixed. The off-diagonal entry of
$-K^{-1}$ gives the score change $\rho/((1+v)^2-\rho^2)$. Hence

$$
\Delta m=\frac{\rho}{2+v+(1-\rho^2)/v},\qquad
\Delta n=-\frac{\Delta m}{\sqrt v}.
$$

For $0<\rho<1$, minimize the denominator of $\Delta m$. The two variable terms have fixed product,
so their sum is smallest when equal. That puts the maximum at $v=\sqrt{1-\rho^2}=0.60$.
The peak for $|\Delta n|$ solves a different problem. Its log derivative is
$1/(2v)-2(1+v)/((1+v)^2-\rho^2)$. It changes from positive to negative at the positive root
of $3v^2+2v=1-\rho^2$, about $0.1474$ here.

</details>

<details>
<summary>Help - how should I interpret this?</summary>

| Variance | Shape change | Noise change | Shape, independent | Noise, independent |
|--:|--:|--:|--:|--:|
| 0.15 | 0.17582 | −0.45398 | 0 | 0 |
| 0.60 | 0.25000 | −0.32275 | 0 | 0 |
| 2.40 | 0.17582 | −0.11349 | 0 | 0 |

When the image is clear, the outline speaks for itself. Under heavy noise even the color is
hard to read. In between, color is useful evidence about an uncertain shape.

With independent cues the color effect vanishes, even though the denoiser still sees color.
Here a correlation in the prior explains the entire shift.

The outer rows swap $v$ and $0.36/v$ in the denominator. They tie **exactly** on shape,
yet predicted noise moves four times as far at 0.15. Since the observed shape stayed fixed,
every increase in estimated shape has to come out of estimated noise, in units of $\sqrt v$.

</details>

**Try it yourself.** Replace `0.8` by `1.0` in the print loop. Does the shape effect still fade as
$v$ approaches zero? Predict the first entry of `recolor(0.01, 1.0)` before you check.

<details>
<summary>Check the changed case</summary>

Now $S=C$ under the model. The clean distribution lies on a line, so the two-dimensional prior
density in the derivation no longer exists. Instead take $\rho\to1$ in the noisy covariance
formula at fixed $v>0$. Its determinant tends to $v(2+v)>0$. The shape effect becomes
$1/(2+v)$, giving $0.49751$ at $v=0.01$. Both clean inputs violate $S=C$, so there’s still
a disagreement to resolve as noise vanishes.

Use $v=0.01$ for this check. With tiny values such as $10^{-17}$, floating-point addition
rounds $1+v$ to one and the solve can fail.

`np.testing.assert_allclose(read_shape(np.array([0., 1.]), 0.01, 1.), [100/201, -1000/201])`

</details>

Back in W50, match schedules by signal-to-noise ratio $1/v$ and compare shape changes in clean
units. A peak in raw noise change cannot tell us when the model commits to a shape. We tested one
denoising call. To test the effect on a finished image, carry each pair through the remaining
sampling steps with shared randomness and score both outlines with the same rule.

## W58 · How many of 30 feature deletions should test abbreviations?

<a id="w58"></a>

A period can finish “We spoke to Lee” or complete the title in “We spoke to Dr”.
Would you trust the same shortcut to predict a feature's effect on both periods?

**W58 · 25 minutes.** Use this in place of W58's bonus, where a full alarm meets a cheap one.
Do the week's own test of the rounded judge first.
You'll need paired differences, [study design](math.md#m26), the derivative of $1/x$ and NumPy.

**Plan and derive · 10 minutes.** Use these hypothetical numbers.

In [A66, “Interpretable dense features,” feature 1](https://transformer-circuits.pub/2025/april-update/index.html),
Chen and Batson describe a cross-layer transcoder feature that seems to promote punctuation.
Plan a similar test with a residual-stream SAE. Fix the checkpoint, layer and feature on development data.
At the last position, subtract activation $a$ times decoder vector $d$ from the original state $x$.
This carries the original reconstruction residual forward without re-encoding $x-ad$.
Measure the logit for a period minus that for “ and” (leading space), assuming single tokens.

- **Full.** Rerun the remaining blocks. Call the change in margin $R$ (edited minus original).
- **Cheap.** Apply just the final normalization and unembedding to both middle-layer states. Call that change $P$.

How much absolute error does the shortcut save over predicting zero change? Score each document by
$D=|R|-|R-P|$. Check an ordinary ending with $(R,P)=(0.08,0.04)$ and an abbreviated title with $(-0.10,0.20)$.
Inactive cases still cost a check. Include their zero gains in the group means.

The target mix is 90% ordinary endings and 10% titles. Sample fresh, independent documents randomly
within groups, one prefix apiece. With original runs cached, budget 30 equal-length passes
through the remaining blocks. Consider two scenarios for the standard deviation of **paired gain** $D$ in logits.

| Scenario | Ordinary | Title |
|:--|--:|--:|
| A | 0.05 | 1.80 |
| B | 0.15 | 0.45 |

**Make a prediction first.** Would you spend fewer than 15, exactly 15 or more than 15 passes on titles
to minimize the larger of the two variances of your estimated population gain?

For $k$ title checks among $n$, combine the sample means with target title weight $p=0.1$.
Derive the variance of this estimate and minimize it for A alone, allowing fractional counts. Then sketch the higher of
the two variance curves. Where does its slope change sign? Will rounding to the nearest integer work?

### Exercise - compare the allocations in NumPy

> ```yaml
> Difficulty: 🔴🔴🔴🔴⚪
> Importance: 🔵🔵🔵🔵⚪
>
> You should spend up to 10 minutes on this exercise.
> ```

Return a matrix with one row per scenario in `sd` (columns ordinary, title) and one column per
$k=1,\ldots,n-1$. Each entry is a **variance**. Compare standard errors (square roots of variances)
at the two integers around your minimum.

```python
import numpy as np

def deletion_variances(n, p, sd):
    raise NotImplementedError()

def test_deletion_variances(fn):
    small = np.array([[4, 4], [8 / 3, 8]])
    actual = fn(4, 0.25, small)
    assert actual.shape == (2, 3), "One row per scenario, one column per rare count."
    np.testing.assert_allclose(actual, [[4, 5, 28 / 3], [16 / 3, 4, 16 / 3]])
    extra = fn(3, 0.5, np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 1.0]]))
    assert extra.shape == (3, 2), "Count scenarios along the rows of sd."
    np.testing.assert_allclose(extra, [[1.125, 0.75], [4.5, 3], [1.375, 2.375]])
    print("All tests in test_deletion_variances passed!")

test_deletion_variances(deletion_variances)
design_sd = np.array([[0.05, 1.80], [0.15, 0.45]])
design_v = deletion_variances(30, 0.1, design_sd)
design_worst = design_v.max(axis=0)
print("Best title count", 1 + design_worst.argmin())
print("Titles, SE by scenario, worst SE")
for title_count, variances in enumerate(design_v.T, start=1):
    errors = np.sqrt(variances)
    print(title_count, errors.round(5), round(errors.max(), 5))
```

<details>
<summary>Hint</summary>

Doubling a group's sample size halves the variance of its mean. Halving its weight quarters its
contribution. Keep each scenario intact until you've added both contributions. Check both slopes at the crossing.

</details>

<details>
<summary>Solution</summary>

Replace the function and rerun the cell.

```python
import numpy as np

def deletion_variances(n, p, sd):
    k = np.arange(1, n)
    ordinary, rare = (sd * np.array([1 - p, p])).T
    return ordinary[:, None] ** 2 / (n - k) + rare[:, None] ** 2 / k
```

The two checks give gains of $+0.04$ and $-0.20$. Both errors use the same deletion.
Combine the unbiased group means as
$(1-p)\bar D_o+p\bar D_t$ to estimate the target gain. A mean of $m$ independent draws has variance $\sigma^2/m$.
The two groups are independent, so their weighted variances add. Write $a_o=(1-p)\sigma_o$, $a_t=p\sigma_t$. Then

$$
V(k)=\frac{a_o^2}{n-k}+\frac{a_t^2}{k},\qquad
V'(k)=\frac{a_o^2}{(n-k)^2}-\frac{a_t^2}{k^2}.
$$

Zero slope gives $k=na_t/(a_o+a_t)$, the **Neyman allocation**. Each curve bends upward because
$V''>0$. A bottoms out at 24 titles and B at 7.5.

Divide both variances by $0.045^2$. They become $1/(30-k)+16/k$ and $9/(30-k)+1/k$.
They meet when $15/k=8/(30-k)$, at $k=450/23\approx19.57$.
On the left A is higher and falling. On the right B is higher and rising. The crossing minimizes the larger variance (**minimax**).
A horizontal line through that corner lies below both sides of the upper curve. Its slope, zero,
is a **subgradient** there, between the two slopes.

| Titles | SE under A | SE under B | Worse SE |
|--:|--:|--:|--:|
| 3 | 0.10428 | 0.03674 | 0.10428 |
| 15 | 0.04791 | 0.03674 | 0.04791 |
| 19 | 0.04347 | 0.04199 | 0.04347 |
| 20 | 0.04269 | 0.04386 | 0.04386 |
| 24 | 0.04108 | 0.05587 | 0.05587 |

**Buy 19 title checks.** Rounding picks 20. The steeper right side makes that shorter step more expensive.

</details>

**Try it yourself · 5 minutes.** Treat the two example gains as group means.
At your chosen A/B allocation, does pooling all 30 rows give the same sign as the target estimate?
Add `[0.15, 1.80]` to `design_sd` as a third row. Does your design still win?

<details>
<summary>Help - how should I interpret this?</summary>

The target estimate is $0.9(0.04)-0.1(0.20)=+0.016$. Pooling gives $(11(0.04)-19(0.20))/30=-0.112$.
Oversampling titles reduced the worst planned standard error. Pooling gave them 19 votes out of 30, changing the question.

With the third row, 17 titles minimize the worst standard error at 0.05751. Taking each column's
maximum separately would have silently added this possibility from the start. The first optimum
covers A and B alone. Even the positive estimate is smaller than either planned standard error at 19.

</details>

In your W58 note, report the rare failure beside the weighted gain on matched examples.
A positive mean alone cannot justify skipping reruns on titles or establish that the feature detects punctuation.

For the sampling rule see [USC MATH 408, lectures 20–21, pp. 3–5](https://www.its.caltech.edu/~zuev/teaching/2013Spring/Math408-Lecture-20-21.pdf#page=3).
For the slopes at the corner see [UC Berkeley EE 227BT, §5.2.4, p. 84](https://people.eecs.berkeley.edu/~elghaoui/Teaching/EE227BT/LectureNotes_EE227BT.pdf#page=84).
