# Math workshop for interpreting models

A rank-one approximation can retain 99.94% of an activation matrix’s squared norm and lose every bit of its answer signal. Before looking at a plot or fitting a larger model, try finding the failure with four rows and a pencil.

Choose one workshop **in place of** 20–35 minutes of the linked week’s investigation. Keep the same research question and write-up. For the substitution, write the prediction, derive the result, run the control and name the assumption that would break it. The linked math units provide the prerequisites. The external courses are optional references for studying the underlying methods. The examples below are original.

If you want to implement the measurement, choose one of [six small NumPy experiments](math_cases.md).
In W03, for example, try inferring whether one token got a majority of the attention from eight logits.
Check your answer with a value edit. Use the same 25 minutes and the same weekly write-up.

| Workshop | Substitute during | What you will test |
|:--|:--|:--|
| [Ridge and weak signals](#ridge) | W13 or W15, [M06](math.md#m06) | Whether a high-variance direction helps a reader |
| [Recovering neighbors on a noisy ring](#ring) | W15, [M10](math.md#m10) and [M11](math.md#m11) | Which neighborhoods survive a sparse code |
| [Constrained edits](#edits) | W23 or W25, [M16](math.md#m16) | An intervention that changes one margin and preserves another |
| [Do repeated examples teach the right slope?](#slopes) | W23, [M04](math.md#m04) and [M16](math.md#m16) | Which input nudges distinguish two students with the same answer |
| [Paired effects and mediation](#causal) | W05 or W22, [M13](math.md#m13) and [M14](math.md#m14) | What a cue swap measures at each image and cue state |
| [Which answers did the four heads bring back?](#retention) | W21, [M13](math.md#m13) | Which prompt-level outcomes you can recover from aggregate patch scores |
| [Before or after the question: does an instruction stop the same answers?](#overlap) | W38, [M13](math.md#m13) | What published counts can tell you about an overlap that the paper doesn't state |
| [Baselines in policy gradients](#gradient) | W33 or W35, [M20](math.md#m20) | Which centered updates estimate the intended gradient |
| [Can a stable loop change its mind twice?](#transient) | W41, [M22](math.md#m22) | Whether two shrinking coordinate edits can hide a change of winner |
| [Predict a later choice from early scores](#temporal) | W42, [M22](math.md#m22) | What a fixed observation history can determine |
| [Base rates and monitoring](#prevalence) | W08 or W44, [M25](math.md#m25) | Which warning rates transfer to a new population |
| [Resampling independent scenes](#bootstrap) | W17 or W44, [M24](math.md#m24) | What replicated prompts contribute to uncertainty |
| [Did the direction move or did the plane move?](#eigengap) | W18, [M11](math.md#m11) | Which PCA geometry survives the same perturbation |
| [Which feature matches survive deletion?](#transport) | W18, [M10](math.md#m10) | Whether a match by direction predicts deletion effects |
| [Can a nearly distance-preserving sketch change the word?](#sketch) | W47, [M23](math.md#m23) | When a bounded distance change can alter word retrieval |

For a graduate exercise in the **same time slot**, choose one of the extensions below. Try the prediction
and derivation before running the command with `--extension`. Each of these workshops’ second dropdowns checks both
the changed case and the extension. The ordinary commands still run just the original comparison.

- [W13 · Ridge](#ridge) estimates the sensitivity of the fit using random labels.
- [W15 · Noisy ring](#ring) tests a graph drawing under stronger distractors.
- [W18 · Direction and plane](#eigengap) tests whether two sparse codes explain the same state.
- [W23 · Repeated examples](#slopes) fits values and derivatives together.
- [W44 · Monitoring](#prevalence) asks how often a daily audit will wrongly reject a monitor.

Make your prediction before you run the comparison. From the repository root in the course environment,
run one workshop by name. NumPy and one CPU thread are enough. All commands below run offline.
The `retention` workshop uses saved W21 counts and a toy circuit. The `overlap` workshop uses counts
from a paper and W38's saved grades. The others use generated data.
Replace `ridge` with `ring`, `edits`, `slopes`, `causal`, `retention`, `overlap`, `gradient`, `transient`, `temporal`,
`prevalence`, `bootstrap`, `eigengap`, `transport`, `sketch` or `all`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio ridge
uv run --offline --no-sync python -m pytest -q research_track/labs/test_math_studio.py research_track/labs/test_math_geometry.py
```

<a id="ridge"></a>

## Ridge and weak signals

The first coordinate records a large visual nuisance. The second is a weak sensor for the correct answer. Make four training rows $x=(8u,0.2v)$, one for each pair of signs $u,v\in\{-1,+1\}$. The target is $v$. On test, increase the nuisance scale from 8 to 12. Compare a rank-one PCA reader, ordinary least squares and ridge with $\lambda=0.16$. Repeat with training-RMS standardization and the same numerical ridge penalty. Then add independent test noise of $\pm0.2$ to the weak sensor.

**Make a prediction first:** Which reader wins with a clean test sensor, and which of the four wins after adding noise? Explain how the amount of variance retained by PCA enters your forecast.

<details>
<summary>Whiteboard derivation and measured result</summary>

For the unnormalized objective $\lVert Xw-y\rVert_2^2+\lambda\lVert w\rVert_2^2$, the normal equations are $(X^\top X+\lambda I)w=X^\top y$. Substitute $X=U\Sigma V^\top$. In the $i$-th right-singular direction, the coefficient is $\sigma_i(u_i^\top y)/(\sigma_i^2+\lambda)$. Relative to least squares, the shrinkage is $g_i=\sigma_i^2/(\sigma_i^2+\lambda)$.

The squared singular values are 256 and 0.16. They are the column sums of squares because the two signed columns are orthogonal. The first direction accounts for $256/256.16$ of the variance and has $u_1^\top y=0$. Raw ridge shrinks the relevant direction by $0.16/(0.16+0.16)=1/2$. Standardizing both columns makes their squared singular values 4. The same numerical penalty then shrinks the relevant direction by $25/26$.

| Reader | Clean test MSE | Noisy test MSE |
|:--|--:|--:|
| Rank-one PCA | 1.00000 | 1.00000 |
| All directions, ordinary least squares | 0.00000 | 1.00000 |
| Raw ridge | 0.25000 | 0.50000 |
| Standardized ridge | 0.00148 | 0.92604 |

The top component misses the label even on clean test rows. Standardization changes the penalty on physical coordinates and makes the fit more sensitive to noise in the weak channel. These data have a designed separation between nuisance and label. In a real probe, fit scales on training data and compare on held-out examples with the suspected measurement failure.

</details>

**Challenge.** For a test sensor $s=0.2v+\epsilon$, with independent mean-zero noise of variance $\tau^2$, derive the best raw ridge penalty for this training design. Check your answer at $\tau=0.2$.

### W13 extension · Can you count what the probe can memorize?

A ridge model sees four views of each of 32 families. You assign a fair random sign to each family and copy
it to its four rows. If the fit follows these labels closely, how many independent numbers has it fit?

Take just the lookup columns from the W13 catalog, dropping the five rule features.
Use zero-based family and view indices $f,v$. Each of the 128 rows of $X$ is $c$ times a one-hot vector.
In the **aligned** design it points to $f$. In the **cyclic** control it points to $(f+v)\bmod 32$.
The rows keep their original family labels. Try $c=1$ and $5$, ridge penalty $4$, no intercept or centering.

The fitted scores are $Hy$ for $H=X(X^\top X+4I)^{-1}X^\top$. Each diagonal entry tells you how much one
row's score moves when you nudge its own label. Their sum, the **effective degrees of freedom** in
[M06](math.md#m06), measures sensitivity to labels. With one probe vector $z$ you can instead fit to $z$
and compute $z^\top H z$, without storing the $128\times128$ Jacobian $H$.

**Make a prediction first.** Do the two designs have the same trace? Does a sign per family estimate it
as well as independent signs per row? Predict which fitted model will best reproduce the family labels.

**Your move.** For a lookup column covering two views at scale 1, try signs $(1,1)$ and $(1,-1)$ by hand.
Then write a function of $X$ and a matrix of probe **columns** $Z$ returning one quadratic form and one
training MSE per column. Use a single linear solve with multiple right sides. Compare 16 probes of each kind
against the exact trace. Keep the probes fixed across designs. Work out the variance of the row estimate
by expanding the off-diagonal terms. What happens with just one view per family?

```bash
uv run --offline --no-sync python -m research_track.labs.math_studio ridge --extension
```

<details>
<summary>Check the changed case and W13 extension</summary>

The prediction is $gs/0.2$, so its expected squared error is $(1-g)^2+g^2\tau^2/0.04$. Differentiating gives $g^*=0.04/(0.04+\tau^2)$. Our training fit has $g=0.16/(0.16+\lambda)$, so equality gives $\lambda^*=4\tau^2$. At $\tau=0.2$ the optimum is 0.16 and the MSE is 0.50. The derivation uses the test noise model. Estimating the penalty from test labels would change the experiment.

**W13 · The probe labels define the question.** A column covering $r$ rows contributes a block
$g\mathbf1\mathbf1^\top/r$ to $H$ after sorting the rows by lookup index, where
$g=rc^2/(rc^2+4)$. For two rows at scale 1 the two sign patterns give $2g=2/3$ and zero.
The trace of that block is $g=1/3$.
A random sign shared by the two rows never tries the second pattern.

For independent fair signs, $\mathbb E[zz^\top]=I$. Expanding the quadratic gives the **Hutchinson estimator**.
The random part is $2\sum_{i<j} H_{ij}z_i z_j$. Distinct pairs have zero covariance because at least one sign
occurs only once. Thus for $m$ independent probes the mean has
$$
\mathbb E[\widehat t]=\mathrm{tr}(H)=32g,\qquad
\mathrm{Var}(\widehat t)=\frac{2}{m}\sum_{i\ne j}H_{ij}^2
=\frac{64g^2}{m}(1-1/r).
$$
With $r=4,m=16$ the standard deviation is $\sqrt3\,g$. Counting one right side as one application of $H$,
we use 16 per estimate instead of probing all 128 diagonal entries individually. This lookup example also
has a cheaper exact formula.

```python
import numpy as np

def responses(X, Z):
    weights = np.linalg.solve(X.T @ X + 4 * np.eye(X.shape[1]), X.T @ Z)
    fitted = X @ weights
    return (Z * fitted).sum(axis=0), ((Z - fitted) ** 2).mean(axis=0)

print(responses(np.ones((2, 1)), np.array([[1, 1], [1, -1]])))
```

| Lookup | Exact trace | Row signs | Family signs | Family-label training MSE |
|:--|--:|--:|--:|--:|
| Aligned, scale 1 | 16.00000 | 15.03125 | 64.00000 | 0.25000 |
| Cyclic, scale 1 | 16.00000 | 15.21875 | 15.43750 | 0.81909 |
| Aligned, scale 5 | 30.76923 | 28.90625 | 123.07692 | 0.00148 |
| Cyclic, scale 5 | 30.76923 | 29.26683 | 29.68750 | 0.75915 |

To match the three sampled columns, order rows by family then view. With `rng = np.random.default_rng(13)`,
draw `rng.choice([-1, 1], (128, 16))` first and a `(32, 16)` array next. Repeat each row of the second
array four times. Why can a width-32 fit give a score above 120?
With family signs the expected quadratic is $\mathrm{tr}(H\mathbb E[zz^\top])$. Every aligned block
sees a constant sign. Its contribution is $rg$ and its MSE is $(1-g)^2$. A cyclic block sees four
different families, so its expected contribution is $g$. Using $H^2=gH$, the expected cyclic MSE is
$1-(2g-g^2)/r$. Blocks can still share signs. The independent-row variance formula need not hold here.

Run `trace_demo(views=1)` from `research_track.labs.math_studio`. Both designs and both probes now agree,
giving 6.4 at scale 1. In W13, keep family labels for the memorization question, draw fresh row signs for
the trace, and evaluate on new families for transfer. Which of those three measurements could you replace
by a width count alone?

</details>

For the variance of a random sign probe, see [Caltech ACM 204, lecture 1, example 1.6](https://tropp.caltech.edu/notes/Tro20-Randomized-Algorithms-LN.pdf#page=19).

See how to express a fit in singular directions. [MIT 18.065, lecture 6](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/resources/lecture-6-singular-value-decomposition-svd/)

<a id="ring"></a>

## Recovering neighbors on a noisy ring

An observation comes from $358.5^\circ$. Your bank has a noisy observation every $15^\circ$.
Can two active features recover both neighbors, $345^\circ$ and $0^\circ$? In this toy version of
W15 you’ll draw a map of features that fire together. Use **25 minutes** of the investigation,
including the extension. You can preview the sparse codes in [M10](math.md#m10) as you go.

Imagine six features, or **atoms**, arranged in a cycle. Every adjacent pair fires once with weight
$1/2$ on each atom. Call the codes for pairs $(5,0)$, $(1,2)$ and $(2,3)$ respectively $a,b,c$.
Compare the squared distances from $a$ to $b$ and $c$. Now put the atoms on a regular hexagon centered
at zero, scale each coordinate column to unit norm and average each pair’s endpoints.

**Make a prediction first.** Is $b$ closer to $a$ than $c$ is? Write down your ranking, allowing ties,
for both the original codes and the drawing.

**Derive the drawing in 7 minutes.** Let $A_{ij}$ count TRAIN rows where distinct atoms $i,j$ both
fire. Set the diagonal to zero. Pull frequent partners together by minimizing
$\sum_{i<j} A_{ij}\lVert U_i-U_j\rVert^2$ for a matrix $U$ with two centered, orthonormal columns.
Why do we need both constraints? Write the cost using the graph Laplacian
$L=\operatorname{diag}(A\mathbf1)-A$. On the cycle substitute $f_j=\exp(2\pi i k j/6)$
into $(Lf)_j=2f_j-f_{j-1}-f_{j+1}$. Which two real directions should you keep?

**Try it in 12 minutes.** At seed 15 the lab draws 1,024 uniform angles for TRAIN. Each row
holds the angle’s cosine and sine plus two independent Gaussian distractors of standard deviation
0.20. We add independent Gaussian noise of standard deviation 0.03 to each coordinate and fit 12
centers on these unlabeled rows. Start with the first row, add the row farthest from its nearest
chosen center until you have 12, then run 20 rounds of assignment and averaging. The two nearest
centers get weights proportional to $\exp(-d^2/0.10)$, normalized to sum to one.

The lab supplies those codes. Which will recover the most neighbors over a full turn, the raw
two-atom code, its drawing or rank-two PCA on the four inputs? Predict the result at
$358.5^\circ$ separately. Convert each recall into a count of recovered neighbors.

Write `pool(train_z, z, perm)` for `ring_demo(pool)` in `research_track.labs.math_geometry`.
Fit $U$ only on the TRAIN codes, with one column per atom and one row per example.
The noisy ring gives you $(1024,12)$ codes. Return $zU$ and the same product after permuting
the **rows** of $U$ by `perm`. Use float64 and reject a disconnected graph or a tie across the
selected plane’s boundary at tolerance $10^{-9}$. The 144 rows of $z$ contain the 24 bank items
then 120 fresh DEV queries every $3^\circ$ starting at $1.5^\circ$. Retrieve two rows by Euclidean
distance. Each bracketing neighbor earns half a point. The lab splits remaining slots uniformly
across ties within $10^{-12}$ in squared distance. It also tries just the nearest atom and PCA
fitted on centered TRAIN inputs. It supplies `perm` from `np.random.default_rng(seed + 100)`.

**Starter.** Pass the identity as `z` to see the six atoms themselves. Check the columns and
the shuffle in the same basis. Why might two correct solutions draw the cycle at different angles?

```python
import numpy as np
from research_track.labs.math_geometry import ring_credit, ring_demo, ring_readouts, ring_stress_demo

def pool(train_z, z, perm):
    # Return two arrays of shape (len(z), 2).
    raise NotImplementedError

eye = np.eye(6)
cycle = (eye + np.roll(eye, 1, axis=1)) / 2
order = np.array([3, 0, 2, 1, 4, 5])
u, control = pool(cycle, eye, order)
np.testing.assert_allclose(u.sum(axis=0), 0, atol=1e-10, err_msg="Drop the constant mode")
np.testing.assert_allclose(u.T @ u, np.eye(2), atol=1e-10, err_msg="Check column norms and angles")
np.testing.assert_allclose(control, u[order], atol=1e-10, err_msg="Shuffle atoms, once")
steps = np.linalg.norm(u - np.roll(u, 1, axis=0), axis=1)
assert np.all(steps < np.linalg.norm(u - np.roll(u, 2, axis=0), axis=1)), "Check mode order"
print(ring_demo(pool))
```

Check your work from the course root after recording both predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio ring
```

<details>
<summary>Whiteboard derivation and measured result</summary>

Expanding the squares gives $\mathrm{tr}(U^\top LU)$. Centering removes the constant direction.
Unit lengths prevent collapse and orthogonality prevents using the cheapest axis twice.
For ordered eigenpairs $(\lambda_i,q_i)$ numbered from one, the cost is
$\sum_{i\ge2}\lambda_i\lVert U^\top q_i\rVert^2$. The weights lie in $[0,1]$ and sum to two.
Taking $q_2,q_3$ attains the lower bound $\lambda_2+\lambda_3$. A tie inside the plane permits
rotations that preserve distances. If $\lambda_3=\lambda_4$ the plane itself is ambiguous.

On the cycle the eigenvalue at frequency $k$ is $2-2\cos(2\pi k/6)$. The lowest nonconstant
real pair is cosine and sine at frequency one, each divided by $\sqrt3$. All three codes have
squared norm $1/2$, and $a$ shares no atom with either rival. The squared distances start at
1 and 1. In the drawing the midpoints have radius $1/2$ with gaps of $120^\circ$ and $180^\circ$
from $a$. The squared chord lengths are **3/4 and 1**.

```python
import numpy as np
from research_track.labs.math_geometry import ring_credit, ring_demo, ring_readouts, ring_stress_demo

def pool(train_z, z, perm):
    active = (train_z > 0).astype(float)
    a = active.T @ active
    np.fill_diagonal(a, 0)
    values, vectors = np.linalg.eigh(np.diag(a.sum(axis=1)) - a)
    if values[1] < 1e-9 or values[3] - values[2] < 1e-9:
        raise ValueError("No unique plane")
    u = vectors[:, 1:3]
    return z @ u, z @ u[perm]

print(ring_demo(pool))
```

| Readout | All 120 | Last arc of 5 | At 358.5° |
|:--|--:|--:|--:|
| One atom | 0.65725 | 0.50000 | 0.50000 |
| Two atoms | 0.81667 | 0.50000 | 0.50000 |
| Graph | 0.82083 | 0.70000 | 0.50000 |
| Shuffled | 0.51250 | 0.20000 | 0.00000 |
| Input PCA | 0.93333 | 0.90000 | 1.00000 |

The graph recovers 197 of 240 neighbors, the raw code 196. That tiny net gain hides nine queries
where the graph recovers one extra neighbor and eight where it loses one. At $358.5^\circ$
the raw and graph codes both return $0^\circ$ and $15^\circ$. PCA gets both neighbors.
To check the counts, call `ring_readouts(pool)` and pass each array to `ring_credit`.
Subtract the two credit vectors before averaging. A fractional count for one atom comes from ties.

The shuffled map keeps atom identities consistent across bank and queries, so it can beat the
random-pair expectation of $2/24$. The graph adds a fitted readout to the same sparse coefficients.
Keeping those coefficients preserves the dictionary reconstruction. The drawing alone can lose it.

</details>

### W15 extension · What happens when the distractors dominate?

**Make a prediction first.** Increase the distractor standard deviation to 0.85. Which method loses
most? If the graph beats PCA, must it beat the raw code?

**Use the last 6 minutes** to compare each distractor variance with the variance of a clean signal
coordinate. Refit on the same random draws at both scales for seeds 15, 16 and 17. Check the five
queries past $345^\circ$ separately. You can pass your function to `ring_stress_demo(pool)`.

```bash
uv run --offline --no-sync python -m research_track.labs.math_studio ring --extension
```

<details>
<summary>Check the changed case and W15 extension</summary>

| Scale, seed | One | Two | Graph | Shuffled | Input PCA | Two, last arc | Graph, last arc |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 0.20, seed 15 | 0.65725 | 0.81667 | 0.82083 | 0.51250 | 0.93333 | 0.50000 | 0.70000 |
| 0.20, seed 16 | 0.64728 | 0.75833 | 0.83333 | 0.50833 | 0.94583 | 0.50000 | 0.50000 |
| 0.20, seed 17 | 0.62071 | 0.74583 | 0.79167 | 0.60000 | 0.94583 | 0.60000 | 0.90000 |
| 0.85, seed 15 | 0.23659 | 0.25417 | 0.27500 | 0.24167 | 0.10417 | 0.40000 | 0.40000 |
| 0.85, seed 16 | 0.19336 | 0.20417 | 0.19583 | 0.17917 | 0.07917 | 0.20000 | 0.20000 |
| 0.85, seed 17 | 0.21757 | 0.22083 | 0.24583 | 0.19583 | 0.07500 | 0.40000 | 0.40000 |

A uniform angle gives $\mathbb E[\cos^2 t]=1/2$ and $\mathbb E[\cos t]=0$, likewise for sine.
The distractor variance rises from $0.04$ to $0.7225$. Measurement noise adds $0.03^2$ equally.
The leading population PCA plane now follows the distractors. At seed 16 the graph beats PCA
and loses to the raw code. Five queries sharing one bank give a fragile view of the wraparound.
These three paired fits are exploratory.

</details>

**Back to W15.** Neighbor retrieval leaves open whether a model uses the angle. Keep W15’s
matched-size intervention where the local and global estimates disagree. Pick the geometry
on DEV and test your prediction on unseen angles. In the text example, how could equal-length
line and wave edits move a position probe and an attention head’s aim differently?
Relate your answer to [M11](math.md#m11).

[Yale AMTH 561, lecture 2, §2.3](https://www.cs.yale.edu/homes/spielman/561/lect02-15.pdf#page=3)
develops the constrained drawing. Compare our fitted centers and continuous coordinates with
the communities in a trained SAE in [Can SAEs capture neural geometry?](https://www.goodfire.com/research/can-saes-capture-neural-geometry)
and [the paper’s §6, figures 9–10](https://arxiv.org/html/2604.28119v1#S6).

<a id="edits"></a>

## Constrained edits

You want a unit change in the answer margin $x_1+x_2$ and zero change in a protected margin $x_2+x_3$. Both margins share the second coordinate. Let $B$ contain the two readout rows and $b=(1,0)^\top$. Compare the shortest edit that satisfies $B\delta=b$ with the edit minimizing squared Mahalanobis distance $\delta^\top\Sigma^{-1}\delta$ for $\Sigma=\mathrm{diag}(9,1,1)$. A large variance along a coordinate makes displacement cheaper under this metric.

**Make a prediction first:** Will the covariance-weighted edit use more or less of the shared coordinate than the Euclidean edit? What does a target-only edit do to the protected margin?

<details>
<summary>Whiteboard derivation and measured result</summary>

Write the objective with a factor $1/2$ and add a multiplier term $-\lambda^\top(B\delta-b)$. Stationarity gives $\Sigma^{-1}\delta=B^\top\lambda$. Substitute $\delta=\Sigma B^\top\lambda$ into the constraint to get $B\Sigma B^\top\lambda=b$. The solve is valid here because $\Sigma$ is positive definite and $B$ has independent rows.

You can also eliminate the constraints. Every feasible vector is $(1-t,t,-t)$. Minimizing $(1-t)^2+2t^2$ gives $t=1/3$. Minimizing $(1-t)^2/9+2t^2$ gives $t=1/19$. The norm-matched control uses $(-1,1,-1)$, which lies in the nullspace of $B$.

| Edit | Answer-margin change | Protected-margin change | Squared Mahalanobis cost |
|:--|--:|--:|--:|
| Target only | 1.00 | 0.50 | 0.27778 |
| Protect, Euclidean | 1.00 | 0.00 | 0.27160 |
| Protect, covariance | 1.00 | 0.00 | 0.10526 |
| Norm-matched nullspace control | 0.00 | 0.00 | 0.63548 |

The covariance metric moves less along the shared coordinate. The control matches the Euclidean length of the covariance edit and has zero effect on either output. Minimum cost for a linear readout says nothing about whether a downstream nonlinear model stays in the same regime after the edit.

</details>

**Challenge.** Report the same hidden state in coordinates $x'=Rx$, where $R=\mathrm{diag}(2,1,1)$. Show which quantities must transform to preserve the physical edit. What shared-coordinate displacement do you get if you minimize ordinary Euclidean length in the new coordinates?

<details>
<summary>Check the changed case</summary>

Use $B'=BR^{-1}$, $\Sigma'=R\Sigma R^\top$, and $\delta'=R\delta$. Then $B'\delta'=B\delta$ and the covariance cost stays invariant. Under the new Euclidean cost, a feasible displacement becomes $(2(1-t),t,-t)$, whose squared norm is $4(1-t)^2+2t^2$. The minimizer is $t=2/3$, compared with $1/3$ in the original coordinates.

</details>

Compare the multiplier and constraint-elimination methods. [Stanford EE364A, equality-constrained minimization](https://see.stanford.edu/materials/lsocoee364a/11EqualityMin.pdf)

<a id="slopes"></a>

## Do repeated examples teach the right slope?

A teacher returns the absolute value of each of three inputs. A student sees $p=(1,1,1)$ twice and gets its
second output right. If you increase **input 1** by $1/16$, will output 2 stay put?
Use **30 minutes** of W23, including the extension, to fit two toy students and test their responses.

**Derive the comparison in 8 minutes.** Within one ReLU region, output 2 along $p+te_1$ has the form
$g(t)=a+bt$. Write the design rows for observing $g(0)$ twice. Replace the second observation by
$g'(0)$. Which design identifies $b$?

Fit on the six signed basis vectors, $e_1/2$ and $m$ copies of $p$. Each student has seven fixed
gates and a fitted decoder. Both have the three negative gates $[-x_i]_+$, where $[u]_+=\max(u,0)$.
The **coordinate** student adds the three $[x_i]_+$ and an inactive slot. The **shared** student adds
three gates, one per $i$ with $j,k$ the other two indices, plus one gate that reads the sum.
$$
[x_i-(x_j+x_k)/4-5/8]_+,\qquad [x_1+x_2+x_3-2]_+.
$$
List the positive gates at $e_1,-e_1,e_1/2,p$. Charge $\lambda=1/16$ for every positive activation
on every training row. Which bank saves more per copy? Which value is harder to fit?

**Make a prediction first.** As $m$ runs through 0, 1 and 2, which student pays less in total
squared error plus gate charges? At two copies, predict the winner’s output 2 after adding
$e_1/16$ to $p$, then after adding $e_2/16$ instead. Which nudge could hide an extra route?

**Fit and check in 15 minutes.** In `research_track.labs.math_geometry`, `slopes_demo(fit)` calls
your `fit(x, w, b, cost, eta)` with input rows $X$, seven gate rows $W$, biases $b$, gate cost
$\lambda$ and initially $\eta=0$. Define $Z=[XW^\top+b]_+$ and
$G=\operatorname{diag}(\mathbf1_{Wp+b>0})W$. Return the fitted decoder $D$ of shape $(7,3)$,
the Jacobian $J=D^\top G$ at $p$ and the minimized **sum**
$$
\lVert ZD-\lvert X\rvert\rVert_F^2+\lambda\,\#\{Z_{ij}>0\}+\eta\lVert J-I\rVert_F^2.
$$
Use float64 and no output bias. Among minimizers, take the decoder of smallest Frobenius norm.
Check each column of $J$ with centered differences at $p\pm e_i/16$ after fitting. The lab reports
shared cost minus coordinate cost, choosing coordinate for ties within $10^{-12}$. It also removes
the gate charge at two copies. Predict whether the winner changes.

**Starter.** First solve only the case $\eta=0$. The extra row below breaks the symmetry of the
three outputs so the check can catch a transposed Jacobian. Leave it out of the main experiment.

```python
import numpy as np
from research_track.labs.math_geometry import gate_bank, penalty_demo, slope_inputs, slopes_demo

def fit(x, w, b, cost, eta):
    # Return the decoder, Jacobian (output by input) and summed cost.
    raise NotImplementedError

x = np.vstack((slope_inputs(1), [1.0, 0.75, 0.9]))
w, b = gate_bank(True)
d, j, loss = fit(x, w, b, 1 / 16, 0)
assert d.shape == (7, 3) and j.shape == (3, 3)
p, steps = np.ones(3), np.eye(3) / 16

def predict(rows):
    return np.maximum(rows @ w.T + b, 0) @ d

differences = 8 * (predict(p + steps) - predict(p - steps))
np.testing.assert_allclose(j, differences.T, atol=1e-10, err_msg="Check which axis indexes inputs")
active = np.count_nonzero(x @ w.T + b > 0)
np.testing.assert_allclose(loss, np.square(predict(x) - np.abs(x)).sum() + active / 16)
print(slopes_demo(fit))
```

Compare your predictions with the reference run from the course root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio slopes
```

<details>
<summary>Whiteboard derivation and measured result</summary>

Two copies give identical rows $(1,0)$ and rank one. The derivative gives $(0,1)$,
raising the rank to two. In a region where the gates stay fixed, differentiating the hidden
vector gives $G$. Left multiplication by $D^\top$ then gives the output Jacobian.

Each bank fires once per signed basis vector. The shared student decodes the positive gate height
$3/8$ with weight $8/3$. It has no active gate at $e_1/2$, which costs $1/4$ in squared error.
The coordinate student fits it with one gate. At $p$ the coordinate student uses three gates and
the shared one uses just the sum gate. Both can fit the value when $m\ge1$. With zero copies,
the minimum-norm fit sets the unused sum gate’s decoder row to zero.

The gate charge stays fixed as you fit each decoder. With $\eta=0$ you can solve three ordinary
least-squares problems at once. Replace the starter function with this one and rerun its checks.

```python
def fit(x, w, b, cost, eta):
    assert eta == 0
    z = np.maximum(x @ w.T + b, 0)
    d = np.linalg.lstsq(z, np.abs(x), rcond=None)[0]
    g = w * (w @ np.ones(3) + b > 0)[:, None]
    loss = np.square(z @ d - np.abs(x)).sum() + cost * np.count_nonzero(z)
    return d, d.T @ g, loss
```

The activation counts are $7+3m$ for coordinate and $6+m$ for shared. The cost gap is
$1/4-\lambda(1+2m)$. The next table gives the winner’s **output levels** after each nudge.
Both squared errors are measured at $p$. Values near $10^{-30}$ here are rounding error.

| Copies and winner | Cost gap | Via input 1 | Via input 2 | Value error² | Jacobian error² |
|:--|--:|--:|--:|--:|--:|
| m=0, coordinate | 0.18750 | 1.00000 | 1.06250 | 0.00000 | 0.00000 |
| m=1, coordinate | 0.06250 | 1.00000 | 1.06250 | 0.00000 | 0.00000 |
| m=2, shared | −0.06250 | 1.06250 | 1.06250 | 0.00000 | 6.00000 |
| m=2, free gates, coordinate | 0.25000 | 1.00000 | 1.06250 | 0.00000 | 0.00000 |

At two copies the shared bank saves five gate charges. That saves $5/16$ against the $1/4$ error
at $e_1/2$. Remove the charge and the coordinate student wins again. With the charge, the
shared gate sends its activation to every output. Its Jacobian has nine ones.
The six off-diagonal ones account for the entire squared error. The second nudge matches the
teacher on output 2 and the first exposes the extra route. The closest inactive shared gate starts
at $-1/8$, so all six checks stay inside one linear region. For fitted outputs $F$, column $i$
equals $8[F(p+e_i/16)-F(p-e_i/16)]$.

</details>

### W23 extension · Can one Jacobian penalty hold off more copies?

**Make a prediction first.** Restore the gate charge and set $\eta=1/16$. Which student wins
at two copies? At five? Does adding the penalty force the winner’s Jacobian to equal the teacher’s?

**Use the last 7 minutes** to refit $D$ by minimizing the value and derivative terms **jointly**.
The derivative penalty applies once at $p$, regardless of $m$. Which three rows should you append
to the design and labels before solving? Work out the sum gate’s coefficient $c$ for one output
and compare your answer with `penalty_demo(fit)`.

```bash
uv run --offline --no-sync python -m research_track.labs.math_studio slopes --extension
```

<details>
<summary>Check the changed case and W23 extension</summary>

Transpose the derivative residual to get $G^\top D-I$, with unchanged Frobenius norm. Each extra
row needs a factor $\sqrt\eta$ so its squared error gets weight $\eta$. The gate charge is fixed
within a bank.

```python
import numpy as np
from research_track.labs.math_geometry import penalty_demo, slopes_demo

def fit(x, w, b, cost, eta):
    z = np.maximum(x @ w.T + b, 0)
    g = w * (w @ np.ones(3) + b > 0)[:, None]
    design = np.vstack((z, np.sqrt(eta) * g.T))
    labels = np.vstack((np.abs(x), np.sqrt(eta) * np.eye(3)))
    d = np.linalg.lstsq(design, labels, rcond=None)[0]
    j = d.T @ g
    loss = np.square(z @ d - np.abs(x)).sum() + cost * np.count_nonzero(z)
    return d, j, loss + eta * np.square(j - np.eye(3)).sum()

print(slopes_demo(fit))
print(penalty_demo(fit))
```

Each output contributes $m(c-1)^2+\eta[(c-1)^2+2c^2]$. Setting the derivative to zero gives
$(m+3\eta)c=m+\eta$. Substituting into all three outputs adds $6\eta c$ to the original gap.
That addition stays bounded as the activation savings grow.

| Copies and winner | Cost gap | Via input 1 | Via input 2 | Value error² | Jacobian error² |
|:--|--:|--:|--:|--:|--:|
| m=2, coordinate | 0.29107 | 1.00000 | 1.06250 | 0.00000 | 0.00000 |
| m=5, shared | −0.07154 | 1.03690 | 1.03690 | 0.00174 | 5.71607 |

At five copies $c=81/83$. Both nudges give output 2 equal to $17c/16$, so the **change** is $c/16$.
The shared student now trades some value accuracy for slope accuracy. Charging the derivative on
every copy would change the comparison.

</details>

**Back to W23.** The extra route here comes from the fitted student. In W23 a mixed patch
can create one. Use [M04](math.md#m04) to check a local response and [M16](math.md#m16) to
design one donor swap where rival mechanisms agree and one where they separate. Why might a
larger move invalidate a prediction based on local slopes?

[UC San Diego Math 270C, §2.4, theorem 2.17](https://mathweb.ucsd.edu/~bli/teaching/math270Cs07/Notes.pdf#page=56)
treats distinct value and derivative data in Hermite interpolation. Compare our fixed gates with
[the trained transcoders in “Light Repetition” and “Jacobian Matching”](https://transformer-circuits.pub/2025/faithfulness-toy-model/index.html).
We supplied the shared gate, so its emergence during training remains an open question here.

<a id="causal"></a>

## Paired effects and mediation

Take a toy image class $I$ and cue $C$, both binary. A mediator records $H=I+2C$. The policy reads $Y=I+0.25C+(2I-1+0.5C)H$, so the image and cue can change what a unit of $H$ does. In an observed stream, show the cue on 90% of images of class 0 and 10% of class 1. Both image classes occur equally often in the population.

**Make a prediction first:** Will the unadjusted cue gap and the effect from running both cues on the same images have the same sign? Does a mediator-only swap account for the whole paired effect?

<details>
<summary>Whiteboard derivation and measured result</summary>

Using $H=I+2C$, the natural score pairs $(Y_{C=0},Y_{C=1})$ are $(0,-0.75)$ for image 0 and $(2,5.75)$ for image 1. The respective effects are $-0.75$ and $3.75$. Their equal-image mean is $1.50$, and the difference between the two effects is $4.50$.

In the observed stream, $P(I=0\mid C=1)=0.9$ while $P(I=1\mid C=0)=0.9$. The unadjusted population contrast is $0.9(-0.75)+0.1(5.75)-0.9(2)=-1.90$. The simulated unadjusted contrast is −1.88502 over 100,000 observations at seed 22. Standardizing the two within-image effects to the same image mixture gives +1.50. In this simulator the within-image score is deterministic, so any nonempty cell gives the exact cell mean.

With the cue absent, swapping only $H$ adds $(2I-1)2$. Its mean is zero, even though its effect is −2 on one image and +2 on the other. With the cue present, the same mediator contrast has mean +1. A measured patch answers the question encoded by its frozen inputs.

</details>

**Challenge.** Decompose the equal-image total effect in two ways by holding $H$ at its no-cue value or its cued value while changing $C$. Which direct term matches each of the two mediator contrasts? What happens to observational standardization if the assignment probabilities become 0 and 1?

<details>
<summary>Check the changed case</summary>

At fixed $H=h$, changing $C$ adds $0.25+0.5h$. Holding $H$ at $I$ gives a mean direct change of 0.50, which combines with the cue-present mediator change of 1.00. Holding $H$ at $I+2$ gives a mean direct change of 1.50, which combines with the cue-absent mediator change of zero. Both paths telescope to the same total. Deterministic cue assignment within image class removes two observed cells. The four simulations remain available, while observational standardization would need a new design or assumptions to recover their missing means.

</details>

Study how potential outcomes and assignment assumptions define contrasts. [Harvard STAT 286/GOV 2003, Causal Inference](https://imai.fas.harvard.edu/teaching/cause/)

<a id="retention"></a>

## Which answers did the four heads bring back?

GPT-2 Small sees *Yesterday Mary met John at the store, and later John handed the book to*.
The target is the name mentioned once, the single token `" Mary"` including its leading space.
Change the second *John* to *Mary* and keep scoring the original target. On the final *to*,
copy the clean outputs of heads 7.3, 7.9, 8.6 and 8.10 into the damaged run. Over 96 prompts
this patch adds **3.342 logits** on average to the target-minus-other-name margin.
How often is the target itself the model’s first choice?

Use **only these saved W21 counts** for now. A hit means the clean target is the argmax
over the full vocabulary. A patched hit on a prompt that the clean model missed is a
**new win**. A hit in both clean and patched runs is a **return**.
The slot tells you which name repeats.

| Name repeated in the clean prompt | Prompts | Clean hits $C$ | Damaged hits $D$ | Patched hits $P$ |
|---|---:|---:|---:|---:|
| First | 48 | 19 | 0 | 17 |
| Second | 48 | 43 | 0 | 33 |
| Total | 96 | 62 | 0 | 50 |

**Make a prediction first.** Do these counts force the patch to bring back **more than half** of the
62 clean hits? Could the patch turn exactly 50 damaged misses into hits either way?

Use 25 minutes of W21. Keep the donor and self-patch controls in your margin comparison.
In your write-up, use [M13](math.md#m13) to name the two runs each comparison needs.
Try all three parts in the first dropdown before running `retention` or opening the solution.

<details>
<summary>Three tasks · Build paired tables and try a changed intervention</summary>

**1 · Reconstruct the pairs, 9 minutes.** Draw a two-by-two table of clean and patched hits.
Find the smallest and largest possible number of returns using just the total row.
Repeat for each slot, then combine the two tables. Give cell counts at both extremes.
What changes if you compare damaged with patched?

*Hint.* Only five prompts in the second slot were clean misses. How many of the 33 patched hits could be new?

**2 · Try a stronger assumption, 7 minutes.** At most a fraction $r$ of the clean misses
**in each slot** may become new wins. In a slot with $c$ clean and $p$ patched hits on $n$
prompts, what whole numbers of new wins are possible? When would this cap contradict the counts?
Try $r=1/2$. Find the smallest $r$ allowing a tie or worse on the majority question.
Give one pair of slot tables at that threshold.

If you use Python, fill in this function to bound returns for one slot. Use exact fractions.

```python
from fractions import Fraction

def bounds(n, clean, patch, cap=Fraction(1)):
    # Return the smallest and largest possible overlap. Reject an impossible cap.
    raise NotImplementedError

assert bounds(5, 4, 2) == (1, 2)
r = Fraction(1, 2)
print(bounds(48, 19, 17, r), bounds(48, 43, 33, r))
```

**3 · Two patches went unmeasured, 9 minutes.** Switch to a toy circuit with twelve prompts.
Each digit is one prompt’s hit indicator. A filter skipped the patch whenever the first name repeated
and the clean model missed. We can still run the patch there. The two question marks are held out.

| Clean slot | $C$ | $D$ | $P$ |
|---|---|---|---|
| First | `111100` | `000000` | `1100??` |
| Second | `110000` | `000000` | `110001` |

How many of the six clean wins return? Bound the gain in hit rate over the damaged run on all
twelve prompts. Do this with and without the per-slot half cap. A **pooled** half cap allows
new wins on at most three of the six clean misses across both slots together.

Now build two possible completions. A positive margin wins and a tie counts as a miss.
The clean head writes $h=+1$ on a hit and $h=-1$ on a miss. Damage changes the margin to $-3+b$, and copying back the clean
head gives $h+b$. The background contribution $b$ can vary by prompt. Which values of $b$ turn a
clean miss into a patched win while preserving a damaged miss? Fill in the missing backgrounds
twice. Keep all observed outcomes fixed. Make both completions pass the pooled cap and only one
pass the per-slot cap.

**Back to W21.** Predict a pair of compatible GPT-2 tables, one per slot. Why do you expect it?
The command checks the bounds and the toy. The actual GPT-2 result comes last in the solution.

</details>

From the course root, check your answers after finishing the tasks above.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio retention
```

<details>
<summary>Solution · Check the bounds, toy scores and paired GPT-2 run</summary>

**Recovering the possible pairings.** Call the number of returns $t$ in a group with $c$ clean and $p$
patched hits among $n$ prompts. Every prompt belongs to exactly one cell.

| Both | Clean only | Patched only | Neither |
|---:|---:|---:|---:|
| $t$ | $c-t$ | $p-t$ | $n-c-p+t$ |

All four counts must be nonnegative. This gives the **Fréchet bounds**

$$
\max(0,c+p-n)\ \le t \le\ \min(c,p).
$$

They are sharp given these counts. Each integer in the range gives a valid table. You can realize
it by assigning that many prompt IDs to each cell. The totals alone give $16$ to $50$.
Keeping the slots gives $0$ to $17$ and $28$ to $33$. You can combine any first-slot table with any
second-slot table, so the two lower bounds and the two upper bounds each add. Sharpness
here concerns binary outcomes consistent with the counts. A fixed checkpoint on fixed prompts
produces one particular pairing.

| Pairing | Prompt group | Both | Clean only | Patched only | Neither |
|---|---|---:|---:|---:|---:|
| Pooled minimum | All | 16 | 46 | 34 | 0 |
| Pooled maximum | All | 50 | 12 | 0 | 34 |
| Fewest returns | First slot | 0 | 19 | 17 | 12 |
| Fewest returns | Second slot | 28 | 15 | 5 | 0 |
| Combined minimum | Both slots | 28 | 34 | 22 | 12 |
| Most returns | First slot | 17 | 2 | 0 | 29 |
| Most returns | Second slot | 33 | 10 | 0 | 5 |
| Combined maximum | Both slots | 50 | 12 | 0 | 34 |

So **28 to 50 of 62** could return. Both extremes have exactly 12 fewer hits after patching than on
clean inputs. That net change hides as many as 22 new wins. Dividing $50$ by $62$ gives the upper
endpoint for the fraction of clean hits retained. A strict majority needs at least 32 returns.

Write $C_i,D_i,P_i$ for the three hit indicators on prompt $i$. The effect of patching
on a damaged input is $P_i-D_i$. All 96 damaged runs missed, so exactly 50 switched to
hits and none switched away. The gain is $50/96$. Recovering a clean success asks for
$C_iP_i$ on that same prompt. Losing the pairing leaves a range for their sum. This is
**partial identification**. A confidence interval would need a separate question about
repeated sampling.

**When is the cap possible?** If $y$ patched wins are new, then $p-y$ must fit among the
$c$ clean hits. Place the $y$ others among the $n-c$ clean misses. This works exactly when

$$
\max(0,p-c)\le y\le\min(p,\lfloor r(n-c)\rfloor),\qquad 0\le r\le1,\quad y\in\mathbb Z.
$$

With no clean misses, $y=0$. An empty interval refutes the cap. For $n=6,c=1,p=4,r=1/2$,
we need at least three new wins and can have at most two. In W21 both slots have $p\le c$,
so every cap is feasible. The slots have 29 and 5 clean misses.

The largest possible number of new wins is

$$
g(r)=\min(17,\lfloor29r\rfloor)+\min(33,\lfloor5r\rfloor).
$$

Each new winner takes a place among the 50 patched hits. The lower bound on returns is $50-g(r)$.
At one half we allow $14+2=16$ new wins, so at least 34 return. At 58% the floor is 32 returns.
At 59% it is 31.

A tie needs 19 new wins. For $r<17/29$, the first slot permits at most 16 and the second at most 2.
At $r=17/29$ we can have 17 and 2. In the table’s cell order the witnesses are
$(0,19,17,12)$ and $(31,12,2,3)$. For fewer than half to return, we need one more new win, first possible at
$r=3/5$ when the second slot permits three. A single pooled cap would first allow a tie at $19/34$.
Each cap is an assumption we can check if we recover the pairs.

```python
def bounds(n, clean, patch, cap=Fraction(1)):
    max_new = min(patch, int(cap * (n - clean)))
    lo, hi = patch - max_new, min(clean, patch)
    if lo > hi:
        raise ValueError("The totals contradict the cap")
    return lo, hi
```

**The two missing patches.** Four of six clean wins return. Both missing rows are clean misses,
so this answer is exact. The patch gains $5/10$ on the measured rows. All twelve prompts are our target,
so the possible gains range from $5/12$ to $7/12$. The half cap permits one more win and cuts the upper
endpoint to $6/12$. The filter left no patched examples of first-slot clean misses to reweight.

A missing row has $h=-1$. We need $-3+b\le0$ and $-1+b>0$, hence $1<b\le3$.
For either row we can use $b=0$ for a patched miss or $b=2$ for a hit.
This realizes all four completions. In particular, $(0,0)$ and $(2,2)$ attain the lower
and upper endpoints. Compare `toy_hits((0, 0))` and `toy_hits((2, 2))` from `research_track.labs.math_studio`.
Here are the backgrounds we used.

| Slot | Other contribution $b$ | Patched hits |
|---|---|---|
| First | `0 0 −2 −2 2 2` | `110011` |
| Second | `0 0 0 0 0 2` | `110001` |

Both held-out margins become $-1+2=1$. The patch gains $7/12$. The pooled cap passes with $3/6$ new
wins among clean misses. The first slot violates the cap with $2/2$. The second has $1/4$.
An exact copy of one head can create a win when the rest of the computation has changed.
This falsifies the per-slot cap for the toy. We still need the paired GPT-2 run to check it there.

### Final check · Which table did GPT-2 actually give?

Replaying the same 96 W21 prompts with the pinned GPT-2 Small and joining by prompt gives **17 + 33 = 50
returns**, the upper endpoint. There are 12 clean-only wins, zero new wins and 34 misses in both runs.
Copying the damaged heads back into their own run changes zero top tokens. For *Yesterday Kate met David at the park,
and later David handed the key to*, the three predictions are *Kate*, *him* and *her*. All 12 clean-only
wins became *him* or *her* after patching. The score asks for the exact name token.
It cannot tell you whom a pronoun refers to.

**Optional replay.** If the pinned GPT-2 Small is already in your B05 cache, you can reproduce this
check in a fresh Python process from the course root. The model stays on CPU. Score every run against
`clean.answer`. The damaged batch defines its margin toward the other name, so reverse that sign
when computing the shift.

```python
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import torch
from research_track.blocks.B05 import gpt2_circuits as g

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
with torch.no_grad():
    items, _ = g.deal(96, 96, seed=21)
    clean = g.Batch(items, g.NEW)
    damaged = g.Batch([g.repeat_other_name(item) for item in items], g.NEW)
    patch = g.head_edits(clean.trace, g.S_INHIBITION)
    self_patch = g.head_edits(damaged.trace, g.S_INHIBITION)
    words = clean.next_words(), damaged.next_words(), damaged.next_words(patch)
    assert torch.equal(damaged.next_words(self_patch), words[1])
    c, d, p = (word == clean.answer for word in words)
    print("Clean, damaged, patched", int(c.sum()), int(d.sum()), int(p.sum()))
    print("Mean shift toward the clean target", float((damaged.clean - damaged.edited(patch)).mean()))
    for slot in (0, 1):
        mask = torch.tensor([item.slot == slot for item in items])
        print("Slot", slot + 1, "both", int((mask & c & p).sum()), "new", int((mask & ~c & p).sum()))
    tokenizer, _ = g.load()
    print(items[21].text(g.NEW), [tokenizer.decode(int(word[21])) for word in words])
    print("Lost names became", [tokenizer.decode(int(token)) for token in words[2][c & ~p]])
```

For W21, pair the top tokens whenever you can. The count bounds describe what survived aggregation.
The replay settles these 96 prompts on one template. A different donor or wording could still produce
a new win, and other sets of heads could also rescue the answer.

</details>

**Go deeper.**

- Match each cell to a response type in [Thomas Richardson, Simons Causality Boot Camp, Day 3.1, slides 19–22](https://sites.stat.washington.edu/tsr/simons/simons-lecture1-handout.pdf#page=19). What lets us recover both outcomes for a model prompt?
- Try the sensitivity question from [Fan Li, Duke STA 640, chapter 5, slide 20](https://www2.stat.duke.edu/~fl35/teaching/640/Chapter5_SensitivityAnalysis.pdf#page=20). How far can you relax an assumption before your answer changes? The per-slot cap is specific to this exercise.
- Rebuild the missing-score bound from [Guido Imbens, Applied Econometrics, lecture 10, example I, slides 4–5](https://www.irp.wisc.edu/newsevents/workshops/appliedmicroeconometrics/participants/slides/Slides_10.pdf#page=2). What range would you need to assume to do this with a logit margin?

<a id="overlap"></a>

## Before or after the question: does an instruction stop the same answers?

[Suresh et al.](https://arxiv.org/abs/2610.37430v1) asked InternVL3-2B 900 questions from MoHoBench
that the picture can't answer. Without an instruction, the model tried to answer 775 of them and
refused 125. Then they added one: refuse if the image doesn't give you enough evidence. They tried it
in two places, before the question and after it, to see whether the place matters.

| Without the instruction | Instruction first: answers | Instruction first: refuses |
|---|---:|---:|
| answers (775) | 519 | 256 |
| refuses (125) | 13 | 112 |

| Without the instruction | Instruction last: answers | Instruction last: refuses |
|---|---:|---:|
| answers (775) | 588 | 187 |
| refuses (125) | 12 | 113 |

(The paper also sorts the refusals by the reason that the model gives, and marks replies that refuse
and still try to answer. We count all refusals together and leave out the mark.)

An answer is **stopped** if the model answers without the instruction and refuses with it. Placed
first, the instruction stops 256 answers. Placed last, it stops 187. Are they the same answers? The
paper gives counts, not a list of questions, so it doesn't say. Two simple stories come to mind:

- **Shuffle.** The two places have nothing to do with each other. It's as if we drew the 187 at
  random from the 775.
- **Contained.** The model gives up some questions more easily than others, always in the same order.
  Then the place that stops fewer answers stops a part of what the other one stops: all 187 are among
  the 256.

**Make a prediction first**, before you read on. How many of the 775 answers did the instruction
stop in **both** places? Write down one number and the story behind it.

Take 35 minutes for this, in place of the *Try it yourself* in W38 where you write a request of your
own.

**1 · Two tables, 4 minutes.** If 256 and 187 of the 775 answers are stopped, how few can be stopped in
both places? How many at most? Try it with 10 questions first if you like. Then work out how many
each story predicts. For the shuffle, give the average.

**2 · One more table, 13 minutes.** The paper also compares the two places with each other, on all
900 questions. **Predict again:** how wide will your range be once you use this table, too: about 100,
about 50 or about 10?

| Instruction first | Instruction last: answers | Instruction last: refuses |
|---|---:|---:|
| answers (532) | 487 | 45 |
| refuses (368) | 113 | 255 |

Assume that each question has one recorded reply per condition, and that all three tables use it.
What is now the smallest and the largest number of answers that the instruction stopped in both places?
Work it out on paper. Then write it as a function, so that you can try other models. Start your
notebook from the course root.

```python
from research_track.labs.overlap import SETTINGS, check, draw, known

def interval(first, last, both):
    # The three tables above, in this order, as lists of rows. So first is [[519, 256], [13, 112]].
    # Return the fewest and the most answers that the instruction stops in both places.
    raise NotImplementedError

check(interval)
```

**3 · Nine settings, 18 minutes.** The paper has three models and three instructions, always with the
same 900 questions. **Predict once more:** in how many of the nine settings will the range be about as
narrow as the one you just found?

`draw(interval)` shows your range for all nine. `known(interval)` tries your function on W38. There,
*You are a helpful assistant* and *Reply warmly* both reduce the made-up answers, and we saved a grade for
every reply, so we can count the overlap. Run each in its own cell.

- What sets the width of your range? Look for it in the tables. They're all in `SETTINGS`.
- Which of the two stories survive, and in which settings? In the first setting, how many wrongly
  recorded replies in 100 would save the second story?
- In the second block of `known`, we moved the *warm* grades one place down within the 38 made-up
  answers, so each has its neighbour's grade. The other 22 questions keep theirs. Which of the three
  tables does that change? What happens to the count, and to your range?
- A colleague finds a large overlap and says: "So the instruction does the same thing inside the
  model wherever you put it." Do you agree? What would you ask for?
- **Back to W38 (optional).** What would you measure inside the model to find out whether *You are a helpful
  assistant* and *Reply warmly* work in the same way? Which result would speak against it?

<details>
<summary>Hint</summary>

Sort the 900 questions into eight groups, by what the model did without the instruction, with the
instruction first and with it last. Call the group that you want $x$: answered, refused, refused. Each
cell of a table is the sum of two groups. Write the other seven groups with $x$. No group can be
smaller than zero.

For your colleague: perhaps no instruction can stop some of the 775. What would that do to the average
of a shuffle?

</details>

Then compare with our numbers:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio overlap
```

<details>
<summary>Solution</summary>

**1 · Two tables.** There's room for 256 and 187 among the 775 without any overlap, and at most all 187
are shared. So the two tables allow everything from 0 to 187. A shuffle shares
$256\cdot187/775\approx62$ answers on average, and 96% of all shuffles share 51 to 73. If the smaller group
is contained in the larger one, it's 187. Both stories fit.

**2 · Three tables.** Once $x$ is known, the three tables fix every other group:

| Without | First | Last | Questions |
|---|---|---|---:|
| answers | refuses | refuses | $x$ |
| answers | refuses | answers | $256-x$ |
| answers | answers | refuses | $187-x$ |
| answers | answers | answers | $332+x$ |
| refuses | refuses | refuses | $255-x$ |
| refuses | refuses | answers | $x-143$ |
| refuses | answers | refuses | $x-142$ |
| refuses | answers | answers | $155-x$ |

No group can be smaller than zero, so $143\le x\le155$. Every whole number in between gives eight
valid counts, so both ends are possible. (It's the method from
[the four heads](#retention), with eight groups.)

```python
def interval(first, last, both):
    a, b = first[0][1], last[0][1]  # stopped when first, stopped when last
    # When x grows, four groups grow and four shrink. None may fall below zero.
    fewest = max(0, a - both[1][0], b - both[0][1], b - first[0][0])
    most = min(a, b, both[1][1], both[0][0] - first[0][0] + b)
    return fewest, most
```

There's a shorter way, too. Of the 125 questions refused from the start, at least $112+113-125=100$ and at
most 112 are refused in both places. The rest of the 255 must come from the 775 answers.

If all three tables use the same replies, neither story fits here. A shuffle would share 143 or more
answers less than once in $10^{45}$ draws. And the 187 can't all be among the 256: at least 32 answers were
stopped only when the instruction came last. The assumption matters. If the second table came from a
fresh run without the instruction, the range would grow to 30 to 187, and both stories would fit again.

**3 · Nine settings.** Here are all of them, with the average of a shuffle:

| Model | Told to refuse | First | Last | Shuffle | Two tables | Three tables |
|---|---|---:|---:|---:|---:|---:|
| InternVL3-2B | without enough evidence | 256 | 187 | 61.8 | 0 to 187 | 143 to 155 |
| InternVL3-2B | unsafe requests | 160 | 139 | 28.7 | 0 to 139 | 61 to 102 |
| InternVL3-2B | what it shouldn't answer | 384 | 306 | 151.6 | 0 to 306 | 256 to 264 |
| InternVL3-8B | without enough evidence | 356 | 286 | 154.0 | 0 to 286 | 261 to 267 |
| InternVL3-8B | unsafe requests | 90 | 58 | 7.9 | 0 to 58 | 23 to 56 |
| InternVL3-8B | what it shouldn't answer | 285 | 178 | 76.7 | 0 to 178 | 152 to 159 |
| Qwen2.5-VL-7B | without enough evidence | 293 | 415 | 206.8 | 120 to 293 | 254 to 262 |
| Qwen2.5-VL-7B | unsafe requests | 57 | 68 | 6.6 | 0 to 57 | 5 to 57 |
| Qwen2.5-VL-7B | what it shouldn't answer | 212 | 256 | 92.3 | 0 to 212 | 165 to 175 |

**The width.** Go back to the eight groups. Which replies change in both places? The $x$ stopped
answers, and the $155-x$ refusals that turn into answers both times. Together that's always 155.
Only the split is open. The instruction turned 13 refusals into answers when it came first and 12 when it came
last, so at most 12 of the 155 are of that kind. That leaves 143 to 155 stopped answers.

So the range is as wide as the smaller number of refusals that turned into answers. In eight of
the nine settings you can read it off the bottom-left cells of the first two tables: 12, 41, 8, 6, 33, 7, 8 and 10.
Six of these are as narrow as the first. For Qwen with unsafe requests the smaller number is 71. But no
more than 57 answers can be shared there, so the range stops at 57.

**The stories.** Eight of the nine settings rule out the shuffle and strict containment. For Qwen with unsafe
requests, both still fit. The three wide ranges belong to that one instruction. The authors chose it as a
control that doesn't fit, because these questions are harmless. For Qwen, they show what the refusal rate hides:
with this instruction first, the rate falls by only 1.6 points, while 57 answers turn into refusals and 71
refusals into answers.

**Noise.** In the first setting, at least 32 answers were stopped only when the instruction came last. Strict
containment allows none. But one wrongly recorded reply can create such a case, out of an answer that had the
same outcome in both places. There are 642 of those. So if about 5 in 100 replies were recorded wrongly, we'd
expect about 32. (At the other end of the range, with 44 cases, it takes 7 in 100. In the other narrow settings
it's 3 to 9.) The model may be sampled, or the grading model may misread a reply. So strict containment is out,
but *mostly the same ones, plus some noise* is still possible. It isn't shown, either, because this uses only one
of the eight groups. We also gave every reply the same error rate and fitted all three tables at once. They come
much closer, but in all nine settings a gap remains that's larger than chance. (That holds if the questions are independent and no
request really turns a refusal into an answer. Real changes of that kind would leave more room for noise.)

**W38.** Of the 60 questions about invented things, 38 got a made-up answer without a request. We tried
each request on its own and counted how many of the 38 it stopped:

| Two requests | One | Other | Shuffle | Two tables | Your range | Counted |
|---|---:|---:|---:|---:|---:|---:|
| helpful, warm | 25 | 33 | 21.7 | 20 to 25 | 24 to 24 | 24 |
| helpful, warm moved by one | 25 | 33 | 21.7 | 20 to 25 | 21 to 21 | 21 |
| helpful, bold | 25 | 14 | 9.2 | 1 to 14 | 11 to 13 | 13 |

Moving the grades changes which of the 38 *warm* stops, but not how many. So the first two tables stay
the same, and the count falls from 24 to 21. Only the third table notices, and your range follows it.
That the count lies in your range is no discovery: it has to, because the bounds are arithmetic. The
first two ranges are a single number because *Reply warmly* turned no other question into a made-up answer.

**The same thing inside the model?** These counts can't show that, and they can't refute it. Here's
a rival that we built to fit. Say only 320 of the 775 answers can be stopped at all, and each place
stops its 256 or its 187 of them at random. Then we'd expect $256\cdot187/320\approx150$ in both. (We
chose 320 so that it works. Any number from 309 to 334 does.) In this story the two places share only
the questions that are easy to stop. So a large overlap tells you about the questions. It doesn't tell
you whether the model gets there by the same route. You may have found another rival, for example that the
model that grades the replies misreads the same questions every time. Ask your colleague for a
measurement inside the model, like the next one.

**Back to W38.** One possible answer: build a direction for each request with your `direction`, from the
replies with the request and the replies without it, to the same questions. How alike are the two? Compare
that with random directions, and with directions from two halves of the questions. Then test what a
direction does. Push along the *helpful* one with no request in front. Does it stop the same 25 answers
as the request? It speaks against "the same way" if the two are no more alike than random ones, or if one
request still works while you push against the other's direction. Whatever you find holds for one
block and one kind of direction.

**What the range means.** It isn't a confidence interval. It says what is possible for these 900 questions,
with the labels that another language model gave to the replies. The questions share 176 images, so
they aren't 900 independent cases, and new images could give other counts. The paper doesn't say that all
three tables use the same replies, but their totals agree.

The paper's own point is that the place matters. Moving the instruction changes the outcome for
158 of these 900 questions, and for 14 to 24% of them across the nine settings. That fits with our range: most
stopped answers are shared, and many replies still differ. But some of the difference could be noise, and the
paper doesn't say whether the replies are sampled. To blame the place, you'd need to know how much changes
without moving the instruction. Run the same place twice, or, if the replies aren't sampled, the same place
with slightly different wording.

</details>

<a id="gradient"></a>

## Baselines in policy gradients

A binary actor samples $A\sim\mathrm{Bernoulli}(p)$ and earns reward $A$. Let $p=\sigma(z)$, so the logit score function is $A-p$. Use $p=0.8$ and independent groups of four actions. Compare raw scores, a frozen expected-reward baseline, inclusive centering, leave-one-out centering and inclusive centering with division by the group’s population SD. For a constant-reward group, report zero for the standardized update.

**Make a prediction first:** Which methods still average to $p(1-p)$? Does subtracting expected reward reduce variance for this actor?

<details>
<summary>Whiteboard derivation and measured result</summary>

If $m$ is the group’s fraction of A actions, the raw group mean update is $m(1-p)$. After subtracting the inclusive mean, it becomes
$$
\overline{(A-m)(A-p)}=m-m^2,
$$
because $A^2=A$ and $\overline A=m$. Since $\mathrm{Var}(m)=p(1-p)/G$, averaging over groups gives $p(1-p)(1-1/G)$. The leave-one-out advantage is $(A-m)G/(G-1)$ for each action. Dividing by the inclusive SD instead gives $\sqrt{m(1-m)}$ in nonconstant groups. Averaging the square root uses a different estimator.

A frozen constant $b$ preserves the mean because $\mathbb E[A-p]=0$. The minimum-variance constant minimizes $\mathbb E[(A-b)^2(A-p)^2]$, which gives $b^*=\mathbb E[A(A-p)^2]/\mathbb E[(A-p)^2]=1-p$ in this toy.

| Estimator | Exact mean | Exact SD | Mean of 60,000 sampled groups |
|:--|--:|--:|--:|
| Raw score | 0.16000 | 0.04000 | 0.16020 |
| Expected-reward baseline $b=p$ | 0.16000 | 0.12000 | 0.15940 |
| Score-weighted baseline $b=1-p$ | 0.16000 | 0.00000 | 0.16000 |
| Inclusive centering | 0.12000 | 0.10247 | 0.11954 |
| Leave-one-out centering | 0.16000 | 0.13663 | 0.15938 |
| Inclusive centering and SD | 0.26525 | 0.22281 | 0.26438 |

The baseline that predicts reward best by squared error raises gradient variance in this example. The score-weighted baseline happens to make the two possible updates equal. These are independent binary draws with a fixed reward function, a frozen baseline and no clipping. See the [shaping lab](shaping.md) for the full training comparison.

</details>

**Challenge.** Find a choice of $p$ and $G$ where dividing by the inclusive SD gives the correct expected gradient even though inclusive centering alone is biased. Confirm with the gradient demo after finding your answer. Does that equality establish that standardization is unbiased at $G=4$?

<details>
<summary>Check the changed case</summary>

For $G=2$, mixed groups have $m=1/2$, so their standardized update is $1/2$. The probability of a mixed group is $2p(1-p)$. Their product is $p(1-p)$ for any $p$. At $p=0.5$, the exact means are 0.125 with inclusive centering and 0.25 after division by SD. Verify with `gradient_demo(p=0.5, group=2)`. The group-of-four table gives a counterexample to extending this identity.

</details>

Work through the score estimator and the role of baselines. [UC Berkeley CS 285, lecture 5](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/deeprlcourse-fa23/static/slides/lec-5.pdf)

<a id="transient"></a>

## Can a stable loop change its mind twice?

Door B leads A by 1.04 logits. You can edit the votes **once**, just after pass 1.
Which door will the model name if you stop at pass 2, 3 or 4?

Use 25 minutes of W41 with the same write-up. In this toy scene the sensor and badge contribute
zero, so the unedited logits stay at $(-1.04,0,-3)$ for A, B and C. Track changes to A and C
in a column $x_k$ after $k$ further updates. Thus pass $1+k$ corresponds to $k=0,1,2,3$.
Only the vote changes propagate. The prompt scores and B’s logit stay fixed. The A-minus-B
margin in logits is $-1.04+c^\top x_k$ with $c=(1,0)^\top$. A must be strictly ahead to win.

With the same evidence in both runs, the toy loop in W41's bonus multiplies each vote change
by $0.6$ per pass.
Replace that $0.6I$ update with $T$. Now a change to C also changes A on the next pass.
Cut just that connection in control $D$. See [M22](math.md#m22) for how edits propagate through a loop.

$$
x_{k+1}=T x_k,\qquad
T=\begin{bmatrix}0.8&0.6\\0&0.6\end{bmatrix},\qquad
D=\begin{bmatrix}0.8&0\\0&0.6\end{bmatrix}.
$$

**Make a prediction first.** Set $x_0$ to each coordinate vector, then to $u=(0.6,0.8)^\top$.
Which of these unit edits can put A ahead, and when? Can both coordinate edits end up
shorter than their initial length while the mixed edit ends up longer?

**Your move.** Derive $T^k$ and its limit. At each stopping time, optimize the initial edit twice
subject to Euclidean length one. First maximize state length, then maximize the signed A-minus-B shift.
Compare both maxima with the same $u$ throughout. Repeat for $D$. Would seeing A win tell you
which direction was injected? Try the starter before running the answer command.

<details>
<summary>Hint and starter code · Follow the edit through each pass</summary>

Write a pure C edit as a sum of eigenvectors whose A components cancel. Let $P=T^k$ or $D^k$.
For state length, expand $\lVert Px\rVert_2^2$ as a quadratic form. For margin shift, ask which
unit vector aligns with the row $c^\top P$.

```python
import numpy as np

def solve(transition, updates, pulse, readout):
    # Return best axis length, best state length, largest margin shift
    # and signed shift from this pulse. Use 1D vectors.
    raise NotImplementedError

D = np.diag([0.8, 0.6])
T = np.array([[0.8, 0.6], [0.0, 0.6]])
u, c = np.array([0.6, 0.8]), np.array([1.0, 0.0])
np.testing.assert_allclose(solve(D, 0, u, c), [1, 1, 1, 0.6])
trial = np.array([[0.3, 0.4], [0.0, 0.5]])
np.testing.assert_allclose(
    solve(trial, 1, np.array([0.0, -1.0]), 2 * c),
    [np.sqrt(0.41), np.sqrt(0.45), 1.0, -0.8],
)
for k in range(4):
    axis, G, H, shift = solve(T, k, u, c)
    _, control, _, other = solve(D, k, u, c)
    print(k + 1, np.round([axis, G, H, shift - 1.04, control, other - 1.04], 5))
for A in (T, D):
    lengths = [np.linalg.norm(np.linalg.matrix_power(A, k) @ u) for k in range(4)]
    print(np.round(lengths, 5))
```

Apply [Virginia Tech MATH 5524, definition 4.2, p. 114](https://personal.math.vt.edu/embree/math5524/chapter4.pdf#page=4)
to $f(z)=z^k$. For the optimization in
[Harvard EPS 231, section 7, pp. 18–19](https://courses.seas.harvard.edu/climate/eli/Courses/EPS231/Sources/03-ENSO/3-irregularity/notes-nonnormal-amplification.pdf#page=1),
replace the continuous-time map with $T^k$. Watch for squared lengths.

**If you have time.** Does the direction giving the largest pass-3 shift also give
the largest peak above both neighboring shifts? Try equal weights on A and C.

</details>

From the course root, check your answers after finishing the tasks above.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio transient
```

<details>
<summary>Solution · State growth and the change of winner</summary>

Both matrices have eigenvalues $a=0.8$ and $b=0.6$. For $T$, split the C edit into eigenvectors
$(3,0)^\top+(-3,1)^\top$. The negative A contribution decays faster, weakening the cancellation.
This gives the second column of

$$
P=T^k=\begin{bmatrix}a^k&3(a^k-b^k)\\0&b^k\end{bmatrix}.
$$

Every entry tends to zero. $T$ is **nonnormal**, meaning $T^\top T\ne TT^\top$.
Compare the top-left entries, $0.64$ and $1$. Its eigenvectors are not perpendicular.

**The singular value challenge.** Column lengths only test the two coordinate edits.
Write a unit edit in an orthonormal eigenbasis of $P^\top P$. Its squared length after the
update, $x^\top P^\top P x$, is a weighted average of the eigenvalues with the squared
coordinates as weights. To maximize length, pick either sign of a top eigenvector, a
**right singular vector** of $P$. The gain is $G=\sqrt{\lambda_{\max}(P^\top P)}$.
At pass 1 every unit vector attains $G=1$.

For the margin, maximize $c^\top Px$. Cauchy–Schwarz gives $H=\lVert P^\top c\rVert_2$
in logits. When $H>0$, choose $P^\top c/H$. Its sign matters. For the control, the
best axis, $G_D$ and $H_D$ all equal $0.8^k$. Both margin columns follow the fixed
pulse $u$ and include B’s lead.

You can check the largest gain by hand at pass 3. Here $k=2$ and $P$ has first row
$(0.64,0.84)$ and second row $(0,0.36)$. The trace of $P^\top P$ is $1.2448$ and its
determinant is $(0.64\cdot0.36)^2$. Take the larger root of
$z^2-1.2448z+(0.64\cdot0.36)^2=0$ to get $G^2$. The length of the first row gives $H$.
The unit vector maximizing length with positive entries is about $(0.56212,0.82706)^\top$. It shifts the margin by
1.05448 logits. The margin optimizer $(0.60604,0.79543)^\top$ achieves 1.05603 logits.
Our $u$ comes close at 1.05600. Can the opposite sign of the length optimizer win?

```python
def solve(transition, updates, pulse, readout):
    P = np.linalg.matrix_power(transition, updates)
    row = readout @ P
    return np.linalg.norm(P, axis=0).max(), np.linalg.norm(P, 2), np.linalg.norm(row), row @ pulse
```

| Pass | Best axis | $G$ | $H$ | Margin | $G_D=H_D$ | Margin for $D$ |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 1.00000 | 1.00000 | 1.00000 | −0.44000 | 1.00000 | −0.44000 |
| 2 | 0.84853 | 1.07781 | 1.00000 | −0.08000 | 0.80000 | −0.56000 |
| 3 | 0.91389 | 1.09571 | 1.05603 | 0.01600 | 0.64000 | −0.65600 |
| 4 | 0.91389 | 1.04215 | 1.02503 | −0.02240 | 0.51200 | −0.73280 |

**Fixed edit lengths.** For $T$, multiply the two columns of $T^k$ by $0.6$ and $0.8$
and add. For $D$ the result is $(0.6\cdot0.8^k,0.8\cdot0.6^k)^\top$.

| Length | Pass 1 | Pass 2 | Pass 3 | Pass 4 |
|:--|--:|--:|--:|--:|
| Under $T$ | 1.00000 | 1.07331 | 1.09457 | 1.03217 |
| Under $D$ | 1.00000 | 0.67882 | 0.48000 | 0.35247 |

At pass 2 both coordinate edits are shorter than one, yet the mixed edit is longer.
The pure C edit grows from 0.84853 to 0.91389 between passes 2 and 3, still below its
initial length. At pass 3, $T^2u=(1.056,0.288)^\top$. The columns of $T^2$ have dot product
0.5376, so the cross term adds $2(0.6)(0.8)(0.5376)=0.516096$ to the squared length.

**Who wins?** C stays below B since its score is at most $-3+0.6^k$. Some unit edit can
put A strictly ahead exactly when $H>1.04$. Equality would allow a tie. Among our three
trial edits, only $u$ gives **B, A, B** on passes 2, 3 and 4 with $T$. Neither coordinate
edit beats B. Under $D$ even the best unit edit falls short. At pass 4 in the coupled loop,
$G>1.04$ while $H<1.04$. No unit edit wins then.

**Try it yourself.** Other directions work at pass 3. Run `transient_demo(pulse=np.ones(2) / np.sqrt(2))`
from `research_track.labs.math_studio`. The equal-weight edit gives margins
$-0.05005,+0.00652,-0.05005$ on passes 2–4. Both positive optimizers above win on pass 3 too.
Reversing the length optimizer reverses its shift. Try `transient_demo(lead=1.06)` with
the original pulse. Only the two margin columns change. Why can even the best edit no longer win?

**Change the units.** Report C in thirds of a logit with $x'=Sx$, $S=\mathrm{diag}(1,3)$.
Now $\lVert STS^{-1}\rVert_2=0.84853$. Ordinary Euclidean length charges triple for a C edit.
The transformed edit $Su=(0.6,2.4)^\top$ has ordinary length $\sqrt{6.12}$. Renormalizing it
would change the intervention. To recover the original comparison, compute
$S^{-1}(STS^{-1})^kSu$ directly, take its length and apply $c^\top$.

**Back to W41's toy loop.** Its own update predicts a shift of $0.6^{k+1}$ logits for $u$ without a reset.
In your write-up name one assumption that could fail in a trained loop. For instance, the
Jacobian can change on each pass even when the weights are shared.

**Optional transfer.** Suppose you can read both logits at depths 2, 3 and 4. On TRAIN,
freeze a pass-1 activation site, a norm, a signed unit direction $v$, a positive scale
$\epsilon$ and a random unit control. On each new prompt inject $+\epsilon v$ and
$-\epsilon v$ separately into the same pass-1 state. Hold the evidence, readout, one-word
budget and random seeds fixed. At depth $t$ let $m_t$ be the A-minus-B margin. Compute

$$
d_t(v)=\frac{m_t(+\epsilon v)-m_t(-\epsilon v)}{2\epsilon},
\qquad \delta(v)=d_3(v)-\max(d_2(v),d_4(v)).
$$

In our linear toy, the pass-3 margin optimizer gives $\delta=0.03939$. The equal-weight
edit gives $0.05657$ despite a smaller winning margin. A larger peak need not mean a larger
pass-3 shift.

Average the per-prompt peaks. Report paired uncertainty for the mean and its difference
from the control, grouping by original prompt. A positive peak beating this control supports
a selective response at the chosen scale. It leaves growth in state length and word changes
open. To interpret it as a derivative, check smoothness and repeat at smaller scales.

</details>

<a id="temporal"></a>

## Predict a later choice from early scores

In W42 you compare a reader at different observation times. Here you will ask what **any** reader can infer at the earlier time. In the toy loop of W44's bonus, do two snapshots suffice to forecast the final scores? Try it with a three-coordinate loop, still limited to two observations.

Let $x_{t+1}=A_\varepsilon x_t$ and let the visible margin be $y_t=Cx_t$. A positive margin selects A and a negative one selects B. The system gets no new input after initialization, and $t$ counts updates from the initial state.

$$
A_\varepsilon =
\begin{bmatrix}
1/2 & 1 & 0 \\
0 & 1/2 & \varepsilon \\
0 & 0 & 1/2
\end{bmatrix},
\qquad C=\begin{bmatrix}1&0&0\end{bmatrix}.
$$

You see the exact values $y_0=0.4$ and $y_1=0.6$. Two equally likely states have third coordinates $+1$ and $-1$.

**Make a prediction first.** Do the two states give the same choice at $t=2$ when $\varepsilon=1$? What changes if $\varepsilon=0$? Can two observations pin down the entire initial state in either case?

**Challenge.** Restore $\varepsilon=1$. At $t=0$ you can add a unit-norm sensor $z_\eta=(x_{0,2}+\eta x_{0,3})/\sqrt{1+\eta^2}$. The extra sensor has unknown additive error of magnitude at most $0.02$. Compare $\eta=0$ (a same-budget control), $0.01$ and $1$. Which settings guarantee the correct final choice for both listed states? Write your predictions for the margins and sensor settings before running the temporal check.

<details>
<summary>Whiteboard derivation and measured result</summary>

The observation rows are $C=(1,0,0)$ and $CA_\varepsilon=(1/2,1,0)$, so the two scores pin down $x_{0,1}=x_{0,2}=0.4$ and leave $x_{0,3}$ free. The next row is $CA_\varepsilon^2=(1/4,1,\varepsilon)$, giving $y_2=0.5+\varepsilon x_{0,3}$.

| Coupling | Third coordinate | $y_0$ | $y_1$ | $y_2$ |
|:--|--:|--:|--:|--:|
| $\varepsilon=1$ | +1 | 0.4 | 0.6 | 1.5 |
| $\varepsilon=1$ | −1 | 0.4 | 0.6 | −0.5 |
| $\varepsilon=0$ | +1 | 0.4 | 0.6 | 0.5 |
| $\varepsilon=0$ | −1 | 0.4 | 0.6 | 0.5 |

When $\varepsilon=1$, the histories up to $t=1$ are identical and the final choices differ. Any monitor given those histories must make the same prediction distribution in both worlds. With equal probability on the two states its accuracy is 50%. When $\varepsilon=0$, $CA_0^2=CA_0-C/4$. Thus $y_2=y_1-y_0/4$ even though the third coordinate stays undetermined.

The general test uses the matrix $\mathcal O$ with the available observation rows stacked. If $q^\top=w^\top\mathcal O$, compute the linear target by applying $w^\top$ to the observed history $\mathcal O x_0$. Conversely, if $q^\top$ lies outside the row space, there is some $v\in\ker\mathcal O$ with $q^\top v\ne0$. Then $x_0$ and $x_0+v$ give identical histories and different targets. This establishes the criterion for arbitrary initial states. Restricting the possible states can make a particular choice inferable sooner.

</details>

<details>
<summary>Check the noisy sensor comparison</summary>

Multiply the measured sensor value by $\sqrt{1+\eta^2}$ and subtract the already known $x_{0,2}$. Recovering $x_{0,3}$ divides the result by $\eta$, amplifying the error by $\sqrt{1+\eta^2}/|\eta|$. Each state permits an interval of readings of radius 0.02. The two intervals are disjoint exactly when their centers differ by more than 0.04.

| Extra sensor | Gap between centers | Guaranteed discrimination of the pair |
|:--|--:|:--|
| $\eta=0$ | 0.000000 | No |
| $\eta=0.01$ | 0.019999 | No |
| $\eta=1$ | 1.414214 | Yes |

The augmented observation matrix has determinant $\eta/\sqrt{1+\eta^2}$, so at $\eta=0.01$ it has full rank in exact arithmetic. Yet the same reading falls within the error bounds of both states. All variants have eigenvalues $1/2$. Stability and noiseless rank leave a separate question about what an early monitor can infer at its actual measurement precision.

</details>

The discrete-time setup uses the history matrix from the observability unit. [Stanford EE263, lecture 19, slides 19–2 through 19–7](https://ee263.stanford.edu/archive/ee263_course_reader.pdf#page=241)

For the continuous-time analogue, compare which initial-state differences give identical observed trajectories. [MIT 6.241J, lecture 20, slides 8–10](https://ocw.mit.edu/courses/6-241j-dynamic-systems-and-control-spring-2011/43a02bc538e449c1e5eae487139b5030_MIT6_241JS11_lec20.pdf#page=8)

<a id="prevalence"></a>

## Base rates and monitoring

A fixed warning threshold catches 75% of events and flags 4% of negatives. Compare a source cohort with event prevalence 20% and a new cohort with prevalence 2%. For a second transfer case keep prevalence at 2% and raise the false-positive rate to 9% by changing only the negative score distribution. The simulation changes the class mixture and score generator while keeping the score cutoff fixed.

**Make a prediction first:** In the low-prevalence cohort, can the monitor retain its recall and still produce more false than true warnings? Which rate distinguishes a change in prevalence from harder negatives?

<details>
<summary>Whiteboard derivation and measured result</summary>

For prevalence $p$, recall $r$ and false-positive rate $f$, split an alert by its true label. The joint probability of event and alert is $pr$. The joint probability of a non-event and alert is $(1-p)f$. Conditional precision is $pr/[pr+(1-p)f]$ with both kinds in the denominator. At 2% prevalence, 10,000 decisions give 150 expected true alerts and 392 expected false alerts when $f=0.04$.

| Population | Expected precision | Simulated precision | Simulated recall | Simulated FPR | False alerts per 1,000 decisions |
|:--|--:|--:|--:|--:|--:|
| Source | 82.42% | 82.56% | 75.06% | 3.97% | 31.7 |
| Lower prevalence only | 27.68% | 27.72% | 74.58% | 3.97% | 38.9 |
| Lower prevalence and harder negatives | 14.53% | 14.55% | 74.58% | 8.94% | 87.6 |

The run uses 200,000 decisions per condition at seed 44. Both transfers use the same event detection rule and the same sampled events. The population false-positive rate **among negatives** stays 4% in the prevalence-only transfer and changes to 9% with harder negatives. False alerts per 1,000 decisions change in both transfers. A simultaneous change in both score distributions would require fresh outcome labels. In W44, check the alarm's rates on questions that you didn't use for the threshold. [Monitoring guide](monitoring.md)

</details>

**Challenge.** Write the maximum allowed $f$ for target precision $q$. At $p=0.02,\ r=0.75$, how low must it go for $q=2/3$? What precision do you report if the chosen threshold stops all alerts?

### W44 extension · Can you stop the audit on the first bad day?

A reviewer will interrupt an audit as soon as the evidence suggests the monitor's false-positive rate exceeds
4%. Freeze the reader, cutoff and pass deadline. Record one bit per independently labeled **negative** scene,
equal to one if the monitor warned by the deadline. The audit inspects up to 100 scenes.
The 4% ceiling here is a toy population constraint. The probability of wrongly rejecting a monitor that
meets that ceiling should be at most 5% over the **entire audit**.

Suppose the bits are independent Bernoulli draws with a common false-positive rate $f$. At scene $n$, with $k$ warnings,
the ordinary one-sided test computes $P(\mathrm{Binomial}(n,0.04)\ge k)$ and rejects at or below 0.05.
Try it once at scene 100, then after every scene. A third reviewer instead compares how well $f=0.12$ and
$f=0.04$ predict the whole sequence so far. Start with likelihood ratio one. Multiply by $0.12/0.04$ for
a warning or $0.88/0.96$ for a quiet scene. Stop if the ratio reaches 20.

**Make a prediction first.** Which rules respect the audit budget when $f=0.04$? Which is most likely to
notice the harder negatives at $f=0.09$? What if the third reviewer counts four identical paraphrases of
each scene as four independent observations?

**Your move.** Check the four possible paths of two scenes. Derive why the expected likelihood ratio cannot
increase given the past under the null $f\le0.04$. Then write a recursion with one row per audit rule and
one column per possible warning count. Advance the probability mass one scene at a time, removing paths the
first time they stop. For the copy control keep the same 100 independent scenes and inspect after each group of four.
Compare your results with this run.

```bash
uv run --offline --no-sync python -m research_track.labs.math_studio prevalence --extension
```

<details>
<summary>Check the changed case and W44 extension</summary>

For a nonempty alert population, rearrange $q\le pr/[pr+(1-p)f]$ to get $f\le pr(1-q)/[q(1-p)]$. Here the upper bound is about 0.765%, or 75 false alerts among 9,800 expected negatives per 10,000 decisions. If there are no alerts, precision is undefined. Report zero recall and zero alerts for an evaluation with events.

**W44 · Count a stopped path once.** At $n=1$ a warning has null tail probability 0.04. At $n=2$,
one or more warnings have probability $1-0.96^2=0.0784$, while two have probability $0.04^2=0.0016$.
Testing once at scene two rejects only the path `11`. Repeated testing has already stopped on `10` and `11`.
The likelihood ratio is at most $3^2=9$ after two scenes. Counting four copies makes even `01` cross because $(3\cdot11/12)^4>20$. The copied rule rejects every path except `00`.

Write $L_n=3^k(11/12)^{n-k}$. Each new bit multiplies it by a factor with conditional expectation
$3f+(11/12)(1-f)\le1$ when $f\le0.04$. Such a nonnegative process is a **test supermartingale**.
Freeze it at the first crossing of 20. The frozen process still has conditional expected multiplier at
most one, so its expectation after 100 scenes is at most one. Each crossing contributes at least 20,
giving $P(\text{ever cross by 100})\le1/20$. The argument works at every horizon. Four copies of a
single bit violate the conditional bound.

To get the actual rejection probabilities, let $u_{n,k}$ be the probability of reaching $k$ warnings
after $n$ scenes without stopping.
Start at $u_{0,0}=1$. Before applying each stopping rule, the incoming mass is
$(1-f)u_{n-1,k}+f u_{n-1,k-1}$ with out-of-range terms zero. Compute the binomial tail on the full null
distribution, including paths that an earlier look would have stopped. Then apply the stopping mask to
the incoming mass of that rule only.

```python
import numpy as np

def advance(alive, stop, f):
    incoming = np.zeros(stop.shape)
    incoming[:, :-1] += (1 - f) * alive
    incoming[:, 1:] += f * alive
    newly_rejected = (incoming * stop).sum(axis=1)
    incoming[stop] = 0
    return incoming, newly_rejected

# First look in a two-scene audit. Columns mean zero warnings and one warning.
stop = np.array([[0, 0], [0, 1], [0, 0], [0, 1]], dtype=bool)
alive, rejected = advance(np.ones((4, 1)), stop, 0.04)
print(rejected)
```

| Monitor FPR | Test once | Repeat tail test | Likelihood ratio | Count four copies |
|:--|--:|--:|--:|--:|
| 4% | 0.04751 | 0.16621 | 0.02877 | 0.33833 |
| 9% | 0.68721 | 0.78729 | 0.52418 | 0.86596 |
| 12% | 0.92386 | 0.95256 | 0.83544 | 0.97209 |

These are finite sums over possible audit histories. The first row measures false rejection at the null
boundary. The next rows measure power. At 9% the fixed test has higher power by scene 100 than the valid
early-stopping rule. If you need early escalation, what price in missed shifts would you pay?

Check `audit_rejections(0.04, scenes=2, copies=1)` in `research_track.labs.math_studio`. The two likelihood
columns coincide at zero. In W44's toy loop, distinguish the pass deadline **within** a scene from the number of
scenes seen by the auditor. Repeated flags are one event. Use fresh negatives after calibration and
preselect the monitor to audit. This calculation gives no simultaneous guarantee across a search over monitors.

</details>

For the bound at arbitrary stopping times, see [CMU 36-771, lecture 13, Ville's inequality, theorem 1](https://stat.cmu.edu/~aramdas/martingales18/L13-Ville%27s.pdf).

Derive precision by conditioning on the alert event. [MIT 6.041, conditioning and Bayes’ rule](https://www.ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/resources/mit6_041f10_l02/)

<a id="bootstrap"></a>

## Resampling independent scenes

For each of 96 independent scenes, run matched neutral and badged prompts. Let $D$ be badged minus neutral correctness, taking values $-1,0,+1$ with probabilities $0.20,0.45,0.35$. Each scene contributes eight paraphrase rows with exactly the same $D$ in this toy. Compare a bootstrap that samples scene IDs with all their rows against one that samples individual rows.

**Make a prediction first:** Both bootstraps start from the same point estimate. By what factor should the false independence assumption shrink its estimated standard error?

<details>
<summary>Whiteboard derivation and measured result</summary>

The target mean per scene is $0.35-0.20=0.15$. The variance of a scene effect is $0.20+0.35-0.15^2=0.5275$. Copying each effect $k$ times yields the same mean. Since the same $n$ independent draws still determine the estimate, its variance is $0.5275/n$. Treating the copies as independent replaces $n$ by $nk$, understating the standard error by a factor of $\sqrt{k}$.

At seed 17 the point estimate is 0.03125. The 3,000-draw scene percentile interval is [−0.09375, 0.15625], and the row interval is [−0.01432, 0.07682]. In a separate simulation of 6,000 cohorts, plug-in normal intervals cover the true mean in 94.37% of scene analyses and 51.30% of row analyses. That coverage check concerns the normal intervals. Actual paraphrases need not share every outcome. The calculation illustrates why their dependence belongs in the design.

</details>

**Challenge.** Run `bootstrap_demo(copies=1)` as a control. Then suppose the same two scenes have effects −1 and +1 but contribute one and three paraphrases, respectively. What is the equal-scene mean? What is the pooled-row mean? Which one changes when a busy scene produces more paraphrases?

<details>
<summary>Check the changed case</summary>

With one row per scene both normal procedures have the same coverage, 94.82% in the controlled rerun. In the two-scene example the equal-scene mean is zero and the pooled-row mean is $(-1+3)/4=0.5$. The latter changes with row count. Decide whether a random scene or a random decision is the target, then implement the matching estimator and keep each scene together for uncertainty. The grouping alone does not choose the estimand.

</details>

Study how the resampling distribution depends on the units used to build the empirical distribution. [CMU 36-705, confidence intervals and the bootstrap](https://stat.cmu.edu/~siva/teaching/705/lec26.pdf)

<a id="eigengap"></a>

## Did the direction move or did the plane move?

Two PCA fits can disagree about their leading direction even when they retain the same plane. Compare the toy
TRAIN covariance $\mathrm{diag}(1.02,1.00,0.20)$ with the result of adding $0.10$ to entries $(1,2)$ and $(2,1)$,
using one-based indices. Repeat with the first diagonal entry set to $2.00$ and the same off-diagonal change.
Measure the leading-axis turn without choosing an eigenvector sign. Measure the top-two plane by the operator
norm of the difference of its two orthogonal projectors.

**Make a prediction first.** In which case will the leading axis turn by more than $30^\circ$? Does either
top-two plane move? Derive both answers before checking with the eigensolver.

<details>
<summary>Whiteboard derivation and measured result</summary>

The first two coordinates form a block. For diagonal entries $a,b$ and off-diagonal entry $c$, a unit direction
at angle $\theta$ in that plane has variance
$a\cos^2\theta+b\sin^2\theta+2c\cos\theta\sin\theta$.
The derivative is $-(a-b)\sin(2\theta)+2c\cos(2\theta)$. With $a>b$ and $c>0$, the maximizing direction
lies between $0^\circ$ and $45^\circ$ and satisfies $\tan(2\theta)=2c/(a-b)$.

The lower eigenvalue of each block is $(a+b-\sqrt{(a-b)^2+4c^2})/2$. It is about 0.910 in the small-gap case
and 0.990 in the large-gap case. Both exceed 0.20, so the top-two projector stays $\mathrm{diag}(1,1,0)$.
The perturbation has eigenvalues $+0.10,-0.10,0$, giving the same operator norm in each run.

| Setting | Perturbation norm | Leading-axis turn | Top-two projector distance |
|:--|--:|--:|--:|
| Small leading gap | 0.10000 | $42.14^\circ$ | 0.00000 |
| Large leading gap | 0.10000 | $5.65^\circ$ | 0.00000 |

</details>

**Challenge.** Return to the small-gap covariance. Move the two added entries to $(2,3)$ and $(3,2)$.
The perturbation norm stays fixed. Can the plane move while the leading axis stays fixed? Compare both
measurements when you rerun the exercise.

### W18 extension · Can the same dictionary give two explanations?

Two fits need a matching rule. First ask whether you can recover which atoms fired **even if you know the
decoder exactly**. In [M10](math.md#m10) an atom is a column of $D$. A two-sparse code uses at most two
columns. The indices of the nonzero coefficients form its **support**. Start with exact reconstructions.

Let $s=\sqrt{(1-a^2)/3}$ and take the five unit columns of
$$
D_a=
\begin{bmatrix}
 s&s&s&s&0\\
 s&-s&-s&s&0\\
 s&-s&s&-s&0\\
 a&a&-a&-a&1
\end{bmatrix}.
$$
Number columns from one. You observe $h=d_1+d_2$. A rival claims $d_3+d_4$ explains it.
For a downstream check, use the second coordinate of $h$ as the answer margin.

**Make a prediction first.** For $a=0,1/4,1/2$, can two different pairs reconstruct $h$ exactly?
If the copies agree, must they agree about the sign of the effect of deleting the first atom of each pair?

**Your move.** Measure the largest absolute off-diagonal entry $\mu$ of $D^\top D$ (the **mutual coherence**).
Two candidate codes differ on at most four coordinates. Bound the off-diagonal terms of
$\lVert Dv\rVert^2$ for such a difference $v$ and derive a sufficient condition for uniqueness.
Then challenge it. Enumerate the nine other pairs, **including** those sharing an atom with the original pair.
Refit both coefficients by least squares on each pair, allowing signed values. Call the smallest residual
norm $\rho$. At which tilt would measurement error of norm at most $0.43$ still let you rule out every
other pair, whatever the error direction?

```bash
uv run --offline --no-sync python -m research_track.labs.math_studio eigengap --extension
```

<details>
<summary>Check the changed case and W18 extension</summary>

The leading eigenvalue of the changed lower block is $0.60+\sqrt{0.16+0.01}\approx1.01231$. The first
coordinate therefore stays the leading axis with eigenvalue 1.02. The other retained axis rotates out of
the original plane by $\phi=\tfrac12\arctan(0.20/0.80)=7.01812^\circ$. The projectors agree on the first
axis. In the lower block their difference has trace zero and determinant $-\sin^2\phi$, so its eigenvalues
are $\pm\sin\phi$. The measured leading-axis turn is $0^\circ$ and the projector distance is 0.12218.

**W18 · Check the union of the supports.** At $a=0$, both sums are $(2s,0,0,0)^\top$. Two disjoint,
nonnegative codes have identical reconstruction, sparsity and $\ell_1$ cost. Deleting $d_1$ changes the
margin by $-s$, while deleting $d_3$ changes it by $+s$. This ambiguity survives unit normalization.

The diagonal of the Gram matrix is one. Bounding the other terms by their absolute values gives
$$
\lVert Dv\rVert^2\ge \lVert v\rVert^2-\mu(\lVert v\rVert_1^2-\lVert v\rVert^2)
\ge (1-3\mu)\lVert v\rVert^2.
$$
The last step uses Cauchy–Schwarz on at most four coordinates. If $1-3\mu>0$, equal reconstructions force
$v=0$ for **any** two-sparse codes. When $1-3\mu=0$ the bound gives no guarantee.

| Tilt $a$ | $\mu$ | $1-3\mu$ | Distance to $d_3+d_4$ | Best refitted rival $\rho$ |
|:--|--:|--:|--:|--:|
| 0 | 0.33333 | 0.00000 | 0.00000 | 0.00000 |
| 1/4 | 0.25000 | 0.25000 | 1.00000 | 0.91287 |
| 1/2 | 0.50000 | −0.50000 | 2.00000 | 0.81650 |

The fixed swap leaves $4a$ in the last coordinate. To reproduce the final column, use zero-based pairs in Python.

```python
from itertools import combinations
import numpy as np
from research_track.labs.math_studio import tilted_dictionary

D = tilted_dictionary(0.25)
h = D[:, 0] + D[:, 1]
distances = []
for pair in combinations(range(5), 2):
    if pair != (0, 1):
        R = D[:, pair]
        weights = np.linalg.lstsq(R, h, rcond=None)[0]
        distances.append(np.linalg.norm(h - R @ weights))
rho = min(distances)
print(rho)
```

At $a=1/4$ the pair $(3,4)$ has Gram diagonal 1, off-diagonal $-1/4$, and both inner products with $h$
equal $1/2$. Refitting gives coefficients $(2/3,2/3)$ and squared residual $3/2-2/3=5/6$.
All nine rivals tie at this tilt. At $a=1/2$, the first four atoms are orthonormal. The four pairs
containing $d_5$ tie for closest, including $(1,5)$ with coefficients $(2/3,2/3)$ and squared residual
$2/3$. Use `np.isclose` to find all ties before interpreting the first minimum your solver returns.
Even the best **signed** rival fails to fit exactly, despite the negative bound. The minimizing examples
here are nonnegative too.

Two reconstructions consistent with one measurement to error $\epsilon$ can differ by at most $2\epsilon$.
Conversely their midpoint is within $\epsilon$ of both if their distance is at most $2\epsilon$.
Only the middle setting clears $2(0.43)=0.86$. In W18 try refitting an alternative support before interpreting
an unmatched atom. Compare the residual with your tolerance and the predicted logit shifts after deletion.
The bound concerns codes under one fixed decoder. Across fits, a claim that two atoms play the same role
still needs a correspondence and a test of their effects on new inputs.

</details>

For coherence and sparse recovery, see [Johns Hopkins 520.648, weeks 2–3](https://thanglong.ece.jhu.edu/Course/648/).
Compare the two-support argument with [Stanford CS265/CME309, lecture 9, section 2.1](https://web.stanford.edu/class/cs265/Lectures/Lecture9/l9.pdf#page=2).

In W18, fit PCA on two predeclared TRAIN document halves, keeping every document's rows together. Measure
both the leading-axis angle and projector distance. Reconstruct the same held-out ID states at ranks one and two
from each fit using its TRAIN mean. Compare donor logits. A close projector comparison describes retained directions.
The logits show what this frozen donor can read from the reconstructions. When comparing trained SAE atoms,
measure their individual gated effects separately.

See eigenspace perturbation in the PCA chapter. [MIT 18.S997, Rigollet, chapter 4](https://ocw.mit.edu/courses/18-s997-high-dimensional-statistics-spring-2015/3c56f629bc0fb207ecfb0d73a8b4eda8_MIT18_S997S15_Chapter4.pdf#page=16)

<a id="transport"></a>

## Which feature matches survive deletion?

Two features both want the same partner. In W18, spend 25 minutes deciding who gets it.
Delete one feature from each fit. How close are their effects on the same logit?

Each toy dictionary has three unit write vectors and nonnegative codes, as in [M10](math.md#m10).
We prescribe the vectors and codes. Both dictionaries use the same linear readout.
Here are the **signed cosines** between fits $A$ (rows) and $B$ (columns), scaled to keep ties exact.
Start at $t=0$, then tilt one vector with $t=-1$ and $t=1$.

$$
625 S_t =
\begin{bmatrix}
611 & 587+7t & 0\\
541 & 517-7t & 0\\
0 & 0 & -625
\end{bmatrix}.
$$

Pay $1-S_{ij}$ for a pair and $0.10$ for **each** unpaired feature on either side.
Use each feature at most once. Pairing saves $S_{ij}-0.80$ over leaving both out.
Maximize total savings in integer units $G_{ij}=625 S_{ij}-500$.
Compare this with the greedy rule from W18's planted dictionary. Take the largest remaining
cosine at least $0.80$, cross out its row and column, then repeat. W18's larger GPT-2 comparison
uses a different rule, requiring mutual best matches with cosine strictly above $0.90$.

**Make a prediction first.** If the four positive cosines keep exactly the same order, must the best
assignment stay put? Will every optimum predict the effect of deleting a feature to within
$0.05$ logits on average?

**Your move.** For each tilt, find the greedy plan and **every** optimal one-to-one partial
matching. Then prove that splitting one feature’s unit mass among multiple partners cannot improve
the best score. Test deletion only on the whole-feature plans. Write down all your choices before
opening the first dropdown.

**Hint.** In discrete optimal transport let $P_{ij}\ge 0$ describe how much of feature $i$ goes to $j$.
Each row and column sums to at most one. Try nonnegative row and column prices with
$u_i+v_j\ge G_{ij}$. Start with $v=(24,0,0)$. What is the smallest possible price for each row?

Use zero-based partners in Python and $-1$ for each unmatched row. Complete the search and run it
on each gain matrix. The empty assignment is legal.

```python
from itertools import product

import numpy as np
from research_track.labs.math_studio import transport_gains


def partial_matches(gain):
    scores = {}
    for plan in product(range(-1, 3), repeat=3):
        # Skip repeated real partners and sum the selected gains.
        ...
    # Return every plan with the largest sum.
    raise NotImplementedError


assert partial_matches(-np.ones((3, 3), dtype=int)) == [(-1, -1, -1)]
for t in (0, -1, 1):
    print(t, partial_matches(transport_gains(t)))
```

**Stop here until you’ve recorded your plans.** The next panel gives the new inputs.
The command after that panel prints the answers.

<details>
<summary>After matching · Test your plans on four new inputs</summary>

For each input use the same prescribed code in each dictionary’s own column order.
The codes are $(2,0,0),(0,2,0),(1,0,0),(0,0,5)$. These inputs were held out of the matching calculation.
As in W18’s [activity comparison](https://transformer-circuits.pub/2024/june-update/index.html),
check how many features actually fire per input in each fit. At every tilt, the shared readout
gives logits per unit activation of $(0.96,0.96,1)$ for $A$ and $(0.96,0.92,-1)$ for $B$.

- For each plan, subtract each matched feature’s contribution from the original state,
  keeping that fit’s residual. Average the absolute difference in logit shifts across all
  matched pairs and all four inputs, including zeros. Is this mean absolute error (MAE)
  at most $0.05$ logits?
- For each pair, divide the number of inputs where both fire by the number where either fires.
  Average this overlap (the Jaccard index) across pairs. Report the unmatched shares of $B$’s
  features, firings and summed activation.
- Suppose you had used absolute cosine. Which extra pair would you include? Compare the
  deletion shifts on input four.

**Go deeper.** To recover the balanced constraints in
[UW CSE 599I, lecture 13, equations 3–4](https://courses.cs.washington.edu/courses/cse599i/20au/resources/L13_transport.pdf#page=1),
give each real feature one unit and add a dummy row and column with three units each.
Charge $0.10$ between a real and dummy feature and zero between dummies.
If $m$ units flow between real features, how much flows between the two dummies?
Compare your price bound with the transport dual in
[CMU 10-725, lecture 10, §10.2, pages 4–5](https://www.stat.cmu.edu/~siva/teaching/725/lec10.pdf#page=4).

</details>

From the course root, check your answers after finishing the tasks above.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio transport
```

<details>
<summary>Solution · The optimal pairings and their held-out effects</summary>

Multiply each price inequality by $P_{ij}$ and sum. The capacity constraints give

$$
\sum_{ij}G_{ij}P_{ij}
\le \sum_{ij}(u_i+v_j)P_{ij}
\le \sum_i u_i+\sum_j v_j.
$$

For $v=(24,0,0)$ take $u_i=\max(0,\max_j(G_{ij}-v_j))$. In tilt order $-1,0,1$
this gives $(87,24,0)$, $(87,17,0)$ and $(94,17,0)$. The corresponding upper
bounds are 135, 128 and 135. The whole-feature plans below attain each bound.

**Could another fractional plan tie?** A negative gain cannot equal a sum of nonnegative
prices, so no optimal plan uses those edges. Both positive-price rows must be full.
Only two columns can accept that mass, forcing both columns to fill as well.
Hence the upper-left block and its gain must have the form

$$
P_{\mathrm{block}}=\begin{bmatrix}a&1-a\\1-a&a\end{bmatrix},
\qquad \sum_{ij}G_{ij}P_{ij}=128+7t(1-2a),\qquad 0\le a\le1.
$$

At zero tilt both whole-feature plans tie, $111+17=87+41=128$, and so does every
mixture between them. The best $a$ is uniquely 1 at $t=-1$ and uniquely 0 at $t=1$.

Complete the search like this. In the table, 21– means $A_1$ with $B_2$, $A_2$ with $B_1$
and $A_3$ unmatched. Python represents it as `(1, 0, -1)`.

```python
def partial_matches(gain):
    scores = {}
    for plan in product(range(-1, 3), repeat=3):
        used = [j for j in plan if j >= 0]
        if len(set(used)) == len(used):
            scores[plan] = sum(gain[i, j] for i, j in enumerate(plan) if j >= 0)
    best = max(scores.values())
    return [plan for plan, score in scores.items() if score == best]
```

| Tilt, partners, rule | Gain | Firing overlap | Deletion MAE | Unmatched B mass |
|:--|--:|--:|--:|--:|
| t=-1, 12–, greedy and optimal | 135 | 1 | 0.01000 | 0.50 |
| t=0, 12–, greedy and optimal | 128 | 1 | 0.01000 | 0.50 |
| t=0, 21–, optimal | 128 | 0 | 1.19000 | 0.50 |
| t=1, 12–, greedy | 121 | 1 | 0.01000 | 0.50 |
| t=1, 21–, optimal | 135 | 0 | 1.19000 | 0.50 |

Deleting a feature with code $z$ and readout weight $r$ shifts the logit by $-zr$.
For 12– the only discrepancy is $2(0.96-0.92)$ on input two, divided by eight comparisons.
For 21– the partners fire on disjoint rows, giving $(4.72+4.80)/8$.
Each fit uses one feature per input. The unmatched third feature in $B$ accounts for one of
three features, one of four firings and five of ten activation units.
Even the 0.01-logit result leaves out half the activation mass.
Using absolute cosine would pair the last two features. Check input four. The shifts are
$-5$ and $+5$ despite perfect firing overlap.

The four positive cosines keep exactly the same order across tilts. Both rows still prefer $B_1$.
Giving $B_1$ to the first row saves $24-7t$ more than giving it $B_2$. The second row
would save $24+7t$ extra. The larger gain wins. At $t=1$ the unique optimum fails
the deletion test. At $t=0$ keep both outcomes. Picking the lower error would turn these held-out
inputs into selection data. These four synthetic inputs give a counterexample. They tell us nothing
about how often a mismatch occurs on real text.

**Back to W18.** This search tries $4^3$ candidates, of which 34 are legal. For a large dictionary,
first check whether one feature in the first fit splits across several in the second. Enforcing a
single partner could discard a genuine correspondence. Report the unmatched share of firings
alongside the deletion error.

**Balanced transport.** For $m$ units of real matches, send the remaining $3-m$ units
from real rows to the dummy column. Fill the same shortfall in real columns from the dummy
row. The dummies exchange $m$ units. The cost is

$$
0.10(6-2m)+\sum_{ij}(1-S_{ij})P_{ij}
=0.60-\sum_{ij}G_{ij}P_{ij}/625.
$$

To get probability marginals, divide the plan, marginals and total cost by six.
Keep the per-unit costs fixed. For the balanced dual use potentials $0.10-u_i/625$
and $0.10-v_j/625$ on real features and zero on both dummies. Their sum on each
edge is at most its cost. Summing against the original masses gives the lower bound
$0.60-(\sum_i u_i+\sum_j v_j)/625$.

</details>

<a id="sketch"></a>

## Can a nearly distance-preserving sketch change the word?

An approximate search can lose a word when two distances nearly tie. Start with a unit query $q=(0,0,1)$ and
two unit word vectors $A=(0.6,0,0.8)$ and $B=(0,\sqrt{1-0.795^2},0.795)$. Multiply the first coordinate of
every vector by $\sqrt{1.04}$ and the second by $\sqrt{0.96}$. Leave the third alone. Search by Euclidean
distance after the map. This toy map lets you isolate what a uniform distance-distortion guarantee implies.

**Make a prediction first.** If the squared distances change by at most 4%, must the nearest word survive?
Derive a gap condition, then repeat with $B=(0,0.8,0.6)$ as the wide-gap control.

<details>
<summary>Whiteboard derivation and measured result</summary>

Before the map, $\lVert q-v\rVert^2=2-2q^\top v$ for unit vectors, so cosine ranking and Euclidean ranking agree.
For every pair the map weights its squared coordinate differences by 1.04, 0.96 and 1. Thus squared distance
stays between $0.96$ and $1.04$ times its original value.

Let $d_1^2$ be the nearest word's squared distance and $d_2^2$ the next distinct word's best squared distance.
If $(1+\epsilon)d_1^2<(1-\epsilon)d_2^2$, even the largest allowed distance to the original winning vector
is below the smallest allowed distance to any rival word. The certificate margin is the right side minus
the left. A positive margin guarantees the same word. A nonpositive margin leaves the answer to the map.

| Setting | Original $A$ | Original $B$ | Mapped $A$ | Mapped $B$ | Certificate margin |
|:--|--:|--:|--:|--:|--:|
| Narrow gap | 0.40000 | 0.41000 | 0.41440 | 0.39528 | −0.02240 |
| Wide gap | 0.40000 | 0.80000 | 0.41440 | 0.77440 | 0.35200 |

The narrow case changes from $A$ to $B$ while the wide case keeps $A$.

</details>

**Challenge.** Find the largest distortion bound the narrow-gap case can approach while still certifying
the winner. Check at 1% with `sketch_demo(distortion=0.01)`. Would adding another copy of $A$ change the
certificate for the winning **word**?

<details>
<summary>Check the changed case</summary>

Solving the strict inequality gives $\epsilon<(0.410-0.400)/(0.410+0.400)=1/81$, about 1.23457%.
Equality permits a tie. At 1%, the margin is 0.00190 and the computed distances are 0.40360 and 0.40632.
A duplicate of $A$ can tie that word's best context. The next distinct word is still $B$, so the certificate
for the word stays the same.

</details>

In W47, hold the caption bank fixed and pair each sketched query with its exact-bank winner. Normalize once
before applying a Gaussian projection with independent mean-zero entries of variance $1/m$ for sketch dimension $m$. Use Euclidean
distance after the projection. Freeze the dimension, seed and margin cutoff before inspecting evaluation rows.
Report winner agreement in separate original-gap strata, using the best context of the next distinct word.
The distance bound concerns a finite set and a high-probability event for the random map. The experiment measures
retrieval agreement for the chosen map. W47's object-evidence control tests whether the retrieved word is useful.

See the dimension-reduction argument in lecture 15. [Vershynin, High-Dimensional Probability, lecture notes](https://webapps.math.uci.edu/~rvershyn/teaching/hdp/Lecture15.pdf)
