# Math workshop for interpreting models

A rank-one approximation can retain 99.94% of an activation matrix’s squared norm and lose every bit of its answer signal. Before looking at a plot or fitting a larger model, try finding the failure with four rows and a pencil.

Choose one workshop **in place of** 20–30 minutes of the linked week’s investigation. Keep the same research question and write-up. For the substitution, write the prediction, derive the result, run the control and name the assumption that would break it. The linked math units provide the prerequisites. The external courses are optional references for studying the underlying methods. The examples below are original.

| Workshop | Substitute during | What you will test |
|:--|:--|:--|
| [Ridge and weak signals](#ridge) | W13 or W15, [M06](math.md#m06) | Whether a high-variance direction helps a reader |
| [Constrained edits](#edits) | W23 or W25, [M16](math.md#m16) | An intervention that changes one margin and preserves another |
| [Paired effects and mediation](#causal) | W05 or W22, [M13](math.md#m13) and [M14](math.md#m14) | What a cue swap measures at each image and cue state |
| [Baselines in policy gradients](#gradient) | W33 or W35, [M20](math.md#m20) | Which centered updates estimate the intended gradient |
| [Predict a later choice from early scores](#temporal) | W42, [M22](math.md#m22) | What a fixed observation history can determine |
| [Base rates and monitoring](#prevalence) | W08 or W44, [M25](math.md#m25) | Which warning rates transfer to a new population |
| [Resampling independent scenes](#bootstrap) | W17 or W44, [M24](math.md#m24) | What replicated prompts contribute to uncertainty |
| [Did the direction move or did the plane move?](#eigengap) | W18, [M11](math.md#m11) | Which PCA geometry survives the same perturbation |
| [Can a nearly distance-preserving sketch change the word?](#sketch) | W47, [M23](math.md#m23) | When a bounded distance change can alter word retrieval |

For a graduate exercise in the **same time slot**, choose one of the extensions below. Try the prediction
and derivation before running the command with `--extension`. Each of these workshops’ second dropdowns checks both
the changed case and the extension. The ordinary commands still run just the original comparison.

- [W13 · Ridge](#ridge) estimates the sensitivity of the fit using random labels.
- [W18 · Direction and plane](#eigengap) tests whether two sparse codes explain the same state.
- [W44 · Monitoring](#prevalence) asks how often a daily audit will wrongly reject a monitor.

From the repository root in the existing course environment, run one workshop by name. NumPy and one CPU thread are enough. Every command uses generated data and runs offline. Replace `ridge` with `edits`, `causal`, `gradient`, `temporal`, `prevalence`, `bootstrap`, `eigengap`, `sketch` or `all`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --offline --no-sync python -m research_track.labs.math_studio ridge
uv run --offline --no-sync python -m pytest -q research_track/labs/test_math_studio.py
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

<a id="temporal"></a>

## Predict a later choice from early scores

In W42 you compare a reader at different observation times. Here you will ask what **any** reader can infer at the earlier time. In the W44 simulator, two snapshots suffice to forecast the final scores because its update repeats one evidence vector and the badge contribution stays fixed. Replace that update with a three-coordinate loop and keep the two-observation budget.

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

The run uses 200,000 decisions per condition at seed 44. Both transfers use the same event detection rule and the same sampled events. The population false-positive rate **among negatives** stays 4% in the prevalence-only transfer and changes to 9% with harder negatives. False alerts per 1,000 decisions change in both transfers. A simultaneous change in both score distributions would require fresh outcome labels. In W44, inspect the realized rates on independently labeled scenes. [Monitoring guide](monitoring.md)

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
columns coincide at zero. In W44, distinguish the pass deadline **within** a scene from the number of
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
