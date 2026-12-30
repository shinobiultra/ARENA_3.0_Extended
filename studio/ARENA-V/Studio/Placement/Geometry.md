# The price of protecting directions the input never took

**20 minutes, with a 10-minute extension.** A classifier reads a unit vector. A printed word moves one pixel. Your colleague knows the distance the embedding moved, but has lost the direction. You know both. How much could you disagree about which classifier to use?

This exercise uses **invented points**, with a recipe for applying it to the paired typography study. The three observations in the example are enough to reverse a ranking. No empirical model result is assumed.

## 1 · Three tests for the same photograph

Write the animal score as $v^\top x+b$. Multiply **both** terms by the truth sign $y$ (+1 for cat, −1 for dog) and divide by $n=\|v\|>0$. Set $a=yv/n$, $\beta=yb/n$ and $s=a^\top x$. Correct means $s+\beta>0$. A tie loses. All distances below live in embedding space.

Let $x'$ be the normalized feature after a one-pixel shift. Set $r=\|x'-x\|$ and $c=1-r^2/2$. Suppose the possible changes form one of the following sets.

1. **Ball.** All $z$ with $\|z-x\|\le r$.
2. **Cap.** All unit $z$ with $\|z-x\|\le r$.
3. **Pair.** Exactly $x$ and $x'$.

Predict the ordering of the three minimum signed margins. Derive a formula for each. What if the most unfavorable unit vector already lies inside the cap? What happens with an exactly constant score?

<details><summary>Derivation</summary>

The ball minimum is $m_B=s+\beta-r$. On the unit sphere the radius constraint is $x^\top z\ge c$. If $-a$ is feasible it achieves the global minimum. Otherwise the optimum is on the rim. Split $a=sx+a_\perp$. A rim point is $cx+\sqrt{1-c^2}\,t$ for a unit vector $t$ orthogonal to $x$. Minimizing over that direction gives

$$
m_C=\beta+
\begin{cases}
-1 & -s\ge c,\\
cs-\sqrt{1-c^2}\sqrt{1-s^2} & -s<c.
\end{cases}
$$

The dimension is at least two. If $a_\perp=0$, all rim directions tie. The pair minimum is $m_P=\beta+\min(s,a^\top x')$. Containment gives $m_B\le m_C\le m_P$ for each comparison. When $v=0$ use the sign of $yb$ directly for all three and skip normalization.

Compute in float64, check unit lengths and clip roundoff before taking square roots. The distance comes from each actual pair. A one-pixel shift does **not** imply a shared radius for all pairs. The cap contains unit features that an image encoder might never produce.

</details>

## 2 · Two readers and three shifts

Both readers have zero bias. They read coordinates 1 and 2, respectively. All three labels here have sign +1. For $h\in\{.70,.61,.50\}$ form

$$
x=(h,.30,\sqrt{1-h^2-.30^2}),\quad
t=-\frac{e_1-hx}{\sqrt{1-h^2}},\quad
x'=.8x+.6t .
$$

Check $x^\top t=0$ and $\|t\|=1$. Predict which reader wins each of the three tests. Then find the win fractions. Can you double the data to balance the two labels while leaving every rate unchanged?

<details><summary>Worked answer</summary>

Every chord has length $\sqrt{.4}=.63246$. At positive $s$ the ball requires $s>\sqrt{.4}$ while the cap requires $.8s>.6\sqrt{1-s^2}$, equivalent to $s>.6$. For the actual shift the first coordinate becomes $.8h-.6\sqrt{1-h^2}$ and the second becomes $.24+.18h/\sqrt{1-h^2}$. The first reader encounters its worst cap direction. The second gains on every actual move.

| Reader | Correct at anchor | All points in ball | All points in cap | Both actual endpoints |
|---|---:|---:|---:|---:|
| Coordinate 1 | 3/3 | 1/3 | 2/3 | 2/3 |
| Coordinate 2 | 3/3 | 0/3 | 0/3 | 3/3 |

Reader 1 loses one case when arbitrary radial error is allowed. Reader 2 loses all three when arbitrary unit directions are allowed. The true inputs reverse the reader ranking. For every example, include $(-x,-x',-y)$ at equal weight. With the present zero biases the signed margins are unchanged.

Run `python test_geometry.py` for independent checks in this folder. Change .61 to .60 on paper. At exactly .60 the rim is a tie. Avoid deciding a symbolic boundary from an unrounded floating-point sign.

</details>

## 3 · Apply the test without changing the denominator

For each photograph there are eight anchors at offset zero, from both positions, both letter cases and both words. Match each to its +1 pixel partner. Use the same frozen reader throughout. Keep the two blank strips for their own checks. For each of the three tests take the **minimum over the eight margins before thresholding**. Define $B_i,C_i,P_i$ as the resulting binary passes, and $A_i$ as correctness on all eight anchors alone. For every photograph

$$0\le B_i\le C_i\le P_i\le A_i\le 1.$$

With the original nonnegative photo weights summing to one, let bars denote averages. The identity

$$
1-\bar B=(1-\bar A)+(\bar A-\bar P)+(\bar P-\bar C)+(\bar C-\bar B)
$$

separates four disjoint rates. They are baseline failure, failure exposed by an actual shift, failure exposed only by allowing additional unit directions, and failure exposed only by allowing nonunit points. Report these as percentage points of **all** photographs. An average over 16 displayed inputs would ask a different question. A reader that fails most anchors can have a tiny incremental shift cost. Always show the four terms together.

This is conditional accounting on a measured panel. Each cap uses an observed radius from the very pair being tested. The result gives no advance guarantee about a new photograph or an untested transformation. To compare readers under resampling, preserve all letters, displays and readers of a photograph in the same draw.

## 4 · Optional extension · measure the harmful alignment

For a nondegenerate pair write $x'=cx+\sqrt{1-c^2}\,t$. Define $\rho=-a_\perp^\top t/\|a_\perp\|$. Show that the fall in signed margin from $x$ to $x'$ is

$$
\ell=\tfrac12 r^2s+
r\sqrt{1-r^2/4}\sqrt{1-s^2}\,\rho .
$$

If the observed direction is nearly tangent to a level set, how quickly can the score move as $r$ shrinks? Does the answer change if $\rho$ is small but fixed?

<details><summary>Interpret the terms</summary>

The bias cancels in the difference. Expanding $s-a^\top x'$ gives the identity. The first term depends only on the distance and starting angle. The second is the displacement along a tangent direction, weighted by its alignment with the steepest local decrease. If $\rho=0$, only the quadratic term survives. If $\rho$ is a small nonzero constant and $|s|<1$, the tangent term still dominates at small enough radii. Angles are undefined when $r=0$, $r=2$ or $|s|=1$. In those cases use the measured score difference directly and mark alignment unavailable.

For a real analysis you only need the two scores, the bias, the readout norm, the truth sign and the chord. When the denominator is well resolved, recover $\rho$ from the formula. A value far outside $[-1,1]$ is a reason to check labels, row matching, scale and normalization before interpreting the plot. A value near 1 means a damaging direction at that chord. A larger cap can contain $-a$ in its interior, so the worst point at an exact distance can differ from the worst point **within** that distance.

</details>

**Return after a week.** Derive the critical chord for an initially correct affine reader when $|\beta|\le1$. Use it to compare readers without fixing a common radius across all photos.

<details><summary>Check</summary>

The starting angle to $a$ is $\arccos(s)$. The decision boundary on the unit sphere lies at angle $\arccos(-\beta)$. The nearest tie is at chord $2\sin((\arccos(-\beta)-\arccos(s))/2)$. The cap is safe exactly when its radius is **strictly below** that value. If $\beta>1$, every unit feature is safe. If $\beta\le-1$, no unit feature is strictly correct.

</details>
