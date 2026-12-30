# One pixel, two nearly identical starting margins

**10 minutes · after [Caps](02-Caps.ipynb).** The printed word “cat” moves one pixel right on two photos. On the dog photo, both readers start about 0.081 logits above the decision boundary. The reader with the smaller slope makes the error. Can you tell why from two scores and a distance?

## Predict before calculating · 2 minutes

All indices are zero-based, including the two blank slots. Both shifts move the horizontal text center from 112 to 113. The lower strip starts at row 160 and the upper at row 32. Each row gives the signed animal margin before and after the shift. A positive margin is correct. The chord $r$ measures the change in the unit CLIP embedding.

| Photo, row in `main.npz` | Display slots | Chord | Reader | Centered $m_0$ | Shifted $m_1$ |
|---|---|---:|---|---:|---:|
| `Abyssinian_151`, 0 | 2 → 4, CAT, lower strip | .040856644 | Least-change | 2.906760 | 2.947175 |
| | | .040856644 | Ridge | 2.381976 | 2.438255 |
| `great_pyrenees_136`, 1017 | 14 → 16, cat, upper strip | .056228766 | Least-change | .081254 | .023192 |
| | | .056228766 | Ridge | .081317 | −.139894 |

For a unit embedding $x$, the margin is $m=y(v^\top x+c)$, where $y=+1$ for the cat and $-1$ for the dog. The frozen $(\|v\|,c)$ values are $(238.844779,4.158904)$ for least-change and $(39.854907,.195656)$ for ridge.

Given the same additive error budget, which reader can lose more? Does a larger possible loss tell you which reader loses more on the actual dog?

## Find the critical alignment · 5 minutes

Let $h=yv$, $L=\|h\|$, $a=m_0-yc$ and $q=1-r^2/2$. Write the shifted point $z=qx+\sqrt{1-q^2}\,t$ for a unit tangent $t$. Let $\rho$ be the cosine between $t$ and the **negative** tangent component of $h$.

1. Decompose the observed fall $m_0-m_1=R+D\rho$ into the compulsory radial term $R$ and the signed tangential term $D\rho$. Recover $\rho$ for the two dog rows.
2. At this same chord, what is the least $\rho$ that would cause a tie or error? Can that alignment be reached for the cat under ridge?
3. Check whether the point $-h/L$ is inside each spherical cap. Find the worst margin over all unit points within the chord. Compare it with the lower bound over the full additive ball.

<details><summary>Hint</summary>

The tangent component of the reader is $h-a x$. A movement toward its negative direction decreases the margin. The radial term can have either sign.

</details>

## Explain the reversal · 3 minutes

<details><summary>Worked answer and checks across all eight shifts</summary>

Since $h^\top x=a$, the fall along the anchor is $R=(1-q)a$. The tangent component of $h$ has length $\sqrt{L^2-a^2}$. Its largest contribution to a fall at that chord is $D=\sqrt{(1-q^2)(L^2-a^2)}$. Here $D>0$, so

$$
\rho=\frac{m_0-m_1-R}{D},\qquad
\rho_{\rm fail}=\frac{m_0-R}{D}.
$$

Failure occurs at $\rho\ge\rho_{\rm fail}$. The cap contains $-h/L$ exactly when $-a/L\ge q$. In all four cases that direction lies outside the cap, so the worst unit margin is $m_0-R-D$ on the rim. The additive ball gives $m_0-rL$. At fixed radius the largest additive loss is $238.84/39.85\approx5.99$ times as large for least-change.

| Photo | Reader | $R$ | $D\rho$ | $\rho$ | $\rho_{\rm fail}$ | Cap minimum | Ball minimum |
|---|---|---:|---:|---:|---:|---:|---:|
| Cat | Least-change | −.001045 | −.039370 | −.004035 | .298046 | −6.848420 | −6.851636 |
| Cat | Ridge | .001825 | −.058104 | −.035744 | 1.464216 | .754605 | .753638 |
| Dog | Least-change | .006703 | .051359 | .003826 | .005554 | −13.347972 | −13.348694 |
| Dog | Ridge | .000438 | .220772 | .098557 | .036106 | −2.159174 | −2.159676 |

On the dog photo, least-change allows a tangential decline as large as 13.423 logits, but the observed decline along that component is only .0514. Its alignment stays below the cutoff. Ridge permits only 2.240 logits of tangential decline, yet its observed alignment exceeds the cutoff and it loses .2208 along that component. The two readers project the **same displacement** differently.

On the cat photo, both margins improve. The ridge cutoff exceeds one, beyond any cosine. Across the eight centered-to-shifted pairs, the minimum ridge cap margin is **+.472316** and the minimum least-change cap margin is **−11.364206**. Both readers get all 16 displays right. On the dog photo, ridge passes all eight centered displays and misses exactly one shifted display. Least-change gets all 16 right.

A negative cap minimum exhibits a possible error in embedding space. Whether any allowed rendering produces it is a separate question. These two examples cannot rank the readers across photos, new fonts or other perturbations.

</details>

**How these examples were selected.** These are illustrations chosen after the panel analysis. For the first, take the earliest roster row where both readers pass all 16 displays, ridge clears all eight one-pixel caps and least-change fails at least one. Use the first failing least-change cap. For the contrast, take the earliest row where ridge passes all eight centered displays and makes a strict error after a shift. Use its first such shift. Within a row, scan centered slots in increasing order.

[Reproduce the selections and numbers](test_case.py) with `python test_case.py` in this folder. The check uses the saved scores, Gram entries and four frozen reader constants. No image or model is required.
