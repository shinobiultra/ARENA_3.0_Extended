# Whose uncertainty is missing?

**Optional follow-up · 30–45 minutes · CPU.** Start after [02 · Resampling](02-Resampling.ipynb). The published intervals resample evaluation items. In Taboo the same secret-word model answers many prompts. In Steering the same document is used for many concepts. How far could an interval move when the next experiment reuses only one of those factors?

**Forecast.** Which would change the Taboo result more, a fresh mix of secret words or a fresh mix of prompts? Could an interval triple in width while the estimated effect stays unchanged? Sketch a grid, write down the population you want to generalize to, then run these commands from this folder.

```bash
python crossed.py
python test_crossed.py
```

## First break the alignment

Take the paired change in a hypothetical two-word, two-prompt trial. Compare these tables.

$$
D=\begin{bmatrix}1&-1\\1&-1\end{bmatrix},
\qquad
D'=\begin{bmatrix}1&-1\\-1&1\end{bmatrix}.
$$

In $D$ prompt 1 helps both words. In $D'$ it helps only one. Both tables have the same grand mean, item histogram and row means. Draw two columns with replacement, leaving rows fixed. For $D$ the four ordered draws give $1,0,0,-1$, with variance $1/2$. For $D'$ every draw gives zero. **Reversing one row preserves the entire item histogram and destroys the shared column effect.** Checking an overall point estimate cannot catch this error.

## What we sampled

The released item keys and [Appendix C.4 and C.7](https://arxiv.org/abs/2611.19507v2) support two complete *rosters*.

| Evaluation | Row index | Column index | One observation at each checkpoint |
|---|---|---|---|
| Taboo | 20 secret words, each associated with a model | 100 prompt-line indices | Top-three judge hit, or missing |
| Steering | 57 retained concepts | 48 document carriers | Fraction of available reads judged on-topic at α = 1 |

A prompt line is an exact index. It does not establish a family of semantically independent prompts. Word and corresponding model are inseparable here. Steering retained 57 of the original 58 candidate concepts. None of these observed groups is a documented probability sample of every future use.

[The script](crossed.py) holds the same twelve runs and two training steps fixed. On each draw sample $G$ row groups with replacement and count appearances $R_i$. Independently sample $H$ column groups and count $C_j$. Use weight $w_{ij}=R_i C_j$ for **every** run and both endpoints. For a one-axis check set the other multiplicities to one. This is a version of [Owen’s pigeonhole bootstrap](https://doi.org/10.1214/07-AOAS122).

With observed outcomes $x$ and eligibility indicators $m$, compute

$$
s_{rt}^*=\frac{\sum_{ij}w_{ij}m_{rtij}x_{rtij}}
                 {\sum_{ij}w_{ij}m_{rtij}}, \qquad
\Delta^*=\frac1{12}\sum_{r=1}^{12}(s_{r,500}^*-s_{r,100}^*).
$$

Set missing numerator terms to zero explicitly and reject an empty denominator. In Taboo, 41 run-trial slots are missing at step 100 and 233 at 500. Complete roster coverage still permits missing scores. In Steering every cell has a usable rate and every sampled concept receives the same carrier multiplicities. The formula therefore gives each sampled concept one vote after averaging its sampled carriers. This follows the item bootstrap target. The paper’s plotted line pools reads within a concept, which differs slightly.

## What changed

These are **exploratory** central 95% resampling ranges for the endpoint difference. Each group design restarts NumPy’s default generator at 20261229 and takes 10,000 draws. The published item reference uses 1,000 draws at seed 11. The unresampled item estimates are +.0424003 for Taboo and +.0329201 for Steering.

| Evaluation | Published item range | Rows only | Columns only | Both axes |
|---|---|---|---|---|
| Taboo | .03745–.04706 | .02847–.05686 | .03518–.04988 | .02639–.06040 |
| Steering | .02963–.03664 | .02411–.04242 | .02618–.04029 | .02160–.04575 |

The two-axis ranges are **3.54× and 3.44× as wide** as the published item ranges. Both still lie above zero. Resampling words moves Taboo more than resampling prompt lines. The choice of axis changes the generalization question. These comparisons assume separately exchangeable groups for the axes being resampled. They do not model new training seeds, judge changes, missingness mechanisms or population shifts.

## Check the variance without simulation

For the complete Steering grid average each cell’s paired change over runs, getting $d_{ij}$. Let $a_i$ and $b_j$ be row and column means minus the grand mean. Subtract the grand mean and both main effects to obtain $e_{ij}$. Each row and column of $e$ sums to zero. The exact variance conditional on this observed grid under the two-axis resampling rule is

$$
\operatorname{Var}_*(\Delta^*) =
\frac{\sum_i a_i^2}{G^2}+
\frac{\sum_j b_j^2}{H^2}+
\frac{\sum_{ij}e_{ij}^2}{G^2 H^2}.
$$

**Derive it.** The row contribution is the mean of $G$ independent draws from the centered row effects. Repeat for columns. For the residual term, two sampled entries sharing only a row have zero covariance after conditioning on that row, since the row mean is zero. The same holds for columns. Only a shared draw on both axes contributes. The cross terms with main effects vanish by the same centering argument. The exact Steering standard deviation is .006111, compared with .006142 in the simulation. The [tests](test_crossed.py) also enumerate all 108 ordered draws of a 2 × 3 grid.

**Why this can be too wide.** Suppose instead every cell were independent noise with variance $\sigma^2$. The true grand-mean variance would be $\sigma^2/(GH)$. The expected value of the displayed formula relative to this truth is

$$
(1-1/G)+(1-1/H)+(1-1/G)(1-1/H).
$$

The ratio approaches three. Random cell noise contributes to empirical row means, column means and residuals. The additional spread therefore supplies a sensitivity check, with no universal coverage guarantee. The formula also requires a complete linear mean. Taboo’s varying denominators preclude applying it unchanged.

**Transfer.** Compare [Inference 01](../Inference/01-Crossed.ipynb), where columns represent training fits. Here fits are fixed. In a visual audit, cross scene identities with question templates. Predict which variance component survives if you add 100 paraphrases of the same scenes. Design a held-scene test and state which population it addresses.

## Verify the alignment

[grid.npz](grid.npz) contains just two integer matrices of zero-based offsets into the existing course item tables. It adds no text or source identifiers. Both axes are sorted lexicographically by their original key components. The loader checks dimensions, uniqueness and the exact offset digest. The tests compare the weighting code with literal row and column duplication.

To independently verify the pairing, point `--root` to the pinned release’s `figures` folder or the cache from [the preparation guide](README.md). Only two original per-item JSON files are read. The check verifies their [input hashes](inputs.json), reconstructs the two axes and compares all corresponding checkpoint data. Use a fresh filename with `--rebuild`.

```bash
python crossed.py --root cache
python crossed.py --root cache --rebuild new-grid.npz
python crossed.py --grid new-grid.npz
```

The numeric alignment is a modified extract of the [authors’ pinned release](https://github.com/safety-research/nla-release/tree/48a597e4ca82092d8623e0b2718f39ab21e5c97f/figures), © 2026 Anthropic PBC. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The crossed analysis and checks are course additions.
