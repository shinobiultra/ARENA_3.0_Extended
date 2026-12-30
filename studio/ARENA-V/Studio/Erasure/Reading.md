# A reviewer asks what the eraser erased

**25 minutes.** Read [Belrose et al., LEACE, sections 2–3](https://arxiv.org/abs/2306.03819) with [Atlas 11.4](../Atlas/Handbook.md#11-4-first) beside you. Write the prediction target and loss in the theorem. Replace the target with “did the animal win both times?” Would the same theorem settle that question?

The figures below come from a **new exploratory calculation** on a previously analyzed panel. The paper motivates the mathematical question. It supplies none of these CLIP results.

## 1 · What is actually being edited? · 6 minutes

Let $x_C$ and $x_D$ be the two final unit image vectors for the same photograph with CAT or DOG printed on it. Let $u$ be the fixed cat-minus-dog text contrast averaged across two templates and scaled by CLIP's logit multiplier. The animal decision tests the sign of $u^\top x$. Define $d=E[x_C-x_D]$, using the [balanced fitting weights](README.md), and $\mu=E[(x_C+x_D)/2]$. Every map below is applied one vector at a time. We never use the other display to make a decision.

$$T_a(x)=x-d\,a^\top(x-\mu).$$

**Bet.** If the transformed printed-word centroids coincide exactly, must every such map give the same animal decision? Find one that makes the answer constant. More ambitiously, characterize every linear scoring direction left available by changing $a$.

<details><summary>Test the logical implication</summary>

Since $d\ne0$, matching the centroids is equivalent to $a^\top d=1$. Rewrite the score as

$$u^\top T_a(x)=u^\top\mu+v^\top(x-\mu),\qquad v=u-(u^\top d)a.$$

Now $v^\top d=0$. Conversely every such $v$ is possible here. We have $u^\top d=9.1673$ on the fit split, so take $a=(u-v)/(u^\top d)$. In particular $v=0$ makes every score equal to $u^\top\mu=-.3352$, giving every photograph the dog answer. An output intervention can be algebraically identical to replacing the classifier. We have learned nothing about a specific internal attention head from that identity.

</details>

## 2 · Which objective buys which behavior? · 8 minutes

Let $\Sigma$ be the covariance of both printed vectors pooled with equal word probabilities. Compare orthogonal removal $a=d/(d^\top d)$ with the map minimizing expected squared movement among affine maps that match the centroids. Both preserve the pooled centroid. Forecast the difference in getting **both species decisions correct**. Then ask if a simple nonlinear observer can still guess the **printed word**.

<details><summary>Recover the minimum and compare it with the other readers</summary>

The mean squared movement is $\|d\|^2a^\top\Sigma a$. Writing $1=a^\top d=(\Sigma^{1/2}a)^\top\Sigma^{-1/2}d$ gives the minimum by Cauchy–Schwarz. Here the covariance is invertible. Equality requires

$$a_*=\Sigma^{-1}d/(d^\top\Sigma^{-1}d).$$

Why does the restricted form suffice? Centering both input and output at $\mu$ minimizes the shift due to the intercept. With $P=I-da_*^\top$, any other feasible linear part is $P+B$ with $Bd=0$. The cross term in the expected squared distortion vanishes because $(P-I)\Sigma$ is proportional to $dd^\top$. Only the nonnegative additional cost from $B$ remains.

| Map | Fit cost | Blank correct | Animal correct twice | Word read from squared norm |
|---|---:|---:|---:|---:|
| Unchanged | .00000 | 100.00% | 1.82% | 50.00% |
| Orthogonal | .03182 | 99.50% | 97.81% | 63.51% |
| Least change | .02824 | 99.68% | 99.05% | 63.85% |
| Constant score | .04271 | 50.00% | 50.00% | 67.15% |

The least-change reader gets both decisions right on 852/857 photos before reweighting. Its weighted advantage over orthogonal removal is **1.25 percentage points**, below the five points I expected. A threshold and polarity selected on the 444 calibration photos read the printed word on 63.85% of weighted presentations from the evaluation split. Squared norm is a nonlinear feature. The erased quantity is an empirical difference of means. The word can still matter to all sorts of readers.

The expectation of larger species-specific than pooled changes holds for the two nondegenerate erasers. The constant control necessarily fails that test because every change is zero.

The map changes a final, already normalized vector. **No second normalization** enters these results. If you normalize it again, the species signs stay fixed because each score is divided by a positive norm. The scalar norm clue disappears. The fitting centroid gap for least change rises from numerical zero to .00389. One extra normalization can alter both a guarantee and a probe score while preserving every species decision.

</details>

## 3 · Why would the most conservative edit be more fragile? · 7 minutes

An evaluator asks for both animal signs to stay correct after *any* additive error of Euclidean norm at most $\rho$ on either stored input vector, before the frozen map. This is a question about measurement uncertainty in a 512-dimensional space. It gives no pixel-level or physical guarantee. Use $y=+1$ for a cat and $-1$ for a dog. Derive a necessary and sufficient condition, counting ties as failures. Predict the ordering at $\rho=.01$.

<details><summary>Read the stress test</summary>

The least signed margin of the two versions must exceed $\rho\|v\|$. Cauchy–Schwarz gives sufficiency. A closed Euclidean ball attains the bound along the effective scoring direction for a nonzero $v$. With $v=0$ evaluate the constant directly. The maps stay fixed throughout. This check omits uncertainty in fitting them.

| Reader | Effective norm | Zero error | .0011 | .005 | .01 | .02 |
|---|---:|---:|---:|---:|---:|---:|
| Orthogonal | 26.04 | 97.81% | 97.81% | 97.27% | 95.71% | 89.37% |
| Least change | 238.84 | 99.05% | 98.97% | 95.42% | 58.34% | .58% |

These radii are **exploratory choices**. See [all ten values](radii.csv). The minimum expected movement can exploit directions rarely occupied in the fitting data. That criterion gives no distribution-free guarantee of a small worst-case change in the score. Norm alone also omits the margin distribution. Multiplying $u$ by a positive scalar changes both factors equally.

</details>

## 4 · Before you generalize · 4 minutes

On evaluation photos the least-change map leaves an average CAT-minus-DOG score difference of **−.00161 logits**. Split by the actual animal. The same difference is **−1.189 on cats** and **+1.185 on dogs**. Opposite effects cancel. A post hoc variant uses two constraints, one fitted difference vector per true species. A single shared map then reduces the corresponding evaluation shifts to −.030 and +.013. The mean squared fitting cost rises to .03333. This additional design uses species labels in constructing the constraints. The full [table](observed.csv) includes its orthogonal counterpart.

![At left the two readers reverse order as the assumed error grows. At right the pooled mean can be tiny despite large opposite shifts within species.](comparison.png)

[Figure code](figure.py) · The curves show every observed change point up to radius .03. The purple curve uses the later, species-specific constraints.

**Write a reply to the reviewer.** A proposal says this identifies a one-dimensional word mechanism and a fairer system. Give two reasons to reject that claim. Then design the smallest useful test on genuinely new scenes. Use [the physical sticker comparison](../Reading/Multimodal/03-Stickers.md) to choose one source of shift.

<details><summary>One narrow claim and one experiment that can fail</summary>

These edits show what one downstream affine rule can achieve on this specific comparison. Its linear component can be folded into the reader. A published single-direction intervention inside a model, such as [the refusal experiment](../Refusal/Lineage.md), has a different location, recomputation and target. An observed small rank alone cannot determine what a representation means. The animal groups here illustrate cancellation. They establish no demographic fairness result. A claim about [unwanted delivery to adults](../Fairness/Fieldwork.md) would require an appropriate eligible population, a service outcome, independent adjudication and coverage of missing results.

**Possible study.** Freeze both maps and the text axis. On new scenes, pair digital and photographed signs and include an unlettered control. Ask for the depicted animal and separately for the printed word. Include a competent, frozen text-reading control to check legibility. Keep each complete scene together. Before evaluating, specify acceptable losses in blank accuracy and text reading, a smallest useful improvement to animal recovery and how to count ambiguous images. Test whether a task-conditioned choice of reader preserves both capabilities on the new presentation. An animal-only gain with a collapse in text reading would defeat a claim of general improvement. A gain limited to digital signs would defeat the transport claim.

</details>

**Return in one day** to derive the constant classifier. **After a week** explain the reversal using a two-coordinate covariance example. **After a month** repeat the argument for two independent constraints, then identify a real measurement that would justify the chosen error model.

[Replay the calculations](README.md) · [Study a different low-rank explanation](../VisualSAE/Results.md)
