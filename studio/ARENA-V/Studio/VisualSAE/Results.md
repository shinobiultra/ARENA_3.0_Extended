# The pair passes. Can it reverse a decision?

Read [the plan](Design.md) before the numbers. Every $k=8$ fit cleared the two planned mean criteria. Yet the same pairs produced both desired signs on only **1.22% to 24.21%** of weighted evaluation photos. A closed-form one-dimensional projection with no SAE also passed the mean criteria and succeeded on both signs for **1.40%** of photos. What separates these results?

## One photograph is enough to see the issue

Suppose CAT gives a cat-minus-dog score $C=8$ and DOG gives $D=-2$. The full change is ten. A partial replacement moves six points. Starting from DOG, the new score is four and correctly says CAT. In the reverse direction, eight drops to two, still saying CAT.

Write $A=(C+D)/2$ for the midpoint and $W=(C-D)/2$ for half the change. Every measured evaluation pair has $W>0$. Given a signed swap gain $g$, strict success in both directions means $D+g>0$ and $C-g<0$, or equivalently

$$g>\max(-D,C)=W+|A|.$$

The mean $W$ is 4.585 and the mean $|A|$ is 3.173. Clearing half the effect can leave substantial distance to the second boundary. Even **on individual photos** the selected pair beats half on 90.88–99.08% by weight at $k=8$. The selected pair in each of the eight fits has nonnegative gain on every evaluation photo. Averages of large opposite gains do not explain this particular failure.

![At left, most gains clear the horizontal halfway line but remain below the diagonal for both signs. At right, joint signs increase sharply beyond the two-coordinate test.](argument.png)

In A each point is one photo from the first scheduled fit. Frequencies use weights, so dot density alone cannot recover the rates. B connects the eight tested feature counts in order. The top two features were the planned decision. Joint rates at other counts and the halfway analysis are exploratory. Swapping four features gives 89.14–97.91% joint success at $k=8$. The original pair still failed to recover most decisions.

## What was measured

The [earlier study](../Crossed/Results.md) already included these 3,077 Oxford-IIIT Pet photos. Our new split assigns 1,776 to dictionary fitting, 444 to feature ranking and 857 to evaluation. Each photo keeps all four appearances. Evaluation weights give equal mass to species, then breeds within species, then files within breed. Repeated animals or pretraining overlap remain possible. Holding out photographs here checks this new selection procedure only.

Each $x$ is the normalized post-projection CLIP image vector, retained in half precision and normalized again in double precision. For the linear caption contrast $w$, $x^\top w$ differs from the original FP32 margin by at most .00207 with zero sign disagreements across 12,308 displays. On this evaluation split blank scores classify species perfectly. The original word displays get both desired **word** signs on 98.18% by weight. Species accuracy under conflict asks a different question.

Write $x=\mu+\sum_j z_jd_j+r$. The inserted coordinates $z$ and the residual $r$ sum back to the real observation. Holding the DOG residual and other entries fixed, insert the selected CAT entries from the same photo. With $\Delta=x_C-x_D$ and swap change $h=\sum_{j\in G}(z_{Cj}-z_{Dj})d_j$, the measured gain is $g=w^\top h$. Reverse the operation on the CAT recipient. The swaps are exact interventions on **this decomposition followed by the frozen score**. They need not be reachable by an image, have unit norm, or respect the encoder's top-$k$ constraint if re-encoded. A CLIP circuit has yet to be identified.

- $Q=E[g]/E[w^\top\Delta]$ uses a ratio of means. The denominator here is 9.16987 logits.
- $U$ is the fractional reduction in blank species separation after a separate edit replacing those latents with their calibration blank means. The initial difference of average scores is 10.48637. Negative $U$ means increased separation.
- $E_{\rm vec}=1-E\|\Delta-h\|^2/E\|\Delta\|^2$ compares the actual embedding changes. It can be negative.
- FVU is total squared error divided by total squared distance from the training center, pooled over all four bands. It describes the whole representation. Inactive counts use all calibration and evaluation displays.

## All planned fits

Each row uses the same two-column intervention budget. $k$ limits the number of active latents per **encoded input**. We chose the two highest signed contributions on calibration for each dictionary. The plan required $Q>.5$ and $|U|<.1$ in all four $k=8$ runs. Blank accuracy stayed at 100% after every SAE pair edit.

| $k$ | Seed | $Q$ | $U$ | $E_{\rm vec}$ | Both signs | FVU | Inactive of 1,024 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 11 | .6739 | .00102 | .4426 | 16.73% | .3387 | 465 |
| 8 | 23 | .5763 | .00075 | .4267 | 1.58% | .3403 | 440 |
| 8 | 47 | .7193 | .00585 | .4557 | 24.21% | .3410 | 470 |
| 8 | 89 | .5966 | .00218 | .4496 | 1.22% | .3389 | 449 |
| 32 | 11 | .5989 | .00330 | .5177 | 7.33% | .2407 | 1 |
| 32 | 23 | .5890 | .00064 | .5384 | 5.88% | .2398 | 1 |
| 32 | 47 | **.4604** | −.00038 | .4844 | .35% | .2400 | 1 |
| 32 | 89 | .5272 | .00200 | .3843 | 1.31% | .2386 | 1 |

Every $k=32$ reconstruction has lower pooled error. One such run misses the mean threshold. With less sparse codes, fewer atoms are unused on this panel. That observation alone gives no assurance that two columns isolate the desired effect.

**The residual matters.** Across fits the signed mean paired score in the residual ranges from −.35% to 1.78% of the total. Yet removing the recipients' residuals changes joint success in the first fit from 16.73% to 33.11% with the same two-column gain. A residual common to both displays can cancel from the difference while shifting both margins. Swapping all codes gives $\Delta-(r_C-r_D)$, so even this limit can miss a donor or overshoot the mean score.

## Give the reviewer a fair shot

| Calibration rule | $Q$ | $U$ | $E_{\rm vec}$ | Both signs | Edited blank accuracy |
|---|---:|---:|---:|---:|---:|
| Two components of fitting PCA | .7857 | .88194 | .4605 | 17.95% | 68.29% |
| Caption axis alone | 1.0000 | 1.00000 | .4236 | 98.18% | 50.00% |
| One constrained direction | .5977 | .00819 | .4230 | 1.40% | 99.83% |

The caption direction trivially copies the exact donor score, eliminating all separation in the separate blank test. For a stronger comparator, let $m$ be the calibration blank species mean difference and $v=E[\Delta]$ on calibration. Project $w,v$ onto the space orthogonal to $m$ and call the results $a,b$. Normalize each, add and normalize again. That bisector maximizes the mean change for one orthogonal projection with the protected direction removed. [Derive the bound](02-Axis.ipynb) before reading the proof.

The comparator uses labels to protect the blank contrast. All methods use the caption readout to choose coordinates, while only some use it to construct the representation. A pass by the projection demonstrates how little two mean constraints identify. Nothing here ranks representation learners by a common supervision budget.

## Exploratory stress test · select the pair again

Hold each learned dictionary fixed. Redraw 12 calibration photos with replacement within each breed 4,096 times, reselect the two highest signed contributions, and evaluate every distinct pair without changing the held labels. We found two fits with any pair change. At $k=32$, seed 47 changed in 371 draws. At $k=8$, seed 23 changed in just 99. The remaining six had no observed changes. Zero observed changes in a finite search cannot guarantee stability.

| $k$ and seed | Pair | Draws | $Q$ | Both signs | On cat photos | On dog photos |
|---|---|---:|---:|---:|---:|---:|
| 8 and 23 | 283, 317 original | 3,997 | .5763 | 1.58% | 3.16% | 0% |
| 8 and 23 | 283, 285 | 99 | .5673 | 49.94% | 1.04% | 98.83% |
| 32 and 47 | 963, 992 original | 3,725 | .4604 | .35% | .69% | 0% |
| 32 and 47 | 185, 992 | 371 | .4544 | 1.93% | 3.85% | 0% |

A **lower** $Q$ can accompany a huge rise in joint success. The rare alternative at seed 23 provides just .204 logits of mean gain on cats and 10.201 on dogs, compared with 4.793 and 5.776 originally. Concentrating the effect on one species clears many thresholds in that species. It leaves the worse-species rate at only 1.04%. Moving to this pair after inspecting the test data would invalidate a holdout comparison.

There is a statistical cost. Assume independent empirical redraws within each evaluation breed, holding its sample size and target mass fixed. If $G$ is the selected set and $\hat\theta$ the new joint success rate,

$$\operatorname{Var}(\hat\theta)=E_G[\operatorname{Var}(\hat\theta\mid G)]+\operatorname{Var}_G(E[\hat\theta\mid G]).$$

Compute the first term exactly conditional on each observed set and average with Monte Carlo frequencies. Use those same frequencies for the second. For $k=8$, seed 23, the square roots of these terms are .00587 and .07427. The small chance of a different pair dominates resampling variation. This mixture is highly asymmetric. Its standard deviation alone is a poor description. The resampling law excludes new breeds, retraining and changes to prompts or the underlying model. The [full archive](pairs.csv) and [exercise 7](02-Axis.ipynb) let you audit the calculation.

## Forecast audit and next experiment

All five events in [the plan](Design.md) occurred. The most surprising under the initial probabilities was the four-seed primary pass at 35%. At least one $k=8$ fit cleared half as forecast at 80%, $k=32$ had lower mean FVU at 70%, the constrained axis passed at 65%, and at least one pair clearing half had vector score below .5 at 70%. These events share data and imply one another in places. Five positive labels give little basis for estimating forecast calibration.

A practical next study would lock the pair budget, supervision available to each method, minimum joint rate in **each** group and a ceiling on blank harm before touching a new vocabulary or font family. Include the one-axis control. For claims about CLIP itself, swap a pre-output component and rerun the frozen downstream layers as in [Coalitions](../Coalitions/README.md). Changing the intervention location changes the mathematics.

### Machine-readable conventions

[fits.csv](fits.csv) includes per-direction strict sign rates, `score_E` using the squared scalar error formula analogous to the vector score, `all_Q` and `err_Q` for all code and residual shares, and `Q_n` for successive calibration ranks. `mixed_Q` compares the edited reconstruction with the **original** DOG recipient. It confounds the edit with dropping the DOG error. `mixed_both` drops both recipient errors. [controls.csv](controls.csv) gives the same main measurements for three comparators. [budget.csv](budget.csv) includes individual halfway and joint rates. [selection.csv](selection.csv) reports bootstrap components as standard deviations. Rates are fractions in the files. See [how to reproduce](README.md).
