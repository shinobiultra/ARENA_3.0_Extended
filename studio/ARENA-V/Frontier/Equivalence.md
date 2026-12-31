# Which part of a causal result belongs to the coordinate system?

**Optional research lab · Attention heads.** Start with a question for the next paper you review. Could two implementations agree on every possible input, every attention map and every whole-head transplant, yet give opposite advice about a single channel?

## Blind diagnostic

A head stores its attention-weighted sum of values at a hook just before its output projection. In a toy model the downstream margin is affine in that hook for each fixed scene. Its gradient can depend on the rest of the scene context. A donor exchange moves the state by $d$, and $a$ is the margin gradient. We care about the change in margin when only coordinate one is exchanged.

| Scene | $d$ | $a$ |
|---|---|---|
| A | $(1,2)$ | $(-1,2)$ |
| B | $(2,1)$ | $(2,-1)$ |

**Commit first.** Your collaborator can rotate the two-dimensional value space and compensate at the output, once for the whole dataset. Can she make the first channel harmful on A? On B? On the balanced average? What if A makes up 90% of the dataset? Write down one measurement you trust.

<details><summary>Derive the sharp answer without sampling rotations</summary>

**Follow the write.** Treat vectors as columns. For attention weights $\alpha_j$, values $v_j$ and output block $O$, the head writes $O\sum_j\alpha_j v_j$. Any invertible $S$ gives the same write if all values become $Sv_j$ and the block becomes $OS^{-1}$. Fold $S$ into the value projection, including its bias. Queries and keys stay fixed. Every downstream computation receives identical input. The same cancellation works when transplanting a whole sum from another example.

**Now cut across the write.** In an orthogonal coordinate system let $u$ be its first axis in the original basis. Copying that coordinate moves the old state by $uu^\top d$. Thus

$$
\Delta=(u^\top a)(u^\top d)=u^\top M u,\qquad M=\frac{ad^\top+da^\top}{2}.
$$

The antisymmetric part vanishes when multiplied by the same vector on both sides. For A, $\Delta_A=-u_1^2+4u_2^2$. For B, $\Delta_B=4u_1^2-u_2^2$. Both full exchanges give +3. Each single-channel effect ranges from −1 to +4. **No one rotation makes both harmful.** Their sum is 3 for every unit vector, hence the balanced average is exactly +1.5.

If A has share $p$, the two diagonal entries of the mean matrix are $4-5p$ and $5p-1$. Any unit vector yields a weighted average of those two endpoints. At 90% A the range is [−0.5, 3.5]. Strict positivity in every orthogonal basis holds exactly for $0.2 < p < 0.8$. Optimizing a separate basis per example would falsely predict −1 even for the balanced dataset.

**Carry the trick to a paper.** Take the weighted average of the symmetric matrices first. Its extreme eigenvalues give the sharp range because squared coefficients in an orthonormal eigenbasis are nonnegative and sum to one. For a $k$-coordinate exchange add the $k$ smallest or largest eigenvalues. Each eigenvector gets weight between zero and one from the projector, summing to $k$. Taking the corresponding eigenvectors attains the bound. At full rank both endpoints equal the trace. Equal endpoints at rank one can hide complete uncertainty over *which* axis matters. For a nonlinear reader this certificate describes only the derivative at zero exchange strength.

</details>

## The same direction can implement a different experiment

Write $P$ for the original first-coordinate projector. After the shear $S(x,y)=(x+ty,y)$, the first axis still points along itself. Predict whether copying the first coordinate in this representation preserves the intervention on A.

<details><summary>What must travel with the direction?</summary>

The original edit, expressed in new coordinates, is $SPS^{-1}(x,y)=(x-ty,0)$. Its range stays fixed. Its kernel changes. Copying the new first coordinate instead gives a margin change of $-(1+2t)$, unbounded over shears. Transporting both the read and the write preserves −1. A direction alone leaves unspecified which complements to hold fixed. The orthogonal certificate above applies only within its stated class.

**Can a shear destroy the balanced result too?** In original coordinates, copying one new channel applies the oblique projector $J=S^{-1}PS$. The mean effect is $\operatorname{tr}(J\,E[da^\top])$. Here the two unsymmetrized outer products sum to $3I$. At exact balance the mean is 1.5 under **every** compensated invertible basis because $\operatorname{tr}(J)=1$. Under the shear the two effects are $-1-2t$ and $4+2t$. At A share $p$, their mean is $4-5p+2t(1-2p)$. Even a shift to 51% A permits both signs and unbounded effects if arbitrary shears are allowed. Numerical conditioning may exclude such bases in practice.

</details>

## Read the post and the papers against one another

1. [Elhage et al., Transformer Circuits, 2021](https://transformer-circuits.pub/2021/framework/index.html), “Attention Heads as Information Movement” and the interactive diagram immediately before “Induction Heads”. Derive the OV product, then inspect the post’s description of source value norms. Compare that definition with [Kobayashi et al., EMNLP 2020, §§2.2–3, Eq. 3](https://aclanthology.org/2020.emnlp-main.574.pdf#page=3). Their transformed vectors already include the output projection. This comparison concerns the stated formulas.
2. **Test the distinction.** Two equally attended values are $(2,0)$ and $(0,1)$ with identity output. Scale the second coordinate by 3 and compensate at the output. The weighted pre-projection norms go from (1, 0.5) to (1, 1.5). The post-projection norms stay (1, 0.5). Neither norm determines the signed task effect.
3. [Ashkboos et al., QuaRot, NeurIPS 2024, Eq. 8 and Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/b5b939436789f76f08b9d0da5e81af7c-Paper-Conference.pdf#page=6) use a compensated head-wise Hadamard transform. For Llama-2 70B, their baseline and non-grouped four-bit QuaRot rows give WikiText-2 perplexities of 3.32 and 3.79. The difference is 0.47 in perplexity or $\log_2(3.79/3.32)=0.191$ extra bits per token. This comparison includes quantization. It cannot estimate a rotation-only effect. [Wang & Wang, PMLR 282, abstract](https://proceedings.mlr.press/v282/wang26a.html) describe broader symmetries with explicit assumptions. Only the constructive cancellation is needed here.

## A submission test for a visual explanation

**Proposed, unrun.** Does a head carry a selected tile’s color into the next-symbol margin, or just respond to any large write? Freeze a head, answer position, color pair and symbol code on development scenes. Counterbalance marker side, palette and answer mapping. Start each pair with two identically colored tiles. Change one tile from the same source color to the same destination color in either arm. First verify on a separate panel with conflicting tile colors that the model follows the marker. Exchange the value contribution at the selected position using the selected-tile donor and fixed recipient attention. Repeat on the other tile using its own donor. Opposite color changes would let a generic color reader mimic selectivity. Match the size of the post-projection changes on common support. Report coverage. Include identical donors. Orient each margin toward the selected-color counterfactual and average the paired selected-minus-unselected effects by independent scene family.

Predict a positive difference that follows the marker under reversal and survives new palettes. A large-write account predicts no advantage at matched size. A fixed-position account predicts failure under marker reversal. Lock a smallest effect and require the lower paired family-level interval limit to exceed it on held-out families. A wide interval leaves the claim open. An upper limit below the threshold rejects the practical claim.

**Prior to inference**, verify clean logits, whole exchanges and transported edits under compensated rotations within a tolerance locked on duplicate runs. Stop on failure. Shared value projections require compensating all consuming heads. Intervening gates or quantization may break the symmetry. Passes license a claim about a selective write under this intervention. They cannot establish a unique channel, natural mediation or the origin of the information.

**Oral score out of six.** Award one each for the sharp interval, common-basis requirement, mixture threshold, transported operator, precision caveat and color-direction control. Repeat if below five or if either the common basis or transport is missing. For a retest set A’s share to 10% and reverse the shear sign before recalculating.

[Run the arithmetic](../Checks/equiv.py) · [Contrast a disputed line exchange](../Practice/07-Dispute.md)
