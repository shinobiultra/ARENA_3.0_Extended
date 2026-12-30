# One axis at each stage. How many dimensions can change?

**Twelve-minute proof for the release meeting.** A student reads “one direction” and concludes that a new checkpoint can differ from its predecessor along at most one dimension. Ask them to draw the sites of the changes and the operations between them. The story is true for some linear systems and false for others.

## 1 · A two-channel camera · three minutes

Each column vector $x$ stores two sensor readings. The first stage $A$ passes both channels unchanged. The second stage $B$ swaps them. A technician disables the first output channel at each stage. Compute the original and modified maps.

$$A=I,\qquad B=\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad P=\begin{pmatrix}0&0\\0&1\end{pmatrix}.$$

Predict the ranks of $PA-A$, $PB-B$ and the difference between the two whole cameras. Does it matter which channel carries the temperature?

<details><summary>Follow one coordinate at a time</summary>

The original camera maps $(x_1,x_2)$ to $(x_2,x_1)$. The modified one maps $(x_1,x_2)$ to $(0,x_2)$, swaps to $(x_2,0)$ and returns $(0,0)$. Thus $PBPA=0$. Each local change has rank one and writes only the first coordinate. The whole change $PBPA-BA=-B$ has **rank two**. It affects every nonzero input. If $B$ also passes both inputs unchanged, the whole change instead equals $P-I$, of rank one.

Temperature is irrelevant to these ranks. It is crucial for a utility claim. A camera that still reports temperature correctly may have lost the ability to measure pressure. A benchmark covering only temperature cannot distinguish those cameras if their first measured signal is identical on its inputs.

</details>

## 2 · Keep the bypass · four minutes

A different technician changes only each stage's **increment** before it joins the input. For an original stage $A=I+F$, replace the stage with $I+PF$. Are the two technicians now doing the same thing? Does the bypass guarantee that the old information survives?

<details><summary>Track the skip connection</summary>

The two matrices differ by $I-P$ independently of $F$. For the identity stage $F=0$, increment-only filtering has no effect. For the swap, $I+P(B-I)$ maps $(x_1,x_2)$ to $(x_1,x_1)$. The composite retains a coordinate and duplicates it. Its difference from the original swap has rank one. Both mechanisms mention the same axis at both sites. Their behavior differs.

A bypass can carry information around a modified write, and a later operation can still mix it away. In fact, if every update is projected with the same $P$ in a purely additive chain, the removed coordinate remains equal to its initial value at every step. Other coordinates can still change, as the [lab](06-Scope.ipynb) shows. A model with a final normalization or readout can also change the quantity you observe.

</details>

## 3 · Restore the paper's actual claim · five minutes

With each source open, identify the object described by the word “direction.”

| Reading | Question the algebra makes urgent |
|---|---|
| [Arditi et al.](https://arxiv.org/abs/2406.11717) and [the first seminar](Lineage.md) | Is the direction fitted once or at different sites? Which computations are measured with and without intervention? Does a large change require a claim about rank of the whole function? |
| [Abliteration and Heretic](Scorecard.md) | Which writes and stages actually differ? Is the unit of comparison a particular modification, a selected run, a software version or a checkpoint? What was selected for low collateral loss? |
| [Spellbreaker](https://spellbreak.ai/blog/how-spellbreaker-works/) and [evaluation](Evaluation/README.md) | Which effects are attributed to adaptation and training, and which to a measured direction? What public result could distinguish preservation of the answers from preservation of their aggregate frequency? |
| [The adversarial follow-ups](Lineage.md) | Is evidence about a direction a measurement on responses, a controlled internal intervention, or an account of why an input changes behavior? What unresolved alternatives arise if the comparison uses only successes? |

These cameras are invented systems. No claim is made that any named release implements either operation. A global matrix rank is generally unavailable for a nonlinear sequence model. One can ask a local question about a Jacobian at a named point, a finite question about a matrix of output changes on a fixed set, or a decision question about how many tasks or groups are affected. These answers can be different.

**Return in a week.** Propose two settings where the global change has rank two but a finite comparison has rank one. In one, limit the input distribution. In the other, change the reader. Compare the [four-score motion result](../Placement/Subspace.md). When does preserving an observable tell you almost nothing about the dimensionality of the underlying computation?
