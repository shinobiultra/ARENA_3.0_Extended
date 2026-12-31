# What survives a label swap?

**Oral exam · 8 minutes.** Every number below is invented for hand calculation. The workbook measurements are separate. Answer each question aloud before opening the solution.

## 1 · What should stay fixed?

One panel is red. The other is gray, which the instructions define as hidden. Take the next-token logits after the forced answer prefix. Let $s$ be the logit for A minus the logit for B. In each column the first letter names the side of the red panel and the second names the side queried.

| Assignment | LL | LR | RL | RR |
|---|---|---|---|---|
| $+$ A hidden, B red, C blue | 5 | 4 | 2 | 3 |
| $-$ A red, B hidden, C blue | 8 | 2 | 2 | 6 |

Why keep C blue? Calculate the hidden-minus-visible shift under each assignment. What changes if we add ten to every A logit?

<details><summary>Work it out</summary>

Blue never appears. Keeping it at C makes A and B exchange the two possible correct answers on exactly the same images and questions. For a blue scene keep C red instead.

The off-diagonal queries hit gray. Thus $D=(s_{LR}+s_{RL}-s_{LL}-s_{RR})/2$, twice the interaction coefficient in Visibility. We obtain $D_+=3-4=-1$ and $D_-=2-7=-5$. A constant added to the four scores cancels. A negative shift says nothing by itself about whether A beats B on a given trial. Here A wins all eight.

</details>

## 2 · Two negative signs. Did the assignment matter?

Find the part of the shift that survives exchanging the two assignments and the part that reverses. Give a counterexample to the claim that the signs answer the question.

<details><summary>Derive both parts</summary>

Write $D_+=E+O$ and $D_-=E-O$. Adding and subtracting gives

$$
E=\frac{D_++D_-}{2}=-3,\qquad
O=\frac{D_+-D_-}{2}=2.
$$

The matched difference is $2O=4$. The even component $E$ survives the swap. The odd component $O$ reverses sign. Equivalently, score the hidden letter against the displayed color under each assignment. The two shifts become $D_+$ and $-D_-$. Their mean is $O$.

Our table is already a counterexample. Both signs are negative, yet the assignment changes the shift by four. A second model with $D_+=D_-=-3$ gives identical signs and zero matched difference. A positive $O$ is compatible with sensitivity to word order alone. It cannot establish that the model understands hiddenness.

</details>

## 3 · Is the surviving part tied to A or to the first option?

Design a test in which these explanations make different predictions.

<details><summary>Cross two changes independently</summary>

On fresh layouts run both assignments in both listing orders, ABC and BAC. Move whole letter–meaning pairs when changing order. Keep C last, the images, queries and prefix identical, and end every prompt with “Answer with just one letter.” This avoids reintroducing a fixed alphabet order. Check token lengths and the readout position.

Keep scoring A minus B. Calculate $E$ within each order for each scene. A pure letter effect predicts $E_{ABC}=E_{BAC}$. A pure first-versus-second slot effect predicts $E_{ABC}=-E_{BAC}$. If both are zero the predictions coincide. Report the paired values by layout, including both colors. Mixed results leave room for interactions. Neither pattern alone identifies a circuit.

</details>
