# Two tests after matching the means

**Ten minutes after [Centroids](01-Centroids.ipynb).** Keep the notebook open. The dog-only map scored 50% on both pictures, still above the starting 1.82%. Can a map that exactly passes the erasure test produce a **lower** joint species accuracy than the original? Then set aside the species question. Can a single threshold on the edited cat-minus-dog score predict the **printed word** even on the fitting photos, where its means agree exactly?

## 1 · Reflect the score

Let $a_0=u/(u^\top d)$ and let $a_*$ be the least-change coefficient. Predict the result of using $2a_0-a_*$. Is the new map idempotent? Is the readout constant? What happens on a photo with two large positive scores? Test the species on all evaluation photos before filtering any answers.

<details><summary>Derivation and result</summary>

The affine constraint $a^\top d=1$ survives reflection. The score is $2u^\top\mu-u^\top T_{a_*}(x)$. The intercept matters. Since $u^\top\mu$ is negative, any positive score after the first edit must become negative. In this calculation, the weighted joint accuracy becomes **0.0833%** and blank accuracy **0.9075%**. The map is a deliberate counterexample. No new behavior of CLIP is implied.

</details>

## 2 · Keep the means, change the loss

Let $z$ denote a vector after the least-change edit, and let $h$ be 1 for printed CAT and 0 for DOG. The displays have equal probability. For the weighted, balanced fitting problem, show that $(q,b)=(0,0)$ minimizes

$$E[\log(1+\exp(q^\top z+b))-h(q^\top z+b)].$$

Does this imply that a rule predicting CAT if $u^\top z<c$ always scores exactly 50%? Freeze a threshold and polarity from calibration and test it separately on fitting and evaluation. Do not select either by the fitting or evaluation accuracy.

<details><summary>Why a one-dimensional threshold can still succeed</summary>

At zero logit, the gradient in the bias direction is $1/2-E[h]=0$. The feature gradient is one quarter of the DOG-minus-CAT centroid difference, which vanishes on the fitting panel. Logistic risk is convex, giving a global minimum. Equality of means leaves many distributional differences possible. For example, CAT scores of −1 and 1 and DOG scores of 0 and 0 all have the same class means. A rule predicting CAT above .5 gets three of four right.

On the CLIP panel the calibrated rule predicts CAT below **3.054782** and DOG otherwise. The weighted accuracy is **68.71% on fitting** and **67.91% on evaluation**. Predicting the sign correctly can coexist with worse probabilistic predictions under log loss. The rule uses the same affine score that the species task uses, with a different threshold.

This is an exploratory follow-up on the same scenes. The animal and word targets differ. Neither result estimates a human outcome.

</details>
