# Do the output rows themselves point the other way?

**Post hoc challenge · 20 minutes.** The 500M [result](Results.md) leaves a cheap objection. Our hidden-letter score took A minus the larger of B and C. Maybe choosing the competitor separately on each trial caused the reversal. A second objection is that the observer reads an unnormalized state while the letter head sees an RMS-normalized one. Can either operation be necessary for the reversal on these scenes?

**Before running [letters.py](letters.py)** write the sign prediction for each of A minus B and A minus C separately on the prefixed site of book 1. Then read off the [four-cell coefficients](Readout.md) of each quantity. Keep letter names fixed for the moment.

## 1 · Eliminate the competitor selection

For a fixed scene, let $C(s)$ be the interaction $(s_{LR}+s_{RL}-s_{LL}-s_{RR})/4$ of any four scores. Is $C$ linear? What does it imply for the score $A-[pB+(1-p)C_{\rm letter}]$ if $p$ is constant over those four trials and $0\le p\le1$?

<details><summary>Constrain a family of rival scores</summary>

Use a weighted sum of the two differences. In the 500M model's stored book 1 logits, even the *largest* of 96 interactions is negative for each pair. The maxima are −.064947 for A minus B and −.073842 for A minus C. Any fixed convex combination therefore remains strictly negative throughout the panel. Selecting a competitor is not required for this sign. The result for arbitrary varying weights would need another argument. The observed max comparison is checked separately.

</details>

## 2 · Remove just the normalization denominator

Write $h$ for the last residual, $g$ for the learned RMSNorm gains and $w_A,w_B$ for the output rows, using columns for vectors in this derivation. Dropping the denominator gives a fixed linear score $s=(g\odot(w_A-w_B))^\top h$. Derive $C(s)$ from the vector $C(h)$. Then repeat for A minus C.

<details><summary>Compare the dot products</summary>

The interaction is the dot product of the effective row difference with the state interaction. In book 1 at 500M the two greatest interactions before dividing by RMS are **−1.491783** and **−1.548923**, respectively. Every scene has a positive projection on the fitted mean-difference axis and a negative projection on each of these fixed readout differences. Those are geometric statements at one position. They do not identify the upstream computation that formed the state. Removing the denominator is a diagnostic on stored states. It is not a new model run.

This calculation keeps $g$ in place. Dropping it would change the direction being compared. Positive scalings preserve ranking within each trial, but can change the sign of a four-trial contrast. Repeating the numerical check is necessary.

</details>

## 3 · Follow the letter or its meaning?

Now go back to book 0. Hidden is **C**, and **A** means red. Predict whether the sign of A minus C tracks the letter or the meaning.

<details><summary>Audit the tempting conclusion</summary>

Both A minus B and A minus C still have negative logit interactions in all 96 scenes at 500M. Relative to red alone, the hidden letter's interaction changes sign in every scene when A and C exchange meanings. One might conclude that the model ignores the codebook. But the B-minus-C interaction is positive on 87 scenes in book 0 and only eight in book 1. It keeps its sign in just 17. The letter comparison responds to the prompt change.

The 256M result is different again. The A-minus-B logit interaction in book 1 is positive in 34 scenes, while A minus C is positive in seven. All comparisons use the same 48 layouts and two colors. Avoid turning these observations into a generic property of model scale.

</details>

**Return test.** A student infers that intervening on the fitted direction will decrease A relative to both competitors. Why is that unsupported? The signs constrain products of the form $d^\top C(h)$ and $w^\top C(h)$, with $d$ a probe and $w$ a readout difference. They need not determine $w^\top d$. Try $C(h)=(1,0)$, $d=(1,2)$ and $w=(-1,t)$ with $t=0$ or $1$. A causal change upstream also passes through the model's actual normalization and subsequent computations.
