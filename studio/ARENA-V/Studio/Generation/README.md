# Generation · What is guidance doing?

[01 · Score](01-Score.ipynb) → [02 · Guidance](02-Guidance.ipynb) · [Key 1](01-Score-solutions.ipynb) · [Key 2](02-Guidance-solutions.ipynb)

In three hours, go from a mixture of four Gaussians to a working conditional sampler and a test of a tempting claim about guidance. All numbers are computed offline with NumPy and SciPy. You can differentiate every quantity in this model. Start with the chain rule, Bayes and Gaussian means. Use the actual image-model questions as transfer tests. The coordinates represent no particular people or identities.

**From paper to prediction.** Revisit [DDPM](https://arxiv.org/abs/2006.11239) eqs. 4 and 14, [Flow Matching](https://arxiv.org/abs/2210.02747), [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598), [Latent Diffusion](https://arxiv.org/abs/2112.10752) and [DiT](https://arxiv.org/abs/2212.09748). A DDPM marginal has coefficients √ᾱ and √(1−ᾱ). G1 instead takes a straight interpolation with coefficients 1−t and t. Neither the signal-to-noise ratio nor the time direction is interchangeable across papers. Record the convention on your plot. In a latent model the decoder adds another measurement stage. An exact transport in latent space does not guarantee image fidelity.

<details><summary>Reference run · open after G2</summary>

At 64 steps the selected quadrant grows from 67.14% to 91.26% of 2,048 paired trajectories when guidance doubles. The timing interaction is −3.56 points (paired simulation SE .61 points). The powered-endpoint proxy gives 92.03%. That last comparison alone is weak. Estimated within-mode squared distance is .2035 (SE .0048) under the flow versus .2439 (SE .0016) under the powered density. The latter statistic was chosen after seeing the quadrant result. Lock it on fresh noise, try a different path, compare step convergence and check both distributions at g=1. These are statements about this system and its numerics.
</details>

**Return without notes.** After two days derive the two conditional estimates. After nine days show why the fixed-time gradient of a powered density is insufficient for a transport claim. After a month, propose a test for a disparity in an adult-only generator audit when the guidance scale and filter changed together. Use [the attempt ledger](../Fairness/README.md) to identify the missing cells. If the only available records come from different releases, state the bundled release effect and leave the attribution open.
