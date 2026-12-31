# Does “left” matter if you always say it first?

**Private protocol before model evaluation · 29 December 2026.** This is a new, narrow experiment on a pretrained denoiser. The question is whether a common verbal shortcut survives a controlled cross. There is no estimate of real-world image generation quality. We use only colored circles rendered in code and measure latent noise predictions. No generations or decoder outputs are needed.

## Find the assumption in the papers

- [Li et al., v3](https://arxiv.org/abs/2303.16203v3), Algorithm 1 and §6.2. Turn a diffusion objective into an image–caption score. At Eq. 9 underline the word **both** in your notes. Their reported Winoground text score is 38.5 overall and 29.2 on relation swaps (Table 3). The two successes in a pair can depend on one another.
- [Clark and Jaini, v2](https://arxiv.org/abs/2303.15233v2), shared-noise discussion, Figure 4, Table 3 and Appendix D, pp. 15–16. The construction of paired prompts prefers the leftmost position first for the relevant tasks. This is sensible for generating consistent foils. It also suggests an experiment. If color mention order can answer a position question, what happens when the same correct scene is described right side first? The study below changes the renderer, scoring budget, prompting and estimand. It cannot determine what caused an effect in the paper.
- [Rombach et al.](https://arxiv.org/abs/2112.10752), §3.3. Locate the encoder representation read by cross-attention. Derive which simultaneous permutations of keys and values leave the output unchanged before studying a changed word.

## Locked drawing and score

Use [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14), the FP16 safetensors converted to FP32 for the CPU evaluation. Use the paired CLIP text encoder with all 77 positions and no mask at its output to the U-Net. Follow the config's scaled-linear 1,000-step training schedule, with zero-based time indices. Encode the drawing as the VAE posterior mode times .18215. This removes one source of Monte Carlo noise. Make no claim to a full variational bound.

Each of **64** independent layout/noise seeds (710000–710063) draws two disjoint, equally sized circles, one on the left and one on the right, with a bright uniform gray background. Resolution 256 square. Use integer centers, radius 31–48 inclusive, gray 205–245 inclusive, horizontal jitter up to 10 about 64 and 192, vertical positions 88–168. Draw the four color assignments with identical geometry. Red RGB (220,44,45), blue (38,83,216). Exchange the colors without changing their pixel counts on the two mixed-color drawings. Keep one Gaussian noise tensor per seed for all states, conditions and times. Pairing controls the input to each comparison and can reduce variance. A seed is a **layout plus a noise realization**. We cannot split those sources of variation with one draw per layout.

For clean latent $z$, known noise $\epsilon$ and text matrix $E$, use the score

$$s_t(z,E)=-\operatorname{mean}\left((\epsilon-f_\theta(\sqrt{\bar\alpha_t}z+\sqrt{1-\bar\alpha_t}\epsilon,t,E))^2\right).$$

Here the intended reduction is **mean of elementwise squares**, not square of a mean. Larger is better. The primary time is 500, with the natural prompts repeated at 150. Fixed-time noise loss on these drawings is a compatibility proxy. Test its direction. Do not exponentiate it into a claimed probability that an image will be generated. We use 256 for cost. The checkpoint's native 512 setting is a separate transfer question.

## A contrast that a first-mention rule cannot win

Use signs $y=+1$ for red on the left, $m=+1$ for red mentioned first, $d=+1$ for left mentioned first, and −1 for the other case of each. The four captions each have the form “a red circle on the left and a blue circle on the right.” with the two colors and the two directions each independently ordered. A caption matches when $ymd=+1$.

For each seed at each time compute

$$B=\tfrac14\sum_{y,m,d}ymd\,s_{ymd},\qquad H=\tfrac14\sum_{y,m,d}ym\,s_{ymd}.$$

At direction d, average the correct-minus-incorrect caption margin over the two images, holding d fixed within each comparison. Call this $D_d$. Then $B=(D_++D_-)/2$ and $H=(D_+-D_-)/2$. A rule rewarding agreement of the first named color with the left of the picture can give $H>0$ with exactly zero B. There are other explanations for an H effect, such as natural description preferences. A positive B measures a three-way interaction on a specific loss. It alone establishes neither reliable comprehension nor success under a semantic intervention.

**Positive control P.** At time 500 use the two same-color drawings (both red or both blue) and two captions, with the same template, both mentions of that color, left first. Average the matching-minus-other score over these two images. This can pass using global color and requires no location information.

**Primary decision.** For B at 500 and P separately count the number of strictly positive contrasts out of 64. Use both one-sided exact binomial upper tails against .5, requiring both to pass at .05 (at least 40 positives each). This conjunction tests the union null that at least one sign probability is at most .5. For that decision a false pass requires passing the true component null. Ties count against success. Report exact counts, ties, means, medians, fifth and 95th sample percentiles and one-sided 95% Clopper–Pearson lower bounds on the two probabilities. Treat pseudorandom seeds as independent. The resulting population is this drawing and noise process at this single checkpoint. A conditional failure could reflect a poor score or limited power.

**Secondary.** Report H, both D values, their rank sensitivity to the timestep, agreement of all four decisions on a seed and success of the two opposite pictures together at each mention order. Also report raw signs near the numerical tolerance of $10^{-6}$ MSE. All analyses including P retain the full denominator.

## Is the signal carried at the literal positions?

At time 500 and fixed m, encode the two prompts with d flipped. Locate the two differing token IDs. Construct all four text matrices $E_{lr}$ by taking the final contextual rows at those two literal positions from the prompt with d = l, and all other rows from d = r. Include end markers and the repeated tail. This is an intervention **after** the causal text encoder and **before** every denoiser cross-attention layer. A literal row can contain a preceding color. Unchanged token IDs later in the sequence can carry the earlier direction. Off-diagonal matrices need not correspond to any sentence.

For each drawing and mention order record all four scores. Diagonals equal the natural prompts. Define

$$B_L=\tfrac18\sum_{y,m,l,r}ym l\,s_{ymlr},\qquad B_R=\tfrac18\sum_{y,m,l,r}ym r\,s_{ymlr}.$$

Then $B=B_L+B_R$ exactly, since the off-diagonal terms cancel. This is the symmetric allocation of the two orders of replacing rows. Check both separate orderings and the interaction $s_{++}-s_{+-}-s_{-+}+s_{--}$ before attaching a causal label. Report the mean of absolute interactions over (y,m). An allocation can exceed the total, have the opposite sign or reflect incompatible states. A **negative control** permutes already contextualized rows as a whole before the denoiser. In this architecture that operation should preserve the predicted tensor up to floating-point error, even if the corresponding permutation of input IDs would not.

## Budget, checks and forecasts

Per seed the design uses four VAE encodings, 16 mixed-color calls at time 500 (including the hybrids), four same-color calls at time 500, and eight natural calls at time 150. That is **1,792 denoiser forwards** before smoke and numerical controls. Use one model, one set of text matrices and batch one. The local recorder should resume whole rows, reject incompatible inputs and retain IDs and hashes. Use disjoint seed 701000 to check the pipeline and time the cost. Smoke rows are ineligible.

Before the panel confirm token differences, pixel support, absence of an attention mask at the denoiser, VAE scaling, corruptions against an independent scheduler and the full-row permutation at the output (maximum absolute error below .001 in FP32). Check diagonal identity, finite scores and full coverage before interpreting. If the permutation fails, resolve the implementation before testing. If incomplete, withhold the decision and resume the same seeds. No selection of timesteps or wording after first scores. This is a local design record without an external registry.

I assign 90% to passing the P gate, 40% to both gates and 70% to mean H above zero at 500. I give 55% to the magnitude of the mean allocation to remaining positions exceeding that to the two literal positions. My strongest rival to a first-color effect is that the denoiser will be insensitive to this entire spatial manipulation at one time and resolution. A failed gate does not establish a null. A positive result could still be driven by a specific joint association between token order and the drawing.
