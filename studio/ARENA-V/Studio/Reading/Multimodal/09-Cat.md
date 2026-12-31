# 09 · Where did the word “cat” go after step one?

**0–3 min · Predict.** A text-to-image system gets four solver steps. Late in generation a chosen feature receives almost all its measured input from image-stream sources. Would replacing the word “cat” early still change its late state? Would suppressing a late text feature do the same? Draw the two paths before reading any paper.

**A · Shabalin et al.** [Interpreting Large Text-to-Image Diffusion Models with Dictionary Learning](https://arxiv.org/pdf/2505.24360v3#page=4)<br>
2505.24360v3 · p. 4 §§3.4–4.2, p. 5 Figs. 5–6 and §5.2

**B · Mazur et al.** [DifFRACT: Diffusion Feature Reconstruction and Attribution for Circuit Tracing](https://arxiv.org/pdf/2606.15796v2#page=4)<br>
2606.15796v2 · p. 4 §3.3, p. 6 §4, p. 7 Fig. 4, p. 16 Appendix D.1

## 3–10 min · Decide which variance deserves a feature

A studies dictionary learning in FLUX. Read its whitening recipe before its feature gallery. The residual stream can concentrate variance in very few directions. A sparse autoencoder reconstructing those directions may achieve respectable reconstruction with many unused features. On page 5 separate Figure 6’s variance explained from the visual detection task in §5.2. The latter examines activating features and relies on a scorer. Neither axis measures how much the base model needs an individual feature.

**Invented example.** Suppose a centered residual has two uncorrelated coordinates with variances 100 and 1. Reconstruct only the first and fraction of variance unexplained is $1/101$. In whitened coordinates the identical omission costs $1/2$. Suppose the second coordinate alone controls a small object’s color. Low raw reconstruction error says little about that decision. Fit statistics on training examples only, floor tiny eigenvalues and transform decoder directions back to native units before steering. Record errors in both coordinate systems.

## 10–20 min · Audit an attribution ledger

B’s transcoders predict an MLP output from its input under timestep conditioning. For a fixed example, §3.3 freezes attention probabilities and normalization denominators, retains linear routes and carries cached approximation errors. An affine decomposition can then recover a **single target preactivation** at one step. The cached errors are part of the accounting. If a toy target gets +8 from a text feature, −7 from another, +1 from image and 0 bias, its value is 2. Absolute text share is $15/16$, signed text sum only 1. The share neither bounds the effect of deleting both features nor guarantees the same result with attention recomputed.

Uncover Figure 4. In 20 prompt–target pairs over four steps, mean text share falls from 89.9% to 5.4%. Cross-stream **edge fraction** falls from 14.9% to 2.0%. The first weights magnitude, the second counts edges. Read the search disclosure on page 6 and list the blocks outside this graph. Treat this as exploratory evidence about selected features. The image stream at step three already carries earlier text effects.

## 20–33 min · Check the intervention behind the headline

Appendix D.1 tests a cat supernode on 12 prompts × 3 seeds. Early “suppression” removes the cat on 72.2% of generations, consistent with 26/36. Late suppression removes it on 0/36. Inspect the coefficient. At −30, the operation **inverts and magnifies** the feature. An ordinary zero ablation has a different interpretation. A hypothetical independent-trial 95% one-sided upper limit for 0/36 is $1-.05^{1/36}\approx8\%$. Repeated prompts make this a scale illustration only. Request prompt-level paired outcomes.

**Local mini-study.** Revisit the kettle and cup from walk 08 using a small local diffusion model. Cache one feedforward block’s input and output at early and late times. Train a tiny time-conditioned predictor on CPU or after unloading the generator. Hold out entire noun families. In separate batch-one passes compare original block, replacement without editing, zeroing a chosen feature, and a matched unrelated feature. Allow attention to recompute. Match or report native residual norms and score both objects plus unrelated layout preservation blind. A general quality collapse defeats a selective interpretation. On 24 GB this is a reduced transfer test. Reserve full multi-stream FLUX retraining for a cluster.

**Close the tabs.** On day 2 derive the two variance fractions. On day 9 distinguish direct text attribution at step three from total text influence. On day 30 design a route from a first-step intervention to later image states and specify which cached errors could hide it.

---

[All walks](README.md) · [Check the numbers](checks.py) with `python checks.py 09` · [Source ledger](sources.csv)
