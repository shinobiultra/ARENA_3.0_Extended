# 08 · Audit a feature name before looking at more examples

**Question.** A unit fires almost exclusively on text in a particular script. Can it safely count how often that script appears? Write the two denominators you would need. Then decide which denominator is easy to hide in a feature browser.

**Pair.** Bricken et al., [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html), 2023 research article, Desk A19. Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093v1), 2024 preprint snapshot, Desk X36. Suggested W16–18. Allow 30 minutes.

## Reverse the usual feature-browser workflow

| Minute | Read or do | Record |
|---|---|---|
| 0–4 | At [Sparse Autoencoder Setup](https://transformer-circuits.pub/2023/monosemantic-features/index.html#setup-autoencoder), identify the activation site. In Gao [§4.1](https://arxiv.org/pdf/2406.04093v1#page=6) identify theirs. | An MLP activation and a residual-stream state sit at different interfaces. |
| 4–9 | Hide examples in [Arabic Script Feature](https://transformer-circuits.pub/2023/monosemantic-features/index.html#feature-arabic). Read how the proxy was constructed and how the feature was chosen. | What is the denominator of 81%? What kind of token can split in two? |
| 9–13 | Inspect [Activation Sensitivity](https://transformer-circuits.pub/2023/monosemantic-features/index.html#feature-arabic-sensitivity), then [global caveats](https://transformer-circuits.pub/2023/monosemantic-features/index.html#global-analysis-interp-caveats). | Can distinct dictionary entries divide one apparent concept? |
| 13–21 | In Gao read [footnote 9 and Figure 5](https://arxiv.org/pdf/2406.04093v1#page=5), then Figure 6 and §4.5. | What can look ideal under reconstruction but fail explanation? What is subtracted before measuring logit-effect sparsity? |
| 21–30 | Solve both checks. | Replace one appealing gallery with a blinded validation design. |

## Recover the missing denominator

The 2023 article reports 0.13% Arabic text among training tokens, 81% among tokens on which A/1/3450 is active, and a separate .74 Pearson correlation with a thresholded Arabic-script proxy on 40 million tokens. Its manually examined features were chosen for ease of investigation. Script can cross languages, and a single Unicode character may occupy multiple tokens. Copy the authors’ stated proxy and selection rule into your notes before doing arithmetic.

For a **hypothetical common population**, let $A$ mean a positive script proxy and $F$ a firing. Use $P(A)=.0013$ and $P(A\mid F)=.81$. What is $P(F\mid A)$ if the activation rate is .0001? If it is .001? Do either of these rates follow from the article’s two percentages alone?

<details><summary>Compute the base-rate dependence</summary>

Bayes gives $P(F\mid A)=.81P(F)/.0013$. The two possibilities give 6.23% and 62.31% recall. Both can coexist with the same precision. In one million rows the first scenario has 1,300 positives, 100 fires and 81 true positives. The second has the same 1,300 positives but 1,000 fires and 810 true positives. These are teaching constructions, not estimates of the article’s firing rate. The article’s term “specificity” refers here to how exclusively a feature fires on a category. In diagnostic statistics, specificity would instead be $P(\neg F\mid \neg A)$.

The paper separately points to feature A/1/3134 firing on several prefix examples missed by A/1/3450. Finding complementary examples suggests a union of features to evaluate. Choosing that union after seeing the misses requires a new panel.

</details>

## Fit, score and break the dictionary

For a simplified SAE write $z=\operatorname{ReLU}(E(x-b)+c)$, $\hat x=Dz+b$. The objective combines squared reconstruction with $\lambda\|z\|_1$. Why enforce a decoder scale convention? What happens when a hard TopK budget meets an input requiring more than K factors?

<details><summary>Separate what the metrics test</summary>

Rescale $E,c$ by $1/a$ and $D$ by $a>1$. Positive homogeneity divides the code by $a$ and leaves $\hat x$ fixed. The L1 penalty shrinks with no change in support. A decoder norm constraint blocks this simple trade. TopK instead limits concurrent features. If K is one and both an object and its rare modifier must be represented by separate entries, at least one entry is dropped. A conjunctive entry can sidestep the premise but may cost transfer to unseen combinations.

Gao et al. distinguish reconstruction, downstream model loss, probe loss, explanations and sparsity of effects on logits. Their §4.5 centers the logit difference by its median at each token. A constant logit shift cannot change softmax probabilities. Figure 6 shows a failure of a simple “more active is better” rule in a dense regime. Footnote 9 warns that a sufficiently large codebook could closely approximate points with one active latent but little reusable structure.

</details>

## Transfer to an audit of adult image-generation metadata

A “revealing clothing” label derived from high-scoring examples alone is an unreliable instrument for counting unwanted nudity. Use fully specified, separately adjudicated adult-only labels from existing records. Sample both flagged and unflagged strata, preserve selection probabilities and report test quality across groups. Keep script, language, nationality and ethnicity distinct. A useful feature predictor still needs a causal test before it can support a claim about a generator’s mechanism. See [the audit protocol](../../Fairness/README.md) and [the dictionary lab](../../Features/02-Dictionary.ipynb).

**Return from memory.** In two days derive Bayes with the correct denominators. In nine days explain the rescaling failure and a hard-budget alternative. In a month design a control that scores reconstruction-only damage separately from a residual-preserving feature deletion, and evaluate both within a rare stratum.

[Previous · interchange](07-Abstraction.md) · [Next · tracing](09-Tracing.md) · [Sprint map](README.md)
