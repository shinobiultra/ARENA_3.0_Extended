# 03 · When sharing a dimension becomes expensive

**Question.** If two visual attributes each occur on one in ten images, is a single signed axis enough to represent both? Decide before asking how often they occur together.

**Primary reading.** Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html), 2022 research article, Desk A11, W12. Allow 27 minutes. Start with the experiment and postpone the polygon gallery.

## Read a toy model like an experimentalist

| Minute | Action | Decision to record |
|---|---|---|
| 0–4 | At [Experiment Setup](https://transformer-circuits.pub/2022/toy_model/index.html#demonstrating-setup), draw input, hidden dimension, decoder and loss. | Their sparsity $S_i$ is the probability of a zero. A feature active 10% of the time has $S_i=.9$. |
| 4–9 | Cover [Basic Results](https://transformer-circuits.pub/2022/toy_model/index.html#demonstrating-basic-results). Predict what changes if only the output nonlinearity is removed. | Which step separates positive from negative evidence? |
| 9–15 | At [Feature Dimensionality](https://transformer-circuits.pub/2022/toy_model/index.html#geometry-dimensionality), compute the antipodal case before inspecting the scatter. | Distinguish representational crowding from data frequency. |
| 15–20 | In [Correlated and Anticorrelated Features](https://transformer-circuits.pub/2022/toy_model/index.html#geometry-correlated), change the joint distribution while preserving marginals. | Recompute the price of collision below. |
| 20–27 | Read [Relationship to Adversarial Robustness](https://transformer-circuits.pub/2022/toy_model/index.html#adversarial). | State what a perturbation must be able to change for interference to become a feasible attack. |

## Replace the picture with a distribution

The paper uses a tied decoder, for example $h=Wx$ and $\hat x=\operatorname{ReLU}(W^\top h+b)$, and weights squared errors by feature importance. Its baseline active amplitudes are uniform between zero and one. For a transparent calculation use **binary** indicators $x_1,x_2$ with equal marginal $p=.1$, joint mass $c$, equal importance and zero decoder bias. Choose $W=[1,-1]$.

Write the four possible reconstructions. Compare the total expected squared error with a rival that represents the first indicator perfectly and always predicts the second indicator’s marginal mean. Find the crossover. Would the same comparison work without rectification?

<details><summary>Check the four cases</summary>

Inputs 00, 10 and 01 reconstruct exactly. Input 11 becomes 00 and pays two squared-error units. The expected cost is $2c$. The single-feature rival pays $p(1-p)=.09$. The signed pair wins when $c<.045$, ties there, and loses above it. Independence gives $c=.01$ and cost .02. Perfect co-occurrence gives $c=.1$ and cost .2. With the latter distribution, a **different** shared axis along $(1,1)$ could encode both exactly. A bad fixed construction cannot prove the impossibility of sharing.

Without the output ReLU, even 10 decodes as $(1,-1)$. Each singleton costs 1. The expected cost for this fixed signed construction becomes $2(p-c)+2c=2p$. This is a comparison of specified decoders, not an optimization theorem.

For column $W_i\ne0$, the article’s statistic is $D_i=\|W_i\|^2/\sum_j(\hat W_i^\top W_j)^2$. Both columns have $D_i=1/2$ regardless of $c$. The same crowding measure can coexist with very different errors.

</details>

## Turn an intuition into a threat model

Take a row of $W^\top W$ equal to $(1,.1,-.1)$. Assume the first coordinate is fixed and only the other two can move independently by at most .05. How far can the first preactivation fall? What if the instrument adds exactly the same offset to both nuisance coordinates?

<details><summary>Look for the feasible perturbation</summary>

Independent changes of $(-.05,+.05)$ give a drop of .01. Any shared offset gives zero. If inputs must stay nonnegative or an output is already rectified, even the first bound need not be realized as an output change. The row can arise from correlated features, useful smoothing or a deliberately shared channel. Its existence alone cannot identify how training created it.

</details>

## A fairness and robustness bridge

Use a synthetic audit with one indicator for a language marker and a second for an occupation. Keep both marginal frequencies fixed across two panels while changing their co-occurrence. Retain the joint minority cell even if a pooled average is stable. A performance gap concentrated in 11 is predicted by the signed coding toy. A rival that simply ignores indicator two predicts errors in 01 too. Test both. A dataset correlation, a model’s physical sensitivity and a disparity affecting people are three different claims.

Run [Features 01](../../Features/01-Superposition.ipynb) for continuous amplitudes and training. Return to [Signals](../../Signals/README.md) to compare a shared recording shift with independent changes.

**Retrieval.** Two days later derive the crossover. Nine days later change the feature weights and write the new inequality. One month later name an experiment that changes the threat set without retraining the model. A full answer specifies which variables can move together and which labels remain valid.

[Previous · induction](02-Induction.md) · [Next · IOI](04-IOI.md) · [Sprint map](README.md)
