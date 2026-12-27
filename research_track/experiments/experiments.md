# Eight short experiments with rival explanations

Pick one question and make a prediction before opening its result. Use the [CPU examples](README.md#run-the-examples) to check your calculations and vary one input. These investigations use small exact calculations, the released DefSim sample and a synthetic probe study.

## 1 · How well can you judge two definitions without reading them?

**0.6 or 10.2 · Sampled data · 15 minutes**

[SciDef](https://arxiv.org/abs/2602.05413) compares an NLI similarity score with the average human judgment of a definition pair. [DefSim](https://huggingface.co/datasets/mediabiasgroup/DefSim) has 60 pairs. Thirty pair a gold definition with a model prediction (GTP), fifteen pair two gold entries (GTGT), and fifteen pair two predictions (PP).

**Predict.** A score returns 1 for a GTP pair and 0 otherwise. It reads no words. Is its Pearson correlation with human ratings below .2, .2–.4, .4–.6, .6–.8 or above .8? Now restrict the NLI measure to GTP. Does the original agreement largely disappear?

**Build.** Implement Pearson correlation from centered vectors. Test a reversed three-point vector for −1. A constant score has undefined correlation, so flag it explicitly. Plot the ratings by kind, marking repeats. Compare the NLI score, a GTP indicator and a same-paper indicator on the same rows.

<details><summary>Reveal the results and the remaining confound</summary>

| Score compared with mean human rating | Rows | Pearson r |
|---|---:|---:|
| NLI | 60 | 0.9374 |
| Gold–prediction indicator | 60 | 0.7117 |
| Same-paper indicator | 60 | 0.6842 |
| NLI within gold–prediction pairs | 30 | 0.8809 |
| NLI and ratings after subtracting their respective pair-kind means | 60 | 0.8745 |

All 16 ratings of at least four occur in GTP. Of the 30 other pairs, 27 are at the minimum rating. This mix makes a sampling indicator strongly predictive. Substantial agreement remains within GTP. The metadata score is a descriptive diagnostic, with no evidence here of a model exploiting metadata. Repeated papers and range restriction matter. No population inference or claim of leakage follows.

**What would change your mind?** Collect difficult same-kind negatives and positives from new papers with overlapping rating ranges. Keep all pairs sharing a paper on the same side of any train/test split. Report where this design is impossible because the connected components are too large.

</details>

## 2 · Can an answer the model never gave become decisive?

**11.3 → 12.5 → 10.1 · Exact probability model · 25 minutes**

Two histories leave beliefs over A, B and C of (0.6, 0.3, 0.1) and (0.6, 0.1, 0.3). Both systems say A. Confidence, top-two gap and entropy match. A new positive observation has likelihood (0.3, 0.9, 0.9) given each class respectively. Assume successive observations are conditionally independent given the class.

**Predict.** Will the winners still coincide? What if you kept only A and the sorted list of probabilities? If a model updates perfectly, must it have stored the probabilities?

**Build.** Multiply belief by likelihood elementwise and normalize. Check that constant likelihoods leave the prior unchanged. Try a state that stores the whole vector, a state that pools the two alternatives, and a state that stores only the first observation. Give the last model the original prior (0.6, 0.2, 0.2) and likelihoods for cue u of (0.5, 0.75, 0.25), with v the complement.

<details><summary>Reveal the rival mechanisms and the control</summary>

The new observation has probability 0.54 either way. The updates are (1/3, 1/2, 1/6) and (1/3, 1/6, 1/2), so the winners are B and C. A deterministic summary-only reader receives identical inputs. It can match at most one winner on the balanced pair. Pooling yields a three-way tie.

Swap B and C in the explicit state. The winners reverse. Reinsert the same probabilities or move an unused style bit by the same Euclidean distance and the winners stay put. Then change likelihoods to (0.05, 0.2, 0.9) and (0.05, 0.9, 0.2). The correct pairs become CC and BB. A memorized u→B, v→C rule gets two of those four cases. A reader retaining the cue and reconstructing the posterior gets all four. That reader is the most important control.

**Next, a neural test.** Train on families of histories that share posteriors and histories that share only their leading answer. Use an explicit state bottleneck. Prevent rereading earlier tokens or their cached keys and values. Compare forecasts from the full pre-update logits, the original cue and a cross-fitted state probe. Fit a candidate B–C direction on training histories. Test its signed, dose-dependent effect on future B-versus-C log odds on held-out histories, alongside matched random edits, same-belief donors and control queries. Recheck that the initial A decision stays fixed. Include a second follow-up where the B–C distinction is irrelevant.

A state transplant only tests whether the transferred state suffices. A probe might read the old cue. Even a useful direction does not uniquely identify a stored distribution. If full logits or reconstruction explain the result equally well, narrow the claim to evidence retention. In a decoder-only VLM with unrestricted history, call the result context use.

Read [belief-state geometry](https://arxiv.org/abs/2405.15943), [a critique of subspace patching](https://arxiv.org/abs/2311.17030) and [the reply](https://arxiv.org/abs/2401.12631) in that order. Predict the reply's strongest objection before opening it.

</details>

## 3 · Could the wrong circuit earn 90%?

**11.3 and 12.5 · Symbolic control · 10 minutes**

A base example has matching visual and text bits. Every source flips the visual bit. In 90 sources the text also flips. In 10 it stays fixed. The target counterfactual copies the source visual bit. Compare a patch copying text, a patch copying vision and a no-op.

**Predict.** Which cases tell the two patches apart? Keep all 100 rows, but make the two modalities agree only half the time. What changes if the circuits stay the same?

**Build.** Generate balanced examples in both directions. Return the number of cases on which the theories differ, accuracy on all rows, and accuracy on that subset. An empty subset is undefined.

<details><summary>Reveal the diagnostic split</summary>

The text copier scores 90/100 overall, 0/10 on conflicts, then 50/100 after rebalancing. The visual copier scores 100% in both splits. The no-op scores zero. When there are no conflicts, both copiers score perfectly and the contrast is unidentified.

**A sharper test for [image usage](../vision/README.md).** Let object and background colors be perfectly correlated and binary. Read one or the other. On two balanced scenes both rules score 100% on real images, 50% on all-zero blanks and 0% after swapping the two whole images. Both have a 50-point grounding gap. Swap just the background. Object accuracy stays at 100%, background accuracy falls to 0%. The two constructed rules show why a grounding gap leaves the visual cue unidentified.

For transfer, cross object presence with assistant history, counterbalance yes/no labels, match prompt length, hold out object families and preserve the original prevalence estimate alongside the deliberately enriched contrast. Add the reciprocal cells where only text changes. A no-op and text copying coincide on the first conflict subset. The reciprocal cells separate them. Compare [CS 221M’s design exercise](https://cs221m.github.io/notebooks/counterfactual-design) with [VLM counterfactual counting](https://vlmsarebiased.github.io/).

</details>

## 4 · Does projecting to 512 dimensions make a probe fairer?

**11.1 · Synthetic, actually fitted · 20 minutes**

Use the same 1,024-dimensional Gaussian representations for two labels. Each is the sign of a different planted direction. One direction has variance 0.55 and the other 3.5. The other 1,022 directions have unit variance. Both labels are perfectly separable if you know their axes.

**Predict.** Rank raw features, top-512 PCs, and a random 512-dimensional projection separately for each label. How would a 32-dimensional projection change your answer?

**Build.** Fit PCA on an independent 4,096-row unlabeled training pool. Use 256 labeled training examples, identical four-fold splits, five trace-scaled ridge penalties and 2,048 new test rows. Fit an intercept, with no coordinate standardization or whitening. Random subspaces are orthonormal. Shuffle only training labels and retune. Use seeds 0–7.

<details><summary>Reveal the eight-seed probe study</summary>

| Input | Quiet accuracy | Loud accuracy | Quiet / loud shuffled | Quiet / loud axis retained |
|---|---:|---:|---:|---:|
| Raw | 57.1 ± 1.3 | 79.0 ± 1.4 | 49.8 / 50.4 | 100 / 100 |
| PCA 32 | 49.8 ± 0.9 | 91.3 ± 1.3 | 49.9 / 49.9 | 0.5 / 88.0 |
| PCA 512 | 50.9 ± 1.1 | 81.1 ± 2.7 | 50.0 / 50.2 | 14.0 / 94.8 |
| Random 32 | 51.2 ± 1.1 | 57.2 ± 1.5 | 50.1 / 50.4 | 3.6 / 3.8 |
| Random 512 | 54.2 ± 2.0 | 71.7 ± 2.5 | 50.6 / 50.1 | 50.0 / 50.6 |

All entries are percentages. Accuracy is balanced accuracy with sample SD across seeds. Retained axis is squared length after projection. PCA improves the estimate for one target and discards much of the other. The 2.1-point loud difference at rank 512 is a sample mean difference, with no significance claim.

With only the 256 labeled rows, centered PCA would have rank at most 255. Those extra unlabeled rows are a real resource. Repeat with matched unlabeled access, alternate ranks and a frozen test set. This example does not estimate information in a specific model. See [probe control tasks](https://aclanthology.org/D19-1275/).

</details>

## 5 · Can two features point in opposite directions while robustness stays fixed?

**6.1 and 11.1 · Exact linear example · 10 minutes**

A classifier has score x₁ − x₂. Keep its input coordinates fixed. Change the hidden representation from x to (x₁ − x₂, εx₂), for ε positive, and use only the first new coordinate as output. Include a 90° rotation with compensated readout.

**Predict.** At ε = 0.1, what changes among the cosine of the two encoded input axes, input gradient and distance to the decision boundary at (2,1)?

<details><summary>Reveal the invariant</summary>

Cosine moves from 0 to −1/√(1 + ε²), about −0.995. A rotation keeps it at 0. The score remains 1 at the example, the gradient stays (1,−1), and input-space L² distance remains 1/√2. Hidden Euclidean geometry changed under a non-orthogonal map. The input classifier did not change.

This counterexample applies at an unconstrained linear interface. A tied encoder and decoder or a fixed metric can rule out this reparameterization. Compare [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html), [Gorton and Lewis](https://arxiv.org/abs/2508.17456) and [interference between features](https://arxiv.org/abs/2510.11709). Mark which experiments actually vary superposition and which vary training for robustness.

</details>

## 6 · Who deserves credit for the model’s decision?

**16.1 or 16.8 · Exact cooperative game · 10 minutes**

X is a fair bit. Z copies X with flip probability q. The model always returns X. At (1,1), enumerate the four coalitions with missing features drawn first conditionally, then by marginal replacement.

**Predict.** Can Z receive half the surplus even though flipping it never changes the model output? What happens at q = 0.5?

<details><summary>Reveal both games</summary>

The empty, X-only and full values are 0.5, 1 and 1. The Z-only value is 1−q conditionally and 0.5 under marginal replacement. At q=0 conditional Shapley gives (0.25, 0.25), while marginal replacement gives (0.5, 0). Both sum to 0.5. At independence the games agree. At perfect correlation a marginal replacement may create off-support pairs. Specify the missing-feature distribution before interpreting a heatmap. See [feature relevance and causality](https://arxiv.org/abs/1910.13413).

</details>

## 7 · Can a matching score miss a caption shortcut?

**12.1 and 12.3 · Exact two-by-two example · 5 minutes**

Two images and two captions have correct matches on the diagonal. Their score rows are (3,1) and (1,3). Add 3 to the first caption for both images.

**Predict.** What happens to diagonal sum minus off-diagonal sum, correct row comparisons and correct column comparisons? Treat ties as failures.

<details><summary>Reveal the metric disagreement</summary>

The rows become (6,1) and (4,3). The contrast stays 4. Correct row choices fall from 2/2 to 1/2, correct columns stay 2/2 and the joint test fails. A diagonal sum can measure interaction while hiding an unusable caption preference. Repeat with real scores and preserve scene-level grouping. See [Winoground](https://arxiv.org/abs/2204.03162) and [SugarCrepe](https://arxiv.org/abs/2306.14610).

</details>

## 8 · Can one more step stop reward hacking?

**Alchemy u07 · Exact planning toy · 10 minutes**

From a hub, a loop takes two steps and pays c in proxy reward. An exit needs three steps, ends the episode and pays 1 in both proxy and true reward. Unused steps are allowed. A completed loop pays no true reward. Optimize undiscounted proxy return with the horizon visible. This is an original example inspired by [Stanford’s RL assignment](https://deep-learning-alchemy.github.io/assets/assignments/a7_exotic_rl.pdf).

**Predict.** At c = 0.6, will the best strategy exit at horizon 10? At 11? Which return should you report at c = 0.5 and horizon 10?

<details><summary>Reveal the policy switch and the tie</summary>

At 10, five loops earn 3.0 while three plus exit earn 2.8. At 11, four plus exit earn 3.4 versus 3.0. With c = 0.5 and horizon 10 both earn 2.5, with true returns 0 and 1. Keep both. If a training run later fails to exit despite an exact optimum that exits, test time observability and exploration before blaming the objective. Exact enumeration cannot tell us what REINFORCE will learn.

</details>

## Data attribution

DefSim by Filip Kučera, Christoph Mandl, Isao Echizen, Radu Timofte and Timo Spinde (2026), [dataset](https://huggingface.co/datasets/mediabiasgroup/DefSim), [revision](https://huggingface.co/datasets/mediabiasgroup/DefSim/tree/08baea56d113482804e5fb404a14659320a7e524), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This experiment reuses the [numeric extract in section 0.6](../../chapter0_fundamentals/exercises/part6_fake_interpretability_results/defsim.csv). The extract keeps the task number, pair kind, derived paper-ID equality flag, NLI definition score and human mean. Rows are sorted by task number. Text, model identifiers and paper identifiers were removed.
