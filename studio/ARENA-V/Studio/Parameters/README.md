# Can two perfect explanations disagree?

[Exercise notebook](01-Masks.ipynb) · [Worked notebook](01-Masks-solutions.ipynb) · [Independent integer audit](checks.py)

A camera scores the caption “tile A is white.” The intact system ignores tile B. Two explanations pass the same exhaustive tests of their mask losses on development cards. Which of them will still ignore B when you remove everything the explanation calls unnecessary?

**100–130 minutes on one CPU thread.** Install the [Studio environment](../requirements.txt), start a fresh kernel and work from the exercise notebook. The lab uses PyTorch and Matplotlib, with no network calls. It supplies explicit image and text encoders. All images, captions, weights and observations in the experiment are invented. The paper values below are author reports. This is a controlled test of what a measurement establishes. It does not train a decomposition or replicate the large-model results.

- **First hour.** Derive a damage bound for fractional masks, catch an omitted residual and construct two rank-one decompositions with the same target, component count, ranks and norms.
- **Second hour.** Lock the shortest explanation at a specified budget. Change the image. Compare paired decisions and solve an inverse problem using four scalar observations. Finish with a nonlinear reader that breaks the certificate.
- **After the lab.** Run `python checks.py` in this folder. This independent standard-library calculation uses the two local factors of each row. It checks all development masks and enumerates every possible card and one-tile caption. It never imports notebook solutions.

### Where to put it in the long course

Start after [Features 02](../Features/02-Dictionary.ipynb) and the [reading desk](../Reading/README.md) assignments **G14, G15 and G16**. Keep the following question open while reading. Does the proposed unit tell us which parameters matter on one example, how a computation is organized, or both?

| Return to the [Atlas](../Atlas/Handbook.md) | Bring this calculation |
|---|---|
| 6.4 · Transcoders and attribution graphs | Compare a retained activation reconstruction residual with an explicit parameter residual that has its own mask. Write the unmodified model as a sum before interpreting any removal. |
| 8.7 · Circuit tracing | Compare a local approximation with the signed finite gap. A contribution can change sign under a different image even though the same named parameter is used. |
| 18.2 · Sparse and modular training | Compare the number of mandatory parts with a fractional mass budget. Which weights can ever be absent? Which computation is sparse before analysis? |

## A 20-minute reading defense

**Minutes 0–4 · Which object is being compressed?** Start with [Braun et al., APD v4](https://arxiv.org/abs/2501.14926v4), pp. 6–7 §2.2 and Figure 2. Identify the attribution step, the selected subset and the loss applied to it. Then open [Goodfire’s G14 post](https://www.goodfire.com/research/stochastic-param-decomp), “Technical details,” and [Bushnaq, Braun and Sharkey, SPD v2](https://arxiv.org/abs/2506.20790v2), pp. 4–5 Eqs. 3–4. A learned importance $g$ sets a lower bound for each mask. The source $r$ supplies the remaining freedom, $m=g+(1-g)r$. For $g=.8$, averaging uniform sources gives a mean mask of .9. A mandatory bit, a floor and a sampled mask have different meanings. Predict which one you need to reconstruct an intervention.

**Minutes 4–9 · Who sets the adversary’s rules?** Compare [Goodfire’s G16 article](https://www.goodfire.com/research/interpreting-lm-parameters), sections 2.2–2.6, with [Bushnaq et al., VPD v1](https://arxiv.org/abs/2610.20748v1), pp. 9–12 and 76. The five loss terms address adversarial and stochastic reconstruction, importance minimality, frequency minimality and a residual parameter penalty. A zero importance permits removal. The residual’s importance is set to zero. A smaller residual norm cannot by itself guarantee a small final score error. In the lab, the simple scalar error makes an exact calculation possible.

**Minutes 9–13 · What was actually measured?** Cover the final rows of VPD Table 4, p. 15. Predict the direction and scale of change as the optimization budget grows. Read footnote 14. The reported evaluation uses a batch of 128 sequences of length 512 and shares each subcomponent’s source across the batch. Importance values can still vary by position. Compare shared sources with separate per-example witnesses in Exercise 3.

<details><summary>Inspect the published numbers after forecasting</summary>

The paper reports KL divergence of 0.8280 at 20 steps, 3.8381 at 80 and 40.2200 at 320. This shows a substantial dependence on the search budget for that measurement. Even the largest value found supplies a lower bound on the supremum of the same search objective. It cannot certify the limit or identify which components a person should regard as meaningful. Appendix B.4, Figure 36 on p. 94, studies training with and without the adversarial term. The training comparison and the evaluation budget sweep answer different questions.

</details>

**Minutes 13–17 · Could a sparse assignment tell the wrong story?** Read [Sønderbek et al., v1](https://arxiv.org/abs/2612.00458v1), p. 4 §3.3 and pp. 7–8 Figures 1–2. The authors compare predicted importance with the structure of reads, writes and cross-layer coupling in toy models. Contrast the intermediate minimality setting for SPD with the sparse assignments of the relational variant. Check which subcomponents survive the figure’s 80% L1 display rule and how a nonlinearity limits the coupling measure. Their criterion is agreement with the computation, which can itself be distributed. A sparse highlight has no automatic interpretation as a sparse route. Their study does not test our card model or establish a failure of VPD.

**Minutes 17–20 · Forecast collateral behavior.** Revisit [G15’s example](https://www.goodfire.com/research/vpd-explainer), then [Vigouroux and Sharkey, targeted decomposition v1](https://arxiv.org/abs/2607.13047v1), p. 5 Figure 4. Distinguish the maximum divergence on two target sequences from a high percentile on general data. Which outcome is invisible to either summary alone? For a bridge to A5, compare [Christensen and Smith, v2](https://arxiv.org/abs/2511.08854v2), pp. 3–5 sections 5–6 and [the induction walk](../Reading/Walkthroughs/02-Induction.md). Ask whether finding a two-step route in a toy model guarantees that a discovered subcomponent in a larger model carries the same role across contexts.

## The harder question · can two local stories be joined?

Read VPD §7.3, especially pp. 64–65, and the grouping limitation on p. 68. Suppose two observations have these signed contributions in a common three-component decomposition. The intercept never changes.

| Observation | Component 1 | Component 2 | Component 3 | Preferred set |
|---|---:|---:|---:|---|
| A | 1 | .5 | −.5 | {1} |
| B | 0 | 1 | 0 | {2} |

Each local set exactly recovers its own observation. Will their union do so? What guarantee for each local claim would suffice to answer without seeing the terms?

<details><summary>Reconcile a failure of aggregation with the mask test</summary>

The full contribution is one in both observations. The union gives 1.5 on A and one on B. A’s preferred omission had canceled. If every superset of each preferred set incurs absolute error at most ε on its own observation, the union is such a superset for each, so both errors are bounded by ε. This assumes a common decomposition, endpoint and intervention semantics. Treating terms 2 and 3 as inseparable changes which supersets are legal. Even perfect union behavior on the two original observations makes no guarantee about a new input.

</details>

## Reviewer’s checklist

- **Parameter fidelity.** Verify matrix reconstruction with and without the residual. Control the rank budget and norms. A simultaneous basis change in both encoders and all matrices should preserve every signed contribution.
- **Intervention coverage.** Fix mandatory components and legal groups before revealing new inputs. Record whether masks are global, per-example, binary, fractional or tied. Averaging over many draws and optimizing a worst case require different evidence.
- **Semantic specificity.** Demand a physical edit of an unnamed pixel with the named pixel and caption fixed. Show per-card decisions beside aggregate metrics. Retain the signed response.
- **Identification.** Separate recovering a member of a proposed family through interventions from identifying how the intact system computes. Report an observationally equivalent explanation and the cost of telling them apart.
- **Failure boundary.** State where the linear proof stops. For the nonlinear extension give an exact interior witness and say why testing all binary masks would miss it.

<details><summary>Expected instructor checks · spoilers</summary>

Both decompositions match on 16,384 development squared errors, with 1,024 signed disagreements. Sixteen mandatory sets minimize the four-component development objective. The selected set has largest development gap .64. It incurs .84 on the new left-caption conditions. The shortest explanations score 12/16 each and disagree on eight decisions. Four one-tile queries suffice and are necessary to identify four independent row signs from the permitted intervention losses.

The larger independent audit evaluates 6,561 cards with eight captions, including right-side captions absent from the first transfer test. Each short explanation gets **40,824/52,488** decisions correct. They disagree on **23,328**. The all-card maximum gap is **1.12**. The .64 tolerance requires all eight binary floors, while the minimum total fixed continuous floor is **24/7**. The continuous solution still uses all eight components. These are exact finite counts for this grammar and model.

</details>

### Spaced returns

1. **Tomorrow.** On $+1,-1$, derive the two MSEs for independent fair bits and independent uniform sources. Tie the two masks and explain why the test changed.
2. **Day 7.** Recover a component matrix from signed basis gaps. Then discard signs. Explain what a double-bright card adds and why a consistent change of coordinates cannot create a disagreement.
3. **Day 30.** Move to a frozen two-tower assistant with two independently adjustable benign scene attributes and paired captions. Compare physical attribute changes with the proposed component’s signed effect. Use independent scene families, a nuisance-only rerender and an untouched endpoint. Give one result that would end the study before you fit a larger decomposition.

**Optional 24 GB follow-up.** First cache two small frozen towers’ 512-dimensional outputs for 2,048 image–caption pairs. Two float32 arrays require 8 MiB together. Factor one linear scoring matrix on CPU and inspect at most eight candidate terms, recording the remainder as an explicitly scored residual. If you also vary the residual, that is nine mask coordinates and 512 corners. Predeclare whether the remainder is fixed or removable. This memory count excludes the encoders and intermediate states. Measure peaks on a small batch. Any fitted factorization must use separate discovery and evaluation scenes. The target becomes the chosen scalar score. A downstream normalization or language decoder can invalidate the corner argument.
