# 09 · What does one arrow in an attribution graph buy you?

**Question.** A replacement model replays every logit on the original prompt to numerical precision. Does that validate the graph’s prediction when an upstream feature doubles? Mark your forecast before inspecting how the match was achieved.

**Pair.** Ameisen et al., [Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html), March 2025 methods article, Desk A32. Merullo et al., [Replicating Circuit Tracing for a Simple Known Mechanism](https://www.goodfire.com/research/replicating-circuit-tracing-for-a-simple-mechanism), Goodfire research post, 2025, Desk G11. Suggested W21–24. Allow 32 minutes.

## Read the graph backwards

| Minute | Action | What to identify |
|---|---|---|
| 0–5 | Start at [Missing Attention Circuits](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#limitations-attention). Read the induction example. | Which mechanism from walk 02 would be partially invisible? |
| 5–11 | In [Architecture](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#building-architecture), follow one feature to every layer it can write to. Read [The Local Replacement Model](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#building-local-replacement). | Sketch the native MLP, replacement and prompt-specific correction as separate objects. |
| 11–17 | Cover the equation in [Constructing an Attribution Graph](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#graphs-constructing). Draw a source, two permitted linear paths and a target. | Which quantity is a fixed virtual weight? Which depends on this prompt? |
| 17–24 | Compare [constrained patching](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#graphs-interventions) with [Evaluating Mechanistic Faithfulness](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#evaluating-model-faithfulness). | Which effects may be missing even if the validation succeeds? |
| 24–32 | Read [Goodfire’s feature 425104](https://www.goodfire.com/research/replicating-circuit-tracing-for-a-simple-mechanism#feature-425104), cover the heatmap, then check [the limitations](https://www.goodfire.com/research/replicating-circuit-tracing-for-a-simple-mechanism#limitations-and-future-work). | Which prompt determined the candidate list? What did the two feature diagnostics disagree about? |

## Recover one edge

An SAE reconstructs a state. A transcoder tries to reproduce a transformation. A cross-layer transcoder (CLT) feature reads from the stream at one layer and can write through separate decoders to the estimated MLP outputs at that layer and later ones. This creates several paths into one downstream preactivation.

In the local replacement model on a fixed prompt, the authors freeze attention patterns and normalization denominators. They restore the original discrepancy between each native MLP write and its CLT reconstruction. Linear paths connecting two features without crossing another MLP or CLT activation induce a virtual weight $w_{st}$. Multiplying it by source activity $a_s$ gives a direct edge attribution $a_sw_{st}$ to the target’s **preactivation**.

**Cover first.** A feature with activity 3 has two linear paths of effective weights $+.8,-.5$. The remaining target input is $-.7$. The target’s nonlinearity in this toy is ReLU. Predict the edge, current target activity, and activity change from deleting the source. What if only its positive decoder path is removed?

<details><summary>Verify at the right boundary</summary>

The virtual weight is .3. The edge contributes .9. Total preactivation is .2 and the target emits .2. With the source deleted it emits zero, an activity change of −.2. Removing only the positive path changes the preactivation by −2.4 and also suppresses the target. Matching the downstream binary event therefore does not identify which edit occurred. In the actual paper the range of decoder writes matters. Constrained patching modifies writes throughout that range and prevents within-range MLP recomputation in response to the earlier changes. Attention patterns stay fixed in the described perturbation experiments.

Suppose a native scalar branch gives $f(x)=x^2$ and a surrogate gives $T(x)=x$. At $x=2$ the error is 2. Add this fixed error to the surrogate and both give 4. At $x=3$ the corrected surrogate gives 5 and the native gives 9. The original prompt match follows from the construction. The perturbation is an additional empirical question.

</details>

## Referee two validations

Ameisen et al. report Spearman correlation .72 between influence scores and relative feature-to-feature ablation effects. Ordering can be useful for selecting experiments. Even perfect rank agreement allows systematic magnitude error. Separately, the authors compare perturbations in the native and replacement models and report degradation with depth.

Merullo et al. trained CLTs on GPT-2 small and selected influential features from one prompt involving the year 1711. They report that feature 425104’s high-activation examples suggest dependence on the largest input year. The attribution heatmap instead gives a strong preference for output years over 60 that varies little with the input year. One plausible rival is a broad prior for high numbers plus context supplied by other features. A second is a mismatch between the isolated attribution and the full interaction.

**Your follow-up.** Cross input year with an independent distractor year on an untouched template family. Keep the candidate output years fixed. Measure activation, projected write and exact logit-margin effect separately. Compare the frozen-attention assay with free QK recomputation. If the year-sensitive behavior appears only when attention can change, narrow the graph claim. In [V3](../../Vision/03-Routing.ipynb), a keys-only rescue illustrates a route that fixed attention cannot test.

**Return from memory.** After two days derive the virtual weight for two decoder paths. After nine days explain the difference between exact replay and a finite-edit prediction. After a month rerun the design with a spatial relation in place of a number, including a non-relational distractor.

[Previous · dictionaries](08-SAE.md) · [Next · faithfulness](10-Faithfulness.md) · [Sprint map](README.md)
