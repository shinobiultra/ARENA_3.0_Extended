# 02 · Read a disagreement by aligning its axes

**Question.** If ablating a set of heads makes the loss improvement across a document smaller, must it also damage few-shot accuracy? Write the weakest extra assumption that would let you predict the latter.

**Pair.** Olsson et al., [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), 2022 research article, Desk A5. Yin & Steinhardt, [Which Attention Heads Matter for In-Context Learning?](https://arxiv.org/abs/2502.14010v1), 2025 preprint snapshot. Use at W07, then again at W54. Allow 29 minutes.

## Two columns on the same page

| Minute | Read or do | Write in the margin |
|---|---|---|
| 0–4 | In Olsson, open [In-context Learning](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#in-context-learning-key-concept) and [Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#definition-of-induction-heads). | Define the behavioral score separately from the head classifier. |
| 4–9 | Draw A B … A, cover the next token, and identify where the final query should look. Then read [Argument 3](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-ablations) beside [Argument 6](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-extrapolation). | Name the models for which a knockout was actually performed. |
| 9–15 | Open [Yin pp. 4–5](https://arxiv.org/pdf/2502.14010v1#page=5), search **exclusion**, and read footnote 3 before Figure 4. | Copy the two score definitions with arrows for improvement. Describe a head high on both scores. |
| 15–21 | On [p. 7, Figure 4](https://arxiv.org/pdf/2502.14010v1#page=7), cover the bottom row. Predict it from the center row, then check. | Which comparison changes the ablated set? Which changes the outcome? |
| 21–29 | Use the arithmetic below and close the papers. | State a disagreement that survives putting both authors on one sign convention. |

The induction signature is a conjunction. At the second A, the query should retrieve the earlier **B position**, whose key can carry information about its preceding A. The write should promote B. Looking at the first A and copying A would fail this test. Repeated random sequences help separate it from memorized lexical continuations. A function-vector (FV) score instead tests how an individual head’s output can convey a demonstrated task under a causal intervention. A head can score well on both.

## Cover the evidence before reading this

| Illustrative condition | Loss at 50 | Loss at 500 | Few-shot correct / 100 |
|---|---:|---:|---:|
| Intact | 4.0 | 3.4 | 80 |
| Remove set I | 4.2 | 4.0 | 79 |
| Remove set F | 4.6 | 4.0 | 49 |

Compute three quantities for each ablation. Use the loss difference in each paper’s order, then change in few-shot accuracy. A colleague argues the larger loss at position 500 identifies the more important few-shot mechanism. Referee this statement.

<details><summary>Resolve the sign and the disagreement</summary>

Olsson’s written convention is $L_{500}-L_{50}$, giving $-.6,-.2,-.6$. Yin’s §4.1 explicitly flips the order, yielding $.6,.2,.6$. More positive means greater improvement under Yin. The loss benefit falls by .4 under I and stays fixed under F. The accuracy drops are 1 and 31 percentage points. At position 500 the ablated losses tie. Even a constant benefit can hide deterioration at both positions. A common sign alone cannot align these estimands.

Olsson’s strongest causal evidence concerns small attention-only models. The authors distinguish MLP models and state that full-scale ablations were unavailable. Yin and Steinhardt study 12 models, 70M to 7B parameters. They test few-shot accuracy on 19 tasks with 100 prompts each and token-loss difference on 10,000 Pile examples. In the exclusion comparison, the top candidates by one score cannot come from the top 2% by the other. The center row of Figure 4 favors a stronger role for FV heads in few-shot performance. The bottom row and §4.2 report a larger effect of induction-head removal on token-loss difference in models over 345M. The headline depends on which behavior was measured.

Exclusion changes the question to the contribution of the remaining eligible heads. It does not randomly assign a cognitive function. Model size, ordinary loss cost, redundant routes and ranking quality remain potential sources of different effects.

</details>

## Make your own discriminator

Create a private glyph-to-word task. In one family the answer is always the most recent demonstrated partner. In a second, a known transformation maps even unseen glyphs. In a third, a repeated exception conflicts with the transformation. Keep the number of examples, symbol frequencies, answer vocabulary and every query’s position matched. Use a held-out family for head selection. Compare intact margins, both matched ablations and equally costly random groups. Report per-task effects and each token loss separately.

If a single pre-existing retrieval preference per prompt predicts both ablated conditions on the conflict panel, a post-ablation switching story loses force. Put [the W54 claim](../../Editorial/README.md) beside the [two-stratum rival](../../../Notes/02-ICL.md) before attributing a second mechanism.

**Return from memory.** In two days explain why the key at B can carry A. In nine days supply an example where a larger loss difference reflects damage early in the context. In a month propose the same test for audio labels under a recording-style shift. Keep the physical event and the word assignment separable.

[Previous · framework](01-Framework.md) · [Next · superposition](03-Superposition.md) · [Sprint map](README.md)
