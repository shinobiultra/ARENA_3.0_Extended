# Which caption goes with which light?

[Exercise notebook](01-Wiring.ipynb) · [Worked notebook](01-Wiring-solutions.ipynb) · [Diagram code](views.py) · [Independent integer audit](checks.py)

A verifier sees a left lamp, a right lamp and a caption with one claim about each. It should give a point for each true claim, subtract a point for each false claim and average. You receive a circuit that matches **every** discovery score. It even predicts every change caused by removing one more edge. Your job at the lab meeting is to test whether the original model knows left from right.

**Start here after [Vision 03](../Vision/03-Routing.ipynb) or [Coalitions 01](../Coalitions/01-Players.ipynb).** Bring broadcasting and basic reverse-mode differentiation. Use the [Studio environment](../requirements.txt). The construction is synthetic and deterministic. It uses no checkpoints, images from outside the lab or network calls. The graph encodes the two binary lamp observations and two text claims directly. It isolates the problem of assigning words to positions after recognition. All numerical outcomes for these cards are local calculations.

![Ten intervention sites across two encoders, two products and a final weighted sum. Gates 0 to 3 enter the encoders. Gates 4 and 5 carry the means, 6 and 7 the differences, 8 and 9 the products.](wiring.png)

**Try it on paper.** Take one card with both lamps on and both claims saying “on.” Take a second with both off and both saying “off.” Both score one. In the first card, replace only the first lamp using the second card. Predict whether the result reveals which text slot it was compared with. Now choose one more wire to replace. Write what an actual card would look like if the intervention could be realized physically.

## Suggested 90-minute investigation

| Minute | Action | Evidence to bring to review |
|---|---|---|
| 0–20 | Trace one message through two layers. Replace an encoder input, then one output. | Scores from the two changes and one failed cache implementation that would confuse them. |
| 20–32 | Search all 1,024 binary graphs. Lock a smallest exact graph. | A lower bound on its size, a sufficiency argument and a singleton control. |
| 32–47 | Follow a straight path through continuous gates. | An exact polynomial integral and a reason more quadrature points may buy nothing. |
| 47–64 | Distinguish two wiring hypotheses from opposite ends of the graph. | A cheapest experiment from each end, a finite interaction and a mixed derivative. |
| 64–74 | Expand the input grammar and vary the donors. | A physical witness, an impossible intermediate state and a count reconciled without code. |
| 74–90 | Infer a five-slot verifier using only its public scalar scores. | A predicted error on an unseen card and a proof of the required number of questions. |

Use the [Atlas](../Atlas/Handbook.md) plans for **8.2**, **8.4** and **8.5** to revisit the same result from three perspectives. Which quantity was approximated? Which search error is still possible after exhaustive enumeration? What input distribution would have made our competing hypotheses distinguishable?

## Three paper checks · an extra 15 minutes

### 1 · What is actually being pruned?

In the [reading desk](../Reading/README.md) open **X29**. Read [Conmy et al. v4, Algorithm 1 on p. 6](https://arxiv.org/abs/2304.14997v4), lines 5–7. Calling the divergence from the original output $D(H)$, compare $D(H_{\rm new})-D(H)$ with the threshold. For a hypothetical sequence of two deletions, let the divergences from the original be 0, .009 and .018 nats with threshold .01. Which step fails? Should an exact search fix the resulting problem?

<details><summary>Check against the paper’s actual counterexample</summary>

Both incremental costs are .009, so both deletions pass, even though the cumulative .018 exceeds .01. A global bound on final loss would address the accumulation. It would leave the choice of examples and intervention semantics open.

Read Appendix M on p. 34, Figure 23. Both inputs to an OR gate are active. ACDC keeps one. The first can be pruned, the next is needed. Changing search order can matter there. In our lab the analyst sees every mask at once and chooses exact per-card agreement. A failure even after that search demands a different explanation. This exercise uses the paper’s cached-donor idea and replaces its procedure and objective.

</details>

### 2 · Does a complete attribution answer the question?

Read [Sundararajan, Taly and Yan v2, p. 3, Proposition 1](https://arxiv.org/abs/1703.01365v2), also **X33** in the desk. In our polynomial setting the integrated partial derivatives along the straight path sum to the endpoint score difference. Give one way two very different vectors can each sum to zero. Then explain why even **identical pointwise gradients** on a line need not identify the function away from that line.

<details><summary>Test the shortest rival you can write down</summary>

Use $f(a,b)=0$ and $h(a,b)=(a-b)^2$. All values and first derivatives agree on $a=b$. At $(1,0)$ their values differ by one. The second model has mixed partial $-2$ even along the line. In the lab the two verifiers’ gate gradients can disagree only when at least one modality’s two slots split. This exposes how the other modality is assigned.

</details>

### 3 · Why do two path methods need different tests?

Read [Hanna, Pezzelle and Belinkov v2, p. 4, Eqs. 2 and 3](https://arxiv.org/abs/2403.17806v2). Point to the quantity being interpolated, the difference multiplying the average gradient and the gradient’s receiver. Then read Figure 3 on p. 6 and the discussion of subject–verb agreement on p. 7. Predict what happens to a high-scoring edge if the selected circuit leaves its sender without any parent.

<details><summary>Reconstruct one numerical comparison</summary>

EAP-IG interpolates input embeddings, evaluates a receiver gradient and multiplies by a difference between the sender’s two endpoint states. This notebook treats the ten edge gates themselves as independent input coordinates, moving from all cached to all live. A marginal change on a gate can affect a downstream live sender. The gate attribution identity derived here applies to this chosen function of gates.

Section 4.3 reports that EAP’s 100- and 200-edge candidates on subject–verb agreement are pruned to nothing. At a nominal budget of 1,000 edges, the reported remaining counts are 807, 916 and 970 for EAP, EAP-IG and EAP-IG-KL. That means 193, 84 and 30 edges removed. Ask which budget you would hold fixed when comparing a ranking, an implemented graph and a compute limit. These counts describe the authors’ study. Our example makes no empirical comparison of those algorithms.

</details>

## After locking your claims

Run `python checks.py` in this directory. The script starts from a donor expansion of each bilinear branch in integer quarter-units. It separately checks the two- and five-slot answers. Keep three levels of evidence apart.

1. **On the discovery cards.** A compressed graph can be exact for the specified interventions.
2. **On every card in the chosen grammar.** A new physical card may expose a binding error. Ask which combinations were missing when you selected the graph.
3. **Beyond the fitted family.** Recovering the complete input–output matrix of a bilinear model leaves its internal realization open. An attention-based alternative might not even admit one fixed matrix. Test predictions on unused combinations and report signed discrepancies before naming a route.

<details><summary>Instructor key · do not open before the challenge</summary>

On the four repeated-slot cards crossed with all four discovery donors, eight graphs are exact. The unique shortest graph retains seven messages. It also reproduces the full model’s response to all single additional deletions. The two opposite wirings agree on all 352 boundary measurements, counting two endpoints, ten single removals and ten single restorations for each ordered pair. These are function evaluations on one fixed graph.

With opposite cards, deleting two messages can distinguish the wirings. Restoring from the donor requires five. Thirty-two masks separate them on that pair. The two-deletion example changes a physical card. A five-restoration example gives the same four inputs but keeps a donor branch, producing a score of two in the straight verifier. Its intact range is $[-1,1]$.

Over the expanded grammar, the rival is right on 12 of 16 cards. The short graph is right on 48 of 64 base–donor combinations with discovery donors and 152 of 256 with unrestricted donors. All ten edges are needed for exactness on this last panel. Under the assumed balanced bilinear family, sixteen probes determine the five-slot verifier. It gives the advertised score on 148 of 1,024 cards. The maximum absolute discrepancy is 1.16.

</details>

### Return without the keys

- **Tomorrow.** Draw the graph from the ten wire numbers. Explain why using a cached base value at every live edge erases upstream effects.
- **Day 7.** Derive both minimum costs without drawing all 1,024 graphs. Tell a colleague when a finite interaction equals a single local mixed partial.
- **Day 30.** Change the verifier to three lamps with unknown row and column sums. Supply a counterexample to using just four pair probes and derive an alternative recovery scheme.
- **Day 90.** Take a measured final-block effect from [Coalitions](../Coalitions/Results.md). Propose a separate cross-layer test with physical counterfactuals, costs for both removal and restoration, matched controls and a decision rule. Write down what the test would leave unidentified.

<details><summary>Check the three-lamp return</summary>

Keep the scaling $1/3$ and allow any nonnegative matrix. Four pair scores provide at most four scalar linear constraints on nine coefficients. A baseline and isolated flips would supply the missing row and column information. The pair-only ambiguity can be made concrete. Keep the first two text indices as the only flipped ones. The changes from adding a small constant to the first two entries of one row cancel for each of those two text probes, since one text sign flips and the other stays positive. For recovery, query the baseline, all isolated flips and all nine joint flips. Each four-point difference gives $4W_{ij}/3$ without knowing the margins. Alternatively, for three slots the three distinct single-flip vectors form an invertible matrix $P$ with eigenvalues $1,-2,-2$. Nine paired scores alone give $PWP^\top/3$ and determine $W$.

</details>
