# 07 · Specify the counterfactual before naming the direction

**Question.** Two internal edits both move a prediction toward a donor. One changes only the proposed causal variable, the other silently changes its context. What would let you tell them apart?

**Primary reading.** Geiger et al., [Causal Abstraction](https://arxiv.org/abs/2301.04709v4), JMLR 2025, Desk X30. Pair Makelov et al. [on the subspace illusion](https://arxiv.org/abs/2311.17030v2) with Wu et al. [in reply](https://arxiv.org/abs/2401.12631v1), Desk X31 and X32. Suggested W23. Allow 34 minutes. The versions matter for signs and page numbers.

## Read the disagreement in the right order

| Minute | Action | Record |
|---|---|---|
| 0–5 | Start at [Figure 1, p. 23](https://arxiv.org/pdf/2301.04709v4#page=23) of Geiger et al. Redraw two lower equality tests and one equality of results. | What else must be held fixed when only the left result changes? |
| 5–10 | Work backward through Definitions 44, 46 and 48 on pp. 21–23. | Base, source, variable, alignment, intervention distribution, comparison at output. |
| 10–16 | Cover the patched point in [Makelov Figure 1](https://arxiv.org/pdf/2311.17030v2#page=3). Recombine one projection and the orthogonal complement. | Can a direction read a naturally varying coordinate but write to an ordinarily dormant one? |
| 16–22 | Compare [Eq. 4, p. 13 and Table 1, p. 14](https://arxiv.org/pdf/2311.17030v2#page=14) with [Wu p. 6](https://arxiv.org/pdf/2401.12631v1#page=6). | Which rows support movement of a margin? Which support a correct counterfactual? |
| 22–34 | Solve both examples below before reading the supplementary [Delta dispute](../../../Practice/07-Dispute.md). | Give a narrow claim you would accept even if the preferred interpretation fails. |

## Work the high-level model first

Let $U$ indicate equality of the first pair of glyphs and $V$ equality of the second pair. Output $Y=1[U=V]$. Your base has $(U,V)=(1,1)$, your source $(0,0)$. Both answers are one. Swap only $U$. What answer should the network produce? What score could a model get by copying the source’s output on these particular tests?

<details><summary>Derive interchange accuracy</summary>

The intended hybrid is $(0,1)$, giving zero. Copying the source answer fails every such test. More generally the source answer agrees with the intended hybrid here exactly when $V_{\rm source}=V_{\rm base}$. If that happens on 95% of the evaluation distribution, a pure copier gets 95%. Report the change-of-context stratum. A balanced factorial panel is one way to avoid accidental agreement.

An alignment specifies how a low-level intervention corresponds to the variable change above. In a simple distributed case choose orthonormal columns $Q$ and use $h'=h_b+QQ^\top(h_s-h_b)$. This preserves the orthogonal complement of the base. Interchange intervention accuracy averages agreement between the intervened low-level output, mapped as specified, and the intervened high-level output over the declared intervention distribution. A high score is conditional on that distribution and can coexist with poor performance on rare intervention types. A finite perfect panel cannot guarantee uniqueness or generalization.

</details>

## Read the same row two ways

Makelov et al.’s Table 1 reports 46.7% fractional logit difference decrease (FLDD) and 4.2% interchange accuracy for the MLP direction, versus 140.7% and 74.8% for the residual direction. The reply on p. 6 questions treating small MLP interchange accuracy as evidence that the variable was successfully exchanged. Continuous movement is informative for sensitivity even when the desired discrete reply fails.

Let baseline gaps $m_i$ for three examples all be 1. After an edit the gaps are $(-4,.9,.9)$. The intended counterfactual is a negative gap for each. Compute average FLDD and flip fraction. Does the average alone imply a majority flip? What happens near zero?

<details><summary>Audit the implication</summary>

Per-example FLDD is $1-m'_i/m_i$. The values are $5,.1,.1$, averaging $1.7333$ or 173.33%. Only one of three flips. Conversely three original gaps of 1 changed to .001 give 99.9% FLDD and zero flips. Large ratios can be dominated by a subset with small baseline denominator. Preserve the joint distribution, sign, near-zero count and original task correctness. A margin decrease and discrete causal agreement deserve separate estimates.

Separately, take a low-level state $h=(2,0)$ and donor $s=(-2,0)$, with output reading only the second coordinate. A swap along the unit direction $(1,1)/\sqrt2$ gives $(0,-2)$. The native output on both examples was zero. The change is real but it exploits a coordinate never activated by these natural inputs. Identifying this possibility in a toy does not establish that it caused any one empirical result.

</details>

## Transfer to paired images

Use [Features 03](../../Features/03-Bridges.ipynb). Rerender only the shape under the **base** background. Independently vary whether the donor shares the background. Include same-shape donors to test unwanted side effects. Before fitting an alignment choose how to count infeasible hybrids. After fitting, freeze the map and score against the rerender on unseen combinations. Distinguish an edit changing a decision from a claim that the model ordinarily computes the proposed variable this way.

**Return from memory.** After two days write the swap operator and test the identity when source equals base. After nine days construct a majority-flip failure of your own. After a month use the same logic to test a demographic descriptor edit while holding persona and scene fixed. Explain why a prompt-level intervention cannot isolate lived social identity.

[Previous · AtP*](06-AtP.md) · [Next · dictionaries](08-SAE.md) · [Sprint map](README.md)
