# A strong pair without a winning singleton

**Primary result.** The largest first contribution on 74 discovery photos came from final-layer head 5, numbering from zero. On 148 new photographs it still has the largest first contribution, last contribution and Shapley value among heads in both displays. It **fails** the registered criterion in both. The distinction between largest and sufficient matters.

The score is cat minus dog, averaged over two caption families. Replacing all 12 head outputs and the residual with their counterparts from the CAT presentation changes the score by T relative to the DOG presentation. First and last columns ask how much a group adds alone and how much the full effect loses when the group is omitted. Both must exceed half of T with T above one logit. All averages give species equal weight and breeds equal weight within species. See [the gate](Design.md), [group tie rules](Groups.md), [complete report](report.txt) and [scores](hold.npz).

| Panel | Group | T | Half of T | First | Last | Both above half? |
|---|---|---:|---:|---:|---:|---|
| Discovery · lower | H5 | 9.163 | 4.582 | 4.003 | 4.063 | No |
| Evaluation · lower | H5 | 9.067 | 4.533 | 4.084 | 4.031 | No |
| Evaluation · upper | H5 | 7.837 | 3.918 | 3.392 | 3.571 | No |
| Discovery · lower | H5 + H8 | 9.163 | 4.582 | 6.436 | 6.527 | Yes |
| Evaluation · lower | H5 + H8 | 9.067 | 4.533 | 6.412 | 6.439 | Yes |
| Evaluation · upper | H5 + H8 | 7.837 | 3.918 | 5.336 | 5.569 | Yes |

For the chosen head the first and last contributions vary substantially across photos. It passes both endpoints on 28.5% by weight in the original display and 19.0% in the altered display. Deleting any one breed leaves the weighted mean decision negative. The bottleneck relative to half the total ranges from −.518 to −.491 logits on the original and −.546 to −.516 on the altered display. These are sensitivity calculations on fixed inputs. They are not independent replications.

**Secondary group result.** Of 4,095 possible nonempty head groups, 1,920 passed in discovery. Only one pair passed, H5 with H8. We locked it before computing the new games. Of 1,865 groups that pass both evaluation displays, exactly one has size two and none are singletons. The winner also chosen with hindsight is that same pair. H1 + H5 meets the criterion on the lower display only. In every group search the residual remains in the complement. Large groups give overlapping explanations. They do not constitute thousands of independent findings.

**Forecaster's scorecard.** I gave the head itself .25 to pass, the top standalone head .60 to retain the top Shapley rank on the original display, .75 to a group of three or fewer passing with hindsight and .55 to the carried residual having less than 10% of T by absolute Shapley contribution on the original evaluation display. The first event did not occur. The other three occurred. On that display H5, H8 and the incoming residual respectively receive 45.61%, 25.30% and 7.01% of T by Shapley allocation. After changing to the supervised [centroid observer](../Crossed/README.md), they receive 60.71%, 7.52% and 7.05% of the new total. The encoder has not changed. The new total is .07044 in different units. These are signed allocations of a mean score change. They need not be bounded like probabilities.

## What if the group goes in the middle?

**A follow-up prompted by the results.** The group can enter after any subset of the remaining ten heads and the residual. Each of the 148 photos in two displays gives 2,048 such contrasts. We checked them all. For G = {5,8}, define a margin of success in context S

$$R(S)=v(S\cup G)-v(S)-\frac{v(N)-v(\emptyset)}{2}.$$

On the supplied native scores, **all 606,208 margins are strictly positive**. T exceeds one logit for every photograph in both displays. The smallest relative gain is 55.32% below and 52.70% above. Try the latter case in the desk. Choose **Maine Coon 121**, upper strip, native observer and H5 + H8, then ask for the minimum. The worst predecessor mask is 1,756. The score gain is 3.99136 on a full change of 7.57445. Its slack is .20414 logits. One observation below half would have refuted this stronger property in the table.

![Worst contribution over every possible background of other components on each of 148 photographs](contexts.png)

**Do these two heads need each other?** Try an alternative using only their individual effects. Keep both out of S. Add $v(S\cup\{5\})-v(S)$ to $v(S\cup\{8\})-v(S)$. Neither term includes the other replacement. This sum already exceeds half of T in every measured context. The minimum slack is .42139 on the lower strip and .26317 on the upper. Interactions of both signs occur, ranging from −.838 to +.408 on the lower display. The half-effect result alone gives no reason to invoke synergy. Nor is the pair's combined intervention generally equal to the sum.

**Did a decision change?** On the lower strip 145/148 photos switch signs between the two natural endpoints. Yet only 20 have a strict negative-to-positive decision change from adding this pair in every one of the 2,048 contexts. On the upper strip the corresponding counts are 112 and four. Across contexts there were 194,687 and 91,935 strict switches out of 303,104 per display. These raw counts answer a different question from the hierarchical averages. A score of −9 can gain six logits and remain negative. Check [the full calculation](contexts.txt) with `python contexts.py`.

**Arithmetic versus implementation.** A bound δ on each score would bound each arbitrary-context slack error by 3δ. At the two extreme contexts, cancellation improves this to 2δ. The checked forward calls have maximum native absolute discrepancies under .000015 logits. They do not prove a uniform bound. The numerical result above refers to the saved table. No confidence interval over the distribution of words follows.

## What is the mechanism?

One weighted discovery contribution from H5 averages to 4.11695 logits over random insertion order, exceeding both its first and last effects. The discrepancy from the average of those two endpoints is .08396. A table containing only additive and pair terms could not produce this. The effect survives on the evaluation data at .07803 and .04291. The MLP and several normalizations come after the replacement. They can generate nonlinear interactions even though the heads do not communicate with one another at the chosen cut. A head can also receive information computed by many earlier layers. The experiment cannot by itself identify a glyph reader, a semantic feature, a single direction or the complete circuit.

The alternate observer separates another question. The same word sensitivity can have very different consequences when one changes the observer's threshold. See [the independent threshold follow-up](../Crossed/CalibrationResults.md). Then [change the nouns entirely](../Lexicon/Design.md). Predict what will happen on a truck and a frog before inspecting their results.

## Change the order of the quantifiers

Here is a harder threshold question. Can you choose **one** threshold so that switching the pair changes the decision for every configuration of the other eleven bits and for every photo? First allow a different threshold per photograph. With the two selected heads absent, let $a_i$ be the largest score over other choices. With both present, let $b_i$ be the smallest score. Exactly the thresholds in $(a_i,b_i)$ flip the decision in every context for that photograph.

<details><summary>My answer, after examining the scores</summary>

Every interval is nonempty on both displays. The worst gap is 1.383 logits on the lower display and .930 above. Nevertheless *no single threshold* serves every photograph. An oracle that sees all labels and scores can choose one common threshold to make at most 100 of the 148 original photographs switch in all contexts. On the changed display the limit is 96. Maximizing the balanced fraction instead gives .50 and .48. See [the calculation](separate.py). This exploratory test concerns whether a switch happens, independent of which class is correct.

The earlier 606,208-case inequality kept all other players **fixed across each comparison**. Allowing different background choices between the two runs, the worst-case gap still exceeds half of T on only 69 and 51 photographs respectively. A universal statement over matched pairs can be true even when the universal statement over arbitrary pairs is false. Name the matching assumption whenever you report the stronger-looking number.

</details>
