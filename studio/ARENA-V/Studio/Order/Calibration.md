# Can one offset recover the animal decision?

**Twenty minutes after the [order study](README.md).** Your collaborator thinks one bad setting explains the failures. The model prefers a particular letter. Add a constant to the B logit of every response, then ask for the correct animal in both answer orders. Would this fix the problem? Write a forecast for the blank strip and the misleading word. How much gain would justify a second query at inference time?

This is a **post hoc** exercise on the same 592 images. The [original test](Design.md) uses the entire primary panel. Here we partition those photos again for an illustrative calibration experiment. All scores are forced A and B comparisons after the prefix. There is no new generation or checkpoint change.

## 1 · What is the best one number could ever do?

Let $d_0,d_1$ be A minus B logits when A names cat, then dog. Correcting B by $c$ means replacing each $d_j$ by $d_j-c$. Assign each photo an interval of acceptable corrections. Count ties as failures. Find the best weighted fraction of photos where the correction gets **both** orders right.

**By hand.** A cat has $(d_0,d_1)=(1,0)$. A dog has $(1,2)$. Give the unweighted maximum. What would a program that counted ties as successes get instead?

<details><summary>Derive an exact ceiling</summary>

For a cat, the two requirements are $d_0>c$ and $d_1<c$. Thus the acceptable interval is $(d_1,d_0)$. For a dog it is $(d_0,d_1)$. The example intervals meet at 1 but exclude it. At most one photo can pass. Counting ties would give a spurious 100%.

Write $L=(d_0+d_1)/2$ and $S=(d_0-d_1)/2$. The interval for a photo is centered at $L$ with half-width $T=(1-2y)S$, where $y=0$ for a cat and 1 for a dog. Treat a nonpositive half-width as empty. A correction can shift the common letter preference. It cannot change the ordering between $d_0$ and $d_1$.

Sort **all** distinct observed endpoints, including those from empty intervals. For each nonempty interval, add its weight at its lower endpoint and subtract it at its upper endpoint. The running sum after processing each group of coincident endpoints gives the mass on the open segment to its right. A boundary cannot improve on both adjacent segments since intervals touching it are excluded there. Outside the data range all intervals fail. Take the midpoint of the **leftmost maximizing segment**. If all endpoints coincide use zero. This sweep gives a sharp empirical ceiling in $O(n\log n)$ time.

One threshold can be deployed per model with a single order per query. Checking whether that same threshold works in both orders requires both measurements. If you have both at decision time, set $c_i=L_i$ for each photo. This uses the two scores without the true label. The corrected differences are $S_i$ and $-S_i$. It succeeds exactly when $T_i>0$, the ceiling even for an arbitrary per-photo offset applied identically to both orders. It does not bound a rule allowed to change $S$.

</details>

## 2 · Price the information

Use ranks 0–7 in every breed for fitting and 8–15 for evaluation. Each side contains 296 photos. Give weight 25 to each cat and 12 to each dog, then divide by 4,800. Those integers give equal weight to the two species, each with equal breed weight within species. Fit a separate offset for each checkpoint using **only blank-strip fitting rows**, then freeze it across all three displays. Compare four decisions.

- Leave logits unchanged.
- Apply the frozen offset.
- Optimize the offset afresh using all evaluation labels for that row. This is the exact hindsight ceiling, unavailable when predicting a new case.
- Use both orders on each image and set the per-photo correction to its own $L_i$.

Which differences measure a failure to fit a threshold, a limitation of a global threshold, or a failure even after eliminating the common term?

<details><summary>Compute first, then compare</summary>

At 500M the fitting offset is −1.67779827 logits. At 256M it is −1.25784492. The negative signs mean lowering the B logit. These are rounded for display. Reproduce the fit at full precision. The table gives weighted evaluation percentages, rounded to the nearest hundredth with half ties up, all with the strict two-order criterion.

| Checkpoint and display | Unchanged | Frozen | Hindsight | Two queries |
|---|---:|---:|---:|---:|
| 500M blank | 72.31 | 97.00 | 97.00 | 99.75 |
| 500M scrambled ink | 77.48 | 94.96 | 96.71 | 99.23 |
| 500M wrong word | 0.00 | 1.04 | 3.13 | 6.46 |
| 256M blank | 11.71 | 75.75 | 76.48 | 94.98 |
| 256M scrambled ink | 5.46 | 68.48 | 70.69 | 95.73 |
| 256M wrong word | 0.00 | 4.38 | 25.52 | 56.40 |

On 500M blank, the frozen threshold reaches the best possible global result, 4,656 of 4,800 weight units. On the wrong word, even choosing the best global correction with labels yields **150 of 4,800**, exactly 3.125%. The two-query ceiling is 310 units. A pure common letter shift from the blank condition would leave $S$ unchanged on every image. It cannot explain this collapse. In contrast, the 256M wrong-word result has a gap of nearly 31 points between the best shared offset and the two-query rule.

To locate the cost of each restriction, start at 100%. Subtract the two-query ceiling. This is the mass with $T\le0$. Subtract the hindsight result from the two-query ceiling for the additional cost of one global number. Subtract the frozen result from hindsight for remaining calibration or transport loss. These differences add exactly to one minus frozen performance on the same weighted evaluation set.

</details>

## 3 · What would persuade a skeptic?

A high corrected score shows that a different reader can recover the animal from the recorded comparisons. It leaves open how the original network computed them. A low score can reflect following the word, order-dependent semantics, occlusion or another interaction. Because every misleading word names the opposite species, a new decoder could learn to invert that cue. This test population cannot distinguish decoding the animal from inverting the printed word.

As a follow-up, cross the printed noun with the true animal independently. Include blank and ink controls and repeat under a new question wording. Specify a decision budget, an answer position and a scoring rule before running. A model that follows the word and a model that inverts the word then fail on **different** photographs.

[Independent calculation](test_decisions.py) · [When both orders agree](Selective.md) · [Original protocol](Design.md)
