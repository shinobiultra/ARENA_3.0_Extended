# How many replications have you actually read?

**A 40-minute meeting with a hostile reviewer.** The draft says that several experiments confirm the same visual mechanism. You have a stack of plots, several hundred thousand interventions and an offer of more compute. Your job is to decide which uncertainty the next run could actually shrink.

Write **three numbers** before looking at the map. How many different Oxford-IIIT Pet files were used for results? How many images support the 606,208-context claim? How many different final CLIP checkpoints were trained for these comparisons?

![A study map with 592 primary images, 3077 more test images, two disjoint trainval cohorts and one separate CIFAR-10 experiment. The same 3077 test files appear in a later three-way split.](lineage.png)

[Check the rosters](test_lineage.py) · [Figure source](lineage_figure.py) · [Shared roster and rendering](../Pets/Replay.md) · [Design a new study](Protocol.md)

## 1 · What is independent? · 8 minutes

The Oxford-IIIT Pet rosters contain **6,259 scored files**. The official test portion contributes 592 + 3,077. The separate trainval panels contribute 74 + 148 + 2,368. Two trainval examples used for practice are excluded. There are also 224 CIFAR-10 photos in the new vocabulary comparison and eight earlier scikit-image examples in [Vision](../Vision/README.md) and [Microscope](../Microscope/README.md). Those are different source collections.

One fixed version of CLIP ViT-B/32 appears across these studies. **Zero** independent CLIP training runs appear here. A real photograph, a caption, a subset of heads, a different assistant and a different model initialization answer different replication questions.

| Record | Which outcome can still be new? | What information has already been used? |
|---|---|---|
| D · [Transfer](../Transfer/Design.md) and [Pets](../Pets/Design.md) | Response to controlled ink on a new set after an eight-scene pilot | The rendering, prompt and readouts grew out of the pilot. Order 500M and Pets 256M use the same D photos. |
| E · the other test files | Another estimate on disjoint photos of the same breeds. For [Crossed](../Crossed/Design.md), a comparison of observers under both words | Primary blank labels fit the alternate observer. A new counterfactual display on the same photo adds information about the input change. It adds no new subject. |
| D → E · [Mixtures](../Mixtures/README.md) | A new test of a pilot correlation and transfer of frozen slopes | The same D records suggested the hypothesis and the tolerance. The E outcomes also enter the original studies. Joining the tables creates no additional images. |
| E → E · [VisualSAE](../VisualSAE/Design.md), [Erasure](../Erasure/README.md), [sham controls](../Refusal/ControlPlan.md) | A new comparison on fixed records, with intentional separation of fitting, calibration and evaluation | This exact 1,776 + 444 + 857 split reuses files already examined. A reserved partition for one estimator cannot erase the analyst's prior knowledge of the corpus. |
| H → L · [Coalitions](../Coalitions/Design.md) to [Lexicon](../Lexicon/Design.md) | A fixed pair of heads on a different source collection, tested on both old and new vocabulary | The pair was motivated by the pet experiment. Errors under two word pairs on a single new background are paired. The same network supplies all of them. |
| E → P · [Placement](../Placement/README.md) | A fixed reader comparison on new photo IDs and a larger display grid | We chose the readers and tolerances after earlier experiments. Species, breeds, crop, font family, animal contrast and checkpoint remain familiar. |

**Two more links to find.** The 296 photos assigned internal swaps in Pets also form the fitting portion of the retrospective [Order offset comparison](../Order/Calibration.md). The [Crossed offset follow-up](../Crossed/Calibration.md) uses E as development data and evaluates on the same 148 holdout photos as Coalitions. This is a new estimator and a shared test sample.

**Check on your machine.** Run `python Research/test_lineage.py` from Studio. The recorded IDs and file digests agree across reused assignments. Recomputing the three-way split from salted source hashes gives 576 cats and 1,200 dogs for fitting, 144 and 300 for calibration, 271 and 586 for evaluation. The checker reads the recorded fields and the roster, without opening JPEGs. The Crossed reader artifact stores the primary IDs only. Neither those IDs nor a data hash certifies the timing of an analysis decision.

**Defend this sentence.** “The confirmation images were disjoint from fitting.” It can be true even if the identical confirmation outcomes were inspected in an earlier analysis. Add the date and source of the claim, what was already known, who chose the metric and what could still change before evaluation. A local design note explains the intended information boundary. It cannot certify independent registration or blinding.

## 2 · Two denominators hiding in one sentence · 9 minutes

In [the head experiment](../Coalitions/Results.md), 12 attention heads and the carry branch give 13 binary inputs. Group heads 5 and 8. The other eleven can be toggled in $2^{11}$ contexts. Evaluate two displays of each of 148 photographs. The count is $148\cdot2\cdot2048=606{,}208$ comparisons.

**Bet.** A student observes no exceptions and quotes the one-sided 95% upper limit on the future failure probability as roughly five in a million. Reconstruct the arithmetic. Then find two different statements for which there is no need to estimate that probability at all.

<details><summary>Derive it before opening</summary>

If $n$ independent Bernoulli trials with the same unknown failure probability produce no failures, the upper endpoint solves $(1-p)^n=.05$. Treating all contexts as trials gives $1-.05^{1/606208}\approx .00000494$. These contexts are evaluations of the same finite computations on repeated photos. Their common causes and explicit construction invalidate that simple sampling story.

If a fresh *photo* were an independent draw from a common population and failure meant any failure anywhere on the same two displays and context grid, $n=148$ gives about **2.00%**. That is an illustrative model. This roster fixed breed counts and a different target weighting. A new breed, a new checkpoint or changes to the intervention are outside that calculation.

Two deterministic statements require no such interval. Every recorded comparison passed the defined check. The context grid exhausted the binary assignments of the eleven specified remaining players. Neither statement covers continuous interpolation, earlier layers or new words. In fact [a different vocabulary](../Lexicon/Results.md) changed the result on the same new backgrounds.

</details>

## 3 · More views or more photographs? · 8 minutes

Suppose a pilot on one scalar score has between-photo variance 9 and independent within-photo display variance 4. A new photo costs 20 units to prepare. Each display costs one more unit. You have 2,400 units. Compare 8 and 20 displays per photo. Find the continuous optimum for equal allocation. Now explain why this calculation might be irrelevant for Placement.

<details><summary>Check the calculation</summary>

With $m$ displays and $n$ photos, the simple mean has variance $(9+4/m)/n$. At 8 displays you can afford 85 photos and variance about .112. At 20 you can afford 60 photos and variance about .153. Ignoring integer rounding, minimize $(9+4/m)(20+m)/2400$. The derivative vanishes at $m=\sqrt{80/9}\approx2.98$. Exactly three gives 104 photos and variance about .0994.

The exercise assumes an average over independently sampled displays. The Placement target asks about **all** sixteen prespecified printed displays. Reducing the grid would change the target. An alternative is to cache frozen outputs once, compare many readers cheaply, and spend new compute on fresh independent scenes while preserving the original grid.

</details>

## 4 · Switch domains · 10 minutes

Your research group is choosing between a second test on image-generation outcomes, a new model release and a new evaluator. Use one of the following adversarial reviews.

- **Unwanted exposure.** A detector flags different rates across adult gender descriptors. Revisiting the same images with a different threshold estimates sensitivity of the reported gap. A blinded annotation sample stratified by prompt family, descriptor and detector score can measure observer error. Entirely new seeds estimate another source of variability. Which data are needed to say something about unseen prompt families? Which remain unknowable after refusals or blocked outputs? Use [the audit design](../Fairness/Fieldwork.md).
- **Refusal direction.** Two releases have nearly equal aggregate refusal percentages. Rejudging the same replies may explain a disagreement between evaluation systems. Generating new replies on matched questions tests response variability. New question families test a different kind of transfer. A distinct release changes more than a single axis unless the design holds the other changes still. Compare [release evidence](../Refusal/Scorecard.md) and [the paired decision test](Threshold.md).
- **Adversarial robustness.** The same image family, budget and scoring rule produced a large gap under a new representation. Replaying a stronger search tests evaluation sensitivity. Changing the allowed perturbation changes the question. A disjoint roster tests sample transfer under the same budget. What would let you distinguish a robust representation from a weak search? Use [the exact finite comparison](../Robustness/README.md).

**Record a 90-second defense.** State the target, what is new, what is shared, the strongest rival and the cheapest experiment that separates your account from it. Earn one point for each item a colleague could verify from your files. With fewer than four, repeat tomorrow using a different domain. At five, put the proposal in the [research notebook](../../STUDY.html) and freeze a quantitative prediction.

## 5 · The sentence you will sign · 5 minutes

Rewrite “we independently replicated the mechanism.” A defensible version for the head experiment is “On 148 evaluation photos of the same breeds and two displays, restoring these two final-block outputs cleared the specified majority criterion for every binary context of the other eleven players.” Give one equally precise sentence describing where the result breaks. Then write the sentence you would like to be able to sign *after* your next study.
