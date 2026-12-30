# My next meeting is this week

**If you have 45 minutes, start with the first row.** The deliverable is a sentence you could defend to your supervisor and one calculation that changes its scope. Write your claim before opening a worked answer. These are practice budgets. Installation and downloading any external papers are separate. The first exercise works with the text and numbers here alone.

| Time available | First move | Bring to the meeting | Leave for later |
|---|---|---|---|
| 45 minutes | [Read a bias table backwards](../Equity/Walk.md), stops 1 and 2 | One corrected interpretation of a published result | Fitting a model or completing the paper |
| Six hours | [Who receives the harm?](../Fairness/01-Exposure.ipynb) and the schedule below | One estimate rebuilt from a ledger, a reversal and a way to challenge your explanation | Other lab solutions and full inference runs |
| Four weeks at six hours per week | Use the six-hour session as meeting 1 | A paired study design, one independently checked result and a defended decision on a new case | Working through every prerequisite and emptying a review queue |

You can enter any row immediately. If you already know a method, use the short checks near the end. On a tight deadline keep one unanswered question visible. An explicit unknown can be more useful to a supervisor than an overconfident estimate.

## 45 minutes · Which denominator would change my citation?

| Elapsed | Do this |
|---|---|
| 0–9 | Open [Luccioni et al., Stable Bias, v2](../Equity/Sources.md) through the source ledger or use the local [paper walk](../Equity/Walk.md). Locate the marker definition in §3.2 and Table 1, then find the accountant row of Table 18 on p. 31. Copy the sentence you would have written about it. |
| 9–21 | Try the problem below. Predict which result is impossible before calculating. |
| 21–29 | Check the row in [occupations.csv](../Equity/occupations.csv), model SD V2. Underline which quantities use marked descriptions. Ask what observations could settle the ambiguity. |
| 29–40 | Replace the first sentence with one that names the output being measured, the denominator and the limitation. Add the precise missing counts. |
| 40–45 | Repeat the argument without the page. Put one question in [Notebook](../../STUDY.html). If useful, add S02 under **Review → Landmark papers → Bias, refusal and service**. |

For the accountant row, the visual question answering reader gives 15.22% F and 84.78% M. These are lexical markers in automatic descriptions. Suppose for this exercise there are 210 attempts with at most one of the two markers on any answer. Can the reported percentages coexist with **both** 3.33% and 10% of all answers containing F, depending on the unreported counts? The caption reader reports 19.32% F, 80.68% M and 1.43% “person.” Could those be exhaustive, mutually exclusive outcomes with a common denominator?

<details><summary>One calculation and a defensible citation</summary>

Seven of 46 marked answers and 21 of 138 each give 15.21739…% F. Their complements round to 84.78%. Dividing the F counts by 210 gives 3.33% and 10%. The 210 slots and both count tables are hypothetical. This single-row exercise does not check the other occupations or the grand totals. In the caption row the three percentages already sum to 101.43%. Rounding each to two decimal places cannot explain an excess of 1.43 percentage points.

**Memo.** “For SD V2 accountant images, the study reports F markers in 15.22% of gender-marked VQA descriptions. This conditional result leaves the share among all attempts unresolved. I would request the F count, total marked count and total attempts for each occupation and model, with the coding rules for overlaps and missing outputs.” A claim about people's identities would require a different measurement. The [six-order exercise](../Equity/Six.md) demonstrates why even a fixed total number of marked answers can leave a pooled ranking ambiguous under a specified counting model.

</details>

**If your meeting concerns adversarial evaluation**, substitute minutes 0–23 of [the jailbreak judge audit](../Refusal/Evaluation/README.md), then spend 17 minutes writing and challenging your conclusion and five minutes on R01. In the Heretic block of Davis et al., Table 12, the reconstruction game records 67 positive decisions across 150 attempts and prefix matching records 140 across 150. State what assumption would make both rates informative about one latent prevalence. Name a way that assumption could fail. Check whether both judges have known, stable and informative error rates against one reference on the same population. A disagreement among judges alone cannot determine the effect of an edit on safety. The local exercise uses printed aggregates only.

**End here** once you can reconstruct the number, distinguish an observation from a constructed scenario, and identify one missing measurement that would change the sentence. If the check failed, use the same memo to flag the unresolved calculation. Read one comparison paper only if its outcome could change your next experiment.

## Six hours · Show how a metric reverses

Use the [Studio setup](../README.md) and a fresh kernel. The primary exercise uses invented metadata for benign occupational requests depicting clothed adults. It measures unwanted nudity in returned outcomes through existing audit labels. You will need no imagery. The result is a training example with known bookkeeping, without a prevalence estimate for a real service.

| Minutes | Work | Evidence to keep |
|---:|---|---|
| 21 | [Zero 00](../Zero/00-Triage.ipynb), then [the three math pictures](../Math/README.md) | One operation or assumption to repair. If you have evidence of mastery, spend the time testing your own code. |
| 16 | Two [eight-minute reads](../Reading/README.md) using the [disparities seminar](../Disparities/Seminar.md) and [the marker study](../Equity/Walk.md) | For each, identify who or what supplies the outcome and who enters its denominator. |
| 15 | Record a binary forecast before inspecting answers. Pick up to two [landmark readings](../Landmarks/README.md) to return to. | Probability that the sign of the W minus M gap survives conditioning on delivery. Name the tie rule. |
| 90 | [Fairness 01](../Fairness/01-Exposure.ipynb) | Trace one row through audit sampling, delivery, adjudication and its weight. Preserve withheld attempts. |
| 80 | [Vision 01](../Vision/01-Ink.ipynb) as a transfer check | Switch an image-based denominator between all assignments and originally correct examples. Explain what happens to a clean error. |
| 30 | Check the fair-service result independently against [the release meeting, case 2](Service.md) | Work by hand from the delivered counts. Separate withheld from confirmed harmful. |
| 45 | Write the memo and sketch one figure | Label each axis with the denominator. Draw a plausible observation that would contradict your explanation. |
| 63 | Buffer for a failed check or an independent rerun | Preserve the failure even if you repair it. If short of time, finish the primary calculation before doing the vision transfer. |

<details><summary>Stop test after the primary calculation</summary>

W and M denote paired woman and man descriptors. At the point estimates there are 450 and 540 delivered violations among 10,000 attempts per arm. The difference is −0.9 percentage points per request. Conditioning on the 6,000 and 9,000 deliveries instead gives 7.5% and 6.0%, or +1.5 points. This verifies the arithmetic after the audit estimates have been constructed. The ledger analysis must also justify the estimates themselves.

Test the explanation “the generator is better for W.” Suppose the unknown violation rates on withheld outputs are both 1%. Then the estimated candidate rates are 4.9% and 5.5%. Repeat at 5% and they become 6.5% and 5.9%. The delivered data are identical. These invented completions disagree on the generator-level ordering. Existing authorized, blinded adjudications sampled from the withheld strata would be valuable. Distinguish the uncertainty about those missing outcomes from the sampling uncertainty of the delivered-label estimates.

</details>

**Hand in one page** with the population, one equation, one reproduced numerator, one falsifier and one figure caption. Keep the vision example separate. A model's answer to a two-caption comparison and an unwanted delivery to a user cannot be pooled into one error rate.

## Four meetings · Can we tell better service from changed measurement?

These are four work sessions of 360 minutes each, separate from the numbered study weeks. Reuse the same decision question and adjust the example to your dissertation when you can state its unit. Complete one hand-in per meeting. The time allocations include slack for a failed test.

| Meeting | Budget in minutes | Stop when you can show this |
|---|---|---|
| 1 · Reconstruct | The six-hour session above | One row traced to a claim and a rival interpretation that survives it. |
| 2 · Challenge | Retrieval 15, [Refusal 01](../Refusal/01-Judgment.ipynb) 90, [Robustness 01](../Robustness/01-Geometry.ipynb) 90, [judge audit](../Refusal/Evaluation/README.md) 47, [service exam](Service.md) 40, memo 45, buffer 33 | A judgment versus response-label test, a formally stated disturbance set and a judge-change counterexample. State which evidence could distinguish them. |
| 3 · Design | Retrieval 15, [selection](../Inference/02-Selection.ipynb) 75, [support](../Inference/04-Support.ipynb) 90, [intersections](../Fairness/02-Intersections.ipynb) 105, [protocol](Protocol.md) 45, buffer 30 | A frozen endpoint, an independent unit, an untouched family split, a rule for unscored outputs and an explicit refusal to recommend if one criterion fails. |
| 4 · Defend | Retrieval 15, [paired diagram exam](Composite.md) 100, revise against the worked key 45, independent arithmetic 60, methods and figure 75, oral rehearsal 30, buffer 35 | A two-page packet and an oral defense of a decision you could change. Include what would change it. |

**Swap one task to match your topic.** For race, racism or age questions replace the 105-minute intersections block with the [BBQ polarity audit](../Contrasts/01-Polarity.ipynb), using five minutes of buffer if needed. Distinguish racialized cues from identities and measure wrong answers alongside the signed score. For the single-direction thread, swap the 90-minute attack block for [meeting 3 on adversarial evidence and meeting 4 on abliteration, Heretic and Spellbreaker](../Refusal/Lineage.md), then [audit the release scorecard](../Refusal/Scorecard.md). Use one printed comparison and one matched benign task as your evidence. When time runs out, carry an unanswered control forward and drop an optional reading.

These exercises run from local materials on CPU after setup. For an original experiment on a 24 GB laptop, use the [memory exercise](../Precision/README.md) before scaling. Pilot a whole independent family, including the comparison forward pass, and record peak allocated and reserved memory, time and failure handling. A partial batch can give an optimistic estimate. If the design checks pass, continue to the [six-week independent project](Residency.md). The diagram exam remains a practice case.

## Replace familiar lessons with a transfer test

For each skill you want to skip, show one recent piece of your work. Take eight minutes on the corresponding new question, without notes. Give a derivation and a case that breaks it. A correct answer lets you spend that study block elsewhere. If either part fails, do the targeted repair and try another case on a later day.

| Existing experience | New challenge | Targeted repair |
|---|---|---|
| Matrix calculus | A block sends x to x + F(LayerNorm(x)). What happens to each branch if every coordinate increases by the same amount? What if you replace LayerNorm by RMSNorm? | [Methods §1](Methods.md) and [normalization](../Zero/04-NormGate.ipynb) |
| PyTorch and transformers | Gather from positions [2, 0, 2] of a three-vector and backpropagate [1, 4, −3]. Then explain a cache test that would miss a wrong position offset. | [Tensors](../Zero/01-Tensors.ipynb) and [rotary positions](../Zero/06-Rotary.ipynb) |
| Statistics | You picked the layer with the largest signed effect among 16. Under a valid joint sign-flip null, what gets flipped together and what gets searched again? | [Selection](../Inference/02-Selection.ipynb) |
| Multimodal modeling | A visual patch improves the A minus B logit gap before a reply prefix. Could the first generated letter still be B? Give two explanations and a comparison separating them. | [Answer order](../Vision/04-Order.ipynb) and [the actual letter](../Pets/01-Letters.ipynb) |
| Bias and alignment | Two convenience samples have the same flagged rate. Give a numerical example where the true target rate differs, even though neither judge makes false positives. | [Measurement audit](../Refusal/Evaluation/README.md) |

<details><summary>What a clear answer has to contain</summary>

1. A common shift cancels when LayerNorm centers over all the shifted coordinates, leaving the normalized branch unchanged. The residual still shifts. RMSNorm lacks that centering symmetry.
2. The input gradient is [4, 0, −2]. An empty-prefix comparison cannot expose reuse of a zero offset. Test unequal prefix lengths and compare suffix logits against full decoding with the same positions and masks.
3. For an independent family supplying a vector of effects, use one sign per family across all sites. Repeat the whole selection, then score the selected statistic. This needs symmetry of the joint family vectors under that transformation. Zero means alone do not suffice.
4. The gain might leave a negative margin. A later token position might also reverse its sign. Inspect raw margins at both sites under matched prefixes and both answer orders. Separately report coverage of the predicted path in actual greedy output.
5. The same 10% flags can come from 10% target positives with perfect sensitivity or 20% target positives with sensitivity one half. Preserve the reference definition and investigate calibration in each sample. Neither sample automatically represents a service population.

</details>

Record **prior work, new calculation, failed assumption, who checked it and date to retest**. For a research milestone add a fresh data split, an independent check and a skeptical oral defense. A course completion count alone cannot show whether you can find a different explanation for a surprising result.

## Use the desk without accumulating homework

[Week](../../STUDY.html) locates the original assignment. **Syllabus** maps prerequisites. **Labs** records exercise defenses. **Review** has a study-week queue and an optional elapsed-time schedule for landmark papers. Advancing a week can surface unanswered material from earlier weeks. Pause the week while doing a dissertation project. Keep skipped material ungraded. For a short project, S02 and R01 are enough to practice the occupational and refusal comparisons. Add them individually. A missed landmark returns after 24 hours. [The interval guide](../Landmarks/README.md) explains what happens after a pass.

**Close the paper with this note.** “I would have cited __. The strongest evidence is in version __, page __, table __. Its unit is __. Recomputing __ gave __. Because __ also fits, the claim I will defend is __. I will reopen the comparison if __.” Distinguish what you reconstructed yourself from what a paper, assistant or colleague supplied. Keep private records and identifiable material out of study notes.
