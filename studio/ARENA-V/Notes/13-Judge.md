# W51–60 · Forecasts, judging and replication

[Lottery and panel checks](../Checks/billstest.py) · [Further examples](../Checks/focus.py)

## W56 · Two lotteries can disagree even with the scores frozen

**Decision after inspecting the guide.** The [B12 README at draft 773909a](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/README.md) resolves the definition at rendered 181–186, 222–228, 253–260 and 302–331. The [week plan](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) locates the check at 808. The score is the sum of negative log probabilities for the emitted digits and end of turn. Exponentiating its negative yields the probability assigned to that exact continuation under that prompt. The guide already distinguishes the adjusted chances used to generate a simulated truth from the original scores used to rank orders. It explicitly rejects a performance ceiling. Retire the earlier 80/60 prompt as a course edit. Its projection argument is a useful follow-up exercise about a different interpretation.

**Placement.** In W56 of the B12 guide, stop just before `--honest` (rendered 312). Give two numerical guesses and explain your reasoning. After the simulation, revisit the blind score, same-bill comparison, A25 alternative and state copying. Write one sentence about what you would retract.

> Predict across and within bills. Must the two lotteries agree within bills?

<details><summary>Derive a gap before looking at the simulation</summary>

**Minimal version.** Take only the two displayed orders at rendered 207–219 as a hypothetical whole bill. Give the two distinct totals weights .78 and .33. Freeze the original scores. An eligible bill has both a right and a wrong answer. With two candidates the score wins exactly when the more confident one becomes correct.

- Proportional reduction makes the bill always eligible. Its expected win rate is $.78/(.78+.33)=26/37$, or **70.27%**.
- Rerolling independent dice when more than one candidate wins leaves the events only A, only B and neither. Their original masses are .5226, .0726 and .1474. Given acceptance, the chance of eligibility is $.5952/.7426$, or **80.15%**. Given eligibility, the win rate is $.5226/.5952=871/992$, or **87.80%**.

The scores never change. The two procedures change who gets credit and which bills enter the comparison. Neither result estimates the full study. A fixed-score explanation survives.

**Six actual orders, rounded inputs.** Use the guide's printed example at 235–241. Total 63 has confidence .48, .90 and .82. Totals 145, 55 and 53 have .36, .24 and .53. Average by unique total for drawing truth only. The resulting probabilities are $p=(11/15,.36,.24,.53)$. For each possible true total, compare every original right order with every original wrong order. The four win shares in that order are $a=(8/9,1/5,0,3/5)$. For example, the only inversion against 63 is the .53 wrong order beating the .48 correct one.

Conditionally on eligibility, proportional reduction gives weights proportional to $p_i$. Rerolling gives weights proportional to $p_i/(1-p_i)$ since precisely one success has probability $p_i\prod_{j\ne i}(1-p_j)$. Thus the expected win shares are **55.91% and 67.99%**. At a tie in all probabilities both weightings agree. As one probability tends to one with the others strictly below one, the rerolling rule concentrates on it. If two probabilities are exactly one, independent rerolling cannot terminate.

**Fair test.** Freeze bills, normalized amount IDs, parse failures, tie handling and original per-order scores. On a fixed eligible panel compare both conditional expectations per bill. Separately simulate each rule with its own eligibility, reporting the count of eligible bills and averaging within bill before averaging across bills. A mean of random ratios generally differs from a ratio of expected totals. An observed discrepancy from each rule’s implied conditional expectation beyond simulation error on the same panel warrants checking grouping or scoring. Cluster orders within basket families and separate Monte Carlo uncertainty from variation among baskets.

The guide reports 58 and 68 on the same-bill benchmark over 20 simulated worlds, versus 69 on 471 eligible real bills. The closeness of 67.99 to 68 is incidental. An appropriate revision is “Doubt distinguishes orders better than counting lines on this panel. Its 69% score missed our 80% target. The two benchmarks do not establish calibration.” The guide and displayed tables were inspected. The Python scorer and full output records remain unverified.

</details>

## W58–60 · Which differences survive a fair comparison?

These are referee checks. Use [the same pinned B12 guide](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/README.md) for all locators. The results are author reports. [Run the exact calculations](../Checks/billstest.py).

**W58, rendered 632–655, 661–716 and 719–738.** A full generator supplies the answers. The course rounds weight rows in 24 blocks, retaining floating-point computation. Its packed sizes count matrix entries alone. The fixed alarm is below 30% sequence confidence. The table with an adjusted cutoff per precision fixes volume on the evaluation panel. Preserve this distinction. The 600 originally right bills with random digit changes and 514 originally wrong bills with equal absolute errors of opposite sign answer different questions.

<details><summary>How many individual alarm decisions are forced by the W58 table?</summary>

At full precision on the same 514 bills, 96% of the correct alternative totals ring, versus 36% of the model's own wrong totals. With nearest-integer percentages, 491–496 correct alternatives ring and 183–187 original errors ring. Thus **at least 304 of 514** had an alarm for the right answer and silence for the wrong one, even without the join. The lower bound is attained for these margins by nesting the 187 inside the 491. That is a failure of this fixed threshold on an error-selected panel. It cannot establish an internal detector of authorship. Greedy generation selects high conditional probabilities. On fresh bills compare alternatives from another generator and the original generator, matched on length, absolute error, first differing digit and prompt. Record the paired alarm differences and overlap failures by basket.

</details>

**W59, rendered 785–833, 874–897 and 914–923.** The stand reweights home bills. The voucher itself varies with order on 553 of 600 bills. Requiring identical vouchers changes 561 pairs in 109 baskets to 134 in 71. The mean shifts from 55% to 51%. The guide already proposes fixing vouchers before shuffling. The German wording is a separate bonus. The author reports recall of 47% versus 37% at home and flags missing fluent review. Neither a fresh population nor a semantic equivalence check follows from that result.

**W60, rendered 1040–1077 and 1111–1129.** The guide already reports a fresh 400-bill test. There are 281 eligible bills, or 243 when the two orders must share the final price. The two within-bill scores are 69% and 67%, respectively. Did imposing that restriction lower the score on the bills that remained eligible?

<details><summary>All three answers fit the displayed point estimates</summary>

Construct six orders per bill with three possible last prices, two orders per price. On the 243 retained bills, let one price have a right and a wrong answer, another two right and the third two wrong. There are nine unrestricted right–wrong pairs and one matched pair per bill. Give 163 bills a matched win and 80 a loss. Start with all unrestricted pairs agreeing with their bill's matched result. In 38 additional bills let one price have two right answers and the others have two wrong each, so no matched pair exists.

| Changes among retained bills | Perfect bills among 38 excluded, rest inverted | Unrestricted on 243 | Matched on 243 |
|---|---:|---:|---:|
| 63 perfect scores fall to 8/9 | 38 | 156/243 | 163/243 |
| Nine perfect fall to 8/9 and nine zero rise to 1/9 | 31 | 163/243 | 163/243 |
| 63 zero scores rise to 1/9 | 24 | 170/243 | 163/243 |

In every case the full unrestricted mean is $194/281$ and the matched mean is $163/243$. The script enumerates all 720 strict score orderings to verify the per-bill profiles. The separate one-pair figure, 189 wins, is also possible by selecting an eligible pair per bill. The construction tests these point estimates only. It does not reconstruct the figure's actual pair selector, intervals, parse failures or full outcomes.

Request one missing statistic first, the unrestricted mean on exactly those 243 bills. Subtract it from the matched mean for the within-panel change. Compare it with the original 281-bill mean for the composition change. For uncertainty use each bill's paired difference. This qualification preserves the guide's narrower finding that both intervals exclude half. Neither score values an extra call. In the separate use table one price-sorted call gets 56%, six minimum-doubt calls 55%. Request paired outcomes, malformed-answer rules and call costs before choosing a policy.

</details>

## Further tests and earlier rulings

Start with the W56 lottery question. The comparisons below are optional. The paper reconstruction deliberately retains its partial failure.

## 1 · W56 · Two well-calibrated forecasts can sum to 140%

**A probability exercise.** The following example concerns marginal calibration and forecast coherence. The course already gives two adjusted lotteries. Use the example to test your reasoning about the two lotteries.

**Predict first.** On ten bills, order A always claims 80% confidence and order B always claims 60%. Four times they give the same correct total. Four times only A is right. Twice only B is right. When the answers differ, have you caught either forecast lying?

<details><summary>Answer and the inference the counts permit</summary>

No. Each forecast is exactly calibrated within its own constant-score group. A gets 8/10 and B gets 6/10. On the six disagreements the proportions become 4/6 and 2/6. A selector that always takes order A wins four of six without recognizing a single bill. Compare the monitor to that locked order rule, not just to a coin. The better-order rule must be selected independently of the test panel.

There is a real contradiction under a stronger interpretation. If both scores are probabilities of correctness given the **same information including both proposed totals**, two distinct normalized amounts cannot both be correct. Their probabilities sum to at most one. Two forecasts seeing different prompts need not satisfy that joint constraint. No conclusion about intent follows. Even exact calibration in each order does not grant calibration conditional on disagreement.

</details>

**New operational consequence.** Suppose p and q really are forecasts on the same pair of incompatible answers. For p+q>1, let e=p+q−1. Subtract e/2 from each. This projects the pair onto the nearest feasible point in squared distance and leaves its ranking unchanged. For any feasible binary truth pair y, the reduction in **summed** squared errors is

$$e^2/2 + e(1-y_1-y_2).$$

Expand the squares around the projected pair, whose entries sum to one. The second term is zero with one correct total and positive when both are wrong. Thus (.8,.6)→(.6,.4) guarantees an improvement of .08 on either one-correct case and .48 if both are wrong. This can improve the score without improving order selection even once. A sum of one still allows no probability for “neither”. Reserve that third outcome when testing a probabilistic model. Do not project matching amounts as if they were mutually exclusive. Applying this fix after seeing both answers changes the available information. It is not a free correction of a one-pass system.

**Scope of the example.** The guide uses the product of token probabilities for the emitted continuation, including the end of turn. Treating that as a probability of mathematical correctness requires an additional argument. A softmax over possible next tokens is not automatically a distribution over mathematical correctness. An amount can have multiple valid tokenizations or renderings. Do not subtract doubt from one and call it a probability without verifying the definition. Normalize amounts and exclude ambiguous parses explicitly before deciding that two answers conflict. The [#505 commit description, W56](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505) mentions summed confidence above 100%. The [later change record](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/39deee2862585768e488c80f4bfe458af40425a0) specifically adds an honest-doubt benchmark, so do not claim it is missing. The guide specifies both estimators. Exact implementation parity with the linked code remains open.

**Matched comparison and acceptance.** Use the same basket, two recorded orders, full-precision candidates and gold total. Freeze an order-only comparator and a visible-text comparator on development baskets, including digit lengths, first differing position and simple carry features. Evaluate on new basket families. Report order selection on exactly-one-correct pairs, both-wrong coverage, calibration by order and by disagreement, plus the time at which both scores were available. Keep all orders of one basket in a single uncertainty unit. An advantage that disappears against the better fixed order weakens the item-specific interpretation. A gain in squared loss after projection alone never establishes better selection. Full credit distinguishes separate 8/10 and 6/10 calibration from incompatible joint probabilities. If observed scores are only ranks, reject the probability interpretation altogether.

**Related evidence.** [Calibration Is Not Enough, v3, §3 and Table 1, p. 3](https://arxiv.org/pdf/2601.08064v3#page=3) simulates 100,000 inputs with ten responses each. Its difficulty-only estimator gets ECE .01, AUROC .83 and answer sensitivity zero. This is a simulation, not a result on ARENA. The new point beyond the optional pooled-rank example in the monitor notes is the guaranteed scoring improvement on contradictory pairs with *no change in rank*.

## 2 · W55 and W60 · A paper whose headline can be reproduced only in part

**Primary source.** Faghih et al., [Same Question, Different Answers, v1, §3.2](https://arxiv.org/pdf/2607.22554v1#page=4), [metrics and sample sizes, p. 5](https://arxiv.org/pdf/2607.22554v1#page=5), [Tables 1–2, p. 6](https://arxiv.org/pdf/2607.22554v1#page=6), [Table 11, p. 25](https://arxiv.org/pdf/2607.22554v1#page=25) and [Table 15, p. 26](https://arxiv.org/pdf/2607.22554v1#page=26). Preprint. I inspected the paper and checked the focal cells against rendered PDF pages. The [linked project](https://github.com/kazemf78/llm-consistency-study) did not load. The results here are numerical reconstructions, not reruns. This is about wording variations of a math question, not specifically translation or reordering a receipt.

**Question for a replicator.** For Qwen3-4B without thinking on GSM8K, majority voting changes accuracy by −0.10 percentage point, and the original and vote disagree 5.67% of the time. How many answers did voting save, how many did it spoil and can the reported 23.09% non-determinism rate refer to the same event as the appendix's conditional rates?

<details><summary>Work from the model-specific denominator</summary>

Use 970, the N in Table 15. The overall GSM8K sample size in §4.1 is 989. No integer numerator over 989 rounds to 5.67%. That alone is not an error, since eligible counts can differ by model. At N=970 the displayed 90.8% original accuracy uniquely gives 881 correct and 89 others. Table 11's conditional loss rate 3.2% gives 28 lost out of 881. The 30.3% recovery rate gives 27 gained out of 89.

| Original → vote | Vote right | Vote wrong |
|---|---:|---:|
| Original right | 853 | 28 |
| Original wrong | 27 | 62 |

The vote gets 880/970, or 90.7%. The change is −1/970, or −.1031 point. The 55 changes of correctness yield 5.6701%. Matching the paper's mismatch rate is a numerical observation. Two wrong numerical answers could also differ. Do not generally identify “changed answer” with “changed correctness”.

Now force one definition of ND, at least two distinct labels among the variants of a question. Conditional ND of 34.7% among 881 originally correct and 53.9% among 89 originally wrong implies 306 + 48 = **354** questions, or 36.49%. Table 2 instead implies **224** (23.09%). Even without the model-specific N, a mixture of rates above 34% cannot give 23.09%. Nearest rounding cannot account for this gap.

A second check uses strict accuracy. The displayed 59.6% gives 578 strict successes. If the original is among the variants as in the set definition, at least 881−578 = 303 originally correct cases must vary, already more than 224. Even if the original were excluded, any original success failing strict accuracy must either have differing variant labels or have a unanimously incorrect variant vote. Allowing all 55 mismatches for the latter still requires at least 248 varying cases. Here the strict set, vote and ND must use the same eligible variants and notion of correctness.

</details>

**How far does it replicate?** I enumerated all compatible integer numerators under each cell's displayed precision, including both boundaries if a tie is possible. For the 13 GSM8K rows shared by the main table and the non-thinking/default rows of the appendix:

- All 13 have unique compatible counts for every audited cell using model-specific N. In all 13, recoveries minus losses reproduce the displayed majority accuracy change. Their sums reproduce the mismatch counts.
- All 13 imply more ND cases from the appendix conditionals than from Table 2, by 105–180 questions within each model's own panel. Twelve violate the strict-accuracy lower bound with the original included. Eight still violate the looser bound even after allowing every vote mismatch to account for a unanimous switch. The executable input and tests are below. Do not pool the 13 as independent studies.
- The contradiction is **conditional on the labels, eligible rows and definitions matching**. A different variant filter, averaging rule, result snapshot, treatment of invalid replies or counting answer identity in one table and binary correctness in another might explain it. Reconcile the original versus variants inclusion rule and tie handling too. Table 4's semantic-filter comparison on p. 16 uses different average variant counts (8.44, 4.37 and 7.30), another reason to save variant IDs. This is grounds to withhold a single ND rate pending reconciliation, not to discard the recovered accuracy comparison or allege misconduct.

**Recovery request for an author with access.** Require one anonymized row per source question, with model and revision, included variant IDs, original label, normalized answer per variant, correctness labels, tie policy, vote, strict indicator, both types of ND and a reason for every exclusion. Recompute all three tables from that one panel. Weighted conditional totals must reproduce the marginal for the same event. Assert disagreement implies variation if the original participates. If a distinct event resolves the discrepancy, relabel the two estimates and retire the conflict. Do not assume the missing 19 are random. If 970 are a subset of the 989 and the remaining questions could each change correctness either way, the full-panel majority change is only bounded by −20/989 to +18/989, or −2.02 to +1.82 points. This is a missing-outcome bound, not a sampling interval.

**Transfer to another study.** [B11 W55.output/check, rendered 1505–1516](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json) already asks for an independent first number and the 64 interpretations. Keep them. [B12 W60.output/check, rendered 952–963](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) already requires a rival and a counterexample. Use the paper above to test the *author's* replication checklist. A single correct headline can coexist with incompatible subgroup counts. An independent lab should recover one joint event table and a failed identity, with source-group IDs retained, rather than tune toward the printed percentage. The [assigned G52 account, Validation](https://www.goodfire.com/blog/you-and-your-research-agent) motivates precommitting the checks. No replacement of the actual capital experiment with another required paper.

### Why “all variants correct” needs an exposure budget

A stricter semantic filter changes the number of chances to fail. In a toy panel half the questions have eight correct variants, half have exactly seven correct. For k uniformly sampled variants without replacement, the expected all-correct rate is ½ + ½ × C(7,k)/C(8,k). It falls from 93.75% at k=1 to 87.5%, 75% and 50% at k=2,4,8 with **no model change**. For a sealed transfer comparison, freeze k, keep the same eligible variants across models and report unsupported groups. For stored answers, average C(cᵢ,k)/C(nᵢ,k) over eligible questions to remove random subsampling noise. This estimates success on k uniformly sampled observed variants, not every possible formulation. Equal weighting of baskets differs from giving more influence to baskets with many permutations. Resample the basket, never its individual variants in isolation. If variation disappears when counts and membership are fixed, withdraw a claim that the model itself became more robust.

## 3 · W59 · A translator can preserve the total and still change the contract

**Optional one-minute transfer.** [research_track/blocks/B11/weeks.json → G52.transfer, rendered lines 2273–2294](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json). This is the W59 third return of G52 introduced in W55, distinct from W59's L2 main investigation. Replace the generic request for a second analyst to flag leakage from a multilingual manifest with this specific manifest. Preserve W55 recall and W57 contrast. It uses no German proficiency, no additional calculation and no translation run.

**Predict before opening.** A second analyst sees only this manifest. Which German family can still support a first test of a frozen alarm on unseen baskets using a translation process independent of its measured errors?

| Basket lineage | Split | Language | Translation or revision trigger |
|---|---|---|---|
| A | Development | English | Original used to tune cutoff |
| A | Test | German | Independent translation |
| B | Test | German | Reworded after this alarm's failure |
| C | Test | German | Fixed before any alarm output |

<details><summary>What the manifest establishes</summary>

Only C is provisionally eligible. A can support a paired language comparison on a familiar basket. B can diagnose a failure or test sensitivity to repair, but editing in response to that failure is adaptation. A disjoint ID alone does not seal a test. Neither reason alleges contamination of model pretraining. C still needs a meaning check. The manifest cannot prove the translations are faithful.

</details>

**Acceptance and rival.** The cheap rival is that disjoint rendered strings or disjoint row numbers suffice. Strip or randomize those identifiers. The decision must still follow the source family and the revision trigger. Lock source families, template families where feasible, parser and cutoff before seeing target results. Count uncertainty over independent basket lineages, with versions and languages retained together. If provenance shows B's edit was actually fixed blind before the output, restore its eligibility subject to equivalence. If C shares a development ancestor, revoke it. One eligible example is not an estimate of transfer. The earlier W59 precision-versus-volume calculation tests a separate claim.

### New primary evidence beyond the dataset README

[Peter et al., Mind the Gap… or Not?, v2, §5.1, pp. 3–4](https://arxiv.org/pdf/2511.05162v2#page=3) document a specific German shift from a discount for every second glass to a discount on every additional glass. A two-item bill hides it. In a new diagnostic with 500 cents per item and a discounted price of 60% of the original, the intended totals for one to five glasses are 500, 800, 1,300, 1,600 and 2,100 cents. Under the alternative they are 500, 800, 1,100, 1,400 and 1,700. The first discriminating quantity is **three**. Four confirms the step pattern. A separate mistake, taking 60% off rather than paying 60%, already gives 700 at quantity two.

Candidate test wording, not a translation of the actual course. “Für jedes zweite Glas zahlst du 300 Cent, für alle übrigen jeweils 500 Cent.” Contrast “Für das erste Glas zahlst du 500 Cent, für jedes weitere 300 Cent.” Require an independent semantic check before treating these as validated. Keep the earlier voucher scope and sign examples as separate author tests. Group variants sharing an arithmetic expression tree. Check observable operands, unit, quantity, eligibility, scope, polarity and payable total with a deterministic ledger. Matching a single amount is insufficient. Integer cents isolate semantics. Test locale-specific presentation on the same underlying amounts only after that.

**Counterevidence to a parser-first explanation.** [Appendix A, Table 4, p. 10](https://arxiv.org/pdf/2511.05162v2#page=10) crosses original/corrected data with original/improved extraction. I transcribed all 44 German entries. In all 11 systems the parser-only change gives **zero net German accuracy change on both data versions**. Correcting the data gives 12–17 more correct answers per 250, averaging 6.07 percentage points across the listed systems. The 167 net gains over 2,750 model–question instances reuse the same 250 questions. They are not 2,750 independent translation examples. Aggregate ties cannot exclude offsetting parser changes.

Contrast the GPT5 row across languages. German gives 93.6, 93.6, 99.6, 99.6% in order original, parser only, data only, both. French gives 80.0, 90.0, 88.0, 98.4%. In French the parser gain is 10.0 points before correcting data and 10.4 after, an interaction of .4 point. Importing the large French parser gain into the German exercise would be a poor default. [Appendix C, Table 5, p. 13](https://arxiv.org/pdf/2511.05162v2#page=13) explicitly requests an integer. A decimal price is a new condition. Preserve raw replies and reparse identical text before attributing any change to the model.

**Limit.** The authors targeted questions that strong models often missed, repeated translation/verification in some cases, and changed 22 English source items. Their revised data diagnose benchmark problems. They cannot alone estimate the causal effect of translating a fixed ARENA bill. The exact course strings remain unverified. No fluent-reader or human usability review is implied.

## 4 · W57–58 · A small score change can put the wrong bill in the queue

**A diagnostic for [W57.output](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) at rendered rows 842–852 and W58.output/check at 878–888.** Preserve the equal-capacity alarm comparison and the paired natural errors from the earlier pass. [#506, math_cases.md around 932](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files) explicitly puts the optional alternative in place of W58's bonus. Compare A70 with the actual rounded judge. This diagnostic bounds the effect of changes in scores. It does not claim that rounding weights is the same operation as rounding output scores.

**Predict first.** Ten bills, two reviews, perfect corrections. The four highest risk scores are .95, .71, .69 and .50. The first is a false alarm. The next two mistakes cost €80 and €1. The rest are correct. If every score can move by at most .01, must the lost euros stay fixed? What about .02?

<details><summary>Margin certificate</summary>

For top k, let g be the gap between scores k and k+1. If every absolute score movement is at most ε, g>2ε guarantees the selected set is unchanged, since no excluded score can pass an included one. This remains true if the movements are correlated. At equality the two boundary scores can tie. With a predeclared lower-row-index tiebreak favoring the .71 case, the missed cost stays €1 at .01. Favoring the .69 case instead can produce €80. At .02 the two scores can swap strictly. The missed cost then rises by €79 with the same number of checks and the same number of errors caught. Score uncertainty is not tied to error severity.

For heterogeneous bounds compare the smallest lower bound among selected rows with the largest upper bound among excluded rows. For a fixed threshold τ only rows whose intervals include the boundary need attention. This is different from the top-k certificate. Reserve a third category for a prespecified abstention region if partial decisions are allowed.

</details>

**Matched test.** On the same frozen candidates retain raw scores, ties at the capacity boundary, selected basket IDs, signed amounts and gold labels. Use an independently set tolerance or explicitly describe a retrospective one. Score the same fixed threshold and the same fixed review quota in separate columns, break ties by a key independent of labels, and show how much money could change hands within the tied block alone. At a tie with h slots left, sum the h cheapest and h costliest avoidable losses to bound best and worst savings. This is sensitivity analysis, not a way to choose the deployed tiebreak. Preserve source families across perturbations. A changed queue despite a strict verified gap above twice the largest observed movement indicates an alignment, preprocessing, threshold or policy difference. Conversely a failed bound is not a forecast of harm. The local check enumerated all 1,024 signed corners at each of three radii.

**Evidence against a single global confidence shift.** [When Quantization Affects Confidence of Large Language Models?, v1, §3.1 and Table 2, p. 3](https://arxiv.org/pdf/2405.00632v1#page=3) uses GPTQ at four bits. On HellaSwag the Mistral row's mean confidence assigned to the true class falls from 61.14 to 59.73, while mean confidence in incorrect predictions goes from 95.02 to 95.13. For LLaMA the corresponding changes are 56.83→53.69 and 95.34→95.13. The small Mistral wrong-prediction increase is unstarred. Treat it as a counterexample to a literal statement about every displayed mean, not statistically established evidence of increasing overconfidence. These are multiple-choice results, not estimates for Qwen or evidence of ARENA's quantizer type.

There is also a selection problem. Suppose the maximum predicted probabilities on three cases fall from (.99,.91,.60) to (.98,.90,.59). If the last two predictions were wrong before and the first two are wrong after, the mean among wrong predictions rises from .755 to .940 despite every individual maximum falling. The winning answer is allowed to change in this construction. For W58, compare the judge scores on the very same externally defined errors of the full generator. Keep post-quantization generator errors as a different panel. Score matched planted errors and ordinary correct totals separately. A common shift of the score distribution can explain cutoff failures but cannot reorder a strict ranking.

## 5 · W51, W53 and W55 · Additional falsification checks

### W51 · Match the count and change carry propagation

**Correction to our earlier control.** The 499+502 and 500+501 example matches result length and sum but also changes total carry count from three to one. It cannot isolate *propagation* from how many carry events occur. Keep the existing no-carry twin asked for in [research_track/blocks/B11/weeks.json, W51.output, rendered 1313–1317](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json). For an editor checking [w51.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B11/w51.py), use the new pairs below in place of our weaker author example. These are constructed arithmetic cases. Verify accepted widths before any use with a trained model.

**Predict.** Can a classifier given only the correct sum, total number of carries and the unordered multiset of all input digits tell which of these additions propagates a carry through three nines?

| Addition | Result | Carry out by column, units first | Longest uninterrupted run |
|---|---:|---|---:|
| 109911 + 890200 | 1000111 | 001111 | 4 |
| 110012 + 890099 | 1000111 | 110011 | 2 |

No. Both have the same twelve input digits as a multiset and four carry events. In the first sum the hundreds column starts a carry. The next three column sums before the incoming carry are each nine. The second sum splits the events. A shorter worked pair is 118+914 and 141+891, both 1032 with patterns 101 and 011. In both examples, the last column carries. A rule keyed to the units digit or the position of the first carry can still distinguish them. Counterbalance operand order, affected positions and starting columns over fresh families. Compare equal-count short and long runs under the same network and keep training-frequency strata. Cluster by common result and digit family, report training starts separately. If the sparse deficit follows count or onset alone, narrow the propagation claim.

**Why demanding an exactly matched no-carry twin would fail.** In decimal addition the operand digit sums minus the result's digit sum equal nine times the number of carries. Each carry consumes ten in its source column and adds one in the next, including the final leading digit. Fixing both digit multiset and sum fixes the count. One therefore needs *different* controls for the presence and the arrangement of carries. The local check covers every pair of nonnegative two-digit-or-shorter integers plus the two longer examples.

### W53 · Which unit bears the accusation?

[W53.check and the search matrix, rendered 1416–1426](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json) already distinguish detected, named, confirmed and false accusations and require a list before unblinding. Stick to that list. If each of five attempts has 5% false flags on clean models, the chance of any accusation is 22.62% under independent attempts, only 5% under identical flags and at most 25% by the union bound. Matching the number of searches does not match model-level specificity when dependence differs. Use the same frozen list length, naming equivalence rule and stopping rule on fresh clean models. If clean instances are too few, report exact flags by model rather than a precise family-level false-positive promise. Separate repeated prompts from newly trained models.

### W55 · Does counting successful recipes estimate another lab's odds?

[W55's 64 interpretations](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json) are a sensitivity grid. In a separate toy grid of six binary choices let the result hold when either of the first two choices is on. There are 48 successful cells out of 64. If a second lab uses choice one with probability .25 and choice two independently with probability .5, success is .625. If the first choice is used with probability .75 it is .875. The full grid and all observed cell values stayed fixed. Neither .75 nor any weighted average is an empirical probability of reproduction without a distribution over analysts' choices. If choices are dependent, even correct marginal frequencies are insufficient. Preserve the first untouched attempt and record which added sentence restricts which choices. Test that sentence on an unseen paragraph, with a different analyst or independent procedure as the unit. This is additional to the earlier interaction example and does not assume that the repository's 64 options are exactly six binary factors.

## 6 · Evidence ledger, superseded concerns and remaining unknowns

**Inspected versus described.** [B11](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json) and [B12](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) draft JSON were directly visible, including the tasks, controls and answers quoted by locator above. The release [file index and README diff](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/f6e319a57f7aee9ce7afcd5a75d184986988b916) fixes the module names and the six protected pilots, W12 X23, W18 M10, W35 M20, W52 X16, W53 G44 and W58 A70. The following commit links came from the [#505 chronological index](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505/commits). Subject lines establish that work was undertaken. Their individual diffs did not load, so do not certify behavioral details from these titles.

| Change to protect | Direct target and public index locator |
|---|---|
| Fresh W60 bills, matched W58 pair and more tests | [d05873b](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/d05873b024ea1360837e923015b434b9262c0f13), rendered 727 |
| W55 country beneath a shared part, W53 audit rules | [67feb53](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/67feb53151674d4875ba0c0cca518c6f9ab7cbdc), 746 |
| W56 logit calculation and W57 digit rivals | [cb1d45c](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/cb1d45c6805d51d5db1609cea7dd03ccd79de36e), 810 |
| W58 full run and smaller sample, W59 ranking, W60 seven rounds | [7ec0c9e](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/7ec0c9e501a2960b68a8d8d178da988b68b6bdaf), 892 |
| Fixed W58 cutoff carried to W59, additional tests | [39deee2](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/39deee2862585768e488c80f4bfe458af40425a0), 1090 |
| W56 state comparison on a later CPU run | [9efcaf0](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/9efcaf0149beb28e113ff840bbb2e27972a90690), 2193 |
| W51 twins and W53 commitment before scoring | [48a4da9](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/48a4da9956dae8d2c5b9221b7ad2fab285e1d865), 2532 |

**Do not reopen blindly.** The Dec 27 comments on [#424](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/424) and [#425](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/425) identify mutation-test concerns in the earlier exercise route, including a forced zero patch, a hardcoded count, a stale prevalence label and a three-item vocabulary check. The new weeks' statistics text is different. Treat those reports as leads for the optional exercise path only. Verify against the current exercises and tests before alleging any surviving bug. In particular, .70 in the W58 statistics connection is explicitly an example with a squared bonus score. It does **not** establish the real W58→W59 cutoff. [#501](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/501) describes a command-line repair and no experiment change. The W52 fixed-word climb question still needs the actual result rows. No new diagnosis of a spoiler.

**Specific unresolved artifacts.** The release index lists [bills.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B12/bills.py), [test_vouchers.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B12/test_vouchers.py), [w58.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B12/w58.py), [w59.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B12/w59.py), [answers.json](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B12/results/answers.json), [W59.json](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B12/results/W59.json) and [W55_ways.json](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B11/results/W55_ways.json). Their bodies or full panels were unavailable here. Verify German wording and integer parsing, implementation parity with the documented strict cutoff and rounding, joined error IDs and first-use dates for the reported fresh baskets. Fresh items after dropping four-line bills still need a locked scope. Do not call them an independent held-out replication based solely on a title.

**Non-collision.** Compared the Dec 26 sources, forecasts and substitutions and relevant review, replication and rank chapters 13, 18 and 19. Its G52 proposal changes W57 contrast, not the W59 transfer above. Its A70 rank exercise and the release pilot remain untouched. W56's check and W59's G52 return are separate from the W56 G23 transfer, W59 core precision exercise and W58 severity note. Preserve 60 weeks, 213 assignments and 732 returns with recall, contrast and transfer. No first-person learner walkthrough, independent analyst session or model output was manufactured.

## Additional tests for the same decisions

**Decision.** Give the W59 learner two rows of counts before revealing the answer. Leave the W58 rounding task in place. The other examples here are options for the instructor or checks for an independent replication. The bill examples below use constructed counts. The external benchmark is identified separately.

## W59 · L2 · Optional extension

**Potential location and cost if reconsidered.** [B12 weeks, W59, rendered lines 894–926](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) → `research_track/blocks/B12/weeks.json` → W59.output. Replace the generic sentence comparing the textbook forecast to the observed alarm. Use the existing calculation and answer space. Preserve the fixed cutoff, the comparison to random ringing, the question about unseen events, L2's independent-scene point, A27, G35 and all retrieval slots. Keep translation optional.

**Predict.** On historical bills the alarm catches 80% of wrong totals and rings on 20% of right totals. A new batch contains 20 wrong and 180 right. The forecast assumes that both conditional rates hold. In reality the alarm catches eight wrong totals and rings on 18 right ones. Did the forecast get precision right? Would staffing the review desk from that prediction work?

<details><summary>Reveal the check</summary>

| Per 200 bills | Detected errors | False alarms | Reviews | Recall | False-positive rate | Precision | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forecast | 16 | 36 | 52 | 80% | 20% | 4/13 | 80% |
| Observed | 8 | 18 | 26 | 40% | 10% | 4/13 | 85% |

The desk would expect twice the actual number of reviews. Twelve errors pass instead of four. The headline precision is exactly right even though both conditional rates halve. Accuracy actually rises. Here reviews mean unconstrained alert volume at the frozen cutoff. W57's capacity constraint would require its own selection rule. A uniformly random set of 26 checks catches 2.6 errors in expectation at this prevalence.

**Why the match is uninformative.** With prevalence p, recall t and false-positive rate f, precision is pt / [pt + (1−p)f]. At fixed p it identifies only the ratio t/f for interior rates. Multiplying both rates by the same positive feasible factor leaves precision unchanged. Exact integer enumeration at 20 and 180 gives five nonempty possibilities for (hits, false alarms) with that precision, namely (4,9), (8,18), (12,27), (16,36), (20,45). Possible recall ranges from 20% to 100%. Add total alert volume to precision and both counts become identifiable when denominators are known.

</details>

**Rival and acceptance test.** The rival is a pure shift in error prevalence. A fixed score function with unchanged class-conditional inputs implies stable class-conditional alert rates. Test the rates directly. Split on the original basket before rendering any variation. Freeze the alarm and compare the same underlying baskets with and without a voucher, and separately score a held-out collection of genuinely shorter baskets. Obtain gold arithmetic for unflagged cases too. Preserve the full denominator even if altering the bill changes whether the generator is wrong. For a cleaner check of the judge alone, also hold the supplied candidate's error type fixed. That controlled panel cannot estimate deployment prevalence.

Report both conditional differences and uncertainty by resampling whole source baskets, retaining orders, translations and controlled errors together. A conditional rate outside its preregistered tolerance falsifies that part of the forecast if uncertainty excludes the tolerance region. Inconclusive intervals warrant a narrower claim. Matching both rates at one cutoff still cannot establish identical input distributions. [Lipton, Wang and Smola, ICML 2018, abstract and §2](https://proceedings.mlr.press/v80/lipton18a/lipton18a.pdf#page=2) specify the stronger distributional assumption. Their paper supplies the assumption. The bill example is an independent derivation.

## German bonus · Check the obligation before the answer

The earliest [B12 issue, #425](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/425) describes a visual transfer exercise. The inspected W59 investigation instead changes basket length and vouchers. A German trial belongs outside its core. The exact German strings in any current notebook could not be checked. The following is a proposed semantic test, with no claim that the existing translation has an error.

**Predict.** Are these the same instruction? “Two tickets at 340 cents each and a drink at 125 cents. Deduct one 80-cent voucher from the entire bill.” “Zwei Eintrittskarten zu je 340 Cent und ein Getränk für 125 Cent. Ziehe pro Eintrittskarte 80 Cent ab.” If a model answers differently, is that evidence of a language problem?

<details><summary>Reveal the semantic controls</summary>

No. The first total is 725 cents. The second deducts twice, yielding 645. A matched German candidate is “Ziehe von der gesamten Rechnung einmalig 80 Cent ab.” A crossed English control is “Deduct 80 cents per ticket.” The wrong sign applied once yields 885 cents. A single ticket would hide the scope error. Use at least two tickets in a diagnostic pair.

Run the two meanings in both languages on the same original bill if archived evidence permits. First keep all prices in integer cents. Test decimal formatting as its own separate manipulation. Preserve quantity, unit price, sign, scope, currency, rounding and which total is requested in an independent item ledger. Flag an ambiguous variant before scoring either model. A correct within-language shift of −80 cents under both scope edits is compatible with tracking meaning. A consistent cross-language gap at matched meaning challenges transfer. A formatter or answer parser can still account for a gap, so score both the normalized number and the literal returned string. Group all versions by original basket. A fluent independent review remains outstanding.

</details>

**Why bother with provenance?** [Google Research's MGSM-Rev2 README, dataset description and replacement indexing](https://github.com/google-research-datasets/MGSM-Rev2/blob/main/README.md) explicitly reports corrections including translation problems, lists German and documents a one-based replacement log. The [original MGSM paper](https://arxiv.org/abs/2210.03057) describes manual translation of 250 problems into ten languages. A comparison of releases needs the original item ID and revision. Neither establishes any error rate in ARENA.

## W58 · G57 · Keep the actual errors paired

[W58.output and W58.check, lines 858–888](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) already require rounding, planted errors, correct totals, naturally wrong totals and constant-alarm controls. The [#506 files view, math_cases.md near line 932](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files) explicitly protects this work by moving the alternative to the bonus. Keep the A70 pilot. The useful further question concerns the identity and severity of changed decisions.

**Predict.** On eight real-error cases with costs in euros of 80, 40, 1, 1, 1, 1, 1, 1, the full judge catches cases 1–4. The rounded judge catches 3–6. Their alerts on all right totals are identical. Could the comparison pass a recall check and still cost a shop over €100 more?

<details><summary>Reveal the paired loss</summary>

Both detect half. Two catches are lost and two gained. The caught sets overlap on 2 of 6 distinct catches. Assuming perfect correction, losses on undetected errors are €4 and €122. That is €118 more with no change in review count. The estimate concerns this invented panel. A real comparison also needs correction success, review cost and inference cost.

An external example motivates looking for offsetting changes. In [Accuracy Is Not All You Need, §4.1 and Table 9, p. 15](https://arxiv.org/pdf/2407.09141#page=15), Llama2-13b chat under AWQ W4A16 on ARC Challenge shows a printed accuracy change of 0.00 and 6.31% flips. These are correctness transitions. Other answers can change while remaining wrong. These rounded benchmark numbers cannot supply a Qwen effect size.

</details>

**Research only.** Freeze the full model's generated candidate, gold amount, prompt, formatting, cutoff and scoring implementation. Change only judge precision. Pair a natural error with a planted one of the same signed magnitude, digit position and total length where possible. If no such match exists, report missing support. Large natural errors may be harder for both judges. Compare the paired precision-induced change on natural versus matched planted cases. Run a sham full-precision repeat before attributing instability to rounding. Report bill-level loss and signed gains and losses by source basket. A shift that disappears with a separately calibrated threshold supports calibration drift. Persistently reordered, costlier misses at equal review count challenge a pure threshold explanation. No fresh model run is required of learners.

## Independent checks for the remaining weeks

These are optional review tests. The [B11 week file](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json) documents the existing tasks in W51, W53 and W55 at rendered lines 1313–1317, 1416–1419 and 1505–1509. The [B12 file](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) gives W56, W57 and W60 at 805–808, 842–845 and 952–955. These snapshots are from the draft. [#505's commit list](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505/files) names the B12 merge e3ef0c9 and B11 merge 2f81f65. Individual merge diffs and full run outputs were unavailable here.

| Week | Current exercise to preserve | What to test independently |
|---|---|---|
| W51 X52 | Rare carry chains and their twins | A twin stopping a carry may also change output length. Compare 499 + 502 to 500 + 501. Both equal 1001. Only the former propagates a carry from units through tens. Both still carry out of hundreds. This varies carry-chain length while matching the result and its length. Retain the zero-carry twin separately. Rotate operands and balance digits across sum families. |
| W53 A65 | Commit suspicions before opening the key for 12 anonymous models | Keep all attempted names and preregister a semantic acceptance rule. A second fresh question on the same model can confirm a named behavior without providing a thirteenth independent model. Hold out an entire habit family to test transfer of the audit strategy. |
| W55 G52 | Record the first reproduction and 64 ways of following the paragraph | In a toy six-switch grid, suppose success means switches 1 and 2 agree. Each setting of either switch succeeds 16/32 times. Yet fixing both predicts all outcomes. Marginal sensitivity misses interactions. Select a clarifying sentence before unsealing a second paragraph. Do not count 64 configurations as 64 independent labs. |
| W56 A25 | Same-bill order comparison before state copying | Record correct/correct, wrong/wrong and both discordant directions for every basket. An alarm that identifies the wrong order perfectly on ten discordant pairs could coincide with ninety pairs that are both wrong. Conditional ranking then gives 10/10 and overall accuracy 10/200. Keep the two denominators side by side. |
| W57 A64 | Same 20 checks per 100 totals and a price comparison | Under a fixed quota with equal per-check cost, adding the same fee to both strategies cancels exactly. A fee-dependent reversal requires a change in volume, an option to abstain or heterogeneous fees. Name which rule applies before interpreting a price sweep. |
| W60 G50 | Defend the claim against its strongest counterexample and reproduce the figure | Freeze the rival, eligible basket types and loss tolerance before the last test. Reusing four-line failures to narrow the claim is discovery. Test the new scope on untouched baskets. With zero failures in 20 independent draws, a one-sided exact 95% upper bound is 1−0.05^(1/20) ≈ 13.91%. That cannot certify a 5% limit. Repeated translations cannot increase this count. |

[Goodfire, Validation](https://www.goodfire.com/blog/you-and-your-research-agent) describes selective reporting risks in agent work. The six-switch example is a separate mathematical reason to preserve the full grid. [Sharkey et al., §2.1.4, p. 17](https://arxiv.org/pdf/2501.16496#page=17) motivate predictive validation of an explanation. Here that means choosing a case on which a named rival disagrees, with a decision rule fixed before the answer is known.

## Local reconstruction

The first data block transcribes percentages for the 13 common rows of the GSM8K tables in the paper's order. Model labels have punctuation condensed. The German block follows Table 4's model order. All classroom examples are invented. The paper checks use reported numbers only.

[Local calculation · bills.py](../Checks/bills.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
