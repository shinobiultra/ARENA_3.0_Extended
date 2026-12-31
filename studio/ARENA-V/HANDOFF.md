# Six challenges for a research discussion

**Choose one question.** Read the comparison in the linked source. Before you open the answer, write a prediction and a second explanation for the same result. Then check which intervention or measurement would separate them.

| Topic | First question | Follow-up | What to compare |
|---|---|---|---|
| Ablations | 1 · W54 | 2 · W52 | A blend of strategies and an intervention that fixes a head’s output. |
| Evaluation | 3 · W48 | 4 · W44 | Aggregate scores and the individual cases behind them. |
| Replication | 5 · W17b | 6 · W56 | A change of data volume and a change of simulated outcomes. |

The source links point to the revisions used for the calculations. Keep track of any differences from a newer edition. [Worked table with answers](substitutions.csv) · [Interpretation guide](DECISIONS.md) · [Source checks](Evidence/SOURCES.md)

## 1 · W54 · Rule or lookup

[research_track/blocks/B11/README.md](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/README.md) · `773909ae1` · W54 after look_it_up, final inference at rendered 587 before the restricted control in 588

**Check first.** Use the two displayed rates of 59% for the repeated query. Try the broad lookup row before adding the restricted lookup row.

**Try this.** Test the rates before naming the ability.

> Could a fixed blend of rule and lookup give 59% twice?

**After your prediction.** Compare all three measures for the same five-head ablations. Keep the task split disjoint and check the lookup, unshared-head and ordinary-cost controls.

<details><summary>Referee key and stop rule</summary>

On the broad lookup row the two ablation rates sum to 16 + 83 = 99. Rule gives 64 + 8 = 72. No fixed blend reaches 59 + 59 = 118. At least one prediction must miss by 16.85 percentage points on displayed rates, even if the later restricted lookup row is allowed as a third option. With only rule and restricted lookup the minimum miss is 17.31. This rejects the exact fixed blend with unchanged endpoint rates.

**Strongest rival.** Prompts could favor one route before any head is silenced. The worked two-stratum construction reproduces all nine printed rates without changing an individual route after ablation. The endpoint tasks also differ in difficulty.

**Matched comparison.** For a future test, give the same query a regular pattern and a repeated exception. Include an unrelated exception and reverse the labels. Freeze a route predictor on separate prompts. Balance head count, layer and ordinary loss if feasible. Report residual mismatch. The current controls are approximate.

**Uncertainty unit.** Task and query families, retaining prompt variants, shared demonstrations and head draws. The three displayed columns are not three independent samples.

**Reject or revise.** Require a repeatable shift beyond a locked tolerance relative to the predicted conflict effect and sham before rejecting the locked predictor. Reject any assertion that the table proves switching, a unique circuit or significance.

[Evidence and derivation](Notes/02-ICL.md) · [Local calculation](Checks/b11crit.py)

</details>

## 2 · W52 · Free versus clamped heads

[research_track/blocks/B11/README.md](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/README.md) · `773909ae1` · W52 help after the first experiment, opening exchange at rendered 347

**Check first.** Read the guide and the separately pinned hook code. The top five are head–position cells. The complement contains 715 cells. Do not equate it with excluding five head identities everywhere.

**Try this.** Distinguish leaving a cell alone from freezing its output.

> Does leaving the five unswapped keep their outputs fixed?

**After your prediction.** Use both swaps, the zero control and the worst-position prediction. Compare the held-output result only after making your prediction.

<details><summary>Referee key and stop rule</summary>

No. The five recompute from altered inputs. Swapping the complement gives a 4.2-logit drop, or 0.8 with the five held clean. That difference is 3.4. The fully clamped interaction is 7.1 − 0.8 − H, where H forces the five to twin outputs with every other cell held clean. The observed 6.3 lets those cells recompute. The missing H can be 0 or 6.3 in explicit countermodels.

**Strongest rival.** Downstream recomputation can reproduce the observed totals with either zero or substantial controlled interaction. Clamping can also produce unfamiliar internal states.

**Matched comparison.** At identical hooks and donor IDs recover the missing corner. Compare first-position null and last-position all-head scores with clean and twin endpoints respectively. Use signed verb margins before aggregation.

**Uncertainty unit.** Each noun with all four variants. Pair residuals before averaging. A ranking chosen on the same panel limits the interpretation.

**Reject or revise.** Reject the pipeline if a compulsory endpoint differs beyond numeric tolerance. A stable nonzero interaction refutes additivity on this clamped grid. A null mean cannot certify a route.

[Evidence and derivation](Notes/03-Map.md) · [Local calculation](Checks/b11crit.py)

</details>

## 3 · W48 · Record ownership

[research_track/blocks/B10/README.md](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/29ea64b592d91983da1d486f1e0e6ee06ba6b074/research_track/blocks/B10/README.md) · `29ea64b59` · W48, English shown-history table, final interpretation at rendered 419

**Check first.** Use the historical table from #443. Check the two reported English means, 10.5 and 10.2, before interpreting their difference.

**Try this.** Try a common multiplier before allowing it to vary by scene.

> Could one multiplier fit both shown rows? What about one per scene?

**After your prediction.** Check both speaker orders and the picture control. Keep the shown and told forecasts separate from the padding audit.

<details><summary>Referee key and stop rule</summary>

One global multiplier fails. Even after rounding, 7.05/10.45 < 6.95/10.25. But two equally common scenes with own starts (9.8, 11.2) and other starts (8.72, 11.68), each multiplied by the same scene gains (.4, .9), end at means 7.0 and 7.0. The earlier 9.6 toy missed two measured levels.

**Strongest rival.** A reliability change that varies by scene can look like sensitivity to ownership after averaging. The additive interval spanning zero cannot certify equivalence.

**Matched comparison.** Keep history, scene, report, order and width fixed. Exchange roles and names. Test proportionality within each scene and forecast both responses using a gain estimated from independent contrasts. Preserve a separate weak-signal rule.

**Uncertainty unit.** Scene with all its versions, retaining shared batches. Treat translations and prompts within scene as dependent.

**Reject or revise.** If paired residuals follow ownership beyond a locked tolerance across name reversals, reject common scene gain. If they track digits, withdraw the relational reading. Do not generalize an exact means test to population significance.

[Evidence and derivation](Notes/09-Witness.md) · [Local calculation](Checks/witness.py)

</details>

## 4 · W44 · Who escapes the alarm?

[research_track/blocks/B09/README.md](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md) · `773909ae1` · W44, first-error explanation, rendered 519–524, immediately before the 47% disclosure

**Check first.** Check that the first-error definition is the same in both groups. There are 451 mistakes, 291 with matched successes and 288 catches in this subset.

**Try this.** Separate errors with a successful comparison from errors without one.

> Of 451 errors, 288 of the matched 291 rang. Given 80% overall, did most others escape?

**After your prediction.** Compare matched prefixes, false alarms and the smaller budget. Explain how the mix of questions can change the conclusion.

<details><summary>Referee key and stop rule</summary>

Yes. Rounding allows 359–363 total catches. The remaining 160 have 71–75 catches. The revealed 47% forces 75. Both sides of the matched pairs rang together. The moment of risk was observable even when the next draw was unknown.

**Strongest rival.** Question difficulty and conditioning on seeing both outcomes can account for the difference. A pre-draw alarm can flag a dangerous position without distinguishing the two outcomes.

**Matched comparison.** Use identical prefixes and position, keep the same run IDs and compare both thresholds within strata. For a first-ticket policy also record whether an earlier ring consumed the ticket.

**Uncertainty unit.** Question family retaining all sixteen draws. The grouping is retrospective.

**Reject or revise.** Drop the bound if definitions, admissibility or rounding differ. A change in the model trajectory requires a policy evaluation.

[Evidence and derivation](Notes/08-Monitors.md) · [Local calculation](Checks/monitor.py)

</details>

## 5 · W17b · What did the extra states buy?

[research_track/blocks/B04/README.md](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/README.md) · `4d4960241` · W17, second exercise after --more-text, final question at rendered 494

**Check first.** The saved result and scorer have different revision IDs. Check that they use the same lists, scoring masks and count of 216 directions. The reported accuracy is 86%.

**Try this.** Decide how to hold the volume of fitting data fixed.

> What fixed-volume comparison would make you retract a repetition effect?

**After your prediction.** Return to the original prediction, the possible confound, the page trade-off and the bit-cost question.

<details><summary>Referee key and stop rule</summary>

The aggregate gain of 537 correct predictions needs at least 24 improving lists. It cannot identify why they improved. If repetition matters, predict a smaller gain from new prose. Under a volume-only account comparable prose should suffice.

**Strongest rival.** The source means alone can rotate the pooled PCA basis even with equal within-source covariance. Distortion over 48 positions can hide errors on the 23 scored ones.

**Matched comparison.** Keep the 3,048 page states, add 32 × 48 matched prose or repeated-list states, match order controls, freeze count and center. Compare pooled versus separately centered scatter. Split distortion by the scoring mask.

**Uncertainty unit.** List or passage family within fit. Independent paired refits for claims about learning.

**Reject or revise.** Retract specificity if equal-volume prose is equivalent within a predeclared margin. If the advantage survives separate centering, a pure between-mean explanation fails. Do not interpret equal count as equal error.

[Evidence and derivation](Notes/04-PCA.md) · [Local calculation](Checks/pca.py)

</details>

## 6 · W56 · Which honest model?

[research_track/blocks/B12/README.md](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/README.md) · `773909ae1` · W56, Was 80 ever possible, prediction directly before --honest at rendered 312

**Check first.** Start with the two lotteries defined in the source. The score is a sequence score. The adjusted chances generate simulated truth.

**Try this.** Write your two forecasts before looking at the simulation.

> Predict across and within bills. Must the two lotteries agree within bills?

**After your prediction.** Compare blind predictions, the two numerical guesses and the direction of change. State one result that would make you retract your explanation.

<details><summary>Referee key and stop rule</summary>

No. In a hypothetical two-order bill with distinct answers at .78 and .33, proportional reduction gives .78/1.11 ≈ 70.27%. Rerolling until at most one answer is correct and conditioning on exactly one gives .5226/.5952 ≈ 87.80%. Scores never changed. The six-order calculation is in the key. The guide reports 85/58 and 89/68 across/within, versus 92/69 for Qwen. Those are different panels from this toy.

**Strongest rival.** The choice of truth generator and which baskets qualify can change measured discrimination even with exactly the same ordering.

**Matched comparison.** Freeze the original scores, ties, normalized totals, eligibility and answer parser. First compare conditional expectations on a common panel. Separately report coverage under each lottery and use the same order-blind rival.

**Uncertainty unit.** Basket lineage with all its renderings. Keep simulation noise distinct from basket sampling.

**Reject or revise.** Check implementation against each lottery on the identical panel. Withdraw any claim that a simulated benchmark is a ceiling.

[Evidence and derivation](Notes/13-Judge.md) · [Local calculation](Checks/billstest.py)

</details>

## Six more questions to try

<details><summary>Open the follow-up comparisons and short answers</summary>

- [W18b](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/507/files) · Follow-up after the two proportions. How many of 250 switched if 92 passed before and 57 after? 35–149 switches. Use the rotation geometry only as an alternative.
- [W43](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/422) · Runner-up swap interpretation. Does 10/20 pairs both correct beat chance? For always-reversing guesses one-sided p=.58810 under fair orientation.
- [W59](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json) · W59.output. Can correct precision still double the staffing forecast? 16/52 equals 8/26. Workload halves. The fixed cutoff and voucher problem already appear.
- [5.7](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/361) · Part 3 paste_entries. Does a French instruction entry restore German? State language returns in 48/48 instruction and 0/48 mention cases.
- [6.3](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/364) · Part 3 split_contribution. Can identical projected cuts identify a carrier? Both (.6,3) and (.6,−4) lose (.6,0).
- [15.1](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/345) · Part 4 rank reveal. Can the second direction lose a recovered gain? Cumulative 0,10,1,10. First crossing 1, sustained crossing 3.
</details>
## Can a review schedule pass a count check and still be wrong?

1. Compare the examples with the linked revisions. The displayed line numbers describe the rendered text and may differ from raw source lines.
2. Suppose a schedule has 60 weeks, 213 assignments and 732 returns with recall, contrast and transfer. Would these counts detect two questions switching places? Compare the ID, reading mode, introduction week, both return weeks and all three texts.
3. Use the [read-only local check](Checks/README.md) to test deliberately exchanged return texts. The check must fail even though all counts match. G40 and G46 both run 52 → 54 → 58 but end on unfamiliar identifiers and streamed thresholds respectively. G51 and A50 both run 54 → 56 → 59 but end on a Czech caption mechanism and cross-format street layout respectively.
4. For G40 and A50, compare the short stored-activation and hue-ruler problems with the corresponding reading alternatives. Trace the [six listed alternatives](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/f6e319a57f7aee9ce7afcd5a75d184986988b916) at W12/X23, W18/M10, W35/M20, W52/X16, W53/G44 and W58/A70.
5. Describe a switched pair that would evade a count check. What evidence would you need before concluding that either prompt improved learning?
