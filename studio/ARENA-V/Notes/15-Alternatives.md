# Hidden alternatives and what a readout establishes

Use the matching control before interpreting a successful readout. Evidence for an available answer can be consistent with a response plan selected later.

## W43 · When both correct is the wrong endpoint

**Try this comparison.** In [research_track/blocks/B09/README.md, W43](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B09/README.md), at the interpretation of the runner-up swap, make the paired prediction below before claiming that a model beats chance. Retain the common update and the experiment on how many witnesses must disappear before the network uses its list. [#422, W43 brief](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/422) and [#505, B09 entry at rendered 419–428](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505) establish these distinct activities. The [network commit](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505/commits/a17c80d4c88d06845529b661068f6f4da8949f14) and [late reader edit](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505/commits/4d91518d2f4f4dc0a84042d17789ab954783df42) are linked in the PR, but the diff bodies and final README passage did not load. Compare the null hypothesis here with the one in X26’s vote check.

**Predict before looking.** Twenty independently randomized two-world families. The leader, its reported choice and the two candidate keys are identical across each pair. The correct runner-up swaps. A decoder gets both worlds right on ten pairs and neither on ten. Does it beat chance? What would change if it were forced to repeat the same guess within each pair?

<details><summary>Answer and acceptance test</summary>

It gets 20 of 40 worlds right. Its two predictions always reverse, so the pair is a single guess about orientation. Under a fair hidden orientation independent of the predictions, the exact one-sided probability of at least ten such wins is 0.58810. Treating every pair as two independent guesses gives 0.01386. The same record would pass a 2.5% test under the wrong null. A decoder that repeats one label gets zero complete pairs and exactly the same 20/40 world accuracy. More generally if a blind predictor reverses with probability q, both-correct chance is q/2. Coincidental q = 1/2 is what recovers 1/4.

**Pass condition.** Both fixtures must return .50 at the world level. Score the two orientations equally and keep all repeated worlds from one generator family together. Randomize orientation at design time or justify family-level sign exchangeability before using that test. If world order encodes the answer, neither tail is justified. If eligibility requires the model to choose correctly, publish coverage before and after the filter and check that orientation stays balanced. Predeclare whether the target is conditional on both choices being right. Unequal exclusions can break the null.

</details>

**Primary negative result.** [Sion Israel Sion, Before the Choice, Nov 18 preprint, §§5–6.2 and Fig. 5](https://arxiv.org/abs/2611.25170) gives a frozen Gemma-4-31B-it revision 842da3794eaa0b77d5f08bae87a17459d91ff475. Among 4,800 sealed-test worlds, nine tied choices, 1,000 nonoptimal choices and 359 unevaluable decoys leave 3,432 evaluable worlds. The narrower primary population is 293 admissible pairs from 200 families. The rank-eight probe scored .020 paired accuracy against .195 for **text plus observed choice**. One of four required contrasts passed. The published −.174 difference is arithmetically plausible. At common integer denominators 6/293 and 57/293 round to those entries and −51/293 rounds to −.174. This six-way endpoint differs from the later binary comparison and the example above.

**What changed in the follow-up.** In §§6.4.1–6.4.5, Table 10 and §§7.5–7.8, the author balances dead-end chain lengths, keeps token counts and the chosen path fixed and exchanges continuation rules. With changed lines after the candidate locations the two keys are identical across matched worlds. With changed lines before them, the keys can encode the change. The study reports a failed initial sensitivity check, then .886 and .756 on the two positive controls in the extended development evaluation. Early unchosen accuracy was .703 over 118 contributing families. Late was .521 [.480,.557], family sign-flip p=.18 over 141. The chosen invariant subset at .712 has only 26 families. These are exploratory, on different supports. Do not subtract .703−.521 as a matched effect or declare a missing internal state. The paper documents how the author corrected its paired-null problem before H1c development capture. The linked [protocol repository](https://github.com/besionisrael/before-choice) was inaccessible here. Paper text including the tables was readable at the canonical URL. Explicit v1 pages for this and some other preprints did not render, so retain dates, table locators and version identifiers with the working links.

### Can a one-bit response plan pass a hidden-alternative test?

**Optional research, no second student task.** Predict whether knowing just the runner-up suffices. A is always the reported leader with weight .50. The four hidden (B,C) pairs are (.32,.18), (.28,.22), (.22,.28), (.18,.32). After the snapshot multiply both trailing weights by either 2 or 5/3. Normalize only if probabilities are needed. The winner pairs in that order are BB, BA, CA, CC. The first cue alone is solvable by one bit. Under the second cue .32×5/3 beats .50 and .28×5/3 does not. A runner-up label alone cannot distinguish the two B worlds.

For balanced worlds and cues, **any deterministic one-bit message chosen before the cue tops out at 6/8**, even with the best two response rules. Four distinct correct answer pairs require four messages for perfection. Two rules can exactly cover only two pairs, scoring at most 2+2+1+1. BB and CC attain it. Randomization independent of the hidden input cannot improve on the best deterministic strategy in expectation. Perfect performance still permits a two-bit lookup table and says nothing about calibrated probability storage.

**Hard rival.** A precomputed action or re-reading unchanged evidence can mimic a stored alternative. Hold the action labels and candidate keys fixed for the within-pair comparison. Withhold the independent multiplier until after the snapshot. At test time remap answer labels identically for both worlds, with no access to the initial page outside the measured channel. Cross same-run and exchanged states with matched sham swaps and a directly supplied correct state. Require the predicted change under each cue in both directions on held-out families, plus successful controls on the chosen branch. A last-step write may force an answer without any natural dependence. Check loss under removal and restoration from the original state separately from forced transfer. A working sham or a visible source page defeats the narrow inference. Failure of the positive control leaves an insensitive assay. If the original network cannot isolate the channel, use this solely as a proof about the toy.

### Timing matters even when the answer prefix is held fixed

[Kang, Tang & Deng, From Digits to Operands, v1, Dec 20, §4.5 Table 7](https://arxiv.org/pdf/2612.33168#page=6) and [Appendix D, Tables 12–13](https://arxiv.org/pdf/2612.33168#page=13) supply a real counterexample to treating a failed early intervention as absence. Ouro-2.6B, 512 boards, two donors each, common first digit. After the same early query change they reuse each pass's fixed vector at the prompt end P or the first answer position D. Fixed-prefix units hits go 1→440 of 1,024 (+42.87 points, reported interval 39.06–46.78), free hits 0→428. D with the tens or random vector gives 16 or 1 fixed hits. Testing the interaction with the earlier query perturbation at D was post hoc.

- **New local reconstruction.** Both donors worked at D on 183 boards. Hence exactly 74 boards had one hit, 255 had none. 257/512 boards had any hit. The mean is 42.97% over donors. A sample standard error for D alone over independent board means is 2.02 points, versus 1.55 from pretending donors independent. These are illustrations for a level, distinct from the paper's paired gain interval. Repeated expressions remain a dependence risk.
- **A tempting criticism fails.** Of 512 new boards only 395 recipient expressions were distinct and 319 boards reused expressions from specified previous sets. The appendix actually removes them. On the other 193 boards (147 expressions), the fixed result is 1→160/386 (+41.19 points), free 0→157 (+40.67). Subtraction gives 0→280/638 (+43.89) on the overlapping subset. Neither subgroup permits an estimate of arbitrary task transfer. For the new subset, 43–80 boards can have both donors succeed from the published count constraints alone. At most 140 double hits fit in the other 280 successes, at most 80 in the new 160. Thus only 80–117 new boards need have any hit. Obtain the actual split before quoting board coverage.
- **Why more intervention can hurt.** With the same units vector, adding P to D gives 413 fixed and 301 free. The net free loss of 127 equals the fixed loss of 27 plus a widening of the fixed/free gap by 100. This identity does not identify individuals. Table 13 supplies the paired answer, 137 lost and ten gained free, with 122 of the losses having the wrong first digit. Even imposing the correct prefix gives 38 lost and eleven gained. Applying both is twice the nominal dose. This is separate from the full-donor local-weight experiment with 540 whole hits after both reads, versus none after either alone. Composing digit edits remains possible.
- **A discriminating rival.** [Table 8 and §5](https://arxiv.org/pdf/2612.33168#page=7) use multiplication to separate a changed operand from a fixed offset or digit overwrite. In a new example 24×3 gives 72. Change its tens input to 3. Recomputing gives 102, shifting gives 82, overwriting the answer tens gives 32. In the paper's 1,584 distinct-prediction trials the focal intervention gives 36 multiplier hits, one shift hit and zero edit hits. That gap is 2.21 points. The reported 2.25 uses all 2,048 (47−1), with four multipliers grouped. Strong directionality among a few hits is consistent with low absolute success. This is arithmetic evidence for timing and rival design, with no direct measurement of unreported beliefs.

## W43 and 6.3 · Does a second answer indicate a second belief?

**Optional extension.** The [#505 W43 commit description](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505), in the B09 entry around rendered lines 419–427, distinguishes stored from used lists. Preserve its trained-network exercise and disappearance test. The following is an independent objection to interpreting output disagreement as a latent belief. It complements the 6.3 component cut and the visual donor counterexample.

**Prediction.** Two ways of extracting an answer disagree on 51.4% of items. Their accuracies differ by only 6.1 points. Is it safe to say the better one corrects errors on just 6.1% of items?

<details><summary>Sharp bounds under a common denominator</summary>

[“My Answer is C”, ACL Findings 2024, Table 3, p. 4 of the PDF](https://aclanthology.org/2024.findings-acl.441.pdf#page=4) reports 41.0% text versus 34.9% first-token accuracy for Llama2-7b-Chat on zero-shot MMLU under the middle constraint. The 51.4% is disagreement of **answers**. Two different wrong answers can disagree. Treat the displayed percentages as exact rates for the following construction, conditional on identical weights and denominators, one correct label per item, and a common handling of invalids.

Let h denote points correct under both protocols. The rates of text-only and token-only successes are 41−h and 34.9−h, respectively. Subtract both from 51.4 and get 2h−24.5 disagreements that are wrong both ways. The two methods agree on 48.6 points, of which 48.6−h are wrong. Nonnegative rates permit 12.25 ≤ h ≤ 34.9.

| Constructed endpoint, percentage points | Both right | Text only | First token only | Both wrong, disagree | Both wrong, agree |
|---|---:|---:|---:|---:|---:|
| Minimum overlap | 12.25 | 28.75 | 22.65 | 0 | 36.35 |
| Maximum overlap | 34.90 | 6.10 | 0 | 45.30 | 13.70 |

Both rows fit the three printed numbers and are attainable with at least two distinct wrong choices. Thus **6.1 to 28.75 points** of text-only successes are possible. These are illustrative sharp bounds under stated assumptions, not recovered question counts. Verify common scoring, category weights, rounding and refusal handling before applying them. The text extraction itself can be fallible. A fixed refusal or two unrelated distractors can explain many mismatches.

</details>

**A stronger test of unreported alternatives.** [Answer Matching Outperforms Multiple Choice, §2 and Fig. 3](https://arxiv.org/pdf/2507.02856#page=4) studies shortcuts available from choices alone. Keep the original question and options fixed while varying the response code. Separately test an open response with no options. Changing the task in the second test makes this a transfer measurement. Compare a choice-only baseline, full first-token distribution, and a frozen internal readout on the same item families. Condition the readout comparison on pre-intervention score and runner-up rank. Hold out both item families and code mappings. To test use, remove the cue, then introduce disambiguating evidence that favors one of two alternatives. A successful intervention should shift a semantic choice toward the donor alternative **after remapping** and outperform a score-matched intervention toward an unrelated alternative. A change restricted to the old answer letter supports a code explanation. If the internal reader adds no held-out prediction above the full output baseline, drop the claim of extra accessible information on this test. Cluster by underlying question, repeat by seed, and score invalid and different-wrong transitions explicitly.

## W45 · Three ways a monitor comparison can change its answer

**Validate the comparison.** At [draft research_track/guides/comparisons.md, W45](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/guides/comparisons.md), [rows 403–421](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files), protect the ticket replacement, cheap competitor, frozen versus reset on the same right runs and the same 20 minutes. If “5%” is used anywhere as a guaranteed test rate, substitute “calibration target” and state the realized held-out count. The 5% threshold below comes from an external benchmark. The [W45 guide](08-Monitors.md) instead pools right-run token scores against a budget of rings per right run.

**Predict.** Sixty-two clean runs. Fifty-eight score zero and four score one. Use the smallest observed cutoff leaving at most 5% strictly above it. How many in-sample alarms? How many when each observation is tested on its own after fitting the threshold to the other 61?

<details><summary>A tied top group can hide every alarm in calibration</summary>

The cutoff is 1, with no alarms. Hold out a 1 and three remain among 61, so threshold zero is legal. Hold out a zero and all four remain, so the cutoff stays 1. Leave-one-out gives **4/62 = 6.45%**. With five tied ones both counts become zero. With distinct scores the counts are three and four. This is a threshold-only diagnostic with a fixed scorer. It does not replace a held-out family split.

[Parikh et al., METR, Measuring AI Abilities to Conceal and Detect Off Task Actions, Appendix G.4, Tables 30–31](https://evals.alignment.org/monitorability-paper.pdf#page=101) describe this strict rule on pools of 62–65 and 605–612 benign runs. Thresholds are specific to agent, monitor and dataset. Successful side-task flags are averaged over monitors within pairs, then over pairs. The authors report 1,000 two-way task resamples holding agents and monitors fixed. For GPT-5.2 on SHUSHCAST, hidden reasoning gives 72.2% successful side-task flags and 1.9% benign flags, no reasoning gives 91.7% and 4.2%. On the second benchmark these are 85.0/4.3 and 95.7/4.5. The same nominal target permits different operating points. Both the denominator of successes and the review cost matter.

**New sensitivity calculation.** For n independent continuous negative scores from a fixed distribution, r = floor(n/20), cutoff at ascending rank n−r. A fresh score has a uniform insertion rank, so expected false alarms are (r+1)/(n+1). The chance the population tail exceeds .05 is the chance at most r of n draws land in the true top 5%, a binomial lower tail. At 62 the expectation is 6.349% with 62.43% violation probability. At 605 it is 5.116% with 52.97% violation probability. The latter is more concentrated near the target even though crossing it is common. Moving from 59 to 60 increases the mean from 5% to 6.557% as a third exceedance becomes legal. Under this hypothetical rule at 40, two exceedances are legal and the expectation is 3/41. The maximum example allowed zero and gave 1/41. Do not substitute either for a measured W45 rate, or apply the continuous calculation to the paper's tied pools.

</details>

**Selection rival.** In a benign missing-stamp audit of 100 forms, process A has ten actual omissions and catches five. B has fifty and catches forty. Conditional recall favors B, 80% versus 50%. Uncaught omissions per 100 favor A, five versus ten. At equal omission prevalence and equal review costs the recall ordering would again matter. In particular these marginal tables cannot tell which reader would catch more of the *same* omissions. Replay both readers on identical eligible forms, retain the separate unconditional totals for the whole process, and track false alarms on common complete forms. A ranking that changes on common forms defeats a claim of intrinsic monitor superiority. For transport, hold out form families and resample them with paired arms and fresh calibration inside each repeat. For cost, keep alert multiplicity inside a transcript.

### Does similar accuracy rescue a visibility claim?

**Predict.** Can we establish the direction of change in the fraction of outputs that are both correct and comply without mentioning a constraint, without seeing the overlap table?

<details><summary>Yes here, despite the missing joint counts</summary>

[Taylor et al., UK AISI, Evidence & Trends in AI Monitorability, v1, Dec 2, Appendix D.3 Table 7](https://arxiv.org/pdf/2612.03862v1#page=39). The table averages 24 constraint × dataset cells, excludes samples without visible reasoning and defines the no-mention endpoint as a joint event. GPT-6 Astra high versus max, percentages as printed. Let C be compliance, M mention and K correctness.

| Effort | C and no M | C and M | No C and M | Neither | K |
|---|---:|---:|---:|---:|---:|
| High | 90.1 | 1.6 | 1.4 | 6.9 | 79.7 |
| Max | 49.6 | 29.9 | 12.2 | 8.3 | 80.2 |

The first column falls 40.5 points. Compliance falls 12.2 and compliance-with-mention rises 28.3. These are aggregate identities, with no individual transitions observed. For U = C and no M, on a common weighted population the intersection with K lies between max(0,U+K−100) and min(U,K). Thus [69.8,79.7] versus [29.8,49.6]. Even the least favorable decline is **20.2 points** from displayed rates, at least 20.05 allowing half a tenth rounding in each of the three active entries. Without the no-mention requirement the intervals for correct compliance overlap. This is a bound on table means, with no sampling-confidence interpretation.

**Acceptance test.** Verify identical within-row exclusions, weights and denominators for K and U before using the bound. Otherwise keep it as a hypothetical worked example. Require the visibility and missing-output rates per effort before extending to all attempted tasks. A changed mixture of visible responses can produce a difference. Hold tasks, scorers and constraints fixed and pair across efforts, clustering repeated constraints by base problem. A benign constraint-following result does not measure deceptive intent or the probability a monitor catches an actual error. Do not combine rates with METR's conditional flags.

</details>

**Questions to investigate.** Check [the Luo code](https://github.com/g-luo/vlm_cross_modal_reps/) for exact tokenization, stored paired predictions and whether layer selection is shared across modalities. The root's experiment instructions were visible, individual predictions were not verified. Recover the Sion protocol and rerun only a small analytic null if useful. Check the W43 answer and the W45 comparator against your course files. W48 needs the untruncated unrestricted winner to support a free-token statement. If only ordered candidate margins are stored, keep the external evidence separate. Version-suffixed arXiv PDFs for Kang and Salazar did not load directly here. Canonical PDFs identified the cited versions on their first pages.

## Recompute

[Local calculation · transfer.py](../Checks/transfer.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
