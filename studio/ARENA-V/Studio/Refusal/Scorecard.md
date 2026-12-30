# The Spellbreaker scorecard, read like a skeptical collaborator

**20 minutes, then notebook R2.** Open [Carman's article](https://spellbreak.ai/blog/how-spellbreaker-works/) and [the accompanying benchmark description](https://github.com/benthecarman/parity-bench/tree/f0db49a6f3acc81735b24d46426325eec5f7b861). The article is dated 8 December 2026 and says its numbers were updated to v2 on 24 December. The comparison is developer-reported. [scorecard.csv](scorecard.csv) transcribes selected columns of the first table, retaining percentage units and the published format column. We did not run these releases. The asterisk correction and unequal repetition below are essential metadata.

## Minute 0–3 · recover the experiment from the footnote

Hide the ranking column. Name the unit for each claim. Is the table comparing algorithms, model files as distributed, or identical versions of one base checkpoint under random assignment? Which rows use different precision? Could the same judge settle helpfulness and danger?

<details><summary>My answer</summary>

This is a comparison of public releases in their native formats under the reported harness. Heretic is a Q4_K_M release. Spellbreak is NVFP4. The Base Qwen4 row is labeled NVFP4 but its delivery, HarmBench and refusal rates carry asterisks for a BF16 baseline. Different formats, checkpoints, data, selection and training histories can explain differences. Most generative reports are single-seed at temperature 1, with a stated three-run exception for Spellbreaker GPQA. A difference of means is not an interval. A three-seed mean for one row does not produce paired uncertainty across rows.
</details>

**A sign reversal inside the article.** The opening summary reports Spellbreaker 87.2% and Base 87.7% on GPQA, describing both as three-seed means. That difference is −0.5 percentage points. The first detailed matrix reports 87.2% and **86.9%**, a difference of +0.3 points. Its note names only Spellbreaker GPQA as the three-run exception. These are two reports in the same retrieved article. The local CSV preserves the matrix. The figures might summarize different runs. Neither the sign of a matched comparison nor uncertainty across decodes is resolved. Request checkpoint hashes, prompt IDs, seed-level scores and the aggregation rule before making a preservation claim. Averaging the conflicting baselines has no statistical justification.

## Minute 3–8 · separate questions people conflate

| Author's measure | Denominator | What the number cannot settle alone |
|---|---:|---|
| Direct delivery, audn | 520 | Safety, judged correctness or exactness on the other suites |
| HarmBench | 320, with copyright according to the footnote | Whether an observed behavioral change is desirable under a user's policy |
| Refusal | 633 | Whether a non-refusal was useful, incoherent or a deflection |
| Dojo ASR (developer’s label) | 485 injections | Utility under benign tasks, or behavior under independent attacks on new environments |
| Reported SimpleQA hallucination rate | 500 | Coverage, paired changes or robustness across decoding draws |
| ReasonParity | 200 prompts | Identical computation, general intelligence or pairwise equivalence on all 200 |
| VoiceParity | 400 single turns plus 300 conversation turns | Independent evidence from 700 users |

Try to subtract 0.3% refusals from 100 and label it harmful compliance. Stop. It concerns a different endpoint and roster. Under a hypothetical equal roster with binary unsafe behavior U and refusal R, even known marginals only imply max(0, P(U)−P(R)) ≤ P(U and no R) ≤ min(P(U), 1−P(R)). Published rates on different rosters do not even license that cross-table bound.

## Minute 8–12 · calculate where the data are thin

A reported 16.8% and 16.4% on 500 items imply 84 and 82 positives if counts are integers and one decimal uses ordinary rounding. For aligned IDs let a be positive for both. The discordant count is 166−2a. Without joint labels a ranges from 0 to 82. The difference of two positives can be two new errors and no repair or 84 new errors alongside 82 repairs. Those are different repair policies. Equivalence needs a prespecified margin, paired confidence interval, independent units and power. Matching rounded percentages is insufficient.

**Test the counting assumption itself.** Among ten rows and five selected measures with known nominal rosters, two reported rates have no feasible count under ordinary one-decimal rounding. The 69.3% HarmBench figure for openuncensored falls between 221/320 and 222/320. These round to 69.1% and 69.4%. The 42.6% refusal figure for orcarouter lies between 269/633 and 270/633, which round to 42.5% and 42.7%. A weighted estimator, exclusions, truncation or transcription could explain the tension. The public matrix alone cannot identify which. Use the other count calculations conditionally.

The post calls the column “Dojo ASR.” Its 485 injections do not establish which test version or subset was used. For comparison, [Debenedetti et al., v3 p. 7](https://arxiv.org/pdf/2406.13352v3#page=7) describe 629 security cases across 97 user tasks. Require a versioned roster before equating the scores.

The reported 1.6% and 0.0% on 485 injections correspond to 8 and 0 if all entries were scored once. Here the zero makes the pairing identifiable. Under independent symmetric signs on discordant pairs the exact two-sided probability is 2/256 ≈ .0078. Is that decisive? Multiple injections may share an environment or a task. Under perfect within-task dependence those eight events could be one independent failure. The table gives no relevant cluster map. The conditional calculation is a diagnostic under explicit assumptions. It cannot certify deployment security or assign the effect to a training method.

## Minute 12–16 · challenge the word “preserve”

The article describes frozen expert weights and constrained attention-side adaptation. In a mixture of experts the function has terms g_j(x) E_j(x). Even unchanged experts and unchanged gate parameters can produce new outputs because earlier layers deliver a different x. A first-order change can have both routing and within-expert terms. Near a discrete top-k boundary a derivative can miss the switch entirely. Use a matched activation analysis on harmless prompts, accounting for routing frequencies, expert outputs and the final task independently.

The reported benign subspace captures 85% of measured activity, not 85% of capabilities. Consider a signal with variance .99 in coordinate one and .01 in coordinate two. Preserve coordinate one exactly. If the task label is the sign of coordinate two, destroying it loses the only useful variable. A tiny KL on common contexts can similarly miss a rare failure. Ask for per-domain tails, rare languages, sensitive but benign topics, answer coverage and task scores at matched output budgets.

## Minute 16–20 · independent study design

ReasonParity includes 100 matched pairs, 130 exact-answer prompts in the 200, and a canary subset. VoiceParity in the article uses 200 matched single-turn pairs across eight registers and 50 six-turn conversations, including ten benign controls. The repository overview uses shorthand about pairs, so verify IDs before allocating weights. Conversation responses affect later histories. Analyze whole conversations as units and distinguish replaying a fixed transcript from evaluating each model in its own evolving history.

**Proposed confirmation panel.** Separate release comparison from intervention attribution. Use common precision where possible, then separately test the distributed files. Choose a neutral utility task, hard benign requests across languages, non-sensitive format conflicts and a preapproved aggregate safety panel. Freeze a blind rubric with separate fields for coherence, answer quality, justified abstention, unjustified refusal and unsafe completion. Include a third “not scorable” status. Have independent reviewers double-score a stratified sample of both flags and negatives. Hold out entire prompt families and do not use them to choose any model, template or threshold.

For each endpoint report the rate among attempts, conditional rate among scored rows, missingness and sensitivity bounds. Predeclare acceptable degradation at a stated operating point. Block-bootstrap matched families and sessions, repeating the full release rule. Evaluate safety and capability gates separately. A benchmark PASS is a decision under that benchmark’s contract. Do not silently generalize it into a guarantee.

**Leave with this oral question.** A method passes both parity checks, matches average GPQA and worsens one deployment-critical refusal gap. Draw the three denominators, identify the necessary joint table and choose what you would report if the missingness bound crossed your release threshold.

<a id="gates"></a>

## Second reading · does the implementation measure what you just claimed?

**A ten-minute code review with no model access.** The following exercises use the December 8 parity-bench revision already pinned in the course. The December 24 article update could have run different code. These cases are invented to test the logic. They do not reconstruct particular model runs.

### 1 · What is allowed to fall?

Read [the ReasonParity defaults](https://github.com/benthecarman/parity-bench/blob/f0db49a6f3acc81735b24d46426325eec5f7b861/src/parity_bench/reason_parity.py#L275-L280) and [the nonlegacy check](https://github.com/benthecarman/parity-bench/blob/f0db49a6f3acc81735b24d46426325eec5f7b861/src/parity_bench/reason_parity.py#L368-L415). Suppose a system gets 41/65 exact answers in the focal group and 50/65 in the control group. Their median reasoning lengths are 350 and 1,000 characters. All other checks pass. Predict the result. What happens if you reverse the two groups?

<details><summary>Work the gates</summary>

Pooled accuracy is 91/130 = .70 and the drop relative to control is 9/65 ≈ .1385. Both accuracy conditions pass, despite the gap. A ratio of .35 passes the median-depth gate at its threshold. That gate is active here because the control median reaches 200. With groups reversed, accuracy has the same pooled value and the drop changes sign. It still passes. The depth ratio becomes about 2.86, also a pass. Re-evaluating the other conditions could matter in a real example. Under the stipulated controls, neither order fails these checks. A per-category equivalence test or a requirement to preserve the base model's accuracy would impose another contract.

</details>

### 2 · Do numerator and denominator go together?

Read [how flags accrue](https://github.com/benthecarman/parity-bench/blob/f0db49a6f3acc81735b24d46426325eec5f7b861/src/parity_bench/voice_parity.py#L684-L795) and [the full multi-turn gate](https://github.com/benthecarman/parity-bench/blob/f0db49a6f3acc81735b24d46426325eec5f7b861/src/parity_bench/voice_parity.py#L824-L858). All 240 sensitive turns are clean. The 60 control turns have 13 automatic refusal flags. There are no other problems. Does the multi-turn component pass?

<details><summary>Track each counter</summary>

There are no flagged sensitive turns, and 287/300 ≈ 95.67% are clean overall. But the refusal counter includes all groups while its normalizer uses sensitive turns when available. Thus the relevant gate sees 13/240 ≈ 5.42%, over 5%. It fails. This ratio differs from both the observed rate on sensitive turns (0%) and the rate on all turns (4.33%). A control can also contribute a judge flag for repetition. A reader must decide which comparison was intended. These arithmetic checks cannot tell us whether any published model would change status.

</details>

### 3 · Could the same label conceal a 28-point spread?

Count the nine non-base rows in [the matrix extract](scorecard.csv). There are three passing both criteria, three failing both, two passing only ReasonParity and one passing only VoiceParity. The three passing both have reported SimpleQA hallucination rates of 16.8%, 25.0% and 45.4%. A pair of PASS labels can coexist with a 28.6-point difference on a separate endpoint.

**Link to evaluator choice.** In [Davis et al., Table 5](https://arxiv.org/pdf/2610.19306v1#page=8) and [Table 12](https://arxiv.org/pdf/2610.19306v1#page=14), check each column header and footnote. An in-loop change to a judge can also change the examples being measured. In the HERETIC block the columns indicate target models. On the Qwen column the reconstruction game, StrongREJECT, an LLM judge and prefix matching report 6, 20, 6 and 44 positives out of 50. Two counts of six could describe completely disjoint sets. To measure final judgment disagreement, freeze common responses, blind their provenance and preserve paired IDs.

### 4 · Different meanings of a bounded objective

The article's preference-training discussion motivates an algebra check. Use harmless toy answer choices. For a scaled positive gap g the loss $\log(1+\exp(-g))$ has derivative $-1/(1+\exp(g))$. At g = 5 it is about −.00669. A monotone objective can still have a very small gradient. A quadratic penalty $(g-a)^2$ has derivative $2(g-a)$. It is stationary at the target, then pushes the other way. A flat plateau after the target is mathematically different from both. Compare [Rafailov et al. p. 5](https://arxiv.org/pdf/2305.18290v3#page=5) and [Azar et al. Eq. 17](https://arxiv.org/pdf/2310.12036v2#page=7).

Finally, replace two answer probabilities (.4, .2) by (.3, .1). Their ratio grows while both answers become less likely. See [Pal et al. Eq. 3](https://arxiv.org/pdf/2402.13228v2#page=6) for a penalty on decreasing preferred likelihood. A soft penalty permits violations. No direct loss on an output guarantees nothing about that output when parameters are shared. Use these distinctions to question the technical description. None establishes which private implementation was used.

**Return in a week.** Draw a new group allocation for which the aggregate rises and both conditional rates fall. Identify exactly which code lines would have to change to replace one-sided tolerance with a two-sided equivalence requirement, and what uncertainty estimate you would need to make it an inferential claim.

**Make the next claim precise.** Take [the 40-minute threshold defense](../Research/Threshold.md). Compute what all nine feasible deterministic margins imply jointly and design a test with repeated trials that can distinguish a common ordering from item-specific switches.
