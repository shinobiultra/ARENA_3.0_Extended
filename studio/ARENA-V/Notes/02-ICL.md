# W54 · Can two routes explain the results?

**First assignment.** Use the three visible GPT-2 rows below before revealing the fourth. Keep the published Llama exercise as an independent criticism of inference from accuracy. [Recompute the mixture bounds](../Checks/b11crit.py) · [Window and sample checks](../Checks/windows.py) · [Fourteen published entries](../Checks/icl.py) · [Forty contrasts](../Checks/audit.py)

## W54 · Can a coin toss explain the two 59s?

**Try a fixed mixture.** In [the B11 guide at 773909a](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/README.md), look at the W54 result after `look_it_up` (rendered line 587). Use the two 59% scores and the rule and lookup results below. Make your prediction before revealing the restricted lookup rates.

> Could a fixed blend of rule and lookup give 59% twice?

Use the guide’s 539 and 586–588 under mean ablation. Entries are the author’s percentages. A “same-vocabulary” control restricts random sampling to the four tasks’ word pool. It does not pair identities, frequencies or demonstration sets across conditions. The lookup column in the command uses the broader pool, so take the restricted lookup rates from the prose. The [code at 6057bb2](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/6057bb21b5b58005187dedbc81bd0cab37cd5459/research_track/blocks/B11/w54.py), `solved`, `abilities` and `variants` (2541–2602, 2623–2632), distinguishes those samples.

| Prompt | Intact | Induction five silenced | Function-vector five silenced |
|---|---:|---:|---:|
| Rule, new query | 70 | 64 | 8 |
| Lookup, broad vocabulary | 72 | 16 | 83 |
| Rule, repeated query | 71 | 59 | 59 |

<details><summary>Referee key · a strong rejection with a narrow scope</summary>

**One-line answer.** Add each row’s two ablation percentages. The larger sum available to a fixed blend is 99. The target is 118. These are sums across two interventions, not a count of distinct prompts.

**An adversarial check.** Let $x,y$ denote the two ablation accuracies in percentage points. Suppose any constant fraction of trials takes each route, and every route keeps the endpoint rates measured in isolation. For rule and broad lookup, $75x+48y=5184$. Every fixed blend must stay on that line. The later restricted lookup control scores 75, 15, 82 in column order. Its weighted sum is 5061, so even adding a third choice cannot help.

The target gives 7257. If neither ablation prediction misses by more than $e$, the weighted discrepancy cannot exceed $123e$. Hence $e\ge(7257-5184)/123=691/41$, or **16.85 percentage points**. A blend of 67/123 rule and 56/123 broad lookup gives 42.15 for both to two decimals, attaining this lower bound. The intact discrepancy is smaller. Rounding each endpoint and target to the nearest whole percentage point can reduce this lower bound by at most one point. No paired prompt IDs are needed for this particular calculation.

**How much of the model must give way?** Let a fraction $z$ of the mixture weight behave arbitrarily in all three columns. Even if these cases are perfect in both ablated columns, they can contribute at most 12,300 on the weighted scale. Therefore $z\ge2073/(12300-5184)$, about **29.1%** of mixture weight at the printed rates. This bound is attained by keeping the blend above on the remaining weight and choosing an intact rate of about 71.2% on the unrestricted component. It describes a relaxation of the aggregate model only. It does **not** count switching prompts or identify neurons. If the isolated rates themselves change on combined prompts, this interpretation of z no longer applies.

**Restricted-vocabulary sensitivity.** A fixed mixture retaining each endpoint's success rates would need to choose the rule with probability (59−15)/(64−15) ≈ .90 for the induction ablation, but (82−59)/(82−8) ≈ .31 for the function-vector ablation. One probability cannot do both.

**How wrong must it be?** Moving toward lookup trades 49 points in the second score column for 74 in the third. Consequently 74 times the second score plus 49 times the third is always 5,128 along the line. Both-cue prompts instead give 7,257. At least one ablation must miss by at least 2,129/123 = **17.31 points** on the displayed cells. At rule weight 67/123 both predicted ablation scores equal 41.69 and the intact error is smaller, so the bound is sharp. Even moving every endpoint favorably by half a point for rounding leaves a discrepancy of at least 16.30 points. This is a fixed-panel model check. Sampling and prompt selection remain separate.

**A stronger rival survives.** A prompt-dependent choice made before either ablation suffices. Here are fictitious success counts in the same three columns, with each cell listing a triplet.

| Latent stratum | Size | If using rule | If using lookup | Choice when both are available |
|---|---:|---|---|---|
| A | 110 | 80, 109, 15 | 90, 3, 70 | Rule |
| B | 130 | 88, 45, 4 | 90, 33, 127 | Lookup |

Summing the rule column, lookup column and chosen entries reproduces all nine printed percentages for rule, restricted lookup and repeated rule after rounding. No prompt needs to switch its preferred route after ablation or combine two independent mechanisms. The real endpoint prompts are different, so this is a compatibility example only. Even within the repeated-rule prompts, assuming 240 identical items across ablations, 59% allows 141–142 correct per arm. Between **42 and 142** items could be correct in both.

**A discriminating follow-up.** On new task families hold label vocabulary, query and demonstration order fixed. Cross rule and exact-repeat cues with a conflict arm where the repeated example points to a different answer. Counterbalance which label is that exception. Lock the cue-choice predictor on separate prompts. Estimate the paired shift in rule-versus-repeat logit margin across ablations, with a sham exception on an unrelated key. Keep tasks, cue families and shared demonstration draws intact when estimating uncertainty. A repeatable ablation-dependent choice reversal beyond the locked prediction and sham challenges that predictor. A shift that follows the exception label under remapping weakens the route interpretation. Reject only the fixed mixture from the existing means. Harder queries, answer frequencies and changes in general competence remain plausible.

</details>

## What the actual GPT-2 exercise can settle

[Plan at 773909a, W54](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json) · [Lab at 6057bb2, via #501](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/6057bb21b5b58005187dedbc81bd0cab37cd5459/research_track/blocks/B11/w54.py) · [Independent check](../Checks/windows.py). These are different snapshots.

**Predict.** Two ablations each raise average next-token loss by 0.00607 nats to five decimals. Both hurt or leave intact every position. Can one make the model look better at learning from context, and the other worse?

<details><summary>Derive the largest possible discrepancy under a bounded change</summary>

The GPT-2 lab measures copying on repeated token lists, accuracy after five examples, and the decrease in loss along text. Its lookup condition repeats a demonstrated key but removes a stable rule. In `text_losses` and `drop_along_text` (rendered 2516–2537 and 2355–2364), 512 tokens yield **511** losses. The early window has 20 positions, indices 40–59. The late window has **31**, indices 480–510. The other 460 positions affect the mean cost but carry zero direct weight in the drop.

**Constructed profiles.** Give both ablations 3.1 nats of additional loss per text, at most 0.1 per prediction. Spend A's budget on all 20 early positions and 11 middle ones. Spend B's on the 31 late positions. Repeat the profile across every split. Both have mean cost 3.1/511. A increases the early-minus-late advantage by 0.1. B decreases it by 0.1. The gap of **0.2 nats** is sharp under this cap. Without a per-position cap the same nonnegative budget permits +3.1/20 against −3.1/31, a gap of 0.255. Allowing signed changes without a bound removes even this guarantee.

The scalar cost matches the sum of a vector. The drop is a different weighted sum. Moving an amount $h$ from an early index to a late one preserves the first and changes the second by $-h(1/20+1/31)$. For any nonnegative total $T$ small enough to fit in the 460 positions outside the two windows, and cap $u$, the two extremes are $+\min(u,T/20)$ and $-\min(u,T/31)$. At $T=0$ they coincide. At $T=511u$ there is only one possible profile, so both drop changes are zero.

**What would settle it?** Matching away the timing pattern on the texts used to evaluate it would erase the target by construction. Lock groups on separate cost texts. Report the total timing effect on fresh texts. For specificity, preselect two conditions that differ in useful context while retaining positions, then compare their timing effects against a locked ordinary positional profile. If the contrasts follow that profile within a prespecified equivalence band, retract the task-specific interpretation. A new pattern challenges that rival while leaving other explanations open. Preserve whole text blocks and shared control sets. Do not treat 511 positions as replicates.

</details>

### Three mistakes a reviewer can catch before running a model

| Check in the same pinned lab | What a defensible analysis says |
|---|---|
| `choose`, `cost`, `compare` and `draw` (2815–2820, 2888–2934, 3001–3053, 3469) | Five target heads. The search draws 120 candidates of size **5–16**, shortlists 16 on 32 cost texts and retains eight on 256. The figure label describes 12–16 heads in control groups. The guide (532, 549–551) reports eight such sets, all cheaper than the selected five, with average cost .13 versus .16. The function-vector five cost .12. The choice of five heads and the decision to allow overlap followed exposure to related results. The lab already discusses imperfections of this comparison. A damage match establishes neither a count match nor a layer match. Report overlap and cost residuals. If no jointly matched control exists, keep separate count and cost comparisons and narrow the claim. |
| `choose` and `abilities` (2588–2613, 2897–2905, 2936–2955) | Usability is screened at ≥1/3 on plain-model seed 4 before alternating eligible tasks into selection and test sets. The reported seed-1 prompts are separate. Treat the tested task set as conditional on eligibility. A prompt-level interval cannot certify performance on unseen task categories. |
| `random_pairs`, `variants` and `look_it_up` (2464–2494, 2623–2632, 3218–3255) | The same seed restarts the default generator on every call. With the same task pool, tokenizer and sampling algorithm, the learner's 160 prompts are the **prefix** of the author's 480. The 240-prompt restricted vocabulary variant changes the sampling frame. Equal seeds alone do not pair it. |

**A precise reply to “we replicated it.”** In a toy with identical deterministic scoring on shared IDs, suppose the first 160 yield 120 correct and the full 480 yield 312. The increment is 192/320 = 60%. The displayed 75% versus 65% difference hides a 15-point prefix-versus-remainder gap. The prefix-minus-full difference equals two thirds of the prefix-minus-remainder difference. Under independent Bernoulli rows of a common rate, treating prefix and full as independent **doubles the variance** of their difference. Confirm IDs and equality of the shared predictions before subtracting counts. If the learner wrote a different hook, compare shared outputs first. A discrepancy there can be an implementation effect. Use exact counts, since printed percentages can round. The generator alone does not vouch for a saved artifact.

## Independent study · Which gap shrinks?

[Draft research_track/blocks/B11/weeks.json at 773909ae1, rendered lines 1432–1457](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B11/weeks.json). Do not assume equal ordinary prediction damage in this numerical comparison. Keep G51 as author framing, A50 for its assigned exercise, the rule-free check, three measures and selection split. The course asks for **damage matching**. [Crosbie & Shutova §4.3, p. 5052](https://aclanthology.org/2025.findings-naacl.283.pdf#page=4) match the random group by **layer counts**. That distinction changes the claim the evidence supports.

**Practice question.** “Two equally sized ablations match on layers. At five shots the random and selected groups leave 82.1% and 72.1% correct. At ten they leave 99.3% and 96.2%. Predict which gap shrinks. Could each ablation subtract exactly the same margin at both shot counts?”

<details><summary>Referee key · a fixed intervention fits all six endpoints</summary>

[Table 1, Llama-3-8B WordSeq 1 binary, 1%, p. 5054](https://aclanthology.org/2025.findings-naacl.283.pdf#page=6) also prints 83.1% and 99.4% intact. Absolute excess errors go from 10.0 to 3.1 percentage points. The error-rate ratio goes from 1.56 to 5.43. With generous ±0.05 point printing error on each accuracy, the absolute intervals are [9.9,10.1] and [3.0,3.2], and the ratios lie in [1.552,1.566] and [5.000,5.923] approximately. Printing cannot remove the reversal. Sampling uncertainty is separate. If the decision cost is fixed per mistake, use the absolute excess. If the decision concerns the multiple of errors remaining relative to control, use the ratio. Neither statistic identifies which tokens the heads transmitted.

Now construct 1,000 **hypothetical** signed correct-answer margins at each shot count. In bins −0.5, 0.5, 1.5, 2.5 place respectively (169,10,100,721) at five shots and (6,1,31,962) at ten. An answer is correct above zero. Always subtract one for random and two for selected. Counts become 831→821→721 and 994→993→962 as we move from intact to random to selected. No head changes strength. Moving examples across the decision boundary suffices. The construction matches these six rates only, with no assertion about the study's item count or actual logits.

If the same queries and weights are used within a shot count, the fraction correct under random but wrong under selected is bounded by the positive accuracy difference and the smaller of random accuracy and selected error. Among random-correct items this gives 12.18–33.98% at five and 3.12–3.83% at ten using printed points. Even this conditional loss fraction must decline while the error ratio rises. “Which failures were caused by induction?” still requires a design and head controls.

**Acceptance.** A student who explains the reversal by moving the clean margin distribution gets credit. For the actual investigation, fix queries, answer encoding, intervention type, number and layer profile of heads and match ordinary-text loss on separate material. Compare margin decrements per query across shots on untouched families, keeping alternative demonstrations and control head draws nested or crossed as sampled. A shot-dependent selected-minus-control decrement outside a locked tolerance falsifies the constant-decrement construction. Equal average damage on ordinary text alone cannot remove task-specific difficulty. Do not infer the result for GPT-2 from Llama.

</details>

## Can a reversal tell us what changed?

**Optional W54 referee key.** Stay with the published Llama example, [Crosbie & Shutova, Table 1, Llama-3-8B, WordSeq 1 binary](https://aclanthology.org/2025.findings-naacl.283.pdf#page=6). “Selected” means high prefix-matching score, a behavioral proxy acknowledged in [§4.2, footnote 2](https://aclanthology.org/2025.findings-naacl.283.pdf#page=4). The pattern intervention masks attention links. The whole-head intervention replaces activations with means.

**Predict.** Suppose every query gains exactly three units of signed answer margin with five extra examples. Suppose each intervention subtracts a constant. Can that explain *all ten* entries in the first five accuracy columns? What if the pattern columns must fit too? If the model fails, does that require any individual intervention effect to change with shot count?

| Shots | Intact | Random 1% | Random 3% | Whole 1% | Whole 3% | Pattern 3% | Pattern 1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | 83.1 | 82.1 | 78.8 | 72.1 | 51.6 | 56.9 | 71.8 |
| 10 | 99.4 | 99.3 | 98.3 | 96.2 | 69.4 | 82.2 | 97.3 |

<details><summary>Derive a prediction, break the model, then rescue a weaker rival</summary>

**1 · What the simple model commits to.** Picture a fixed line of runners. More examples shift everyone forward by the same amount. Each intervention puts the finish line at a different fixed distance. Let a row pass when its margin plus bonus exceeds the cost. The bonus is zero at five shots and $b$ at ten. Write $c_1,c_3$ for the whole-head costs. Since 96.2 exceeds 83.1, the 1% line with the bonus is easier than the clean line without it, so $b>c_1$. Since 69.4 falls below 72.1, $c_3-b>c_1$. Hence **$c_3>2c_1$**. Both inequalities survive rounding. The fixed-shift explanation makes a quantitative prediction even though it allows an arbitrary margin distribution.

**2 · It really fits.** Set $b=3$. In table order through Pattern 3%, set costs to 0, 1, 1.5, 2, 6, 3.5. Sort the twelve thresholds, subtracting three from the ten-shot costs. The required pass counts decrease down this ordering. Put each difference in counts halfway between its adjacent thresholds. Place the remaining tails beyond the extremes. This fits the first **twelve** percentages on one synthetic panel.

**3 · Where it fails.** At five shots Pattern 1% trails Whole 1% by 0.3 points. At ten it leads by 1.1 points. A fixed pair of finish lines cannot exchange order, even with arbitrary changes in the margin distribution. Rounding each endpoint by up to 0.05 points preserves both signs. Sampling error could still account for a reversal. This is an incompatibility of the displayed rates with the exact model.

**4 · A sharp rescue.** Assume aligned, equally weighted 512 queries × three example seeds, with final rounding to a tenth and stable row identities across shots. [§5](https://aclanthology.org/2025.findings-naacl.283.pdf#page=5) reports three example seeds and nine runs for random ablations. The paper gives the binary dataset size on p. 5054. Alignment is a hypothetical design condition. For the toy, repeat the same random costs across draws.

At five shots the rounding bins require Whole 1% to have at least 1,107 passes and Pattern 1% at most 1,103. At least four rows favor Whole. At ten, Pattern needs at least 1,494 and Whole at most 1,478. At least sixteen favor Pattern. If each row keeps its own two costs fixed, opposite preferences require disjoint rows. **At least 20 of 1,536 rows must differ in cost between those interventions.** That bound is attainable.

Start with Pattern 1% cost 2 like Whole 1%. On four rows with margin 2.5 set it to 3. On sixteen with margin −1.25 set it to 1.5. Keep these costs fixed at both shot counts. The first four lose only at five and the other sixteen win only at ten. [Reproduce the construction](../Checks/icl.py). All fourteen percentages now fit. No single row changes its intervention penalty. This is an existence proof. It gives no estimate of the real number of affected queries.

**Adjudication.** Evidence of a reversal rules out an exact shared cost here. It cannot establish changing individual contributions. Freeze head identities, hook, answer codes, matched head controls and nested demonstration draws. On the same held-out queries record each arm’s clean-minus-intervened signed answer margin at both shot counts. Equal query-level costs predict zero paired changes even when accuracy reverses. A mean of zero can hide cancellation, so compare absolute paired changes with a predeclared tolerance checked on a no-op replay. Keep the existing format-only condition separate. Resample query families, retaining demonstrations and shared head draws according to the design. A reproducible excess beyond tolerance challenges the fixed row costs. It still leaves the identity of the computation open.

</details>

## All forty contrasts

<details><summary>Open the evidence table after the first prediction</summary>

The four Llama ablation accuracies used in the first external example are from the Llama-3-8B 1% WordSeq 1 binary rows of [Crosbie & Shutova, Findings of NAACL 2025, Table 1, p. 5054](https://aclanthology.org/2025.findings-naacl.283.pdf#page=6). In that table the authors replace head outputs with means and draw random heads with the same layer distribution. These are aggregate scores on a published task. These numbers motivate a referee exercise. They make no numerical prediction about GPT-2.

### A complete check of the pattern

I took every 5- and 10-shot pair in Tables 1 and 4 with a full-head intervention and corresponding random-head comparison. There are five tasks, two models and two head fractions. Leave the 20-shot four-way tasks and pattern-only intervention out. For each number of demonstrations $s$, write $r_s$ for accuracy after random ablation and $i_s$ for accuracy after induction ablation, here as fractions. Compare the changes from 5 to 10 shots in two measures.

$$
D_s=100(r_s-i_s),\qquad L_s=\log\frac{r_s(1-i_s)}{i_s(1-r_s)}.
$$

$L_s$ is the log of a ratio of odds computed from aggregate accuracy. It differs from both the average output logit margin and token loss. In the example $L_s$ increases from .574 to 1.723. It measures multiplicative changes in odds and gives heavy weight to a difference near the ceiling. Since only the sign of the change in each gap is at issue, the two scales need no common numerical unit.

| Published intervention | Absolute gap widens | Log-odds gap widens | Opposite trends |
|---|---:|---:|---:|
| Table 1, mean replacement | 14/20 | 20/20 | 6/20 |
| [Table 4, zero replacement](https://aclanthology.org/2025.findings-naacl.283.pdf#page=24) | 12/20 | 19/20 | 7/20 |

All 13 disagreements occur in the two binary WordSeq tasks. In both tables the other three tasks show widening on both measures across both architectures and both head fractions. All signs survive independent perturbations of each displayed accuracy by ±.05 percentage points. Those intervals capture display rounding only. The rows reuse tasks and heads. Do not treat 40 contrasts as 40 independent replications.

**The exception matters.** For InternLM2-20B, 1%, WordSeq 2 in Table 4, the random versus selected accuracies move from 82.5 versus 74.8 to 96.2 versus 98.9. The difference goes from +7.7 to −2.7 points and the change in the log-odds gap is −1.730. The zero-replacement appendix samples its control from all layers except the last. The main table matches layers. Even where the direction changes, assigning the change to zeroing alone would confound two design choices.

**Arithmetic check.** The opening row of Table 1 prints 67.3, 61.9 and a change of −6.4. The displayed endpoints imply −5.4. Table 4 has 60.9 and a change of −6.4. I used the displayed absolute scores in each table and kept the two protocols separate. Substituting 60.9 in the first row as a sensitivity check leaves the sign pattern unchanged. This mismatch cannot resolve which entry was originally intended.

### Rechecking all 40 contrasts

The following table gives derived changes in the gap, 10 shots minus 5. Each entry gives percentage points followed by the change in log odds. L denotes Llama-3-8B and I denotes InternLM2-20B. Read W1 and W2 as the binary WordSeq tasks.

| Table · model · fraction | Repetition | Recursion | Centre embedding | W1 | W2 |
|---|---:|---:|---:|---:|---:|
| T1 L 1% | +23.2 / +1.285 | +15.5 / +0.973 | +19.3 / +0.864 | -6.9 / +1.150 | -7.5 / +0.927 |
| T1 L 3% | +15.6 / +0.793 | +15.7 / +0.914 | +13.5 / +0.598 | +1.7 / +1.990 | +10.1 / +2.147 |
| T1 I 1% | +9.2 / +0.687 | +11.6 / +0.820 | +12.5 / +0.582 | -5.0 / +0.194 | -7.4 / +0.157 |
| T1 I 3% | +9.6 / +0.610 | +11.8 / +0.764 | +9.1 / +0.410 | -8.9 / +0.384 | -10.3 / +0.728 |
| T4 L 1% | +23.2 / +1.513 | +17.7 / +1.365 | +23.3 / +1.153 | -6.5 / +0.357 | -6.4 / +0.172 |
| T4 L 3% | +19.7 / +1.441 | +18.3 / +1.477 | +18.6 / +0.932 | -7.6 / +1.244 | -1.2 / +1.522 |
| T4 I 1% | +9.7 / +0.751 | +10.3 / +0.789 | +12.0 / +0.569 | -6.2 / +0.036 | -10.4 / -1.730 |
| T4 I 3% | +12.2 / +0.743 | +13.5 / +0.817 | +13.1 / +0.579 | -7.1 / +0.487 | -6.8 / +0.887 |

**Recipe.** For each model read rows in order, pairing the five- and ten-shot rows. Use the random-head and full induction-head columns at the same percentage. Exclude columns for attention-pattern interventions. On the four raw accuracy percentages $r_5,i_5,r_{10},i_{10}$ compute $D_{10}-D_5$ by subtraction and $L_{10}-L_5$ with natural logs. For the rounding check, evaluate all 16 corners obtained by adding or subtracting .05 points to each cell. The extrema occur at corners since each input enters monotonically. This recipe regenerates the table without needing any of the original model outputs.

</details>

### Which conclusions are independent of the scale?

**Predict.** When three named measures agree on a row, must every increasing scale agree? What would certify a comparison for every increasing measure without trying more of them?

<details><summary>Derivation and full count</summary>

Re-extracted the 160 relevant whole-head cells from [Crosbie & Shutova Table 1](https://aclanthology.org/2025.findings-naacl.283.pdf#page=6) and [Table 4](https://aclanthology.org/2025.findings-naacl.283.pdf#page=24) directly from page text. They matched the earlier independent transcription. Same 40 contrasts, excluding pattern-only and four-choice rows. These tables are related variants, not 40 independent replications. [Section 4.3](https://aclanthology.org/2025.findings-naacl.283.pdf#page=4) matches random controls by layer.

Write a,b for random and selected accuracy at five demonstrations and c,d at ten. After applying one strictly increasing g to all accuracies, the change in the random-minus-selected gap is **g(c)+g(b)−g(a)−g(d)**. Imagine paying one coin whenever an accuracy crosses a chosen threshold. If the two values on the positive side, sorted, are at least the two on the negative side rank for rank, at least one strictly, the change must be positive. Reverse the dominance and it must be negative. When the ranks cross, a large upward step between the lower two or between the upper two favors opposite sides. Add a small positive linear slope to remove ties. This also handles a selected group that beats its random control. Identical sorted pairs would force zero.

| Change on points | Change on log odds and log error ratio | Any strictly increasing scale | Count |
|---|---|---|---:|
| Larger | Larger | Always larger | 4 |
| Larger | Larger | Either | 22 |
| Smaller | Larger | Either | 13 |
| Smaller | Smaller | Always smaller | 1 |

The four are Llama 1% repetition and centre embedding in both tables. The last is Table 4 InternLM2 1% WordSeq 2, where the ten-shot selected accuracy 98.9 exceeds its control 96.2. In fact **two common scales suffice** to separate all 35 ambiguous rows simultaneously. In twentieths of a percentage point take g(x)=2^x and h(x)=−2^(2000−x). The upper and lower extreme respectively dominate the sums whenever the ranks cross here. Integer arithmetic avoids overflow. Both are extreme diagnostics, poor default scientific outcomes. The count survives all 16 corners of the ±0.05-point rounding boxes and both previously discussed one-point repairs singly or jointly. For each increasing transform the difference is monotone in each endpoint, so opposite corners bound the whole box. Ordinal dominance follows by the same endpoint test. None of this controls sampling error.

**How extreme must the scale be?** For the Llama example, the two nonoverlapping accuracy intervals have widths 10 and 3.1 points. A differentiable utility with positive slope between m and M must preserve the shrinkage if M/m < 10/3.1 ≈ 3.226. Equality permits a tie. Above that bound one can make the slope high on the upper interval and low on the lower. A simpler exact calculation uses g(x)=x+t max(0,x−90) in percentage points. The change is −6.9 + 3.1t, so t=2 still shrinks and t=3 reverses it. State the decision cost before seeing the intervention. A mere change from fractions to percentages cannot do this.

</details>

### Which paper to bring into the room

[Olsson et al., 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) supply the original claim. Pair one panel from [Yin & Steinhardt, ICML 2025, Fig. 4](https://arxiv.org/pdf/2502.14010#page=7) with the table above. The middle panel protects heads with high function-vector scores while selecting induction heads. The authors report much less few-shot accuracy damage in larger models after that exclusion. The bottom panel measures token-loss difference. [Appendix Figs. 8–9](https://arxiv.org/pdf/2502.14010#page=12) include GPT-2, so the learner can check the scale relevant to the exercise. Neither study alone establishes what happens on the other study's tasks.

**Testable rival.** The heads selected for copying could overlap those carrying task information. A change at the accuracy ceiling could also obscure fixed damage. Use the same candidate pool, layer constraints, numbers of heads, replacement rule and unrelated-text damage budget. Rank heads on separate data. Cross excluding high function-vector heads with protecting a random matched group of the same size. Evaluate nested demonstrations of each held-out task, retaining the existing rule-free prompt and loss measurements. Report raw paired correctness transitions, fixed-code token margins and prespecified absolute and relative summaries separately. Resample whole task families with related templates and demonstrations together. Repeat selection when estimating the procedure. If excluding the high-scoring heads specifically removes the excess few-shot damage while a copying-specific endpoint survives, elevate the overlap account. If both exclusions behave alike, with raw margin damage stable and only aggregate scales disagreeing, give ceiling effects priority. No claim about training dynamics follows from these inference-time interventions alone.

## A second discrepancy and a rival control

The [Bajaj et al. abstract](https://arxiv.org/abs/2604.01094) motivates a separate endpoint, ordered retrieval. Its test is different from the few-shot accuracy experiment.

**Second discrepancy.** I re-extracted the 40 eligible model-by-task-by-shot rows from the [two published pages](https://aclanthology.org/2025.findings-naacl.283.pdf#page=24) and checked the printed tables visually. All 280 absolute cells in those rows matched the initial transcription. Besides Table 1's −6.4 discrepancy, Table 4's Llama WordSeq 1, binary, five shots, random 3% column shows 81.0, annotated −3.1 against 83.1. The endpoints give −2.1. The two discrepancies are each a full point. Substituting 80.0 for 81.0 moves this row's change from −7.6 to −6.6 points while the log-odds change stays positive at +1.307. The 13 disagreements survive either or both speculative repairs and using the log error ratio rather than log odds. The [authors' code overview](https://github.com/JoyC177/Induction_Heads_ICL) identifies the samplers, `_model_call_mean_abl` and demonstration commands. I found no authoritative correction resolving which absolute scores to use. Preserve both printed entries and the sensitivity check. The linked Python regenerates all comparisons.

**A useful independent rival to simple ablation stories.** [Bajaj et al., v1, Fig. 2 and Tables A1–A2](https://arxiv.org/pdf/2604.01094v1#page=13) evaluate probability at lag +1 in a 501-token sequence whose last token repeats the token at index 250. At 100 heads removed, compare the following base-model probabilities. The zero-removal baseline is from A2.

| Base model | Intact | Induction removed | Random removed | Random minus selected |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | .00103 | .00092 | .00934 | .00842 |
| Mistral 7B v0.1 | .00060 | .00012 | .00085 | .00073 |
| Qwen2.5 7B | .00169 | .00034 | .00274 | .00240 |
| Gemma 2 9B | .07125 | .00206 | .00478 | .00272 |

**Predict before reading the decomposition.** Is the large Llama contrast evidence that removing the selected heads makes a large original signal disappear?

<details><summary>The reference arm matters</summary>

For Llama, .00842 = (.00934 − .00103) + (.00103 − .00092). About **98.7%** of the contrast is the random arm rising above intact. For Gemma the selected arm loses .06919 but the random arm also loses .06647. Most of the drop is shared. Keep all three arms visible. A small selected-minus-random gap and a small total effect are different claims. Confirm that the baseline used identical prompts and implementation before interpreting the decomposition causally. These are aggregate preprint results on ordered retrieval, with no estimate for the GPT-2 exercise.

</details>

For an optional replication, keep the same cue sequences across arms, select controls on disjoint texts with comparable damage, match layer distribution and head count, repeat random draws, and compare lag +1 against adjacent lags separately. Keep the full lag profile and report paired differences across independent lists. A lift spread across all positions would favor a general shift in output mass over a specific continuation effect. A selective drop relative to both intact and matched controls with stable adjacent lags is stronger evidence of retrieval. The three course measures should retain their own names and scales.

## W54 · Which cross-modal advantage survives deleting a task?

**Compare G51 with the A50 transfer and all three ICL measures.** Check this claim against [research_track/guides/comparisons.md, W54 A50](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/guides/comparisons.md), [draft diff, rows 439–445](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files). Use this only to audit a broad assertion about a modality-independent operation. A feature responding across renderings and a donor vector causing a new response are different measurements.

**Predict.** On image queries, text-example patching scores .51 against .43 for image prompting and .31 for image patching. Does it beat both after holding out the task with its largest advantage?

<details><summary>One comparison reverses, the other survives all six deletions</summary>

[Luo, Darrell & Bar, ICML 2025, PMLR 267](https://proceedings.mlr.press/v267/luo25c.html), [paper, §§3.1–4.1, Table 2](https://openreview.net/pdf/a0e17d3c8b0fa61e74339480c047f21a48830ad9.pdf#page=4), [Table 12](https://openreview.net/pdf/a0e17d3c8b0fa61e74339480c047f21a48830ad9.pdf#page=15). Idefics2, five examples, validation-selected layer, 30 validation and 100 test queries per task with aligned splits, first generated token exact match averaged over three seeds. The patch replaces the delimiter representation. Use **displayed task cells**, in percentage points.

| Task | Text patch → image | Image prompt → image | Image patch → image | Gain over prompt | Gain over patch |
|---|---:|---:|---:|---:|---:|
| Country–capital | 61 | 71 | 58 | −10 | 3 |
| Country–currency | 40 | 57 | 32 | −17 | 8 |
| Animal–Latin | 48 | 43 | 40 | 5 | 8 |
| Animal–young | 62 | 12 | 3 | 50 | 59 |
| Food–color | 53 | 41 | 39 | 12 | 14 |
| Food–flavor | 39 | 35 | 17 | 4 | 22 |

Gains sum to 44 and 114. Removing Animal–young yields −6/5 = **−1.2** over prompting and 55/5 = **+11.0** over patching. Even allowing ±0.5 points per displayed cell, the first is at most −0.2 and the second at least +10 under ordinary rounding and equal task weights. Across all six single deletions, ranges are [−1.2,+12.2] and [+11,+22.2] before rounding uncertainty. Reported overall averages can use unrounded cells. This diagnostic intentionally selects an influential task. It does not justify deleting it from the benchmark or estimate a sampling interval.

Table 12 permits a second check holding intervention type fixed. In task order the sum of the two cross-modal cells minus the sum of the two same-modality cells is −13, −10, −8, +9, −9, +8 points. For Animal–young, text specifications yield 62 and 54 on image and text queries, image specifications 3 and 4. A text donor may simply identify the requested mapping better. A positive 9-point interaction coexists with weak visual specifications on **both** query modalities. The paper itself discusses ambiguity of visual examples in Appendix A.7.

</details>

**Matched research alternative.** Use two benign rules with identical label counts and answer vocabulary, for example report the color of the left versus right tile. Give unambiguous demonstrations balanced over objects, intervention sites, delimiter position and support count in both renderings. Preselect the layer on disjoint scene families with one selection rule. Cross both donor modalities with both query modalities, holding content IDs and support draws fixed. Include a wrong-rule patch with the very same labels, a sham and a prompt with the same examples. On disagreement trials test whether the signed answer margin follows the donor **rule** after remapping color labels. A content-independent answer bias predicts cancellation under balanced remapping. Require a working within-modality control before interpreting a cross-modal failure. Also score full labels to exclude a shared first token. Resample scene and demonstration families, show task-specific and leave-one-task-out contrasts. Even perfect behavior permits separate modality-specific decoders reading a shared rule bit. Reject a claim of identical internal implementation based solely on transfer. No new required study.

## Recalculation

These checks passed locally. The 40 tuples encode the selected and matched control columns of Tables 1 and 4 in the NAACL paper linked above. Compare with the signed changes in the contrast table. The four combinations of the two possible one-point repairs each pass all 16 rounding corners per contrast. This verifies printed arithmetic and synthetic examples only.

[Local calculation · focus.py](../Checks/focus.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
