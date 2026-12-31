# W48 · Which observer and which answer changed?

[Gain and rounding checks](../Checks/witness.py) · [Order checks](../Checks/vision.py) · [Width](../Checks/widths.py) · [Review](../Checks/review.py)

## W48 · The other baseline changes the answer

**Read the table.** [B10 README at the reviewed #443 revision, rendered 372–380, 407–431](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/29ea64b592d91983da1d486f1e0e6ee06ba6b074/research_track/blocks/B10/README.md) contains the ownership table. Predict the result for both shown and told records before the reveal. Check the two English **shown** rows at rendered line 419, the measured interval and the picture control. What would reversing the speakers’ names rule out?

> Could one multiplier fit both shown rows? What about one per scene?

| History owner | Correct history | Incorrect history |
|---|---:|---:|
| Current speaker | 10.5 | 7.0 |
| Other speaker | 10.2 | 7.0 |

Entries are reported mean report effects in nats. A constructed 9.6 in the second row would reproduce the two drops under a common two-thirds gain, but would also predict 6.4 in its last cell. Retire that shortcut. It fits two differences while missing two observed levels.

<details><summary>Referee key · an exact impossibility and a surviving explanation</summary>

**One multiplier fails on these means.** The retained fractions are 7/10.5 and 7/10.2. Even allowing ±0.05 for printing, the largest first fraction, 7.05/10.45 ≈ .67464, is below the smallest second fraction, 6.95/10.25 ≈ .67805. This rules out exact proportionality on this printed panel. It supplies no population significance test. The [reported additive interaction](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443), +0.3 nats with interval [−0.1, 0.6], addresses a different question.

**How fragile is that rejection on four means alone?** Equate the two extreme ratios with a common error allowance $e$. The gap between their cross-products is $(10.5-e)(7-e)-(10.2+e)(7+e)=2.1-34.7e$. At $e=21/347$ nats the ranges touch. In the worst direction, another .01052 nat per mean beyond display rounding could suffice for the four levels alone. The interaction can impose an additional constraint, as shown below. Do not equate this allowance with estimated replay error. The [masked-padding study](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/341585079a082a4f18383ca634cf63bef27bb80a) excludes these shown histories.

**One multiplier *per scene* survives.** A generic loss of reliability can hit some scenes harder. If the two history owners have different initial strengths across scenes, they implicitly weight those gains differently. Give the following two fictional scene types equal weight. Multiply each starting effect by the row's single gain.

| Type | Gain | Own start | Other start | Picture start for own history |
|---|---:|---:|---:|---:|
| A | .4 | 9.8 | 8.72 | 4.548 |
| B | .9 | 11.2 | 11.68 | 8.112 |

Both wrong-history means equal 7.0. Picture strength goes from 6.33 to 4.56, displaying 6.3 to 4.6 with 72% retained. Own report strength retains 67%. The difference rounds to −5 points, agreeing with the same README at 401–403 and 424–428. Dividing the two *rounded* picture means instead would give 73%. This construction matches selected summaries only. It does not reconstruct the individual scenes, uncertainty intervals, silent control, told condition or multilingual results.

**A discriminating check.** Within each held-out scene let $a$ be the two starting report effects and $b$ the two effects after wrong histories. A common gain requires $a_1 b_2-a_2 b_1=0$. Applied to the two synthetic scenes separately this is zero twice. Applied after pooling it is 2.1 nats squared. Preserve ownership labels in the join. Where the starting vector vanishes require both outputs to vanish too. Else check that the fitted factor $(a\cdot b)/(a\cdot a)$ is in the predeclared range. A sign reversal or amplification would defeat a shrinkage-only model. A zero determinant alone cannot identify a causal process.

For an out-of-sample test estimate each scene's gain from independent non-target contrasts, such as a picture contrast under unrelated labels, with the rule and weak-signal cutoff fixed on development scenes. Predict both held-out report effects. Compare signed residuals paired by owner, cross the speaker names, hold scene, current report, record, order, width and history construction fixed, and repeat with the labels exchanged. A reproducible excess beyond the error tolerance that tracks ownership across renamings challenges generic scene gain. If it follows the speaker digit, withdraw the relational claim. Keep the 24 source scenes as clusters with all their variants and preserve any shared batch structure. Limit generalization to the tested templates.

</details>

**Scoring evidence recovered.** [Donor.answer_logits, rendered 541–565](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/29ea64b592d91983da1d486f1e0e6ee06ba6b074/research_track/blocks/B10/donor.py) normalizes the entire next-token vocabulary in float32 **before** selecting columns. Candidate mass is available in principle at this revision. [Exercise contracts, rendered 959–989](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/29ea64b592d91983da1d486f1e0e6ee06ba6b074/research_track/blocks/B10/exercises.py) specify the average signed log odds with order supplied by each row and equal weighting of the four object-by-claim cells. The learner file contains stubs. The later study helper's exact reduction order, version parity, and four values for each replay pair still require inspection. A bound of $8\epsilon$ on the interaction uses eight effects already averaged over image state or sixteen raw cell means with coefficients of magnitude 1/2.

[Recompute the gain test and rounding boundary](../Checks/witness.py)

### What would the scene-level explanation cost?

**Follow-up.** Could the current speaker start at least as strong in *every* scene? The answer depends on whether the printed interaction carries information beyond the four rounded means.

<details><summary>Derive a bound, break it with rounding, then recover part of it</summary>

Let $d$ be own minus other at the start of a scene. Assume one gain $g$ shared by both owners in that scene, with $.4\le g\le .9$. These limits are illustrative. Let $D=E[d]$, $Y=E[gd]$, and $N=E[\max(-d,0)]$. The positive part of $d$ averages $D+N$. To make the final difference small, give that positive part the smallest possible gain, and negative differences the largest. Thus

$$
Y\ge .4(D+N)-.9N,\qquad N\ge\max(0,(.4D-Y)/.5).
$$

Reading the printed numbers as exact gives $D=.3$ and $Y=0$. Hence $N\ge .24$ nat. The two scene types in the key attain equality because their differences are +1.08 and −.48.

**Four cells alone.** Before rounding, the starts could instead average 10.451 and 10.249, and finish at 7.049 and 6.951. For equal types with gains .4 and .9, take start pairs (9.4276, 9.0924) and (11.4744, 11.4056). Both initial differences are positive. All four means round correctly. This example fails the separately reported interaction if it was computed from full precision.

**One critical provenance question.** Was the published 0.3 rounded independently from unrounded data? If yes, $D-Y\ge .25$ and $Y\le .10$, so $N\ge(.4\times .25-.6\times .10)/.5=.08$ nat. This lower limit can be approached. Start at (10.501, 10.151) on average. End at (7.049, 6.951) with equally weighted start pairs (9.6076, 8.7396) and (11.3944, 11.5624). Then $N=.084$ and the interaction is .252. Move the final means toward 7.05 and 6.95 from inside the rounding bins, solving the same two linear equations for each starting pair. If 0.3 was obtained by subtracting rounded entries it adds no constraint. The conclusion is about panel means under those assumed gain limits, unrelated to whether a population interval covers zero.

</details>

## Which measurements supersede which?

The [B10 merge file list](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/a3c2806fd00e1c052f63c70ccbdeee1d6f42659a) fixes the paths. The results below are author reports in [#443, results, checks and post-merge comment](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443) and [#423, comments 17–22 and subsequent handoff](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/423). The latter includes obsolete stages.

| Week | Already addressed | Interpretation still at risk |
|---|---|---|
| W46 | On 87 photos, equal-area outline advantage reported as 14 points, interval 5–23. A black outline retains information. | Equal pixel count does not equalize which surrounding texture disappears. The 37% and 22% headline rates should not replace the matched contrast. |
| W47 | The equal-area comparison uses 48 eligible photos of 50 and reports +6.3 points, interval 3.5–9.1. The later GPU comment confirms the equally central background contrast at +9.8 points, interval 4.3–15.4. | These are two different controls. Do not subtract their estimates to infer a pure outline contribution. |
| W48 | Balanced positions, hard absences in shown histories, equal areas and speaker exchange are already in the study. The English own-minus-other interaction after four examples was 0.3 nats with interval −0.1 to 0.6. | The synthetic comparison above tests the scale of the effect. Neither zero nor equivalence has been established. Language rankings would require reviewed translations. |
| W49 | For the width-16 refit, the reported neck error is 1,609/24,576 ≈ 6.55%. It beats the readout refit by 2.87 points, but moves 1,024 scalars versus 136. | A repair with about 7.53 times the parameter budget cannot localize damage. Use a held-out-world comparison of matched trainable dimensions and update budgets before making that inference. |
| W50 | The one-ink control removed an actual hue leak. Full rerun error remained 86.3°, 2.8° below hue changes, interval 0.4–5.3. | Retire the leak as a sufficient explanation. Keep the separate question about augmentation range. The report's shape gap varied across runs. |

**Correction to the earlier chronology.** The December 25 note about an older sixteen-round history was superseded. [#443, W48 sixteen rounds and commit be4df73](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443) reports remeasurement after balancing. The wrong and half-right histories retain 66% and 78% of the report effect. Of a 5.1-nat right-versus-wrong contrast, 0.4 nats depended on ownership, interval 0.0–0.8. [#505, evidence](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505) later reports 18/18 longer-history comparisons matching and 16/51 four-round comparisons differing at displayed precision. Thus the published rerun exists, while exact lineage between the two sets of replay rows still needs IDs. Do not treat the original four-round measurements as precision-stable.

**Width audit.** The [#503 integration diff](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/1530242658682f1c7a318fa5755021d4a78e4e9c) lists `research_track/blocks/B10/w48_padding.py` and `test_w48_padding.py`. The [follow-up measurement](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/503) reports 90 original batches and 190 widened batches. The initial diff lacked the implementation. The later commit view below recovered the scoring path, while the paired raw logs remain unavailable. The 1,080 matched English comparisons divided by 24 scenes give 45 on average *if* all 24 contribute. This cannot establish 45 unique prompts per scene. Group by scene, template, history, speaker, target and option order before matching widths. Reject a many-to-many join or a width-induced position-ID change before calling it a pure width contrast. Report repeats separately. Keep the [#450 CPU notebooks](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/450/files) separate from the GPU study.

## 1 · W48 correction to our opening analysis

**Use the four scores.** The preliminary one-order mass decomposition is mathematically valid for a single distribution. Its proposed application to the 324 pairs with unchanged margin was incomplete. A pair contains *two different prompts* with opposite assignments of A and B. Four stored log probabilities can move without changing the order-averaged margin, even when neither order gets a common shift. In particular, the second order can change its answer. This is the most useful new finding for the B10 editor.

**Evidence that changed the decision.** The [direct commit 341585079, reached from #503](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/341585079a082a4f18383ca634cf63bef27bb80a) renders the actual files, including the lines below. The ordinary PR file view stopped earlier. Use the commit diff as the source if the blob links fail.

| Inspected location | Consequence |
|---|---|
| [research_track/blocks/B10/w48_padding.py, lines 8–14 and 25–26](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/w48_padding.py#L8-L26) | Five records without earlier pictures. The filter excludes names beginning with shown. Twelve pairs per batch, each with yes=A then yes=B. |
| [Lines 29–54](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/w48_padding.py#L29-L54) | Width measured after image-token expansion. Adds masked padding to the left of input IDs, attention mask and multimodal token types. Requires 24 conversations, finite float32 values, then reshapes to pair × order × answer. |
| [Lines 57–108](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/w48_padding.py#L57-L108) | Mixed and English baselines are reconstructed per record. Same companions and slots on the English replay, alternating call order by batch. Counts a target only at its assigned mixed width. Baseline correspondence relies on stable filtering order. No evidence of a many-to-many database join. |
| [Lines 111–146](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/w48_padding.py#L111-L146) | Calls the study's letter_free_margin with alternating booleans. Any exact change in the four values counts once. One margin per pair, positive iff strictly above zero. Ties therefore go to the nonpositive side. |
| [Lines 173–198](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/w48_padding.py#L173-L198) and [#443 files, donor.py, REPO and REVISION](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443/files) | Constructs 24 worlds, en/cs/ja, then selects English. GPU branch requires BF16, SDPA and single-token A/B IDs 32/33. Inspected donor pin Qwen/Qwen3-VL-2B-Instruct at 89644892e4d85e24eaac8bacfd4f463576704203. |
| [test_w48_padding.py, lines 87–104](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/test_w48_padding.py#L87-L104) | Already tests precision-dependent ties, a shift to all four entries, direction of switches and repeat drift. Retire suggestions to add these as new controls. |

The earlier donor implementation normalizes across the vocabulary. Verify the same function at the padding revision and the exact reduction in the imported letter_free_margin before attributing changes in the 324 pairs. Keep the course helper for published counts. Test the diagnostic contrast below for parity first.

**What survives.** The [README diff, lines 511–518](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/341585079a082a4f18383ca634cf63bef27bb80a) and [#503, post-merge measurement beginning “The published W48 control”](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/503) report 1,074 pairs with some changed entry, 750 changed letter-free margins, 12 changed decisions, and zero differences from the targeted mixed scores after widening. The code makes the nested partition reasonable for a deterministic finite-valued helper. Keep 6 / 324 / 738 / 12. Relabel the six as all four entries unchanged. The labels “common normalizer shift” and “unchanged conditional odds” are unjustified for the 324. The 190 widened batches × 12 pairs give 2,280 appearances, exactly 1,080 assigned and 1,200 extra. The 19 additional switches at other widths refer to extra appearances. Do not treat them as independent new cases or add them to the 12. The script retains only assigned slots for its main comparison. The companion count comes from the author account.

### One question in the optional replay

**Optional author audit of the earlier replay.** [research_track/blocks/B10/README.md, W48, optional masked-padding discussion around lines 511–518](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/README.md#L511-L518), beside w48_padding.py. The two-order diagnostic supersedes the earlier one-order recap. Keep it outside the learner queue. The ownership question is the only proposed W48 swap. Protect the option-order task, X21 recalls and replay stop condition.

**Predict first.** The same-width repeat matches exactly. Widening changes the A-minus-B log odds from (+2, −2) to (+5, +1), with yes mapped first to A and then to B. The score is half the first difference minus half the second. Did a choice change? Could a shift affecting both letters equally in each prompt explain it?

<details><summary>Answer and sharper diagnostic</summary>

Yes, the second prompt now favors A, meaning no. The score stays at 2. Equal shifts cancel within each difference and cannot do this. If the same-width repeat had moved, we could not cleanly assign the change to width from that pair alone.

Let x and y be the two A-minus-B log odds. The semantic contrast m=(x−y)/2 and letter preference b=(x+y)/2 invert to x=m+b, y=b−m. Here b moves from 0 to 3. Away from ties, both orders favor yes exactly when m>|b|. One valid set of log probabilities is (−2,−4) and (−4,−2) before, (−2,−7) and (−2,−3) after. Each row leaves room for other tokens. The mean yes probability conditional on A or B under a uniformly randomized order falls from .8808 to .6311. Taking the sigmoid of the mean semantic contrast instead gives .8808 both times. Mixing probabilities and averaging log odds answer different questions.

If true full-vocabulary log probabilities survive, add each order's log total candidate mass z₁ and z₂. The four coordinates (m,b,z₁,z₂) recover all four scores by the preliminary inverse formula per order. If normalized only over candidates, omit z. This separates three possibilities in the 324 cases. A letter shift, an order-specific mass shift, or an arithmetic tie can each hide inside the same aggregate. They can co-occur. No one of them is established by the totals.

</details>

**Matched test and falsifier.** Pair by world, prompt content, record, truth, report, language and answer code, retaining both orders and original slots. Validate the filtering correspondence on unpadded IDs, image ordering and image grids. Keep position IDs on unmasked tokens fixed or document their movement. Compare first vs repeat, repeat vs widened, widened vs mixed. Preserve the original precision and strict threshold for the published endpoint. Separately compute the two order-specific differences from the stored four values in higher precision. A systematic b change with unchanged m defeats the pure common-shift rival. If both order differences agree within a tolerance locked from repeats and the rounding envelope, abandon a letter-bias explanation for those rows. Without direct logits, changes before versus after normalization remain unresolved. The b coordinate describes order dependence, not its neural cause.

Cluster both orders, all records and languages by scene. Also retain batch IDs. A fixed batch layout warrants a descriptive count. To generalize across layouts, block or randomize entire batch assignments in a separate evaluation. Neither 1,080 independent worlds nor 190 independent replications were observed. Accept the short response only if it identifies the changed second choice and preserves the repeat check. No real-pair forecast of how many of the 324 switch an individual order is defensible from the aggregates.

**Numerical trap already caught upstream.** For the test fixture whose first log probability is the float32 successor of −.75 toward zero, both orders subtract −2.75. Subtracting in float32 rounds the first difference to 2, producing a tie. Promoting the stored entries before subtraction yields a half-difference of 2⁻²⁵, strictly positive. Locally confirmed. A higher-precision analysis can explain disagreement but can silently change the original endpoint.

**External checks, limited to abstracts.** [Zhao et al., CoRun, 14 August 2026](https://arxiv.org/abs/2608.14376) distinguish dynamic shape changes from changing position inside a fixed execution shape. Their isolated prefill and fixed-shape decode illustrate why padding can both change a result when width changes and stabilize it when width is standardized. [Vosti, abstract and specification](https://arxiv.org/abs/2609.38981) targets equality of logits at matching output positions across executions under fixed configuration. This is stronger than matching two candidate probabilities and far stronger than matching their argmax. Neither preprint identifies which kernel, position convention or reduction order caused W48's changes.

## 2 · Can the width result certify the four-round intervals?

**No. The row sets answer different questions.** The source filter excludes shown histories. The [#443 results table](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443) gives an English ownership contrast of 0.3 nats [−0.1, 0.6] and Japanese 0.6 [0.3, 0.9] for four shown rounds. [#505 evidence](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505) gives 16/51 four-round displayed disagreements without the associated cell IDs here. Neither the 12 switches nor the 16 discrepancies tell us which bounds moved. Even zero decision switches would give no useful numerical upper bound on margin drift. Preserve both as historical author estimates. Do not label their signs replay-verified.

**A sufficient check using saved data alone.** Let each world supply the eight means indexed by history owner, right/wrong record and current positive/negative report, averaging over a fixed image panel. For a difference of report contrasts across record quality and then ownership the signed coefficients are (+,−,−,+,−,+,+,−), up to global orientation. Bound every one of these means' replay differences by ε. The per-world effect then moves by at most 8ε. Equality is possible if changes follow the coefficient signs. A shared shift cancels. Use the exact weights if the implementation instead rescales or pools cells differently.

With exactly the same world rows, weights and bootstrap indices, every bootstrap average moves by at most this bound. Sorting preserves a uniform bound, so interpolated percentile endpoints obey it too. [Inspected #443 files, common.py paired_interval](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443/files) draws whole groups with default 4,000 draws and seed 0, divides the resampled totals by the sum of group counts, and takes .025 and .975 quantiles. Unequal group sizes weight observations, not groups equally. Verify which call, grouping and statistic the W48 table used. This proof does not cover ratios, changed eligibility, changed prompts, or resampling unrelated panels.

| Desired conclusion, assuming nearest-tenth display | Conservative distance after allowing .05 rounding | Sufficient maximum per-cell change |
|---|---:|---:|
| English interval still straddles zero | .05 nat at lower end | strictly below .00625 nat |
| Japanese interval remains above zero | .25 nat at lower end | strictly below .03125 nat |

These are sufficient tolerances, not estimated drifts. If the raw per-world interaction is available, directly bound its change instead of multiplying by eight. Better still, pair and recompute both intervals on identical draws. A single uniform bound failing does not imply the conclusion reverses. A changed panel requires a new comparison. The local stress test below attains the bound on both endpoints. Preserve this as author verification, with no learner workload.

- **[B10 README, W48 optional replay, lines 511–518](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/341585079a082a4f18383ca634cf63bef27bb80a/research_track/blocks/B10/README.md#L511-L518).** Preserve the two-order diagnostic in place of the preliminary one-order interpretation. [#503, final joined check](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/503) reports 1,074 pairs with at least one changed entry, 750 changed margins and 12 decisions. [#505 evidence](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505) gives 925/1,080 twice. The reconstructed 919/6/6/149 table is about correctness. **Predict whether yes became more common.** All twelve flips could point to yes, with six yes truths and six no truths. Reversing the construction sends all twelve to no. Net yes movement ranges from −12 to +12 in steps of two from those aggregates alone. Equal accuracy constrains neither direction nor group parity. Check truth by direction with identical IDs, answer coding and ties, grouping by scene and retaining batch membership. Reject a directional claim from accuracy totals. Neither the 19 extra appearances nor the four-round study belongs in this table. No new test request where the repository already checks direction.

## Single-order identity · limited use

A valid derivation for one distribution cannot classify 324 two-order pairs. The old displacement is withdrawn. Conditional on the nested change indicators, 6, 324, 738 and 12 pairs fall into no change, entry-only change, margin without decision change, and decision change, respectively.

**Prediction.** If the two candidate log probabilities both change but their difference stays fixed, can a forced-choice score move? Can the probability of generating a valid answer move?

Only 1.6% of changed margins crossed the boundary. The accuracy transition table is 919 right twice, six lost, six gained, 149 wrong twice. Verify membership directly before attributing the middle bins to one mechanism. Separate tolerances, rounding in the subtraction, or scoring multiple output strings could violate the nested assumption. The measurements are reported by the repository. I reconstructed the arithmetic without executing a GPU job.

For mutually exclusive next-token events A and B let $m=\log p_A-\log p_B$ and $z=\log(p_A+p_B)$. Then

$$
\log p_A=z+\log\sigma(m),\qquad \log p_B=z+\log\sigma(-m).
$$

The margin gives a choice conditional on one of the two answers. The mass tells how often sampling from the unrestricted distribution would produce either of them. A shared shift cannot change the conditional decision, yet it moves the code length of an observed token. For correct A, the extra bits are
$-\Delta z/\log 2-\Delta\log\sigma(m)/\log 2$.

**Worked answer.** A and B initially have mass .30 and .10. After a format change they have .15 and .05. A wins with conditional probability .75 in both cases. The probability of either valid answer halves from .40 to .20. Encoding observed A costs exactly one extra bit. In a separate case, let the probabilities move from (.201,.199) to (.199,.201). The decision flips with the same valid-answer mass, at a cost of only $\log_2(.201/.199)\approx .0144$ extra bits on A. The larger decision change cost fewer bits. Neither example estimates the magnitude of the real width effect.

**Discriminating check.** In the existing optional padding comparison, preserve the paired log probabilities. Before turning them into a binary distribution, verify the candidate token IDs and raw normalization convention. If only two renormalized numbers survive then $z$ is unavailable, so stop the mass analysis. If the strings share token prefixes or multiple spellings count, define a disjoint event set first. Compute the two components at higher precision on each matched pair and confirm their sum recovers the original change in score. Compare direct margins against differences after subtracting the full-vocabulary normalizer. A common shift of exactly the two candidate log probabilities predicts unchanged conditional odds. A large paired conditional loss change rejects that narrow explanation. A change in the rest of the vocabulary could shift both candidates even with unchanged candidate logits. Avoid attributing it to a semantic change without independent logits.

**Outstanding leads.** Confirm later donor parity and the exact reduction in study.letter_free_margin, replay identifiers and the 51-row discrepancy table. Check W47's final per-photo mask audit, W50's exact hue error and rotation sampling, direct OpenReview comments and the v6 scoring code. The W49 projection and hue tests remain hypotheses about relevance to those experiments. No GPU or benchmark reproduction is claimed.

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
