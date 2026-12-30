# Preference updates, name swaps and a hidden shortcut

The upstream material is under review. All transfers into Extended are reserves. Keep the name-permutation cases conditional until the actual helper is accessible.

The [former upstream URL](https://github.com/callummcdougall/ARENA_3.0) points to [ARENA-education/ARENA_materials](https://github.com/ARENA-education/ARENA_materials). Keep this repository's numbering distinct from the extension. These are two newly opened pull requests I could verify on the [public index](https://github.com/ARENA-education/ARENA_materials/pulls). They do not constitute a complete commit history.

| Item | What to bring across | What to leave out |
|---|---|---|
| [Draft #1322](https://github.com/ARENA-education/ARENA_materials/pull/1322) on supervised fine-tuning, DPO and RL | The one-token comparison shows the entire distribution. Adapt one short question about how the gradient moves preference odds. | The entire 30–40 minute block would add a model download and repeat earlier work. Its prerequisite chain is #1315 → #1321 → #1322. The [last commit](https://github.com/ARENA-education/ARENA_materials/commit/751300ca1204e20f96c24d926b970857dba0f500) isolates the new part. |
| [Open #1323](https://github.com/ARENA-education/ARENA_materials/pull/1323) on type checking changes | Display only new diagnostics after the same generated surfaces have been checked before and after a proposed merge. Include a separate column for semantic checks. | Type checking cannot certify the shape of the data, numerical meaning or whether answers leak into prompts. No request here to install workflows or post comments. |

## X9 · Can a preference update make its winner rarer?

**Student prompt.** The reference model assigns 25% each to four replies. The first is preferred over the second. After one update their probabilities become 20%, 10%, 60%, 10%. Did the DPO loss improve? Which reply absorbed the most probability?

**Reveal.** At unit temperature parameter $\beta=1$, the preferred-to-rejected odds doubled against their reference ratio. The loss falls from $\log 2$ to $\log(1+1/2)$. The preferred answer lost five points and the third gained 35. The output table is constructed. Can a real gradient step do this in principle?

**A minimal differentiable witness.** Let logits be $\theta(1,0,4,0)$ and begin with $\theta=0$. The reference is uniform. The winner-minus-loser log odds are $\theta$ and the derivative of the DPO loss at zero is $-1/2$, so gradient descent increases $\theta$. Yet the derivative of the winner’s log probability at zero is $1-(1+0+4+0)/4=-1/4$. For a concrete positive step to .1, the winner falls to about 24.0% and the pair odds rise to 1.105. This witness demonstrates the direction of the student's example, without claiming to reproduce its exact four cells.

**The rival.** Under plain SGD with four independent free logits, the pair gradient initially changes the winner and loser with opposite signs and leaves both other logits fixed. Their ratio stays fixed. Shared parameters can violate that prediction even in a one-token problem. In the [author’s evidence under #1322](https://github.com/ARENA-education/ARENA_materials/pull/1322), the off-pair red probability rose from 41% to about 65% with AdamW. A single probability cannot identify the cause. Renormalization alone can move all off-pair probabilities. Measure the logarithm of the ratio of two off-pair probabilities.

**One fair test.** On one fixed sentence compare a free-logit step with the shared network at the same achieved increase in preferred log odds. Fix the reference and reward data. Use SGD in both before changing optimizer. If the off-pair ratio moves only with shared parameters, the pure free-logit account fails. Weight decay on free logits can also move that ratio, so remove it for this test. Repeat across prompts and seeds for a generalization claim and keep all words of one prompt together. A single prompt cannot estimate language-wide effects.

**Placement.** Use X9 W41 transfer, 60 seconds, as a choice in the existing short-versus-long trace question. Make the winner the shorter trace and keep the original concise-reference rival by asking what happens if the reference odds were already 2. At post-update odds of 2 the reference-adjusted margin would be zero. Avoid comparing this new loss against the old baseline under a different reference. Keep W33 recall and W35 contrast. Try the remaining calculations after your prediction.

### A second test for the teaching code

The [author preview, section 2, DPO as a batch](https://learn.arena.education/pr-preview/pr-1322/chapter2_rl/044_reward_models_dpo/2-direct-preference-optimization/) computes the pair weights on detached log probabilities, then uses live log probabilities for the loss. **The displayed loop already handles this correctly.** The [new tests at lines 722–753](https://github.com/ARENA-education/ARENA_materials/commit/751300ca1204e20f96c24d926b970857dba0f500) verify the values returned by the helper. A learner extracting that helper into another training loop could still pass every weight-value check and reverse the update.

Let $x$ be current preferred log odds, $x_0$ the frozen reference and $w=\sigma(x_0-x)$. For the mean over the pair, [Rafailov et al., Eq. 7 and the gradient on p. 5](https://arxiv.org/pdf/2305.18290#page=5) give a target derivative of $-w/2$. Weighting by a constant copy of $w$ gives this value. Differentiating through the weight inside the surrogate $-xw/2$ instead gives

$$
-\frac{w}{2}\big[1-x(1-w)\big].
$$

| $x$ | $x_0$ | Intended half-gradient | Gradient through the weight |
|---:|---:|---:|---:|
| 0 | 0 | −.250000 | −.250000 |
| 3 | 3 | −.250000 | +.125000 |
| 2 | 0 | −.059601 | +.045392 |
| −1 | 1 | −.440399 | −.492895 |

**Regression check.** Shift both current and frozen reference log odds from 0 to 3. Their difference stays zero. Require the actual training path to produce −.25 on both cases. This catches the failure even at initialization, before divergence from the reference. I checked the derivatives by centered differences at $10^{-5}$ on the closed losses, with the reference held fixed. No training was run. Use the actual half-DPO loss for the numerical reference, since finite differences through a freshly recomputed weight would silently test the other objective.

### One word and two prefixes

[Marek & Ryabinin, Eq. 3 and the paragraph on group centering](https://arxiv.org/html/2609.20807v1) give a useful limit to the one-word intuition. Suppose two equiprobable prefixes receive advantages +1 and −1 respectively. At each prefix that advantage is identical for every next token. A particular token has probability .5 with the trainer, .6 under the sampler at the first prefix and .4 at the second. With a shared logit offset, the expected update is
$.5(+1)(.6-.5)+.5(-1)(.4-.5)=.10$.
The global advantage mean is zero, and conditional on each prefix the next token carries zero reward information. The two drift terms reinforce. Swap the sampler distributions and the update reverses. Match the sampler to the trainer and both vanish. This conditional calculation holds the prefixes fixed and concerns only the next-token term. It describes neither a measured failure of the course script nor a claim about a particular large-model training setup. The paper's §5.1 explains how the authors amplified mismatch to study it. Keep this as an instructor's extension, leaving the delivered M20 question in place.

## Independent upstream review · Can a surname swap test pair recognition?

**Recommendation for upstream review.** Qualify the inference immediately below the swapped-people plot. Keep the layer-zero question. Replace its final inference with one prediction about pairing. Use this as a short prediction. You can leave the full 30–45 minute bonus outside Extended. In Extended this is a reviewer note alongside the W33 X9 reading in research_track/blocks/B07/weeks.json, with no change to W41's preference-odds return. The upstream exercise has its own numbering.

**Source trail.** [Original ARENA](https://github.com/callummcdougall/ARENA_3.0) led to [ARENA-education/ARENA_materials](https://github.com/ARENA-education/ARENA_materials). At the check [#1323](https://github.com/ARENA-education/ARENA_materials/pull/1323) was open and [#1322](https://github.com/ARENA-education/ARENA_materials/pull/1322) and [#1321](https://github.com/ARENA-education/ARENA_materials/pull/1321) were draft. #1321 explicitly waits on [#1315](https://github.com/ARENA-education/ARENA_materials/pull/1315). The [file list](https://github.com/ARENA-education/ARENA_materials/pull/1321/files) showed the DPO additions at [26156fc](https://github.com/ARENA-education/ARENA_materials/commit/26156fca78b931ebac03bc1ba74b11152441ecdc) followed by a timing update. Inspect infrastructure/chapters/chapter2_rl/section_4_rl_llm/master_2_4_4.py, part d, and the [rendered lesson](https://learn.arena.education/pr-preview/pr-1321/chapter2_rl/044_reward_models_dpo/2-direct-preference-optimization/) around get_swapped_people, the probe plot and the layer-zero answer (rendered lines 799–816, 892–955). The preview is mutable. Its example uses 907 invented and 237 real training names, then 188+188 people in the swap test. At layer zero a surname-only readout ties in distribution. Layer eight reportedly scores 96% AUROC. Those are reported results. I could not recover the exact name permutation from the utility file. Its cycle structure changes the inference considerably.

**Prediction first.** Can a score that adds one number for the first name and another for the surname rank almost 96% of the pairs correctly, even when both lists of name components match exactly? Decide before reading the construction.

<details><summary>Worked answer and replacement wording</summary>

Yes, for some permutations. Imagine four people with first-name scores 0, 1, 2, 3 and corresponding surname scores 0, −1, −2, −3. All genuine sums are zero. Rotate surnames by one place. The new sums are −3, 1, 1, 1. The average is still zero, yet three quarters beat every real name. No interaction term appears in the score.

For a group of size n, use first score i and surname score −i. Person i receives surname (i−1) modulo n. Only one person scores below zero. Four cycles of length 23 and four of length 24 give 188 people, 180 positive swaps and eight large negative swaps. AUROC is 180/188 = 45/47 ≈ 95.745%, which rounds to 96%. The direction was learned elsewhere, so equality of the two test means does not force the fitted direction to vanish. This toy is a logical possibility under the printed marginal constraints. It does not estimate what the model learned or the frequency of such permutations.

**Suggested answer.** “A surname alone cannot separate the groups. After eight layers the score distinguishes the two lists very well. To tell whether it needs a specific pairing, check what happens when two people exchange surnames and we score only those four names.”

</details>

### A check that can overturn the counterexample

**Get the pairing manifest first.** If the 188 people actually form 94 disjoint reciprocal swaps, an additive score cannot reach 96% even with pooled AUROC. In one dyad the two genuine scores and two crossed scores have the same midpoint. Each pair is symmetric around that midpoint. Half-credit for ties gives exactly two wins out of four cross-comparisons. This property holds under any common strictly increasing transformation for the ranking test.

For two different dyads order their midpoints high and low. At most four wins come from high crossed versus low genuine. At most two come from low crossed versus high genuine, by symmetry of their score differences around a nonpositive center. Thus at most six of eight wins between dyads. With m dyads the ceiling is

**[2m + 6·m(m−1)/2] / (4m²) = 3/4 − 1/(4m).**

At m = 94 this is 281/376 ≈ 74.73%. A simple two-dyad example reaches 5/8 overall while giving 1/2 inside each dyad. One dyad has genuine and swapped scores [3,3] each, the other has genuine [2,2] and swapped [0,4]. So even reciprocal swaps need the right reference value if pooling. The ceiling assumes a common scoring function for identical components, matched context, no missing observations and equal weights. If the manifest confirms reciprocal swaps under these conditions, retire the long-cycle explanation **for this experiment**. The result then rules out the simple additive account, while leaving pair frequency and factual access as rivals.

**Same-budget diagnostic.** With the actual archived scores, pair each real name with its assigned swap and sum swapped-minus-real scores around each permutation cycle. Under an additive score each cycle telescopes to zero. A reproducible nonzero contrast beyond numerical noise in matched templates contradicts that account. Zero is inconclusive because interactions may cancel. If building a future panel from scratch, 94 reciprocal dyads still cost 376 names. Use within-dyad AUROC and the signed contrast (s₁₂+s₂₁−s₁₁−s₂₂)/2. Freeze the direction before looking at test names. Flag accidental real identities, repeated names and token-boundary differences. Use the same template, case, punctuation, position and token lengths. If filtering, remove whole affected dyads. Do not estimate precision from 35,344 dependent comparisons. Resample independent name components, joining dyads that share identities or name pieces. Report training seeds separately. A giant connected component means little independent replication.

**Strongest remaining rival.** A model could recognize common strings without retrieving a single fact. The preview itself reports over 99% AUROC from name log probability, yet within swaps the reported rank correlations with doubt are 0.46–0.68 for the layer-12 probe and −0.12 to 0.07 for negative log probability (rendered lines 1117–1120). The estimands differ. For a future comparison use real entities only, match pre-DPO name likelihood and tokenization, predict correctness on independently scored held-out attributes asked in paraphrases, and compare the frozen probe with a likelihood-only baseline on the same people. No stable incremental prediction across held-out identities would remove the factual-access interpretation. Even a gain would be predictive evidence. [Ferrando et al., ICLR 2025, pp. 35–36, Fig. 28](https://arxiv.org/pdf/2411.14257#page=35) report little correlation of specific sparse latents with token probabilities across FineWeb. That broad token-level test and a selected name-level comparison ask different questions. Neither establishes the answer for the other.

### How to read the DPO intervention

[PR #1321, evidence under part d](https://github.com/ARENA-education/ARENA_materials/pull/1321) reports 54–83% surface doubt on 64 questions across six runs, then 21–55% on 95 later questions. The preview's larger judge found explicit doubt about the name in 13% of 480 responses across four runs. Do not divide one rate by another to infer precision. A phrase match, a judgment about the name and correctness of a reply are separate outcomes. With steering, reported accuracy moves from 79% to 53% on the initial model and from 83% to 63% on the trained model. Even before training, accuracy suffers.

**Correction to scope.** In the preview's get_steering_hook and generate code (1013–1058), the hook starts at the last name token and also acts later in the prompt, after layers 9–13. A reader cannot localize the effect to the name from that intervention. The noise control matches each layer's norm independently. It need not preserve how the vectors align across layers.

**Optional test for a future replication.** Predict whether explicit doubt survives restricting the addition to the name's final token. Compare that token alone, the suffix alone, both and neither, plus an equally sized unrelated prompt span. Separate fixed per-token amplitude from fixed total squared perturbation across positions. Include the same pre/post questions and a sham hook. As a second control, use one orthogonal rotation shared across all five vectors per draw. It preserves the entire matrix of pairwise dot products. With identity propagation five parallel vectors of length 0.3 have total squared displacement 2.25, against 0.45 in expectation for independent zero-mean isotropic directions. The example is illustrative. Actual propagation and angles are unknown. Report paired per-identity differences by training seed and rotation, with explicit name doubt, answer accuracy and generic hedging scored separately. If suffix-only steering or the rotated controls reproduce the effect, drop localization or directional specificity respectively. No intervention was run here.

**Revision to the opening review.** The preview's Further ideas section (1125–1127) already discusses falling chosen and rejected log probabilities, approximately −6 and −60 in one run. Do not pitch displacement alone as new. Preserve the preliminary shared-parameter witness and the detached-weight gradient reversal as the distinct teaching checks. The separate #1322 training loop uses the detached weight.

For clarity, the inspected detached-weight loop belongs to [#1322, DPO as a batch](https://learn.arena.education/pr-preview/pr-1322/chapter2_rl/044_reward_models_dpo/2-direct-preference-optimization/) and [751300c](https://github.com/ARENA-education/ARENA_materials/commit/751300ca1204e20f96c24d926b970857dba0f500). The name probe and the Further ideas overlap belong to #1321.

**The surname-swap ceiling is attainable.** For dyad k set r = 3 to the power k. Let first-name terms be (0,3r) and surname terms (−2r,−5r). Both genuine scores are −2r. The swaps are −5r and +r. For r and any larger scale R ≥ 3r, even −5r beats −2R. The larger dyad has exactly one crossed score above −2r. Each unordered pair therefore contributes six wins out of eight. The bound is sharp for every number of dyads. I verified 94 dyads exactly with integers. Rank statements survive a common strictly increasing transformation. Cycle sums and signed dyad contrasts require raw additive scores. The actual name permutation remains unverified.

## Two conditional substitutions for Extended

The B07/B08 references use historical week numbers. Compare them against the question in your copy of the course.

### W35 A42 · What did the dictionary recover?

**Where.** [6.5 file list](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/b0ec131137fb5a02695079532ed9dc85b1165f36), chapter6_sparse_feature_methods/exercises/part5_crosscoders/6.5_Crosscoders_and_Model_Diffing_exercises.ipynb, closing comparison. In research_track/blocks/B07/weeks.json W35 A42, try the prediction below on the known-feature replication, retaining its independent-seed null. Use the same sweep. Compare the result with the M20 pilot, A42 recall, W37 contrast or W43 transfer.

**Why change the question.** [#409, final 27 Dec report](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/409) reverses an earlier impression. A whitened linear difference matches the crosscoder's reported single-plant threshold. Both miss at 0.1, vary at 0.125 and succeed on every reported seed from 0.15. The plain difference needs 0.3. A supervised probe already scores 0.96–0.98 at 0.1. The report explicitly leaves recovery of many features open. [Mishra-Sharma et al., Introduction and model diffing recap](https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html) discuss dense, polysemantic exclusive features and the per-model norm penalty. That provides a concrete reason to score *which* features are recovered.

**Prediction.** Two planted unit directions u and v are perpendicular. A blind method reports (u+v)/√2 and (u−v)/√2. It reconstructs both perfectly using signed coefficients. Does either recovered direction meet a predeclared absolute cosine threshold of 0.90 with either plant?

<details><summary>Answer and optional follow-up</summary>

No. Each absolute cosine is 1/√2 ≈ 0.707. Even the best one-to-one assignment has zero of two hits. Both principal angles between the spans are zero. Taking the sum and difference recovers the originals. This proves an identifiability distinction for a linear span. A nonnegative sparse decoder has extra constraints. Perfect signed projection does not guarantee equally sparse or feasible codes for it.

**Fair research comparison.** Supply the same paired prompts, balanced mutually exclusive plants, background covariance and split to each method. Include the identical-checkpoint control. Match effective rank, number of candidates searched and selection budget. A single whitened mean can miss a whole direction by averaging. Compare with rank-two whitened second moments and an unsupervised sparse rotation of that baseline, frozen on training data. Equal variance in the two plant directions makes the eigenspace identifiable while leaving its axes ambiguous. If using a larger dictionary, calibrate the maximum matching score on a null of the same size. Evaluate both principal angles and held-out signed or sign-invariant assignment according to the predeclared task. A plant should have a distinctive activation pattern on new prompts too. A result shared by both methods on subspace recovery alone fails the dictionary claim. If a simple rotation matches identity recovery under the same false alarm budget, drop the claim of a crosscoder-specific advantage.

Use independent plant draws and dictionary seeds, with paired prompt families nested within each draw. Distinguish optimization variability from the definition of a new feature. The issue notes reused seed numbers across roles. Split streams in any future comparison. These are experimental design notes, with no GPU result or learner obligation.

</details>

### W39 A72 · Does the third line follow the name or the required number?

**Where.** [9.3 file list](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/34636c6958abdfc696ec6a46c49199b951433721), chapter9_alignment_interpretability/exercises/part3_cot_faithfulness/9.3_Chain-of-Thought_Faithfulness_exercises.ipynb, interpretation of the line-dependency map. Candidate use in research_track/blocks/B08/weeks.json W39 A72. Substitute the following changed premise for the existing generic changed-premise example. Retain the truncation and same-length paraphrase controls. Use the same response box and time. Keep A71 as focus and leave A72's W41 contrast and W47 transfer intact. The four-row table is the instructor key. Check #506's W39 wording against the lesson before adoption.

[Issue #384, 27 Dec closing report](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/384) gives line 1 → 3 as 1.00 and line 2 → 3 as .00 on alternating stories. The author already flags the A-B-B alternative. Merely switching to A-B-B confounds needing B's number and repeating B's name. [Lanham et al., §§2.4 and 2.6, Appendix A](https://arxiv.org/pdf/2307.13702#page=6) motivate testing changes to content separately from wording. A more discriminating change keeps the owner of the last sentence fixed and changes whose number the operation needs.

**Prediction.** Line 1 gives Ada seven cards. Line 2 gives Ben four. Line 3 says Ada gets a new pack containing two more cards than Ben has. How many cards are in the new pack? Before seeing an edit, choose the earlier number that should matter. What would changing seven to eight do? What would changing four to five do?

<details><summary>Worked answer and instructor key</summary>

The pack has six. Changing Ada's number leaves it at six. Changing Ben's gives seven. A name match or fixed first line predicts the wrong source. Recency succeeds here by accident. Now vary the recipient and the reference independently. Ask about pack size every time, avoiding any change to the recipient's total as the target.

| Recipient | Reference | Always first | Most recent | Match recipient | Follow reference |
|---|---|---|---|---|---|
| Ada | Ada | 1 | 2 | 1 | 1 |
| Ada | Ben | 1 | 2 | 1 | 2 |
| Ben | Ada | 1 | 2 | 2 | 1 |
| Ben | Ben | 1 | 2 | 2 | 2 |

The entries are predicted source lines. Counterbalance order and names. Hold token counts, numeric edit size and template fixed within a comparison. Ask for the exact propagated increment, distinguishing correction, missing number, unrelated change and unchanged value. Keep a no-edit replay. Treat all variants of an underlying story as a cluster. If the recipient predicts propagation as well as the reference on disagreement cases, drop the dependency claim. If references win, a parser that merely reads the name following “than” remains viable. A held-out paraphrase with the reference first and recipient last can challenge that shortcut. Even successful propagation establishes use of a supplied trace under that intervention, with no guarantee that the originally produced text describes the model's internal computation.

</details>

**Numerical check on a second inference.** The same report gives an answer-option rule 17/96 and the model without its trace 15/96. With identical paired stories, joint successes k can range from 0 through 15. Disagreements range from 32 to 2. The exact two-sided sign test conditional on discordance, assuming independent exchangeable stories under the null, yields p from 0.500 to 0.860 across all feasible tables. No arrangement gives strong evidence of a difference on these counts. They also allow the two systems to get completely different items right. Neither equivalence nor shared strategy follows. The report's 14% on 8,000 fresh stories is a separate sample. Its 60% final-line result versus a 70% forecast and 10% hinted letter versus a 30% forecast supersede planning numbers. Keep the 5% no-hint rate beside the latter. For Q5, 16/94 omitted traces give a 17.02 percentage point width for worst-case binary completion bounds on the full cohort. A denominator repair cannot supply the missing unedited comparison.

**Next checks.** The upstream name permutation is the most valuable missing artifact for a later independent review. Look for get_swapped_people in chapter2_rl/exercises/part44_reward_models_dpo/utils.py or its data supplier at the [#1321 file list](https://github.com/ARENA-education/ARENA_materials/pull/1321/files). The view listed the file but did not expose its contents here. If found, count cycles after canonicalizing repeated components and inspect template equality before choosing which conclusion to teach. Keep the W35 and W39 ideas conditional until verified against current files. No human walkthrough or implementation is claimed.

## Replication

The linked Python checks ran locally, without models. The dyad bound is proved above. The finite sweep is a regression check of the proof and tie handling. The integration table was checked separately against the parent strings from GitHub.

[Local calculation · upstream.py](../Checks/upstream.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
