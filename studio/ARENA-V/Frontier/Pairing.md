# Do balanced captions rule out a shortcut?

**Start blind · 18 minutes.** There are 20 images and 20 captions. Every image and every caption occurs exactly once among matches and once among mismatches. An additive model scores an image and a caption separately, then adds the numbers. It has no interaction term.

> What is the greatest AUC this model could attain? Prove no other design does better. Then spend the same 40 observations so that every additive model must score exactly .50 under your metric.

AUC awards a point for a mismatch scoring above a match, half for a tie and zero otherwise. Average over all positive–negative comparisons in the specified set. Fix score orientation in advance.

<details><summary>Open the construction and prove the ceiling</summary>

Number the objects 0 to 19. Let $s(i,j)=i-j$. Score the true diagonal and the mismatches pairing image $i$ to caption $(i-1)\bmod 20$. Matches all score 0. Nineteen mismatches score +1. One scores −19. The mean gap is exactly zero and the AUC is **.95**. A reversed cycle gives .05. This system can compare two ranks. High AUC here needs no learned interaction and gives no evidence that the rule tests semantic agreement in general.

**Sharp bound.** Identical marginals force the two score lists to have equal sums for every additive model. Sort each list from low to high. If they agree as multisets, AUC is .50. Otherwise some mismatch $x_i$ must be strictly below the match $y_i$ of the same rank. With ranks starting at 1, all $i$ mismatches at or below $x_i$ lose to all $n-i+1$ matches at or above $y_i$. That is at least $n$ losses out of $n^2$, since $i(n-i+1)-n=(i-1)(n-i)\ge0$. The cycle attains $1-1/n$ for every $n\ge2$. As the archive grows the ceiling approaches one.

**Repair.** Use ten disjoint two-image, two-caption families. Score every crossing. Compute AUC *inside each family*, then average families. Each off-diagonal score shares an image with one correct pair and a caption with the other. The four comparisons reduce to the two differences in image terms and the two differences in caption terms, each with its opposite. Even ties cancel. Every additive function, including after a common strictly increasing transformation, gets .50. This proof assumes the same score function and identical component inputs for every cell. Regenerating a different caption for the negative breaks it.

**Do not pool after doing the work.** Use two matrices with diagonal matches, one all zeros and the other with rows $(0,1)$ and $(-2,-1)$. Both are additive. Each block gives .50. The pooled score is $9/16$. The comparisons introduced between blocks have changed the question.

</details>

## A more useful result when you have the actual swap list

The construction and the reciprocal-pair test transfer the [surname exercise](../Notes/07-Upstream.md). That exercise leaves a practical problem. Real swaps may form cycles of many lengths. What is the tight ceiling for **your specific permutation**? And could maximizing the likelihood on this same balanced table find the extreme ranking?

<details><summary>Derive a certificate from the cycle lengths alone</summary>

Assume one true and one false pairing per component, distinct identifiable inputs, equal observation weights, no fixed points and one unrestricted real score per input component. Write $n_1,\ldots,n_c\ge2$ for the cycle lengths, $N=\sum_i n_i$. For pooled AUC, the sharp additive ceiling is

$$
1-\frac{N+\sum_{i<j}\min(n_i,n_j)}{N^2}.
$$

**Proof.** Each cycle costs at least its length in losses by the first argument. For any two cycles, choose the one with lower or equal mean. Compare its $a$ mismatch scores against the other cycle's $b$ matches. Their means are ordered the same way, since the two means *inside* any cycle coincide. If the empirical distributions coincide, tie-adjusted losses total $ab/2\ge\min(a,b)$. Otherwise there is a quantile at which the first score is strictly lower. If this happens at ranks $i,j$, the overlapping quantile intervals give $i/a>(j-1)/b$. Thus $i+(b-j+1)>\min(a,b)$ and the losing rectangle has at least $i(b-j+1)\ge i+b-j\ge\min(a,b)$ entries. The reverse comparison cannot undo a loss.

**Attainment.** Sort cycles by increasing length. For cycle number $k$ starting at one take scale $r=(3\max_i n_i+1)^{k-1}$. Within that cycle give image $u$ score $3ru$ and its true caption $-2r-3ru$, with $u$ starting at zero. Arrange the permutation to point to the preceding position by numbering along the cycle. True sums are all $-2r$. Wrong sums are $+r$ except one $-(3n_k-1)r$ for a cycle of length $n_k$. Only this last row loses against every match in each earlier cycle. Every earlier mismatch beats every later match. The bound is attained simultaneously. Finite precision, a required minimum margin under a norm limit, a repeated input or a restricted readout can reduce that maximum.

For 188 unique components arranged as 94 reciprocal pairs, this recovers **.74734**. With four 23-cycles and four 24-cycles it gives **.97629**. Both are hypothetical pairing manifests. The old .95745 construction on the latter is feasible but falls short of its maximum. The actual manifest remains unverified. First request the cycle lengths, then compare the unrounded AUC with the corresponding ceiling. A uniform upper norm bound alone need not reduce the maximum because a positive rescaling preserves all ranks. Apply this only to a score fitted consistently across the complete table. For held-out folds compute it inside each complete fold if the score changes.

**An apparently contradictory result.** On the same balanced panel, a raw additive logit has class means equal to some $m$. Convexity of logistic loss bounds average bits from below by

$$
\frac12\left[\log_2(1+\exp(-m))+\log_2(1+\exp(m))\right]\ge 1.
$$

Zero logits achieve it. The .95-ranking example costs **1.399952 bits per label** with the displayed scores used as natural logits. An additive logistic probe optimized here can prefer predicting a fair coin. A probe trained on other data can still transfer the ranking. A nonlinear recalibration can preserve rank while leaving the additive-logit family. [Janes, Longton & Pepe, §2.1, Fig. 1 scenario 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2758790/) give related motivation for separating pooled from within-stratum ROC. The finite permutation bound is derived here. There is no priority claim.

</details>

## A paper worth challenging carefully

[Eldagla, ElShafei & Anter, v2, 21 November 2026](https://arxiv.cnoctave.top/abs/2611.10297) · [Workshop manuscript §§2–5, Tables 1–2 and Fig. 2](https://borowiecki.dev/pdf/2611.10297#page=2) · [Limitations and §8](https://borowiecki.dev/pdf/2611.10297#page=4). The mirrors identify version 2. Only aggregate results are used. The cycle above is my construction, independent of this study.

Their matched set C0 has 738 examples. In C2, 257 images of category A receive reports of category B. In C3, 481 images of B receive reports of A. C4 is excluded from probing. The authors report five-fold mean AUCs .650, .638, .654 and .647 for four classifiers of mismatch from hidden states. In their main three-option behavioral setting, explicit contradiction is absent under their parser. For InternVL2, coarse steering elicits more hedging at the highest dose without producing explicit contradiction. Forced choice produces some contradictions in C2. These are separate observations.

**Write the strongest sympathetic interpretation first.** Why is that evidence informative? Next, suppose the **same 738 images** each contribute exactly one true report of their own category and exactly one opposite-category report. Score a row 1 if the report is category A and 0 otherwise. How close could this get? Which number can it actually rule out?

<details><summary>Conditional answer, scope of comparison and a source-code surprise</summary>

The interventions constrain a specific story in which removing the hedge or amplifying that direction readily recovers an answer. One failed direction does not settle what a differently chosen readout could recover. The authors themselves suggest a text-only ablation and capability check in §8.

For a binary score, half-credit ties give $\mathrm{AUC}=(1+\mathrm{TPR}-\mathrm{FPR})/2$. Here the positive fraction scoring 1 is $481/738$ and the negative fraction is $257/738$. The **pooled oracle AUC is .651762**. This assumes category access from reports, perfect pairing and no filtering. No category classifier was evaluated here. If the true matched count of A reports were $m$, substitute $m/738$ for FPR. At $m=481$ the advantage vanishes. Under symmetric independent category errors, a reader with accuracy $q$ retains fraction $2q-1$ of the excess above .50 in expectation. Matching .638 as an expected pooled score would require about **95.47%** accuracy under that particular noise model.

**Use their averaging rule.** If the paired groups split into two folds of 147 and three of 148, write $s$ for the C3 count in the two smaller folds together. It can range from 37 to 294. The macro mean is

$$
\frac{1}{5}\left(\frac{s}{147}+\frac{481-s}{148}\right)\in[.650340,.652703].
$$

Even the maximum cannot round to .654. The fixed oracle alone cannot exactly reproduce that number under these assumptions. It also cannot explain the four-model pattern by itself. A more nuanced text-only rule could behave differently. The calculation measures the scale of a potential confound. **It establishes neither leakage nor the presence or absence of a joint signal.**

**The reported spread tightens the test.** Let $a_f$ be the oracle AUC on fold $f$ of size $n_f$. The group-weighted mean is fixed at $481/738$. Its difference from the simple fold mean is the population covariance of $n_f,a_f$ divided by 147.6. By Cauchy–Schwarz its magnitude cannot exceed $\sqrt{.24}\,\mathrm{SD}(a_f)/147.6$. The largest reported fold SD is .043. Even allowing .0435 for rounding places the mean between .651617 and .651906, rounding to .652. **None** of the four reported mean–SD pairs can literally be this fixed-rule oracle with these fold sizes. This is a feasibility argument, not a significance test. It leaves noisier and richer report shortcuts open.

**Check the public implementation.** [Project index](https://github.com/mohamed-eldagla/Uncertainty-Not-Concealment/) and [LLaVA script on main](https://github.com/mohamed-eldagla/Uncertainty-Not-Concealment/blob/main/llava_behavioral_cls.py). Moving file, rendered viewer offsets, no verified immutable revision or result-file match.

- At 978–1017 the mismatch tables and matched test split are prepared separately. Empty reports can be handled differently. The preparation does not establish a bijection. Reconcile retained IDs and category counts within every fold before using the benchmark above.
- At 1064–1080 and 1236–1314 a CLIP path skips overlength text and pools scores. The probe path averages fold AUCs. Compute both on common retained rows with identical folds. Quantify exclusions separately. The code does not establish how many were skipped.
- At 896–917, 1110–1147 and 1206–1216, follow both return values of the function `mp`. The mismatch probe vector comes from the final prompt position in an open-ended template. The verdict comes from a second forward context with a constrained answer format and the report inserted twice. A gap across these contexts cannot locate suppression on the verdict trajectory. This observation is specific to the visible LLaVA script. Do not project it onto the InternVL2 experiments.

</details>

## Your next research decision

**Working proposal · Same evidence, same prefix.** Use benign station signs, two plausible text records and two destinations. Construct both matches and both crossed records from the identical components. Require each modality alone to discriminate the destinations on a separate capability test. Balance label order and codes. Preserve preprocessing. Verify the actual token prefix ending immediately before the verdict, including any forced scaffolding. Compare a hidden readout from that position against a readout from the alternate prompt, the ordinary answer margin, text alone, image alone and a separately fitted additive model. Freeze layer, scoring rule and any regularization on development families. Score intact blocks, never individual mixed-condition rows as independent trials.

**Decision before data.** First test whether the same-prefix probe exceeds .50 within families on untouched sign systems. Require a predeclared lower confidence bound above .50 with family as unit, and stable direction after reversing the response code. Keep connected image, template and reused-record groups on one side of the split. If these form one component, redesign the sample. Evaluate a separately chosen rendering system for transfer. A win only under the alternate prompt supports context specificity. A win only on the cycle supports a pairing shortcut. A win on complete crossings rules out this additive class. Matching font or metadata may still solve them, so cross those cues independently.

**What would move the causal claim?** With identical text, scaffolding and decision position while varying the sign image, exchange a preregistered component between signs for different destinations under the same text record, and compare with an equally sized exchange that changes only an irrelevant mark. The true mismatch status must flip in the first case. Require bidirectional movement toward the donor verdict relative to matched sham, with clean answers, invalid rates, self-replays and unedited controls reported. If only a probe changes, withhold a claim of output use. Limited power or redundant routes can mask a real effect. A positive effect identifies sensitivity to this intervention. It cannot by itself separate semantic conflict from a rendered sign–text association.

**Score /10.** Two each for a construction, sharp proof, exact repair, conditional calculation and same-prefix test. A claim of observed leakage or concealed knowledge caps the score at five. Missed the proof? Draw the losing rectangle in a sorted comparison table for three objects. Missed the experiment? Trace one ID, prompt and verdict through the code.

[Local enumeration](../Checks/pairing.py) · [Conditional probes](Information.md) · [Hidden alternatives](../Notes/15-Alternatives.md)
