# Response curves, rival circuits and blind transfer

Optional defense. The mirror intervention needs different observations from the W52 investigation. The [clamping question](03-Map.md) has priority. Try the four-cell construction after the first comparison.

**Make a second prediction.** What failure could disappear if you kept only the difference between mirror swaps? Keep the zero check. The two-row example requires both directions. The original one-way patch in W52 cannot supply them.

### 1 · A referee's test of a mechanism claim

**Predict first.** On a benign name-completion task, a downstream component looks dispensable until a primary is removed. Holding it at its clean value now hurts performance. Does this show a switch that detects damage? Would an exactly linear signed response at *every* intervention strength settle the question?

<details><summary>Derive two observational equivalences</summary>

**Four corners.** Let x=1 mean intact and x=0 mean removed. The output margin is x+B(x). A second intervention freezes B to its intact value, zero here. Compare B(x)=0.8(1−x) with B(x)=0.8(1−x)². In both, the margins for clean, remove primary, freeze B, do both are 1, 0.8, 1, 0. B's conditional contribution grows from 0 to 0.8. The first function is a fixed intercept and constant negative gain. It needs no damage detector. At x=0.5 the two margins diverge, 0.9 versus 0.7. This is a scalar analogue of testing effect change. It is not the published COAX score. A midpoint separates these two models, but nonlinearities elsewhere can also bend the response.

**An entire ladder.** The harder case arises when a partner also moves. Put two stimuli at coordinates x=λ and x′=−λ about a common midpoint. Read out B by replacing its value with the partner's value. With an additive final readout the erased contribution is

$$E(λ)=B(λ)-B(-λ).$$

A mirror reveals twice the odd part. Every even part cancels. Set Bₕ(x)=−0.4x+h(x²−1). All h agree at both unmodified endpoints. Every mirror measurement gives −0.8λ, including λ=0, both half steps, and arbitrarily far extrapolation. This remains true for any even perturbation that vanishes at the endpoints. Under the fixed reference B(1), the midpoint effect Bₕ(0)−Bₕ(1)=0.4−h is +0.4 at h=0 and −1.1 at h=1.5. **The very same straight line permits opposite signs in another intervention.** Extra mirror rungs cannot fix missing common-mode information. As h tends to zero the alternatives coincide. With h unbounded the midpoint is unconstrained. If the readout is nonlinear, contexts differ, or fixed-reference interventions are off support, the identity need not hold. It is a counterexample to identification, not an asserted description of GPT-2.

**Matched test.** On a preselected donor/recipient pair keep the coordinate, token, site, output margin, downstream policy and precision fixed. Store each arm relative to the *same* clean witness at ±1 and 0, plus an identical-donor no-op. Define curvature as the average of both endpoint changes minus the midpoint change. This removes arbitrary offsets and returns h in the toy. Changing the fixed reference leaves this curvature intact under the additive assumption. Replicate on independent name/template families, with both orientations, all doses and both baselines kept together. Compare against reproducibility tolerance set on no-ops before looking. Curvature outside tolerance falsifies the affine rival on this path. Zero at three points leaves e.g. x²(x²−1) invisible. A surviving switch claim needs another independently varied input indicating disruption at matched signal strength. Reject a key that says either straightness proves a linear mechanism or curvature proves a detector. If only paired differences were saved, mark the curvature unavailable. This is why the retention choice belongs in W52.

</details>

**Where the question came from.** These are complementary interventions, not independent replications.

- [Vaidyanathan, Urbaniak et al., v2](https://arxiv.org/abs/2610.04017v2), [authors' Dec 22 explanation, “The witness mechanism”](https://www.basis.ai/blog/hydra/), [code landing page](https://github.com/BasisResearch/hydra-paper). The post gives primary versus backup set scores 0.14 vs 0.74 without holding witnesses and 1.16 vs 0.60 with witnesses. Their order reverses. A witness holds an output at its original value. Zeroing that output generally changes the control. These are reported group scores, not additive fractions of a fixed whole.
- [Ahmad, Seth & Sankarapu, v1](https://arxiv.org/abs/2610.02173v1), [§3, Eqs. 4–5](https://arxiv.org/pdf/2610.02173#page=4), [Appendix L, pp. 49–51](https://arxiv.org/pdf/2610.02173#page=49). Secondary donors are read from the partner in the dosed world. The primary swap uses GPT-2 Small 9.6 and 9.9 on 300 pairs per rung. Seven of ten reachable rows qualify under their rule, all negative. The two half rungs are held-out interpolation. Of forty held-out class means, both errors over two SE occur for 10.7 at −½. Eight of ten eventually depart from the line outside the window. Their fit addresses a specified contrast. The even-response counterexample limits a stronger interpretation without disputing that fit.
- [Iliad, Mechanistic Interpretability, exercises and learning goals](https://iliad-intensive.org/interpretability/mechanistic-interpretability/) offers two difficulties for logit lens and induction heads and uses less curated feature examples. Borrow the format. First supply two candidate functions. Then hide them and demand a construction that survives *any* number of rungs. This is a practice adaptation. Its teaching effect has yet to be measured.

### 2 · The public record does not support a clean leaderboard

**Predict first.** A reviewer says seven validated downstream heads are seven of the eight original backups. Rebuild the join before reading the authors' explanation.

<details><summary>Identity audit and corrections for the source ledger</summary>

Use (model, layer, head) as the key. Even with one model, a decimal parser would merge 10.10 and 10.1.

| GPT-2 Small membership | Identifiers |
|---|---|
| Wang's original eight | 9.0, 9.7, 10.1, 10.2, 10.6, 10.10, 11.2, 11.9 |
| In the dose table and certified among these | 10.2, 10.10, 11.2, 11.9 |
| In that table but uncertified among these | 10.1, 10.6 |
| Excluded from the downstream comparison by the layer-9 intervention | 9.0, 9.7 |
| Other certified rows | 10.7 negative mover, 10.0 primary, 11.6 listed as backup by the dose table |

[Wang et al. v1, Fig. 2](https://arxiv.org/pdf/2211.00593#page=4) and [p. 19 before Fig. 15](https://arxiv.org/pdf/2211.00593#page=19) give the reference, threshold and heterogeneous behaviors. [Ahmad et al., Table 31](https://arxiv.org/pdf/2610.02173#page=50) assigns 11.6 to the backup role while attributing roles to Wang. [Gong et al., Appendix C.1.7](https://arxiv.org/pdf/2607.01940#page=28) explicitly places 11.6 among the *extra* members of a different reference built from intact signals. Report 7/10 for Ahmad's own question and 4/6 for the descriptive overlap among reachable historical backups. Do not relabel 11.6 as irrelevant or remove a fit. A documented alternative membership list would resolve the labeling discrepancy. Preserve the two same-layer exclusions. Also reject an apparent cross-study sign contradiction for 10.7. The +0.62 example in [Bal's software README, Pythia example](https://github.com/mohamed-bal/relay-counterweight) concerns Pythia-160m and corr(d,r). The −0.8864 in Ahmad concerns GPT-2 and a fitted response slope.

**Source conflict worth retaining.** [Gong et al., v3 abstract page](https://arxiv.org/abs/2607.01940v3) gives 0.815 for the strongest intact attribution baseline. The [retrieved PDF stamped v3, abstract](https://arxiv.org/pdf/2607.01940#page=1), [Table 1](https://arxiv.org/pdf/2607.01940#page=5) and [Table 8](https://arxiv.org/pdf/2607.01940#page=26) give 0.665. From rounded per-seed rows, 0.652, 0.677, 0.666, 0.665 average 0.665. Corresponding COAX values 0.945, 0.944, 0.934, 0.943 give 0.9415 from displayed precision. Use reported 0.941 with table locator. Do not silently combine abstract and table, infer the cause or market a universal gain. The explicit versioned PDF endpoint was unavailable here. Resolve with dated source files or a reconciled revision. Neither number is the best of every intact structural heuristic.

</details>

**Choose the success measure before choosing a selector.** [Gong et al., Tables 2, 7, 9 and 10](https://arxiv.org/pdf/2607.01940#page=7) and [C.1.3–6](https://arxiv.org/pdf/2607.01940#page=27) are unusually useful for a rebuttal exercise.

| Proposed goal | Author-reported evidence on IOI | Decision |
|---|---|---|
| Recover historical labels | Intact AtP⋆ 0.665 → conditional 0.779 → two-state 0.938. Finite displacement 0.603 → 0.758 → 0.941 | The last 0.003 lacks a paired uncertainty analysis here. Compare access to the two states before crediting a scoring formula. |
| Complete the circuit's average margin response | Lower absolute discrepancy wins. Primary 0.474, +conditional energy 0.181, +COAX 0.236 | A closer scalar match can arise from cancellation. Conditional energy wins on point estimate only. |
| Match the reference knockout | COAX vs conditional energy give margin distances 0.99 vs 1.71 and output KL 0.17 vs 0.46. Amplification ratio gives 0.99 and 0.07 | Do not claim COAX dominates. Match the budget and measure differences on the same held-out families. |
| Test operator dependence | [Table 7](https://arxiv.org/pdf/2607.01940#page=22) gives COAX 0.941 zero and 0.974 mean. Single ablation shifts 0.603 to 0.753 | The gap contracts from 0.338 to 0.221. Pair stochastic replacements across conditions. Avoid averaging unlike interventions. |

All are author measurements, with four prompt seeds for the headline AUC. The suggested classroom test is a review of those measurements. The arithmetic below uses no model outputs beyond the published summaries.

### 3 · How far can a cheap cue carry a ranking?

**Predict first.** Suppose a classifier knows only whether a GPT-2 head is in layers 9–11. Give all late candidates one tied high score. Can it reach 0.90 AUC? Can the published late-only result force performance *within individual layers* above chance even without head-level scores?

<details><summary>Derive a lower bound from the published table</summary>

AUC awards a point when a positive outranks a negative and half for a tie. Exclude the three supplied primaries. Of 141 candidates, all eight positives are late. There are 108 early negatives and 25 late negatives. The depth-only heuristic therefore earns (108+25/2)/133 = **0.9060**, yet scores 0.5 among late heads. With infinitely many easy negatives the global number tends to 1 without improving the hard comparison at all. The heuristic uses a reference-informed cutoff, so this is a sensitivity calculation, not a discovery baseline selected blind.

[Table 10, p. 28](https://arxiv.org/pdf/2607.01940#page=28) already addresses the obvious objection. COAX retains 0.909 in layers 9–11, co-activation 0.776, direct-logit change 0.887, IO attention 0.788. The published depth control is real. Here is a stronger deduction.

- In layers 9, 10 and 11, positive counts are (2,4,2) and negative counts (8,7,10). There are 200 positive-negative pairs in the band, of which 2×8+4×7+2×10=64 are same-layer.
- Charge **every** ranking error, including half-ties, to those 64 comparisons. At 0.909 AUC there are only 18.2 error-equivalents averaged across seeds. Even using 0.9085 to allow rounding, the same-layer pair-weighted mean AUC is at least **1−18.3/64 = 0.7140625**. No independence assumption. If a method got every cross-layer decision right and half of same-layer comparisons, it would reach only (136+32)/200=0.84.
- This is a bound on a descriptive average, not a confidence limit, a guarantee on every layer or a measure of task causality. It requires the same candidate set and ordinary pair-weighted band AUC. Recompute for excluded or reweighted heads, changed labels or macro-averaging. Generally if the matched fraction is f, the guaranteed matched score is max(0, 1−(1−A)/f). At f=1 it is A. When f tends to zero and A<1 the guarantee vanishes.

**Why two seemingly good nulls disagree.** Table 8 reports four original backups among the first eight. Uniform sampling without replacement from 141 gives P(X≥4)=0.00028235. The same threshold under random choice of eight among the late 33 gives **0.073674**. The second number is how often a late-only strategy can hit that threshold. It is not a new p-value for rescoring the published list within the late band. Filtering the actual ranking could change the hit count. For the original cutoffs 8, 10, 15, 20 and counts 4, 4, 5, 6 the four all-head tails reproduce the paper. These are nested lookups on one list.

**A further check, conditional on identical score orders and populations.** A positive always comes from the late band. AUC against early negatives alone is (133 A_all−25 A_late)/108. Using the displayed 0.941/0.909 and 0.93/0.776 implies roughly 0.948 for COAX and 0.966 for co-activation. Co-activation could win the easier comparison and lose the hard one. With these rounded point inputs the order flips at about 11.5% late negatives, versus 18.8% in the full pool. This crossover is illustrative because 0.93 is only printed to two decimals. Do not mix in Fig. 7's structural AUC without verifying the identical sample. If restricting candidates retrained or reordered a score, discard this decomposition. Request the same fixed per-head table, prompt seed, candidate mask and score before elevating the suggestion.

**What to report.** With identical masks and interventions lock each ranking on development templates and evaluate top-eight freeze loss, reference knockout distance and same-layer AUC separately. Compare the same eight-head budget against depth-matched selections and two-state AtP⋆. Retain all heads per prompt and all variants per source family in paired uncertainty calculations, recomputing selection if it is part of the target. Four prompt seeds are not four trained systems. A rerun on independent families could test ranking stability. Models and tasks must vary for a claim across architectures or circuits. Do not count 1,064 positive-negative comparisons as 1,064 observations.

</details>

### 4 · When a counterweight makes damage worse

[Bal, v1, Dec 15](https://arxiv.org/abs/2612.25014v1), [full text via mirror, Tables 5–6 and 10](https://zga-arxiv.unionpdf.com/pdf/2612.25014#page=13), [author repository, Findings 2–4](https://github.com/mohamed-bal/relay-or-counterweight-paper). In the small linear-network experiment with shared noise, seven of ten seeds show opposition and three show protection. The predeclared sequence stops at H29.3, leaving protection exploratory. The shared plus sum-penalty arm has opposition in 10/10 and protection in 4/10. The shared-noise counts alone do not identify their joint table. Table 10 separates gated Pythia runs, head correlations and joint compensation. Do not compute a joint effect from medians of selected heads or pool these experiments with the small networks. I checked the author's public summary against the mirrored tables, not raw runs. The results directory could not be inspected.

**Predict first.** A frozen downstream path gives displacement d. Releasing it adds r. If 75% of d is canceled along its own axis, is squared damage necessarily lower?

<details><summary>Geometry, probability and a finite-dose reversal</summary>

Choose the metric first. Stack examples with square-root weights. Decompose r=−a d+w, with w perpendicular to d, so a=−⟨d,r⟩/‖d‖². The component left on the original axis is (1−a)d. By Pythagoras, fractional protection is

$$K=1-\frac{\|d+r\|^2}{\|d\|^2}=2a-a^2-\frac{\|w\|^2}{\|d\|^2}.$$

At a=1 with no side effect, K=1. At a=2 the overcorrection ties the original damage. A pure relay r=d gives −3. An orthogonal extra response can only hurt. With d=(4,0), r=(−3,0) gives 15/16 protection, while (−3,4) gives −1/16 at identical projected cancellation. If d vanishes the ratio is undefined. Publish both absolute energies, with any denominator tolerance frozen in advance.

**Moving to probabilities is a choice of endpoint.** Adding a constant to all logits preserves probabilities. For d=(1,−1,0) and total change t=d+r=(2,2,2), uncentered Euclidean K=−5 despite exact restoration of the predictive distribution. Even after removing that offset, a rare alternative and a common one need not count equally. This extends the geometry to a new question. It is not an allegation about Bal's scalar metric.

Let p be the base probabilities and perturb logits by εx. For forward KL from base to perturbed probabilities the normalization costs log of the average exponential, while the mean logit shift refunds ε times the average x.

$$D_x(ε)=\log\sum_i p_i e^{εx_i}-ε\sum_i p_i x_i.$$

At zero the first derivative cancels and the second derivative is Varₚ(x). Thus the infinitesimal version of 1−Dₜ/D_d is 1−Varₚ(t)/Varₚ(d), provided the denominator variance is positive. For d=(1,−1,0), t=(1,1,−2), centered Euclidean K is −2. With p=(.49,.49,.02), the variances are .98 and .1764, giving **+0.82** local KL protection. With p=(.1,.1,.8) they are .2 and 1.44, giving **−6.2**. The same logit displacements are enough to reverse the verdict.

For the first p, D_d=log(.98 cosh ε+.02) and Dₜ=log(.98+.02 exp(−3ε))+.06ε. At ε=+2 the exact protection is **+0.92379**. At −2 the direct and total divergences are 1.31021 and 2.08261 nats, so protection is **−0.58952**. One crossing is at −1.40034 by bisection. At large positive ε the slopes per unit magnitude tend to 1 and .06, versus 1 and 2.94 towards negative infinity. A local quadratic result cannot certify both tails. Always distinguish preserving the distribution from improving truth or task utility. A successful correction to a wrong model can be far from the original distribution.

</details>

### 5 · Blind transfer

For the offline reader, put these cards before the solutions and the calculation listing. No training data, live system or answer key is needed. No evidence yet about human difficulty.

**Card A · The balance sheet.** A lab ranks 50 harmless image filters. Four positives all belong to a 10-filter family. The six other family members and all forty outsiders are negative. A result sheet shows global AUC 0.94 and omits the within-family order. The PI claims that a method with no within-family information cannot score this high. Decide, give the sharp pair-count lower bound, then design the smallest extra table that would settle whether the method discriminates within the family. Treat 0.94 as rounded to two decimals, and additionally consider a single untied list.

<details><summary>Reveal A · 5 points</summary>

One point each. (1) A pure family indicator gets (40+3)/46=0.93478. (2) Its own score rounds to 0.93, so exact family ties alone miss the reported rounded number. Randomly breaking ties can exceed it without adding reliable information. (3) The continuous bound using 0.935 is 1−.065×46/6≈0.50167. (4) In a single untied list there are 184 comparisons. Only eleven losses put AUC in [0.935,0.945). Ten give 0.94565, rounding to 0.95. Eleven within-family losses leave 13/24≈0.54167, attainable by placing positives at within-family ranks 1, 2, 8, 10 and all outsiders last. A finite list forced above 0.5 is still compatible with a random tie-break. With all outsiders last, 96 of the 210 equiprobable placements of four positives in the family yield eleven losses or fewer, giving a one-sided tail of 0.4571. (5) Request family ranks and ties with positive labels, or the within-family wins/ties/losses. Test against a predeclared within-family permutation null for that list and use other held-out families for transfer. Remediation for a global-only answer: delete all outsider columns of the comparison matrix and recount. Do not round the depth heuristic up.

</details>

**Card B · A file format change.** A benign chart reader has three possible emitted codes at equal base probabilities. The direct logit shift is (1,−1,0) and the total shift (½,½,−1). An exporter splits the last code into k aliases of equal shares, copying its shift into every alias in each arm. Predict which recovery score changes sign at k=2, centered Euclidean or exact forward KL. Prove what survives for arbitrary k and identify a realistic change that breaks the proof.

<details><summary>Reveal B · 5 points</summary>

One point each. (1) Subtract log k from each alias's original base logit so total base mass stays fixed. (2) Direct centered squared norm stays 2. For the total, combine a group of two at ½ and a group of k at −1. The centered sum of squares is 2k/(k+2) times the squared gap 2.25. (3) Euclidean protection becomes 1−2.25k/(k+2), dropping from +0.25 to −0.125 and tending to −1.25. (4) In both sums defining D, the k terms each have 1/k weight and the same shift. Thus each KL and the nondegenerate ratio survive any k and dose. Exact protection at unit dose is about 0.35175, distinct from the limiting 0.25. (5) Different alias shifts can change conditional probabilities within the group. If only the decoded code matters, merge first. A real tokenizer change can alter the entire predictive process. Remediation: write the two normalizing sums separately before trusting the vector length.

</details>

**Grading rule.** Count ≥4/5 on each with the random-tie caveat and alias-mass condition both present as a provisional pass. If either is absent, repeat only the failed reasoning step on a new partition. This is a proposed threshold, not a validated expertise measure. A strong oral follow-up asks for an example where measuring a better fit to reference labels makes a mechanistic conclusion worse. Use Gong C.1.5's direct-logit ordering and Table 2's knockout objective.

**Unresolved.** Verify Gong's v3 source/abstract discrepancy, recover raw score masks before reusing the crossover, inspect any explicit alternative backup list and isolate any later change to B11. If no paired witness is stored, use the counterexamples to test the logic of the claim. The figures here are either labeled published measurements or deterministic calculations. No empirical replication claimed.

[Local calculation · mirror.py](../Checks/mirror.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
