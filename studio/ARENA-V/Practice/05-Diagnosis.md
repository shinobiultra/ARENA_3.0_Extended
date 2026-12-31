# Second sitting · Three claims in a fictional submission

Optional challenge after the introductory track. Scores are rehearsal criteria. No learner results are claimed.

## Start here · one page, no notes, twenty minutes

You are the last reviewer before submission. A fictional paper claims that it isolated a VLM's two independent controls for shape and color. The authors ran their experiments on harmless tile scenes. Your task is to decide exactly which sentence they have earned.

1. **Minutes 0–4.** Write your initial probability for each claim below. Give the best rival in one line and name a result that would change your mind. Do not look up any papers.
2. **Minutes 4–12.** Construct a witness with numbers for each ruling. A verbal caveat earns at most one point. If you have only five minutes, start with A.
3. **Minutes 12–16.** Choose one extra measurement for each claim. State which rival it eliminates and which it leaves.
4. **Minutes 16–20.** Open the key. Mark what you missed and write a revised two-sentence abstract. Put down one new prediction before reading the long cases.

| Claim | What the paper shows |
|---|---|
| A. Two controls are active on each input. | For each scene the authors differentiated two raw score margins with respect to the same two edit amplitudes at zero. Averaging the derivative matrices over scenes gives the 2×2 identity. |
| B. The latent update is selective on the original model. | A reconstructed scalar activation changes from −1 to +1. The target reads z and the protected output reads z². In the untouched model the activation was +1. |
| C. A gives more genuinely selective edits than B. | On matched units A gets 80% target success and 80% protected-answer preservation. B gets 70% and 85%. Only marginals survive. |

<details><summary>First marking key · six points</summary>

**A.** Half the scenes can have diag(2,0), half diag(0,2). Each matrix has rank one. Their average has rank two. For a fixed context even a single real number can mediate all changes in this toy. Estimate the second singular value **before** averaging, on one common forward computation per input. The test can reject a smooth single-scalar bottleneck locally. It cannot count semantic concepts. One point for the construction and one for the order of operations.

**B.** The residual is +2. Under reconstruction the outputs go (−1,1)→(1,1). With residual restored they go (1,1)→(3,9). The same latent increment preserves the target change of +2 and introduces +8 on the protected output. Measure both baselines and both edited states. One point for the four states and one for the interaction. The edit need not be selective at the natural input even if it is perfectly selective around the reconstruction.

**C.** For A, 60–80 out of 100 may succeed on both. For B, 55–70. A at 60 loses to B at 70. A at 80 beats B at 55. Each endpoint can be made with the correct marginals using a 2×2 count table. For A at 60 the counts are 60 both, 20 target only, 20 protected only, zero neither. For B at 70 they are 70, 0, 15, 15. Keep the paired indicators and compare their products per unit. One point for demonstrating both rankings and one for a matched estimand with the right unit. Preserving an already incorrect answer is a different target from being correct. Define how both are handled.

**A defensible abstract.** “The mean local response has two independent directions. A latent intervention preserved the protected score on reconstructed inputs, and the aggregate outcomes leave the relative frequency of selective edits unresolved.” If your abstract says that all scenes use two mechanisms, revise it before proceeding.

**Routing.** A miss on A leads to the local-rank proof. A miss on B leads to the error-term study. A miss on C leads to the RAVEL audit. At 6/6, attempt the blind attention defense with the examiner's key closed. The final check is transfer to a different intervention family, not recall of a score. A confidence number on a logical claim records your own calibration, separate from forecasts about future models.

</details>

## A · A local measurement

**Predict.** A reviewer accepts that averaging across inputs can manufacture an extra direction, then shows you a single input. Two independent edits and two scores give a nonsingular central-difference matrix at every strictly positive step tested. Must there be more than one real channel?

<details><summary>A one-number counterexample and a finite-error certificate</summary>

Take the scalar z=u+2v. Report y=(z,z³). At (0,0), the two columns from central differences of size h give

$$
D_h=\begin{pmatrix}1&2\\h^2&8h^2\end{pmatrix},\qquad \det D_h=6h^2.
$$

Every positive step gives rank two. Even a symmetric sweep traces different chords of the same curved one-dimensional object. The smaller singular values at steps 1, ½, ¼ and ⅛ are .71981, .50545, .16402, .04187. The true derivative at zero has bottom row zero. A nonzero determinant without a resolution analysis proves too little.

**What would suffice?** With the same fixed input, output vector and downstream computation, suppose every effect of both edit amplitudes factors through one differentiable scalar z followed by a differentiable decoder f. The true derivative is the outer product f′(z)∇zᵀ. Its second singular value is zero. For any rank-one candidate R and its unit null vector x, ‖D−R‖₂ ≥ ‖Dx‖₂ ≥ σ₂(D). A second singular value above a justified error budget excludes every such R. No training or fitted probe is needed for the proof.

For an invented validation panel let every axial third derivative of each score be bounded by 24 throughout the interval, every measured value be within 10⁻⁵ of truth, and h=.05. Taylor's theorem bounds each central-difference error by 24h²/6+10⁻⁵/h=.0102. For four entries the Frobenius norm is at most .0204, also an upper bound on the operator norm. A measured diag(1,.4) forces a true second singular value of at least **.3796**. The smooth scalar explanation is then impossible at that point. These constants are assumptions of a constructed example. Step halving, repeatability and double precision are diagnostics, not proofs of a third-derivative bound. Shrinking h indefinitely magnifies value error.

**A matched test worth defending.** Freeze two edit vectors in a calibration set. On an unseen scene hold visual token positions, query and scorer fixed. In one forward computation use two independent contrasts among four jointly scored answers, e.g. red-square versus blue-square and red-square versus red-circle. Verify that every score uses the same answer length convention. Estimate both directional derivatives at the same state. Compare an exact differentiation route with a decreasing finite-difference grid and repeat with a deliberately collinear pair of edit vectors. Match norms and include sham directions chosen before the test. A noisy second direction that appears just as strongly with collinear edits fails the diagnostic. Quantization, top-k switches or a nonsmooth editing rule invalidate the simple differentiability argument. A direct bypass of the proposed scalar is itself a rival path. Two downstream routes do not by themselves establish two independent visual concepts.

**Blind transfer.** A team differentiates one margin with a left-object question and another with a right-object question. Can it stack these rows? If the questions are introduced **after** a single shared scalar bottleneck and no other edit information survives, stacking is valid because both gradients are multiples of the shared ∇z. If the questions reach the network before the measured site, the rows can come from two different scalar functions z₁=u and z₂=v. Stacking them fabricates an identity matrix again. A similar problem occurs if different questions change the identity of the edited token. Keep scene families as uncertainty units, estimate the distribution of per-scene values and coverage, and predeclare the effect-size resolution. The proof is one-sided. Failing to resolve rank two cannot establish one channel.

**How this fits.** [The TSG Lab companion catalog](https://tsglab.github.io/mechinterp-safety/notebooks/) lists 19 notebooks, 13 marked CPU, including the [probe exercise](https://github.com/TSGLAB/Interpretability_Survey_Safety/blob/main/notebooks/04_intermediate_computation/05_probing_classifiers.ipynb) and the [Jacobian lens](https://github.com/TSGLAB/Interpretability_Survey_Safety) under notebooks/04_intermediate_computation/03_jacobian_lens.ipynb. Their catalog and repository describe a probe layer sweep, control labels and causal intervention, and an average-Jacobian lens. The latter is listed as GPU. Use the proof instead of repeating a personal probe recap. The catalog motivated the contrast. It neither claims this rank identification nor supplies the toy. The notebook wrapper loaded, its raw cells did not. Avoid claiming any bug in it. [Handbook, Circuit evaluation](https://tsglab.github.io/mechinterp-safety/handbook/circuits/) separates necessity and sufficiency. Add the separate question of local dimension to your own oral exam.

</details>

## B · Evaluating an SAE edit

**Question.** An intervention benchmark gets a better number after dropping the residual. Which of the two runs should decide whether the original model uses the latent?

<details><summary>Estimate the interaction, then narrow the claim</summary>

[Huang et al., RAVEL, §3.2, p. 5](https://arxiv.org/pdf/2402.17700#page=5) explicitly warn about the imperfect inverse and use a sparse linear classifier to pick SAE dimensions. [Karvonen et al., SAEBench, v4, June 4 2025, RAVEL protocol pp. 15–16 and Table 7](https://arxiv.org/pdf/2503.09532#page=15) select latents with a multitask mask, train it on 7,000 balanced examples and test on 3,000. They report that adding back the error frequently lowered Disentangle by about .02 and omit it in this evaluation. They use two entity types and three attributes each. The broader methods and data changed too. This is a documented protocol choice, not a clean 2-point replication failure or an apples-to-apples leaderboard.

For decoder reconstruction r, original activation x=r+e and fixed decoded latent increment d, evaluate all four scores f(r), f(r+d), f(x), f(x+d). Calculate

$$
H=[f(x+d)-f(x)]-[f(r+d)-f(r)].
$$

With an affine f the two increments agree. For a smooth scalar score and fixed e,d, H equals the double integral of eᵀ∇²f(r+s e+t d)d over the unit square. This follows by applying the fundamental theorem of calculus once to each displacement. The toy in B has H=0 for the target and H=8 for the protected score because its curvature is 2 and both displacements are 2. The reconstruction-only comparison can hide off-target effects even with perfectly matched increments.

**Falsifier.** Score all four arms on the same opportunities. Decode d once per base–source pair and reuse it, with no refitting or re-encoding between arms. Verify f(x) against the untouched run before looking at edited outcomes. Preserve signs and logits alongside decisions. Test both target and collateral effects on held-out families, with uncertainty clustered over recurring donors and base entities. Compare with equally long unrelated edits. A small H in one linear readout does not settle the behavioral consequence. Predefine tolerable changes per endpoint and report paired intervals. The residual-retaining comparison estimates the effect on the original activation. A separate reconstruction-only comparison answers what the dictionary can do. Neither one by itself identifies the computational source of the feature.

**Transfer to 6.3.** Retain the approved short-word example, matched controls and the explanation of identical projected edits at the proposed Part 3 of infrastructure/chapters/chapter6_sparse_feature_methods/master_6_3.py. Use H for an optional author audit of a reconstructed-state implementation only. If edits already add the decoded change directly to the untouched residual stream, this is precisely the residual-retaining arm. Do not turn it into another course requirement or claim a missing control without the revised file.

</details>

## C · Reconstruct a published comparison

**Predict first.** A reviewer says MDAS wins at a balanced score on both unseen entities and unseen wording. A deployment owner values changing the target at 65% and preserving the comparison answer at 35%. Another insists on the weaker performance of those two tasks, evaluated separately for each attribute. Before reading the analysis, predict whether the same method wins for all three owners. Then answer a harder question. Which owner has asked for the actual frequency of doing both correctly on the same pair?

<details><summary>Reanalysis of 322 attribute pairs from the published tables</summary>

**Sources and population.** [Huang et al., ACL 2024](https://aclanthology.org/2024.acl-long.470/), [arXiv 2402.17700 v2, Aug 26 2024, §§2.1–2.2](https://arxiv.org/pdf/2402.17700#page=3), [Table 2](https://arxiv.org/pdf/2402.17700#page=6), [App. B.4 and C, Table 6a–e on pp. 17–18](https://arxiv.org/pdf/2402.17700#page=17). [Public repository](https://github.com/explanare/ravel), data and split filenames. The paper describes filtering for high base performance. Entity keeps templates and splits entities 50/25/25. Context keeps entities and splits templates 50/25/25. Neither split holds both dimensions out. Appendix C specifies development selection, a single test run, layer 16 for cities and 7 for other types. Do not convert the phrase “highest” in the main text into an accusation of test tuning. No per-seed variance is recoverable here.

**Reconstruction.** For each method and split, read the 23 (Iso, Cause) pairs from the five types with 6, 5, 4, 4, 4 attributes. Iso is the average retention of the correct other-attribute answer. Cause rewards getting the donor's target value. They are queried differently. Within each entity type average the attribute scores equally, then average the five types equally. Full-state substitution lacks this detailed breakdown and is excluded here. That leaves seven methods × two splits × five types = 70 displayed rows and 322 pairs of numbers. I processed these printed cells locally. The balanced result (I+C)/2 agrees with every one of the corresponding 14 Table 2 entries to within .101 points, allowing for rounding. This reproduces the aggregation only.

| Split and method | Iso I | Cause C | Equal weights | 65% Cause | Mean of attribute minima U | Mean lower endpoint L |
|---|---:|---:|---:|---:|---:|---:|
| Entity DAS | 65.16 | 47.745 | 56.45 | **53.84** | 35.79 | 17.70 |
| Entity MDBM | 60.70 | 46.76 | 53.73 | 51.64 | **41.46** | 13.64 |
| Entity MDAS | 87.80 | 32.46 | **60.13** | 51.83 | 32.46 | **22.76** |
| Context DAS | 51.12 | 63.51 | 57.32 | 59.18 | 43.50 | 20.69 |
| Context MDBM | 60.05 | 47.70 | 53.88 | 52.03 | 42.39 | 15.13 |
| Context MDAS | 83.01 | 48.16 | **65.58** | **60.36** | **47.93** | **32.01** |

These are the three methods that matter for the ranking change. The local check compares all seven, including PCA, SAE, RLAP and DBM. Scores use unrounded intermediate means of the displayed cells. At 65% on Entity, DAS wins by about 2.01 points, while on Context MDAS still leads DAS by about 1.18 points. Holding fitted methods fixed, let w be the Cause weight. With Δ denoting MDAS minus DAS, their score difference is ΔI + w(ΔC−ΔI). It changes sign at **w≈.5970** on Entity and **.6750** on Context. These breakpoints are sensitivity calculations on fixed, balanced-score-selected fits. They do not predict the result after retuning the objectives.

**The strongest reversal.** Let each attribute be evaluated on whichever of its two tasks has lower success, then apply the same type weights. On Entity, MDBM beats MDAS by 9.00 points despite trailing the balanced average by 6.40 points. The differences in minima, by type in table order, are +.43, +5.26, +18.25, +10.73, +10.33. All five have the same sign, so no change in **type** weights alone removes the MDBM-over-MDAS ordering if the original within-type means are retained. Rounding each input by up to .05 points can change a difference by at most .10, insufficient to undo any of the five. On Context the ordering reverses. This is a decision sensitivity, without a significance claim.

**A subtle aggregation error.** Min of the two aggregate means gives 46.76 for MDBM Entity, whereas averaging the within-attribute minima gives 41.46. The former lets a strong attribute compensate for another before applying the bottleneck. If one adversary chooses the test globally use the former. If it can choose after seeing the attribute use the latter. Neither is the rate of simultaneous success.

**A common-pair claim requires new records.** For a hypothetical matched evaluation whose per-attribute marginals are the printed percentages, choose one comparison attribute according to the benchmark weights. With two binary successes, their joint rate is between max(0,I+C−100) and min(I,C) within each attribute. Average those endpoints to obtain L and U. Entity MDAS could achieve 22.76–32.46 and MDBM 13.64–41.46. Maximizing the lower bound chooses MDAS, while maximizing the upper bound chooses MDBM. The intervals overlap. These are sharp for unrestricted couplings with those marginals, and never an observed success interval or confidence interval. The benchmark averages over different prompts and possible other attributes. If re-pairing changes the selection or weighting, even those hypothetical marginal constraints need rechecking. Requiring **every** other answer to survive is a stronger target still.

**Worked blind transfer.** In the Entity verb row the MDAS Iso entries for definition, past tense, pronunciation and singular average to 90.225, while their Cause entries average to 8.8. Each Cause is the smaller number. Its four-attribute mean joint upper bound is therefore 8.8 despite a nearly 50-point balanced score. A memorized rule that an approximately 50-point result signals two middling abilities fails. For the new task, hold out entity identities and wording together. Require each proposed patch to move the intended target and retain one preregistered other answer on the same entity–donor pair, with a second score for retaining all. Include self-patches and a full-state transplant. Verify that donor and base actually disagree on the attribute whose transfer is required. Report opportunities and failures of the natural endpoints separately. Fit and tune on disjoint families. Pair on identical eligible cases and resample base and donor identities with template families, with independent training seeds for procedure claims. Retire a selective-transfer claim if the intended improvement comes entirely from no-change cases, if the sham passes or if the comparison endpoint fails a prespecified equivalence margin.

**Check your reasoning.** Reconstruct a published result faithfully, change one assumption, and explain precisely what changed. Which observations would count as an error in the original work?

</details>

## A challenge for the author after the three short challenges

Write down the cheapest observation that would turn your favorite explanation into your least favorite. Answer once for the restricted attention sweep and once for subspace patching. Use [the attention defense](06-Tiles.md) and [the patching dispute](07-Dispute.md). A perfectly reproduced endpoint can leave a family of explanations. The best next measurement is the one on which they disagree.

**Practical pass rule.** Six diagnostic points alone are insufficient. Answer one previously unopened problem from each of the two defenses, including its non-compensable criteria. Return later to the **other** version without looking at your earlier numbers. When the arithmetic passes but the interpretation fails, redraw the exact causal path from intervention to readout and annotate everything held fixed. When the algebra fails, construct a two-coordinate instance, solve it by hand and use the offline code only afterward. If the experiment fails because no observation could reverse the preferred interpretation, write a rival that fits the existing data and a new test that separates it. Scores are feedback on specific skills and carry no promise of expertise.

**Extraction protocol.** The linked calculation retains sufficient statistics for all seven methods from the v2 paper tables, plus the synthetic checks from A and B. To independently re-extract from Table 6, take alternating attribute values I then C, omitting the last three summaries. For each type sum 10×I, 10×C, 10×min(I,C), 10×max(0,I+C−100) in that order. Keep the 6/5/4/4/4 weighting. Compare against both printed summary columns and Table 2. The canonical arXiv PDFs opened with v2 and v4 in their first-page headers. Explicit version-suffixed PDF URLs failed in this environment. The two independent defenses include separate sources and tests.

<details><summary>Recompute the aggregate audit, residual interaction and local rank</summary>

[Local calculation · diagnosis.py](../Checks/diagnosis.py)

</details>

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
