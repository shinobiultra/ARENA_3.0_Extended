# Four transfers in unfamiliar formats

Optional, with separate examiner panels. Complete a pair before checking any answer. All numerical cases are independent exercises unless attributed.

These are new constructed cases intended for a first attempt without feedback. There has been no human administration. “Survives” below concerns whether an inference remains correct after the stated transformation. It does not report participant performance.

**1 · Instrument calibration.** A laboratory cycles four lenses and six illumination settings. Number both from zero. A fixed target has an unknown real score in [0,1] at each combination. For every cell you know its successor's score minus its own when both indices advance by one cyclically. Every recorded difference is zero. Every lens and every light has mean 0.5. Predict the sign of the improvement from (0,0) to (0,1). You can buy one more difference, to (0,2) or to (0,1), starting at (0,0). Which one tells you every cell's score? What changes if the sixth light is dropped and the entire experiment is rerun with a five-light cycle?

**2 · A compressed instrument log.** You are given four distinct, unit length sensor responses in the order (0.6,0.8,0), (0.6,−0.8,0), (0.6,0,0.8), (0.6,0,−0.8). The recorded output is (1.2,0,0). The instrument uses exactly two positive coefficients of one each. Can an auditor determine whether sensor one was active? The manufacturer offers either the pre-sum coefficients from the original run or the response to subtracting (0.6,0,0) from the sum. Which receipt is useful and what stronger claim remains open?

**3 · An allocation memo.** A field survey sometimes needs an identity, sometimes a color. Replacing a background hint with a foreground hint changes correct answers from 12 to 16 on 20 identity questions and 3 to 1 on four color questions. An automatic router sends 16 of the 20 identity questions and one of the four color questions to the foreground hint. The rest keep background. Future demand is 60% identity. Each of the original cases within a type is equally likely and keeps its routing decision and outcomes. A manager claims the routed policy must beat the all-background policy. Decide, give a worst and a best case, and request one signed integer that settles the sign at this fixed mix.

**4 · A precision contract.** A laboratory calls two assays equivalent only if its stipulated 95% interval falls strictly inside ±4 points. At 25 independent specimens the difference is zero with an eight-point half-width. Assume the projected half-width is 40/√n points. A manager orders 76 more specimens on the premise of 80% power. State the valid part of the request. For a fresh study, suppose the sample mean is Gaussian with known standard error equal to half-width divided by the standard-normal 97.5th percentile (approximately 1.96) and true difference zero. Calculate the probability of passing at n=101, then the first n attaining 80%. What property of a discrete outcome could overturn this probability?

### Examiner key, source ledger and remediation

<details><summary>1 · Instrument calibration</summary>

**Undetermined.** Two instruments report 0.5 ± 0.1(−1)^(i+j), taking the plus sign in one instrument and the minus sign in the other. The successor preserves parity. Every row and column has equal counts of the two states. A one-light move changes the score by −0.2 or +0.2. A two-light move stays within the same orbit and tells us nothing new. The one-light measurement links both orbits and the overall mean fixes the final offset.

**Derivation.** Each step advances both coordinates. The first return takes lcm(n,m) steps, so there are nm/lcm(n,m)=gcd(n,m) disjoint cycles. A complete set of differences along a cycle determines its scores up to a constant by accumulation. Every row and every column contains the same fraction from each cycle. Their means therefore remove only one of these constants. With four by six settings, rank is 23 on 24 unknowns, unchanged by (0,2) and raised to 24 by (0,1). Four by five is already connected. A proof that every row has been visited is weaker than a proof that all levels are linked. Before fitting, check that signed changes sum to zero around a closed path. In noisy data a single bridge is vulnerable to drift. Replicate independent bridges and hold out a path for a closure check.

**Transfer and falsifier.** The continuous mirror-dose example is a family of disconnected pairs. Denser measurements along the same involution leave a common term per pair. This discrete example tests whether the learner can replace “odd part” with a more general statement about missing links. It is different from the earlier surname exercise, where the cycle was used to cancel a proposed additive nuisance. [Jiang et al., Statistical Ranking and Combinatorial Hodge Theory v2, Definition 2.1, Eq. 6, p. 8](https://arxiv.org/pdf/0811.1067#page=8) gives the underlying difference operator. The cyclic grid, row-mean result and examples here are local derivations. A nonzero cycle sum under exact arithmetic falsifies the premise of one stable scalar per cell.

**Score 0–4.** Give one each for an explicit sign reversal, the component argument, the useful bridge with offset fixed, and the five-light result. If stuck, first label just the orbit of (0,0). Re-test on six lenses and nine lights. Nullity after means is two. Two links connecting the three residue classes are necessary and sufficient. Repeating one link more precisely does not supply the other.

</details>

<details><summary>2 · Compressed log</summary>

**Ask for the coefficients.** Both (1,1,0,0) and (0,0,1,1) reconstruct the same output exactly with equal nonnegative sparsity and equal coefficient sum. The two supports are disjoint. Both possible first-axis deletions yield (0.6,0,0). A trustworthy pre-sum record identifies the code used by that implementation. It does not show that the code is uniquely determined by the output, or that the physical phenomenon has that unique decomposition.

**Harder counterexample for the research appendix.** A reviewer says unit normalization, no nearly duplicate vectors and a low mean spectral penalty fix the ambiguity. Take an even m=2k. Let a indicate the first half, b the other, s=a−b, and let J be the all-ones matrix. Define

$$D=\sqrt{m/(m-1)}(I-J/m)\,\mathrm{diag}(s).$$

Each column has unit norm. Every off-diagonal absolute cosine is 1/(m−1), no matter which pair is chosen. Yet Ds=0, hence Da=Db. The null space is exactly the line through s. Every exact representation is a+t s. Nonnegativity requires −1≤t≤0. Both endpoints are k-sparse, all interior points have m active entries, and all have the same L1 norm k. The ambiguity survives choosing the sparsest nonnegative exact code and imposing a coefficient-sum tie-breaker.

The Gram eigenvalues are one zero and m−1 copies of m/(m−1). Mean squared deviation from one is 1/(m−1). At m=100 this is **0.010101**, while the worst deviation is **1**. A small average can coexist with complete loss of one direction. For a full-rank stress test append hI below D and normalize by √(1+h²). At h=.001 the smallest singular value is about .001. The two codes are distance ten apart, but their reconstructions differ by about .0100. Each is within 0.10% relative error of the midpoint at m=100. Exact uniqueness after the perturbation does not give a stable estimate at arbitrary measurement precision.

**What would settle a particular claim?** For two proposed codes whose union of supports is U, restrict D to those columns. If both reconstruct the same state to norm error at most ε, then

$$\sigma_{min}(D_U)\,\|a-b\|_2\leq \|D(a-b)\|_2\leq2ε.$$

Here the minimum gain includes zero for a nontrivial kernel, even when a rectangular SVD routine returns only its positive singular values. A positive measured lower bound limits disagreement for those two supports. To make a uniform claim cover every admissible union or give a distributional argument. On held-out word families, retain the actual encoder outputs and reconstruction residual, compare similarly accurate sparse recodings with frozen dictionary, and report how much the identity of the credited carrier can vary. Repeat independent training seeds separately for training claims. The constructed ambiguity cannot establish ambiguity in a given released SAE.

**Primary evidence and a correction worth studying.** [Nelson, Karaletsos & Locatello, Toward Identifiable Sparse Autoencoders, ICML 2026, v2 dated Nov 3](https://arxiv.org/abs/2605.31245v2), [Definition 3.3 and Eq. 6, p. 5](https://arxiv.org/pdf/2605.31245#page=5), explicitly distinguish the support-union property from a mean spectral diagnostic. Our full union violates the useful lower bound. If both endpoint codes occur with positive probability, their union has positive probability under independent pairing. The example is not a counterexample to their theorem. Do not equate this single-union number with their empirical regularizer over an entire dataset.

Read [Appendix A, p. 13](https://arxiv.org/pdf/2605.31245#page=13) and [Lemma B.3, p. 17](https://arxiv.org/pdf/2605.31245#page=17) before repeating the v1 proof. The authors report a post-acceptance revision to the diversity step. On an observed support S, having a rich pool of codes need not leave enough independent directions after additionally conditioning on the second encoder's support T. For a small witness use equally weighted (1,1), (2,2), (1,2), (2,4). The population covariance determinant is 5/32. The whole matrix has rank two. If the second encoder divides the first two from the last two, each conditional matrix has rank one. This illustrates the missing implication, not failure of the final result. The revised assumption includes a density lower bound on a positive-volume set. Four empirical points cannot by themselves certify that population assumption.

[O’Neill, Gumran & Klindt v2, §3.1](https://arxiv.org/pdf/2411.13117#page=3) examine a different question about how well a chosen encoder infers a code. [Chanin et al., §5.2, Figs. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/764ff7477b8e24dbe01531f6791e8bdf-Paper-Conference.pdf#page=6) explicitly study 1085 and 6510. Preserve the earlier 6.3 distinction. A fixed encoder can pick a determinate code, a chosen cut can be causally effective, and alternative sparse explanations of the same state can remain possible. These are three separate statements.

**Score 0–4.** One each for both codes, equal deletion, correct receipt and a limit to its interpretation. If the learner picks the intervention receipt because it is causal, have them compute the actual post-edit vector twice. Re-test on a perturbed dictionary with σ_min=.2 and ε=.01. Any two compatible codes on that support union differ by at most .1 in Euclidean norm. A learner who insists on permanent nonidentification after this change has overlearned the counterexample.

</details>

<details><summary>3 · Allocation memo</summary>

A tempting argument assumes that cases routed within each question type have the same average intervention effect as the full type. If that holds, the forecast is .60×.80×.20−.40×.25×.50 = **+.046**. This is an **expectation** if a fresh lottery samples the fixed quotas uniformly within each type. It is impossible as the value of the specified frozen router. If $i,c$ are the signed gains in counts on routed identity and color cases, respectively, the exact change is $(3i+10c)/100$. All attainable values thus lie on a one-percentage-point lattice. The single integer $3i+10c$ determines the sign for this mix. Moving to a new mix generally requires both counts.

| Routed subset | Baseline right on routed | Foreground right on routed | Contribution divided by all cases of type |
|---|---:|---:|---:|
| Identity, 16 of 20 | 8–12 | 12–16 | 0 to +.40 |
| Color, 1 of 4 | 0–1 | 0–1 | −.25 to +.25 |

For any type with N cases, q routed and C correct under a given policy, at most N−q of those successes can be outside the route. Hence routed successes lie between max(0,C−N+q) and min(C,q). With no restriction on overlap the endpoints for the two policies are jointly attainable. The worst change is **−.10**, the best **+.34**. In the worst case both policies get 12 routed identities right and only background gets the routed color right. For the best case foreground wins eight additional routed identities and one routed color. Unrouted outcomes can fill the printed totals in both worlds. Ask for the two discordant counts on the routed cases **within each type** on the same scenes. Include all route denominators and original pair IDs for uncertainty. One frozen router, no outcome-based retuning. Generalization requires independent new families.

**Why this is a genuine format change.** The input numbers are deliberately from [B12 W60.statistics, rendered lines 959–963](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json). Its existing equal-weight versus pooled calculation is already implemented, so exclude it as an improvement. The hidden decision here is who receives treatment. Even having a confusion matrix for a routing classifier and a correct population mix leaves the effect unidentified. This connects the newly localized crop analysis to a different decision problem. It is a test of transfer, not independent evidence about the crop mechanism.

**Further defense.** If the only policies are unconditional background and unconditional foreground, the advantage at identity share w is .7w−.5. Indifference occurs at 5/7. With w in [.60,.90] the advantage ranges from −.08 to +.13. Relative to the better *constant* policy for each mixture, a policy that independently chooses foreground with probability r has worst expected regret max(.08r,.13(1−r)). Its minimax choice r=13/21 costs at most 4.9524 percentage points, versus 8 or 13 for the deterministic choices. This assumes stable type effects and no routing costs. Mixing independently differs from targeting a selected subgroup. It is not a claim that randomization is desirable when better covariates are available.

**Score 0–4.** One each for the unverified independence step, the lower and upper constructions, and a sufficient statistic. If the learner gives +4.6 points only, hide the four unrouted identity cases and ask what remains known. Re-test at 90% identity. The same routed quotas allow −2.5 to +38.5 points although the two unconditional policies have a definite order.

</details>

<details><summary>4 · Precision contract</summary>

At 100 the projected half-width touches four. At 101 it is 3.98015 points. This correctly answers [B12 W59.statistics, rendered 921–926](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B12/weeks.json), which explicitly fixes the center and disclaims any guarantee. Treat 101 as a **fresh** fixed-size experiment for the operating characteristics below. Conditioning on the first 25 observed specimens and extending that same panel would yield another calculation.

A fresh interval fits if |estimate| < 4−40/√n in points. At 101 the estimate must land within about 0.01985 points of zero. For true effect zero and fixed Gaussian standard error 40/(z√n), the probability for n>100 is

$$2\Phi\!\left[z\left(\sqrt n/10-1\right)\right]-1,\qquad z=\Phi^{-1}(.975).$$

Thus it is **0.780%** at 101, 58.31% at 200, 79.89% at 273 and 80.10% at **274**. Replace z by 1.96 and the integer threshold stays the same. For true shifts of one, two and three points, the first normal-model totals reaching 80% are 367, 818 and 3,270. These figures assume the same known spread and a fixed design. They are not sample-size recommendations for the visual experiment. [Lakens, ch. 9, §9.1](https://lakens.github.io/statistical_inferences/09-equivalencetest.html) discusses interval inclusion in equivalence testing. A conventional pair of one-sided tests at .05 corresponds to the 90% interval in the usual symmetric setting. The exercise stipulates a stricter 95% interval. Do not switch conventions mid-answer.

**A falsification of overconfident planning.** Now let the three paired assay or language outcomes be X₁,X₂,X₃ in {−1,0,1}. A specimen contributes their mean. Put u=(.40/z)²≈.041651 in proportion units. Draw independent specimens according to either law.

- **A.** With probability 9u choose uniformly one coordinate and a fair sign. Only that coordinate changes. Otherwise all zero.
- **B.** With probability u all three change with one common fair sign. With probability 3u randomly permute (−1,0,+1). Otherwise all zero.

Both laws have identical coordinate marginals, mean vector zero and covariance **3u I**. For B, any pair's +u common-sign contribution is canceled by −u from the random permutation. Both specimen means have variance u. Their distributions differ. A changes the mean by ±1/3 with total probability 9u. B changes it by ±1 with total probability u. At n=101 the fixed-width pass condition admits only an *exact* total of zero in either law. Convolving the three-point distribution gives **6.481% and 20.051%** pass probabilities. The Gaussian approximation at this boundary is especially poor. At n=274 the two values are about 81.73% and 82.04%. The nominal-width intervals at 101 have actual coverage about 95.81% and 97.07% at zero in the two laws. These are exact operating characteristics of the same stipulated width rule, not exact confidence procedures for discrete data.

**What survives.** The point calculation of 101 and clustering by specimen survive. Even matching every first and second moment within a specimen does not determine the probability of passing a narrow discrete acceptance region. Ask for counts by signed specimen sum, or retain each language tuple to study further dependence. Use family-level simulations of the actual interval method if widths are estimated. Do not count extra languages as independent specimens.

**Score 0–4.** One each for the strict inequality and 101, the Gaussian pass condition, the 274 threshold and a concrete discreteness or dependence caveat. If the learner merely multiplies 101 by a safety factor, draw the allowed interval for the *center*. Re-test with a true two-point difference and 400 specimens. Half-width two leaves the mean at the acceptance boundary, so the Gaussian pass probability is about .49996, not .95.

</details>

**Try another case.** Use two cards on a first sitting. Pick the other domain for the next one. An answer key should accept any explicit countermodel meeting the constraints. Require the reason that would reverse a conclusion even after full numerical credit. For an uncontaminated later test, vary compartments and numeric values before exposing examples, withhold solutions and freeze the scoring criteria. Passing the repeated numbers in card 3 alone cannot establish generalization.

## Local checks

[Local calculation · defenses.py](../Checks/defenses.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
