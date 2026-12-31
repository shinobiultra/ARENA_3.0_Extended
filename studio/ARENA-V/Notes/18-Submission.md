# Submission review · A controlled visual intervention

Read after the [two-tile defense](../Practice/06-Tiles.md). This is a proposed study. The decision criteria are prospective, and the reported power applies to a particular primary test.

**Verdict.** No-go on submitting the claim “the sink carries a visual concept because increasing its key improved accuracy.” Go for a predeclared comparison of *where attention mass goes*, conditional on access to appropriate saved interventions or a separately authorized future study. The short-term deliverable is the mathematical counterexample and reproducible analysis of public counts. Neither establishes a new mechanism in a VLM. Prefer this frozen intervention over the width-by-training proposal for the first review because every treatment has a precise within-scene comparison. A claim about learning still needs independent fits.

**Predict before the derivation.** Add a constant to all clean attention logits of a head. Its unedited probabilities, head output and downstream computation agree exactly. With identical values and an identical key-scaling gate, can a helpful change become harmful?

<details><summary>Referee's counterexample · hold the clean function fixed, reverse the edit</summary>

Use reader A from the two-tile defense. Base logits are (ln 16, ln 4, 0, 0), values (½,0,0,0). Add ln a uniformly before the multiplicative gate, with a>0. The clean margin is 4/11 for every a. The full g=1 intervention leaves the sink and text keys unscaled and zeroes the two other visual keys. Consequently the weights before normalization are (16a,1,1,a). The edited margin is 8a/(17a+2). The sign of its improvement is the sign of 5a−2.

- At a=1 the effect is +12/209.
- At a=2/5 the effect vanishes.
- At a=1/4 the effect is −12/275. As a approaches zero the edited margin approaches zero. As a grows without bound it approaches 8/17.

[Clean invariance, Namazifar, Hazarika & Hakkani-Tür, v1, pp. 2–3](https://arxiv.org/pdf/2302.08626#page=2). In ordinary dot-product attention add the same vector b to every available key **after** position rotation and normalization. For a fixed nonzero query the extra dot product divided by √d is the same at each position. The same b preserves every other ordinary clean query row as well, though its offset can vary by query. Unequal key multipliers make the formerly common term position dependent. A bias added before rotation, per-position clipping, an unshifted extra softmax slot or scaling after normalization of the attention weights changes this reasoning. Changing the numerical softmax stabilizer *after* gating cannot produce the effect. Compare self-replays in the actual precision before interpreting a tiny difference.

This stress test presumes fixed memberships, scale factors and values. It is neither evidence that a learned gate failed nor a claim that arbitrary translations are obtainable by refitting the released weights. It defeats the inference that a group-scaled effect is determined by the clean attention pattern and values. It is also different from a value intervention or a fixed amount of redistributed mass.

**A better-defined experiment.** Let s and u be the original masses on sink and other image positions. Hold total visual mass and every within-group distribution fixed. Transfer d from others to sinks using factors (s+d)/s and (u−d)/u on their original probabilities, leaving all text untouched. Require positive group denominators and −s≤d≤u. Equivalently, on interior points, add the logarithms of those factors to the group logits. The new row already sums to one. The change in log sink-to-other odds at d=.10 in the oral example is log(65/32). This manipulation is invariant to the common offset. It measures the effect of replacing some other visual contribution by a sink contribution. There is no recipient-free effect of an attention share.

**Correction to scope.** I recomputed all eight rows of the earlier M,S,C table as exact fractions. They agree. The earlier real-network recipe needs an additional constraint. It is complete with a single sink, fixed relative text weights and a C that contains the full distribution within the other image positions. With multiple sinks, ordinary partial key scaling can change the relative weights *within* the sink group. For example, two sink scores (ln 9,0) have a 9:1 conditional ratio, which becomes 3:1 at half scaling. With projected values +1 and −1 their conditional contribution falls from .8 to .5 at fixed group mass. More generally store visual mass, sink fraction, and **three conditional vectors** over sinks, other image tokens and the complement. Retain the complement vector if the actual intervention changes it. Reproduce both original and gated endpoints before any hybrids. If a conditional group is empty, do not impute it. Factorial interactions in this reparameterization are not by themselves evidence for nonlinear neural computations.

**Precision amendment.** The extra +.10 row in the earlier oral identifies t under an exact linear reader. Since the coefficient on t is −.02, a margin error of ±.002 creates ±.10 uncertainty in t even if the earlier equalities are exact. A row concentrated on V would maximize |weight(V)−weight(T)| at one if arbitrary simplex rows were allowed. It is a poor proxy for a natural intervention. Prefer the actual transfer for the causal question and separate it from the best-conditioned diagnostic for recovering t.

</details>

#### A protocol worth defending, if run later

1. **Target and falsifiable forecast.** Use two benign colored tiles, a marker and an irrelevant patterned border. Hold the model, processor, resolution, head, query position, sink definition and answer code policy fixed. Name the membership source, e.g. encoder-defined positions as in the earlier [Choi et al. v4](https://arxiv.org/abs/2604.03316) discussion. A decoder key-alignment detector is a separate policy. I could reopen Choi's abstract, not the full v4 text in this analysis. My skeptical prediction is that a large localization change will often survive when a five-point benefit in joint correctness does not. This is a forecast, not an estimate.
2. **Control what is visible.** Sample independent layout families. Within each family reverse the marked color and answer mapping in a fixed four-rendering panel. Counterbalance marked side across families, use matched tile sizes and preserve text tokenization. Record a neutral-marker or hidden-target control to expose border and code shortcuts. Verify target pixels survive resizing. Freeze one site and sign using development families. Match a sham group on cardinality, clean mass, location relative to the marked tile and contribution norm as closely as possible without using test answers. Document unmatched sites.
3. **Paired intervention.** For the primary contrast choose a positive fixed d on development data, e.g. .02 of the row. At each eligible site use the same donor pool of other image tokens, excluding both designated and disjoint sham recipients. Reduce its mass proportionally by d, preserving its conditional proportions. Give d either to the sink set or to the sham set in proportion to the corresponding group's original weights. This shared-donor design differs intentionally from the two-group formula above. The two rows have equal total variation distance d from clean and identical donor depletion. Match the rest of the computation and recompute downstream. Lock masks and check no-op, sum, endpoints and common-offset invariance. Compare both against clean. A winning recipient can simply hurt less. If recipient norms differ, show an additional, separately named norm-matched comparison. Equal mass does not ensure equal residual change.
4. **Rivals with different observed predictions.** If the benefit comes entirely from suppressing a distracting donor, either recipient should help similarly. If additional sink mass specifically helps relevant evidence use, the sink should beat the sham and clean, follow the marker on reversal and lose its advantage when the relevant pixels disappear. If the gate acts through competition among non-sinks, the original scaling can help but the matched mass contrast can fail. If the result follows one code across semantic reversals, suspect response bias. If only a second crop helps, credit the external observation policy. A matched effect for one group can still reflect position or value alignment. Do not upgrade it to semantic storage or necessity.
5. **One primary endpoint.** One binary outcome per family per arm, equal to one only if all four predeclared answers are correct under the same decoding rule. Keep invalid answers as failures. Score full outputs under a frozen parser and separately report margins and forced-choice scores. For a policy evaluated over all sampled families, use identical clean fallback for both arms if either is infeasible on any member. Publish coverage, both eligible and policy effects, and one table of discordances. If testing only eligible families, change the target explicitly. Never count four correlated prompts as four independent trials.
6. **Decision.** Require the primary paired difference to favor the sink over the sham with a two-sided exact test below .05. Require at least +5 percentage points observed for a practical lead and improvement over clean as a separate gated secondary comparison before using “helps.” Test the secondary only if the primary passes, then require a positive effect and two-sided p<.05 there too. A positive primary with both arms worse than clean supports only relative preference. A nonsignificant difference is inconclusive unless a prespecified equivalence interval is met. Treat 5 points as a chosen threshold for this design. A point estimate of five is not a lower confidence bound of five. Reserve a new generator family for the transfer claim. Halt interpretation if the offset-invariant manipulation itself changes beyond numerical tolerance under a common key translation, endpoint replay fails, or a code shortcut accounts for the direction.

**Strongest sentence if those gates pass.** “Under this frozen head, task and decoding policy, routing a fixed mass from the same donor pool to the prespecified sink group increased joint family correctness relative to routing it to matched alternatives and to leaving the row unchanged.” Add the measured difference, paired interval, eligibility and tested renderer before publication. No such result exists for this proposal yet.

#### Power, including the cost of the rival

Let q be the probability that the two arms differ in family success, and Δ the absolute probability of a sink win minus the probability of a loss. These are unconditional under the planned sampling and fallback rule. Given m discordant families, wins follow a binomial with probability (q+Δ)/(2q) for independent identically sampled families. Under equal performance it is 1/2. For each m compute the two-sided exact rejection region, then average the probability of hitting it over m distributed Binomial(N,q). This integrates the random informative sample size. It assumes one fixed analysis, independent families, no reused templates connecting families, and stable sampling. Use a blocked design or independent generator-level replication if these fail.

| q | Power at N=200 | 400 | 800 | 1,600 |
|---|---:|---:|---:|---:|
| .10 | .543 | .874 | .995 | >.999 |
| .20 | .298 | .569 | .875 | .994 |
| .40 | .169 | .324 | .589 | .879 |

At a fixed true Δ=.05, a high discordance rate implies many gains and losses cancel, so the same net improvement is harder to distinguish. At N=800, q=.20 and Δ=.03 the power falls to .445. These are primary rejection probabilities **only**. They do not give the probability of passing the magnitude filter, second comparison and transfer. An illustrative 800 families may be adequate for the primary at q=.20 and inadequate at .40. If 1,600 genuinely independent families are infeasible and calibration suggests .40, retain the work as a sensitivity study. Do not fill the gap with repeated decodes of the same scenes. The code checks the 200-family, q=.20 case by a second exact enumeration.

## Referee amendment · Can the study actually earn the sentence?

Two changes belong in the proposed design before any run. The first removes a shortcut in a tile panel. The second sizes the two comparisons for the claim they jointly support. [Numerical audit](../Checks/camera.py) · [Blind defense](../Practice/06-Tiles.md)

### A test that both shortcuts must fail

**Predict.** Suppose the two tiles always have opposite colors. Can a system earn perfect four-rendering correctness without reading the marked color?

<details><summary>A benign negative control for the marker and a separate one for the color</summary>

Yes. Read the other tile and invert its color, then apply the answer code. Even reversal of the answer code cannot break that rule. A fixed-left reader can also pass every family whose marker stays on the left. Balancing the marker across families limits its average without showing use of the marker within a family.

Keep the primary panel frozen. Reserve the following three scenes, each under both code assignments, for a separate diagnostic. Randomize reflections and exchange the colors across independent families.

| Left | Right | Marked | Correct |
|---|---|---|---|
| Red | Blue | Left | Red |
| Red | Blue | Right | Blue |
| Blue | Blue | Left | Blue |

Rows one and two differ only in the marker. Any deterministic reader of tile colors and code alone must fail one. Rows one and three preserve marker, unmarked color and code. Any deterministic reader of just those inputs must fail one. All 256 binary truth tables of each kind fail the joint test. A reader combining both cues can still implement a shortcut that exploits the layout. Use a held-out layout for a transfer claim. Ensure the task permits equal-colored tiles and that the marker itself never depends on color.

For each family record whether the **intervention policy** changed its selected positions with the pixels or marker. If feasible, compare adaptive assignment to a preregistered position mask frozen across the three scenes, using the same feasibility rule and dose. If only adaptive selection works, attribute the effect to that full policy. The selector may supply information. A fixed position may cease to be a sink after a reversal, so this control tests reliance on adaptive selection, not the effect of an identical semantic group. The six diagnostic outcomes stay outside the primary score and give no extra independent families.

</details>

### A paired design can have 87% power and less than 52% chance of passing

**Predict.** At 800 independent families, with discordance .20 and a true net benefit of five points in each comparison, how often can the design satisfy *both* statistical gates including the observed five-point floor? Assume the technical checks pass. No transfer or marker result is implied.

<details><summary>A sharp lower bound without guessing the correlation</summary>

Let A denote the favorable exact test versus sham **and** the observed five-point minimum. B denotes the favorable test versus clean, whether or not it would be opened. For m discordances and w wins, A needs $2w-m\ge\lceil N/20\rceil$ as well as a two-sided exact p below .05. B needs the positive rejection tail only. The original power table gives the two-sided rejection probability before the magnitude requirement. At the true floor that extra requirement passes only about half the time, even in a very large study.

Assume independent identically sampled family triples with common clean fallback, and .20 unconditional discordance in each comparison. These are **sensitivity settings**. The first and second gains below are sink minus sham and sink minus clean, respectively.

| Families | True gains in points | P(A) | P(B) | Minimum P(both) | Upper limit |
|---:|---|---:|---:|---:|---:|
| 800 | 5, 5 | .5153 | .8746 | .4502 | .5153 |
| 1,600 | 5, 5 | .5108 | .9937 | .5076 | .5108 |
| 800 | 7, 3 | .9070 | .4449 | .4032 | .4449 |
| 800 | 7, 5 | .9070 | .8746 | .7931 | .8746 |
| 820 | 7, 5 | .9096 | .8828 | .8027 | .8828 |
| 900 | 7, 5 | .9190 | .9111 | .8371 | .9111 |

**Why the lower limit is attainable for the stated inputs.** Code each family's two differences as −1, 0 or +1. Both use the same binary sink outcome, so a win against one and a loss against the other are impossible. With the two marginal distributions fixed, the only choices in the difference table are how often wins coincide and how often losses coincide. The minimum occurs when *no* discordant families overlap. This is feasible because .20 + .20 ≤ 1 and no separate arm accuracies have been imposed.

To see why, hold all other families fixed. Both pass indicators are increasing in their own family's difference. Adding a win makes the favorable exact tail no larger, and removing a loss does the same. Moving probability from (+,0) and (0,+) to (+,+) and (0,0), preserving marginals, changes joint passage by the moved probability times the product of the two improvements from 0 to +. That product is nonnegative. The analogous move joining losses has the same sign because both changes are nonpositive. Apply the argument one family at a time. This also explains why multiplying the separate pass probabilities is unjustified.

At zero overlap, the first discordance count is binomial with parameters $N,q_1$. Given count $i$, the second is binomial with parameters $N-i,q_2/(1-q_1)$. Given both counts the wins in the two disjoint groups are independent binomials with the probabilities derived above. Sum their two pass probabilities multiplied together over the count distribution. The upper limit is the smaller marginal probability. When both gains and discordances agree, set sham equal to clean on every family to attain it. No sharpness is claimed for the other upper limits.

**Decision.** If the planning standard is at least .80 probability of both numerical gates across possible overlaps, reject 800 under the 7/5 assumptions. A prespecified 900 clears it. At 801 the minimum actually falls to .7818 because the required net count jumps from 40 to 41. Lock the sample size before examining any evidence. With gains 5/5, increasing 800 to 1,600 cannot rescue this design. Distinguish testing a positive effect from reliably demonstrating a practical one. A practical claim about a true effect exceeding five points would need an interval or test against that boundary. No conclusion here licenses a semantic or transfer claim.

</details>


## Cross-checks for the proposed study and the worked examples

[Local calculation · review.py](../Checks/review.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
