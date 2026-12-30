# 02 · The worked audit

**Answer key for [the blind diagnostic](01-Blind.md).** Score before reading the published example.

<details><summary>Open the first worked solution</summary>

Six scenes switch from miss to hit. Ten remain in their original hit category. A scene can contribute +1, 0 or −1 to the accuracy change. One way to reconstruct the missing records is to allocate as many losses as possible to the six scenes before assigning any wins. Then reverse the procedure.

| Allocation | Group | Win | Loss | Right twice | Wrong twice | Net |
|---|---|---:|---:|---:|---:|---:|
| A | Newly hit | 0 | 2 | 4 | 0 | −2 |
| A | Other | 4 | 0 | 2 | 4 | +4 |
| B | Newly hit | 4 | 0 | 0 | 2 | +4 |
| B | Other | 0 | 2 | 6 | 2 | −2 |

Any five of the ten other scenes can be the persistent hits. The other five are persistent misses. Each allocation gives eight correct answers under the raw selector and ten under the new one. The range **−2 to +4** is sharp because there are only two losses and four wins to spend. The rates of change in the six scenes run from −1/3 to +2/3. Both scenarios improve aggregate accuracy by 12.5 percentage points.

**Reusable derivation.** Think of filling a box of size m from a population with W wins, L losses and T unchanged verdicts. For the maximum, place min(W,m) wins first. Only max(0,m−W−T) losses are unavoidable. Reverse wins and losses for the minimum.

- Lower bound = max(0,m−L−T) − min(L,m).
- Upper bound = min(W,m) − max(0,m−W−T).

If m=0 both give zero. If m=W+L+T both give W−L. These are logical bounds on the observed panel. More repetitions of an analysis of the same margins cannot narrow them.

An adequate signed integer is the sum of new correctness minus raw correctness over newly hit scenes. Equivalently, recover that sum over the complement and subtract it from +2. This suffices for the descriptive sign. It cannot separate the marker from accompanying changes in scale, occlusion and competing objects.

**A premise can contradict the panel.** Equal outcomes whenever hit status stays fixed would put all six verdict flips in the six newly hitting scenes, forcing a net +2. Adding the rule that gaining a hit never harms makes the two losses impossible, since no hits are lost. Drawing a causal conclusion from those joint premises would be a mistake.

**Decisive next comparison.** On unseen scenes, render matched windows at fixed location, scale and output resolution. Hold the distractor and crop border fixed, reverse which marker is relevant with the query, and independently reveal or mask the diagnostic mark. Counterbalance answer codes. Keep all versions of a scene together in resampling. A selector advantage that follows the border with diagnostic pixels removed weakens a marker-specific account. A matched visibility effect still would not locate a particular attention head.

</details>

## A real paper under independent criticism

[Zhang et al., preprint v2](https://arxiv.org/abs/2610.15855v2) reports a comparison of raw and cleaned attention maps for selecting a second crop. The accessible [PDF, Table 4](https://borowiecki.dev/pdf/2610.15855#page=9) and [Tables 14–15](https://borowiecki.dev/pdf/2610.15855#page=26) give the intervention, coverage, target-center hits and discordant answers. The following is an independent critique and a proposed defense. Neither passage is a quotation from peer review.

**Criticism.** On V* with Qwen3-VL Thinking 4B, 13 wins against four losses give a positive net result. On the 125 triggered questions, 111 cleaned hits versus ten raw hits look persuasive. Yet a hit is a geometric event, and a window may include useful evidence even if it misses the center. How do you know that the positive net result comes from the newly hitting windows?

<details><summary>Steelman the result, then decide which claim survives</summary>

**Answer for the authors.** The policy question is meaningful by itself. Keeping the answer model and trigger fixed while changing where it looks gives a paired comparison. Nine additional correct answers among 191 questions is about 4.71 percentage points. The comparison can support a local improvement in the observed sample without identifying the causal contribution of the target center.

**Stress test.** Here the two hit sets can overlap on zero through ten questions. There are 101–111 newly hitting windows. At most 17 questions change correctness in either direction, so at least 84 newly hitting questions retain their binary verdict. The newly hitting subgroup's net can run from −4 to +13. Assuming that all raw hits survive still allows those extremes. The paper's equality on untriggered questions gives no guarantee that a triggered miss preserves the unassisted verdict.

**Quantify the fragility.** The [paired counts](../Notes/16-Crops.md) also give 11 cleaned wins and six cleaned losses against base. Under an extra assumption that every miss preserves the base verdict, raw accuracy of 153 versus 157 base forces at least four raw hits to be spoiled base successes. Only six of ten raw hits remain available for the eleven clean gains over base. Thus at least five gains are on new hits. Subtract at most four losses for a lower bound of +1. One harmful raw miss frees a slot, and a zero net becomes possible. The full audit gives an explicit allocation.

**A defensible revised claim.** “Under this trigger and decoding procedure the cleaned selector produced nine additional correct answers on the 191 V* questions. Its crops more often contained a target center. The aggregate records leave open whether the newly hitting crops contributed a net benefit.”

For exploratory selection over all 28 reported raw comparisons, the two-sided exact p≈.0490 for this row does not survive Holm correction. That family is a sensitivity choice. Neither the unadjusted test nor the corrected one links the two tables.

</details>

## Score out of ten

| Points | Evidence already present in your answer |
|---:|---|
| 1 | Correct six-scene subset and signed target |
| 2 | Lower and upper bounds, one point each |
| 2 | Feasible allocations satisfying all four outcome counts, one point each |
| 2 | Separates equal-status invariance from the no-harm restriction and spots the contradiction |
| 1 | Sufficient signed statistic and the residual causal ambiguity |
| 2 | A discriminating matched test plus correct uncertainty unit and a failure criterion |

**Repair before moving on.** For a counting error, change the hit counts to one raw hit and 16 new hits, all raw hits retained. Repeat with m=15 and the four correctness totals unchanged. You should be able to remove one win or one loss, giving +1 through +3. For an assumption error, write the four possible hit transitions and rule out verdicts cell by cell. For an inference error, describe a useful crop that omits a target center and a useless crop that includes it. If you got 9 or 10, derive a case where bounds alone establish a positive sign.

[Continue to transfer](03-Transfer.md)
