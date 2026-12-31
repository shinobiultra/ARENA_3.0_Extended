# V* · Do new hits explain the gain?

**Personal research challenge.** Give your initial verdict before opening either answer. These are inferences from a preprint’s reported margins. No causal mechanism follows from them alone. The v2 mirror was readable during the late audit. The final direct check could not reopen it. The numerical appendix preserves all Table 15 counts used here.

**Recompute**  [audit.py](../Checks/audit.py) · [review.py](../Checks/review.py)

**Predict first.** A cleaned attention map puts the center of the target inside the crop about 90% of the time versus 22% for its raw counterpart. It also improves overall accuracy. Must the questions whose crops newly hit the target account for any positive net accuracy gain?

<details><summary>Reveal the bounds and the witness</summary>

[Dengjia Zhang et al., Attention Sinks in VLMs Are Borrowed, Not Seen, v2, Oct 19](https://arxiv.org/abs/2610.15855v2). The versioned arXiv endpoint was inaccessible. I read the [PDF mirror bearing the v2 stamp](https://borowiecki.dev/pdf/2610.15855) including a visual check of [Table 15, p. 27](https://borowiecki.dev/pdf/2610.15855#page=27). See [§§4–5 and Table 4, pp. 8–9](https://borowiecki.dev/pdf/2610.15855#page=8) for the intervention and [Table 14, p. 26](https://borowiecki.dev/pdf/2610.15855#page=26) for trigger rates. The original [V* benchmark, Wu & Xie v2, p. 7](https://arxiv.org/pdf/2312.14135#page=7) independently describes the 191 images. Treat the newer paper as a preprint. This is a new cross-table inference rather than a model rerun.

The edit here affects a separate pass used to choose a crop. The answering model is unedited. At an entropy trigger it receives the window from the original pixels as a second image. The raw comparison gets the same re-look procedure with a different selector. The authors pair seeds and report identical untriggered behavior. A hit means a crop contains the center of a target box. It need not show all the evidence required for a relation. Do not transfer a result about this external selector to the internal reason the network answered correctly.

| V* Qwen3-VL Thinking | 8B | 4B |
|---|---:|---:|
| Triggered of 191, from 59.7%, 65.4% | 114 | 125 |
| Cleaned / raw hits among triggered | 103 / 25 | 111 / 10 |
| Correct, base / raw / cleaned | 151 / 155 / 158 | 157 / 153 / 162 |
| Cleaned vs raw wins / losses | 7 / 4 | 13 / 4 |
| Newly hitting target center | 78–89 | 101–111 |
| Newly hitting with unchanged binary correctness | **67–89** | **84–108** |
| Net correct gain inside newly hitting set | **−4 to +7** | **−4 to +13** |

Each trigger and hit count is unique at printed precision assuming nearest rounding and those exact denominators. If C and R count cleaned and raw hits among n triggered, their overlap lies between max(0,C+R−n) and min(C,R). Subtract the overlap from C. At most wins+losses can have changed correctness. The sharper upper bound for unchanged cases is min(new hits, n−wins−losses). For 4B this caps 111 at 108. These are counts of unchanged correctness, not proof the same string, computation or confidence survived.

**Witness for the surprising sign.** For 8B put all 25 raw hits inside 103 cleaned hits. Of 78 new hits, put all four losses there and all seven wins among the remaining 36 triggered questions. The net on newly hitting questions is −4 despite a total gain of three. Reversing the placement makes it +7. For 4B nest 10 in 111 and place 13 wins outside the 101 new hits, where 24 places remain. The script constructs examples preserving even the reported cleaned-versus-base wins and losses and equality off trigger. This refutes the implication using published marginals. It does not assert which placement occurred. A sharper phrase than “better localization caused the gain” is “cleaned selection improved the hit rate and net accuracy in these rows.”

**First artifact to request if the data become available.** For each model publish counts indexed by trigger, raw hit, cleaned hit, raw correctness and cleaned correctness, retaining the original scene ID, target multiplicity and sampling seed for uncertainty. Keep untriggered hits undefined. Include whether both windows were identical. This resolves the arithmetic attribution. It still cannot identify a causal effect of the hit indicator because the selected windows may differ in scale, context or distractors. Compare equally sized windows with a controlled relevant mark, matched padding, identical trigger state and a distractor reversal. Avoid letting the answer model see a different amount of evidence for unrelated reasons.

</details>

### V* · Which extra assumption buys a positive sign?

**Predict first.** A re-look that misses the center of a target is assumed to leave the base verdict unchanged. Under this restriction, does a positive net gain on newly hitting questions follow for either Qwen3-VL Thinking model? Can one exception undo the sign?

<details><summary>Sharp sensitivity analysis, with a witness</summary>

[Zhang et al., v2 preprint](https://arxiv.org/abs/2610.15855v2), reread via the [PDF mirror, intervention and Table 4 pp. 8–9](https://borowiecki.dev/pdf/2610.15855#page=8), [Table 14 p. 26](https://borowiecki.dev/pdf/2610.15855#page=26) and [Table 15 p. 27](https://borowiecki.dev/pdf/2610.15855#page=27). Same assumptions as the earlier referee report, including common trigger, identical untriggered answers, binary correctness, nearest rounding and common questions. Base means no re-look. The paper's untriggered equality gives **no guarantee** of equality when a triggered window misses. These restrictions are alternative hypotheses.

Fresh integer reconstruction kept every reported base, raw and cleaned accuracy and both paired win/loss tables. Each row of the optimizer represents a possible joint answer pattern with trigger and two hit flags. Each endpoint has a checked integer witness. Bounds condition on published margins alone.

| Restriction, applied separately | Net correct gain inside newly hitting questions, 8B | Same, 4B |
|---|---:|---:|
| No further assumption | −4 to +7 | −4 to +13 |
| No raw hit is lost | −4 to +7 | −4 to +13 |
| Every missed crop preserves base correctness | −2 to +7 | **+1 to +11** |
| As above but exactly one raw miss harms, all clean misses neutral | −2 to +7 | **0 to +12** |
| Equal hit status forces equal raw/clean correctness, gaining a hit never harms and losing one never helps | +7 | +13 |

**Prove the +1 without a solver.** For 4B the base gets 157 correct, raw 153, cleaned 162. Raw must spoil at least four base successes. Under miss neutrality those occupy at least four of just ten raw hits. Of eleven cleaned wins over base, all need a clean hit and at most six can overlap a raw hit, since each needs a base error. At least five therefore occur on new hits, where raw equals base. Only four cleaned losses against raw exist in the full panel, so the net there is at least one. For the upper endpoint, all new-hit gains are also among the eleven cleaned gains over base. On 8B the same reasoning does not force positivity.

**One exception with zero net on 4B.** Take 125 triggered of 191. Both selectors hit on ten. For seven of these, base and raw are wrong and clean correct. For two, base alone is correct. For one, base and clean are correct and raw is wrong. On 101 new hits put four clean-only wins, four clean-only losses and 93 all-correct. On 14 double misses put one raw-only loss and 13 all-correct. Of the 66 untriggered, 43 are correct and 23 wrong throughout. This gives exactly 11/6 against base, 13/4 against raw, 111/10 clean/raw hits and no net gain on the 101. One miss that changes a correct base answer suffices.

**Two checks needing no neutrality.** At least two of the thirteen 4B wins over raw restore an already correct base answer, because only eleven cleaned wins over base exist. At least two of the four 8B losses versus raw drop a raw-only correction, since only two clean losses versus base exist. In the last row of the table each model must lose at least four raw hits to explain the four losses. Zero lost hits and this pure helpful-hit story cannot both hold.

**Stop rule and minimal export.** For arithmetic attribution, append **base correctness** to the earlier joint export of trigger, both hit flags and both correctness indicators. Keep untriggered hits undefined. Retain scene IDs for grouping, ties, actual windows and seeds for diagnosis. A single discordance on a miss rejects exact miss neutrality, though it need not change the empirical sign. If two versions received the same crop and differ, check replay first. For a causal study use the matched benign windows and same seed, preserve scale, evidence and distractors, then reverse relevance on fresh scene families. A hit can change context even when a target center stays outside the window. An observed subgroup sum still does not identify a causal mediator.

**Independent table checksum.** Parsing all ten model rows recovered 1,997/1,181 against base on the first three benchmarks. The seven models with raw comparisons yield 46/27, 170/109, 198/141 and 552/416 by benchmark. Recomputing with a separate exact binomial-test routine gives seven nominal wins and two after Holm over 28. First three adjusted values .007519, .008187, .072417. The choice of family and within-scene dependence caveats stand. These totals count paired questions across models, never independent replications.

</details>

#### How many comparisons hold up?

I transcribed the **vs raw** cells of Table 15 for all seven models with a raw run on four benchmarks. No Gemma imputation. I used the two-sided exact conditional McNemar p-value, twice the smaller binomial tail on the discordant total, capped at one. The seven nominal wins in the text reproduce. For a reviewer treating the 28 cleaned-versus-raw comparisons as one family, Holm's procedure at .05 retains **two**, a sensitivity analysis chosen here. No claim that this family was the authors' prespecified target.

| Model and benchmark | Clean wins/losses vs raw | Two-sided p | Holm p |
|---|---:|---:|---:|
| Qwen3-VL-8B HR-4K | 40/13 | .000269 | .00752 |
| Qwen3-VL-4B MME-RealWorld-Lite | 118/68 | .000303 | .00819 |
| Qwen3-VL-4B HR-8K | 59/30 | .002785 | .07242 |
| Pixtral-12B MME-RealWorld-Lite | 152/107 | .006148 | .15370 |
| Pixtral-12B HR-4K | 60/34 | .009548 | .22915 |
| Qwen3-VL-8B HR-8K | 41/22 | .022575 | .51922 |
| Qwen3-VL-4B V* | 13/4 | .049042 | 1 |

The 8B V* comparison itself gives .54883. One extra loss on 4B V* would move .04904 to .09625. Do not pool all 966 wins and 693 losses as independent observations. A scene can recur across models or questions. Holm permits dependent tests but still needs valid marginal tests. If an image supplies several correlated questions, recompute at image level before inference. [Appendix B, p. 24](https://borowiecki.dev/pdf/2610.15855#page=24) discloses exposure to 30 V* images for the question-dependence sweep and a separate 60-image localization choice for Gemma. Neither makes this a fully fresh test across all systems. [Appendix C, pp. 25–26](https://borowiecki.dev/pdf/2610.15855#page=26) reports no always-trigger or random-time control. The raw comparison tests the selector conditional on that timing policy. It does not show that the timing policy is better.

**Counterevidence for the proposed internal study.** [Table 9 and Appendix A.9, pp. 21–22](https://borowiecki.dev/pdf/2610.15855#page=21) report Qwen3-VL-8B peak in-image sink attention .70, contribution-norm ratio .11 and output cosine .994 when omitting that contribution. Gemma-4-E2B shows .80, 1.07 and .02. These are different aggregation targets. A norm ratio can exceed one under cancellation. The authors report that proportional redistribution in two models increases target attention with flat accuracy. [Kang et al. §5.2, Eq. 4, p. 8](https://arxiv.org/pdf/2503.03321#page=8) redistributes to other image positions on selected heads. Neither an exact implementation match nor uniform cross-model failure follows. [Zhang Table 7, p. 18](https://borowiecki.dev/pdf/2610.15855#page=18) supplies a particularly useful control. In Pixtral the random-key comparator captures .64 under one convention and .01 with the edited axis put at the population median. Match background direction as well as norm. [Table 12, p. 23](https://borowiecki.dev/pdf/2610.15855#page=23) cautions against importing a “sink-free” label for a course-sized 2B model across input resolutions.

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
