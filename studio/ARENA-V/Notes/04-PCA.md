# W17b · Two ways to choose a basis

**First predict a control.** Work through the fixed-count bound and distortion calculation after you write down your prediction. [Recompute](../Checks/pca.py)

**Recompute**  [replay.py](../Checks/replay.py) · [audit.py](../Checks/audit.py)

## W17b · A change in the basis can come entirely from the means

**Compare the data sources.** In [B04 README, W17, second exercise after `--more-text`, rendered 494](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/README.md) the score has already been revealed. Use the extra fitting data to propose a control.

> What fixed-volume comparison would make you retract a repetition effect?

**Predict before opening.** Suppose a gain follows the PCA projector even when you exchange the two reconstruction centers. Could that gain still arise entirely from a difference in corpus means? Could two projectors meet exactly the same total squared-error budget yet disagree on all 23 scored predictions?

<details><summary>One construction answers both questions</summary>

**Inspected.** [W17b.py at 4d49602](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/w17b.py) fits PCA around a pooled mean (`rival`, rendered 1089–1106). Its variable `saved` accumulates retained energy despite the inline description, and `missed` computes residual energy. `Test.words` includes all 48 post-initial states per list. `Test.right` scores the 23 predictions at zero-based indices 24–46 in that array (1128–1151). The broad distortion budget in `experiment` (1258–1274) is legitimate for compression. It leaves distortion at the scored positions unidentified. The fixed-216 comparison itself holds count fixed and has unequal list errors.

**Constructed counterexample.** Use the [saved fit sizes](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/dd3f85c04180c8a18fc1dc3437e52f8045f2f2f8/research_track/blocks/B04/results/W17b.json), PCA → states. Repeat all four sign combinations (±2, ±1) equally to get 3,048 page states. Add 1,536 states with the very same distribution translated up by four. Both within-source covariances are diag(4,1). The added fraction is p = 64/191. Pooling creates extra variance because the source means are now separated. For mean difference d, the extra term is p(1−p)ddᵀ. The y variance becomes 1 + 16p(1−p) ≈ 4.565 and overtakes x. The leading axis flips. At either pure-source limit the extra term disappears. Adding 1,536 more balanced page states instead leaves x on top.

Use one artificial test list. For each of 23 signs s alternating between +1 and −1, insert (−s,4s) at a scored position and (4s,−s) at an unscored one. Fill the two remaining positions with zeros. Predict s by the sign of 2x+y after retaining one axis. At reconstruction center zero the results are

| Axis kept | Squared error on scored states | Error on other states | Total | Correct |
|---|---:|---:|---:|---:|
| x | 368 | 23 | 391 | 0/23 |
| y | 23 | 368 | 391 | 23/23 |

For x the score is −2s. For y it is 4s. Moving the reconstruction center to (0,4p) changes the former to −2s+4p, still wrong since 4p < 2. The latter is unchanged. The accuracy difference follows the projector under both centers even though **all** the change in covariance came from the means. Equal distortion here applies at center zero only. No GPT-2 outputs were generated.

**Decisive comparison.** Freeze 216 and the reconstruction center. Using only fit data, subtract each source's own mean before pooling, then compare that projector with the ordinary pooled one. Restore just the between-source term and check recovery of the original covariance. Specify a tie rule at the cutoff. If the separately centered fit retains the gain over pages alone across independent refits, a pure between-source explanation fails. If the gain vanishes, within-list structure alone is insufficient in this contrast. A mean difference may itself carry useful information. For the original question, freeze the page set and add 32 fresh prose sequences with 48 usable states each, matching position and token policy. Predict a smaller gain under list specificity. Withdraw that claim if the prose gain matches the list gain within a prespecified equivalence margin. Keep the order control. Report distortion separately on the 23 scored and 25 other states, with whole lists and page families paired. Freeze any new rank on calibration lists. Use these diagnostics after recording your prediction.

</details>

<details><summary>Finite-panel stress test · How much can selective reporting hide?</summary>

At 216, any nine of the same 32 lists still favor the mixed fit in aggregate. The omitted 23 can account for at most 529 of the 537 net additional correct words, leaving at least eight. More generally the lower bound for n retained lists is max(−23n, 23n−199). It is sharp from the two totals alone. Four (23,0) lists, one (1,9) and 27 (0,23) meet 93 and 630. The worst eight total −15. This witness imposes no published interval constraints.

On the same [saved rows, rendered 1364–1448 and 1795–1879](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/dd3f85c04180c8a18fc1dc3437e52f8045f2f2f8/research_track/blocks/B04/results/W17b.json), every subset of three or more aligned pages pays a positive mean KL cost. The three smallest differences sum to −23+15+30 = 22 thousandths, safely above the three-thousandth rounding allowance. Two pages can reverse the sign. Both statements concern fixed fits and intact subsets, with no refitting, arbitrary weighting or extrapolation to new texts.

</details>

## What the released counts force

**Prediction before inspecting the answer.** One PCA basis is fitted on other course passages, the other on those passages plus other word lists. Both retain 216 directions. Could list accuracy go from 12.6% to 85.6% because a handful of lists became easy? Which basis would you choose if the job were preserving the next-word distribution on ordinary course text?

<details><summary>Answer from the saved data, with sharp limits</summary>

**At least 24 of 32 lists improved. At least 16 gained 12 or more correct predictions out of 23.** The page distribution pays a cost. In file order, the mixed fit increases page KL on 11 of 12 texts. These are simultaneous findings on different tasks.

[W17b.json, dd3f85c](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/dd3f85c04180c8a18fc1dc3437e52f8045f2f2f8/research_track/blocks/B04/results/W17b.json) supplies the raw arrays under PCA → our pages → same error on the pages and PCA → our pages and other lists → as many as from our pages alone. [W17 and W17b, 4d49602](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/README.md), from “We score 23 next words” through the --more-text command, supply the denominator. [The actual scorer](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/w17b.py), Test.right, on_both and experiment, uses one repeated test panel for the two fits and compares the second pass at equal list length. “Same error” concerns squared reconstruction error. The KL and right-word scores are separate outcomes.

| Saved row | Fit states | Numbers retained on lists | Variance explained, lists | Right words | Mean KL on pages from displayed rows |
|---|---:|---:|---:|---:|---:|
| Dictionary | separate training | 62 on average plus indices | .634 | 599/736 | .358333 |
| P, page fit | 3,048 | 216 | .308 | 93/736 | .327333 |
| M, mixed fit, fixed count | 4,584 | 216 | .594 | 630/736 | .390750 |

For a displayed proportion r, intersect [736(r−.0005), 736(r+.0005)] with the integers. Each set is a singleton. The net gain of 537 correct predictions is 72.962 percentage points. Even 23 perfect recoveries from zero give only 529. With at most 15 lists gaining at least 12, the maximum would be 15×23 + 17×11 = 532. Separate allocations attain both bounds at the reported margins, given below. They need not be the same allocation. Individual winners, actual paired intervals and performance under another fit remain unknown. The net gain allows up to 93 newly wrong words. This also explains why pairing is still worth saving despite such a large effect.

In thousandths, M minus P on the same twelve texts is **93, 91, 45, 114, 146, 45, 30, 44, 15, 101, 60, −23**. Sum 761, mean .063417. Leaving one text out gives means from .05591 to .07127. Against the dictionary, P and M each have lower KL on six texts. Their **mean** advantages have opposite signs. The file's separate M mean (.391) less dictionary mean (.358) gives .033. The per-text rounded rows give .032417. This is compatible with ordinary rounding. Do not repair the file or subtract two marginal interval endpoints to obtain a paired interval.

**How much survives a lost join?** Even after independent sorts, every M order statistic exceeds the corresponding P value by at least .012. Thus every empirical quantile using a common order statistic or interpolation is higher for M. Any strictly increasing transform averaged with equal weights also ranks M worse on page damage. This conclusion survives any re-pairing and nearest-.001 rounding. The 11/12 claim needs the join. Exact enumeration by subset recursion gives **5 through 12** strict increases over all bijections of the displayed rows. For example, putting M in one-based order 1,2,4,8,3,5,6,7,12,9,10,11 yields only five. These are logically possible corrupt joins, with no probability attached. The actual experiment reuses a single pages object. There is no evidence that a corrupt join happened.

</details>

**A second pass.** Try the five-list question after your fixed-volume forecast. Include the cost of indices, the original prediction and the trade-off on ordinary pages.

**Best rival and a matched experiment for the answer key.** More states could help. Also, the repeated-list task may benefit specifically from the geometry of repetition, the position distribution or a changed mean. The README already tells students about the first confound. A concrete comparison keeps the 3,048 original states, then adds exactly 32 disjoint sequences contributing 48 post-initial states each, either contiguous prose, repeated lists, or a control using the same two copies of the words but independently scrambling the second order to remove the exact repeat. Fix positions, boundaries, model, layer and input token policy. Compare the three 4,584-state fits at 216 on identical test IDs. Include the 3,048 baseline. A prose addition matching the list gain weakens list specificity. A scrambled addition matching the repeated arm weakens exact-order repetition. If feasible in later research, cross each fitted center with the other projector using μ + Π(x−μ). The reconstruction difference at fixed Π is (I−Π)Δμ. With fixed μ it is ΔΠ(x−μ). An effect that follows the center alone cannot identify a change in the leading subspace. Refit across independently sampled fitting corpora before claiming stable learning. Within fit, pair by intact list and source passage, group overlapping passages by page family, keep lists separate from pages. These are proposed tests, with no new runs required.

**Acceptance.** Your solution should reproduce the 537 net, 24-list floor and sign of page cost from printed precision, distinguish the fixed count from the condition-specific match, and allow the amount-only rival. Retire the bounds if the two compared panels differ, list lengths differ, or averages include weights that break integer recovery. No claims of population dominance. No assumption that 736 words are independent.

## A bound on the median

**Predict.** Do the 93 and 630 correct totals out of 736 force a double-digit median improvement? At 32 equal lists of length 23 they do. Sort the signed gains. Call the 16th and 17th a≤b. The sum cannot exceed 16a+b+15×23. With total 537, this requires 16a+b≥192. If a+b≤23 then a≤11 and 16a+b≤188, impossible. The conventional even-sample median is at least **12**. An attaining allocation gives 17 gains of 12, 12 gains of 22 and 3 gains of 23. Start the first 17 lists at sixteen 5s and one 10, the next 12 at three 1s and nine zeros, and the final three at zero. This also preserves both exact totals. The separate 24-list floor survives. The minimal median and minimal number of improving lists need not coincide. Lose pairing and the inequality holds for every bijection of these lists, but it no longer identifies individual beneficiaries. Reject this if list weights or panels change. Keep the 216-count comparison, matched state budget and center-versus-subspace rival. Independent fitted corpora, not words, govern a learning claim.

### W17b · A reversal hiding behind the fixed-count success

**Predict first.** More fitting data took the same 216 coordinates from 93 to 630 correct predictions. If we allow each method just enough coordinates to reach the dictionary's list error, will the new fit help both methods? Must any single word improve under one and deteriorate under the other if their aggregate signs differ?

<details><summary>Published outputs, identification and competing explanation</summary>

Directly reopened [W17b.json, dd3f85c](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/dd3f85c04180c8a18fc1dc3437e52f8045f2f2f8/research_track/blocks/B04/results/W17b.json), rendered 1449–1515, 1710–1776, 1884–1952, 1958–2023. Compare [w17b.py at 4d49602](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/w17b.py), Test.right, chosen_per_word, experiment PAID vs FIXED and per_word, rendered 1145–1151, 1168–1186 and 1224–1298. [README at 4d49602](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/README.md), rendered 406–430 and 471–496, gives 32 lists of 23 scored positions and the published teaching comparison. These are distinct pins. The same JSON did not reopen at 4d49602. No claim of byte identity or fresh replication.

| Rule fitted against aggregate squared error on lists | Pages only, k / explained / correct | Pages plus lists, k / explained / correct | Net |
|---|---|---|---:|
| Leading directions shared across positions | 422 / .634 / 614 | 245 / .634 / 658 | +44 |
| Largest absolute coefficients per position | 170 / .635 / 687 | 103 / .635 / 668 | −19 |

Nearest-thousandth recovery is unique at 736 positions. The per-word support can differ between positions, while its count is fixed across that panel. The mixed fit saves 177 or 67 values according to the rule. The change in correctness differs by **63/736 = 8.56 points**. The per-word rule still has more correct predictions under both fits. Do not present this as a reversal of the winner. Nor are these a common rate, equal harm, or a held-out choice of k. The test states participate in finding k for this descriptive match.

For each position call the changes X and Y in {−1,0,1}. Their difference sums to 63, so **at least 32 positions have X>Y**. Yet **zero** need have XY<0. Here are two exact witnesses. Digits are correctness in column order prefix pages, prefix mixed, per-word pages, per-word mixed.

| Purpose | Nonzero patterns and frequencies |
|---|---|
| Exactly 32 positions with different changes | 0110 ×31, 0100 ×1, 0101 ×13, 1010 ×1, 1111 ×613, 0011 ×42, 0000 ×35 |
| No position with opposite changes | 0111 ×45, 1010 ×1, 1110 ×18, 1111 ×595, 0011 ×28, 0000 ×49 |

The eight displayed prefix examples in JSON 2033–2049, 2112–2128 and 2171–2187 are consistent with one 00, two 01, one 10 and four 11. Both witnesses permit that. The code displays normalized token strings, so keep this as a sensitivity check unless IDs agree. Over all binary tables with the four means alone, 32–317 positions change differently and 0–117 change oppositely. Constraining the eight prefix examples lowers the first upper endpoint to 315. This says nothing about matching the per-list resampling intervals, which were not imposed.

**Counterstudy.** The 67 fewer retained coefficients could themselves explain the apparent loss. Determine every k on disjoint calibration lists. Cross fit corpus with support rule at a frozen k within each rule, then separately compare at matched total bits and at common calibration distortion. Match added training states, positions and order controls from the equal-state design. Hold the center fixed in one comparison. Use fresh lists and independent corpus refits, cluster page costs by passage family. Withdraw a general support-selection claim if the interaction vanishes under the frozen comparison. Missing denominators, changed scoring positions or incompatible snapshots retire the specific paired bounds.

**A correction to reading the earlier two lower bounds together.** At 216, if p lists improve and h of these gain at least 12, 537 ≤ 23h+11(p−h). For p=24 through 32 the sharp minimum h is respectively 23,22,21,20,20,19,18,17,16. Thus 24 and 16 are valid separate floors but cannot both be attained in one table. Fill high rows to 23, low positive rows to 11 and trim one high row by the excess. There is capacity for all 93 original successes without exceeding 23 on any list. The separate median floor of 12 stands.

</details>

### W17b · A worked answer to the existing index-cost question

**Predict.** Can keeping 97 out of 768 values cost *more* than keeping the same first 216 values every time? Can changing only the way the subset is serialized reverse the answer?

<details><summary>Wire format, a paper audit and a blind re-test</summary>

[W17 README, rendered 495–496](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/README.md) already asks about index cost. Add no question. The printed 70% is a count calculation, (216−97)/(216−46) on pages and (422−170)/(422−62) on lists. It is correct under that definition.

Assume shared bases, centers, k and quantizers. Charge q bits for each value including any sign. A fixed prefix needs no indices. An adaptive subset can send each index in 10 bits. Or sort the subset and transmit its rank in the list of all k-subsets, then send coefficients in sorted order. The latter needs ceil(log₂ binom(768,k)) bits for the support, 416 for pages and 581 for lists. This is the shortest **fixed-width** support field covering all subsets. The 24,576-entry dictionary uses 15 bits per index and a 15-bit active count. Treat 46 and 62 as rounded average counts, so the dictionary column is approximate. No index entropy estimate is assumed.

| Panel, q | Fixed prefix | Dictionary | Adaptive individual indices | Adaptive subset rank |
|---|---:|---:|---:|---:|
| Pages, 8 | 1,728 | 1,073 | 1,746 | 1,192 |
| Pages, 16 | 3,456 | 1,441 | 2,522 | 1,968 |
| Lists, 8 | 3,376 | 1,441 | 3,060 | 1,941 |
| Lists, 16 | 6,752 | 1,937 | 4,420 | 3,301 |

For pages the first comparison breaks even at q=970/119≈8.15. At eight bits it loses 18 bits and the packed version saves 536. At 16 bits the fractions of the dictionary gap closed are 46.35% and 73.85%. Packing only PCA illustrates a coding choice. It would be unfair evidence for a method ranking. Give both methods equally good support coders, count framing and amortized decoder storage, verify a round trip, then remeasure distortion and task scores after quantization on identical panels. Neither the paper nor this bit count establishes those task scores. At k=768 the rank field costs zero and individual indices are pure waste.

**New outside check.** [Ayonrinde, Pearce & Sharkey, v1, §4 Eq. 1 and examples p. 4](https://arxiv.org/pdf/2410.11179v1#page=4), visually checked in the [version-stamped PDF](https://arxiv.org/pdf/2410.11179#page=4). The [workshop record](https://openreview.net/forum?id=OvmW8HnGzK) and [archived workshop PDF, pp. 4 and 8, lines 120–128 and 273–280](https://openreview.net/pdf/32baaff1bcf12020116f64f9ef35a9c83ae5d820.pdf#page=8) locate the same example. These are versions of one source. This is an arithmetic qualification to an illustration, independent of the MNIST results.

For L active values, precision B and D coordinates the illustration uses L(B+log₂D). I get 65(7+log₂25000)=1,404.63 and 768×7=5,376, matching the first two rounded examples. For L=1 and D=50257^128 the same formula gives **7+128 log₂50257=2,005.98**, while the printed 13,993 agrees numerically with **7×128 log₂50257**. There is no need to multiply address bits by value precision in this protocol. A fixed-width address takes exactly 1,999 bits, plus seven for the coefficient. Even a literal one-hot value might be known and cost zero. This changes the ordering versus the illustrative dense cost, while leaving the illustrative SAE cheaper than that full-width one-hot code. Revise this diagnosis if a different charged representation is specified. The examples have different fidelity, and a hypothetical lookup table is enormous.

**The deeper design decision.** Suppose a deterministic causal network, known position i and a free shared prefix dictionary. Only the first i tokens identify that position's state. A position-specific address costs ceil(i log₂50257), so the average payload across i=1…128 is **1,014.805** bits including seven coefficient bits. This is now below 1,405. In a different protocol with shared executable model, sending all 128 tokens as one index once costs 1,999/128≈15.617 bits per position, plus replay compute. Neither scheme gives the receiver a human explanation. The choice of side information, random access, fidelity, decoder complexity and replay budget determines which comparison is fair. Lossless lookup of a deterministic state does not establish sparse structure in the data.

**Blind transfer.** A device stores one scalar with each chosen slot in a 64-slot sensor bank. Exactly eight slots per frame are used, against a fixed prefix of 14. Predict both rankings at six bits per scalar, then name one reason the same arithmetic would fail for a variable number of active slots.

<details><summary>Rubric, four points</summary>

 Prefix 84 bits. Individual indices 8(6+6)=96. Support rank costs ceil(log₂ 4,426,165,368)=33 so total 81. A variable count needs framing or a jointly decodable code. If the third point was missed, try k=63 with a known count. One missing index costs six bits, regardless of which 63 are present.

</details>

</details>

## 2 · Two routes by which the comparator moves

[Source, W17b at #507](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/w17b.py) gives a stronger diagnosis than the preliminary generic manifest proposal. See FIT_PAGES, FIT_LISTS, fitting_texts, fitting_states, experiment and main. [#507](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/507) merged the corrected explanation of the selected count. Keep it. The following tests concern different behavior.

1. **The evaluation size also selects the fit bank.** Predict whether changing texts from 12 to 13 only appends a test row. With prefix-stable windows, the 24 pieces selected by windows(texts + 24)[texts:] move from zero-based 12…35 to 13…36. Row 12 becomes a test item and 36 enters fitting. Even the original twelve evaluations can change because the fitted mean and basis can change. If windows is not prefix-stable, even that simple overlap calculation needs checking. Its implementation was not visible. The split design can be perfectly appropriate for disjoint samples. It does not isolate a test-size sensitivity study.
2. **The fixed count follows loop order.** Predict what happens for fitted_on=(LISTS,PAGES). The variable alone stores the first needed value and FIXED is added to later rows. Using the saved counts, the reversed order would give the pages row a comparator labeled as coming from pages alone with **244**, learned from the mixed fit's page error. The intended comparison instead gives the mixed row **216**. The inspected EVERY is (PAGES,LISTS), and main uses it for --more-text or --save. No released score is shown wrong. This concerns custom calls. Reject a noncanonical input explicitly or bind the source by name. A duplicate fit name can overwrite a keyed result and an unknown name takes the non-PAGES branch. A name typo should never silently label a different experiment.

**Maintainer check if custom runs are supported.** At research_track/blocks/B04/w17b.py, W17b fitting_texts and experiment, replace reliance on a row total or loop position as proof of the same experiment with a named fit record. Keep the existing default. Test the order reversal against the canonical invocation using the same two fits, same 216, identical split, positions and evaluation IDs. Accept equal named values or an explicit unsupported-order error. A study that claims to enlarge only evaluation must leave the fitting IDs and center/projector fixed and use a new disjoint evaluation source. A joint refit should get a distinct run label. For a strict replay fail a shuffled output ID even if sorted scores and exact means match. If the public API guarantees only the existing CLI, downgrade the order issue to a documentation test. Deterministic fixtures have no sampling uncertainty. Generalization still requires the units above. No student-facing task.

### A boundary the current check cannot express

**Predict.** The fit is centered at zero with distinct axes, fitted from (±2,0),(0,±1). The state is (1,1) and the dictionary returns the mean. What is the smallest admissible number of directions?

<details><summary>Zero, and why an apparently independent oracle can give one</summary>

In [rival and check_with](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/4d496024183f9ce116ef41e4544f53ebc8231b05/research_track/blocks/B04/w17b.py), the reference includes zero directions. Its residual sums here are 2, 1, 0. Budget 2 admits the mean, so zero suffices. The checker enumerates k=1…width and adds one to the number that fail. That gives one. At budgets 1 and 0 the answers agree at one and two. The tested seeds 0, 1, 47, 32 already challenge several plausible mistakes. This is a domain mismatch exposed by a constructed fixture, without any claim that a shipped seed failed. The strongest rival interpretation is a requirement to keep at least one direction. If intended, both reference and specification should enforce it. Otherwise count zero and test that the chosen reconstruction passes and its predecessor fails when it exists.

A distinct issue is cancellation. With the same basis and state (4096,1), a copy (4096,.5) allows .25 squared error. The true residual after the first axis is 1. Binary32 rounds 16,777,217 to 16,777,216, so subtracting the first energy can report zero and pick one direction instead of two. This was reproduced on a NumPy scalar calculation. Device reduction order and actual activations were not tested. Recompute the reconstructed residual on either side of the candidate in higher precision for boundary fixtures. The existing per-word routine already sums tails in double after squaring. Do not label every PCA result numerically unstable. If the cutoff crosses a tied singular space, compare reconstruction error and admissible subspace conditions before rejecting a different basis. A deterministic tie convention is needed for bitwise replay. For example, a two-dimensional isotropic fit and a state (1,0) permit equally valid leading directions that reconstruct either all or none of that state.

</details>

**Replace** a positive-only check of the minimal rank in the author validator with the same check over 0…width and the boundary triplet. Keep the in-place mutation guard and all current random cases. An explicit positive-rank contract supersedes this recommendation. The worked examples are exact tests, and confer no evidence about the prevalence of near-threshold inputs.

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
