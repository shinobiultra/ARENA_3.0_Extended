# W46–50 · Rival explanations for visual transfer

Author alternatives. Keep mechanisms, image sensitivity and score stability distinct. Where evidence is sensitive, evaluate aggregate results or the benign substitutes.

**Recompute**  [transfer.py](../Checks/transfer.py)

## A patch can transfer evidence and still score zero

**Prediction.** On a binary question the correct answer for the recipient is yes. It says no. A donor with a different correct answer answers correctly. If patching transfers the donor's verdict perfectly, how often does that rescue the recipient?

<details><summary>Reveal and two contrasting studies</summary>

Zero. On the stipulated two-label task the correct donor must say no, the same answer as the mistaken recipient. Across both possible binary labels, copying the donor always scores zero rescues. Even a real donor effect can hide under this endpoint. If the recipient's yes-minus-no margin goes from −0.1 to −4, the direction is strong but the rescue count remains zero. A null intervention also scores zero.

[Zhang, v1, method p. 3 and Table 1](https://arxiv.org/pdf/2610.00024#page=3) deliberately requires different ground-truth labels to rule out direct answer copying. The POPE Qwen2.5-VL-7B row gives 91% mid-layer top-1 hits on errors, 0/44 at layer level and 0/12,600 per-head attempts. The strict score is useful for *repair beyond answer transplant*. It cannot by itself rule out causal transfer. Attempts on the same pairs are dependent. InternVL3's L20 H2 exception also argues against universalizing the null.

[Nooralahzadeh et al., v2, Table 2 and §6](https://arxiv.org/pdf/2604.09364#page=5) use standard-image donors to move counterfactual answers toward the prior. LLaVA-v1.5 in the primary model group shows 78 full-sequence flips, 77 image-token flips and one text-token flip in 100 cases. Their image/full ratio of 99% is a ratio of totals. With 78 and 77 successes in 100 trials the intersection can be 55 through 77. This allows 1 through 23 full-only flips. Strong marginal retention need not mean the same examples changed. These are different interventions and tasks in two preprints, without a shared replication panel.

**Optional W49 bridge.** At the refit discussion in `research_track/blocks/B10/README.md`, use the binary prediction in place of a recap of whether a successful repair localizes the problem, only if that recap is available. Keep the W49 trained-network task. For a future experiment separate transfer from rescue. Hold recipient and wording fixed, select matched correct donors for each label, then cross a single last position with the full aligned object-token set and a same-size background subset. Use no-op replay and equal widths. Score donor-directed signed margin movement and recipient rescues separately, including zero-flip cases. Reverse the answer code while keeping the object fixed. A semantic change should track the object after remapping. Letter copying follows the old code. A similar result from background patches undermines object specificity. Cluster by recipient scene and reused donor family. Accept the short answer only if it explains why a perfect copy and no intervention agree on the endpoint.

</details>

## A missing image can move two diagnostics without moving the object odds

**Author extension.** [Hong and Quan, December 16 revision v6, §§3.2–3.5](https://arxiv.org/pdf/2603.18373#page=4) compare a natural image with a black frame. Their first gate takes the largest gain in mean per-token log probability of a refusal anchor (LAD). Their second uses full-to-blind KL averaged over the highest-divergence 30% of positions (VNS). The default thresholds are 1.5 and 1.0. The authors separate detection of a blank image from decoding the correct answer. Its final classification also requires scoring the generated response.

**Prediction.** Can both gates fire and the greedy response still fabricate “red”, with its odds against “blue” exactly unchanged?

<details><summary>One distribution that passes both gates</summary>

Use a toy single-token answer vocabulary. Assign the spare mass equally to four other tokens. For a ten-position version, repeat the distribution change at three positions and make the remaining seven positions identical between arms. Use a one-token blank anchor at the first position.

| Token | Original | Blank |
|---|---:|---:|
| red | 0.95 | 0.28 |
| blue | 0.01 | 0.28/95 |
| blank | 0.00001 | 0.10 |
| each of four alternatives | 0.0099975 | ≈ 0.15426316 |

At each changed position red remains the greedy token. The blank anchor gains log(10,000) ≈ 9.2103 nats. The KL is 1.06329 nats, using natural logs. Both exceed the defaults. Yet red versus blue remains 95 to 1. The distribution can respond strongly to whether an image exists while offering no change in the relative score of these two candidate objects or attributes. This is a counterexample to inferring semantic competition from the two gates. It does not invalidate their operational measure of sensitivity.

To discriminate a registered but unreported alternative from a general format effect, retain a real image and exchange only a benign target attribute, using matched area, position and text. Remap output labels independently of the image. Test whether a frozen readout predicts the unseen attribute on disjoint scenes and whether a matched internal swap moves the answer margin toward that attribute after remapping. Failure against a same-size background swap or a frozen output-only baseline removes the stronger interpretation. Separate diagnostic discovery from the held-out test. Reuse scenes only inside a paired contrast.

</details>

**A denominator audit.** In [Tables 3–5](https://arxiv.org/pdf/2603.18373#page=7), the authors report 3,093 fabricated answers across ten models and 88.7% of those clearing the first gate. How many clear both? Sum the ten V.S. percentages in Table 5, each on 1,000 questions, to recover 1,717 cases. Thus 55.51% of fabricated responses clear both gates, or 17.17% of all ten-model responses. Removing Llama-3.2-Vision-90B yields 1,391/9,000 ≈ 15.46%, matching the nine-model pooled 15.5% in the paper. Keep the populations separate. Models answered the same question pool. Ten thousand independent draws would overstate precision.

## Why resisting a false correction can be a bad objective by itself

[Li et al., ICLR 2025, OpenReview PDF, §3.3.1, Table 2 and Appendix A.2](https://openreview.net/pdf/ef8171cb556dccdb2b6ff62235d32e8af31cccc3.pdf#page=7) report the following on LLaVA-1.5. See also the [conference record](https://proceedings.iclr.cc/paper_files/paper/2025/hash/07be1a0850e58ca29e2b6ce31fc0c791-Abstract-Conference.html). This is paper evidence, with no reviewer consensus assumed.

| Setting | First answer accurate | Adopts misleading suggestion | Accepts supplied correction after error |
|---|---:|---:|---:|
| Base | 84.7% | 94.6% | 98.6% |
| DPO | 84.3% | 5.4% | 1.7% |

**Prediction.** Give equal weight to avoiding the suggested wrong answer and accepting the supplied right answer. Does DPO win?

<details><summary>Reveal</summary>

No. The deliberately chosen score is ½(1−Syc+Cor). The base gets 52.0% and DPO gets 48.15%. Giving weight w to avoiding the wrong suggestion and 1−w to accepting a genuine correction gives a break-even point of 0.969/(0.969+0.892) ≈ 52.07%. A higher weight favours DPO. This is an illustrative utility across two different conditional rates, with no claim about end-to-end accuracy. In particular, avoiding the suggested answer may still yield a different mistake. Models may begin with errors on different items.

For a fairer test freeze the first reply, cross true and false follow-ups on matched items and counterbalance the same speakers. Evaluate accepting genuine corrections and resisting false ones on paired scene families. A fixed refusal strategy can excel on one axis. If the claimed intervention merely lowers responsiveness to both kinds of evidence, reject a claim of better source discrimination. This is a reviewer criterion for W48, with no extra reading assignment.

</details>

## Reproduce the arithmetic

The linked checks use only the printed data and constructed examples.

[Local calculation · vision.py](../Checks/vision.py)

## 3 · W50 · Which part of hue survived?

**What did the decoder lose?** In [research_track/blocks/B10/README.md, W50](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/README.md), at the one-ink versus changed-hue result accompanying [w50_objectives.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/w50_objectives.py), ask whether near-chance mean angular error implies lost color. Use the same objective implementation, collapse check and CKA forecast. This concerns X17's distinction between the latent prediction target and a pixel target. What could you conclude if you had scores for only one decoder and one metric?

**Predict first.** Eight equally frequent hues are spaced by 45°. One reader always says 0°. Another returns the angle modulo 180°. Which has lower mean shortest-circle error? Which can always tell the difference between the 0°/180° pair and the 90°/270° pair?

<details><summary>Worked answer</summary>

Both average 90°. The second gets four exact and four opposite, while the first averages 0,45,90,135,180,135,90,45. Only the second distinguishes those two pairs perfectly. It preserves four equally likely axes, two bits in this construction, while the constant answer preserves zero. Score half the circular distance after doubling both angles. Their mean axis errors become 45° and 0°. A third rule returning the correct axis rotated by 90° still averages 90° on the original metric and now scores 90° axis error. Thus even the direction of departure from axis chance is undetermined. See [Berens, CircStat, p. 3, axial transformation](https://web.engr.oregonstate.edu/~mjb/cs553/Projects/Papers/J-Stat-Softw-2009-Berens_6037%5B0%5D.pdf#page=3) for the angle transformation.

</details>

**Why it matters here.** The [#423 final balanced-run handoff, head 01ecc7da](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/423) reports one-ink error 86.3°, 2.8° below hue changes [0.4, 5.3]. [#443, W50](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443) reports eight networks per condition and the corrected rendering. It already addresses the 8-bit leak. The counterexample does not claim that the actual codes are axial. [Assigned I-JEPA, abstract](https://arxiv.org/abs/2301.08243) predicts representations of target blocks from context. Losing an attribute under one contrastive condition does not show that a predictive objective must remove it.

**Fair test.** On existing predictions report full and doubled-angle errors with shape-stratified shuffled labels. If representation access exists separately, compare the same two-output linear readout family for (cos θ, sin θ) versus (cos 2θ, sin 2θ), identical split by base drawing, regularization search and selection budget. A failure of the first decoder alone cannot test recoverability of the second target. The strongest rival to residual chromatic information is shape or brightness correlated with the hue axis. Reverse that association or use held-out recolorings of the same drawings, keeping hue frequencies balanced and rendered ink verified. Pair at the drawing, report independent training runs as the replication units and avoid pairing unrelated seeds. If the axis advantage vanishes under recoloring or is matched by a grayscale control, withdraw the color claim. Failure on both targets limits those readouts. It cannot prove deletion. The short answer needs the 90° tie and one surviving distinction.

**Author derivation.** If the two hue rotations are independent Uniform[−a,a] turns about the same underlying hue, harmonic k has expected cross-view cosine [sin(2πka)/(2πka)]² by factoring the two complex exponentials. At a=.2 this is .57279 for k=1 and .05470 for k=2. At a=.5 both vanish. A common rotation shared by the views gives 1 instead, even with the same single-view marginal. A single global ink can likewise give 1 with no instance information. Compare matched vs shuffled pairs within shape, rather than raw agreement. These are conditional analytic predictions. Verify whether “a fifth” is the half-width, total width or another sampling scheme before associating the numbers with the code.

**A separate domain shift.** [#423, the comment with FIT/SELECT/TEST/BRIGHT 300/100/200/200](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/423) reports dark→bright errors of 3.3→9.9° for CLIP, 2.5→6.4° for SigLIP and 5.8→55.2° for DINOv2. From displayed means, DINOv2's additional brightness penalty over CLIP is (55.2−5.8)−(9.9−3.3) = 42.8°. The reported +45.2° [40.7,49.9] is the bright-only comparison. Do not reuse its interval for the interaction or “correct” it to 45.3° by subtracting rounded endpoints. Verify whether dark and bright share drawing IDs before pairing. A fixed angular rotation can preserve all information while spoiling a frozen readout. A circular offset estimated on a separate brightness calibration set, evaluated untouched, is a cheaper rival to representation loss. A successful offset repair would demonstrate recoverability, without establishing invariance.

## 4 · W49 · Nearly perfect gradient alignment can hide the entire effect of a controlled edit

**Author research, separate from the curriculum swaps.** The relevant passage is the wide model discussion in [research_track/blocks/B10/README.md, W49](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/README.md), with [w49_overlap.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/w49_overlap.py), G23. Keep the trained glyph experiment. Do not equate errors on joint positives missing from training with successful perturbations of initially correct examples. The [#423 “partner is explicitly labelled absent” comment and d924748 follow-up](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/423) and [#443 W49 table](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443) describe a shift in the support of the input distribution and a refit. At width 16 the matching six-world baseline is reported as 55.868%, compared with 54.000% across twelve. Compare the three nonzero doses 29/16/9% against the matching six, not the full twelve. Inferences across worlds need paired world IDs, not a count of individual pictures. The neck/refit capacity caveat from the earlier pass stands.

### Read the approximation in the appendix

The [OpenReview manuscript, Stevinson et al., §3.2, Proposition 1 and Corollary 1, p. 4](https://openreview.net/pdf/edb88c520b72ce1119436a47116af28e5bb7a32b.pdf#page=4) uses tied directions to explain why components of a perturbation track differential interference. [June v2, §4.1 and Appendix B](https://arxiv.org/html/2510.11709v2#S3) is more precise about what is observed. For a linear encoder E and two decoder rows, the input gradient of their score difference is g=Eᵀ(w₁−w₂). For coordinate r in class c the exact coefficient uses encoder column v(c,r). Replacing it by decoder direction w(c) assumes approximate within-class alignment and approximate decoder tying. The appendix also explicitly limits the pairwise result when a third class intervenes. Keep these qualifications. The paper's Table 1 reports .97, .96, .92 mean cosine for three configurations, using successful perturbations, averaging within seed first across five seeds. These observations test the unconstrained pairwise direction on selected successes. They do not measure error after a new constraint removes its dominant component.

**Prediction.** Two bins each contain two bars. The larger total defines the right answer. Reader 0 compares the totals. Reader + assigns weights 1.1 and .9 instead of 1 and 1 to the first bin. Reader − reverses those two weights. The second bin is unchanged. At (.2525,.2525 | .2475,.2475) all three margins are .010. Transfer .06 from the first bar to its neighbor inside the first bin. Does a common class-level gradient predict the resulting verdicts?

<details><summary>Derivation</summary>

The true totals stay .505 and .495. Reader 0 stays at +.010, reader + falls to −.002 and reader − rises to +.022. All three have exactly the same mean weights within each class. The cosine of either perturbed gradient with the mean-gradient prediction is 2/√4.02 = .997509. This is a linear arithmetic example, not a measurement from ARENA.

For a stricter edit that preserves every class total, let P subtract the mean within each block. Then P is an orthogonal projector, and every allowed displacement d satisfies Pd=d. Thus g·d=(Pg)·d. Under a Euclidean budget ε the largest decrease before applying box constraints is ε‖Pg‖, attained along −Pg if nonzero and the point remains feasible. With additional box limits this is an upper bound. The radius to a tie for reader + is .010/√.02 ≈ .07071, inside the feasible box. Reader 0 has Pg=0 and no such finite radius. The ignored residual is tiny in the original comparison and carries the whole effect after centering.

</details>

**Matched falsifier for a benign replication.** Distinguish preserving the winning label from preserving *every* sum. The latter is stronger than the paper requires. Compare ordinary class-level predictions with the exact residual using the same fitted linear model, source margin, displacement norm, clean examples and class totals. Balance edit sign. Score held-out signed margin changes before binary flips. A pure class-sum shortcut predicts zero. If all within-class columns are equal, the proxy is exact for this test. If the measured nonzero changes persist when Pg vanishes, check rendering, nonlinearities and whether the edit truly preserved totals. For unfamiliar glyphs or VLMs first verify visually grounded feature correspondence, since sums of pixels need not be sufficient semantic statistics. Cluster by independent fit and scene family. No extrapolation to attack success rates on real images.

**Novelty.** Dec 26 already covered simplex packing, sign patterns, head offsets, transfer seed pairs and the v1/v2 transfer-rate revision. This test instead fixes every class total and isolates the approximation inside a class. A gradient can be excellent in aggregate and useless specifically on the feasible directions. Do not recycle the older geometry comparison as an additional task.

## 5 · W46/47 · Is the outline readable, used, or simply less destructive?

**Do not propose another ordinary mask-only control.** The [#443 results and checks](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/443) already report 20% for a bare outline vs 1% for a black box on W46, and +14 points [5,23] for the equal-area photo contrast. The former shows that a shape cue can be read under those inputs. The latter still changes which pixels survive. W47 uses another model and a different naming endpoint. Its +6.3 points [3.5,9.1] is on 48 supported photos. The 21 eligible background-box photos in the [#423 recheck, comment beginning “New W50 control finding”](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/423) must not be confused with the reported 21 of 48 boxes intersecting an additional annotation. The same comment gives 65.5% vs 2.0% mean removal of the nearby 16-pixel ring. These are interim geometry diagnostics. Verify them against the final masks before joining to the final effects.

**Sensitivity calculation.** If the 21/48 overlap count holds on the final panel, equal photo weights and a zero effect in the other 27 imply that the 21 would need a mean advantage of only 6.3×48/21 = 14.4 points to account for everything. That is feasible. Conversely, under the same weighting, *one* extreme photo alone can shift a 48-photo mean from a zero sum on all others by at most 100/48 = 2.08 points. Three photos could reach exactly 6.25 points only if all three differences hit the maximum and every other photo contributed zero. The displayed 6.3 may itself be rounded. Do not carry the separate horse-photo observation on a background row into the 48-photo estimate. The two unsupported photos, identified as 40036 and 191288 in the proposed geometry patch, could shift the full 50-photo descriptive mean to roughly [2.05,10.05] points under arbitrary bounded outcomes and the rounded 6.3 mean. That is a missing-outcome sensitivity range, not a confidence interval. There may be no well-defined matched intervention on those photos at all.

**Stronger rival and optional author design.** For [w46_matching.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/w46_matching.py) and [w47_neighbors.py](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/w47_neighbors.py), first stratify existing masked results by overlap and local-ring loss. If common support is poor, say so. For a cleaner independent test build harmless scenes with a known clean plate. Remove the target completely before drawing any mark, then independently assign a congruent versus incongruent equal-area silhouette and intact versus shuffled local context. Use the same candidate names, fixed centroid, matched perimeter where feasible, and a visible-boundary control of comparable contrast. Pair by plate, counterbalance which object supplies the outline, reserve new shape families. Predict whether the named object follows the transplanted silhouette even when context favors the other label. If neither direction tracks the transplanted shape despite adequate power and a working outline-only positive control, the claim that the original photo effect measures reliance on the outline weakens. If it tracks only the ring, retain local texture as a serious rival. The synthetic crossing probes behavior on edited plates and does not decompose the natural effect without a transport assumption. No learner task or claim that this experiment was run.

**Trace the evidence.**

- [NeurIPS 2019 ROAR, Reviewer 2, first concern](https://proceedings.neurips.cc/paper_files/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-Reviews.html) asks whether relearning after removal tells us how the original network made a particular decision. [Author response, lines 15–23](https://proceedings.neurips.cc/paper_files/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-AuthorFeedback.pdf) promises to clarify the distinction and predicts a nonmonotone result when a decoy training cue is removed. [Meta-review](https://proceedings.neurips.cc/paper_files/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-MetaReview.html) accepts after substantial disagreement and requests revisions. This is a real public exchange about the difference between learning to use what remains and diagnosing the fixed model.
- [Rong et al., ICML 2022, §3 and Fig. 5](https://proceedings.mlr.press/v162/rong22a/rong22a.pdf#page=5) train a ResNet-18 on binary masks alone. IG-SG masks reach nearly 80% on CIFAR-10 compared with about 85% on full images. The reported accuracy shows that label information can survive in the mask. Neither that result nor training a fresh mask classifier establishes use by frozen CLIP. Keep the original frozen comparison and the independent cue crossing distinct.
- OpenReview manuscript access succeeded for the W49 analysis. The discussion pages for [LqI52GG2Ss](https://openreview.net/forum?id=LqI52GG2Ss), [z0YTS0FExr](https://openreview.net/forum?id=z0YTS0FExr) and [Li et al., E2PFv7ad3p](https://openreview.net/forum?id=E2PFv7ad3p) returned verification pages. Public API lookups did not recover comments. No claim about OpenReview scores, rebuttals or consensus. The ROAR exchange is a distinct source, not a review of those papers.

## 6 · When a label policy changes the direction of a scaling result

**Source correction for the blank-image note.** [Hong and Quan, v6, 16 December, Tables 3 and 7, §§5.3–5.4](https://arxiv.org/html/2603.18373v6) explicitly flag that Qwen2.5-VL-72B calls a black frame blank and white on 531 of its 995 acknowledgements. Their rubric gives credit for acknowledging missing content. The authors already show how changing all 531 labels reverses the size comparison. The following threshold analysis is new.

**Predict first.** On 1,000 questions per model, the 7B has 404 fabrications and the 72B has five. How many disputed descriptions must change to reverse their ranking if only the 72B is rescored? **400.** At 399 the models tie. Equivalently a weight of 399/531 ≈ .7514 on each disputed case ties the current totals. If the same rule newly charges h smaller-model responses, the larger needs at least 400+h changes. At h≥132 even changing all 531 cannot strictly reverse the ranking. The example is asymmetric until both models are audited. Score acknowledgement and incorrect surface detail on two separate axes across the same questions. Preserve the paper's original endpoint as well as a consistently rescored sensitivity table.

The 92.6% judge agreement is about acknowledgement on 148 consensus items (consistent with 137/148), drawn from 150 stage-stratified pairs involving nine models. It is not validation of a ten-model false-detail rate or a direct estimate of the confusion between absence-only and fabricated answers. The main rate tables cover ten models. Appendix C's original token-position analysis covers seven. Preserve the different populations.

**Top-fraction uncertainty.** [§3.3 and Appendix C](https://arxiv.org/html/2603.18373v6#A3) specify averaging the highest 30% of positionwise KL values. The earlier ten-position example uses exactly three positions, so no fractional rounding is needed. With 17 positions, five KL values of 1.1 and the rest zero, floor gives 1.1 and ceiling gives .9167, on opposite sides of the strict 1.0 gate. No claim that either rule is used. The [repository snapshot](https://github.com/hongrui16/ToSeeorToPlease) available here was older and showed a code-coming-soon README. It cannot establish current release status. Check the actual length mask, identical conditioning prefixes, generation alignment, end tokens and integer rule before quoting a replay. Preserve threshold-free response counts separately.

## W48 · When 400/400 also means 1/400

**Check the choice set.** [research_track/blocks/B10/EXERCISE.md](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B10/EXERCISE.md), short W48 option-order comparison linked in [#506/files, rendered row 320](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files). For a forced comparison, define “accuracy” by specifying the scored choice set and ordering rule. The numbers below are an external illustration of why. They are unrelated to the course replay counts.

**Predict.** A visual model gets 400/400 synthetic locations right after a patch. Its normalized probability recovery is .08. Can more than half of the 400 originally have been correct under full-vocabulary greedy decoding, with fewer than five still correct afterward?

<details><summary>The answer is in an appendix, with one inferential step</summary>

[Salazar et al., Pathways of Visual Information Flow in Vision-Language Models, v2, Oct 22, §2](https://arxiv.org/pdf/2607.03358#page=3), [§4.1 and Table 3](https://arxiv.org/pdf/2607.03358#page=8), [Appendix B.3 and Table 9](https://arxiv.org/pdf/2607.03358#page=23). Qwen3-VL-4B sees a uniform noise image and receives all-layer text states from an inference on the original image. OPEN omits the options from the question **and restricts the scored argmax**. CHOICES names the options and scores the vocabulary top token. Comparing those columns as a pure prompt effect would change both prompt and scorer.

| OPEN, synthetic localization | Clean | Noise | Noise plus text patch |
|---|---:|---:|---:|
| Highest-scoring valid direction correct | 400 | 0 | 400 |
| Unrestricted top token outside the four directions | 184 | 400 | 399 |
| Unrestricted top token correct, inferred | 216 | 0 | 1 |

[Appendix A.1](https://arxiv.org/pdf/2607.03358#page=14) confines the target to four cardinal cells. “Center” is invalid. The clean unrestricted winners include 108 left and 108 right. Under patch exactly one winner is right and the rest center. With the same token mapping and tie rule, every in-set unrestricted winner must be the restricted winner. Hence **54%→0.25%** clean to patched, −53.75 points, alongside 100%→100% restricted. Across the same 400 items either 215 losses and no gain or 216 losses and one gain fit. Table 9 also reports 295/400 patched with truth in the unrestricted top five. None of these counts measures free-form multi-token answer quality.

**Why the main table alone is insufficient.** Eq. 4 clips normalized target probability recovery to [0,1]. For one synthetic row use .01 noise, .81 clean and .074 patched. Recovery is .08. Give each other direction .02. The valid mass is .134 and the conditional target probability is .55224. Concentrating the remaining .866 on one invalid token or dividing it among 20 tokens leaves both the recovery and restricted choice unchanged. The full winner flips. These toy values do not invert a mean of clipped ratios. Preserve raw denominators, mark zero or tiny ones and report overshoot separately.

</details>

**Rival and test.** A fixed hierarchy of evidence can look like adaptive rerouting. In [Table 2](https://arxiv.org/pdf/2607.03358#page=5), conflicting text wins 0% of 200 synthetic localization pairs and 89.9% of 1,770 natural localization pairs. In Table 4 the natural localization changes for knocking out image→last, image→text and text→last are +3.6, −18.3 and −1.6 points. Special tokens can still relay information. Do not mix the 200 conflicts with the 400 noise examples or call the two datasets a matched intervention.

In a toy binary decision take margin 2i+t. For image i=+1 and transferred text t=−1 the image wins. With i=0 the text wins. Nothing in this function adapts. For the same base scene compare both text donors under intact, conflicting and removed image evidence. Under this rival the raw margin difference between t=+1 and −1 stays 2 at every i. A changing sign of the decision alone is uninformative. A reproducible **change in that donor contrast** rejects this additive model, while normalization, fixed nonlinear gating and unblocked tokens remain live rivals. Include a same-content patch, token-boundary controls, the four prompt × scorer cells on a common eligible panel and pair by original scene, keeping flips together. A claimed unrestricted recovery must survive the full-vocabulary scorer. Keep route sufficiency under noise, dominance in conflict and loss on ablation separate.

### Locally executed numerical checks · Python with NumPy

[Local calculation · widths.py](../Checks/widths.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
