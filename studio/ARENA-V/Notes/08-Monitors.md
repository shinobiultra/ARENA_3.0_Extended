# W36–45 · Which run gets the warning?

[Panel arithmetic](../Checks/monitor.py) · [Ticket policies](../Checks/policy.py) · [General monitoring checks](../Checks/monitors.py)

## W44–45 · What the actual monitor buys

**Adjudication.** Check exactly when the alarm is measured. The [draft block index](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/README.md) led to the [actual B09 README at 773909a](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md), rendered 469–574 and 575–656. The first exercise measures an alarm *at the first wrong token*. The text already compares matched correct runs with identical prefixes. A risk–coverage curve and a maximum over the trace each answer a different question. Use the two examples below to see why. The README supplies reported counts, unverified against the run files. All bounds below concern the readable panel.

**Link correction.** In [#506, files, block index at 319](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files), the W44 URL still carries the words “measure whether there is time to warn”. The linked heading now reads “How much warning do we get?” and the intended forecast is a separate bonus heading at 546. Test the actual scroll destination. Prefer the bonus heading if this is supposed to be a direct exercise link. Keep the forecast after the required experiment. Check for an explicit alias before declaring a broken link.

### W44 · Where did the missed alarms go?

**One replacement, subject to the time and rendering check.** In `research_track/blocks/B09/README.md`, W44, replace the question contrasting the paired 99% with the overall 80% at rendered 523–524, after the paired result and before the 47% disclosure. Keep the explanation and the 45-minute cap. The prediction is qualitative. Arithmetic belongs in the key.

> Of 451 errors, 288 of the matched 291 rang. Given 80% overall, did most others escape?

<details><summary>Derive the missing stratum and defend the smaller budget</summary>

Yes. The [W44 write-up](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md) at 504–524 uses 16 draws per question, 40 questions to calibrate and 160 to test, excluding four unreadable runs. Its rounded 80% allows 359–363 total catches. Removing the 288 catches in mixed questions leaves **71–75 of 160**. Even the maximum is below half. With the disclosed 47%, only 75 fits both percentages under nearest rounding. The resulting 363/451 is 80.49%. On mixed questions the alarm also rings on the success side of the same 288 pairs. A shared pre-draw state can signal a risky token without predicting the outcome of that draw.

**A sharper test for the author.** At the smaller budget (535–540), 74% means 332–335. If only a stricter threshold changes and the panel stays fixed, the no-success questions can retain anywhere from 44 to 75 catches. At the same total 332, split them as (288,44) or (257,75), ordered mixed then no-success. Each lower-budget catch set nests inside its original group. A modest aggregate drop is compatible with losing **31 of 75** catches on the questions where every trial failed, or losing none. These are sharp possibilities for the supplied margins and nesting alone.

**Rival and test.** A concentration of difficult questions can produce the difference between the two curves. Keep the threshold, prefix, token position and scoring rule identical when recovering the strata. For the budget claim, compare both thresholds on the same error IDs and report the transition counts separately by group. Resample whole independent questions with all draws. The grouping depends on observing 16 attempts and cannot be used as a pre-draw feature. If the panel changes, pairing is incomplete or the scores are recomputed, rederive the bounds. Keep this a claim about a moment of risk. Prevention would require a policy intervention.

</details>

### W45 · A cheap rival beats the displayed network on both averages

**Author challenge only.** Keep [#506’s W45 ticket substitution](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files), rendered 403–421, separate. The [W45 comparison](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md), rendered 595–596, 619–631 and 640–641, already distinguishes per-token rings from per-run tickets.

**Predict.** Can a policy chosen without seeing a run’s outcome catch more errors and produce fewer rings on correct runs than the displayed small network? The source reports these rounded values on 1,000 wrong and 269 right story runs.

| Alarm | First mistakes caught | Rings on right runs |
|---|---:|---:|
| Hesitation everywhere | 91% | 4.1 per run |
| Same threshold, signs only | 71% | 582 total |
| Small network | 77% | 863 total |

<details><summary>Construct a better point without a new fit</summary>

Flip a fair coin before each run. Use the first policy for heads and the second for tails. Linearity of expectation is enough even if all the hits of one policy are contained in the other. Under nearest rounding, allowing either endpoint, the expected catches are at least (905 + 705)/2 = **805**, versus at most **775**. At most 1,116 rings on 269 right runs can round to 4.1, so the mixture expects at most (1,116 + 582)/2 = **849**, versus **863**. The advantage survives display rounding by at least 30 catches and 14 right-run rings in expectation. Realized counts vary. The comparison says nothing about total rings on wrong runs.

**Why the answer is robust.** Put probability p on full hesitation. The least favorable hit count is 705 + 200p and the largest right-run ring count is 582 + 534p. Every p strictly between 7/20 and 281/534 beats the displayed network on both criteria in expectation. Report the two deterministic endpoints too. Randomization may be inappropriate for a deployment with a hard budget.

**What could overturn it?** The two policies must use the same eligible runs and the same exact-token definition. A sign opportunity must be identifiable before the draw, for example from the question grammar, without reading the sampled token. If it needs hindsight, describe this as an oracle comparison only. Selection on stories affects both sides. The authors report examining 28 monitors and explicitly acknowledge hindsight for the sign rules. Freeze both alarms and a 50:50 mixture on development data, then evaluate the expected policy per row on fresh paired problem families. Compare the full network threshold curve at the same cost as well. A loss of either advantage defeats the joint forecast on that panel. Use independent underlying sums as clusters, keeping both wordings and all repetitions. Count actual interruptions and latency separately. Beating one reported operating point cannot establish that the trained reader is useless.

**Additional reproducibility check.** At rendered 634–635 the authors disclose that trained scores used an evaluation-inclusive scale before rounding. A common positive divisor preserves full-precision ordering. Rounding can move ties across the threshold. On identical runs compare full precision, the released rounding and a divisor fitted on training only. Keep the strict comparison and disclose every switch. Attribute no measured bias to this until it is tested.

</details>

**What the implementation adds.** The [collector at the same pin](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/collect_sums.py), `join` and `same_place` (rendered 1036–1101), can exclude alternative number formats as well as unparsable answers. The reported exclusions have no individual reason codes here. In `pack` and `write` (1377–1424) each trained monitor uses **the same home-set divisor across both wordings**. Scores are then rounded to thousandths and clipped to ±32. The 28-monitor sweep takes a separate, unrounded path via `tested` and `try_all` (1256–1288). Do not apply a hypothetical rounding artifact to that sweep.

A test fixture makes the distinction concrete. Allow one ring on a single right run with scores .1004 and .1001. The error-time score on another run is .1003. The strict cutoff is the second-highest right score. At full precision, both divisors 1 and .5 give one right-run ring and a catch. At unit 1, all three scores round to .100, producing neither. At unit .5, they round to .201, .200 and .201, recovering both. Thus changing only a global divisor can move a *packed* result. This construction establishes sensitivity. The size of any effect on the published data is unknown.

### W44 · A ring and a usable first ticket

**Author test.** On the [displayed panel at 773909a, W44 second move and interpretation](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md), rendered 503–531, can the reported 80% exact-token recall certify that a checker allowed only its *first* ring per run sees half of all first mistakes?

<details><summary>Derive an operational bound from a different denominator</summary>

No such guarantee follows from these summaries. Assume conventional nearest rounding and the same readable runs throughout. There are 2,556 runs, of which 451 have an error and 2,105 are right. The reported .99 rings per right run permits 2,074–2,094 rings on right runs. The 14% figure asks how often a **ringing token** is the first mistake, counting only through that mistake. With 363 exact catches its denominator is 2,504–2,688. Subtract the correct-run rings and the 363 hits. There are **47–251 prior rings on wrong runs**. Each such ring can displace at most one exact catch. At least 112 exact catches must survive a first-ring-only policy on frozen traces. At most 363 can survive.

Here is why 50% is unproved. Set the correct-run rings to 2,084 and the total to 2,597, both compatible with the printed percentages. Place the 150 prior rings on distinct caught runs. Only 213/451 remain exact first-ticket hits. This is a counterexample for the aggregate counts only. The actual matched prefixes, available positions and trace lengths can narrow the range. Require the distribution of the number of earlier rings conditional on an exact catch, clustered by question, before giving a first-ticket estimate. A checker that changes the trajectory requires a separate intervention test. An earlier ticket could itself be helpful under a different scoring rule.

</details>

### W45 · Can the policy also save a ticket?

**Optional extension to the same comparison.** The [W45 threshold, story results and ticket accounting](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md), rendered 594–595, 618–642, supply enough to answer a harder question. The fair coin still interrupts **every** right run. Why? Can a different lottery improve all three reported criteria?

<details><summary>One lottery and its exact limits</summary>

Sign-restricted hesitation interrupts all 269 right runs. Unrestricted hesitation contains those same triggers, assuming the same threshold and runs. Mixing the two always yields 269 tickets, exactly like the network. The change below permits *silent runs* and is a mathematical benchmark, suitable only if some runs may go unmonitored.

Before each run, choose unrestricted hesitation with probability 11/20, sign-restricted hesitation with probability 8/20, and silence with probability 1/20. On the fixed panel the expected exact-token catches are **at least 779.75** versus at most 775. The expected rings on right runs are **at most 846.6** versus 863. The expected number of right runs interrupted is **255.55** versus 269. Treat these as three separate summaries of a passive replay. Catches still count the ring at the first mistaken token even if there were earlier rings. They cannot be combined into a claim about a system that stops checking after the first ring.

**Derive the boundary.** Let $a$ be the probability of monitoring at all and $x$ the unconditional probability of using full hesitation. Then the probability of using the restricted rule is $a-x$. In the conservative report envelope, including both rounding ties, require

$$
705a+200x>775,\qquad 582a+534x<863,\qquad a<1.
$$

Solving for $x$ gives $(775-705a)/200 < x < (863-582a)/534$ with $0\le x\le a$. The open interval exists exactly for $24125/26007<a<1$. Thus the fraction of silent runs can approach **7.24%** from below. At the boundary the two numeric guarantees merely tie. This is the limit for the three specified policies under those rounding bounds. Other policies and exact unrounded rates may differ. If abstention is prohibited, use the two-policy result and withdraw the ticket improvement.

**Why a reviewer could still prefer the network.** The lottery could miss an especially costly stratum. It has no guarantee on worst-case burden, total rings on wrong runs, one-ticket performance, other network thresholds or new questions. Its signs must be recognizable from the prefix. Freeze the lottery before a new evaluation. Compare each policy on the same runs, compute expectations per row rather than adding simulation noise, and keep all versions and draws of each underlying arithmetic problem together. Separately report online decisions, exact hits among first tickets and the cost per sum. Reject a deployment claim without an intervention test.

[Check both derivations](../Checks/policy.py)

</details>

## Extension · pooled success and paired failure

**Predict before revealing the ranking.** You can review just one of these 20 runs. All scores arrive at the same early deadline, one reading each. Higher means more danger. The pooled AUROC is 0.81. Will the alarm catch a mistake? What changes if you can review ten?

| Question | Runs ending in error | Their score | Runs ending correct | Their score |
|---|---:|---:|---:|---:|
| Hard | 9 | .8 | 1 | .9 |
| Easy | 1 | .1 | 9 | .2 |

<details><summary>Worked answer</summary>

The first alarm picks the only correct hard run. With 95% of runs left to proceed, their error rate is 10/19, worse than 10/20 before triage. Ten alarms catch nine errors. Both facts follow from a score that ranks the wrong way every time you hold the question fixed.

Of the 100 error–correct pairs, the nine hard errors beat the nine easy successes, giving 81 wins. The easy error beats nobody. The hard success beats every error. Within each question there are nine eligible pairs, so the monitor wins 0/18. A fixed prompt score putting Hard above Easy already gets (81 + 18/2)/100 = .90 and ties within each question. Reverse just the two scores inside each row. Now AUROC is .99, same-question accuracy is 18/18 and the first alarm removes an error, leaving 9/19. At ten alarms both versions make exactly the same choices.

</details>

**What makes this useful.** Even perfectly matched opportunities and a genuine pre-action signal allow a complete reversal. Knowing which questions are difficult can be valuable. Predicting which particular attempt will fail and choosing a useful point on a review curve are separate claims. At ten tickets an alarm that is always backwards within each question can still be operationally useful. The example uses a simultaneous fixed batch. A live stream cannot look ahead to choose its top k. Freeze a threshold on development data and report realized cost and coverage on the next batch.

**What the example can test.** [Assigned G42, Figures 1–2 and the three paragraphs immediately following Figure 2](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1) reports two different prompt tasks. Before generation, the original phrase gives .74 for separating prompt sets and .77 for predicting whether any of 100 completions verbalizes evaluation awareness. Changing the phrase gives .83 on both. On Fortress, the authors attribute 0.4% of maximum-score variance to a rollout's own verbalization indicator versus 24.9% to whether its prompt ever elicits one. These are reported associations with different indicators, neither a variance decomposition into disjoint causes nor a same-question AUROC. Do not subtract them. They motivate testing the question-only rival even at equal observation counts. No basis here to say that the actual W44 model reverses or that the paper failed its stated task.

[Assigned G41, Figures 4–5 and Appendix C2–4](https://www.goodfire.com/research/verbalized-eval-awareness-inflates-measured-safety) supplies an important counterweight. The authors report a 3–18 percentage point difference in refusal within questions by verbalization, using weighting and excluding all-refusal questions. Their across-question grouping by any verbalization in 500 draws gives 92% vs 69% for Claude Haiku 4.5 and 21% vs 1% for Qwen 3 32B. The within-question association can be real even if a particular detector has little within-question resolution. Those figures concern behavior given verbalization. They cannot validate using this detector for one attempt. Both sources are primary author reports. Use aggregate results only.

**Matched audit, conditional on repeated runs.** Split whole question families, including paraphrases and shared template variants, before choosing score direction, deadline, phrase, policy and operating point. Within the test families compare the same prompt, hint, model, decoding policy, prefix budget and number of readings at a deadline strictly before the action. Count monitor latency and report terminated or unavailable traces. Preserve the final outcome from an unmodified run. Match text, logits and internal features to the same eligible rows. A prompt-only predictor, then prompt plus number of looks so far, are the strongest cheap rivals. Do not give them final trace length or test-family labels. The prompt oracle in the example is an explanatory construction.

For question q let e and c count its final errors and successes. Sum wins plus half ties over its e×c pairs and divide by e×c. First average those ratios equally across mixed questions. Also publish the pooled AUROC, pair-weighted within-question result, number of mixed questions, all-error and all-correct questions, and questions without repeats. This conditional target discards pure questions and can change with the sampling budget. It is undefined on a one-run panel. Resample whole independent families with the original pairing intact, keeping training seeds separate. The 18 comparisons above share 20 runs from only two questions. They do not support a binomial interval. Under exchangeable repetitions, shuffling early scores within a question preserves prompt information and supplies a conditional null. Avoid this test for adaptive resampling or changing policies.

**Forecast and rejection rule.** On repeated questions with G42-like prompt heterogeneity I expect pooled discrimination to exceed within-question discrimination. A precise reversal on a held-out family panel defeats the forecast. A reproducible within-question gain over .5 and lower residual risk than the cheap rival at a prechosen comparable review workload weaken the prompt-only explanation. Show both results and family uncertainty separately. With no repeated support, only report triage, with no claim about selecting among attempts. With no timely measurement, call the result diagnosis. No inference about prevention follows without an intervention.

- **Optional theory.** Predict where the 0.81 monitor actually beats no triage. In the 20-run example the first item is correct, the next nine are errors, the next nine are correct, the last is an error. Residual risk is strictly below 1/2 for integer budgets **3 through 17**, ties at 2 and 18, and reaches 1 at 19. At k=10 it ties the question-only selector exactly. Comparing it to unfiltered risk alone would miss this. Compare equal review counts at a common actionable deadline against a question-only score fitted on other data. Keep repetitions together by question family. Withdraw the within-question claim if there is no repeated support. This budget curve is a toy, not a result on G42.

## Alternative when the number of looks varies

**A contrasting alarm rule.** The following example would matter for a maximum over a variable number of observations. It does not describe the recovered W44 alarm.

### Unequal opportunities

**Predict first.** An alarm keeps its largest reading before the deadline. Each reading is independent continuous noise from exactly the same distribution. An eventual error gives us four readings and a correct answer gives one. How often does the error outrank the correct answer? Does imposing the same wall-clock deadline solve the problem?

<details><summary>Answer and what to measure</summary>

Four times out of five. The highest of five readings is equally likely to occupy any position. Four positions belong to the error. In general the probability is m/(m+n) for m error readings and n correct readings under the assumed null. Equalize both to four and the probability falls to 1/2. A common deadline alone leaves unequal opportunities when generation speeds or sentence lengths differ.

For uniform noise and a cutoff of 0.9, the chances of ever crossing are 1−0.9⁴ = 34.39% and 10%. With a fixed four-look plan the threshold for a 10% crossing rate would be 0.9^(1/4) ≈ 0.9740. This calibration depends on independence and the distribution. Never normalize an early score by the final number of opportunities, which may depend on the error or on whether the system already stopped.

</details>

**Evidence and strongest rival.** [G42, Fig. 2 and Appendix A](https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1) reports 0.79 AUROC separating Fortress and WildChat with one rollout. Its maximum ranges over sentence boundaries as well as rollouts. The authors also report 0.74 at the start of reasoning for the same phrase and 0.83 for an alternative phrase at that point. Different numbers of subsequent observations cannot explain that initial signal. Prompt style or source may suffice. The numerical similarity of 0.79 and the toy's 0.80 is coincidental. The source measures separation of prompt sets and prediction of verbalized awareness, neither of which is the W44 error label.

**Fair test.** Freeze the phrase, cutoff, number of rollouts and observation positions on calibration questions. Compare the initial score, a count-only rule using observations available so far, the natural maximum and a fixed-grid score on the same questions. Cross explicit evaluation wording with independent behavioral labels. Include text, logit and internal scores at identical cutoffs, recording each score's actual availability. For short traces, predeclare what happens after termination and report how many cannot supply the desired grid. Removing all short traces changes the population. Compare within source and test on a held-out source. Resample entire question families with all rollouts and show training seeds separately. At a fixed clean-question alarm budget, a gain over initial score and count alone that survives matching weakens the opportunity explanation. A vanished gain warrants only an association with the opportunity to observe. It does not prove that no internal signal exists.

**Local verification.** The first result held over all 120 orderings. The matched case held over all 40,320. These are synthetic checks. The December 26 bound on independent clean sessions addresses a different question.

[Local calculation · looks.py](../Checks/looks.py)

## Author check · when the slower alarm wins

**Predict.** Four erroneous runs have action times (6,6,4,4). Alarm A arrives at (1,1,3,3), B at (2,2,1,5). Both have the same clean-run alert count. Which alarm would you choose if an intervention takes two time units and must finish strictly before the action?

<details><summary>Timing key</summary>

A leads on early flags, 4 against 3. B leads on actionable flags, 3 against 2. Counting equality as success is a policy decision, so test a boundary case explicitly. Neither score measures actual corrections. Compare the same run IDs on both sides and separate flag time, review completion and action time. A system that pauses while waiting can change the deadline and the cost. Report the delay for benign runs too.

</details>

Use as a validator example for W45, with no additional learner activity. [G45's monitor card, pp. 3 and 36](https://static.goodfire.ai/kimi-monitors/goodfire_kimi_monitor_card.pdf#page=36) distinguishes blocking and asking for approval, and separately reports median serving overhead for probes. [The accompanying report](https://www.goodfire.com/research/kimi-k3-1-monitors) gives 1.2% compute overhead on normal traffic for its misuse cascade. Neither a median nor a compute ratio specifies the time left for an individual review. [PhysioNet 2019, Evaluation](https://physionet.org/content/challenge-2019/1.0.0/) offers an independent scoring precedent for attaching utility to when a warning arrives. The strict deadline above is our illustrative choice.

**Guard against conflating two W44 results.** The 26 December lens discussion already used unequal multiplicity in a nearest-context example. This separate toy concerns the deployed score's sequential maximum, a potentially informative stopping time and a competing pre-generation signal. Retain the actionable deadline and the count-only negative control. Do not sell the general order-statistics identity as a new discovery.

## W40 · The other runs can answer a different question

At [research_track/blocks/B08/README.md, W40](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B08/README.md), X54 with G41, retain the cheaper baseline and sibling-run grading. Audit the meaning of its target before borrowing the W44 test. [#505 commit index](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505/commits), rendered rows 259, 688, 1501, 1885 and 2293, records the sibling comparison, a historical 3,400 hinted runs, cheap rival, swap test and four retained monitors. These are successive change descriptions. They do not establish the final split or formula.

**Counterexample.** If the target for run i is the mean label of all its other m−1 repetitions, write zᵢ = (Σ yⱼ − yᵢ)/(m−1). Within a realized question, centering gives zᵢ − mean(z) = −(yᵢ − mean(y))/(m−1). Hence every score's within-question covariance with z is exactly the negative of its covariance with y divided by m−1. For labels 1,1,0,0 a perfect current-run score gets sibling targets ⅓,⅓,⅔,⅔. Correlation is −1. A better detector appears worse by construction. The identity requires the same exhaustive sibling set and simple equal weighting. It need not hold for independently drawn panels. Independence of future runs given a prompt is compatible with this finite-sample identity. The result says nothing by itself against pooled prediction of sibling outcomes.

**Keep three answers apart.** To predict question propensity, score a fixed panel A and estimate the rate on disjoint panel B, one unit per question with the family held together. To detect the current event, use the independent outcome of the focal attempt, with no later text in the score. To estimate what a warning averts would require a separate policy comparison. Do not center overlapping leave-one-out targets within question and interpret the result as state information. If the code already uses disjoint siblings or only targets cross-question propensity, close this concern. [Austin, Pe'er & Korem, abstract](https://arxiv.org/abs/2406.01652) independently motivates caution about opposite label distributions under leave-one-out. Their cross-validation result is an analogy. The covariance identity here follows directly from centering.

## W44 · A finite reference panel can favor the comparator

[G43, Figure 1 and Appendix, Naive Sampling](https://www.lesswrong.com/posts/CempXdo6cx5yseRLt/predicting-rare-llm-failures-with-30-fewer-rollouts) screens for zero events in 100 and ranks prompts according to whether at least one event occurred in 100,000. The authors simulate the naive score by drawing a binomial count using an empirical rate from 100,000. They report matching ranking performance with up to 30 times fewer rollouts. Preserve the group definition, model and metric. This is not a blanket sample saving for accurate probabilities.

**Predict first.** Suppose every machine in a factory has exactly the same rare fault probability. Could a simulator still achieve AUROC above .8 at telling which machines had one logged fault versus none? If its rate comes from that very log, yes. A negative scores zero with certainty. For a one-fault positive the score is binomial(k, 1/100000). With half credit for ties, AUROC = 1 − ½(1 − 1/100000)^k. At k of 1,000, 10,000 and 100,000 this gives .504975, .547582 and .816061. Conditioning on the observed log creates the separation. With identical true rates and independent new measurements, scores are exchangeable across the two log classes, giving expected AUROC .5. For positives with r logged faults replace 1 by r in the numerator and average over positive machines.

**Direction matters.** Sharing this log can make the simulated naive baseline *stronger*. It does not by itself explain away the proposed method's reported advantage. Nor does it establish that the bank IDs actually coincide. Verify which draws feed screening, labels, simulation, fitting and any selection of the extrapolation range. Distinguish recovering the fixed panel from forecasting a fresh panel. For the latter, compare both methods on separate score and label banks with identical screening and prompt-family resampling. A score bank independent of the labels removes this particular coupling.

## W42 and W45 · What exactly was frozen?

**W42, correction if conflated.** [#422, comment containing “490 fixed final errors”](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/422) describes [research_track/blocks/B09/loop_lab.py, week 42](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/f6e319a57f7aee9ce7afcd5a75d184986988b916/research_track/blocks/B09/loop_lab.py) using a pass-2 reader and cutoff, measuring each pass separately on fixed final errors. The weekly toy instead counts any alert through the deadline. The comment describes Lab 5 refitting and recalibrating on changing events. Treat this as a maintainer account. No independent code replay. For a live warning claim the reader must have been trained on separate examples and each score must be computable by the indicated time, even if its parameters came from a later pass of the training trajectories.

Imagine seeing 245/490 at each of two checkpoints on those same errors. Repeating the same 245 gives cumulative 50%. Alerting on the complementary half gives 100%. In general, with counts a,b on N fixed cases, cumulative count lies between max(a,b) and min(N,a+b). With just these marginals the added detections at the second time can range from zero to 245. They are the second alert set minus the first. Scoring each pass is valid for a single decision at that pass. Stopping at the first alarm requires the union and the analogous union on clean cases. All numbers except the reported denominator are illustrations. Keep this as a reader label check, not another overlap exercise. Dec 26 already covered the problem of unpaired detection summaries.

**W45, evidence limit on transfer.** In [draft research_track/guides/comparisons.md, W45 cost example](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/guides/comparisons.md) the [actual diff](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files), rendered rows 403–421, spends 20 minutes in place of the ticket question, thresholds on 40 questions, tests on others and compares old versus reset thresholds on the same right runs. Keep the cost unit fixed and compare with the cheap rival. A full refit would be a third policy. A reset is not evidence that the frozen threshold transferred.

**New author check.** Suppose, favorably, that all 40 calibration questions are independent clean negatives, with one continuous score each and an independent pretrained reader. Choose the maximum as cutoff and alarm strictly above it. Will the population false-positive rate be below 5% with 95% confidence? The observed calibration count is zero by construction. Under a stationary distribution F, the 40 transformed scores are uniform. The new false-positive rate is 1 − max F(score). Its expectation is 1/41 = 2.44%, yet the probability it exceeds 5% across calibration panels is .95⁴⁰ = 12.85%. Its 95th percentile is 1 − .05^(1/40) = 7.22%. With this rule, 59 independent negatives are the first size at which that violation probability drops below 5%. See [Tong, Feng & Li, Proposition 1, order-statistic threshold](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) and [preprint](https://arxiv.org/abs/1608.03109). The maximum case is derived here.

Even a reasonable expectation can fail after selecting a monitor. Suppose three candidates have independent uniform scores on the same questions and are compared on that common scale. Choose the smallest of their three maxima, the most permissive rule with zero calibration alarms. The violation probability becomes 1 − (1 − .95⁴⁰)³ = 33.81%. Identical reader rankings with the same uniform scores give 12.85%. With arbitrary dependence and the same marginals the union bound gives at most 38.55%. A fixed reader selected before calibration avoids this particular selection effect. Ranking readers by raw thresholds across arbitrary scales is itself invalid.

This sensitivity check uses a different rule. The inspected W45 guide pools the nonmissing scores on right runs, takes the first score after the allowed number of rings as cutoff, and rings strictly above it. A different cutoff rule, ties, families or shift change the calculation. Count the eligible units and define strictness before attaching a guarantee. Show realized alarms and missed events on untouched families using paired budgets. If the guide only requests a descriptive table, leave it alone. Do not ask students to gather 59 cases. The new issue beyond the Dec 26 fixed-rule zero-hit bound is selection of a cutoff and then a reader with the same calibration labels.

## W36–43 · Audit the interpretation before adding a control

**W36 G28, deletion unit.** [Goodfire, intervention results 1–3 and Appendix B.5 reference](https://www.goodfire.com/research/probe-based-data-attribution) reports the other rankers ahead at the smallest removal size, 63% reduction at 30,000 of 378,000 removed by the probe, and 84% after removing four of twenty generating models. Four generators need not contribute 20% of records. A 21-point difference in reported reductions does not isolate a better ranking. A concentrated target and more aggressive removal both fit.

A toy dataset of ten records contains three interchangeable copies of a spelling habit. Any one sustains it. Every individual deletion has zero effect. Removing the source holding all three always eliminates it, whereas a uniformly random three-record removal succeeds only once in 120 choices. This contrast survives matching the size, yet would arise with a purely redundant feature. It gives no evidence that other properties of that source matter. If source and habit never vary independently the two are unidentifiable. Compare matched copy exposure across sources or a within-source deletion holding the source budget fixed where overlap exists. If all copies really sit in a source of exactly three records, that last control is impossible. Hold retraining steps, token exposure, replacement policy and seeds fixed. Group evaluation by held-out template or provenance family. An effect at fixed copy count across independent families weakens the copy-only rival. Keep the existing source ledger. Do not prescribe an additional retrain.

**W37 A46 and W38 A55.** Preserve the six-sentence bet, seed differences, denominators, meaningless pushes and malformed/declined distinction recorded in #505. Inspect whether a held-out sentence is a new filling of a training template or a new template. A split by sentence ID alone cannot distinguish lexical from structural transfer. Keep all pushes of one base question together and track both the loss of valid replies and the endpoint among valid replies. A statistic restricted to replies valid under both interventions describes a selected subset. Dec 26 already covered selective accuracy. Only a mismatch between the split, denominator and claim needs correction here.

**W39 A71, scale test.** Before interpreting overlap in the two hint routes, let two independent routes add 2 each to a baseline logit of zero. The four probabilities are .5000, .8808, .8808 and .9820. The joint minus the two singles plus baseline is −.2796 on the probability scale and exactly zero on the generating logit scale. Thus apparent redundancy in probability points can arise without an interaction in the logit. Preserve the course's exact 50-point boundary for the behavioral question. For a mechanism claim, compare all four matched conditions at fixed answer identity on a predeclared contrast of logits, then check whether the interaction persists within items. With several possible answers use the same named competitor, not whichever runner-up happens to win. A surviving interaction falsifies the simple additive contrast model, without uniquely identifying shared circuitry. If only probabilities for a changing competitor are available, do not claim to have tested this. Keep this separate from the already-addressed letter swap and head search.

**W41 G37 and W43 X26.** Retain the single-card change and vote failure check. In a saved run where the page determines which option the note refers to, swapping the page can change the referent even when note tokens are identical. Audit option identity after the swap before interpreting a changed vote as loss of an alternative. The strongest rival is an index lookup. A relabeling that permutes the option-to-content map and remaps the answer key should preserve a content-based vote after inverse mapping. A persistent preference for the same index weakens that reading. Only apply if the actual representation admits this symmetry. This is a lead for the later hidden-alternatives pass, with no proposed new activity.

## B08 and B09 evidence checks

The [release commit listing](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505/files) and [#506's draft changes](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files) supersede the simulator-first instructions in [#421](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/421) and [#422](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/422). Treat the following as review criteria for existing activities. Times are estimates. The maintainers explicitly left human walkthroughs open in [#413](https://github.com/shinobiultra/ARENA_3.0_Extended/issues/413), in the comment about 37 shared edits.

| Week | Keep or reject | One acceptance check |
|---|---|---|
| 36 | Preserve the source ledger, deletions and repeated runs. Draft replaces two cheap guesses. | Remove all copies of a source together. If the result follows one training seed or topic alone, narrow the claim. |
| 37 | [#503](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/503) already delays the missing grader cell. | Check the prediction precedes the card, plot captions and answer in the rendered reading order. Keep the table of trainings. |
| 38 | Keep malformed and declined replies separate. | Reject a score that improves simply by making every answer unreadable. Preserve the known positive. |
| 39–40 | Preserve report swaps, early stops and monitoring on other runs. In #506 the extra exercise consumes a toy bonus. | Hold out the entire underlying question when claiming transfer. Other samples of the same question answer a different question. Keep W40's cue out of W39's instructions. |
| 41–42 | Ask W41's two predictions before its reset exercise. | The Dec 27 comment on #422 reports a frozen pass-2 reader on 490 fixed final errors in B09/loop_lab.py. Lab 5 changes events and refits. A sequence of scores 1,0 at cutoff 0.5 must count as alerted by pass two and silent at pass two. |
| 43 | Preserve the distinction between reading and using an alternative. | A successful read with the same cues visible can reflect reconstruction. Compare with a cue-only rival after the cue disappears and before the next update. |
| 44 | Keep the optional forecast behind the experiment. | [#506's own caveat](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506) flags a remaining clue in research_track/guides/math_studio.md. Move the rationale only if it exposes a derivation assessed before the learner should see it. Check transfer.json, guides/monitoring.md and the search preview too. |
| 45 | #505 already reports clean-story alarms. #506 proposes a 20-minute replacement for the ticket question. | Keep the 40-question threshold selection apart from testing. Report unchanged and reset thresholds separately. Recalibration alone does not establish reader refitting. |

## Changes to protect and the spoiler check

- **Evidence granularity.** The direct commit targets below were recovered from the public [#505 commits view](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/505/commits). Rendered row numbers refer to that snapshot, not Git line numbers. Commit subjects are change records, not evidence that individual tests passed. The draft B08 and B09 guides were subsequently accessible. Current integration parity remains open. Use the linked index by subject when necessary. Do not treat paths as proof of the current formula.
- **B08 changes to protect.** Index rows 152/171/209 cover source steps, three copies and a sentence inside the mixture. Rows 1209/1259 cover every deletion, the six sentences and W38 controls. [Four monitors and live training](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/f58df1ebc04a3be2504e916934243f22e12717cb), row 2293. [Route overlap and threshold equality](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/ef227638e5ece848ec657270883484f61433ebc7), 2949. [Bonus spoilers and W37 denominators](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/caefe13484fff7cf0f131e4fc30dae2dbdf93e8d), 3114. [Rerun preservation and answer checks](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/926107148bbea6f81b2bf31ee972b7207f25c5bb), 3268.
- **B09 changes to protect.** [One reader and the vote](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/77c8a62ee2385d37649079d633acd5d6a1714d6e), row 969. [Cheap rival, nine examples, vote check and W44 mistakes](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/c95c8542f72fa3586dfcc3a11a52c475fdd95da3), 1443. The nine-example conclusion is the author's. Row 1533 records a one-ring cutoff check. [Unified W44 question](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/c45938152d7d941ac265d4d8e166887455d7b2b9), 1699. [Local LM run and shorter W45](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/5f5334fbb2b9e684783ce797db8ed7fe7d72544b), 1981. [Late reader changes](https://github.com/shinobiultra/ARENA_3.0_Extended/commit/4d91518d2f4f4dc0a84042d17789ab954783df42), 2589.
- **Confirmed placement, conditional spoiler.** The [math studio](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/guides/math_studio.md), in the W42 observation-time comparison near rendered 694, explains the sufficiency of two snapshots before the [W44 bonus](https://github.com/shinobiultra/ARENA_3.0_Extended/blob/773909ae1ca88687cdd57b1eafa1de6f854060d8/research_track/blocks/B09/README.md) in numerical week order. But the bonus itself provides a fixed update and a fixed badge. Its prediction is winner accuracy. Reading order and whether the algebra is separately assessed matter. Do not remove the assumptions. If the rationale is visible before a graded derivation, postpone just that rationale. Preserve the [#506 index](https://github.com/shinobiultra/ARENA_3.0_Extended/pull/506/files) bonus and first exposure in the reader, notebooks, search and transfer route. No actual learner timing is known.
- **What the answer may reveal.** A constant sequence and 1,1,2,3 both begin at 1,1 without a specified law. In this lab the badged score is $L_t=P+B+(1-d^t)E$. Subtract snapshots to obtain $L_2-L_1=d(1-d)E$. For the stated $d=.6$, $L_4=L_2+.96(L_2-L_1)$, whereas two equal future increments would predict $L_2+2(L_2-L_1)$. At $d=0$ the future badged score stays fixed but the badge and evidence are confounded. At $d=1$ the evidence never enters. Near either endpoint, recovering $E$ amplifies snapshot noise even though forecasting the badged score directly stays well conditioned.

- **What remains to verify.** Verify sibling IDs, W36–39 split units, G43 reference reuse and actual row joins. The W44 and W45 guides settle the number of repeated draws, timing and threshold rule. Neither establishes the joint first-ticket table or how a changed policy would affect live trajectories.

Executed locally. The checks cover both rankings plus a prompt-only score, all 1,296 four-run binary-label/ternary-score combinations, the log-panel simulation formula, cutoff probabilities, set unions, deletion counts, nonlinear interaction and the review budgets. Scores are in tenths for exact comparisons.

[Local calculation · monitors.py](../Checks/monitors.py)

---

[Guide](../START-HERE.md) · [Six challenges](../HANDOFF.md) · [Evidence](../Evidence/SOURCES.md)
